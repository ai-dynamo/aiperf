// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Verifier phase execution wrappers and bounded reward archive reading.

use super::*;
use crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES;
use crate::docker::networks::installed_task_network;
use crate::model::wire::plan::{ComposeServiceName, EnvironmentPlan, PhasePlan};

// All parameters are required; a builder struct would add more complexity than it removes.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_planned_phase_with_deadline(
    runtime: &dyn DockerRuntime,
    container: &str,
    execution_phase: EvalExecutionPhase,
    command: &[String],
    environment: &EnvironmentPlan,
    phase: &PhasePlan,
    workdir: Option<&str>,
    secrets: &dyn SecretProvider,
    deadline: Option<Duration>,
) -> Result<i32, EvalExecutionError> {
    if command.is_empty() || command.iter().any(|part| part.trim().is_empty()) {
        return Err(EvalExecutionError::InvalidCommand);
    }
    let resolved = resolve_phase_environment(environment, phase, secrets)?;
    let network_lease = installed_task_network(runtime, container, phase.network())?;
    let request = DockerExecRequest::new(
        container,
        command.iter().cloned(),
        resolved.public().clone(),
        resolved.secrets().clone(),
    )
    .with_phase(
        execution_phase,
        phase.user().or(environment.user()),
        workdir,
        network_lease,
        deadline.or(phase.timeout()),
    );
    if execution_phase == EvalExecutionPhase::Verifier {
        runtime
            .exec_verifier(&request)
            .and_then(validated_verifier_exit_status)
    } else {
        runtime.exec(&request).map(|()| 0)
    }
}

// All parameters are required so captured verifier execution remains identical to the ordinary
// planned phase except for the private bounded diagnostic streams it returns.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_planned_phase_captured_with_deadline(
    runtime: &dyn DockerRuntime,
    container: &str,
    execution_phase: EvalExecutionPhase,
    command: &[String],
    environment: &EnvironmentPlan,
    phase: &PhasePlan,
    workdir: Option<&str>,
    secrets: &dyn SecretProvider,
    deadline: Option<Duration>,
) -> Result<DockerExecOutput, EvalExecutionError> {
    if command.is_empty() || command.iter().any(|part| part.trim().is_empty()) {
        return Err(EvalExecutionError::InvalidCommand);
    }
    let resolved = resolve_phase_environment(environment, phase, secrets)?;
    let network_lease = installed_task_network(runtime, container, phase.network())?;
    let output = runtime.exec_verifier_captured(
        &DockerExecRequest::new(
            container,
            command.iter().cloned(),
            resolved.public().clone(),
            resolved.secrets().clone(),
        )
        .with_phase(
            execution_phase,
            phase.user().or(environment.user()),
            workdir,
            network_lease,
            deadline.or(phase.timeout()),
        ),
    )?;
    validated_verifier_exit_status(output.exit_code())?;
    Ok(output)
}

/// Appends the bounded, redacted verifier stderr to a reward-collection failure
/// so a captured separate verifier that produced no reward names why (its own
/// assertion message, a not-found path, or empty output). Only the reward
/// failure is annotated; other errors and an absent/empty capture are unchanged.
pub(super) fn annotate_verifier_reward_failure_with_output(
    error: EvalExecutionError,
    captured: Option<&crate::execution::contracts::execution::DockerExecOutput>,
) -> EvalExecutionError {
    let Some(output) = captured else {
        return error;
    };
    let stderr = output.stderr();
    if stderr.is_empty() {
        return error;
    }
    let text = String::from_utf8_lossy(stderr);
    let redacted = aiperf_core::model::exchange::redact::redact_cli_command(text.as_ref());
    let trimmed = redacted.trim_end();
    if trimmed.is_empty() {
        return error;
    }
    let start = trimmed.len().saturating_sub(4096);
    let tail = &trimmed[trimmed.floor_char_boundary(start)..];
    match error {
        EvalExecutionError::ClassifiedTrial(failure)
            if failure.cause() == CauseCode::VerifierFailed =>
        {
            EvalExecutionError::ClassifiedTrial(ClassifiedTrialFailure::new(
                CauseCode::VerifierFailed,
                format!(
                    "Docker verifier reward is missing or invalid; verifier stderr (redacted): {tail}"
                ),
            ))
        }
        other => other,
    }
}

pub(super) fn read_reward_with_runtime(
    runtime: &dyn DockerRuntime,
    container: &str,
    _: &TempDir,
    deadline: Option<&Deadline>,
    exit_status: i32,
) -> Result<RewardDocument, EvalExecutionError> {
    validated_verifier_exit_status(exit_status)?;
    read_reward_archive_with_runtime(runtime, container, deadline, exit_status)
}

pub(super) fn read_reward_from_lease(
    lease: &mut dyn TaskEnvironmentLease,
    service: &ComposeServiceName,
    deadline: Option<&Deadline>,
    exit_status: i32,
) -> Result<RewardDocument, EvalExecutionError> {
    validated_verifier_exit_status(exit_status)?;
    let json = read_optional_service_file(lease, service, "/logs/verifier/reward.json", deadline)?;
    let text = if json.is_some() {
        None
    } else {
        read_optional_service_file(lease, service, "/logs/verifier/reward.txt", deadline)?
    };
    parse_reward(json.as_deref(), text.as_deref(), deadline, exit_status)
}

const MAX_REWARD_BYTES: u64 = 1024 * 1024;

pub(super) const MAX_REWARD_ARCHIVE_BYTES: u64 = MAX_REWARD_BYTES + 1024 * 1024;

pub(super) fn parse_reward(
    json: Option<&[u8]>,
    text: Option<&[u8]>,
    deadline: Option<&Deadline>,
    exit_status: i32,
) -> Result<RewardDocument, EvalExecutionError> {
    validated_verifier_exit_status(exit_status)?;
    if let Some(deadline) = deadline {
        deadline.remaining()?;
    }
    let reward = RewardDocument::parse(json, text).map_err(|_| {
        EvalExecutionError::ClassifiedTrial(ClassifiedTrialFailure::new(
            CauseCode::VerifierFailed,
            "Docker verifier reward is missing or invalid",
        ))
    })?;
    if let Some(deadline) = deadline {
        deadline.remaining()?;
    }
    tracing::debug!(exit_status, "verifier reward collected");
    Ok(reward)
}

fn read_optional_service_file(
    lease: &mut dyn TaskEnvironmentLease,
    service: &ComposeServiceName,
    source: &str,
    deadline: Option<&Deadline>,
) -> Result<Option<Vec<u8>>, EvalExecutionError> {
    let remaining = deadline.map(Deadline::remaining).transpose()?;
    let archive = match lease.archive(ServiceArchiveRequest {
        service,
        source,
        deadline: remaining.unwrap_or(Duration::from_secs(10)),
        phase: EvalExecutionPhase::Verifier,
    }) {
        Ok(archive) => archive,
        Err(EvalExecutionError::ArtifactNotFound(_)) => return Ok(None),
        Err(EvalExecutionError::ProcessFailure(_)) => {
            return Err(EvalExecutionError::VerifierProcessFailure {
                stage: "reward archive",
            });
        }
        Err(EvalExecutionError::BoundedOutputTooLarge) => {
            return Err(EvalExecutionError::VerifierProcessFailure {
                stage: "reward archive size",
            });
        }
        Err(error) => return Err(error),
    };
    read_optional_service_archive(archive, source, deadline).map_err(classify_reward_archive_error)
}

pub(super) fn classify_reward_archive_error(error: EvalExecutionError) -> EvalExecutionError {
    match error {
        EvalExecutionError::ArtifactCollection(_) => EvalExecutionError::VerifierProcessFailure {
            stage: "reward archive evidence",
        },
        other => other,
    }
}

pub(super) fn read_optional_service_archive(
    archive: Box<dyn Read>,
    source: &str,
    deadline: Option<&Deadline>,
) -> Result<Option<Vec<u8>>, EvalExecutionError> {
    read_selected_reward_archive(archive, source, deadline)
}

pub(super) fn read_reward_archive_with_runtime(
    runtime: &dyn DockerRuntime,
    container: &str,
    deadline: Option<&Deadline>,
    exit_status: i32,
) -> Result<RewardDocument, EvalExecutionError> {
    read_reward_archive_evidence_with_runtime(runtime, container, deadline, exit_status)
        .map(|(reward, _, _)| reward)
}

pub fn read_reward_archive_evidence_with_runtime(
    runtime: &dyn DockerRuntime,
    container: &str,
    deadline: Option<&Deadline>,
    exit_status: i32,
) -> Result<(RewardDocument, ArtifactDigest, bool), EvalExecutionError> {
    let json =
        read_optional_reward_archive(runtime, container, "/logs/verifier/reward.json", deadline)?;
    let text = if json.is_some() {
        None
    } else {
        read_optional_reward_archive(runtime, container, "/logs/verifier/reward.txt", deadline)?
    };
    let reward = parse_reward(json.as_deref(), text.as_deref(), deadline, exit_status)?;
    let bytes =
        json.as_deref()
            .or(text.as_deref())
            .ok_or(EvalExecutionError::VerifierProcessFailure {
                stage: "reward evidence",
            })?;
    Ok((reward, ArtifactDigest::from_bytes(bytes), json.is_some()))
}

pub(super) fn read_optional_reward_archive(
    runtime: &dyn DockerRuntime,
    container: &str,
    source: &str,
    deadline: Option<&Deadline>,
) -> Result<Option<Vec<u8>>, EvalExecutionError> {
    let remaining = deadline
        .map(Deadline::remaining)
        .transpose()?
        .unwrap_or(Duration::from_secs(10));
    let archive = runtime.copy_reward_archive_bounded(container, source, remaining);
    let archive = match archive {
        Ok(archive) => archive,
        Err(EvalExecutionError::ArtifactNotFound(_)) => return Ok(None),
        Err(EvalExecutionError::ProcessFailure(_)) => {
            return Err(EvalExecutionError::VerifierProcessFailure {
                stage: "reward archive",
            });
        }
        Err(EvalExecutionError::BoundedOutputTooLarge) => {
            return Err(EvalExecutionError::VerifierProcessFailure {
                stage: "reward archive size",
            });
        }
        Err(EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::CollectionHook,
            timeout,
        }) => {
            return Err(EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Verifier,
                timeout,
            });
        }
        Err(error) => return Err(error),
    };
    read_optional_reward_archive_entries(archive, source, deadline)
        .map_err(classify_reward_archive_error)
}

pub(super) fn read_optional_reward_archive_entries(
    archive: Box<dyn Read>,
    source: &str,
    deadline: Option<&Deadline>,
) -> Result<Option<Vec<u8>>, EvalExecutionError> {
    read_selected_reward_archive(archive, source, deadline)
}

fn read_selected_reward_archive(
    archive: Box<dyn Read>,
    source: &str,
    deadline: Option<&Deadline>,
) -> Result<Option<Vec<u8>>, EvalExecutionError> {
    let expected = std::path::Path::new(source)
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or(EvalExecutionError::InvalidRecipe("verifier reward path"))?;
    let mut bounded = RewardArchiveReader::new(archive);
    let mut archive_bytes = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        if let Some(deadline) = deadline {
            deadline.remaining()?;
        }
        let read = bounded
            .read(&mut buffer)
            .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        if read == 0 {
            break;
        }
        archive_bytes.extend_from_slice(&buffer[..read]);
    }
    let mut archive = tar::Archive::new(io::Cursor::new(archive_bytes.as_slice()));
    let mut selected = None;
    let mut last_member_end = 0_usize;
    for entry in archive
        .entries()
        .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?
    {
        let mut entry =
            entry.map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        let path = entry
            .path()
            .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        let member_end = entry
            .raw_file_position()
            .checked_add(entry.size())
            .and_then(|end| end.checked_add(511))
            .map(|end| (end / 512) * 512)
            .and_then(|end| usize::try_from(end).ok())
            .ok_or_else(|| {
                EvalExecutionError::ArtifactCollection(
                    "verifier reward archive member size is invalid".to_owned(),
                )
            })?;
        last_member_end = last_member_end.max(member_end);
        if path.as_ref() == std::path::Path::new(expected) {
            if selected.is_some() {
                return Err(EvalExecutionError::ArtifactCollection(
                    "verifier reward archive contains duplicate requested files".to_owned(),
                ));
            }
            if !entry.header().entry_type().is_file() {
                return Err(EvalExecutionError::ArtifactCollection(
                    "verifier reward must be a regular file".to_owned(),
                ));
            }
            if entry.size() > MAX_REWARD_BYTES {
                return Err(EvalExecutionError::ArtifactCollection(
                    "verifier reward exceeds the maximum size".to_owned(),
                ));
            }
            let mut bytes = Vec::with_capacity(entry.size() as usize);
            read_reward_bytes(&mut entry, &mut bytes, deadline)?;
            selected = Some(bytes);
        } else {
            drain_reward_archive(&mut entry, deadline)?;
        }
    }
    let terminator_end = last_member_end.checked_add(1024).ok_or_else(|| {
        EvalExecutionError::ArtifactCollection(
            "verifier reward archive termination is invalid".to_owned(),
        )
    })?;
    if archive_bytes.len() % 512 != 0
        || archive_bytes
            .get(last_member_end..terminator_end)
            .is_none_or(|blocks| blocks.iter().any(|byte| *byte != 0))
        || archive_bytes
            .get(terminator_end..)
            .is_none_or(|padding| padding.iter().any(|byte| *byte != 0))
    {
        return Err(EvalExecutionError::ArtifactCollection(
            "verifier reward archive is missing a valid terminator".to_owned(),
        ));
    }
    selected
        .ok_or_else(|| {
            EvalExecutionError::ArtifactCollection(
                "verifier reward archive lacks its requested file".to_owned(),
            )
        })
        .map(Some)
}

fn drain_reward_archive(
    source: &mut dyn Read,
    deadline: Option<&Deadline>,
) -> Result<(), EvalExecutionError> {
    let mut buffer = [0_u8; 8192];
    loop {
        if let Some(deadline) = deadline {
            deadline.remaining()?;
        }
        let read = source
            .read(&mut buffer)
            .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        if read == 0 {
            return Ok(());
        }
    }
}

pub(super) struct RewardArchiveReader<R> {
    pub(super) source: R,
    pub(super) bytes: u64,
}

impl<R> RewardArchiveReader<R> {
    pub(super) fn new(source: R) -> Self {
        Self { source, bytes: 0 }
    }
}

impl<R: Read> Read for RewardArchiveReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let read = self.source.read(buffer)?;
        self.bytes = self
            .bytes
            .checked_add(read as u64)
            .ok_or_else(|| io::Error::other("verifier reward archive exceeds the maximum size"))?;
        if self.bytes > MAX_REWARD_ARCHIVE_BYTES {
            return Err(io::Error::other(
                "verifier reward archive exceeds the maximum size",
            ));
        }
        Ok(read)
    }
}

fn read_reward_bytes(
    source: &mut dyn Read,
    destination: &mut Vec<u8>,
    deadline: Option<&Deadline>,
) -> Result<(), EvalExecutionError> {
    let mut buffer = [0_u8; 8192];
    loop {
        if let Some(deadline) = deadline {
            deadline.remaining()?;
        }
        let read = source
            .read(&mut buffer)
            .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        if read == 0 {
            return Ok(());
        }
        destination.extend_from_slice(&buffer[..read]);
        if destination.len() as u64 > MAX_REWARD_BYTES {
            return Err(EvalExecutionError::ArtifactCollection(
                "verifier reward exceeds the maximum size".to_owned(),
            ));
        }
    }
}

pub(super) fn docker<'a>(
    clock: Rc<dyn Clock>,
    arguments: impl IntoIterator<Item = &'a str>,
    action: &str,
) -> Result<Vec<u8>, EvalExecutionError> {
    let arguments = arguments.into_iter().collect::<Vec<_>>();
    let mut command = Command::new("docker");
    command.args(&arguments).stdin(Stdio::null());
    let (status, output, stderr) = docker_output_no_deadline(
        clock,
        command,
        action,
        EvalExecutionPhase::CollectionHook,
        MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        true,
        None,
    )
    .map_err(|error| match error {
        EvalExecutionError::ProcessSpawn(_) => {
            EvalExecutionError::ProcessSpawn(format!("docker {action}"))
        }
        other => other,
    })?;
    if status.success() {
        return Ok(output);
    }
    // Redact the complete capture before the display cut; exact absence
    // classifiers read this text after the `docker {action}: ` prefix, and a
    // short daemon response is kept whole. Stdout overflow is refused; stderr
    // overflow is withheld so it cannot become a misleading diagnostic.
    let diagnostic = bounded_redacted_diagnostic(String::from_utf8_lossy(&stderr).trim());
    Err(EvalExecutionError::ProcessFailure(format!(
        "docker {action}: {diagnostic}"
    )))
}
