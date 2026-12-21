// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Private raw command output under the original command's terminal custody.

#[cfg(test)]
#[path = "spool/tests.rs"]
mod tests;

use std::{cell::RefCell, io::Write, rc::Rc, time::Duration};

use super::super::capture::anonymous_file;
use crate::model::wire::task::protocol::CommandPurpose;
use crate::model::wire::task::runtime::{
    CommandState, SettlementCause, TaskCommand, TaskRuntimeError,
};
use sha2::{Digest, Sha256};
use std::fs::File;

use super::{
    CommandRecord, CommandSettlementEvidence, LocalBoxFuture, TaskCommandSession, TaskRuntime,
};
use crate::execution::{Deadline, task_runtime::TaskCaptureError};

/// Sensitive raw command bytes, released only after terminal/status/identity proof.
/// Harness collection is stdout-only; installed Agent capture includes stderr in
/// actual protected-frame arrival order. No diagnostic retention cap is applied.
/// Its digest binds captured bytes, not provenance asserted by a task utility.
pub struct CommandOutputSpool {
    file: File,
    sha256: [u8; 32],
    length: u64,
    settlement: CommandSettlementEvidence,
    includes_stderr: bool,
}
impl CommandOutputSpool {
    /// Anonymous private descriptor. Use explicit-offset reads; cloned descriptors
    /// share cursor state. Never expose raw bytes or a path in diagnostics.
    pub fn file(&self) -> &File {
        &self.file
    }
    /// Private integrity hash of original captured frames, never a public fingerprint.
    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }
    /// Received byte count, without a diagnostic retention cap. Check completeness
    /// independently; genuine process settlement does not prove a full stream.
    pub fn length(&self) -> u64 {
        self.length
    }
    /// Whether bytes include stderr in protected-frame arrival order.
    pub fn includes_stderr(&self) -> bool {
        self.includes_stderr
    }
    /// Whether every captured stream was proven free of protected tail loss.
    pub fn is_complete(&self) -> bool {
        let loss = self.settlement.output_loss();
        !loss.stdout && (!self.includes_stderr || !loss.stderr)
    }
    /// Protected output loss, independent of authentic terminal settlement.
    pub fn output_loss(&self) -> crate::model::wire::task::protocol::CommandOutputLoss {
        self.settlement.output_loss()
    }
    /// Consume private received bytes only; completeness remains a separate fact.
    pub fn into_file(self) -> File {
        self.file
    }
    /// Exact command generation and terminal disposition.
    pub fn settlement(&self) -> &CommandSettlementEvidence {
        &self.settlement
    }
}

pub(super) struct RawStdout {
    file: Option<File>,
    hash: Sha256,
    length: u64,
    error: Option<TaskCaptureError>,
    is_optional: bool,
    pub(super) includes_stderr: bool,
}
impl RawStdout {
    fn new(is_optional: bool) -> Result<Self, TaskRuntimeError> {
        let (file, error) = match anonymous_file() {
            Ok(file) => (Some(file), None),
            Err(TaskCaptureError::Unavailable) if is_optional => {
                (None, Some(TaskCaptureError::Unavailable))
            }
            Err(error) => return Err(error.into_runtime()),
        };
        Ok(Self {
            file,
            hash: Sha256::new(),
            length: 0,
            error,
            is_optional,
            includes_stderr: false,
        })
    }
    pub(super) fn push(&mut self, bytes: &[u8]) -> bool {
        if let Some(error) = self.error {
            return self.is_optional && error == TaskCaptureError::Unavailable;
        }
        let Some(length) = self.length.checked_add(bytes.len() as u64) else {
            self.error = Some(TaskRuntimeError::Protocol.into());
            return false;
        };
        let Some(file) = self.file.as_mut() else {
            self.error = Some(TaskRuntimeError::Admission.into());
            return false;
        };
        if let Err(error) = file.write_all(bytes) {
            return self.record_error(&error);
        }
        self.hash.update(bytes);
        self.length = length;
        true
    }
    fn record_error(&mut self, error: &std::io::Error) -> bool {
        let error = TaskCaptureError::from_io(error);
        self.error = Some(error);
        // Never publish a partial spool. Optional resource absence does not
        // request Stop or replace the original Agent's actual disposition.
        self.file.take();
        self.is_optional && error == TaskCaptureError::Unavailable
    }
    fn finish(
        &mut self,
        settlement: CommandSettlementEvidence,
    ) -> Result<CommandOutputSpool, TaskCaptureError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let file = self.file.take().ok_or(TaskRuntimeError::Admission)?;
        file.sync_all()
            .map_err(|error| TaskCaptureError::from_io(&error))?;
        Ok(CommandOutputSpool {
            file,
            sha256: self.hash.clone().finalize().into(),
            length: self.length,
            settlement,
            includes_stderr: self.includes_stderr,
        })
    }
}

struct CaptureCustody(Rc<CommandRecord>);
impl Drop for CaptureCustody {
    fn drop(&mut self) {
        if self.0.terminal.get().is_none() && self.0.stop_cause.get().is_none() {
            self.0.stop_cause.set(Some(SettlementCause::Cancelled));
            self.0.stop_changed.notify_one();
        }
    }
}

impl TaskCommandSession {
    /// Consume this original command's raw output only after its genuine
    /// terminal, transport status and identity are established. No Stop is sent.
    pub fn take_output_spool(
        &mut self,
    ) -> LocalBoxFuture<'_, Result<CommandOutputSpool, TaskCaptureError>> {
        Box::pin(async move {
            let settlement = self.wait_terminal(Duration::from_secs(60)).await?;
            self.record
                .raw_stdout
                .as_ref()
                .ok_or(TaskRuntimeError::Admission)?
                .borrow_mut()
                .finish(settlement)
        })
    }
}

impl TaskRuntime {
    /// Start an Agent command with uncapped private stdout/stderr capture on the
    /// original slot and allowance. Admission is not a new command lifetime.
    pub fn start_agent_output<'a>(
        &'a self,
        command: TaskCommand,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        self.start_agent_output_bound(command, None, admission)
    }

    /// Capture Agent stdout/stderr under its actual original private-root capability.
    /// Dropped observations cannot remove the admitted command's root binding.
    pub fn start_agent_output_with_private_root<'a>(
        &'a self,
        root: &super::transfer::PreparedPrivateRoot,
        command: TaskCommand,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        let binding = match self.private_root_command_binding(root) {
            Ok(binding) => binding,
            Err(error) => return Box::pin(async move { Err(error) }),
        };
        self.start_agent_output_bound(command, Some(binding), admission)
    }

    fn start_agent_output_bound<'a>(
        &'a self,
        command: TaskCommand,
        root_binding: Option<Rc<super::transfer::RootCommandBinding>>,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        if command.purpose != CommandPurpose::Agent {
            return Box::pin(async { Err(TaskRuntimeError::Phase) });
        }
        let mut output = match RawStdout::new(true) {
            Ok(output) => output,
            Err(error) => return Box::pin(async move { Err(error) }),
        };
        output.includes_stderr = true;
        self.start_registered(
            command,
            None,
            None,
            None,
            Some(RefCell::new(output)),
            root_binding,
            admission,
        )
    }

    /// Capture a trusted Harness command's raw stdout directly into private disk.
    /// Cancellation requests Stop through the retained driver; its slot remains
    /// occupied until settlement, even if the caller abandons this future.
    pub fn capture_harness_stdout<'a>(
        &'a self,
        mut command: TaskCommand,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<CommandOutputSpool, TaskRuntimeError>> {
        let registered = (|| {
            if command.purpose != CommandPurpose::Harness {
                return Err(TaskRuntimeError::Phase);
            }
            let remaining = deadline
                .remaining()
                .map_err(|_| TaskRuntimeError::NotStartedDeadline)?;
            command.lifetime = Some(
                command
                    .lifetime
                    .map_or(remaining, |value| value.min(remaining)),
            );
            self.register(
                command,
                None,
                None,
                Some(RefCell::new(RawStdout::new(false)?)),
                None,
                false,
                None,
            )
        })();
        // Construct outside the async body so dropping even an unpolled future
        // requests Stop for the synchronously registered command.
        let custody = registered
            .as_ref()
            .ok()
            .map(|session| CaptureCustody(session.record.clone()));
        Box::pin(async move {
            let _custody = custody;
            let mut session = registered?;
            loop {
                let wait = deadline
                    .remaining()
                    .unwrap_or(Duration::ZERO)
                    .min(Duration::from_secs(60));
                let observation = session.observe(wait).await?;
                if observation.state != CommandState::Running {
                    let settlement = session.settle(Duration::from_secs(60)).await?;
                    if settlement.output_loss().stdout {
                        return Err(TaskRuntimeError::Protocol);
                    }
                    return session
                        .record
                        .raw_stdout
                        .as_ref()
                        .ok_or(TaskRuntimeError::Admission)?
                        .borrow_mut()
                        .finish(settlement)
                        .map_err(TaskCaptureError::into_runtime);
                }
                if deadline.remaining().is_err() {
                    session.settle(Duration::from_secs(60)).await?;
                    return Err(TaskRuntimeError::Deadline);
                }
            }
        })
    }
}
