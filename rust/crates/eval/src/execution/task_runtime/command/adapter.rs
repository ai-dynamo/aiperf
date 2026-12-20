// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Supervised-adapter I/O over the original shared command supervisor.

use super::*;
use crate::execution::contracts::adapter_supervision::CancelReason;
use crate::execution::contracts::adapter_supervision::{
    AdapterExit, AdapterLifecycleDeadlines, AdapterProcess, AdapterSupervisionError,
};
use async_trait::async_trait;

/// One bounded protocol cursor; process and writer custody remain in TaskRuntime.
pub struct TaskCommandAdapterProcess {
    session: TaskCommandSession,
    original_deadline: Deadline,
    deadlines: AdapterLifecycleDeadlines,
    pending_stdout: Vec<u8>,
    frame_deadline: Option<Deadline>,
    stderr_cursor: u64,
}

impl TaskCommandAdapterProcess {
    /// Binds the original protocol observer and absolute Driver deadline without a new launch.
    pub fn new(
        session: TaskCommandSession,
        original_deadline: Deadline,
        deadlines: AdapterLifecycleDeadlines,
    ) -> Result<Self, TaskRuntimeError> {
        if session.record.protocol_stdout.is_none() {
            return Err(TaskRuntimeError::Admission);
        }
        Ok(Self {
            session,
            original_deadline,
            deadlines,
            pending_stdout: Vec::new(),
            frame_deadline: None,
            stderr_cursor: 0,
        })
    }

    /// Retains the same record, not the runtime's potentially later current command.
    /// This duplicates an observer only, never live settlement evidence.
    pub fn observer(&self) -> TaskCommandSession {
        TaskCommandSession {
            record: self.session.record.clone(),
            runtime: self.session.runtime.clone(),
        }
    }
}

#[async_trait(?Send)]
impl AdapterProcess for TaskCommandAdapterProcess {
    async fn write_frame(
        &mut self,
        frame: &[u8],
        deadline: std::time::Duration,
    ) -> Result<(), AdapterSupervisionError> {
        let remaining = self
            .original_deadline
            .remaining()
            .map_err(|_| process_error(TaskRuntimeError::Deadline))?
            .min(deadline);
        self.session
            .write_stdin(frame, remaining)
            .await
            .map_err(process_error)
    }

    async fn read_stdout_frame(
        &mut self,
        max_bytes: usize,
        deadline: std::time::Duration,
    ) -> Result<Vec<u8>, AdapterSupervisionError> {
        let retry = Deadline::from_timeout(self.session.runtime.resource.clock.clone(), deadline);
        let end = |deadline: &Deadline| {
            let window = deadline.clock_deadline();
            i128::from(window.started_ns()) + i128::from(window.timeout_ns())
        };
        if self
            .frame_deadline
            .as_ref()
            .is_none_or(|retained| end(&retry) < end(retained))
        {
            self.frame_deadline = Some(retry);
        }
        loop {
            if self.session.runtime.resource.life.is_closed.get() {
                return Err(process_error(TaskRuntimeError::Closed));
            }
            let remaining = self
                .frame_deadline
                .as_ref()
                .ok_or_else(|| process_error(TaskRuntimeError::Admission))?
                .remaining()
                .map_err(|_| process_error(TaskRuntimeError::Deadline))?
                .min(
                    self.original_deadline
                        .remaining()
                        .map_err(|_| process_error(TaskRuntimeError::Deadline))?,
                );
            if let Some(error) = self.session.record.error.get().or_else(|| {
                self.session
                    .record
                    .protocol_stdout
                    .as_ref()
                    .and_then(|stdout| stdout.borrow().as_ref().err().copied())
            }) {
                return Err(process_error(error));
            }
            if let Some(end) = self.pending_stdout.iter().position(|byte| *byte == b'\n') {
                let count = end.saturating_add(1);
                if count > max_bytes {
                    return Err(AdapterSupervisionError::bounded_stdout_frame(
                        count, max_bytes,
                    ));
                }
                let frame = self.pending_stdout.drain(..count).collect();
                self.frame_deadline = None;
                return Ok(frame);
            }
            if self.pending_stdout.len() >= max_bytes {
                return Err(AdapterSupervisionError::bounded_stdout_frame(
                    self.pending_stdout.len().saturating_add(1),
                    max_bytes,
                ));
            }
            let bytes = match self.session.read_stdout(remaining).await {
                Ok(bytes) => bytes,
                Err(TaskRuntimeError::Deadline) => continue,
                Err(error) => return Err(process_error(error)),
            };
            if bytes.is_empty() {
                return if self.pending_stdout.is_empty() {
                    Err(AdapterSupervisionError::EndOfStream)
                } else {
                    Err(AdapterSupervisionError::Process(
                        "adapter stdout ended before a JSONL frame terminator".to_owned(),
                    ))
                };
            }
            self.pending_stdout.extend_from_slice(&bytes);
        }
    }

    async fn drain_stderr(&mut self, max_bytes: usize) -> Result<Vec<u8>, AdapterSupervisionError> {
        // AdapterProcess diagnostics are private raw child bytes, as for the local
        // process implementation. The retaining runner must redact before publication.
        // Never destructively drain the runtime's history used by other observers.
        let diagnostics = self.session.record.stderr.borrow();
        let observed = diagnostics.observed_bytes();
        let count = observed
            .checked_sub(self.stderr_cursor)
            .ok_or_else(|| process_error(TaskRuntimeError::Protocol))?;
        let count = usize::try_from(count).map_err(|_| {
            AdapterSupervisionError::bounded_diagnostic_output(usize::MAX, max_bytes)
        })?;
        if count > max_bytes {
            return Err(AdapterSupervisionError::bounded_diagnostic_output(
                count, max_bytes,
            ));
        }
        let omitted = diagnostics.omitted_bytes();
        if diagnostics
            .omitted_at()
            .is_some_and(|head| self.stderr_cursor < (head as u64).saturating_add(omitted))
        {
            return Err(AdapterSupervisionError::bounded_diagnostic_output(
                count, max_bytes,
            ));
        }
        let offset = usize::try_from(self.stderr_cursor.saturating_sub(omitted))
            .map_err(|_| process_error(TaskRuntimeError::Protocol))?;
        let retained = diagnostics.retained();
        let bytes = retained
            .get(offset..)
            .ok_or_else(|| process_error(TaskRuntimeError::Protocol))?
            .to_vec();
        self.stderr_cursor = observed;
        Ok(bytes)
    }

    async fn cancel(
        &mut self,
        reason: CancelReason,
        deadline: std::time::Duration,
    ) -> Result<(), AdapterSupervisionError> {
        let _ = reason;
        self.session
            .settle(deadline)
            .await
            .map(|_| ())
            .map_err(process_error)
    }

    async fn reap(
        &mut self,
        deadline: std::time::Duration,
    ) -> Result<AdapterExit, AdapterSupervisionError> {
        let evidence = self.session.settle(deadline).await.map_err(process_error)?;
        match evidence.state() {
            CommandState::Exited { exit_code } => Ok(AdapterExit::Exited {
                status: Some(exit_code),
            }),
            CommandState::Settled { .. } => Ok(AdapterExit::Reaped),
            CommandState::Running => Err(process_error(TaskRuntimeError::Protocol)),
        }
    }

    fn fence(&mut self) {
        if self.session.record.terminal.get().is_none()
            && self.session.record.stop_cause.get().is_none()
        {
            self.session
                .record
                .stop_cause
                .set(Some(SettlementCause::Cancelled));
            self.session.record.stop_changed.notify_one();
        }
    }

    async fn close_stdin(&mut self) -> Result<(), AdapterSupervisionError> {
        self.session
            .close_stdin(self.deadlines.cancel())
            .await
            .map_err(process_error)
    }

    async fn await_exit(
        &mut self,
        deadline: std::time::Duration,
    ) -> Result<Option<i32>, AdapterSupervisionError> {
        let Ok(remaining) = self.original_deadline.remaining() else {
            return Ok(None);
        };
        match self.session.wait_terminal(deadline.min(remaining)).await {
            Ok(evidence) => match evidence.state() {
                CommandState::Exited { exit_code } | CommandState::Settled { exit_code, .. } => {
                    Ok(Some(exit_code))
                }
                CommandState::Running => Err(process_error(TaskRuntimeError::Protocol)),
            },
            Err(TaskRuntimeError::Deadline) => Ok(None),
            Err(error) => Err(process_error(error)),
        }
    }
}

impl Drop for TaskCommandAdapterProcess {
    fn drop(&mut self) {
        self.fence();
    }
}

fn process_error(error: TaskRuntimeError) -> AdapterSupervisionError {
    AdapterSupervisionError::Process(format!("shared adapter command: {error}"))
}
