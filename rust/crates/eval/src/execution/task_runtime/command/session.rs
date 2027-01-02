// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Retained command observers over the runtime-owned command generation.

use super::{
    CommandObservation, CommandRecord, CommandSettlementEvidence, CommandState, Duration,
    LocalBoxFuture, Rc, RuntimeState, SettlementCause, TaskRuntimeError, nanos, redact, timeout,
};

/// An observer of one runtime-owned session. Drop never kills a command.
pub struct TaskCommandSession {
    pub(super) record: Rc<CommandRecord>,
    pub(super) runtime: Rc<RuntimeState>,
}

impl TaskCommandSession {
    /// Stable command generation, including across canceled observations.
    pub fn command_id(&self) -> &str {
        &self.record.id
    }

    /// The deterministic per-session label the model sees, never the wire
    /// identity: the protocol nonce must not reach model-visible bytes.
    pub fn label(&self) -> u64 {
        self.record.label_seq
    }

    /// Whether this original generation received its protected Started handshake.
    /// Admission or a numeric terminal code alone does not establish CLI execution.
    pub fn has_started(&self) -> bool {
        self.record.is_started.get()
    }

    pub(super) async fn await_started(&self) -> Result<(), TaskRuntimeError> {
        loop {
            let changed = self.record.changed.notified();
            if self.runtime.resource.life.is_closed.get() {
                return Err(TaskRuntimeError::Closed);
            }
            if let Some(error) = self.record.error.get() {
                return Err(error);
            }
            if self.record.is_started.get() {
                return Ok(());
            }
            tokio::select! { _ = changed => {}, _ = self.runtime.resource.life.changed.notified() => {}, }
        }
    }

    /// Nonfatal bounded observation. Timeout returns Running without touching
    /// the remote command, transport writer, original deframer or slot.
    pub fn observe(
        &mut self,
        wait: Duration,
    ) -> LocalBoxFuture<'_, Result<CommandObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let deadline = self
                .runtime
                .resource
                .clock
                .now_ns()
                .saturating_add(nanos(wait.min(Duration::from_secs(60))));
            loop {
                let changed = self.record.changed.notified();
                if self.runtime.resource.life.is_closed.get() {
                    return Err(TaskRuntimeError::Closed);
                }
                if let Some(error) = self.record.error.get() {
                    return Err(error);
                }
                if self.record.terminal.get().is_some()
                    || self.runtime.resource.clock.now_ns() >= deadline
                {
                    return self.snapshot();
                }
                if timeout(
                    &self.runtime.resource.clock,
                    deadline.saturating_sub(self.runtime.resource.clock.now_ns()),
                    async {
                        tokio::select! { _ = changed => {}, _ = self.runtime.resource.life.changed.notified() => {}, }
                    },
                )
                .await
                .is_err()
                {
                    if let Some(error) = self.record.error.get() {
                        return Err(error);
                    }
                    return self.snapshot();
                }
            }
        })
    }

    /// Observe a diagnostic projection protecting known private task values.
    /// `observe` preserves task values for semantic consumers. The native tool
    /// adapter retains this protected view until its cut-aware persistence gate closes.
    /// Both views retain identical state, byte accounting and cancellation custody.
    pub fn observe_diagnostic(
        &mut self,
        wait: Duration,
    ) -> LocalBoxFuture<'_, Result<CommandObservation, TaskRuntimeError>> {
        Box::pin(async move {
            self.observe(wait).await?;
            let redactions = self
                .runtime
                .redactions
                .union(&self.runtime.diagnostic_redactions.borrow());
            self.snapshot_with(&redactions, false)
        })
    }

    /// Best-effort retained output after a command error, for failing the
    /// call without losing produced output (a mid-command helper death fails
    /// only that command). The state is the proven terminal or `Running`; the
    /// caller, never this snapshot, decides the reported disposition.
    pub fn partial_observation(
        &self,
        is_diagnostic: bool,
    ) -> Result<CommandObservation, TaskRuntimeError> {
        if is_diagnostic {
            let redactions = self
                .runtime
                .redactions
                .union(&self.runtime.diagnostic_redactions.borrow());
            self.snapshot_with(&redactions, false)
        } else {
            self.snapshot()
        }
    }

    /// Stop a live command's lineage, or consume an already proven normal exit.
    /// Settlement proves process disposition, not successful streamed input;
    /// callers must also observe the command to accept a transfer's result.
    pub fn settle(
        &mut self,
        remaining: Duration,
    ) -> LocalBoxFuture<'_, Result<CommandSettlementEvidence, TaskRuntimeError>> {
        Box::pin(self.settle_with(SettlementCause::Cancelled, remaining))
    }

    pub(super) async fn settle_with(
        &self,
        cause: SettlementCause,
        remaining: Duration,
    ) -> Result<CommandSettlementEvidence, TaskRuntimeError> {
        if self.runtime.resource.life.is_closed.get() {
            return Err(TaskRuntimeError::Closed);
        }
        if self.record.terminal.get().is_none() && self.record.stop_cause.get().is_none() {
            self.record.stop_cause.set(Some(cause));
            self.record.stop_changed.notify_one();
        }
        self.wait_terminal(remaining).await
    }

    /// Wait for original terminal, transport status and identity proof without
    /// requesting Stop. Timeout or cancellation retains the live command's custody.
    /// This proves disposition only; it does not waive incomplete streamed input.
    pub fn wait_terminal(
        &self,
        remaining: Duration,
    ) -> LocalBoxFuture<'_, Result<CommandSettlementEvidence, TaskRuntimeError>> {
        Box::pin(async move {
            timeout(
                &self.runtime.resource.clock,
                nanos(remaining),
                self.await_terminal(),
            )
            .await
            .map_err(|_| TaskRuntimeError::Deadline)?
        })
    }

    async fn await_terminal(&self) -> Result<CommandSettlementEvidence, TaskRuntimeError> {
        loop {
            let changed = self.record.changed.notified();
            if self.runtime.resource.life.is_closed.get() {
                return Err(TaskRuntimeError::Closed);
            }
            if let Some(state) = self.record.terminal.get() {
                return Ok(CommandSettlementEvidence {
                    identity: self.runtime.resource.identity.borrow().clone(),
                    command_id: self.record.id.clone(),
                    state,
                    output_loss: self.record.output_loss.get(),
                });
            }
            if let Some(error) = self.record.error.get() {
                return Err(error);
            }
            tokio::select! { _ = changed => {}, _ = self.runtime.resource.life.changed.notified() => {}, }
        }
    }

    fn snapshot(&self) -> Result<CommandObservation, TaskRuntimeError> {
        self.snapshot_with(&self.runtime.redactions, true)
    }

    fn snapshot_with(
        &self,
        redactions: &aiperf_core::model::exchange::redact::SecretValues,
        capture_cuts: bool,
    ) -> Result<CommandObservation, TaskRuntimeError> {
        let persistence = if capture_cuts {
            self.runtime.persistence_secrets.borrow().clone()
        } else {
            None
        };
        let stdout = self.record.stdout.borrow();
        let stderr = self.record.stderr.borrow();
        let is_terminal = self.record.terminal.get().is_some();
        // Authentic settlement does not close a known-lost stream's secret edge.
        // Qualify each stream independently for diagnostics and semantic cut custody.
        let loss = self.record.output_loss.get();
        Ok(CommandObservation {
            stdout: redact(
                &stdout,
                redactions,
                is_terminal && !loss.stdout,
                persistence.as_ref().map(|scope| (scope, self.command_id())),
            )?,
            stderr: redact(
                &stderr,
                redactions,
                is_terminal && !loss.stderr,
                persistence.as_ref().map(|scope| (scope, self.command_id())),
            )?,
            raw_output_bytes: stdout
                .observed_bytes()
                .saturating_add(stderr.observed_bytes()),
            is_truncated: stdout.omitted_bytes() > 0 || stderr.omitted_bytes() > 0,
            state: self.record.terminal.get().unwrap_or(CommandState::Running),
        })
    }

    // Queue reservation is cancellation-safe; the record retains the sender.
    async fn send_protocol_input(
        &mut self,
        frame: Option<&[u8]>,
        deadline: Duration,
    ) -> Result<(), TaskRuntimeError> {
        if frame
            .is_some_and(|bytes| bytes.len() > crate::model::wire::task::protocol::MAX_FRAME_BYTES)
        {
            return Err(TaskRuntimeError::Admission);
        }
        let stdin = self
            .record
            .protocol_stdin
            .as_ref()
            .ok_or(TaskRuntimeError::Admission)?;
        if self.runtime.resource.life.is_closed.get() {
            return Err(TaskRuntimeError::Closed);
        }
        if frame.is_some()
            && self
                .runtime
                .resource
                .life
                .custody_is_faulted
                .as_ref()
                .is_some_and(|fault| fault.get())
        {
            return Err(TaskRuntimeError::Uncertain);
        }
        if self.record.is_protocol_stdin_closed.get() {
            return Err(TaskRuntimeError::Admission);
        }
        if let Some(error) = self.record.error.get() {
            return Err(error);
        }
        if self.record.terminal.get().is_some() {
            if frame.is_none() && self.record.stdin_complete.get() {
                self.record.is_protocol_stdin_closed.set(true);
                return Ok(());
            }
            return Err(TaskRuntimeError::Admission);
        }
        if self.record.stop_cause.get().is_some() {
            return Err(TaskRuntimeError::Admission);
        }
        if frame.is_some_and(<[u8]>::is_empty) {
            return Ok(());
        }
        if deadline.is_zero() {
            return Err(TaskRuntimeError::Deadline);
        }
        let expires = self
            .runtime
            .resource
            .clock
            .now_ns()
            .saturating_add(nanos(deadline));
        let closed = self.runtime.resource.life.changed.notified();
        let permit = timeout(
            &self.runtime.resource.clock,
            expires.saturating_sub(self.runtime.resource.clock.now_ns()),
            async {
                tokio::select! {
                    biased;
                    _ = closed => Err(TaskRuntimeError::Closed),
                    permit = stdin.reserve() => permit.map_err(|_| TaskRuntimeError::Transport),
                }
            },
        )
        .await
        .map_err(|_| TaskRuntimeError::Deadline)??;
        if self.runtime.resource.life.is_closed.get() {
            return Err(TaskRuntimeError::Closed);
        }
        if frame.is_some()
            && self
                .runtime
                .resource
                .life
                .custody_is_faulted
                .as_ref()
                .is_some_and(|fault| fault.get())
        {
            return Err(TaskRuntimeError::Uncertain);
        }
        if self.record.is_protocol_stdin_closed.get() {
            return Err(TaskRuntimeError::Admission);
        }
        if let Some(error) = self.record.error.get() {
            return Err(error);
        }
        if self.record.terminal.get().is_some() {
            if frame.is_none() && self.record.stdin_complete.get() {
                self.record.is_protocol_stdin_closed.set(true);
                return Ok(());
            }
            return Err(TaskRuntimeError::Admission);
        }
        if self.record.stop_cause.get().is_some() {
            return Err(TaskRuntimeError::Admission);
        }
        if self.runtime.resource.clock.now_ns() >= expires {
            return Err(TaskRuntimeError::Deadline);
        }
        let sequence = self
            .record
            .protocol_queued
            .get()
            .checked_add(1)
            .ok_or(TaskRuntimeError::Admission)?;
        let bytes = frame.map(<[u8]>::to_vec);
        if frame.is_none() {
            self.record.is_protocol_stdin_closed.set(true);
        }
        self.record.protocol_queued.set(sequence);
        self.record.stdin_complete.set(false);
        permit.send(bytes);
        timeout(
            &self.runtime.resource.clock,
            expires.saturating_sub(self.runtime.resource.clock.now_ns()),
            async {
                loop {
                    let changed = self.record.changed.notified();
                    if self.runtime.resource.life.is_closed.get() {
                        return Err(TaskRuntimeError::Closed);
                    }
                    if self.record.protocol_sent.get() >= sequence {
                        return Ok(());
                    }
                    if let Some(error) = self.record.error.get().or(self.record.writer_error.get())
                    {
                        return Err(error);
                    }
                    if self.record.terminal.get().is_some()
                        || self.record.stop_cause.get().is_some()
                    {
                        return Err(TaskRuntimeError::Uncertain);
                    }
                    tokio::select! { _ = changed => {}, _ = self.runtime.resource.life.changed.notified() => {}, }
                }
            },
        )
        .await
        .map_err(|_| TaskRuntimeError::Deadline)?
    }

    /// Write one bounded child-data chunk through the original command writer.
    /// Reservation cancellation sends nothing; after commitment, cancellation
    /// retains delivery uncertainty and custody without retrying the chunk.
    pub async fn write_stdin(
        &mut self,
        frame: &[u8],
        deadline: Duration,
    ) -> Result<(), TaskRuntimeError> {
        self.send_protocol_input(Some(frame), deadline).await
    }

    /// Close child stdin once, retaining helper custody through writer proof.
    /// A proven terminal with all input delivered needs no additional wire EOF.
    pub async fn close_stdin(&mut self, deadline: Duration) -> Result<(), TaskRuntimeError> {
        self.send_protocol_input(None, deadline).await
    }

    /// Read bounded raw child stdout without merging or redaction.
    /// Empty bytes mean proven command completion, never transport EOF.
    /// Buffer overflow fails closed without blocking the original settlement driver.
    pub fn read_stdout(
        &mut self,
        wait: Duration,
    ) -> LocalBoxFuture<'_, Result<Vec<u8>, TaskRuntimeError>> {
        Box::pin(async move {
            let deadline = self
                .runtime
                .resource
                .clock
                .now_ns()
                .saturating_add(nanos(wait.min(Duration::from_secs(60))));
            loop {
                let changed = self.record.changed.notified();
                if self.runtime.resource.life.is_closed.get() {
                    return Err(TaskRuntimeError::Closed);
                }
                if let Some(error) = self.record.error.get() {
                    return Err(error);
                }
                {
                    let mut output = self
                        .record
                        .protocol_stdout
                        .as_ref()
                        .ok_or(TaskRuntimeError::Admission)?
                        .borrow_mut();
                    let output = output.as_mut().map_err(|error| *error)?;
                    if output.observed_bytes() != 0 {
                        return Ok(std::mem::take(output).retained());
                    }
                }
                if self.record.terminal.get().is_some() {
                    return Ok(Vec::new());
                }
                if self.runtime.resource.clock.now_ns() >= deadline {
                    return Err(TaskRuntimeError::Deadline);
                }
                if timeout(
                    &self.runtime.resource.clock,
                    deadline.saturating_sub(self.runtime.resource.clock.now_ns()),
                    async {
                        tokio::select! { _ = changed => {}, _ = self.runtime.resource.life.changed.notified() => {}, }
                    },
                )
                .await
                .is_err()
                {
                    if let Some(error) = self.record.error.get() {
                        return Err(error);
                    }
                    return Err(TaskRuntimeError::Deadline);
                }
            }
        })
    }
}
