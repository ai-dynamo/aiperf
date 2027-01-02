// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! One retained deframer and independent writer/diagnostic pumps per command.

use tokio::io::AsyncReadExt;

use crate::model::wire::task::protocol::{
    self as task_protocol, CommandRequest, FrameKind, InstallRequest, SessionEvent,
    SessionValidator,
};
use crate::model::wire::task::runtime::{
    CommandState, HelperMode, SettlementCause, TaskRuntimeError,
};

use super::super::{
    HelperTransport, LocalWriter,
    transport::{Pump, drain_diagnostics, read_frame, send_frame},
};
use super::{CommandRecord, LocalReader, Rc, RuntimeState, Slot, deadlines::CommandDeadlines};

pub(super) async fn drive_command(
    runtime: &Rc<RuntimeState>,
    record: &Rc<CommandRecord>,
    request: CommandRequest,
    payload: Vec<u8>,
    stdin: LocalReader,
    deadlines: CommandDeadlines,
    staging: Option<(InstallRequest, LocalReader)>,
) -> Result<(), TaskRuntimeError> {
    verify_identity(runtime).await?;
    if let Some(binding) = &record.root_binding {
        binding.verify(runtime).await?;
    }
    if let Some((request, input)) = staging {
        record.needs_reconciliation.set(true);
        super::transfer::install_operation(&runtime.resource, request, input).await?;
        record.needs_reconciliation.set(false);
    }
    if deadlines.is_expired() {
        return Err(TaskRuntimeError::Deadline);
    }
    if record.stop_cause.get().is_some() {
        return Err(TaskRuntimeError::Uncertain);
    }
    let identity = runtime.resource.identity.borrow().clone();
    let transport = runtime
        .resource
        .mechanism
        .open_helper_stream(&identity, HelperMode::CommandV2)
        .await?;
    // The mechanism attaches without its own inspect pair (the exec addresses
    // the exact pinned generation), so this post-attach proof is the only
    // check that the generation did not change while the stream opened; it
    // refuses the start before any frame reaches a suspect container.
    verify_identity(runtime).await?;
    if let Some(binding) = &record.root_binding {
        binding.verify(runtime).await?;
    }
    // The exec addressed the snapshot generation: if the attach's own proof
    // adopted a recreate, the binding changed — never send Start to the
    // superseded generation and never attribute this command to the adopted
    // identity (the slot stays NotStarted, so no lineage fence is needed).
    // A followed restart never moves the identity and cannot reach this
    // branch; an unchained foreign generation failed closed inside the proof.
    if *runtime.resource.identity.borrow() != identity {
        return Err(TaskRuntimeError::Transport);
    }
    // Stamp the generation the helper was PROVEN running in: a restart
    // transition invalidates this lineage only when adopted after this
    // proof. A restart adopted before or during the attach's own proof says
    // nothing about this helper, and a fresh proof supersedes any stale death
    // mark from an earlier helper of this record.
    record
        .attached_epoch
        .set(Some(runtime.resource.restart_epoch.get()));
    record.attached_generation.replace(Some((
        identity.generation.clone(),
        identity.container_generation.clone(),
    )));
    record.lineage_dead.set(false);
    if deadlines.is_expired() {
        return Err(TaskRuntimeError::Deadline);
    }
    if record.stop_cause.get().is_some() {
        return Err(TaskRuntimeError::Uncertain);
    }
    let HelperTransport {
        input,
        mut output,
        stderr,
        mut completion,
        custody,
    } = transport;
    let _custody = custody;
    let _diagnostics = Pump(tokio::task::spawn_local(drain_diagnostics(stderr)));
    let owned_record = record.clone();
    let protocol_input = record.protocol_input.borrow_mut().take();
    let _writer = Pump(tokio::task::spawn_local(async move {
        if let Err(error) =
            write_command(input, payload, stdin, protocol_input, &owned_record).await
        {
            // Write loss is uncertain until the reader proves terminal/status and
            // exact identity. Only the reader/driver publishes observer errors;
            // an in-flight observer must not fail before that proof can land.
            if owned_record.slot.get() != Slot::Terminal {
                owned_record.writer_error.set(Some(error));
                owned_record.slot.set(Slot::Uncertain);
                owned_record.changed.notify_waiters();
            }
        }
    }));
    let mut validator = SessionValidator::command(request.task.clone(), request.command.clone());
    let mut terminal = None;
    let mut deadline_sent = false;
    loop {
        // A byte stream may stay ready forever without yielding on its own.
        // Let the Stop writer and close owner run even under sustained output.
        tokio::task::consume_budget().await;
        let next_frame = read_frame(&mut output);
        tokio::pin!(next_frame);
        let frame = loop {
            let closed = runtime.resource.life.changed.notified();
            if runtime.resource.life.is_closed.get() {
                return Err(TaskRuntimeError::Closed);
            }
            if !deadline_sent && deadlines.is_expired() {
                deadline_sent = true;
                if record.stop_cause.get().is_none() {
                    record.stop_cause.set(Some(SettlementCause::Deadline));
                    record.stop_changed.notify_one();
                }
            }
            tokio::select! {
                biased;
                _ = closed => return Err(TaskRuntimeError::Closed),
                _ = deadlines.wait(), if !deadline_sent => {
                        deadline_sent = true;
                        if record.stop_cause.get().is_none() {
                            record.stop_cause.set(Some(SettlementCause::Deadline));
                            record.stop_changed.notify_one();
                        }
                    },
                frame = &mut next_frame => break frame?,
            }
        };
        let Some(frame) = frame else {
            break;
        };
        match validator
            .accept(frame)
            .map_err(|_| TaskRuntimeError::Protocol)?
        {
            SessionEvent::Started(_) => {
                record.is_started.set(true);
                if record.stop_cause.get().is_none() {
                    record.slot.set(Slot::Running);
                }
                record.changed.notify_waiters();
            }
            SessionEvent::Stdout(bytes) => {
                let raw_ok = record
                    .raw_stdout
                    .as_ref()
                    .is_none_or(|raw| raw.borrow_mut().push(&bytes));
                let protocol_ok = record.protocol_stdout.as_ref().is_none_or(|slot| {
                    let mut slot = slot.borrow_mut();
                    match slot.as_mut() {
                        Ok(stream)
                            if stream.observed_bytes().saturating_add(bytes.len() as u64)
                                <= (crate::execution::contracts::RetainedOutputStream::HEAD_BYTES
                                    + crate::execution::contracts::RetainedOutputStream::TAIL_BYTES)
                                    as u64 =>
                        {
                            stream.push(&bytes);
                            true
                        }
                        _ => {
                            *slot = Err(TaskRuntimeError::Transport);
                            false
                        }
                    }
                });
                if !(raw_ok && protocol_ok) && record.stop_cause.get().is_none() {
                    // Keep the original deframer and terminal custody alive
                    // after a sink failure; Stop must settle before release.
                    record.stop_cause.set(Some(SettlementCause::Cancelled));
                    record.stop_changed.notify_one();
                }
                record.stdout.borrow_mut().push(&bytes);
                if record.protocol_stdout.is_some() {
                    record.changed.notify_waiters();
                }
            }
            SessionEvent::Stderr(bytes) => {
                let raw_failed = record.raw_stdout.as_ref().is_some_and(|raw| {
                    let mut raw = raw.borrow_mut();
                    raw.includes_stderr && !raw.push(&bytes)
                });
                if raw_failed && record.stop_cause.get().is_none() {
                    record.stop_cause.set(Some(SettlementCause::Cancelled));
                    record.stop_changed.notify_one();
                }
                record.stderr.borrow_mut().push(&bytes);
            }
            SessionEvent::OutputIncomplete(loss) => {
                record.output_loss.set(loss);
                if loss.stdout
                    && let Some(stream) = &record.protocol_stdout
                {
                    *stream.borrow_mut() = Err(TaskRuntimeError::Transport);
                }
            }
            SessionEvent::Exited(code) => {
                terminal = Some(CommandState::Exited {
                    exit_code: code as i32,
                })
            }
            SessionEvent::Settled(code) => {
                terminal = Some(CommandState::Settled {
                    exit_code: code as i32,
                    cause: record.stop_cause.get().ok_or(TaskRuntimeError::Protocol)?,
                })
            }
            _ => return Err(TaskRuntimeError::Protocol),
        }
    }
    if !validator.is_terminal() {
        return Err(TaskRuntimeError::Uncertain);
    }
    let terminal = terminal.ok_or(TaskRuntimeError::Uncertain)?;
    let closed = runtime.resource.life.changed.notified();
    let status = tokio::select! {
        biased;
        status = completion.as_mut() => status?,
        _ = closed => return Err(TaskRuntimeError::Closed),
    };
    if !status.is_success {
        return Err(TaskRuntimeError::Transport);
    }
    verify_identity(runtime).await?;
    if let Some(binding) = &record.root_binding {
        binding.verify(runtime).await?;
    }
    // Protected terminal/status/identity outrank a late transport EPIPE, never
    // a source failure or a streamed upload that did not reach wire EOF. Retain
    // the true terminal even when transfer success must be refused.
    let protocol_failed = record
        .protocol_stdout
        .as_ref()
        .is_some_and(|output| output.borrow().is_err());
    record.error.set(
        (!record.stdin_complete.get() || protocol_failed).then_some(TaskRuntimeError::Transport),
    );
    record.writer_error.set(None);
    record.terminal.set(Some(terminal));
    record.slot.set(Slot::Terminal);
    record.changed.notify_waiters();
    Ok(())
}

/// Central command/transfer-path identity gate. Restart-following (Harbor
/// parity): when the mechanism observes the same container generation under a
/// moved start generation it has already re-bound its exec target and reports
/// the transition here; the runtime commits the custody evidence and adopts
/// the re-bound identity, then the current command proceeds. A recreate that
/// chains from the retained pin exactly (an authority-resolved re-resolve) is
/// journaled and adopted the same way — a command whose attach proof adopts
/// one never starts on the superseded generation (see drive_command); only
/// an unproven foreign generation fails closed as `Identity`, ending the
/// session as container loss. A same-identity target that is transiently not
/// ready (a stop or the down window of a restart) is not an identity loss —
/// the command fails naturally and the next command re-validates.
pub(super) async fn verify_identity(runtime: &RuntimeState) -> Result<(), TaskRuntimeError> {
    verify_identity_resource(&runtime.resource).await
}

/// The identity gate over the resource state alone, for transfer paths that
/// hold the resource rather than a runtime view.
pub(super) async fn verify_identity_resource(
    resource: &super::TaskResourceState,
) -> Result<(), TaskRuntimeError> {
    if resource.life.is_closed.get() {
        return Err(TaskRuntimeError::Closed);
    }
    let retained = resource.identity.borrow().clone();
    let observed = resource.mechanism.inspect(&retained).await?;
    resource.adopt_observed_transition(&retained, &observed)?;
    if !observed.is_ready {
        return Err(TaskRuntimeError::Transport);
    }
    Ok(())
}

async fn write_command(
    mut input: LocalWriter,
    payload: Vec<u8>,
    mut stdin: LocalReader,
    mut protocol_input: Option<tokio::sync::mpsc::Receiver<Option<Vec<u8>>>>,
    record: &CommandRecord,
) -> Result<(), TaskRuntimeError> {
    record.needs_reconciliation.set(true);
    send_frame(&mut input, FrameKind::Start, &payload).await?;
    let mut is_stopped = false;
    // One bounded chunk owns backpressure; the input is never collected whole.
    let mut chunk = vec![0; task_protocol::MAX_FRAME_BYTES];
    let is_protocol = protocol_input.is_some();
    loop {
        tokio::task::consume_budget().await;
        let stop = record.stop_changed.notified();
        if send_stop(&mut input, record, &mut is_stopped).await? {
            break;
        }
        let count = tokio::select! {
            biased;
            _ = stop => continue,
            message = async {
                match protocol_input.as_mut() {
                    Some(input) => input.recv().await,
                    None => std::future::pending().await,
                }
            }, if is_protocol => match message {
                Some(Some(bytes)) if bytes.is_empty() => continue,
                Some(Some(bytes)) => {
                    chunk = bytes;
                    Ok(chunk.len())
                }
                Some(None) => Ok(0),
                None => Err(std::io::Error::other("protocol input closed without explicit EOF")),
            },
            count = stdin.read(&mut chunk), if !is_protocol => count,
        };
        match count {
            Ok(0) => break,
            Ok(count) => {
                send_frame(&mut input, FrameKind::Stdin, &chunk[..count]).await?;
                if is_protocol {
                    record.protocol_sent.set(
                        record
                            .protocol_sent
                            .get()
                            .checked_add(1)
                            .ok_or(TaskRuntimeError::Protocol)?,
                    );
                    record
                        .stdin_complete
                        .set(record.protocol_sent.get() == record.protocol_queued.get());
                    record.changed.notify_waiters();
                }
            }
            Err(_) => {
                record.stdin_complete.set(false);
                // Never send EOF for a failed producer: the child could accept
                // a truncated archive and exit zero. Stop via existing custody.
                if record.stop_cause.get().is_none() {
                    record.stop_cause.set(Some(SettlementCause::Cancelled));
                }
                send_stop(&mut input, record, &mut is_stopped).await?;
                break;
            }
        }
    }
    // A stopped command takes its child's stdin directly; the wire EOF is dead.
    if !is_stopped {
        send_frame(&mut input, FrameKind::StdinEof, &[]).await?;
        if is_protocol {
            record.protocol_sent.set(
                record
                    .protocol_sent
                    .get()
                    .checked_add(1)
                    .ok_or(TaskRuntimeError::Protocol)?,
            );
        }
        record.stdin_complete.set(true);
        record.changed.notify_waiters();
    }
    loop {
        let stop = record.stop_changed.notified();
        send_stop(&mut input, record, &mut is_stopped).await?;
        if is_stopped {
            // Retain the enclosing transport writer until terminal/status proof;
            // dropping it can close a Kubernetes websocket prematurely.
            std::future::pending::<()>().await;
        }
        stop.await;
    }
}

async fn send_stop(
    input: &mut LocalWriter,
    record: &CommandRecord,
    is_stopped: &mut bool,
) -> Result<bool, TaskRuntimeError> {
    if record.stop_cause.get().is_some() && !*is_stopped {
        send_frame(input, FrameKind::Stop, &[]).await?;
        *is_stopped = true;
        record.slot.set(Slot::Settling);
    }
    Ok(*is_stopped)
}
