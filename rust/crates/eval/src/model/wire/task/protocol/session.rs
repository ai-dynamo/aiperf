// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Response sequencing and incremental bounded framing, without authority tokens.

use super::transfer::{end, get_u64, validate_members, versioned};
use super::*;

/// Protected supervisor observation of dropped frames or an undrained tail.
/// This is independent of authentic process settlement and never inferred from exit codes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CommandOutputLoss {
    /// Stdout was dropped or not proven completely drained.
    pub stdout: bool,
    /// Stderr was dropped or not proven completely drained.
    pub stderr: bool,
}
impl CommandOutputLoss {
    /// No protected stream-loss observation was made.
    pub fn is_empty(self) -> bool {
        !self.stdout && !self.stderr
    }
    /// Encode exactly one nonempty stream-loss mask.
    pub fn encode(self) -> Result<Vec<u8>, ProtocolError> {
        let mask = u8::from(self.stdout) | (u8::from(self.stderr) << 1);
        if mask == 0 {
            return Err(ProtocolError::InvalidFrame);
        }
        Ok(vec![mask])
    }
    /// Reject empty, unknown-bit or trailing loss dispositions.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        if bytes.len() != 1 || bytes[0] == 0 || bytes[0] & !3 != 0 {
            return Err(ProtocolError::InvalidFrame);
        }
        Ok(Self {
            stdout: bytes[0] & 1 != 0,
            stderr: bytes[0] & 2 != 0,
        })
    }
}

/// Birth-bound supervisor and leader handshake echoed before any authored output.
#[derive(Clone, Eq, PartialEq)]
pub struct StartedIdentity {
    /// Exact task nonce from Start.
    pub task: String,
    /// Exact command nonce from Start.
    pub command: String,
    /// Supervisor PID in the task namespace.
    pub supervisor_pid: u32,
    /// Supervisor kernel start-time ticks.
    pub supervisor_start: u64,
    /// Authored leader PID in the task namespace.
    pub leader_pid: u32,
    /// Authored leader kernel start-time ticks.
    pub leader_start: u64,
}
impl fmt::Debug for StartedIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StartedIdentity")
            .field("supervisor_pid", &self.supervisor_pid)
            .field("leader_pid", &self.leader_pid)
            .finish_non_exhaustive()
    }
}
impl StartedIdentity {
    /// Encode a versioned nonzero, distinct-process birth handshake.
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        if self.task.is_empty()
            || self.task.len() > 256
            || self.command.is_empty()
            || self.command.len() > 256
            || self.task.contains('\0')
            || self.command.contains('\0')
            || self.supervisor_pid == 0
            || self.leader_pid == 0
            || self.supervisor_pid == self.leader_pid
            || self.supervisor_start == 0
            || self.leader_start == 0
            || self.leader_start < self.supervisor_start
        {
            return Err(ProtocolError::InvalidRequest);
        }
        let mut out = VERSION.to_be_bytes().to_vec();
        put_string(&mut out, &self.task)?;
        put_string(&mut out, &self.command)?;
        put_u32(&mut out, self.supervisor_pid);
        out.extend_from_slice(&self.supervisor_start.to_be_bytes());
        put_u32(&mut out, self.leader_pid);
        out.extend_from_slice(&self.leader_start.to_be_bytes());
        Ok(out)
    }
    /// Decode exactly one handshake, without trusting a transport exit code.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        let mut input = versioned(bytes)?;
        let identity = Self {
            task: input.string()?,
            command: input.string()?,
            supervisor_pid: input.u32()?,
            supervisor_start: get_u64(&mut input)?,
            leader_pid: input.u32()?,
            leader_start: get_u64(&mut input)?,
        };
        end(&input)?;
        identity.encode()?;
        Ok(identity)
    }
}

/// Validated observations only. None of these values is runtime authority evidence.
#[derive(Eq, PartialEq)]
pub enum SessionEvent {
    /// Exact matching birth handshake.
    Started(StartedIdentity),
    /// Authored stdout bytes.
    Stdout(Vec<u8>),
    /// Authored stderr bytes.
    Stderr(Vec<u8>),
    /// Protected output-tail loss, never process termination or transfer completion.
    OutputIncomplete(CommandOutputLoss),
    /// Ordinary drained leader completion.
    Exited(u32),
    /// Explicit live-lineage settlement; caller must also prove Stop custody.
    Settled(u32),
    /// Declared transfer inventory.
    Members(Vec<TransferMember>),
    /// Transfer bytes in declared inventory order.
    TransferData(Vec<u8>),
    /// Pre-activation numeric identity lookup result.
    Resolved(ResolvedUser),
    /// Nonterminal creation readiness; the original helper still holds root custody.
    PrivateRootReady,
    /// Explicit successful transfer completion.
    TransferComplete,
    /// Content-free failure, never successful completion.
    Failed,
}
impl fmt::Debug for SessionEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Started(_) => "Started",
            Self::Stdout(_) => "Stdout",
            Self::Stderr(_) => "Stderr",
            Self::OutputIncomplete(_) => "OutputIncomplete",
            Self::Exited(_) => "Exited",
            Self::Settled(_) => "Settled",
            Self::Members(_) => "Members",
            Self::TransferData(_) => "TransferData",
            Self::Resolved(_) => "Resolved",
            Self::PrivateRootReady => "PrivateRootReady",
            Self::TransferComplete => "TransferComplete",
            Self::Failed => "Failed",
        };
        f.write_str(name)
    }
}

enum Operation {
    Command { task: String, command: String },
    Install,
    PrivateRoot,
    Export,
    Resolve,
}

/// Fail-closed per-operation response validator. EOF is not completion.
/// The runtime separately checks transport status and exact resource incarnation.
pub struct SessionValidator {
    operation: Operation,
    started: bool,
    terminal: bool,
    failed: bool,
    refused: bool,
    has_output_loss: bool,
    has_manifest: bool,
    has_data: bool,
    members: Vec<TransferMember>,
    expected: u64,
    received: u64,
}
impl SessionValidator {
    fn new(operation: Operation) -> Self {
        Self {
            operation,
            started: false,
            terminal: false,
            failed: false,
            refused: false,
            has_output_loss: false,
            has_manifest: false,
            has_data: false,
            members: Vec::new(),
            expected: 0,
            received: 0,
        }
    }
    /// Expect this exact task and command nonce before output or completion.
    pub fn command(task: String, command: String) -> Self {
        Self::new(Operation::Command { task, command })
    }
    /// Expect only an explicit install completion response.
    pub fn install() -> Self {
        Self::new(Operation::Install)
    }
    /// Expect one nonterminal root readiness, then original-stream retirement.
    pub fn private_root() -> Self {
        Self::new(Operation::PrivateRoot)
    }
    /// Expect inventories, exactly declared bytes, and explicit completion.
    pub fn export() -> Self {
        Self::new(Operation::Export)
    }
    /// Expect exactly one pre-activation lookup response.
    pub fn resolve() -> Self {
        Self::new(Operation::Resolve)
    }
    /// True only after successful terminal validation, and false after any error.
    pub fn is_terminal(&self) -> bool {
        self.terminal && !self.failed && !self.refused
    }
    /// A content-free export refusal, never successful transfer evidence.
    /// Any subsequent frame poisons this observation.
    pub fn is_refused(&self) -> bool {
        self.refused && !self.failed
    }
    /// Consume one complete frame; an error permanently poisons the validator.
    pub fn accept(&mut self, frame: Frame) -> Result<SessionEvent, ProtocolError> {
        let result = self.accept_inner(frame);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn accept_inner(&mut self, frame: Frame) -> Result<SessionEvent, ProtocolError> {
        if self.terminal || self.failed {
            return Err(ProtocolError::InvalidFrame);
        }
        let length = u32::try_from(frame.payload.len()).map_err(|_| ProtocolError::Limit)?;
        let mut header = [0; HEADER_BYTES];
        header[0] = frame.kind as u8;
        header[1..].copy_from_slice(&length.to_be_bytes());
        decode_header(header)?;
        if frame.kind == FrameKind::Failed && matches!(self.operation, Operation::Export) {
            self.terminal = true;
            self.refused = true;
            return Ok(SessionEvent::Failed);
        }
        match &self.operation {
            Operation::Command { task, command } => match frame.kind {
                FrameKind::Started if !self.started => {
                    let identity = StartedIdentity::decode(&frame.payload)?;
                    if &identity.task != task || &identity.command != command {
                        return Err(ProtocolError::InvalidFrame);
                    }
                    self.started = true;
                    Ok(SessionEvent::Started(identity))
                }
                FrameKind::Stdout if self.started && !self.has_output_loss => {
                    Ok(SessionEvent::Stdout(frame.payload))
                }
                FrameKind::Stderr if self.started && !self.has_output_loss => {
                    Ok(SessionEvent::Stderr(frame.payload))
                }
                FrameKind::OutputIncomplete if self.started && !self.has_output_loss => {
                    let loss = CommandOutputLoss::decode(&frame.payload)?;
                    self.has_output_loss = true;
                    Ok(SessionEvent::OutputIncomplete(loss))
                }
                FrameKind::Exited | FrameKind::Settled if self.started => {
                    let p = frame.payload;
                    let code = u32::from_be_bytes([p[0], p[1], p[2], p[3]]);
                    if code > 255 {
                        return Err(ProtocolError::InvalidFrame);
                    }
                    self.terminal = true;
                    Ok(if frame.kind == FrameKind::Exited {
                        SessionEvent::Exited(code)
                    } else {
                        SessionEvent::Settled(code)
                    })
                }
                _ => Err(ProtocolError::InvalidFrame),
            },
            Operation::PrivateRoot => match frame.kind {
                FrameKind::PrivateRootReady if !self.started => {
                    self.started = true;
                    Ok(SessionEvent::PrivateRootReady)
                }
                FrameKind::TransferComplete if self.started => {
                    self.terminal = true;
                    Ok(SessionEvent::TransferComplete)
                }
                _ => Err(ProtocolError::InvalidFrame),
            },
            Operation::Install if frame.kind == FrameKind::TransferComplete => {
                self.terminal = true;
                Ok(SessionEvent::TransferComplete)
            }
            Operation::Resolve if frame.kind == FrameKind::Resolved => {
                let user = ResolvedUser::decode(&frame.payload)?;
                self.terminal = true;
                Ok(SessionEvent::Resolved(user))
            }
            Operation::Export => match frame.kind {
                FrameKind::TransferManifest if !self.has_data => {
                    let members = decode_members(&frame.payload)?;
                    self.members
                        .try_reserve(members.len())
                        .map_err(|_| ProtocolError::Limit)?;
                    for member in &members {
                        let mut path = String::new();
                        path.try_reserve_exact(member.path.len())
                            .map_err(|_| ProtocolError::Limit)?;
                        path.push_str(&member.path);
                        self.members.push(TransferMember { path, ..*member });
                    }
                    validate_members(&self.members)?;
                    self.expected = self.members.iter().try_fold(0u64, |n, m| {
                        n.checked_add(m.length).ok_or(ProtocolError::Limit)
                    })?;
                    self.has_manifest = true;
                    Ok(SessionEvent::Members(members))
                }
                FrameKind::TransferData if self.has_manifest && !frame.payload.is_empty() => {
                    self.has_data = true;
                    self.received = self
                        .received
                        .checked_add(frame.payload.len() as u64)
                        .ok_or(ProtocolError::Limit)?;
                    if self.received > self.expected {
                        return Err(ProtocolError::InvalidFrame);
                    }
                    Ok(SessionEvent::TransferData(frame.payload))
                }
                FrameKind::TransferComplete
                    if self.has_manifest && self.received == self.expected =>
                {
                    self.terminal = true;
                    Ok(SessionEvent::TransferComplete)
                }
                _ => Err(ProtocolError::InvalidFrame),
            },
            _ => Err(ProtocolError::InvalidFrame),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn started_command() -> SessionValidator {
        let mut validator = SessionValidator::command("task".into(), "command".into());
        let started = StartedIdentity {
            task: "task".into(),
            command: "command".into(),
            supervisor_pid: 1,
            supervisor_start: 1,
            leader_pid: 2,
            leader_start: 2,
        };
        validator
            .accept(Frame {
                kind: FrameKind::Started,
                payload: started.encode().unwrap(),
            })
            .unwrap();
        validator
    }

    #[test]
    fn protected_output_loss_is_exact_nonterminal_and_independent_of_exit_code() {
        for mask in [1, 2, 3] {
            let mut validator = started_command();
            let loss = CommandOutputLoss::decode(&[mask]).unwrap();
            assert_eq!(
                validator
                    .accept(Frame {
                        kind: FrameKind::OutputIncomplete,
                        payload: vec![mask]
                    })
                    .unwrap(),
                SessionEvent::OutputIncomplete(loss)
            );
            assert!(!validator.is_terminal());
            assert_eq!(
                validator
                    .accept(Frame {
                        kind: FrameKind::Exited,
                        payload: 127u32.to_be_bytes().to_vec()
                    })
                    .unwrap(),
                SessionEvent::Exited(127)
            );
            assert!(validator.is_terminal());
        }
        for payload in [vec![], vec![0], vec![4], vec![255], vec![1, 2]] {
            assert!(CommandOutputLoss::decode(&payload).is_err());
            assert!(
                started_command()
                    .accept(Frame {
                        kind: FrameKind::OutputIncomplete,
                        payload
                    })
                    .is_err()
            );
        }
    }

    #[test]
    fn authored_loss_looking_bytes_remain_opaque_stdout() {
        let mut encoded = Vec::new();
        write_frame(&mut encoded, FrameKind::OutputIncomplete, &[1]).unwrap();
        let mut validator = started_command();
        assert_eq!(
            validator
                .accept(Frame {
                    kind: FrameKind::Stdout,
                    payload: encoded.clone()
                })
                .unwrap(),
            SessionEvent::Stdout(encoded)
        );
        assert_eq!(
            validator
                .accept(Frame {
                    kind: FrameKind::Exited,
                    payload: 137u32.to_be_bytes().to_vec()
                })
                .unwrap(),
            SessionEvent::Exited(137)
        );
        assert!(validator.is_terminal());
    }

    #[test]
    fn output_loss_cannot_precede_started_repeat_or_admit_more_output() {
        let loss = || Frame {
            kind: FrameKind::OutputIncomplete,
            payload: vec![1],
        };
        assert!(
            SessionValidator::command("task".into(), "command".into())
                .accept(loss())
                .is_err()
        );
        assert!(SessionValidator::export().accept(loss()).is_err());
        for next in [
            loss(),
            Frame {
                kind: FrameKind::Stdout,
                payload: b"later".to_vec(),
            },
            Frame {
                kind: FrameKind::Stderr,
                payload: b"later".to_vec(),
            },
        ] {
            let mut validator = started_command();
            validator.accept(loss()).unwrap();
            assert!(validator.accept(next).is_err());
            assert!(!validator.is_terminal());
        }
    }

    #[test]
    fn export_refusal_is_not_success_and_trailing_frames_poison_it() {
        let mut validator = SessionValidator::export();
        assert_eq!(
            validator
                .accept(Frame {
                    kind: FrameKind::Failed,
                    payload: vec![]
                })
                .unwrap(),
            SessionEvent::Failed
        );
        assert!(validator.is_refused());
        assert!(!validator.is_terminal());
        assert!(
            validator
                .accept(Frame {
                    kind: FrameKind::TransferComplete,
                    payload: vec![]
                })
                .is_err()
        );
        assert!(!validator.is_refused());
        let mut validator = SessionValidator::export();
        assert!(
            validator
                .accept(Frame {
                    kind: FrameKind::Failed,
                    payload: vec![1]
                })
                .is_err()
        );
        assert!(!validator.is_refused());
    }
}
