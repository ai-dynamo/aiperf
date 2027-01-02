// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Bounded binary protocol between the shared task runtime and its static helper.
//!
//! This module deliberately uses only the standard library: the standalone Linux
//! helper compiles this same source, without a task-image loader or JSON parser.
//! Frames are never written by authored processes; the supervisor frames their
//! separate output pipes. A terminal frame is an observation, not an authority token.

use std::{
    collections::BTreeMap,
    fmt,
    io::{self, Read, Write},
};

#[path = "protocol/session.rs"]
mod session;
#[path = "protocol/transfer.rs"]
mod transfer;
pub use self::session::*;
pub use self::transfer::*;

/// Command-helper wire protocol version, included in runtime identity.
pub const VERSION: u32 = 2;
/// Maximum initial operation request size.
pub const MAX_REQUEST_BYTES: usize = 1024 * 1024;
/// Maximum streaming data frame size.
pub const MAX_FRAME_BYTES: usize = 64 * 1024;
/// Maximum number of arguments, environment entries or supplementary groups.
pub const MAX_ITEMS: usize = 4096;
/// Fixed header: kind plus big-endian payload length.
pub const HEADER_BYTES: usize = 5;

/// One direction's explicitly framed operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum FrameKind {
    /// Initial validated command request.
    Start = 1,
    /// Child stdin bytes; never transport EOF.
    Stdin = 2,
    /// Close only the child's stdin.
    StdinEof = 3,
    /// Stop this live command and settle its lineage.
    Stop = 4,
    /// Install a declared inventory beneath an absolute root.
    Install = 5,
    /// Export selected members beneath an absolute root.
    Export = 6,
    /// Raw declared file bytes, in inventory order.
    TransferData = 7,
    /// Resolve a named or numeric user before Agent mutation.
    Resolve = 8,
    /// Install into a create-new private root; never reuse or clear a destination.
    InstallPrivateRoot = 9,
    /// Retire only the original private root held by this live helper stream.
    /// Refused as an initial operation; it carries no path or reconstructed authority.
    RetirePrivateRoot = 10,
    /// Restore native data only into the original root held by this helper stream.
    /// Empty control; refused as an initial operation and carries no owner authority.
    RestorePrivateRoot = 11,
    /// Exact task/command and supervisor birth handshake.
    Started = 16,
    /// Authored stdout bytes.
    Stdout = 17,
    /// Authored stderr bytes.
    Stderr = 18,
    /// Normal leader exit with output drained; payload is a u32 exit code.
    Exited = 19,
    /// Live command lineage settled; payload is a u32 exit code.
    Settled = 20,
    /// Content-free helper failure; never a successful terminal.
    Failed = 21,
    /// Bounded transfer inventory; all inventories precede data.
    TransferManifest = 22,
    /// Successful transfer completion; never inferred from EOF.
    TransferComplete = 23,
    /// Exact numeric identity resolved inside the task.
    Resolved = 24,
    /// Private installation is ready while the original helper retains its FDs.
    /// This is nonterminal preparation, not a transfer-completion receipt.
    PrivateRootReady = 25,
    /// Private-root archive inventory with exact native modification timestamps.
    PrivateArchiveManifest = 26,
    /// Native special-node paths skipped without opening their payloads.
    PrivateArchiveOmissions = 27,
    /// Protected nonempty stdout/stderr loss mask, before the actual terminal.
    OutputIncomplete = 28,
}

impl FrameKind {
    /// Decode a known frame kind; unknown tags fail closed.
    pub fn decode(value: u8) -> Result<Self, ProtocolError> {
        match value {
            1 => Ok(Self::Start),
            2 => Ok(Self::Stdin),
            3 => Ok(Self::StdinEof),
            4 => Ok(Self::Stop),
            5 => Ok(Self::Install),
            6 => Ok(Self::Export),
            7 => Ok(Self::TransferData),
            8 => Ok(Self::Resolve),
            9 => Ok(Self::InstallPrivateRoot),
            10 => Ok(Self::RetirePrivateRoot),
            11 => Ok(Self::RestorePrivateRoot),
            16 => Ok(Self::Started),
            17 => Ok(Self::Stdout),
            18 => Ok(Self::Stderr),
            19 => Ok(Self::Exited),
            20 => Ok(Self::Settled),
            21 => Ok(Self::Failed),
            22 => Ok(Self::TransferManifest),
            23 => Ok(Self::TransferComplete),
            24 => Ok(Self::Resolved),
            25 => Ok(Self::PrivateRootReady),
            26 => Ok(Self::PrivateArchiveManifest),
            27 => Ok(Self::PrivateArchiveOmissions),
            28 => Ok(Self::OutputIncomplete),
            _ => Err(ProtocolError::InvalidFrame),
        }
    }
}

/// Explicit phase admitted by the trusted runtime, not inferred from argv.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommandPurpose {
    /// The harness variant.
    Harness,
    /// The agent variant.
    Agent,
    /// The verifier variant.
    Verifier,
}

/// Fully resolved command context. Environment is complete, not an overlay on
/// the helper process. Numeric identities are resolved before agent mutation.
#[derive(Clone, Eq, PartialEq)]
pub struct CommandRequest {
    /// Exact task generation nonce.
    pub task: String,
    /// Unique command generation nonce.
    pub command: String,
    /// Runtime-admitted phase.
    pub purpose: CommandPurpose,
    /// Literal argv; shells must be explicitly requested.
    pub argv: Vec<String>,
    /// Absolute working directory in the task.
    pub cwd: String,
    /// Complete effective child environment.
    pub environment: BTreeMap<String, String>,
    /// Effective child user ID.
    pub uid: u32,
    /// Effective primary group ID.
    pub gid: u32,
    /// Exact supplementary groups.
    pub groups: Vec<u32>,
}

impl fmt::Debug for CommandRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandRequest")
            .field("task", &self.task)
            .field("command", &self.command)
            .field("purpose", &self.purpose)
            .field("argc", &self.argv.len())
            .field("uid", &self.uid)
            .field("gid", &self.gid)
            .finish_non_exhaustive()
    }
}

impl CommandRequest {
    /// Validate content without exposing command or environment values in errors.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.task.is_empty()
            || self.task.len() > 256
            || self.command.is_empty()
            || self.command.len() > 256
            || self.argv.is_empty()
            || self.argv[0].is_empty()
            || !self.cwd.starts_with('/')
            || self.argv.len() > MAX_ITEMS
            || self.environment.len() > MAX_ITEMS
            || self.groups.len() > 256
        {
            return Err(ProtocolError::InvalidRequest);
        }
        if self
            .argv
            .iter()
            .chain([&self.task, &self.command, &self.cwd])
            .any(|v| v.as_bytes().contains(&0))
            || self
                .environment
                .iter()
                .any(|(k, v)| k.is_empty() || k.contains(['=', '\0']) || v.as_bytes().contains(&0))
        {
            return Err(ProtocolError::InvalidRequest);
        }
        Ok(())
    }

    /// Encode one bounded Start payload.
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        self.validate()?;
        let mut out = Vec::new();
        put_u32(&mut out, VERSION);
        put_string(&mut out, &self.task)?;
        put_string(&mut out, &self.command)?;
        out.push(match self.purpose {
            CommandPurpose::Harness => 0,
            CommandPurpose::Agent => 1,
            CommandPurpose::Verifier => 2,
        });
        put_u32(&mut out, self.argv.len() as u32);
        for arg in &self.argv {
            put_string(&mut out, arg)?;
        }
        put_string(&mut out, &self.cwd)?;
        put_u32(&mut out, self.environment.len() as u32);
        for (key, value) in &self.environment {
            put_string(&mut out, key)?;
            put_string(&mut out, value)?;
        }
        put_u32(&mut out, self.uid);
        put_u32(&mut out, self.gid);
        put_u32(&mut out, self.groups.len() as u32);
        for group in &self.groups {
            put_u32(&mut out, *group);
        }
        if out.len() > MAX_REQUEST_BYTES {
            return Err(ProtocolError::Limit);
        }
        Ok(out)
    }

    /// Decode completely; trailing bytes, duplicates and oversized counts refuse.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        if bytes.len() > MAX_REQUEST_BYTES {
            return Err(ProtocolError::Limit);
        }
        let mut input = Decoder(bytes);
        if input.u32()? != VERSION {
            return Err(ProtocolError::Version);
        }
        let task = input.string()?;
        let command = input.string()?;
        let purpose = match input.byte()? {
            0 => CommandPurpose::Harness,
            1 => CommandPurpose::Agent,
            2 => CommandPurpose::Verifier,
            _ => return Err(ProtocolError::InvalidRequest),
        };
        let mut argv = Vec::new();
        for _ in 0..input.count(MAX_ITEMS)? {
            argv.push(input.string()?);
        }
        let cwd = input.string()?;
        let mut environment = BTreeMap::new();
        for _ in 0..input.count(MAX_ITEMS)? {
            if environment
                .insert(input.string()?, input.string()?)
                .is_some()
            {
                return Err(ProtocolError::InvalidRequest);
            }
        }
        let uid = input.u32()?;
        let gid = input.u32()?;
        let mut groups = Vec::new();
        for _ in 0..input.count(256)? {
            groups.push(input.u32()?);
        }
        if !input.0.is_empty() {
            return Err(ProtocolError::InvalidRequest);
        }
        let request = Self {
            task,
            command,
            purpose,
            argv,
            cwd,
            environment,
            uid,
            gid,
            groups,
        };
        request.validate()?;
        Ok(request)
    }
}

/// Parsed frame bytes; terminal interpretation belongs to the runtime.
#[derive(Eq, PartialEq)]
pub struct Frame {
    /// Validated frame kind.
    pub kind: FrameKind,
    /// Raw bytes, potentially containing authored secrets.
    pub payload: Vec<u8>,
}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("kind", &self.kind)
            .field("payload_bytes", &self.payload.len())
            .finish()
    }
}

/// Protocol failures deliberately contain no authored data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProtocolError {
    /// The invalid frame variant.
    InvalidFrame,
    /// The invalid request variant.
    InvalidRequest,
    /// The version variant.
    Version,
    /// The limit variant.
    Limit,
    /// The truncated variant.
    Truncated,
    /// The io variant.
    Io,
}
impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidFrame => "invalid task frame",
            Self::InvalidRequest => "invalid task request",
            Self::Version => "unsupported task protocol version",
            Self::Limit => "task protocol bound exceeded",
            Self::Truncated => "incomplete task frame",
            Self::Io => "task protocol I/O failure",
        })
    }
}
impl std::error::Error for ProtocolError {}

/// Validate frame type and size before allocating a payload.
pub fn decode_header(header: [u8; HEADER_BYTES]) -> Result<(FrameKind, usize), ProtocolError> {
    let kind = FrameKind::decode(header[0])?;
    let length = u32::from_be_bytes([header[1], header[2], header[3], header[4]]) as usize;
    let limit = if matches!(
        kind,
        FrameKind::Start
            | FrameKind::Install
            | FrameKind::InstallPrivateRoot
            | FrameKind::Export
            | FrameKind::Resolve
    ) {
        MAX_REQUEST_BYTES
    } else {
        MAX_FRAME_BYTES
    };
    if length > limit {
        return Err(ProtocolError::Limit);
    }
    if matches!(
        kind,
        FrameKind::Stop
            | FrameKind::StdinEof
            | FrameKind::Failed
            | FrameKind::TransferComplete
            | FrameKind::RetirePrivateRoot
            | FrameKind::RestorePrivateRoot
            | FrameKind::PrivateRootReady
    ) && length != 0
    {
        return Err(ProtocolError::InvalidFrame);
    }
    if kind == FrameKind::OutputIncomplete && length != 1 {
        return Err(ProtocolError::InvalidFrame);
    }
    if matches!(kind, FrameKind::Exited | FrameKind::Settled) && length != 4 {
        return Err(ProtocolError::InvalidFrame);
    }
    Ok((kind, length))
}

/// Write and flush a complete bounded frame.
pub fn write_frame(
    mut output: impl Write,
    kind: FrameKind,
    payload: &[u8],
) -> Result<(), ProtocolError> {
    let length = u32::try_from(payload.len()).map_err(|_| ProtocolError::Limit)?;
    let mut header = [0; HEADER_BYTES];
    header[0] = kind as u8;
    header[1..].copy_from_slice(&length.to_be_bytes());
    decode_header(header)?;
    output
        .write_all(&header)
        .and_then(|_| output.write_all(payload))
        .and_then(|_| output.flush())
        .map_err(|_| ProtocolError::Io)
}

/// Read a complete bounded frame; EOF is never an implicit operation completion.
pub fn read_frame(mut input: impl Read) -> Result<Frame, ProtocolError> {
    let mut header = [0; HEADER_BYTES];
    input.read_exact(&mut header).map_err(read_error)?;
    let (kind, length) = decode_header(header)?;
    let mut payload = vec![0; length];
    input.read_exact(&mut payload).map_err(read_error)?;
    Ok(Frame { kind, payload })
}

fn read_error(error: io::Error) -> ProtocolError {
    if error.kind() == io::ErrorKind::UnexpectedEof {
        ProtocolError::Truncated
    } else {
        ProtocolError::Io
    }
}
fn put_u32(out: &mut Vec<u8>, n: u32) {
    out.extend_from_slice(&n.to_be_bytes());
}
fn put_string(out: &mut Vec<u8>, value: &str) -> Result<(), ProtocolError> {
    if out.len().saturating_add(value.len()).saturating_add(4) > MAX_REQUEST_BYTES {
        return Err(ProtocolError::Limit);
    }
    put_u32(
        out,
        u32::try_from(value.len()).map_err(|_| ProtocolError::Limit)?,
    );
    out.extend_from_slice(value.as_bytes());
    Ok(())
}
struct Decoder<'a>(&'a [u8]);
impl Decoder<'_> {
    fn bytes(&mut self, n: usize) -> Result<&[u8], ProtocolError> {
        if n > self.0.len() {
            return Err(ProtocolError::Truncated);
        }
        let (value, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(value)
    }
    fn byte(&mut self) -> Result<u8, ProtocolError> {
        Ok(self.bytes(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, ProtocolError> {
        let b = self.bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn count(&mut self, max: usize) -> Result<usize, ProtocolError> {
        let n = self.u32()? as usize;
        if n > max {
            Err(ProtocolError::Limit)
        } else {
            Ok(n)
        }
    }
    fn string(&mut self) -> Result<String, ProtocolError> {
        let n = self.count(MAX_REQUEST_BYTES)?;
        String::from_utf8(self.bytes(n)?.to_vec()).map_err(|_| ProtocolError::InvalidRequest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> CommandRequest {
        CommandRequest {
            task: "task-generation".into(),
            command: "command-generation".into(),
            purpose: CommandPurpose::Agent,
            argv: vec!["/bin/sh".into(), "-lc".into(), "printf 'hello\\n'".into()],
            cwd: "/work".into(),
            environment: BTreeMap::from([("X".into(), "value".into())]),
            uid: 1000,
            gid: 1000,
            groups: vec![10, 20],
        }
    }
    #[test]
    fn context_roundtrip_and_truncation() {
        let command = request();
        let bytes = command.encode().unwrap();
        assert_eq!(CommandRequest::decode(&bytes).unwrap(), command);
        for n in 0..bytes.len() {
            assert!(
                CommandRequest::decode(&bytes[..n]).is_err(),
                "accepted prefix {n}"
            );
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(CommandRequest::decode(&trailing).is_err());
    }
    #[test]
    fn frames_are_bounded_and_not_eof_delimited() {
        let mut bytes = Vec::new();
        write_frame(&mut bytes, FrameKind::Stdout, b"\0\xffbytes").unwrap();
        let frame = read_frame(bytes.as_slice()).unwrap();
        assert_eq!(frame.payload, b"\0\xffbytes");
        for n in 0..bytes.len() {
            assert!(read_frame(&bytes[..n]).is_err());
        }
        assert!(write_frame(Vec::new(), FrameKind::Exited, b"").is_err());
        assert!(decode_header([17, 255, 255, 255, 255]).is_err());
    }
    #[test]
    fn secrets_and_command_text_are_not_debugged() {
        let mut command = request();
        command
            .environment
            .insert("KEY".into(), "never-disclose-this".into());
        assert!(!format!("{command:?}").contains("never-disclose-this"));
        let frame = Frame {
            kind: FrameKind::Start,
            payload: command.encode().unwrap(),
        };
        assert!(!format!("{frame:?}").contains("never-disclose-this"));
        assert!(write_frame(Vec::new(), FrameKind::Failed, b"secret").is_err());
    }
    #[test]
    fn invalid_context_is_refused() {
        let mut command = request();
        command.cwd = "relative".into();
        assert!(command.encode().is_err());
        command.cwd = "/work".into();
        command.argv.push("bad\0arg".into());
        assert!(command.encode().is_err());
    }
}
