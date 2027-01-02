// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! One command's subreaper custody and bounded duplex frame pump.

#[cfg(test)]
mod tests;

use crate::task_protocol::{self as wire, CommandRequest, FrameKind, StartedIdentity};
use std::{
    collections::VecDeque,
    fs::File,
    io::{self, Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{net::UnixStream, process::CommandExt},
    },
    process::Command,
    time::{Duration, Instant},
};

unsafe extern "C" {
    fn setgroups(size: usize, groups: *const u32) -> i32;
    fn setgid(gid: u32) -> i32;
    fn setuid(uid: u32) -> i32;
    fn geteuid() -> u32;
    fn getegid() -> u32;
    fn getgroups(size: i32, groups: *mut u32) -> i32;
    fn fcntl(fd: i32, command: i32, ...) -> i32;
    fn syscall(number: isize, ...) -> isize;
    fn _exit(code: i32) -> !;
}

fn invalid() -> io::Error {
    io::Error::other("command supervisor failed")
}
fn protocol(_: wire::ProtocolError) -> io::Error {
    invalid()
}
fn nonblocking(fd: i32) -> io::Result<()> {
    // SAFETY: scalar fcntl flags on a live descriptor.
    let flags = unsafe { fcntl(fd, 3) };
    if flags < 0 || unsafe { fcntl(fd, 4, flags | 0x800) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn context(request: &CommandRequest) -> io::Result<()> {
    // Root explicitly clears supplementary groups, including for root commands.
    // An unprivileged helper may only retain an already exact identity.
    if unsafe { geteuid() } == 0 {
        if unsafe { setgroups(request.groups.len(), request.groups.as_ptr()) } != 0
            || unsafe { setgid(request.gid) } != 0
            || unsafe { setuid(request.uid) } != 0
        {
            return Err(invalid());
        }
    } else {
        let mut groups = [0u32; 256];
        let count = unsafe { getgroups(groups.len() as i32, groups.as_mut_ptr()) };
        if count < 0 {
            return Err(invalid());
        }
        let mut actual = groups[..count as usize].to_vec();
        let mut expected = request.groups.clone();
        actual.sort_unstable();
        expected.sort_unstable();
        if unsafe { geteuid() } != request.uid
            || unsafe { getegid() } != request.gid
            || actual != expected
        {
            return Err(invalid());
        }
    }
    Ok(())
}

/// Dispatch a single complete request; transport exit remains independent evidence.
pub fn run() -> io::Result<()> {
    let duplicate = |fd| -> io::Result<File> {
        // CLOEXEC duplicates keep framing unbuffered and leave standard FDs available
        // for a content-free failure response after an operation drops its handles.
        let copy = unsafe { fcntl(fd, 1030, 3) };
        if copy < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(unsafe { File::from_raw_fd(copy) })
    };
    let mut input = duplicate(0)?;
    let mut output = duplicate(1)?;
    // Dumpability is already closed at process entry (see main::run), before any
    // input was read, so a same-UID peer without CAP_SYS_PTRACE cannot open this
    // process's descriptors or memory through /proc even while the kind header is
    // still unread. The frame kind decides only the one-way NO_NEW_PRIVS order.
    // Start forks its authored child BEFORE parent protection so no irreversible
    // no-new-privs flag leaks into authored parity; the child independently
    // restores the dumpable default once the trusted descriptors are closed.
    // No-child operations take NO_NEW_PRIVS immediately after the kind is known —
    // before reading task-controlled payload bytes, touching task files, or
    // writing authority output.
    let mut header = [0u8; wire::HEADER_BYTES];
    input.read_exact(&mut header).map_err(|_| invalid())?;
    let (kind, length) = wire::decode_header(header).map_err(protocol)?;
    if kind != FrameKind::Start {
        crate::protect().map_err(|_| invalid())?;
    }
    let mut payload = vec![0; length];
    input.read_exact(&mut payload).map_err(|_| invalid())?;
    match kind {
        FrameKind::Start => command(
            CommandRequest::decode(&payload).map_err(protocol)?,
            input,
            output,
        ),
        FrameKind::Resolve => {
            let request = wire::ResolveRequest::decode(&payload).map_err(protocol)?;
            let user = crate::operations::resolve(request)?;
            wire::write_frame(
                output,
                FrameKind::Resolved,
                &user.encode().map_err(protocol)?,
            )
            .map_err(protocol)
        }
        FrameKind::Install => {
            let request = wire::InstallRequest::decode(&payload).map_err(protocol)?;
            crate::operations::install(request, &mut input)?;
            wire::write_frame(output, FrameKind::TransferComplete, &[]).map_err(protocol)
        }
        FrameKind::InstallPrivateRoot => {
            let request = wire::InstallRequest::decode(&payload).map_err(protocol)?;
            // The retained session emits its terminal only after root retirement.
            crate::operations::private_root_session(request, &mut input, &mut output)
        }
        FrameKind::Export => {
            let request = wire::ExportRequest::decode(&payload).map_err(protocol)?;
            crate::operations::export(request, &mut output)
        }
        _ => Err(invalid()),
    }
}

struct Custody {
    leader: i32,
    released: bool,
}
impl Custody {
    fn reap(&self, code: &mut Option<u32>) -> io::Result<bool> {
        loop {
            let mut status = 0;
            // SAFETY: this process is the command-local subreaper, no other children exist.
            let pid = unsafe { crate::waitpid(-1, &mut status, 1) };
            if pid > 0 {
                if pid == self.leader {
                    *code = Some(if status & 0x7f == 0 {
                        ((status >> 8) & 0xff) as u32
                    } else {
                        128 + (status & 0x7f) as u32
                    });
                }
            } else if pid == 0 {
                return Ok(false);
            } else {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(10) {
                    return Ok(true);
                }
                if error.kind() != io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
        }
    }
    fn kill_children(&self) -> io::Result<()> {
        let pid = std::process::id();
        let mut text = String::new();
        File::open(format!("/proc/self/task/{pid}/children"))?
            .take(65537)
            .read_to_string(&mut text)?;
        if text.len() > 65536 {
            return Err(invalid());
        }
        for child in text.split_ascii_whitespace() {
            let child = child.parse::<u32>().map_err(|_| invalid())?;
            let Some(before) = crate::identity(child).map_err(|_| invalid())? else {
                continue;
            };
            // pidfd pins the process across signal delivery; a recycled PID is never signalled.
            // Linux pidfd syscall numbers are shared by x86_64 and aarch64.
            let fd = unsafe { syscall(434, child, 0u32) };
            if fd < 0 {
                if io::Error::last_os_error().raw_os_error() == Some(3) {
                    continue;
                }
                return Err(io::Error::last_os_error());
            }
            let fd = unsafe { File::from_raw_fd(fd as i32) };
            let Some(after) = crate::identity(child).map_err(|_| invalid())? else {
                continue;
            };
            if before.start != after.start {
                return Err(invalid());
            }
            if unsafe { syscall(424, fd.as_raw_fd(), 9i32, std::ptr::null::<u8>(), 0u32) } < 0
                && io::Error::last_os_error().raw_os_error() != Some(3)
            {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
    fn settle(&self, code: &mut Option<u32>) -> io::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            self.kill_children()?;
            // ECHILD proves all descendants have exited: orphans reparent to this subreaper
            // before their parents can be reaped. No namespace population baseline participates.
            if self.reap(code)? {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(invalid());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}
impl Drop for Custody {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.settle(&mut None);
        }
    }
}

fn command(request: CommandRequest, input: File, mut output: File) -> io::Result<()> {
    request.validate().map_err(protocol)?;
    // PR_SET_CHILD_SUBREAPER affects adoption, not authored privilege transitions.
    if unsafe { crate::prctl(36, 1, 0, 0, 0) } != 0 {
        return Err(invalid());
    }
    let (mut gate, mut child_gate) = UnixStream::pair()?;
    let (stdin, child_stdin) = UnixStream::pair()?;
    let (stdout, child_stdout) = UnixStream::pair()?;
    let (stderr, child_stderr) = UnixStream::pair()?;
    // The helper is single-threaded. Fork BEFORE irreversible parent protection.
    let leader = unsafe { crate::fork() };
    if leader < 0 {
        return Err(io::Error::last_os_error());
    }
    if leader == 0 {
        drop(input);
        drop(output);
        drop(gate);
        drop(stdin);
        drop(stdout);
        drop(stderr);
        let result = (|| -> io::Result<()> {
            // Replace every outer transport endpoint before releasing authored code.
            for (source, target) in [
                (child_stdin.as_raw_fd(), 0),
                (child_stdout.as_raw_fd(), 1),
                (child_stderr.as_raw_fd(), 2),
            ] {
                if unsafe { crate::dup2(source, target) } != target {
                    return Err(invalid());
                }
            }
            drop(child_stdin);
            drop(child_stdout);
            drop(child_stderr);
            if unsafe { crate::setsid() } < 0 {
                return Err(invalid());
            }
            // Every trusted channel descriptor is now closed or replaced: the authority
            // input/output dups were dropped at fork and stdio points at the task socket
            // pairs. The only remaining parent link is this control gate, which fails
            // closed on unexpected bytes. Restore the authored-visible dumpable default
            // so the parent's entry hardening never leaks into task semantics.
            crate::restore_dumpable().map_err(|_| invalid())?;
            child_gate.write_all(b"R")?;
            let mut go = [0];
            child_gate.read_exact(&mut go)?;
            if go != *b"G" {
                return Err(invalid());
            }
            context(&request)?;
            let error = Command::new(&request.argv[0])
                .args(&request.argv[1..])
                .current_dir(&request.cwd)
                .env_clear()
                .envs(&request.environment)
                .exec();
            Err(error)
        })();
        let _ = result;
        let _ = child_gate.write_all(b"F");
        unsafe { _exit(79) }
    }
    let mut custody = Custody {
        leader,
        released: false,
    };
    drop(child_gate);
    drop(child_stdin);
    drop(child_stdout);
    drop(child_stderr);
    let mut ready = [0];
    gate.read_exact(&mut ready)?;
    if ready != *b"R" {
        return Err(invalid());
    }
    crate::protect().map_err(|_| invalid())?;
    let supervisor = crate::identity(std::process::id())
        .map_err(|_| invalid())?
        .ok_or_else(invalid)?;
    let child = crate::identity(leader as u32)
        .map_err(|_| invalid())?
        .ok_or_else(invalid)?;
    let started = StartedIdentity {
        task: request.task,
        command: request.command,
        supervisor_pid: supervisor.pid,
        supervisor_start: supervisor.start,
        leader_pid: child.pid,
        leader_start: child.start,
    };
    wire::write_frame(
        &mut output,
        FrameKind::Started,
        &started.encode().map_err(protocol)?,
    )
    .map_err(protocol)?;
    gate.write_all(b"G")?;
    gate.set_nonblocking(true)?;
    nonblocking(0)?;
    nonblocking(1)?;
    stdin.set_nonblocking(true)?;
    stdout.set_nonblocking(true)?;
    stderr.set_nonblocking(true)?;
    let mut pump = Pump {
        input,
        output,
        child_input: Some(stdin),
        child_output: [Some(stdout), Some(stderr)],
        exec_gate: Some(gate),
        incoming: Vec::new(),
        pending_input: VecDeque::new(),
        pending_output: VecDeque::new(),
        queued_output: 0,
        output_loss: wire::CommandOutputLoss::default(),
        announced_loss: None,
        eof: false,
    };
    let mut code = None;
    loop {
        custody.reap(&mut code)?;
        pump.exec_status()?;
        let stop = pump.controls()?;
        if stop {
            custody.settle(&mut code)?;
            pump.child_input.take();
            pump.pending_input.clear();
            // All writers are now gone; drain exact pipe contents before the
            // terminal frame. The deadline bounds only this best-effort drain:
            // the lineage is proven dead, so a stalled peer abandons the
            // undrained tail instead of stranding the settlement report.
            pump.drain_stopped(Instant::now() + Duration::from_secs(2))?;
            pump.frame(FrameKind::Settled, &code.unwrap_or(137))?;
            pump.finish()?;
            custody.released = true;
            return Ok(());
        }
        pump.inputs()?;
        pump.outputs()?;
        pump.flush()?;
        if let Some(code) = code
            && pump.exec_gate.is_none()
            && pump.child_output.iter().all(Option::is_none)
            && pump.pending_output.is_empty()
        {
            pump.frame(FrameKind::Exited, &code)?;
            pump.finish()?;
            // Exiting the supervisor reparents detached daemons without signalling them.
            custody.released = true;
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// One queued outbound frame with its write progress. Tracking whole frames
/// (never a bare byte queue) is what lets every exit path end the framed
/// stream on a frame boundary: a frame whose bytes never reached the wire is
/// dropped whole, and only an in-progress frame can leave honest truncation.
struct PendingFrame {
    bytes: Vec<u8>,
    written: usize,
    kind: FrameKind,
    /// Terminal and protected loss-disposition frames are never dropped. An
    /// incomplete required frame fails honestly instead of claiming settlement.
    is_required: bool,
}

struct Pump {
    input: File,
    output: File,
    exec_gate: Option<UnixStream>,
    child_input: Option<UnixStream>,
    child_output: [Option<UnixStream>; 2],
    incoming: Vec<u8>,
    pending_input: VecDeque<u8>,
    pending_output: VecDeque<PendingFrame>,
    /// Total queued bytes across pending_output; the outputs() backpressure cap.
    queued_output: usize,
    output_loss: wire::CommandOutputLoss,
    announced_loss: Option<wire::CommandOutputLoss>,
    eof: bool,
}
impl Pump {
    fn exec_status(&mut self) -> io::Result<()> {
        if let Some(gate) = &mut self.exec_gate {
            let mut byte = [0];
            match gate.read(&mut byte) {
                Ok(0) => {
                    self.exec_gate.take();
                }
                Ok(_) => return Err(invalid()),
                Err(error)
                    if error.kind() == io::ErrorKind::WouldBlock
                        || error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    fn controls(&mut self) -> io::Result<bool> {
        let mut buffer = [0; 8192];
        // One bounded read per cycle prevents a flooding peer starving reap/output handling.
        match self.input.read(&mut buffer) {
            Ok(0) => return Err(invalid()),
            Ok(n) => self.incoming.extend_from_slice(&buffer[..n]),
            Err(error)
                if error.kind() == io::ErrorKind::WouldBlock
                    || error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
        loop {
            if self.incoming.len() < wire::HEADER_BYTES {
                return Ok(false);
            }
            let header = self.incoming[..wire::HEADER_BYTES]
                .try_into()
                .map_err(|_| invalid())?;
            let (kind, count) = wire::decode_header(header).map_err(protocol)?;
            if !matches!(
                kind,
                FrameKind::Stdin | FrameKind::StdinEof | FrameKind::Stop
            ) {
                return Err(invalid());
            }
            let size = wire::HEADER_BYTES + count;
            if self.incoming.len() < size {
                return Ok(false);
            }
            match kind {
                FrameKind::Stop => return Ok(true),
                FrameKind::StdinEof if !self.eof => self.eof = true,
                FrameKind::Stdin if !self.eof => {
                    // A child may close fd 0 before the sender finishes streaming.
                    // Discard its remaining input, without closing the control transport.
                    if self.child_input.is_some() {
                        if self.pending_input.len() + count > wire::MAX_REQUEST_BYTES {
                            return Err(invalid());
                        }
                        self.pending_input
                            .extend(&self.incoming[wire::HEADER_BYTES..size]);
                    }
                }
                _ => return Err(invalid()),
            }
            self.incoming.drain(..size);
        }
    }
    fn inputs(&mut self) -> io::Result<()> {
        if let Some(input) = &mut self.child_input
            && !self.pending_input.is_empty()
        {
            match input.write(self.pending_input.as_slices().0) {
                Ok(n) => {
                    self.pending_input.drain(..n);
                }
                Err(error)
                    if error.kind() == io::ErrorKind::BrokenPipe
                        || error.kind() == io::ErrorKind::ConnectionReset =>
                {
                    self.child_input.take();
                    self.pending_input.clear();
                }
                Err(error)
                    if error.kind() == io::ErrorKind::WouldBlock
                        || error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        if self.eof && self.pending_input.is_empty() {
            self.child_input.take();
        }
        Ok(())
    }
    fn outputs(&mut self) -> io::Result<()> {
        for index in 0..2 {
            if self.queued_output > 4 * wire::MAX_FRAME_BYTES {
                break;
            }
            let Some(output) = &mut self.child_output[index] else {
                continue;
            };
            let mut bytes = [0; 8192];
            match output.read(&mut bytes) {
                Ok(0) => {
                    self.child_output[index].take();
                }
                Ok(n) => {
                    let kind = if index == 0 {
                        FrameKind::Stdout
                    } else {
                        FrameKind::Stderr
                    };
                    let mut frame = Vec::new();
                    wire::write_frame(&mut frame, kind, &bytes[..n]).map_err(protocol)?;
                    self.queued_output += frame.len();
                    self.pending_output.push_back(PendingFrame {
                        bytes: frame,
                        written: 0,
                        kind,
                        is_required: false,
                    });
                }
                Err(error)
                    if error.kind() == io::ErrorKind::WouldBlock
                        || error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    fn flush(&mut self) -> io::Result<()> {
        while let Some(front) = self.pending_output.front_mut() {
            match self.output.write(&front.bytes[front.written..]) {
                Ok(0) => return Err(invalid()),
                Ok(n) => {
                    front.written += n;
                    if front.written == front.bytes.len() {
                        if front.kind == FrameKind::OutputIncomplete {
                            self.announced_loss = Some(
                                wire::CommandOutputLoss::decode(&front.bytes[wire::HEADER_BYTES..])
                                    .map_err(protocol)?,
                            );
                        }
                        let done = front.bytes.len();
                        self.queued_output -= done;
                        self.pending_output.pop_front();
                    }
                }
                Err(error)
                    if error.kind() == io::ErrorKind::WouldBlock
                        || error.kind() == io::ErrorKind::Interrupted =>
                {
                    return Ok(());
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    fn frame(&mut self, kind: FrameKind, code: &u32) -> io::Result<()> {
        let mut bytes = Vec::new();
        wire::write_frame(&mut bytes, kind, &code.to_be_bytes()).map_err(protocol)?;
        self.queued_output += bytes.len();
        self.pending_output.push_back(PendingFrame {
            bytes,
            written: 0,
            kind,
            is_required: true,
        });
        self.sync_output_loss()
    }
    fn sync_output_loss(&mut self) -> io::Result<()> {
        if self.output_loss.is_empty() {
            return Ok(());
        }
        if let Some(announced) = self.announced_loss {
            return if announced == self.output_loss {
                Ok(())
            } else {
                Err(invalid())
            };
        }
        let mut bytes = Vec::new();
        wire::write_frame(
            &mut bytes,
            FrameKind::OutputIncomplete,
            &self.output_loss.encode().map_err(protocol)?,
        )
        .map_err(protocol)?;
        if let Some(frame) = self
            .pending_output
            .iter_mut()
            .find(|frame| frame.kind == FrameKind::OutputIncomplete)
        {
            if frame.written != 0 && frame.bytes != bytes {
                return Err(invalid());
            }
            frame.bytes = bytes;
            return Ok(());
        }
        let at = self
            .pending_output
            .iter()
            .position(|frame| matches!(frame.kind, FrameKind::Exited | FrameKind::Settled))
            .ok_or_else(invalid)?;
        self.queued_output += bytes.len();
        self.pending_output.insert(
            at,
            PendingFrame {
                bytes,
                written: 0,
                kind: FrameKind::OutputIncomplete,
                is_required: true,
            },
        );
        Ok(())
    }
    /// Drain a proven-dead lineage's output pipes until they empty or the
    /// deadline passes. Expiry abandons the undrained tail instead of failing
    /// the command: custody.settle has already proven the kill, and finish()
    /// decides what the remaining bounded budget still delivers.
    fn drain_stopped(&mut self, deadline: Instant) -> io::Result<()> {
        while self.child_output.iter().any(Option::is_some) || !self.pending_output.is_empty() {
            self.outputs()?;
            self.flush()?;
            if Instant::now() >= deadline {
                self.output_loss.stdout |= self.child_output[0].is_some();
                self.output_loss.stderr |= self.child_output[1].is_some();
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    }
    fn finish(&mut self) -> io::Result<()> {
        self.finish_bounded(Instant::now() + Duration::from_secs(2))
    }
    /// Bounded terminal delivery. While the deadline holds, every queued frame
    /// is flushed in order. Once it passes, output frames that never reached
    /// the wire are dropped whole — the Exited path queues its terminal only
    /// after the pipes are already empty, and a Stop has already settled the
    /// lineage, so an unsent tail is best-effort — and an unstarted terminal
    /// frame gets one final flush trial, its tracked write progress deciding
    /// whether delivery completed. A partially written frame cannot be
    /// retracted; its honest truncation fails the command rather than hanging
    /// on a peer that may never drain. The helper's post-Stop dwell stays
    /// bounded by the same settle/drain/finish deadlines as before. The
    /// deadline is checked before each flush so an expired budget never starts
    /// a new output frame ahead of the terminal.
    fn finish_bounded(&mut self, deadline: Instant) -> io::Result<()> {
        self.sync_output_loss()?;
        loop {
            if Instant::now() >= deadline {
                // Drop only frames whose bytes never reached the wire.
                while self
                    .pending_output
                    .front()
                    .is_some_and(|front| front.written == 0 && !front.is_required)
                {
                    let front = self.pending_output.pop_front().ok_or_else(invalid)?;
                    self.queued_output -= front.bytes.len();
                    match front.kind {
                        FrameKind::Stdout => self.output_loss.stdout = true,
                        FrameKind::Stderr => self.output_loss.stderr = true,
                        _ => return Err(invalid()),
                    }
                }
                self.sync_output_loss()?;
                if self
                    .pending_output
                    .front()
                    .is_some_and(|front| front.is_required && front.written == 0)
                {
                    self.flush()?;
                }
                // Ok only when the terminal frame was actually delivered; a
                // queued or half-written terminal is never claimed.
                return if self.pending_output.is_empty() {
                    Ok(())
                } else {
                    Err(invalid())
                };
            }
            self.flush()?;
            if self.pending_output.is_empty() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}
