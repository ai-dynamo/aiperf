// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed verifier exec over Docker CLI's configured daemon dialer.
//!
//! `docker system dial-stdio` is an internal CLI command, not a stable public interface.
//! Its transport inherits the selected Docker context, but HTTP framing and API version
//! selection remain our responsibility. Unsupported custom HTTP headers fail closed.

use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    io::{self, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::Duration,
};

#[cfg(unix)]
use std::{
    os::fd::AsRawFd,
    os::unix::{fs::OpenOptionsExt, process::CommandExt},
};

use aiperf_core::clock::Clock;
use serde::Deserialize;

use super::{
    DockerExecOutput, DockerExecRequest, EvalExecutionError, EvalExecutionPhase,
    RetainedVerifierOutput,
};

const MAX_HEADERS: usize = 16 * 1024;
const MAX_BODY: usize = 64 * 1024;
const MAX_FRAME: usize = 1024 * 1024;
const MAX_CAPTURED_STREAM: usize = 1024 * 1024;
const POLL: Duration = Duration::from_millis(10);
pub(super) const PROVIDER_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(2);
const PROVIDER_FAILURE: &str = "Docker Engine verifier exec failed at the provider boundary";

fn provider_error() -> EvalExecutionError {
    EvalExecutionError::ProcessFailure(PROVIDER_FAILURE.to_owned())
}

fn provider_error_detail(reason: &'static str) -> EvalExecutionError {
    EvalExecutionError::ProcessFailure(format!("{PROVIDER_FAILURE}: {reason}"))
}

fn at_stage(error: EvalExecutionError, stage: &'static str) -> EvalExecutionError {
    match error {
        EvalExecutionError::ProcessFailure(_) => {
            EvalExecutionError::ProcessFailure(format!("{PROVIDER_FAILURE} during {stage}"))
        }
        error => error,
    }
}

fn verifier_evidence_error(stage: &'static str) -> EvalExecutionError {
    EvalExecutionError::VerifierProcessFailure { stage }
}

fn require_verifier_engine_status(
    actual: u16,
    expected: u16,
    stage: &'static str,
) -> Result<(), EvalExecutionError> {
    if actual == expected {
        Ok(())
    } else {
        Err(verifier_evidence_error(stage))
    }
}

/// Bounded Engine response; its captured contents remain private to this provider.
pub struct Response {
    status: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    retained: RetainedVerifierOutput,
}

/// What an exec keeps of the attached output streams.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamCapture {
    /// Drains and discards both streams.
    Discard,
    /// Keeps every byte, refusing a stream larger than the capture bound.
    Strict,
    /// Keeps a bounded head and tail of each stream and never refuses on size.
    Retain,
}

/// Executes one verifier command with an inspected task exit code, not the CLI's exit code.
pub(super) fn execute(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    capture: bool,
) -> Result<DockerExecOutput, EvalExecutionError> {
    let capture = if capture {
        StreamCapture::Strict
    } else {
        StreamCapture::Discard
    };
    let (status, started) = execute_with(clock, request, capture)?;
    Ok(DockerExecOutput::new(
        status,
        started.stdout,
        started.stderr,
    ))
}

/// Executes one verifier command like [`execute`], retaining a bounded head and
/// tail of each stream that never refuses on size.
pub(super) fn execute_retained(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
) -> Result<(i32, RetainedVerifierOutput), EvalExecutionError> {
    let (status, started) = execute_with(clock, request, StreamCapture::Retain)?;
    Ok((status, started.retained))
}

fn execute_with(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    capture: StreamCapture,
) -> Result<(i32, Response), EvalExecutionError> {
    if clock.is_virtual() {
        return Err(EvalExecutionError::RuntimeContext(
            "Docker Engine verifier execution requires a real clock",
        ));
    }
    let timeout = request.deadline();
    let deadline_ns = timeout.map(|timeout| {
        clock
            .now_ns()
            .saturating_add(timeout.as_nanos().min(i64::MAX as u128) as i64)
    });
    check_custom_headers()?;
    let ping = exchange(
        &clock,
        deadline_ns,
        timeout,
        "GET",
        "/_ping",
        &[],
        false,
        capture,
        "docker",
    )
    .map_err(|error| at_stage(error, "ping"))?;
    if ping.status != 200 {
        return Err(at_stage(provider_error(), "ping-status"));
    }
    let version = match std::env::var("DOCKER_API_VERSION") {
        Ok(override_version) if !override_version.is_empty() => {
            validate_version(&override_version)?
        }
        _ => {
            let server = ping.headers.get("api-version").ok_or_else(provider_error)?;
            negotiate_version(server)?
        }
    };
    let container = path_segment(request.container())?;
    let mut env = request
        .public_environment()
        .iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>();
    env.extend(
        request
            .secret_environment()
            .iter()
            .map(|(key, value)| format!("{key}={}", value.exposed())),
    );
    let create_body = serde_json::to_vec(&serde_json::json!({
        "AttachStdin": false,
        "AttachStdout": true,
        "AttachStderr": true,
        "Tty": false,
        "Cmd": request.public_arguments(),
        "Env": env,
        "User": request.user().unwrap_or(""),
        "WorkingDir": request.workdir().unwrap_or(""),
    }))
    .map_err(|_| provider_error())?;
    if create_body.len() > MAX_FRAME {
        return Err(provider_error());
    }
    let created = exchange(
        &clock,
        deadline_ns,
        timeout,
        "POST",
        &format!("/v{version}/containers/{container}/exec"),
        &create_body,
        false,
        capture,
        "docker",
    )
    .map_err(|error| at_stage(error, "exec-create"))?;
    require_verifier_engine_status(created.status, 201, "exec create response")?;
    #[derive(Deserialize)]
    struct Created {
        #[serde(rename = "Id")]
        id: String,
    }
    let created: Created = serde_json::from_slice(&created.body)
        .map_err(|_| at_stage(provider_error(), "exec-create-json"))?;
    let exec_id = path_segment(&created.id).map_err(|error| at_stage(error, "exec-id"))?;
    let started = exchange(
        &clock,
        deadline_ns,
        timeout,
        "POST",
        &format!("/v{version}/exec/{exec_id}/start"),
        br#"{"Detach":false,"Tty":false}"#,
        true,
        capture,
        "docker",
    )
    .map_err(|error| at_stage(error, "exec-start"))?;
    require_verifier_engine_status(started.status, 101, "exec start response")?;
    let inspected = exchange(
        &clock,
        deadline_ns,
        timeout,
        "GET",
        &format!("/v{version}/exec/{exec_id}/json"),
        &[],
        false,
        capture,
        "docker",
    )
    .map_err(|error| at_stage(error, "exec-inspect"))?;
    require_verifier_engine_status(inspected.status, 200, "exec inspect response")?;
    let status = inspected_exit_status(&inspected.body, &created.id)
        .map_err(|error| at_stage(error, "exec-inspect-exit"))?;
    Ok((status, started))
}

#[derive(Deserialize)]
struct Inspected {
    #[serde(rename = "ID")]
    id: String,
    #[serde(rename = "Running")]
    running: bool,
    #[serde(rename = "ExitCode")]
    exit_code: Option<i32>,
}

fn inspected_exit_status(body: &[u8], exec_id: &str) -> Result<i32, EvalExecutionError> {
    let inspected: Inspected =
        serde_json::from_slice(body).map_err(|_| verifier_evidence_error("exec inspect decode"))?;
    if inspected.id != exec_id || inspected.running {
        return Err(provider_error());
    }
    match inspected.exit_code {
        Some(status @ 0..=255) => Ok(status),
        _ => Err(verifier_evidence_error("exec inspect exit status")),
    }
}

fn validate_version(version: &str) -> Result<String, EvalExecutionError> {
    let minor = parse_version(version)?;
    if !(40..=56).contains(&minor) {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker Engine API version outside verified 1.40-1.56 range",
        ));
    }
    Ok(format!("1.{minor}"))
}

fn negotiate_version(version: &str) -> Result<String, EvalExecutionError> {
    let minor = parse_version(version)?;
    if minor < 40 {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker Engine API version below verified 1.40 range",
        ));
    }
    Ok(format!("1.{}", minor.min(56)))
}

fn parse_version(version: &str) -> Result<u16, EvalExecutionError> {
    let (major, minor) = version.split_once('.').ok_or_else(provider_error)?;
    if major != "1" || minor.is_empty() || !minor.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(provider_error());
    }
    minor.parse().map_err(|_| provider_error())
}

fn path_segment(value: &str) -> Result<&str, EvalExecutionError> {
    if value.is_empty()
        || value.len() > 200
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
    {
        return Err(provider_error());
    }
    Ok(value)
}

fn check_custom_headers() -> Result<(), EvalExecutionError> {
    if std::env::var_os("DOCKER_CUSTOM_HEADERS").is_some_and(|value| !value.is_empty()) {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker CLI custom HTTP headers on the verifier Engine bridge",
        ));
    }
    let directory = std::env::var_os("DOCKER_CONFIG")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".docker")))
        .ok_or_else(provider_error)?;
    check_config_headers(&directory.join("config.json"))
}

/// Check the original bounded no-follow Docker CLI configuration header boundary.
pub fn check_config_headers(config: &Path) -> Result<(), EvalExecutionError> {
    // A named pipe or symlink must not wait for a writer outside provider supervision.
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(config)
    {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err(provider_error()),
    };
    if !file.metadata().map_err(|_| provider_error())?.is_file() {
        return Err(provider_error());
    }
    let mut contents = Vec::new();
    file.take(MAX_BODY as u64 + 1)
        .read_to_end(&mut contents)
        .map_err(|_| provider_error())?;
    if contents.len() > MAX_BODY {
        return Err(provider_error());
    }
    let parsed: serde_json::Value =
        serde_json::from_slice(&contents).map_err(|_| provider_error())?;
    if parsed.get("HttpHeaders").is_some_and(|headers| {
        headers
            .as_object()
            .is_none_or(|headers| !headers.is_empty())
    }) {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker CLI configured HTTP headers on the verifier Engine bridge",
        ));
    }
    Ok(())
}

/// Exchange through the original bounded, interruptible Docker Engine bridge.
#[allow(clippy::too_many_arguments)]
pub fn exchange(
    clock: &Rc<dyn Clock>,
    deadline_ns: Option<i64>,
    timeout: Option<Duration>,
    method: &str,
    path: &str,
    body: &[u8],
    upgrade: bool,
    capture: StreamCapture,
    program: &str,
) -> Result<Response, EvalExecutionError> {
    let mut control_deadline = deadline_ns.unwrap_or_else(|| {
        clock
            .now_ns()
            .saturating_add(PROVIDER_HANDSHAKE_TIMEOUT.as_nanos() as i64)
    });
    let timeout_error = || EvalExecutionError::Timeout {
        phase: EvalExecutionPhase::Verifier,
        timeout: timeout.unwrap_or(PROVIDER_HANDSHAKE_TIMEOUT),
    };
    if control_deadline <= clock.now_ns() {
        return Err(timeout_error());
    }
    let mut command = Command::new(program);
    command
        .args(["system", "dial-stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command.spawn().map_err(|_| provider_error())?;
    let stdin = child.stdin.take().ok_or_else(provider_error)?;
    let stdout = child.stdout.take().ok_or_else(provider_error)?;
    if set_nonblocking(&stdin).is_err() || set_nonblocking(&stdout).is_err() {
        stop_docker_child_group(&mut child);
        if !reap_docker_child(clock, &mut child) {
            return Err(uncertain_bridge());
        }
        return Err(provider_error_detail("nonblocking pipe setup"));
    }
    let mut request = format!(
        "{method} {path} HTTP/1.1\r\nHost: docker\r\nContent-Length: {}\r\nConnection: {}\r\n",
        body.len(),
        if upgrade { "Upgrade" } else { "close" }
    )
    .into_bytes();
    if upgrade {
        request.extend_from_slice(b"Upgrade: tcp\r\n");
    }
    if !body.is_empty() {
        request.extend_from_slice(b"Content-Type: application/json\r\n");
    }
    request.extend_from_slice(b"\r\n");
    request.extend_from_slice(body);
    let cancelled = Arc::new(AtomicBool::new(false));
    let (sender, receiver) = mpsc::sync_channel(3);
    let write_sender = sender.clone();
    let writer_cancelled = cancelled.clone();
    let writer = thread::Builder::new()
        .name("aiperf-docker-exchange-write".to_owned())
        .spawn(move || {
            let mut stdin = InterruptiblePipe::new(stdin, writer_cancelled);
            let outcome = stdin.write_all(&request).is_ok();
            drop(stdin);
            let _ = write_sender.send(ExchangeMessage::Written(outcome));
        });
    let reader_cancelled = cancelled.clone();
    let upgrade_sender = sender.clone();
    let reader = writer.as_ref().ok().and_then(|_| {
        thread::Builder::new()
            .name("aiperf-docker-exchange-read".to_owned())
            .spawn(move || {
                let source = InterruptiblePipe::new(stdout, reader_cancelled);
                let response = read_response(
                    BufReader::new(source),
                    upgrade,
                    capture,
                    Some(&upgrade_sender),
                );
                let _ = sender.send(ExchangeMessage::Parsed(Box::new(response)));
            })
            .ok()
    });
    let (Ok(writer), Some(reader)) = (writer, reader) else {
        // A started writer observes the cancellation and the closed group.
        cancelled.store(true, Ordering::Release);
        stop_docker_child_group(&mut child);
        if !reap_docker_child(clock, &mut child) {
            return Err(uncertain_bridge());
        }
        return Err(provider_error_detail("exchange pipe thread start"));
    };
    let mut write_ok = false;
    let mut response = None;
    let mut attached = false;
    let mut child_exit_seen = None;
    let result = loop {
        let now = clock.now_ns();
        let active_deadline = if deadline_ns.is_none() && attached && response.is_none() {
            None // An unbounded authored verifier may be quiet for arbitrarily long.
        } else {
            Some(control_deadline)
        };
        if active_deadline.is_some_and(|deadline| deadline <= now) {
            break Err(timeout_error());
        }
        if response.as_ref().is_some_and(Result::is_err) {
            break Err(provider_error_detail("response framing"));
        }
        match child.try_wait() {
            Ok(Some(status)) if write_ok && response.is_some() => {
                if status.success() {
                    break response
                        .take()
                        .ok_or_else(provider_error)
                        .and_then(|value| value);
                }
                break Err(provider_error_detail("bridge exit"));
            }
            Ok(Some(_)) => {
                let first_seen = child_exit_seen.get_or_insert(now);
                if now.saturating_sub(*first_seen) >= SHUTDOWN_GRACE.as_nanos() as i64 {
                    break Err(provider_error_detail("bridge exited before response"));
                }
            }
            Ok(None) => {}
            Err(_) => break Err(provider_error_detail("bridge wait")),
        }
        let interval = active_deadline
            .map(|deadline| (deadline.saturating_sub(now) as u64).min(POLL.as_nanos() as u64))
            .unwrap_or(POLL.as_nanos() as u64);
        match receiver.recv_timeout(Duration::from_nanos(interval)) {
            Ok(ExchangeMessage::Written(true)) => write_ok = true,
            Ok(ExchangeMessage::Written(false)) => {
                break Err(provider_error_detail("request write"));
            }
            Ok(ExchangeMessage::Upgraded) => attached = true,
            Ok(ExchangeMessage::Parsed(parsed)) => {
                response = Some(*parsed);
                if deadline_ns.is_none() {
                    control_deadline = clock
                        .now_ns()
                        .saturating_add(PROVIDER_HANDSHAKE_TIMEOUT.as_nanos() as i64);
                }
            }
            Err(RecvTimeoutError::Disconnected) if write_ok && response.is_some() => {
                thread::sleep(Duration::from_nanos(interval));
            }
            Err(RecvTimeoutError::Disconnected) => {
                break Err(provider_error_detail("worker disconnect"));
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
    };
    if result.is_err() {
        cancelled.store(true, Ordering::Release);
        stop_docker_child_group(&mut child);
    }
    let reaped = reap_docker_child(clock, &mut child);
    cancelled.store(true, Ordering::Release);
    let written = writer.join();
    let read = reader.join();
    if !reaped || written.is_err() || read.is_err() {
        return Err(uncertain_bridge());
    }
    result
}

fn uncertain_bridge() -> EvalExecutionError {
    EvalExecutionError::TerminalUncertainty {
        phase: EvalExecutionPhase::Verifier,
        container: "Docker Engine verifier bridge".to_owned(),
        reason: "bridge could not be conclusively reaped".to_owned(),
    }
}

pub(super) fn reap_docker_child(clock: &Rc<dyn Clock>, child: &mut std::process::Child) -> bool {
    let shutdown_deadline = clock
        .now_ns()
        .saturating_add(SHUTDOWN_GRACE.as_nanos() as i64);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) if clock.now_ns() < shutdown_deadline => thread::sleep(POLL),
            _ => return false,
        }
    }
}

enum ExchangeMessage {
    Written(bool),
    Upgraded,
    // Boxed: a parsed response carries the retained verifier streams' buffers.
    Parsed(Box<Result<Response, EvalExecutionError>>),
}

#[cfg(unix)]
pub(super) fn set_nonblocking(pipe: &impl AsRawFd) -> io::Result<()> {
    let fd = pipe.as_raw_fd();
    // SAFETY: fcntl only reads/updates flags on the live child pipe descriptor.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the same live descriptor remains owned by the caller across this call.
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn stop_docker_child_group(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        // The CLI can spawn an SSH helper that inherits pipes; kill the isolated group,
        // not just its direct process, so no descendant retains provider I/O.
        if let Ok(pid) = i32::try_from(child.id()) {
            // SAFETY: `process_group(0)` isolated this child's process group at spawn.
            let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
        }
    }
    let _ = child.kill();
}

/// Original nonblocking pipe adapter interrupted by its retained cancellation latch.
pub struct InterruptiblePipe<T> {
    pipe: T,
    cancelled: Arc<AtomicBool>,
}

impl<T> InterruptiblePipe<T> {
    /// Retain the actual pipe and its exact shared shutdown latch.
    pub fn new(pipe: T, cancelled: Arc<AtomicBool>) -> Self {
        Self { pipe, cancelled }
    }
}

impl<T: Read> Read for InterruptiblePipe<T> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        loop {
            if self.cancelled.load(Ordering::Acquire) {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            match self.pipe.read(bytes) {
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => thread::sleep(POLL),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                other => return other,
            }
        }
    }
}

impl<T: Write> Write for InterruptiblePipe<T> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        loop {
            if self.cancelled.load(Ordering::Acquire) {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            match self.pipe.write(bytes) {
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => thread::sleep(POLL),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                other => return other,
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn read_response(
    mut source: BufReader<impl Read>,
    upgrade: bool,
    capture: StreamCapture,
    upgrade_sender: Option<&mpsc::SyncSender<ExchangeMessage>>,
) -> Result<Response, EvalExecutionError> {
    let mut header = Vec::new();
    while !header.ends_with(b"\r\n\r\n") {
        if header.len() >= MAX_HEADERS {
            return Err(provider_error());
        }
        let mut byte = [0];
        source.read_exact(&mut byte).map_err(|_| provider_error())?;
        header.push(byte[0]);
    }
    let text = std::str::from_utf8(&header).map_err(|_| provider_error())?;
    let mut lines = text.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|status| status.parse().ok())
        .ok_or_else(provider_error)?;
    let mut headers = BTreeMap::new();
    for line in lines.take_while(|line| !line.is_empty()) {
        let (name, value) = line.split_once(':').ok_or_else(provider_error)?;
        if headers
            .insert(name.to_ascii_lowercase(), value.trim().to_owned())
            .is_some()
        {
            return Err(provider_error());
        }
    }
    let mut response = Response {
        status,
        headers,
        body: Vec::new(),
        stdout: Vec::new(),
        stderr: Vec::new(),
        retained: RetainedVerifierOutput::default(),
    };
    if upgrade && status == 101 {
        if let Some(sender) = upgrade_sender {
            sender
                .send(ExchangeMessage::Upgraded)
                .map_err(|_| provider_error())?;
        }
        read_frames(&mut source, capture, &mut response)?;
    } else if response
        .headers
        .get("transfer-encoding")
        .is_some_and(|value| value == "chunked")
    {
        if response.headers.contains_key("content-length") {
            return Err(provider_error());
        }
        response.body = read_chunked_body(&mut source)?;
    } else if let Some(length) = response.headers.get("content-length") {
        let length: usize = length.parse().map_err(|_| provider_error())?;
        if length > MAX_BODY {
            return Err(provider_error());
        }
        response.body.resize(length, 0);
        source
            .read_exact(&mut response.body)
            .map_err(|_| provider_error())?;
    } else {
        return Err(provider_error());
    }
    Ok(response)
}

fn read_chunked_body(source: &mut impl Read) -> Result<Vec<u8>, EvalExecutionError> {
    let mut body = Vec::new();
    loop {
        let mut line = Vec::new();
        while !line.ends_with(b"\r\n") {
            if line.len() >= 128 {
                return Err(provider_error());
            }
            let mut byte = [0];
            source.read_exact(&mut byte).map_err(|_| provider_error())?;
            line.push(byte[0]);
        }
        let size = std::str::from_utf8(&line[..line.len() - 2])
            .map_err(|_| provider_error())?
            .split(';')
            .next()
            .ok_or_else(provider_error)?;
        let size = usize::from_str_radix(size, 16).map_err(|_| provider_error())?;
        if size > MAX_BODY.saturating_sub(body.len()) {
            return Err(provider_error());
        }
        if size == 0 {
            let mut end = [0; 2];
            source.read_exact(&mut end).map_err(|_| provider_error())?;
            return if end == *b"\r\n" {
                Ok(body)
            } else {
                Err(provider_error())
            };
        }
        let old_len = body.len();
        body.resize(old_len + size, 0);
        source
            .read_exact(&mut body[old_len..])
            .map_err(|_| provider_error())?;
        let mut end = [0; 2];
        source.read_exact(&mut end).map_err(|_| provider_error())?;
        if end != *b"\r\n" {
            return Err(provider_error());
        }
    }
}

fn read_frames(
    source: &mut impl Read,
    capture: StreamCapture,
    response: &mut Response,
) -> Result<(), EvalExecutionError> {
    loop {
        let mut header = [0; 8];
        let n = source
            .read(&mut header[..1])
            .map_err(|_| provider_error())?;
        if n == 0 {
            return Ok(());
        }
        source
            .read_exact(&mut header[1..])
            .map_err(|_| provider_error())?;
        if header[1..4] != [0; 3] {
            return Err(provider_error());
        }
        let length =
            u32::from_be_bytes(header[4..8].try_into().map_err(|_| provider_error())?) as usize;
        if length > MAX_FRAME || !matches!(header[0], 1 | 2) {
            return Err(provider_error());
        }
        let (output, retained) = if header[0] == 1 {
            (&mut response.stdout, &mut response.retained.stdout)
        } else {
            (&mut response.stderr, &mut response.retained.stderr)
        };
        if capture == StreamCapture::Strict
            && length > MAX_CAPTURED_STREAM.saturating_sub(output.len())
        {
            return Err(provider_error());
        }
        let mut remaining = length;
        let mut buffer = [0u8; 8192];
        while remaining > 0 {
            let next = remaining.min(buffer.len());
            source
                .read_exact(&mut buffer[..next])
                .map_err(|_| provider_error())?;
            match capture {
                StreamCapture::Discard => {}
                StreamCapture::Strict => output.extend_from_slice(&buffer[..next]),
                StreamCapture::Retain => retained.push(&buffer[..next]),
            }
            remaining -= next;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::model::report::vocabulary::CauseCode;

    use super::super::RetainedOutputStream;
    use super::*;

    #[test]
    fn rejects_missing_or_out_of_range_inspected_exit_before_reward() {
        for valid in [0, 1, 255] {
            let body = serde_json::json!({"ID": "exec-id", "Running": false, "ExitCode": valid});
            assert_eq!(
                inspected_exit_status(&serde_json::to_vec(&body).unwrap(), "exec-id").unwrap(),
                valid
            );
        }
        for invalid in [serde_json::Value::Null, (-1).into(), 256.into()] {
            let body = serde_json::json!({"ID": "exec-id", "Running": false, "ExitCode": invalid});
            let error = inspected_exit_status(&serde_json::to_vec(&body).unwrap(), "exec-id")
                .expect_err("missing or invalid status cannot score");
            assert_eq!(
                error.classified_trial_cause(),
                Some(CauseCode::VerifierFailed)
            );
            assert!(!error.to_string().contains("exec-id"));
        }
        let running = br#"{"ID":"exec-id","Running":true,"ExitCode":0}"#;
        assert_eq!(
            inspected_exit_status(running, "exec-id")
                .expect_err("running verifier has no terminal proof")
                .classified_trial_cause(),
            None
        );
        assert_eq!(
            inspected_exit_status(br#"{"ID":"other","Running":false,"ExitCode":0}"#, "exec-id")
                .expect_err("mismatched verifier identity is fatal")
                .classified_trial_cause(),
            None
        );
        assert_eq!(
            inspected_exit_status(b"private-malformed-verifier", "exec-id")
                .expect_err("malformed inspected result is invalid verifier evidence")
                .classified_trial_cause(),
            Some(CauseCode::VerifierFailed)
        );
    }

    #[test]
    fn verifier_engine_response_status_is_typed_without_response_content() {
        for (expected, stage) in [
            (201, "exec create response"),
            (101, "exec start response"),
            (200, "exec inspect response"),
        ] {
            require_verifier_engine_status(expected, expected, stage)
                .expect("expected Docker Engine verifier response");
            let error = require_verifier_engine_status(503, expected, stage)
                .expect_err("unexpected response cannot establish verifier evidence");
            assert_eq!(
                error.classified_trial_cause(),
                Some(CauseCode::VerifierFailed)
            );
            assert_eq!(
                error.to_string(),
                format!("verifier evidence failed at {stage}")
            );
        }
    }

    #[test]
    fn provider_diagnostic_prefix_cannot_mint_verifier_origin() {
        let spoofed = EvalExecutionError::ProcessFailure(format!(
            "{PROVIDER_FAILURE}: private-provider-payload"
        ));
        let staged = at_stage(spoofed, "ping");
        assert_eq!(staged.classified_trial_cause(), None);
        assert!(!staged.to_string().contains("private-provider-payload"));
        assert_eq!(provider_error().classified_trial_cause(), None);
        assert_eq!(
            verifier_evidence_error("exec inspect response").classified_trial_cause(),
            Some(CauseCode::VerifierFailed)
        );
    }

    #[test]
    fn rejects_unbounded_or_ambiguous_engine_versions() {
        assert_eq!(validate_version("1.56").unwrap(), "1.56");
        assert_eq!(negotiate_version("1.57").unwrap(), "1.56");
        assert!(validate_version("1.39").is_err());
        assert!(validate_version("1.57").is_err());
        assert!(validate_version("1.56/exec").is_err());
    }

    #[test]
    fn demultiplexes_task_stderr_without_treating_daemon_prefix_as_provider_authority() {
        let task_stderr = b"Error response from daemon: task-controlled text";
        let mut response =
            b"HTTP/1.1 101 UPGRADED\r\nConnection: Upgrade\r\nUpgrade: tcp\r\n\r\n".to_vec();
        response.extend_from_slice(&[2, 0, 0, 0]);
        response.extend_from_slice(&(task_stderr.len() as u32).to_be_bytes());
        response.extend_from_slice(task_stderr);
        let result = read_response(
            BufReader::new(response.as_slice()),
            true,
            StreamCapture::Strict,
            None,
        )
        .expect("framed stderr is ordinary task output");
        assert_eq!(result.status, 101);
        assert_eq!(result.stderr, task_stderr);
        assert!(result.stdout.is_empty());
    }

    #[test]
    fn parses_bounded_chunked_engine_json_and_rejects_missing_framing() {
        let response = b"HTTP/1.1 201 Created\r\nTransfer-Encoding: chunked\r\n\r\n8\r\n{\"Id\":\"x\r\n2\r\n\"}\r\n0\r\n\r\n";
        let parsed = read_response(
            BufReader::new(response.as_slice()),
            false,
            StreamCapture::Discard,
            None,
        )
        .expect("chunked create response");
        assert_eq!(parsed.body, br#"{"Id":"x"}"#);
        let missing = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{}";
        assert!(
            read_response(
                BufReader::new(missing.as_slice()),
                false,
                StreamCapture::Discard,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_truncated_or_provider_error_frames() {
        for capture in [
            StreamCapture::Discard,
            StreamCapture::Strict,
            StreamCapture::Retain,
        ] {
            for bytes in [
                vec![1, 0, 0, 0, 0, 0, 0, 2, 1],
                vec![3, 0, 0, 0, 0, 0, 0, 0],
                vec![9, 0, 0, 0, 0, 0, 0, 0],
            ] {
                let mut response = empty_response();
                assert!(read_frames(&mut bytes.as_slice(), capture, &mut response).is_err());
            }
        }
    }

    fn empty_response() -> Response {
        Response {
            status: 101,
            headers: BTreeMap::new(),
            body: Vec::new(),
            stdout: Vec::new(),
            stderr: Vec::new(),
            retained: RetainedVerifierOutput::default(),
        }
    }

    fn frames(stream: u8, total: usize, chunk: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut written = 0;
        while written < total {
            let length = chunk.min(total - written);
            bytes.extend_from_slice(&[stream, 0, 0, 0]);
            bytes.extend_from_slice(&(length as u32).to_be_bytes());
            bytes.extend((written..written + length).map(|index| (index % 251) as u8));
            written += length;
        }
        bytes
    }

    /// A verbose verifier past the strict bound is refused when captured for
    /// details, but retention keeps its exact head and tail and never refuses.
    #[test]
    fn retention_keeps_exact_head_and_tail_where_strict_capture_refuses() {
        let total = MAX_CAPTURED_STREAM + RetainedOutputStream::TAIL_BYTES + 12_345;
        let mut bytes = frames(1, total, MAX_FRAME);
        bytes.extend(frames(2, 10, 10));
        let mut strict = empty_response();
        assert!(read_frames(&mut bytes.as_slice(), StreamCapture::Strict, &mut strict).is_err());

        let mut retained = empty_response();
        read_frames(&mut bytes.as_slice(), StreamCapture::Retain, &mut retained).unwrap();
        assert!(retained.stdout.is_empty() && retained.stderr.is_empty());
        let stdout = &retained.retained.stdout;
        let expected: Vec<u8> = (0..total).map(|index| (index % 251) as u8).collect();
        let head = RetainedOutputStream::HEAD_BYTES;
        let tail = RetainedOutputStream::TAIL_BYTES;
        assert_eq!(stdout.observed_bytes(), total as u64);
        assert_eq!(stdout.omitted_bytes(), (total - head - tail) as u64);
        assert_eq!(stdout.omitted_at(), Some(head));
        let kept = stdout.retained();
        assert_eq!(&kept[..head], &expected[..head]);
        assert_eq!(&kept[head..], &expected[total - tail..]);
        assert_eq!(retained.retained.stderr.retained(), expected[..10].to_vec());
        assert_eq!(retained.retained.stderr.omitted_at(), None);
    }

    #[test]
    fn retention_is_exact_when_the_stream_fits() {
        let mut response = empty_response();
        read_frames(
            &mut frames(1, 70_000, 3_000).as_slice(),
            StreamCapture::Retain,
            &mut response,
        )
        .unwrap();
        let stdout = &response.retained.stdout;
        let expected: Vec<u8> = (0..70_000).map(|index| (index % 251) as u8).collect();
        assert_eq!(stdout.retained(), expected);
        assert_eq!(
            (stdout.observed_bytes(), stdout.omitted_bytes()),
            (70_000, 0)
        );
        assert_eq!(stdout.omitted_at(), None);
    }
}
