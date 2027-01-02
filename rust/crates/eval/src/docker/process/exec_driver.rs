// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Low-level docker exec process driver with terminal cleanup deadlines.

use super::*;
use crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES;

pub(super) fn docker_exec_bounded(
    clock: Rc<dyn Clock>,
    container: &str,
    arguments: &[&str],
    action: &str,
    phase: EvalExecutionPhase,
    timeout: Duration,
    secrets: &BTreeMap<super::super::EnvName, super::super::SecretValue>,
) -> Result<(), EvalExecutionError> {
    let mut command = Command::new("docker");
    command.args(arguments);
    docker_exec_command_bounded(clock, command, container, action, phase, timeout, secrets)
}

/// Runs an already-built docker exec client under the exec deadline and
/// terminal cleanup fence, retaining a bounded, redacted stderr diagnostic for
/// a failed client.
///
/// The exec poll loop drains stderr itself, so a descendant that inherited
/// the pipe cannot hold the call past its deadline: a successful client
/// returns as soon as it exits, and a failed client waits at most two seconds,
/// never past the exec deadline, for the complete diagnostic.
pub fn docker_exec_command_bounded(
    clock: Rc<dyn Clock>,
    mut command: Command,
    container: &str,
    action: &str,
    phase: EvalExecutionPhase,
    timeout: Duration,
    secrets: &BTreeMap<super::super::EnvName, super::super::SecretValue>,
) -> Result<(), EvalExecutionError> {
    let mut child = command
        // Exec stdout is not part of the evaluation contract.
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| EvalExecutionError::ProcessSpawn(format!("docker {action}")))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| {
            EvalExecutionError::ProcessFailure(format!("docker {action} did not provide stderr"))
        })
        .and_then(|stderr| {
            ExecStderrCapture::new(stderr).map_err(|_| {
                EvalExecutionError::ProcessFailure(format!("docker {action} pipe setup failed"))
            })
        });
    let stderr = match stderr {
        Ok(stderr) => stderr,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
    };
    let deadline_ns = provider_deadline_ns(&clock, timeout);
    let mut process = CapturedExecChild {
        client: DockerExecChild { child },
        stderr,
        failed_status: None,
    };
    // Cleanup failures carry their own typed errors; only a failure of the
    // exec client itself is reported with the client's stderr diagnostic.
    let has_cleanup_failed = std::cell::Cell::new(false);
    let cleanup_clock = clock.clone();
    let mut remove = |container: &str, deadline| {
        let removal = remove_timed_out_container(cleanup_clock.clone(), container, deadline);
        has_cleanup_failed.set(removal.is_err());
        removal
    };
    let execution = drive_docker_exec(
        clock.clone(),
        &mut process,
        container,
        phase,
        timeout,
        &mut remove,
        &mut std::thread::sleep,
    );
    match execution {
        Ok(()) => Ok(()),
        Err(EvalExecutionError::ProcessFailure(reason)) if !has_cleanup_failed.get() => {
            let CapturedExecChild {
                mut stderr,
                failed_status,
                ..
            } = process;
            stderr.settle(&clock, deadline_ns, &mut std::thread::sleep);
            // A client exit carries its typed status; a failed client
            // observation keeps its own reason in that slot.
            let status = failed_status.unwrap_or(reason);
            Err(EvalExecutionError::ProcessFailure(docker_command_failure(
                "docker exec",
                container,
                phase,
                &status,
                &stderr.redacted_diagnostic(secrets),
            )))
        }
        Err(EvalExecutionError::ProcessFailure(reason)) => Err(EvalExecutionError::ProcessFailure(
            format!("{action} ({phase}): {reason}"),
        )),
        Err(error) => Err(error),
    }
}

/// Most nonblocking reads one exec poll spends on stderr, so a chatty client
/// cannot keep the poll loop from its deadline check.
const EXEC_STDERR_MAX_READS_PER_POLL: usize = 64;

/// Large reads avoid turning sustained diagnostic output into a syscall-bound
/// pump while retaining the per-poll read-count bound and deadline checks.
const EXEC_STDERR_READ_BUFFER_BYTES: usize = 64 * 1024;

/// Longest a failed exec waits for its stderr to close after the client
/// exited, matching the bounded output pump's post-exit pipe allowance. The
/// wait never runs past the exec's own deadline.
const EXEC_STDERR_SETTLE_NS: i64 = 2_000_000_000;

/// Poll-count bound on the settle wait, so it terminates even under a clock
/// that does not advance while the thread sleeps.
const EXEC_STDERR_SETTLE_POLLS: usize = (EXEC_STDERR_SETTLE_NS / DOCKER_EXEC_POLL_NS) as usize + 1;

/// Nonblocking, bounded capture of a docker exec client's stderr, drained by
/// the exec poll loop instead of a reader thread.
///
/// Every client poll pumps it, so the diagnostic never fills the pipe and
/// stalls the client, and no read can wait outside the exec deadline and
/// cleanup fence. Dropping the capture closes the read end: no thread or
/// descriptor outlives the call even when a descendant still holds the pipe.
struct ExecStderrCapture {
    pipe: std::process::ChildStderr,
    captured: Vec<u8>,
    is_over_budget: bool,
    is_closed: bool,
    has_read_failed: bool,
}

impl ExecStderrCapture {
    fn new(pipe: std::process::ChildStderr) -> io::Result<Self> {
        // Windows reads peek the anonymous pipe instead of blocking.
        #[cfg(not(windows))]
        super::super::engine_exec::set_nonblocking(&pipe)?;
        Ok(Self {
            pipe,
            captured: Vec::new(),
            is_over_budget: false,
            is_closed: false,
            has_read_failed: false,
        })
    }

    /// Wait until the pipe is readable, closed, or the bounded poll expires.
    /// Returning after an interrupt lets the outer loop re-check its deadline.
    #[cfg(unix)]
    fn wait_for_output(&self, timeout: Duration) -> io::Result<()> {
        use std::os::fd::AsRawFd;

        let mut descriptor = libc::pollfd {
            fd: self.pipe.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let timeout_ms = timeout.as_millis().min(i32::MAX as u128) as i32;
        // SAFETY: descriptor points to one initialized pollfd for this call;
        // the child pipe remains owned by self and outlives the poll.
        let result = unsafe { libc::poll(&mut descriptor, 1, timeout_ms) };
        if result >= 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted {
            Ok(())
        } else {
            Err(error)
        }
    }

    fn is_settled(&self) -> bool {
        self.is_closed || self.has_read_failed
    }

    /// Drains what the pipe holds now; returns whether any read made progress.
    /// Bytes past the capture budget are read and discarded so the client
    /// never blocks on a full pipe; the overflow withholds the diagnostic.
    fn pump(&mut self) -> bool {
        let mut buffer = [0_u8; EXEC_STDERR_READ_BUFFER_BYTES];
        let mut has_progressed = false;
        for _ in 0..EXEC_STDERR_MAX_READS_PER_POLL {
            if self.is_settled() {
                break;
            }
            match read_docker_pipe(&mut self.pipe, &mut buffer) {
                Ok(Some(0)) => {
                    self.is_closed = true;
                    has_progressed = true;
                }
                Ok(Some(read)) => {
                    has_progressed = true;
                    let retained = read
                        .min(MAX_DOCKER_COMMAND_OUTPUT_BYTES.saturating_sub(self.captured.len()));
                    self.captured.extend_from_slice(&buffer[..retained]);
                    self.is_over_budget |= retained < read;
                }
                Ok(None) => break,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => self.has_read_failed = true,
            }
        }
        has_progressed
    }

    /// Waits for the failed client's stderr to close, bounded by
    /// [`EXEC_STDERR_SETTLE_NS`] and by the exec deadline.
    fn settle<W: BlockingWait>(&mut self, clock: &Rc<dyn Clock>, deadline_ns: i64, wait: &mut W) {
        let settle_deadline_ns =
            deadline_ns.min(clock.now_ns().saturating_add(EXEC_STDERR_SETTLE_NS));
        for _ in 0..EXEC_STDERR_SETTLE_POLLS {
            if self.pump() {
                if self.is_settled() {
                    return;
                }
                continue;
            }
            let remaining_ns = settle_deadline_ns.saturating_sub(clock.now_ns());
            if self.is_settled() || remaining_ns <= 0 {
                return;
            }
            wait.block_for(Duration::from_nanos(
                remaining_ns.min(DOCKER_EXEC_POLL_NS) as u64
            ));
        }
    }

    /// The redacted complete stream. Redaction needs the whole stream, so an
    /// overflowed, unreadable or still-open capture is withheld rather than
    /// cut where a secret could straddle the end.
    fn redacted_diagnostic(
        self,
        secrets: &BTreeMap<super::super::EnvName, super::super::SecretValue>,
    ) -> String {
        if !self.is_closed || self.is_over_budget || self.has_read_failed {
            return WITHHELD_DOCKER_DIAGNOSTIC.to_owned();
        }
        match redact_docker_output(self.captured, secrets) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(_) => WITHHELD_DOCKER_DIAGNOSTIC.to_owned(),
        }
    }
}

/// A plain docker exec client whose stderr each poll drains.
struct CapturedExecChild {
    client: DockerExecChild,
    stderr: ExecStderrCapture,
    /// The failed client's exit status, as the poll loop observed it.
    failed_status: Option<String>,
}

impl DockerExecProcess for CapturedExecChild {
    fn try_wait(&mut self) -> Result<DockerExecState, String> {
        self.stderr.pump();
        let state = self.client.try_wait()?;
        if let DockerExecState::Failed(status) = &state {
            self.failed_status = Some(status.clone());
        }
        Ok(state)
    }

    fn wait_for_output(&mut self, duration: Duration, wait: &mut dyn BlockingWait) {
        #[cfg(unix)]
        if !self.stderr.is_settled() && self.stderr.wait_for_output(duration).is_ok() {
            return;
        }
        wait.block_for(duration);
    }

    fn kill(&mut self) -> Result<(), String> {
        self.client.kill()
    }
}

pub(super) const DOCKER_EXEC_POLL_NS: i64 = 10_000_000;

// ---------------------------------------------------------------------------
// Health probes: authority-launched exec with exact in-container stop.
//
// A health probe runs under the container's staged command authority so a
// probe deadline can stop the exact in-container process group with proof
// (`terminate`) instead of force-removing the task container and its
// evidence. The local docker client's exit is never treated as proof of the
// remote command's stop: only the authority's proven group termination
// preserves the container. Any unprovable settlement keeps the bounded
// exec's container-removal cleanup, and a timed-out or unproven probe is
// never reported as successful readiness.

/// Bound on the in-container group-termination proof exec, matching the
/// asynchronous authority consumer's helper limit.
#[cfg(unix)]
const HEALTH_TERMINATE_TIMEOUT: Duration = Duration::from_secs(3);

/// Bound synchronous drain work so sustained output returns to the probe deadline.
#[cfg(unix)]
const HEALTH_PROBE_MAX_READS_PER_POLL: usize = 64;

/// The authority's group header is one bounded line.
#[cfg(any(unix, test))]
const HEALTH_PROBE_MAX_HEADER_BYTES: usize = 65_536;

/// The in-container process-group lineage recorded at authority launch: the
/// exact identity `terminate` later proves dead.
#[cfg(any(unix, test))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ProbeLaunch {
    pgid: u32,
    start: u64,
    baseline: String,
}

/// Strict parser for the authority's `AIPERF-PGID-v1` header line (without
/// the trailing newline). The terminate helper revalidates everything on its
/// own side; this parse only decides which identity to offer it.
#[cfg(any(unix, test))]
fn parse_probe_launch(header: &[u8]) -> Result<ProbeLaunch, ()> {
    let text = std::str::from_utf8(header).map_err(|_| ())?;
    let mut fields = text.split_ascii_whitespace();
    if fields.next() != Some("AIPERF-PGID-v1") {
        return Err(());
    }
    let pgid: u32 = fields.next().ok_or(())?.parse().map_err(|_| ())?;
    let start: u64 = fields.next().ok_or(())?.parse().map_err(|_| ())?;
    if !(2..=i32::MAX as u32).contains(&pgid) || start == 0 {
        return Err(());
    }
    let mut identities = std::collections::BTreeSet::new();
    for field in fields {
        let (pid, birth) = field.split_once(':').ok_or(())?;
        let pid: u32 = pid.parse().map_err(|_| ())?;
        let birth: u64 = birth.parse().map_err(|_| ())?;
        if pid == 0 || birth == 0 || !identities.insert((pid, birth)) || identities.len() > 4097 {
            return Err(());
        }
    }
    if !identities.contains(&(pgid, start)) {
        return Err(());
    }
    let baseline = identities
        .iter()
        .map(|(pid, birth)| format!("{pid}:{birth}"))
        .collect::<Vec<_>>()
        .join(" ");
    Ok(ProbeLaunch {
        pgid,
        start,
        baseline,
    })
}

/// Incremental parser state for the authority's framed launch stream.
#[cfg(any(unix, test))]
enum ProbeStreamState {
    /// The bounded `AIPERF-PGID-v1` header line is still accumulating.
    Header,
    /// The five-byte frame prefix (kind byte + little-endian length).
    FramePrefix,
    /// A supervised output chunk is being drained and discarded.
    DiscardPayload { remaining: u32 },
    /// The four-byte authenticated completion payload.
    CompletionPayload,
    /// The authenticated completion frame was consumed.
    Done,
}

/// Incremental parser for the authority's bounded launch stream: one header
/// line, then length-prefixed frames. Probe output frames are drained and
/// discarded (probe output is not part of the evaluation contract); only the
/// authenticated completion frame carries the probe's exact exit code.
#[cfg(any(unix, test))]
struct ProbeStreamParser {
    state: ProbeStreamState,
    pending: Vec<u8>,
    launched: Option<ProbeLaunch>,
    completion: Option<i32>,
}

#[cfg(any(unix, test))]
impl ProbeStreamParser {
    fn new() -> Self {
        Self {
            state: ProbeStreamState::Header,
            pending: Vec::new(),
            launched: None,
            completion: None,
        }
    }

    fn launched(&self) -> Option<&ProbeLaunch> {
        self.launched.as_ref()
    }

    fn completion(&self) -> Option<i32> {
        self.completion
    }

    /// Feed freshly read bytes; an error is a protocol violation.
    fn feed(&mut self, mut bytes: &[u8]) -> Result<(), ()> {
        while !bytes.is_empty() {
            match self.state {
                ProbeStreamState::Header => {
                    let Some(newline) = bytes.iter().position(|byte| *byte == b'\n') else {
                        self.pending.extend_from_slice(bytes);
                        if self.pending.len() >= HEALTH_PROBE_MAX_HEADER_BYTES {
                            return Err(());
                        }
                        return Ok(());
                    };
                    self.pending.extend_from_slice(&bytes[..newline]);
                    if self.pending.len() >= HEALTH_PROBE_MAX_HEADER_BYTES {
                        return Err(());
                    }
                    let launch = parse_probe_launch(&self.pending)?;
                    self.launched = Some(launch);
                    self.pending.clear();
                    self.state = ProbeStreamState::FramePrefix;
                    bytes = &bytes[newline + 1..];
                }
                ProbeStreamState::FramePrefix => {
                    let needed = 5 - self.pending.len();
                    let take = needed.min(bytes.len());
                    self.pending.extend_from_slice(&bytes[..take]);
                    bytes = &bytes[take..];
                    if self.pending.len() < 5 {
                        return Ok(());
                    }
                    let kind = self.pending[0];
                    let length = u32::from_le_bytes(self.pending[1..5].try_into().map_err(|_| ())?);
                    self.pending.clear();
                    match kind {
                        1 => {
                            self.state = ProbeStreamState::DiscardPayload { remaining: length };
                        }
                        2 if length == 4 => self.state = ProbeStreamState::CompletionPayload,
                        _ => return Err(()),
                    }
                }
                ProbeStreamState::DiscardPayload { remaining } => {
                    let take = (remaining as usize).min(bytes.len());
                    bytes = &bytes[take..];
                    let left = remaining - take as u32;
                    self.state = if left == 0 {
                        ProbeStreamState::FramePrefix
                    } else {
                        ProbeStreamState::DiscardPayload { remaining: left }
                    };
                }
                ProbeStreamState::CompletionPayload => {
                    let needed = 4 - self.pending.len();
                    let take = needed.min(bytes.len());
                    self.pending.extend_from_slice(&bytes[..take]);
                    bytes = &bytes[take..];
                    if self.pending.len() < 4 {
                        return Ok(());
                    }
                    let code = i32::from_le_bytes(self.pending[..4].try_into().map_err(|_| ())?);
                    self.pending.clear();
                    self.completion = Some(code);
                    self.state = ProbeStreamState::Done;
                }
                ProbeStreamState::Done => return Err(()),
            }
        }
        Ok(())
    }
}

/// A health-probe authority client: the bounded docker exec child plus its
/// framed stdout, abstracted so the drive loop stays deterministic in tests.
#[cfg(unix)]
pub(super) trait HealthProbeProcess: DockerExecProcess {
    /// Non-blocking framed-stream read: Ok(None) is no data yet, Ok(Some(0))
    /// is end of stream.
    fn read_stream(&mut self, buffer: &mut [u8]) -> Result<Option<usize>, String>;
}

/// The framed-stream decision of one health-probe poll.
#[cfg(unix)]
#[derive(Debug, PartialEq, Eq)]
enum HealthProbeStep {
    /// No terminal fact yet.
    Running,
    /// The authority authenticated the probe's exact exit code.
    Exited(i32),
    /// The probe reached its absolute deadline before completion was accepted.
    TimedOut { launch: Option<ProbeLaunch> },
    /// The stream ended or broke without an authenticated completion.
    Interrupted { launch: Option<ProbeLaunch> },
}

/// Clock-agnostic health-probe drive state; the outer loop supplies fresh
/// time and executes the returned decision.
#[cfg(unix)]
struct HealthProbeDrive {
    deadline_ns: i64,
    parser: ProbeStreamParser,
    client_terminal: Option<DockerExecState>,
    stream_eof: bool,
}

#[cfg(unix)]
impl HealthProbeDrive {
    fn new(now_ns: i64, timeout: Duration) -> Self {
        Self {
            deadline_ns: now_ns.saturating_add(timeout.as_nanos().min(i64::MAX as u128) as i64),
            parser: ProbeStreamParser::new(),
            client_terminal: None,
            stream_eof: false,
        }
    }

    fn deadline_ns(&self) -> i64 {
        self.deadline_ns
    }

    fn client_terminal(&self) -> Option<&DockerExecState> {
        self.client_terminal.as_ref()
    }

    fn launch(&self) -> Option<&ProbeLaunch> {
        self.parser.launched()
    }

    fn step(
        &mut self,
        now_ns: i64,
        process: &mut impl HealthProbeProcess,
    ) -> Result<HealthProbeStep, String> {
        if let Some(code) = self.parser.completion() {
            return Ok(HealthProbeStep::Exited(code));
        }
        if now_ns >= self.deadline_ns {
            return Ok(HealthProbeStep::TimedOut {
                launch: self.parser.launched().cloned(),
            });
        }
        if self.client_terminal.is_none() {
            let state = process.try_wait()?;
            if state.is_terminal() {
                self.client_terminal = Some(state);
            }
        }
        let mut buffer = [0u8; 8192];
        for _ in 0..HEALTH_PROBE_MAX_READS_PER_POLL {
            match process.read_stream(&mut buffer)? {
                None => break,
                Some(0) => {
                    self.stream_eof = true;
                    break;
                }
                Some(count) => {
                    if self.parser.feed(&buffer[..count]).is_err() {
                        self.stream_eof = true;
                        break;
                    }
                }
            }
        }
        if let Some(code) = self.parser.completion() {
            return Ok(HealthProbeStep::Exited(code));
        }
        if self.stream_eof {
            return Ok(HealthProbeStep::Interrupted {
                launch: self.parser.launched().cloned(),
            });
        }
        Ok(HealthProbeStep::Running)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum DockerExecState {
    Running,
    Succeeded,
    Failed(String),
}

impl DockerExecState {
    fn is_terminal(&self) -> bool {
        !matches!(self, Self::Running)
    }
}

pub(super) trait DockerExecProcess {
    fn try_wait(&mut self) -> Result<DockerExecState, String>;
    /// Wait for readable output when the concrete process can observe it;
    /// deterministic fakes and other implementations use the injected wait.
    fn wait_for_output(&mut self, duration: Duration, wait: &mut dyn BlockingWait) {
        wait.block_for(duration);
    }
    fn kill(&mut self) -> Result<(), String>;
}

pub(super) struct DockerExecChild {
    pub(super) child: Child,
}

impl DockerExecProcess for DockerExecChild {
    fn try_wait(&mut self) -> Result<DockerExecState, String> {
        self.child
            .try_wait()
            .map_err(|error| error.to_string())?
            .map_or_else(
                || Ok(DockerExecState::Running),
                |status| {
                    if status.success() {
                        Ok(DockerExecState::Succeeded)
                    } else {
                        Ok(DockerExecState::Failed(status.to_string()))
                    }
                },
            )
    }

    fn kill(&mut self) -> Result<(), String> {
        self.child.kill().map_err(|error| error.to_string())
    }
}

/// The blocking wait between polls of a synchronous Docker provider loop.
///
/// These exec polling loops block the calling thread instead of nesting a
/// Tokio `block_on` when the caller happens to be a Tokio task: production
/// passes `std::thread::sleep`. Tests inject `ScriptedWait`, which records each
/// requested duration and moves its fixture clock without driving an event pump.
pub(super) trait BlockingWait {
    /// Block the calling thread for `duration`.
    fn block_for(&mut self, duration: Duration);
}

impl<W: FnMut(Duration)> BlockingWait for W {
    fn block_for(&mut self, duration: Duration) {
        self(duration);
    }
}

/// Scripted provider time: each requested wait is logged and moves the
/// fixture clock by exactly that duration. No event pump or waker is involved.
#[cfg(test)]
pub(super) struct ScriptedWait {
    clock: Rc<ScriptedClock>,
    /// Every duration the provider loop asked to wait, in order.
    pub(super) log: Vec<Duration>,
}

#[cfg(test)]
impl ScriptedWait {
    pub(super) fn new() -> Self {
        Self {
            clock: Rc::new(ScriptedClock(Cell::new(0))),
            log: Vec::new(),
        }
    }

    /// The fixture clock this wait advances.
    pub(super) fn clock(&self) -> Rc<ScriptedClock> {
        self.clock.clone()
    }
}

#[cfg(test)]
impl BlockingWait for ScriptedWait {
    fn block_for(&mut self, duration: Duration) {
        let elapsed = i64::try_from(duration.as_nanos()).expect("bounded scripted wait");
        self.clock.0.set(self.clock.0.get().saturating_add(elapsed));
        self.log.push(duration);
    }
}

/// The fixture clock behind `ScriptedWait`; it moves only when the wait or
/// the test sets it.
#[cfg(test)]
pub(super) struct ScriptedClock(Cell<i64>);

#[cfg(test)]
impl ScriptedClock {
    /// Move the fixture clock to `now_ns`.
    pub(super) fn set(&self, now_ns: i64) {
        self.0.set(now_ns);
    }
}

#[cfg(test)]
impl Clock for ScriptedClock {
    fn now_ns(&self) -> i64 {
        self.0.get()
    }

    fn sleep(self: Rc<Self>, _: i64) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
        panic!("synchronous Docker provider loops wait through their injected BlockingWait")
    }

    fn drive(
        self: Rc<Self>,
        _: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        panic!("synchronous Docker provider loops never drive their clock")
    }
}

pub(super) fn drive_docker_exec<P, F, W>(
    clock: Rc<dyn Clock>,
    process: &mut P,
    container: &str,
    phase: EvalExecutionPhase,
    timeout: Duration,
    remove: &mut F,
    wait: &mut W,
) -> Result<(), EvalExecutionError>
where
    P: DockerExecProcess,
    F: for<'a> FnMut(&'a str, Duration) -> Result<(), EvalExecutionError>,
    W: BlockingWait,
{
    let deadline = clock
        .now_ns()
        .saturating_add(timeout.as_nanos().min(i64::MAX as u128) as i64);
    loop {
        if clock.now_ns() >= deadline {
            return terminate_timed_out_exec(
                clock, process, container, phase, timeout, false, remove, wait,
            );
        }
        let state = process.try_wait().map_err(|reason| {
            EvalExecutionError::ProcessFailure(format!("docker exec process check: {reason}"))
        })?;
        if clock.now_ns() >= deadline {
            return terminate_timed_out_exec(
                clock,
                process,
                container,
                phase,
                timeout,
                state.is_terminal(),
                remove,
                wait,
            );
        }
        match state {
            DockerExecState::Succeeded => return Ok(()),
            DockerExecState::Failed(status) => {
                return Err(EvalExecutionError::ProcessFailure(format!(
                    "docker exec exited with {status}"
                )));
            }
            DockerExecState::Running => {
                let remaining_ns = deadline.saturating_sub(clock.now_ns());
                // A real client waits on stderr readiness, so a writer can wake
                // the pump immediately instead of losing a fixed poll interval.
                // Other process implementations retain the injected bounded wait.
                let slice_ns = remaining_ns.min(DOCKER_EXEC_POLL_NS) as u64;
                process.wait_for_output(Duration::from_nanos(slice_ns), wait);
            }
        }
    }
}

pub const TERMINAL_DOCKER_CLEANUP_NS: i64 = 10_000_000_000;

// All parameters are required; a builder struct would add more complexity than it removes.
#[allow(clippy::too_many_arguments)]
fn terminate_timed_out_exec<P, F, W>(
    clock: Rc<dyn Clock>,
    process: &mut P,
    container: &str,
    phase: EvalExecutionPhase,
    timeout: Duration,
    has_observed_terminal_client: bool,
    remove: &mut F,
    wait: &mut W,
) -> Result<(), EvalExecutionError>
where
    P: DockerExecProcess,
    F: for<'a> FnMut(&'a str, Duration) -> Result<(), EvalExecutionError>,
    W: BlockingWait,
{
    let cleanup_deadline = clock.now_ns().saturating_add(TERMINAL_DOCKER_CLEANUP_NS);
    let kill = (!has_observed_terminal_client).then(|| process.kill());
    let reap = wait_for_docker_client_exit(clock.clone(), process, cleanup_deadline, wait);
    let removal_deadline = remaining_provider_deadline(&clock, cleanup_deadline, container)
        .unwrap_or(Duration::from_nanos(1));
    remove(container, removal_deadline)?;
    let uncertainties = [
        kill.and_then(Result::err)
            .map(|reason| format!("could not kill docker exec client: {reason}")),
        reap.err()
            .map(|reason| format!("could not reap docker exec client: {reason}")),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    if !uncertainties.is_empty() {
        return Err(EvalExecutionError::TerminalUncertainty {
            phase,
            container: container.to_owned(),
            reason: uncertainties.join("; "),
        });
    }
    Err(EvalExecutionError::Timeout { phase, timeout })
}

fn wait_for_docker_client_exit<P: DockerExecProcess, W: BlockingWait>(
    clock: Rc<dyn Clock>,
    process: &mut P,
    deadline_ns: i64,
    wait: &mut W,
) -> Result<(), String> {
    loop {
        match process.try_wait()? {
            DockerExecState::Succeeded | DockerExecState::Failed(_) => return Ok(()),
            DockerExecState::Running => {}
        }
        let remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
        if remaining_ns <= 0 {
            return Err("timed out reaping docker exec client".to_owned());
        }
        wait.block_for(Duration::from_nanos(
            remaining_ns.min(DOCKER_EXEC_POLL_NS) as u64
        ));
    }
}

/// Bounded health-probe exec through the container's staged command
/// authority: the probe's deadline stops the exact in-container process group
/// with proof, so a slow probe does not cost the task container and its
/// evidence. Builds without the staged authority and virtual-clock suites
/// keep the plain bounded exec, including its container-removal cleanup.
pub(super) fn docker_exec_health_probe_bounded(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    action: &str,
    timeout: Duration,
) -> Result<(), EvalExecutionError> {
    #[cfg(unix)]
    if !clock.is_virtual() && crate::docker::command_timeout::command_authority_available() {
        return health_probe_authority_exec(clock, request, action, timeout);
    }
    let arguments = docker_exec_arguments(request);
    let references = arguments.iter().map(String::as_str).collect::<Vec<_>>();
    docker_exec_bounded(
        clock,
        request.container(),
        &references,
        action,
        request.phase(),
        timeout,
        request.secret_environment(),
    )
}

/// Re-admission of the staged command authority from the daemon's own inspect
/// record before any probe bytes flow, matching the asynchronous command
/// path's per-command proof.
#[cfg(unix)]
fn admit_health_probe_authority(
    clock: &Rc<dyn Clock>,
    request: &DockerExecRequest,
) -> Result<(), EvalExecutionError> {
    let phase = request.phase();
    let container = request.container();
    let mut output = Vec::new();
    let (status, _diagnostic) = docker_output_stream_bounded(
        clock.clone(),
        &[
            "inspect".to_owned(),
            "--type".to_owned(),
            "container".to_owned(),
            "--format".to_owned(),
            "{{json .}}".to_owned(),
            container.to_owned(),
        ],
        container,
        phase,
        Duration::from_secs(3),
        &mut output,
        MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        "docker",
        None,
    )?;
    if !status.success()
        || crate::docker::command_timeout::validate_authority_inspect(&output, container).is_err()
    {
        return Err(EvalExecutionError::TerminalUncertainty {
            phase,
            container: container.to_owned(),
            reason: "health probe command authority admission failed".to_owned(),
        });
    }
    Ok(())
}

#[cfg(unix)]
fn health_probe_authority_exec(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    action: &str,
    timeout: Duration,
) -> Result<(), EvalExecutionError> {
    let phase = request.phase();
    let container = request.container();
    admit_health_probe_authority(&clock, request)?;
    if request.public_arguments().is_empty() {
        return Err(EvalExecutionError::InvalidRecipe("health probe argv"));
    }
    let mut launch_arguments = Vec::with_capacity(request.public_arguments().len() + 2);
    launch_arguments.push(crate::docker::command_timeout::AUTHORITY_EXECUTABLE.to_owned());
    launch_arguments.push("launch-argv".to_owned());
    launch_arguments.extend(request.public_arguments().iter().cloned());
    let launch_request = DockerExecRequest::new(
        container,
        launch_arguments,
        request.public_environment().clone(),
        request.secret_environment().clone(),
    )
    .with_phase(
        phase,
        request.user(),
        request.workdir(),
        request.network_lease(),
        None,
    );
    let arguments = docker_exec_arguments(&launch_request);
    let mut command = Command::new("docker");
    command
        .args(&arguments)
        .stdin(Stdio::null())
        // The framed stream is the authority's supervised stdout; probe output
        // frames are drained and discarded. Stderr is drained separately for a
        // bounded, redacted diagnostic if authority launch fails.
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = spawn_host_command_retried(&mut command)
        .map_err(|_| EvalExecutionError::ProcessSpawn(format!("docker {action}")))?;
    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(EvalExecutionError::ProcessFailure(
            "health probe authority stdout missing".to_owned(),
        ));
    };
    if super::super::engine_exec::set_nonblocking(&stdout).is_err() {
        let _ = child.kill();
        let _ = child.wait();
        return Err(EvalExecutionError::ProcessFailure(
            "health probe authority pipe setup failed".to_owned(),
        ));
    }
    let Some(stderr) = child.stderr.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(EvalExecutionError::ProcessFailure(
            "health probe authority stderr missing".to_owned(),
        ));
    };
    let Ok(stderr) = ExecStderrCapture::new(stderr) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(EvalExecutionError::ProcessFailure(
            "health probe authority pipe setup failed".to_owned(),
        ));
    };
    let mut process = HealthProbeChild {
        child,
        stdout,
        stderr,
    };
    let terminate_clock = clock.clone();
    let mut terminate = |launch: &ProbeLaunch| -> Result<(), EvalExecutionError> {
        let helper = DockerExecRequest::new(
            container,
            [
                crate::docker::command_timeout::AUTHORITY_EXECUTABLE.to_owned(),
                "terminate".to_owned(),
                launch.pgid.to_string(),
                launch.start.to_string(),
                launch.baseline.clone(),
            ],
            request.public_environment().clone(),
            request.secret_environment().clone(),
        )
        .with_phase(
            phase,
            request.user(),
            request.workdir(),
            request.network_lease(),
            Some(HEALTH_TERMINATE_TIMEOUT),
        );
        let arguments = docker_exec_arguments(&helper);
        let mut discarded = Vec::new();
        let (status, _diagnostic) = docker_output_stream_bounded(
            terminate_clock.clone(),
            &arguments,
            container,
            phase,
            HEALTH_TERMINATE_TIMEOUT,
            &mut discarded,
            4096,
            "docker",
            None,
        )?;
        if !status.success() {
            return Err(EvalExecutionError::TerminalUncertainty {
                phase,
                container: container.to_owned(),
                reason: "command authority could not prove the health probe group stopped"
                    .to_owned(),
            });
        }
        Ok(())
    };
    // Cleanup failures carry their own typed errors; only a failure of the
    // probe client itself is reported with the client's stderr diagnostic.
    let has_cleanup_failed = std::cell::Cell::new(false);
    let remove_clock = clock.clone();
    let mut remove = |container: &str, deadline| {
        let removal = remove_timed_out_container(remove_clock.clone(), container, deadline);
        has_cleanup_failed.set(removal.is_err());
        removal
    };
    let deadline_ns = provider_deadline_ns(&clock, timeout);
    let execution = drive_health_probe_real(
        clock.clone(),
        &mut process,
        container,
        timeout,
        &mut terminate,
        &mut remove,
    );
    match execution {
        Ok(()) => Ok(()),
        Err(EvalExecutionError::ProcessFailure(reason)) if !has_cleanup_failed.get() => {
            let HealthProbeChild { mut stderr, .. } = process;
            stderr.settle(&clock, deadline_ns, &mut std::thread::sleep);
            Err(EvalExecutionError::ProcessFailure(docker_command_failure(
                "docker exec",
                container,
                phase,
                &reason,
                &stderr.redacted_diagnostic(request.secret_environment()),
            )))
        }
        Err(EvalExecutionError::ProcessFailure(reason)) => Err(EvalExecutionError::ProcessFailure(
            format!("{action} ({phase}): {reason}"),
        )),
        Err(error) => Err(error),
    }
}

#[cfg(unix)]
struct HealthProbeChild {
    child: Child,
    stdout: ChildStdout,
    stderr: ExecStderrCapture,
}

#[cfg(unix)]
impl DockerExecProcess for HealthProbeChild {
    fn try_wait(&mut self) -> Result<DockerExecState, String> {
        // Each client poll drains stderr, keeping its diagnostic inside the
        // probe deadline and cleanup fence.
        self.stderr.pump();
        self.child
            .try_wait()
            .map_err(|error| error.to_string())?
            .map_or_else(
                || Ok(DockerExecState::Running),
                |status| {
                    if status.success() {
                        Ok(DockerExecState::Succeeded)
                    } else {
                        Ok(DockerExecState::Failed(status.to_string()))
                    }
                },
            )
    }

    fn kill(&mut self) -> Result<(), String> {
        self.child.kill().map_err(|error| error.to_string())
    }
}

#[cfg(unix)]
impl HealthProbeProcess for HealthProbeChild {
    fn read_stream(&mut self, buffer: &mut [u8]) -> Result<Option<usize>, String> {
        match self.stdout.read(buffer) {
            Ok(count) => Ok(Some(count)),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(error.to_string()),
        }
    }
}

/// Kill the local client if it is still running, then reap it within the
/// terminal cleanup bound. A client kill is local observation hygiene, never
/// proof of the remote probe's stop.
#[cfg(unix)]
fn reap_health_probe_client<P: HealthProbeProcess>(
    clock: &Rc<dyn Clock>,
    process: &mut P,
) -> Result<(), String> {
    let deadline_ns = clock.now_ns().saturating_add(TERMINAL_DOCKER_CLEANUP_NS);
    let kill = match process.try_wait()? {
        state if state.is_terminal() => None,
        _ => Some(process.kill()),
    };
    let reap =
        wait_for_docker_client_exit(clock.clone(), process, deadline_ns, &mut std::thread::sleep);
    let uncertainties = [
        kill.and_then(Result::err)
            .map(|reason| format!("could not kill docker exec client: {reason}")),
        reap.err()
            .map(|reason| format!("could not reap docker exec client: {reason}")),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    if uncertainties.is_empty() {
        Ok(())
    } else {
        Err(uncertainties.join("; "))
    }
}

#[cfg(unix)]
fn settle_timed_out_health_probe<P, T, F>(
    clock: &Rc<dyn Clock>,
    process: &mut P,
    container: &str,
    timeout: Duration,
    launch: Option<ProbeLaunch>,
    terminate: &mut T,
    remove: &mut F,
) -> Result<(), EvalExecutionError>
where
    P: HealthProbeProcess,
    T: FnMut(&ProbeLaunch) -> Result<(), EvalExecutionError>,
    F: for<'a> FnMut(&'a str, Duration) -> Result<(), EvalExecutionError>,
{
    let phase = EvalExecutionPhase::Healthcheck;
    if let Some(launch) = launch.as_ref()
        && terminate(launch).is_ok()
    {
        // The authority proved the probe's exact process group stopped, so
        // the task container and its evidence survive the timed-out probe.
        reap_health_probe_client(clock, process).map_err(|reason| {
            EvalExecutionError::TerminalUncertainty {
                phase,
                container: container.to_owned(),
                reason,
            }
        })?;
        return Err(EvalExecutionError::Timeout { phase, timeout });
    }
    // Unproven settlement keeps the truthful cleanup: the container
    // and anything the probe left running in it are removed.
    terminate_timed_out_exec(
        clock.clone(),
        process,
        container,
        phase,
        timeout,
        false,
        remove,
        &mut std::thread::sleep,
    )
}

#[cfg(unix)]
fn settle_interrupted_health_probe<P, T, F>(
    clock: &Rc<dyn Clock>,
    process: &mut P,
    container: &str,
    client_terminal: Option<&DockerExecState>,
    launch: Option<ProbeLaunch>,
    terminate: &mut T,
    remove: &mut F,
) -> Result<(), EvalExecutionError>
where
    P: HealthProbeProcess,
    T: FnMut(&ProbeLaunch) -> Result<(), EvalExecutionError>,
    F: for<'a> FnMut(&'a str, Duration) -> Result<(), EvalExecutionError>,
{
    let phase = EvalExecutionPhase::Healthcheck;
    match launch {
        // A plain exec-level failure before any authority handshake keeps the
        // plain failure class so the readiness schedule may retry it.
        None if matches!(client_terminal, Some(DockerExecState::Failed(_))) => {
            let Some(DockerExecState::Failed(status)) = client_terminal else {
                return Err(EvalExecutionError::TerminalUncertainty {
                    phase,
                    container: container.to_owned(),
                    reason: "health probe client failure was not retained".to_owned(),
                });
            };
            Err(EvalExecutionError::ProcessFailure(format!(
                "docker exec exited with {status}"
            )))
        }
        Some(launch) if terminate(&launch).is_ok() => {
            // The interrupted probe's group is proven dead, so nothing leaks;
            // its result stays unknown and never counts as healthy.
            reap_health_probe_client(clock, process).map_err(|reason| {
                EvalExecutionError::TerminalUncertainty {
                    phase,
                    container: container.to_owned(),
                    reason,
                }
            })?;
            Err(EvalExecutionError::TerminalUncertainty {
                phase,
                container: container.to_owned(),
                reason: "health probe stream ended without an authenticated completion".to_owned(),
            })
        }
        _ => {
            // Without a proven stop the unknown settlement keeps the
            // truthful cleanup: the container is removed.
            reap_health_probe_client(clock, process).map_err(|reason| {
                EvalExecutionError::TerminalUncertainty {
                    phase,
                    container: container.to_owned(),
                    reason,
                }
            })?;
            let cleanup_deadline = clock.now_ns().saturating_add(TERMINAL_DOCKER_CLEANUP_NS);
            let removal_deadline = remaining_provider_deadline(clock, cleanup_deadline, container)
                .unwrap_or(Duration::from_nanos(1));
            remove(container, removal_deadline)?;
            Err(EvalExecutionError::TerminalUncertainty {
                phase,
                container: container.to_owned(),
                reason: "health probe stream ended without an authenticated completion".to_owned(),
            })
        }
    }
}

#[cfg(unix)]
fn drive_health_probe_real<P, T, F>(
    clock: Rc<dyn Clock>,
    process: &mut P,
    container: &str,
    timeout: Duration,
    terminate: &mut T,
    remove: &mut F,
) -> Result<(), EvalExecutionError>
where
    P: HealthProbeProcess,
    T: FnMut(&ProbeLaunch) -> Result<(), EvalExecutionError>,
    F: for<'a> FnMut(&'a str, Duration) -> Result<(), EvalExecutionError>,
{
    drive_health_probe_with_poll(
        clock,
        process,
        container,
        timeout,
        terminate,
        remove,
        &mut std::thread::sleep,
    )
}

#[cfg(unix)]
fn drive_health_probe_with_poll<P, T, F, W>(
    clock: Rc<dyn Clock>,
    process: &mut P,
    container: &str,
    timeout: Duration,
    terminate: &mut T,
    remove: &mut F,
    poll: &mut W,
) -> Result<(), EvalExecutionError>
where
    P: HealthProbeProcess,
    T: FnMut(&ProbeLaunch) -> Result<(), EvalExecutionError>,
    F: for<'a> FnMut(&'a str, Duration) -> Result<(), EvalExecutionError>,
    W: BlockingWait,
{
    let mut drive = HealthProbeDrive::new(clock.now_ns(), timeout);
    loop {
        let step = drive.step(clock.now_ns(), process).map_err(|reason| {
            EvalExecutionError::ProcessFailure(format!("docker exec process check: {reason}"))
        })?;
        // Non-blocking reads can still consume time, and a buffered drain can
        // cross the absolute deadline before its completion is accepted.
        let step = if clock.now_ns() >= drive.deadline_ns() {
            HealthProbeStep::TimedOut {
                launch: drive.launch().cloned(),
            }
        } else {
            step
        };
        match step {
            HealthProbeStep::Running => {
                let remaining_ns = drive.deadline_ns().saturating_sub(clock.now_ns());
                poll.block_for(Duration::from_nanos(
                    remaining_ns.min(DOCKER_EXEC_POLL_NS) as u64
                ));
            }
            HealthProbeStep::Exited(code) => {
                reap_health_probe_client(&clock, process).map_err(|reason| {
                    EvalExecutionError::TerminalUncertainty {
                        phase: EvalExecutionPhase::Healthcheck,
                        container: container.to_owned(),
                        reason,
                    }
                })?;
                return if code == 0 {
                    Ok(())
                } else {
                    Err(EvalExecutionError::ProcessFailure(format!(
                        "health probe exited with status {code}"
                    )))
                };
            }
            HealthProbeStep::TimedOut { launch } => {
                return settle_timed_out_health_probe(
                    &clock, process, container, timeout, launch, terminate, remove,
                );
            }
            HealthProbeStep::Interrupted { launch } => {
                return settle_interrupted_health_probe(
                    &clock,
                    process,
                    container,
                    drive.client_terminal(),
                    launch,
                    terminate,
                    remove,
                );
            }
        }
    }
}

pub(super) fn remove_timed_out_container(
    clock: Rc<dyn Clock>,
    container: &str,
    deadline: Duration,
) -> Result<(), EvalExecutionError> {
    let deadline_ns = provider_deadline_ns(&clock, deadline);
    docker_remove_bounded(
        clock.clone(),
        vec!["rm", "--force", "--volumes", container],
        remaining_provider_deadline(&clock, deadline_ns, container)?,
    )?;
    let inspect_deadline = remaining_provider_deadline(&clock, deadline_ns, container)?;
    let mut output = Vec::new();
    let (status, diagnostic) = docker_output_stream_bounded(
        clock,
        &[
            "container".to_owned(),
            "inspect".to_owned(),
            container.to_owned(),
        ],
        container,
        EvalExecutionPhase::Verifier,
        inspect_deadline,
        &mut output,
        MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        "docker",
        None,
    )?;
    confirm_removed_container_absent(container, status.success(), &output, &diagnostic)
}

pub(super) fn confirm_removed_container_absent(
    container: &str,
    is_success: bool,
    output: &[u8],
    diagnostic: &[u8],
) -> Result<(), EvalExecutionError> {
    if !is_success
        && (output.is_empty() || output == b"[]\n")
        && diagnostic
            == format!("Error response from daemon: No such container: {container}\n").as_bytes()
    {
        return Ok(());
    }
    Err(EvalExecutionError::ContainerTeardown {
        container: container.to_owned(),
        reason: "docker container inspect did not confirm absence after forced removal".to_owned(),
    })
}

pub(super) fn confirm_owned_image_label(
    tag: &str,
    inspected: &[u8],
    trial_label: &str,
) -> Result<(), EvalExecutionError> {
    if String::from_utf8_lossy(inspected).trim() == trial_label {
        return Ok(());
    }
    Err(EvalExecutionError::ContainerTeardown {
        container: tag.to_owned(),
        reason: "image tag does not carry this trial's ownership label".to_owned(),
    })
}

/// Match the complete Docker diagnostic for one exact missing resource.
pub fn reports_absent_resource(stderr: &[u8], target: &str, is_image: bool) -> bool {
    if target.is_empty() {
        return false;
    }
    let Ok(diagnostic) = std::str::from_utf8(stderr) else {
        return false;
    };
    let diagnostic = diagnostic.strip_suffix('\n').unwrap_or(diagnostic);
    let resource = if is_image { "image" } else { "container" };
    diagnostic == format!("Error response from daemon: No such {resource}: {target}")
        || diagnostic == format!("Error response from daemon: No such object: {target}")
}

/// Match Docker's exact diagnostic for an already-absent named volume.
pub(super) fn reports_absent_volume(stderr: &[u8], target: &str) -> bool {
    if target.is_empty() {
        return false;
    }
    let Ok(diagnostic) = std::str::from_utf8(stderr) else {
        return false;
    };
    let diagnostic = diagnostic.strip_suffix('\n').unwrap_or(diagnostic);
    diagnostic == format!("Error response from daemon: get {target}: no such volume")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::cell::{Cell, RefCell};
    #[cfg(unix)]
    use std::collections::VecDeque;

    fn launch(pgid: u32, start: u64) -> ProbeLaunch {
        ProbeLaunch {
            pgid,
            start,
            baseline: format!("2:7 {pgid}:{start}"),
        }
    }

    fn header(launch: &ProbeLaunch) -> Vec<u8> {
        format!(
            "AIPERF-PGID-v1 {} {} 2:7 {}:{}\n",
            launch.pgid, launch.start, launch.pgid, launch.start
        )
        .into_bytes()
    }

    fn output_frame(payload: &[u8]) -> Vec<u8> {
        let mut frame = vec![1];
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);
        frame
    }

    fn completion_frame(code: i32) -> Vec<u8> {
        let mut frame = vec![2];
        frame.extend_from_slice(&4_u32.to_le_bytes());
        frame.extend_from_slice(&code.to_le_bytes());
        frame
    }

    #[test]
    fn probe_stream_parser_reads_header_frames_and_completion_across_splits() {
        let launch = launch(42, 123);
        let mut stream = header(&launch);
        stream.extend_from_slice(&output_frame(b"partial "));
        stream.extend_from_slice(&output_frame(b"output"));
        stream.extend_from_slice(&completion_frame(0));
        let mut parser = ProbeStreamParser::new();
        // Byte-at-a-time feeding proves the incremental state machine.
        for byte in stream {
            parser.feed(&[byte]).unwrap();
        }
        assert_eq!(parser.launched(), Some(&launch));
        assert_eq!(parser.completion(), Some(0));
    }

    #[test]
    fn probe_stream_parser_rejects_invalid_headers() {
        for bad in [
            &b"FORGED-PGID-v1 42 123 2:7 42:123"[..],
            b"AIPERF-PGID-v1 1 123 2:7 1:123",
            b"AIPERF-PGID-v1 42 0 2:7 42:0",
            b"AIPERF-PGID-v1 42 123 2:7",
            b"AIPERF-PGID-v1 42 123 42;kill 42:123",
            b"AIPERF-PGID-v1 42 123 42:123 42:123",
            b"AIPERF-PGID-v1 forty 123 2:7 42:123",
        ] {
            assert!(parse_probe_launch(bad).is_err(), "{bad:?}");
        }
        let parsed = parse_probe_launch(b"AIPERF-PGID-v1 42 123 2:7 42:123").unwrap();
        assert_eq!(parsed, launch(42, 123));
    }

    #[test]
    fn probe_stream_parser_rejects_unknown_frames_and_trailing_bytes() {
        let launch = launch(42, 123);
        let mut parser = ProbeStreamParser::new();
        parser.feed(&header(&launch)).unwrap();
        parser.feed(&[9, 0, 0, 0, 0]).unwrap_err();

        let mut parser = ProbeStreamParser::new();
        parser.feed(&header(&launch)).unwrap();
        parser.feed(&completion_frame(0)).unwrap();
        assert_eq!(parser.completion(), Some(0));
        parser.feed(&[1]).unwrap_err();
    }

    /// Scripted health-probe client: stream bytes arrive in order, EOF follows
    /// when marked, and kill reveals the scripted terminal state.
    #[cfg(unix)]
    struct FakeHealthProbe {
        states: VecDeque<DockerExecState>,
        stream: VecDeque<u8>,
        eof_when_drained: bool,
        was_killed: Cell<bool>,
        data_reads: Cell<usize>,
        read_advance: Option<(Rc<PollClock>, i64)>,
    }

    #[cfg(unix)]
    impl FakeHealthProbe {
        fn new(stream: Vec<u8>, state: DockerExecState) -> Self {
            Self {
                states: VecDeque::from([state]),
                stream: stream.into_iter().collect(),
                eof_when_drained: false,
                was_killed: Cell::new(false),
                data_reads: Cell::new(0),
                read_advance: None,
            }
        }

        fn hanging(stream: Vec<u8>) -> Self {
            Self {
                states: VecDeque::new(),
                stream: stream.into_iter().collect(),
                eof_when_drained: false,
                was_killed: Cell::new(false),
                data_reads: Cell::new(0),
                read_advance: None,
            }
        }

        fn with_eof(mut self) -> Self {
            self.eof_when_drained = true;
            self
        }

        fn with_read_advance(mut self, clock: Rc<PollClock>, advance_ns: i64) -> Self {
            self.read_advance = Some((clock, advance_ns));
            self
        }
    }

    #[cfg(unix)]
    impl DockerExecProcess for FakeHealthProbe {
        fn try_wait(&mut self) -> Result<DockerExecState, String> {
            let state = self.states.pop_front().unwrap_or(DockerExecState::Running);
            if state.is_terminal() {
                self.states.push_front(state.clone());
            }
            Ok(state)
        }

        fn kill(&mut self) -> Result<(), String> {
            self.was_killed.set(true);
            if matches!(
                self.states.front(),
                Some(state) if state.is_terminal()
            ) {
                return Err("cannot kill an observed terminal client".to_owned());
            }
            self.states
                .push_front(DockerExecState::Failed("signal: 9".to_owned()));
            Ok(())
        }
    }

    #[cfg(unix)]
    impl HealthProbeProcess for FakeHealthProbe {
        fn read_stream(&mut self, buffer: &mut [u8]) -> Result<Option<usize>, String> {
            if self.stream.is_empty() {
                return Ok(if self.eof_when_drained { Some(0) } else { None });
            }
            let count = self.stream.len().min(buffer.len());
            for slot in &mut buffer[..count] {
                *slot = self.stream.pop_front().expect("count is bounded");
            }
            self.data_reads.set(self.data_reads.get() + 1);
            if let Some((clock, advance_ns)) = &self.read_advance {
                clock.0.set(clock.0.get().saturating_add(*advance_ns));
            }
            Ok(Some(count))
        }
    }

    #[cfg(unix)]
    struct RecordingSettlement {
        terminated: RefCell<Vec<ProbeLaunch>>,
        terminate_result: Result<(), EvalExecutionError>,
        removed: RefCell<Vec<String>>,
    }

    #[cfg(unix)]
    impl RecordingSettlement {
        fn terminate_ok() -> Self {
            Self {
                terminated: RefCell::new(Vec::new()),
                terminate_result: Ok(()),
                removed: RefCell::new(Vec::new()),
            }
        }

        fn terminate_fails() -> Self {
            Self {
                terminated: RefCell::new(Vec::new()),
                terminate_result: Err(EvalExecutionError::TerminalUncertainty {
                    phase: EvalExecutionPhase::Healthcheck,
                    container: "task".to_owned(),
                    reason: "simulated terminate failure".to_owned(),
                }),
                removed: RefCell::new(Vec::new()),
            }
        }

        fn terminate(&self, launch: &ProbeLaunch) -> Result<(), EvalExecutionError> {
            self.terminated.borrow_mut().push(launch.clone());
            self.terminate_result.clone()
        }

        fn remove(&self, container: &str, _: Duration) -> Result<(), EvalExecutionError> {
            self.removed.borrow_mut().push(container.to_owned());
            Ok(())
        }
    }

    /// The synchronous real-path classification with explicitly advanced poll time.
    #[cfg(unix)]
    struct PollClock(Cell<i64>);

    #[cfg(unix)]
    impl Clock for PollClock {
        fn now_ns(&self) -> i64 {
            self.0.get()
        }

        fn sleep(
            self: Rc<Self>,
            _: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            panic!("synchronous health probe must use its injected poll wait")
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    #[cfg(unix)]
    fn drive(
        timeout: Duration,
        process: &mut FakeHealthProbe,
        settlement: &RecordingSettlement,
    ) -> Result<(), EvalExecutionError> {
        drive_with_clock(
            Rc::new(PollClock(Cell::new(0))),
            timeout,
            process,
            settlement,
        )
    }

    #[cfg(unix)]
    fn drive_with_clock(
        clock: Rc<PollClock>,
        timeout: Duration,
        process: &mut FakeHealthProbe,
        settlement: &RecordingSettlement,
    ) -> Result<(), EvalExecutionError> {
        drive_health_probe_with_poll(
            clock.clone(),
            process,
            "task",
            timeout,
            &mut |launch| settlement.terminate(launch),
            &mut |container, deadline| settlement.remove(container, deadline),
            &mut |duration: Duration| {
                let elapsed = i64::try_from(duration.as_nanos()).expect("bounded poll interval");
                clock.0.set(clock.0.get() + elapsed);
            },
        )
    }

    #[test]
    #[cfg(unix)]
    fn proven_probe_exit_zero_is_healthy_without_settlement() {
        let launch = launch(42, 123);
        let mut stream = header(&launch);
        stream.extend_from_slice(&output_frame(b"ready"));
        stream.extend_from_slice(&completion_frame(0));
        let mut process = FakeHealthProbe::new(stream, DockerExecState::Succeeded).with_eof();
        let settlement = RecordingSettlement::terminate_ok();

        assert_eq!(
            drive(Duration::from_secs(30), &mut process, &settlement),
            Ok(())
        );
        assert!(settlement.terminated.borrow().is_empty());
        assert!(settlement.removed.borrow().is_empty());
        assert!(!process.was_killed.get());
    }

    #[test]
    #[cfg(unix)]
    fn sustained_probe_output_yields_to_the_absolute_deadline() {
        let launch = launch(42, 123);
        let mut stream = header(&launch);
        let payload = vec![b'x'; 8192];
        for _ in 0..=HEALTH_PROBE_MAX_READS_PER_POLL {
            stream.extend_from_slice(&output_frame(&payload));
        }
        let mut process = FakeHealthProbe::hanging(stream);
        let mut drive = HealthProbeDrive::new(0, Duration::from_millis(30));

        assert_eq!(drive.step(0, &mut process), Ok(HealthProbeStep::Running));
        assert_eq!(
            process.data_reads.get(),
            HEALTH_PROBE_MAX_READS_PER_POLL,
            "a continuously readable stream must return control to the deadline"
        );
        assert!(!process.stream.is_empty());
        assert_eq!(
            drive.step(30_000_000, &mut process),
            Ok(HealthProbeStep::TimedOut {
                launch: Some(launch)
            })
        );
    }

    #[test]
    #[cfg(unix)]
    fn probe_completion_read_at_the_deadline_times_out_instead_of_succeeding() {
        let launch = launch(42, 123);
        let mut stream = header(&launch);
        stream.extend_from_slice(&completion_frame(0));
        let clock = Rc::new(PollClock(Cell::new(0)));
        let mut process = FakeHealthProbe::new(stream, DockerExecState::Succeeded)
            .with_read_advance(clock.clone(), 30_000_000);
        let settlement = RecordingSettlement::terminate_ok();

        let result = drive_with_clock(clock, Duration::from_millis(30), &mut process, &settlement);
        assert_eq!(
            result,
            Err(EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Healthcheck,
                timeout: Duration::from_millis(30),
            })
        );
        assert_eq!(*settlement.terminated.borrow(), vec![launch]);
        assert!(settlement.removed.borrow().is_empty());
    }

    #[test]
    #[cfg(unix)]
    fn probe_completion_read_before_the_deadline_remains_healthy() {
        let launch = launch(42, 123);
        let mut stream = header(&launch);
        stream.extend_from_slice(&completion_frame(0));
        let clock = Rc::new(PollClock(Cell::new(0)));
        let mut process = FakeHealthProbe::new(stream, DockerExecState::Succeeded)
            .with_read_advance(clock.clone(), 29_000_000);
        let settlement = RecordingSettlement::terminate_ok();

        let result = drive_with_clock(clock, Duration::from_millis(30), &mut process, &settlement);
        assert_eq!(result, Ok(()));
        assert!(settlement.terminated.borrow().is_empty());
        assert!(settlement.removed.borrow().is_empty());
        assert!(!process.was_killed.get());
    }

    #[test]
    #[cfg(unix)]
    fn proven_probe_failure_and_authored_124_are_retryable_failures_not_deadlines() {
        for code in [1, 124, 137] {
            let launch = launch(42, 123);
            let mut stream = header(&launch);
            stream.extend_from_slice(&completion_frame(code));
            let mut process = FakeHealthProbe::new(stream, DockerExecState::Succeeded).with_eof();
            let settlement = RecordingSettlement::terminate_ok();

            let result = drive(Duration::from_secs(30), &mut process, &settlement);
            assert_eq!(
                result,
                Err(EvalExecutionError::ProcessFailure(format!(
                    "health probe exited with status {code}"
                )))
            );
            assert!(settlement.terminated.borrow().is_empty(), "code {code}");
            assert!(settlement.removed.borrow().is_empty(), "code {code}");
        }
    }

    #[test]
    #[cfg(unix)]
    fn timed_out_probe_with_proven_group_stop_preserves_the_container() {
        let launch = launch(42, 123);
        let mut process = FakeHealthProbe::hanging(header(&launch));
        let settlement = RecordingSettlement::terminate_ok();

        let result = drive(Duration::from_millis(30), &mut process, &settlement);
        assert_eq!(
            result,
            Err(EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Healthcheck,
                timeout: Duration::from_millis(30),
            })
        );
        assert_eq!(*settlement.terminated.borrow(), vec![launch]);
        assert!(
            settlement.removed.borrow().is_empty(),
            "a proven inner stop must preserve the task container"
        );
    }

    #[test]
    #[cfg(unix)]
    fn timed_out_probe_with_failed_stop_proof_keeps_container_removal() {
        let launch = launch(42, 123);
        let mut process = FakeHealthProbe::hanging(header(&launch));
        let settlement = RecordingSettlement::terminate_fails();

        let result = drive(Duration::from_millis(30), &mut process, &settlement);
        assert_eq!(
            result,
            Err(EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Healthcheck,
                timeout: Duration::from_millis(30),
            })
        );
        assert_eq!(*settlement.terminated.borrow(), vec![launch]);
        assert_eq!(
            *settlement.removed.borrow(),
            vec!["task".to_owned()],
            "unproven settlement retains the truthful container cleanup"
        );
    }

    #[test]
    #[cfg(unix)]
    fn timed_out_probe_before_launch_removes_the_container() {
        let mut process = FakeHealthProbe::hanging(Vec::new());
        let settlement = RecordingSettlement::terminate_ok();

        let result = drive(Duration::ZERO, &mut process, &settlement);
        assert_eq!(
            result,
            Err(EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Healthcheck,
                timeout: Duration::ZERO,
            })
        );
        assert!(settlement.terminated.borrow().is_empty());
        assert_eq!(*settlement.removed.borrow(), vec!["task".to_owned()]);
    }

    #[test]
    #[cfg(unix)]
    fn exec_level_failure_before_launch_is_a_retryable_process_failure() {
        let mut process = FakeHealthProbe::new(
            Vec::new(),
            DockerExecState::Failed("exit status: 1".to_owned()),
        )
        .with_eof();
        let settlement = RecordingSettlement::terminate_ok();

        let result = drive(Duration::from_secs(30), &mut process, &settlement);
        assert_eq!(
            result,
            Err(EvalExecutionError::ProcessFailure(
                "docker exec exited with exit status: 1".to_owned()
            ))
        );
        assert!(settlement.terminated.borrow().is_empty());
        assert!(settlement.removed.borrow().is_empty());
    }

    #[test]
    #[cfg(unix)]
    fn interrupted_stream_with_proven_stop_preserves_but_never_reports_healthy() {
        let launch = launch(42, 123);
        let mut stream = header(&launch);
        stream.extend_from_slice(&output_frame(b"half"));
        let mut process = FakeHealthProbe::new(stream, DockerExecState::Succeeded).with_eof();
        let settlement = RecordingSettlement::terminate_ok();

        let result = drive(Duration::from_secs(30), &mut process, &settlement);
        assert_eq!(
            result,
            Err(EvalExecutionError::TerminalUncertainty {
                phase: EvalExecutionPhase::Healthcheck,
                container: "task".to_owned(),
                reason: "health probe stream ended without an authenticated completion".to_owned(),
            })
        );
        assert_eq!(*settlement.terminated.borrow(), vec![launch]);
        assert!(settlement.removed.borrow().is_empty());
    }

    #[test]
    #[cfg(unix)]
    fn interrupted_stream_without_stop_proof_removes_the_container() {
        let launch = launch(42, 123);
        let mut process = FakeHealthProbe::hanging(header(&launch)).with_eof();
        let settlement = RecordingSettlement::terminate_fails();

        let result = drive(Duration::from_secs(30), &mut process, &settlement);
        assert_eq!(
            result,
            Err(EvalExecutionError::TerminalUncertainty {
                phase: EvalExecutionPhase::Healthcheck,
                container: "task".to_owned(),
                reason: "health probe stream ended without an authenticated completion".to_owned(),
            })
        );
        assert_eq!(*settlement.terminated.borrow(), vec![launch]);
        assert_eq!(*settlement.removed.borrow(), vec!["task".to_owned()]);
    }

    #[test]
    #[cfg(unix)]
    fn corrupt_authority_stream_is_uncertain_and_never_healthy() {
        let launch = launch(42, 123);
        let mut stream = header(&launch);
        stream.extend_from_slice(&[9, 0, 0, 0, 0]);
        let mut process = FakeHealthProbe::new(stream, DockerExecState::Running);
        let settlement = RecordingSettlement::terminate_ok();

        let result = drive(Duration::from_secs(30), &mut process, &settlement);
        assert_eq!(
            result,
            Err(EvalExecutionError::TerminalUncertainty {
                phase: EvalExecutionPhase::Healthcheck,
                container: "task".to_owned(),
                reason: "health probe stream ended without an authenticated completion".to_owned(),
            })
        );
        assert_eq!(*settlement.terminated.borrow(), vec![launch]);
        assert!(settlement.removed.borrow().is_empty());
    }
}
