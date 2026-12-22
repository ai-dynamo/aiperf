// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native supervision for the private `aiperf.grader_shim` process pool.
//!
//! Launch rules mirror the planner coprocessor
//! (`aiperf_workloads::resolve::planner`): the fixed sibling interpreter of the running
//! `aiperf` executable — overridden by `AIPERF_ACCURACY_PYTHON` when that
//! variable is set, so an accuracy extra installed in another virtual
//! environment stays reachable — `-s -P -m aiperf.grader_shim` with no shell,
//! `env_clear()` plus only `LANG`/`LC_ALL`/`LC_CTYPE`/`TMPDIR` and
//! `PYTHONHASHSEED=0`, a fresh private empty working directory, piped stdio, a
//! dedicated process group, bounded frames, deadlines, latched faults, and the
//! shutdown → terminate → kill teardown ladder.
//!
//! Flag note: the `-I` shorthand would silently drop
//! PYTHONHASHSEED (isolated mode implies `-E`, which ignores PYTHON* env
//! vars), making the recorded `hash_seed` label false. `-s -P` is the
//! isolated-equivalent pair for a spawned child whose environment is already
//! cleared: no user site, no cwd/script-dir on `sys.path` (a cwd `json`
//! shadow module resolves stdlib identically to `-I`), and the pinned seed is
//! honored (`sys.flags.hash_randomization == 0`). Verified by probe on the
//! reference interpreter. Unlike the planner's
//! `kill_on_drop`, dropping a member signals its whole process group (group
//! discipline is the contract).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::task::JoinSet;
use tokio::time::{Duration, timeout};

use crate::accuracy::grade_protocol::{
    self, ExpectedEnvironment, GRADE_PROTOCOL_VERSION, GradeBatchRequest, GradeErrorCode,
    GradeItem, GradeRequest, GradeResponse, GraderIdentity, HelloRequest, IdentityFault,
    MAX_FRAME_BYTES, MAX_ITEMS_PER_REQUEST, ShutdownRequest, validate_identity,
};

/// `hello` → `ready` covers cold Lighteval imports on slow container filesystems.
const HELLO_TIMEOUT: Duration = Duration::from_secs(120);
/// Orderly-shutdown exchange deadline.
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(30);
/// Grace between teardown-ladder steps.
const TEARDOWN_GRACE: Duration = Duration::from_secs(5);
/// Per-request hang guard: base plus per-item, well above Lighteval's own
/// per-call timeouts and the measured p99; never a grading policy.
const GRADE_TIMEOUT_BASE: Duration = Duration::from_secs(30);
const GRADE_TIMEOUT_PER_ITEM: Duration = Duration::from_secs(30);
const MAX_STDERR_DIAGNOSTIC_BYTES: usize = 8 * 1024;
const GRADER_SHIM_MODULE: &str = "aiperf.grader_shim";

/// Per-member address-space cap (`RLIMIT_AS`). Sized from the measured
/// per-member RSS with headroom (Lighteval/Torch imports dominate); recorded
/// with the performance receipt.
#[cfg(unix)]
const ADDRESS_SPACE_LIMIT_BYTES: u64 = 16 << 30;

/// Byte budget for one encoded `grade` request. The response frame echoes the
/// submitted response/ground-truth content back with grader-derived fields;
/// the measured echo factor is 2.0-2.8x (the probe: `math` without a
/// boxed answer is the worst observed case). The budget is a third of the
/// 64 MiB frame cap so the measured worst case stays under it — the factor is
/// a measurement, not a bound for adversarial shapes, and the hard
/// enforcement remains the frame read bound, which faults the pool closed.
const REQUEST_BYTE_BUDGET: usize = MAX_FRAME_BYTES / 3;
/// Per-item wire overhead allowance (framing, ground-truth echo, result
/// fields derived from the response).
const ITEM_WIRE_OVERHEAD_BYTES: usize = 8 * 1024;

/// Grader-pool supervision failure. Every variant maps onto the fail-closed
/// startup table or the latched mid-run faults.
#[derive(Debug, thiserror::Error)]
pub enum GraderProcessError {
    /// The resolved grader interpreter was missing or failed to spawn.
    #[error(
        "grader_interpreter_unavailable: could not start {interpreter} -s -P -m {module}: {error}. Set AIPERF_ACCURACY_PYTHON to an interpreter that has the accuracy extra installed.",
        interpreter = interpreter.display()
    )]
    InterpreterUnavailable {
        /// Resolved interpreter path.
        interpreter: PathBuf,
        /// Fixed module.
        module: &'static str,
        /// Spawn failure.
        error: std::io::Error,
    },
    /// The interpreter is not CPython within the product's supported range.
    #[error(
        "grader_interpreter_unsupported: {0}. Set AIPERF_ACCURACY_PYTHON to an interpreter that has the accuracy extra installed."
    )]
    InterpreterUnsupported(String),
    /// A pinned package is missing or at another version.
    #[error(
        "grader_pin_mismatch: {0}. Set AIPERF_ACCURACY_PYTHON to an interpreter that has the accuracy extra installed."
    )]
    PinMismatch(String),
    /// An optional grader dependency failed to import (degraded semantics).
    #[error(
        "grader_degraded_mode: {0}. Set AIPERF_ACCURACY_PYTHON to an interpreter that has the accuracy extra installed."
    )]
    DegradedMode(String),
    /// The configured `AIPERF_ACCURACY_PYTHON` interpreter is unusable.
    #[error("{0}")]
    PythonProgram(String),
    /// Pool members reported different identities.
    #[error("grader_identity_inconsistent: {0}")]
    IdentityInconsistent(&'static str),
    /// Protocol version, build identity, oracle revision, grader set, or the
    /// reference-environment flag did not match the compiled contract.
    #[error("grader_protocol_mismatch: {0}")]
    ProtocolMismatch(String),
    /// A member control operation exceeded its fixed deadline.
    #[error("grader_timeout: timed out waiting for {0}")]
    Timeout(&'static str),
    /// The member emitted malformed or unsupported protocol JSON.
    #[error("grader protocol fault: {0}")]
    Protocol(#[from] grade_protocol::GradeProtocolError),
    /// The member answered a grade request with a closed error frame.
    #[error("grader helper rejected the request: {code}: {message}")]
    Helper {
        /// Closed wire code.
        code: GradeErrorCode,
        /// Bounded diagnostic.
        message: String,
    },
    /// A response did not carry the request identity Rust issued.
    #[error("grader response request_id did not match the active request")]
    Correlation,
    /// A valid response was not legal for the request Rust sent.
    #[error("grader pool expected {0}, received {1}")]
    UnexpectedResponse(&'static str, &'static str),
    /// A response carried the wrong item count or index set.
    #[error("grader response items did not match the request's index set")]
    ItemSet,
    /// The pool is latched after an earlier fault; no further requests.
    #[error("grader pool fault is latched; the accuracy evaluation cannot continue")]
    Latched,
    /// Reading a member response failed.
    #[error("could not read grader response: {0}")]
    Read(std::io::Error),
    /// A member closed stdout before a complete response.
    #[error("grader process closed stdout before a complete response")]
    UnexpectedEof,
    /// Writing a request to a member failed.
    #[error("could not write grader request: {0}")]
    Write(std::io::Error),
    /// Waiting for a member process failed.
    #[error("could not wait for grader process: {0}")]
    Wait(std::io::Error),
    /// A member did not expose a process identifier for teardown.
    #[error("grader process did not expose a process identifier")]
    MissingChildPid,
    /// Signalling a member process group failed.
    #[error("could not signal grader process group: {0}")]
    Signal(std::io::Error),
    /// A required member stdio pipe was unavailable after spawn.
    #[error("grader process did not provide {0}")]
    MissingPipe(&'static str),
    /// The private working directory could not be created.
    #[error("could not create a private grader working directory: {0}")]
    Workdir(std::io::Error),
    /// The running native executable could not be resolved to an absolute path.
    #[error("could not resolve the running native executable for sibling discovery")]
    Discovery,
}

/// A fresh private empty working directory, removed exactly once.
#[derive(Debug)]
struct PrivateWorkdir {
    path: PathBuf,
}

impl PrivateWorkdir {
    fn create() -> Result<Self, GraderProcessError> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        for _ in 0..64 {
            let ordinal = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("aiperf-grader-{}-{ordinal}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ =
                            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700));
                    }
                    return Ok(Self { path });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(GraderProcessError::Workdir(error)),
            }
        }
        Err(GraderProcessError::Workdir(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate a fresh grader working directory name",
        )))
    }
}

impl Drop for PrivateWorkdir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Owned stdio handles and teardown for one grader pool member.
pub struct GraderProcess {
    child: Child,
    /// The member's dedicated process-group id (the leader's pid, fixed at
    /// spawn by the pre-exec `setpgid`). Stored because the leader's exit or
    /// reap must never gate group cleanup: descendants in the group outlive
    /// it, and `Child::id()` returns `None` once the leader is reaped.
    ///
    /// Unix-only: non-Unix has no process groups, so the supervisor kills the
    /// leader directly instead of signalling a group.
    #[cfg(unix)]
    pgid: i32,
    /// The member's request pipe; `None` once teardown closes it to deliver
    /// EOF. Closed only on the terminal teardown path, never mid-exchange.
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_diagnostic: Arc<Mutex<Vec<u8>>>,
    workdir: PrivateWorkdir,
    interpreter: PathBuf,
}

impl std::fmt::Debug for GraderProcess {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GraderProcess")
            .field("pid", &self.child.id())
            .field("workdir", &self.workdir.path)
            .finish_non_exhaustive()
    }
}

impl Drop for GraderProcess {
    /// Best-effort group kill: a member's whole process group must not outlive
    /// its supervisor (`kill_on_drop` alone would kill
    /// only the leader). Unconditional: a leader that already exited can still
    /// leave live descendants in the group, and a fully-reaped group answers
    /// ESRCH, which is harmless.
    fn drop(&mut self) {
        self.signal_group(Signal::Kill);
    }
}

#[derive(Clone, Copy)]
enum Signal {
    Terminate,
    Kill,
}

impl GraderProcess {
    /// Signal the member's dedicated process group by its stored pgid. Works
    /// whether or not the leader still exists or has been reaped; errors
    /// (including ESRCH for a departed group) are best-effort by design.
    #[cfg(unix)]
    fn signal_group(&self, signal: Signal) {
        let raw = match signal {
            Signal::Terminate => libc::SIGTERM,
            Signal::Kill => libc::SIGKILL,
        };
        // SAFETY: the negative pgid targets only the member's dedicated group.
        unsafe {
            libc::kill(-self.pgid, raw);
        }
    }

    /// Non-Unix fallback: no process groups; kill the leader directly.
    #[cfg(not(unix))]
    fn signal_group(&mut self, _signal: Signal) {
        let _ = self.child.start_kill();
    }
}

impl GraderProcess {
    async fn launch_with(interpreter: PathBuf) -> Result<Self, GraderProcessError> {
        let workdir = PrivateWorkdir::create()?;
        let environment = sanitized_helper_environment(std::env::vars_os());
        let mut command = Command::new(&interpreter);
        command
            .arg("-s")
            .arg("-P")
            .arg("-m")
            .arg(GRADER_SHIM_MODULE)
            .env_clear()
            .envs(environment)
            .current_dir(&workdir.path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        configure_member_process(&mut command);
        let mut child =
            command
                .spawn()
                .map_err(|error| GraderProcessError::InterpreterUnavailable {
                    interpreter: interpreter.clone(),
                    module: GRADER_SHIM_MODULE,
                    error,
                })?;
        #[cfg(unix)]
        let pgid = child
            .id()
            .map(|pid| pid as i32)
            .ok_or(GraderProcessError::MissingChildPid)?;
        let mut stderr = child
            .stderr
            .take()
            .ok_or(GraderProcessError::MissingPipe("stderr"))?;
        let stderr_diagnostic = Arc::new(Mutex::new(Vec::new()));
        let retained_diagnostic = Arc::clone(&stderr_diagnostic);
        // Drain stderr continuously so a chatty member never blocks; retain
        // only a fixed redacted marker (content may echo model output).
        tokio::spawn(async move {
            let mut buffer = [0_u8; 4096];
            while let Ok(bytes) = tokio::io::AsyncReadExt::read(&mut stderr, &mut buffer).await {
                if bytes == 0 {
                    break;
                }
                let mut retained = retained_diagnostic
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                if retained.is_empty() {
                    let message = b"grader member emitted redacted stderr";
                    retained.extend_from_slice(
                        &message[..message.len().min(MAX_STDERR_DIAGNOSTIC_BYTES)],
                    );
                }
            }
        });
        Ok(Self {
            stdin: Some(
                child
                    .stdin
                    .take()
                    .ok_or(GraderProcessError::MissingPipe("stdin"))?,
            ),
            stdout: BufReader::new(
                child
                    .stdout
                    .take()
                    .ok_or(GraderProcessError::MissingPipe("stdout"))?,
            ),
            stderr_diagnostic,
            #[cfg(unix)]
            pgid,
            child,
            workdir,
            interpreter,
        })
    }

    /// Send one bounded JSON object as exactly one newline-delimited frame.
    async fn send_frame(&mut self, frame: &[u8]) -> Result<(), GraderProcessError> {
        if frame.len() > MAX_FRAME_BYTES {
            return Err(GraderProcessError::Protocol(
                grade_protocol::GradeProtocolError::FrameTooLarge {
                    actual: frame.len(),
                    maximum: MAX_FRAME_BYTES,
                },
            ));
        }
        if frame.contains(&b'\n') || frame.contains(&b'\r') {
            return Err(GraderProcessError::Protocol(
                grade_protocol::GradeProtocolError::Encode(serde_json::Error::io(
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "grader request frame contains an embedded newline",
                    ),
                )),
            ));
        }
        let stdin = self.stdin.as_mut().ok_or_else(|| {
            GraderProcessError::Write(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "grader member stdin is closed",
            ))
        })?;
        stdin
            .write_all(frame)
            .await
            .map_err(GraderProcessError::Write)?;
        stdin
            .write_all(b"\n")
            .await
            .map_err(GraderProcessError::Write)?;
        stdin.flush().await.map_err(GraderProcessError::Write)
    }

    /// Read one bounded newline-delimited member response.
    async fn read_frame(&mut self) -> Result<Vec<u8>, GraderProcessError> {
        let mut frame = Vec::new();
        loop {
            let buffer = self
                .stdout
                .fill_buf()
                .await
                .map_err(GraderProcessError::Read)?;
            if buffer.is_empty() {
                return Err(GraderProcessError::UnexpectedEof);
            }
            let take = buffer
                .iter()
                .position(|byte| *byte == b'\n')
                .map_or(buffer.len(), |index| index + 1);
            if frame.len() + take > MAX_FRAME_BYTES + 1 {
                let actual = frame.len() + take;
                let has_complete_tail = buffer.get(take.saturating_sub(1)) == Some(&b'\n');
                self.stdout.consume(take);
                if !has_complete_tail {
                    self.signal_group(Signal::Terminate);
                }
                return Err(GraderProcessError::Protocol(
                    grade_protocol::GradeProtocolError::FrameTooLarge {
                        actual,
                        maximum: MAX_FRAME_BYTES,
                    },
                ));
            }
            frame.extend_from_slice(&buffer[..take]);
            self.stdout.consume(take);
            if frame.last() == Some(&b'\n') {
                break;
            }
        }
        frame.pop();
        Ok(frame)
    }

    /// One correlated request/response exchange under a deadline.
    async fn exchange(
        &mut self,
        request: &GradeRequest,
        request_id: &str,
        deadline: Duration,
    ) -> Result<GradeResponse, GraderProcessError> {
        let frame = grade_protocol::encode_request(request)?;
        match timeout(deadline, self.send_frame(&frame)).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(error),
            Err(_) => return Err(GraderProcessError::Timeout("write")),
        }
        let response_frame = match timeout(deadline, self.read_frame()).await {
            Ok(Ok(frame)) => frame,
            Ok(Err(error)) => return Err(error),
            Err(_) => return Err(GraderProcessError::Timeout("response")),
        };
        let response = grade_protocol::decode_response(&response_frame)?;
        let actual_request_id = match &response {
            GradeResponse::Ready(ready) => ready.request_id.as_str(),
            GradeResponse::Grades(grades) => grades.request_id.as_str(),
            GradeResponse::Acknowledged(ack) => ack.request_id.as_str(),
            GradeResponse::Error(error) => error.request_id.as_str(),
        };
        if actual_request_id != request_id {
            return Err(GraderProcessError::Correlation);
        }
        Ok(response)
    }

    /// The hello handshake: expectations down, validated identity back.
    async fn handshake(
        mut self,
        request_id: String,
        expected: ExpectedEnvironment,
    ) -> Result<PoolMember, GraderProcessError> {
        let request = GradeRequest::Hello(HelloRequest {
            protocol_version: GRADE_PROTOCOL_VERSION,
            request_id: request_id.clone(),
            expected: expected.clone(),
        });
        let response = self.exchange(&request, &request_id, HELLO_TIMEOUT).await?;
        let identity = match response {
            GradeResponse::Ready(ready) => ready.identity,
            GradeResponse::Error(error) => {
                return Err(map_handshake_error(error.code, error.message));
            }
            _ => {
                return Err(GraderProcessError::UnexpectedResponse("ready", "other"));
            }
        };
        validate_identity(&identity, &expected).map_err(map_identity_fault)?;
        Ok(PoolMember {
            process: self,
            identity,
        })
    }

    /// One bounded grade exchange; the caller validates the item set.
    async fn grade_roundtrip(
        &mut self,
        request_id: String,
        grader: &str,
        items: Vec<GradeItem>,
    ) -> Result<Vec<crate::accuracy::grade_protocol::GradeResultItem>, GraderProcessError> {
        let deadline = GRADE_TIMEOUT_BASE + GRADE_TIMEOUT_PER_ITEM * items.len() as u32;
        self.grade_roundtrip_within(request_id, grader, items, deadline)
            .await
    }

    /// The grade exchange under an explicit deadline (tests inject short ones).
    async fn grade_roundtrip_within(
        &mut self,
        request_id: String,
        grader: &str,
        items: Vec<GradeItem>,
        deadline: Duration,
    ) -> Result<Vec<crate::accuracy::grade_protocol::GradeResultItem>, GraderProcessError> {
        let request = GradeRequest::Grade(GradeBatchRequest {
            protocol_version: GRADE_PROTOCOL_VERSION,
            request_id: request_id.clone(),
            grader: grader.to_string(),
            items,
        });
        let response = self.exchange(&request, &request_id, deadline).await?;
        match response {
            GradeResponse::Grades(grades) => Ok(grades.items),
            GradeResponse::Error(error) => Err(GraderProcessError::Helper {
                code: error.code,
                message: error.message,
            }),
            _ => Err(GraderProcessError::UnexpectedResponse("grades", "other")),
        }
    }

    /// Orderly shutdown exchange, then the teardown ladder.
    async fn shutdown_and_teardown(
        &mut self,
        request_id: String,
    ) -> Result<(), GraderProcessError> {
        let request = GradeRequest::Shutdown(ShutdownRequest {
            protocol_version: GRADE_PROTOCOL_VERSION,
            request_id: request_id.clone(),
        });
        let shutdown_result = match self.exchange(&request, &request_id, SHUTDOWN_TIMEOUT).await {
            Ok(GradeResponse::Acknowledged(_)) => Ok(()),
            Ok(GradeResponse::Error(error)) => Err(GraderProcessError::Helper {
                code: error.code,
                message: error.message,
            }),
            Ok(_) => Err(GraderProcessError::UnexpectedResponse(
                "acknowledged",
                "other",
            )),
            Err(error) => Err(error),
        };
        let teardown_result = self.teardown().await;
        shutdown_result.and(teardown_result)
    }

    /// Reap the member and every descendant in its dedicated process group:
    /// grace wait, group terminate, grace wait, group kill, reap. The final
    /// group kill is unconditional: a leader that already exited can leave
    /// live descendants behind, and a departed group answers ESRCH, which is
    /// harmless. (The pid-reuse window between reap and sweep is the accepted
    /// residual of the killpg pattern, unchanged from the design.)
    async fn teardown(&mut self) -> Result<(), GraderProcessError> {
        // Close the request pipe first: a healthy member parked in its read
        // loop sees EOF and exits on its own, so the first grace wait below
        // returns in milliseconds. The fault path runs this per member with
        // no shutdown exchange, and holding stdin open there burned the full
        // grace on every healthy member (~5 s each, serially).
        drop(self.stdin.take());
        if self
            .child
            .try_wait()
            .map_err(GraderProcessError::Wait)?
            .is_none()
        {
            match timeout(TEARDOWN_GRACE, self.child.wait()).await {
                Ok(wait) => {
                    wait.map_err(GraderProcessError::Wait)?;
                }
                Err(_) => {
                    self.signal_group(Signal::Terminate);
                    match timeout(TEARDOWN_GRACE, self.child.wait()).await {
                        Ok(wait) => {
                            wait.map_err(GraderProcessError::Wait)?;
                        }
                        Err(_) => {
                            self.signal_group(Signal::Kill);
                            self.child.wait().await.map_err(GraderProcessError::Wait)?;
                        }
                    }
                }
            }
        }
        // The leader is reaped (or was already gone): sweep any descendants
        // still alive in the group.
        self.signal_group(Signal::Kill);
        Ok(())
    }
}

#[cfg(unix)]
fn configure_member_process(command: &mut Command) {
    // SAFETY: runs in the child between fork and exec and only invokes the
    // async-signal-safe setpgid and setrlimit.
    unsafe {
        command.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            let limit = libc::rlimit {
                rlim_cur: ADDRESS_SPACE_LIMIT_BYTES as libc::rlim_t,
                rlim_max: libc::RLIM_INFINITY,
            };
            if libc::setrlimit(libc::RLIMIT_AS, &limit) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

#[cfg(not(unix))]
fn configure_member_process(_command: &mut Command) {}

/// Resolve the private grader module through the interpreter next to `aiperf`.
///
/// `AIPERF_ACCURACY_PYTHON` overrides the interpreter when set (resolved and
/// validated by [`crate::accuracy::worker::resolve_accuracy_python`], which refuses an
/// unusable value by name rather than falling back); unset keeps the fixed
/// sibling interpreter of the running `aiperf` executable.
fn installed_shim_invocation() -> Result<PathBuf, GraderProcessError> {
    let executable = std::env::current_exe().map_err(|_| GraderProcessError::Discovery)?;
    if !executable.is_absolute() {
        return Err(GraderProcessError::Discovery);
    }
    let parent = executable.parent().ok_or(GraderProcessError::Discovery)?;
    let sibling = parent.join(sibling_python_name());
    crate::accuracy::worker::resolve_accuracy_python(sibling.as_os_str())
        .map_err(|error| GraderProcessError::PythonProgram(error.to_string()))
}

#[cfg(windows)]
const fn sibling_python_name() -> &'static str {
    "python.exe"
}

#[cfg(not(windows))]
const fn sibling_python_name() -> &'static str {
    "python"
}

/// The fixed member environment: locale and tempdir only, plus a pinned hash
/// seed so grading is independent of interpreter hash randomization.
fn sanitized_helper_environment(
    parent: impl IntoIterator<Item = (OsString, OsString)>,
) -> BTreeMap<OsString, OsString> {
    let mut environment: BTreeMap<OsString, OsString> = parent
        .into_iter()
        .filter(|(key, _)| {
            matches!(
                key.to_str(),
                Some("LANG" | "LC_ALL" | "LC_CTYPE" | "TMPDIR")
            )
        })
        .collect();
    environment.insert(OsString::from("PYTHONHASHSEED"), OsString::from("0"));
    environment
}

/// Map the shim's closed hello-time error codes onto the startup taxonomy.
fn map_handshake_error(code: GradeErrorCode, message: String) -> GraderProcessError {
    match code {
        GradeErrorCode::PinMismatch => GraderProcessError::PinMismatch(message),
        GradeErrorCode::DegradedMode => GraderProcessError::DegradedMode(message),
        GradeErrorCode::UnsupportedVersion => GraderProcessError::InterpreterUnsupported(message),
        other => GraderProcessError::Helper {
            code: other,
            message,
        },
    }
}

/// Map a failed Rust-side identity re-verification onto the startup taxonomy.
fn map_identity_fault(fault: IdentityFault) -> GraderProcessError {
    match fault {
        IdentityFault::Packages => GraderProcessError::PinMismatch(fault.to_string()),
        IdentityFault::Implementation | IdentityFault::PythonMinor => {
            GraderProcessError::InterpreterUnsupported(fault.to_string())
        }
        IdentityFault::BuildIdentity
        | IdentityFault::OracleRevision
        | IdentityFault::DependencyMode
        | IdentityFault::Graders
        | IdentityFault::ReferenceFlag
        | IdentityFault::Shape => GraderProcessError::ProtocolMismatch(fault.to_string()),
    }
}

/// One pool member: its supervised process and validated identity.
#[derive(Debug)]
struct PoolMember {
    process: GraderProcess,
    identity: GraderIdentity,
}

/// A fixed-size pool of identical grader processes for one accuracy run.
///
/// The pool is spawned when the evaluator loads and shut down with it. At
/// most one request is outstanding per member; any protocol violation, EOF,
/// exit, deadline, or correlation mismatch latches the pool: no further
/// requests, teardown, and the accuracy evaluation fails with no partial
/// scoring.
pub struct GraderPool {
    members: Vec<Option<PoolMember>>,
    identity: GraderIdentity,
    next_request: u64,
    faulted: bool,
}

impl std::fmt::Debug for GraderPool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GraderPool")
            .field("size", &self.members.len())
            .field("faulted", &self.faulted)
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

impl GraderPool {
    /// Assemble the production pool from already-handshook fixture processes.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn probe_from_members(
        members: Vec<(GraderProcess, GraderIdentity)>,
    ) -> Result<Self, GraderProcessError> {
        let members: Vec<_> = members
            .into_iter()
            .map(|(process, identity)| PoolMember { process, identity })
            .collect();
        let identity = members
            .first()
            .map(|member| member.identity.clone())
            .ok_or(GraderProcessError::IdentityInconsistent(
                "an empty pool has no identity",
            ))?;
        for member in &members {
            if member.identity != identity {
                return Err(GraderProcessError::IdentityInconsistent(
                    "pool members reported different identities",
                ));
            }
        }
        Ok(Self {
            members: members.into_iter().map(Some).collect(),
            identity,
            next_request: 0,
            faulted: false,
        })
    }

    /// Spawn `size` members concurrently, handshake each, and require every
    /// validated identity to be identical before returning.
    ///
    /// `expected` carries the pins the run's grader actually uses, so a
    /// pure-regex grader starts on a plain wheel install while a Lighteval
    /// grader still fails closed without the accuracy extra.
    pub async fn start(
        size: usize,
        expected: ExpectedEnvironment,
    ) -> Result<Self, GraderProcessError> {
        let size = size.max(1);
        // Resolve the interpreter once for the whole pool. Resolving per member
        // would let an in-process `AIPERF_ACCURACY_PYTHON` change during the
        // start window give members different interpreters that still report
        // identical identities and pass the consistency check.
        let interpreter = installed_shim_invocation()?;
        let mut processes = Vec::with_capacity(size);
        for _ in 0..size {
            processes.push(GraderProcess::launch_with(interpreter.clone()).await?);
        }
        let mut handshakes = JoinSet::new();
        for (slot, process) in processes.into_iter().enumerate() {
            let expected = expected.clone();
            handshakes.spawn(async move {
                let request_id = format!("grader-pool:hello:{slot}");
                process.handshake(request_id, expected).await
            });
        }
        let mut members: Vec<Option<PoolMember>> = (0..size).map(|_| None).collect();
        let mut first_error: Option<GraderProcessError> = None;
        while let Some(joined) = handshakes.join_next().await {
            match joined {
                Ok(Ok(member)) => {
                    let slot = members.iter().position(|slot| slot.is_none());
                    if let Some(slot) = slot {
                        members[slot] = Some(member);
                    }
                }
                Ok(Err(error)) => {
                    first_error.get_or_insert(error);
                }
                Err(join_error) => {
                    first_error.get_or_insert(GraderProcessError::Protocol(
                        grade_protocol::GradeProtocolError::Encode(serde_json::Error::io(
                            std::io::Error::other(format!(
                                "grader member handshake task failed: {join_error}"
                            )),
                        )),
                    ));
                }
            }
        }
        if let Some(error) = first_error {
            for member in members.iter_mut().flatten() {
                let _ = member.process.teardown().await;
            }
            return Err(error);
        }
        let mut identity: Option<GraderIdentity> = None;
        for member in members.iter().flatten() {
            match &identity {
                None => identity = Some(member.identity.clone()),
                Some(first) if *first == member.identity => {}
                Some(_) => {
                    let error = GraderProcessError::IdentityInconsistent(
                        "pool members reported different identities",
                    );
                    for member in members.iter_mut().flatten() {
                        let _ = member.process.teardown().await;
                    }
                    return Err(error);
                }
            }
        }
        let identity = identity.ok_or(GraderProcessError::IdentityInconsistent(
            "an empty pool has no identity",
        ))?;
        Ok(Self {
            members,
            identity,
            next_request: 0,
            faulted: false,
        })
    }

    /// The pool's shared, validated identity.
    pub fn identity(&self) -> &GraderIdentity {
        &self.identity
    }

    /// The resolved interpreter every member was launched with.
    pub fn interpreter(&self) -> &Path {
        self.members
            .first()
            .and_then(|member| member.as_ref())
            .map(|member| member.process.interpreter.as_path())
            .unwrap_or_else(|| Path::new("python"))
    }

    /// Pool size, fixed at spawn and recorded in the engine identity.
    pub fn size(&self) -> usize {
        self.members.len()
    }

    /// The bounded redacted stderr markers retained from members.
    pub fn stderr_diagnostic(&self) -> Vec<u8> {
        self.members
            .iter()
            .flatten()
            .next()
            .map(|member| {
                member
                    .process
                    .stderr_diagnostic
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .clone()
            })
            .unwrap_or_default()
    }

    /// Grade `items` with `grader`, splitting into contiguous byte-budgeted
    /// sub-batches of at most 64 items, at most one outstanding request per
    /// member. Results come back in request order regardless of completion
    /// order. Any member fault latches the pool and fails the whole batch;
    /// partial results are never scored.
    pub async fn grade(
        &mut self,
        grader: &str,
        items: &[GradeItem],
    ) -> Result<Vec<crate::accuracy::grade_protocol::GradeResultItem>, GraderProcessError> {
        if self.faulted {
            return Err(GraderProcessError::Latched);
        }
        if items.is_empty() {
            return Ok(Vec::new());
        }
        match self.grade_inner(grader, items).await {
            Ok(results) => Ok(results),
            Err(error) => {
                self.faulted = true;
                self.teardown_all().await;
                Err(error)
            }
        }
    }

    async fn grade_inner(
        &mut self,
        grader: &str,
        items: &[GradeItem],
    ) -> Result<Vec<crate::accuracy::grade_protocol::GradeResultItem>, GraderProcessError> {
        // Partition by pool width as well as the protocol caps: a chunk
        // smaller than `cap × members` otherwise fills only part of the pool
        // (128 items over an 8-member pool would use 2 members).
        let count_cap = MAX_ITEMS_PER_REQUEST.min(items.len().div_ceil(self.members.len()).max(1));
        let sub_batches = split_into_sub_batches(items, count_cap);
        let mut results: Vec<crate::accuracy::grade_protocol::GradeResultItem> =
            Vec::with_capacity(items.len());
        for wave in sub_batches.chunks(self.members.len()) {
            let wave_results = self.grade_wave(grader, wave).await?;
            for mut items_out in wave_results {
                results.append(&mut items_out);
            }
        }
        Ok(results)
    }

    /// Run one wave: one sub-batch per member, concurrently.
    async fn grade_wave(
        &mut self,
        grader: &str,
        wave: &[Vec<GradeItem>],
    ) -> Result<Vec<Vec<crate::accuracy::grade_protocol::GradeResultItem>>, GraderProcessError>
    {
        let mut exchanges = JoinSet::new();
        for (slot, sub_batch) in wave.iter().enumerate() {
            let mut member = self.members[slot]
                .take()
                .ok_or(GraderProcessError::Latched)?;
            let request_id = self.request_id();
            let grader = grader.to_string();
            let items = sub_batch.clone();
            let expected_indices: Vec<u32> = items.iter().map(|item| item.index).collect();
            exchanges.spawn(async move {
                let result = member
                    .process
                    .grade_roundtrip(request_id, &grader, items)
                    .await;
                (slot, member, result, expected_indices)
            });
        }
        let mut ordered: Vec<Option<Vec<crate::accuracy::grade_protocol::GradeResultItem>>> =
            (0..wave.len()).map(|_| None).collect();
        let mut first_error: Option<GraderProcessError> = None;
        while let Some(joined) = exchanges.join_next().await {
            match joined {
                Ok((slot, member, result, expected_indices)) => {
                    self.members[slot] = Some(member);
                    match result {
                        Ok(items) => {
                            if let Err(error) = validate_item_set(&expected_indices, &items) {
                                first_error.get_or_insert(error);
                            } else {
                                ordered[slot] = Some(items);
                            }
                        }
                        Err(error) => {
                            first_error.get_or_insert(error);
                        }
                    }
                }
                Err(join_error) => {
                    first_error.get_or_insert(GraderProcessError::Wait(std::io::Error::other(
                        format!("grader member task failed: {join_error}"),
                    )));
                }
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        Ok(ordered
            .into_iter()
            .map(|items| items.unwrap_or_default())
            .collect())
    }

    /// Orderly shutdown of every member, then the teardown ladder for each.
    pub async fn shutdown(&mut self) -> Result<(), GraderProcessError> {
        let mut first_error: Option<GraderProcessError> = None;
        let mut next_request = self.next_request;
        for member in self.members.iter_mut().flatten() {
            next_request += 1;
            let request_id = format!("grader-pool:shutdown:{next_request}");
            if let Err(error) = member.process.shutdown_and_teardown(request_id).await {
                first_error.get_or_insert(error);
            }
        }
        self.next_request = next_request;
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Teardown every member without a shutdown exchange (fault path).
    async fn teardown_all(&mut self) {
        for member in self.members.iter_mut().flatten() {
            let _ = member.process.teardown().await;
        }
    }

    fn request_id(&mut self) -> String {
        self.next_request += 1;
        format!("grader-pool:request:{}", self.next_request)
    }
}

impl Drop for GraderPool {
    fn drop(&mut self) {
        // Unconditional per-member group sweep: a leader that already exited
        // can leave live descendants in its group (see GraderProcess::drop).
        for member in self.members.iter_mut().flatten() {
            member.process.signal_group(Signal::Kill);
        }
    }
}

/// The exact byte length of `value` as a JSON string on the wire: the two
/// quotes, two bytes for `"` `\` and the short escapes (`\b \t \n \f \r`),
/// six for the other C0 controls (`\u00XX`), and the UTF-8 bytes unchanged
/// otherwise (serde_json's writer is exactly this).
fn encoded_json_string_len(value: &str) -> usize {
    let mut len = 2;
    for ch in value.chars() {
        len += match ch {
            '"' | '\\' | '\u{08}' | '\t' | '\n' | '\u{0C}' | '\r' => 2,
            ch if (ch as u32) < 0x20 => 6,
            ch => ch.len_utf8(),
        };
    }
    len
}

/// Split into contiguous sub-batches under both caps: `count_cap` items per
/// batch (the protocol's 64 or the pool-width target, whichever is smaller)
/// and the encoded-byte budget (the 64 MiB frame cap
/// is enforced by byte-budgeted sub-batching, never by truncation).
fn split_into_sub_batches(items: &[GradeItem], count_cap: usize) -> Vec<Vec<GradeItem>> {
    let mut batches: Vec<Vec<GradeItem>> = Vec::new();
    let mut current: Vec<GradeItem> = Vec::new();
    let mut current_bytes = 0_usize;
    for item in items {
        // Budget the ENCODED size: escaping can multiply raw content
        // (a NUL is one raw byte but six on the wire), and an undersized
        // estimate would let a batch past the frame cap and fault the pool.
        let item_bytes = encoded_json_string_len(&item.response)
            + encoded_json_string_len(&item.ground_truth)
            + ITEM_WIRE_OVERHEAD_BYTES;
        if !current.is_empty()
            && (current.len() >= count_cap || current_bytes + item_bytes > REQUEST_BYTE_BUDGET)
        {
            batches.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.push(item.clone());
        current_bytes += item_bytes;
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// The response must carry exactly the request's index set, in request order.
fn validate_item_set(
    expected_indices: &[u32],
    items: &[crate::accuracy::grade_protocol::GradeResultItem],
) -> Result<(), GraderProcessError> {
    if items.len() != expected_indices.len() {
        return Err(GraderProcessError::ItemSet);
    }
    for (expected, item) in expected_indices.iter().zip(items.iter()) {
        let actual = match item {
            crate::accuracy::grade_protocol::GradeResultItem::Graded(graded) => graded.index,
            crate::accuracy::grade_protocol::GradeResultItem::Raised(raised) => raised.index,
        };
        if actual != *expected {
            return Err(GraderProcessError::ItemSet);
        }
    }
    Ok(())
}

/// Pool size: `clamp(available_parallelism, 1, 8)`, fixed at spawn.
/// The default bounds heavyweight Python imports independently of host core count.
pub fn default_pool_size() -> usize {
    pool_size_for_parallelism(
        std::thread::available_parallelism()
            .map(|width| width.get())
            .unwrap_or(1),
    )
}

fn pool_size_for_parallelism(width: usize) -> usize {
    width.clamp(1, 8)
}

#[cfg(feature = "test-util")]
#[expect(
    clippy::expect_used,
    reason = "test-util fixture builder: a spawn failure aborts the calling test"
)]
impl GraderProcess {
    /// Build a member around a scripted grade/v1 stdio fixture.
    #[doc(hidden)]
    pub fn probe_from_script(script: &str) -> Self {
        let mut command = Command::new("python3");
        command
            .arg("-c")
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(unix)]
        // SAFETY: the child-only pre-exec hook changes its own process group
        // without touching shared Rust state.
        unsafe {
            command.pre_exec(|| {
                if libc::setpgid(0, 0) == 0 {
                    Ok(())
                } else {
                    Err(std::io::Error::last_os_error())
                }
            });
        }
        let mut child = command.spawn().expect("spawn scripted grader member");
        #[cfg(unix)]
        let pgid = child.id().expect("spawn reports a pid") as i32;
        Self {
            stdin: Some(child.stdin.take().expect("member stdin")),
            stdout: BufReader::new(child.stdout.take().expect("member stdout")),
            stderr_diagnostic: Arc::new(Mutex::new(Vec::new())),
            #[cfg(unix)]
            pgid,
            child,
            workdir: PrivateWorkdir::create().expect("test workdir"),
            interpreter: PathBuf::from("python3"),
        }
    }

    /// Run the production handshake and retain its validated process and identity.
    #[doc(hidden)]
    pub async fn probe_handshake(
        self,
        request_id: String,
    ) -> Result<(Self, GraderIdentity), GraderProcessError> {
        // The probe exercises the full-pin requirement, the strictest case.
        let member = self
            .handshake(
                request_id,
                ExpectedEnvironment::for_grader("lighteval_latex"),
            )
            .await?;
        Ok((member.process, member.identity))
    }

    /// Run the production grade exchange with an explicit request deadline.
    #[doc(hidden)]
    pub async fn probe_grade_roundtrip_within(
        &mut self,
        request_id: String,
        grader: &str,
        items: Vec<GradeItem>,
        deadline: Duration,
    ) -> Result<Vec<grade_protocol::GradeResultItem>, GraderProcessError> {
        self.grade_roundtrip_within(request_id, grader, items, deadline)
            .await
    }

    /// Send a frame through the production framing boundary.
    #[doc(hidden)]
    pub async fn probe_send_frame(&mut self, frame: &[u8]) -> Result<(), GraderProcessError> {
        self.send_frame(frame).await
    }

    /// Run the production terminal teardown ladder.
    #[doc(hidden)]
    pub async fn probe_teardown(&mut self) -> Result<(), GraderProcessError> {
        self.teardown().await
    }

    /// Reap the actual leader before exercising descendant cleanup.
    #[doc(hidden)]
    pub async fn probe_reap_leader(&mut self) -> std::io::Result<std::process::ExitStatus> {
        self.child.wait().await
    }
}

#[cfg(test)]
#[path = "grader_process/pure_tests.rs"]
mod tests;
