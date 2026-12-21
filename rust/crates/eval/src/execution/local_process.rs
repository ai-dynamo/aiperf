// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Temporary-root local process execution for shared-verifier compatibility.

use crate::execution::contracts::execution::LocalExecutionResult;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    sync::{Arc, Mutex},
    time::Duration,
};
#[cfg(unix)]
use std::{fs::OpenOptions, os::unix::fs::OpenOptionsExt};

use async_trait::async_trait;
use tempfile::TempDir;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child as TokioChild, ChildStdin, ChildStdout, Command as TokioCommand},
};

use crate::execution::ArtifactDigest;
use crate::execution::contracts::adapter_supervision::{
    AdapterExit, AdapterProcess, AdapterSpawnRequest, AdapterSpawnTransaction, AdapterSpawner,
    AdapterSupervisionError, CancelReason,
};
use crate::model::wire::verifier::{RewardDocument, VerifierMode};
use crate::source::import::HarborTaskPackage;

use super::{EvalExecutionError, HarborSandboxRecipe};
use crate::model::wire::plan::ProviderCapabilities;

const MAX_LOCAL_FILE_BYTES: u64 = 1024 * 1024;

/// Bytes requested per stdout read. One read serves a whole chunk of the
/// child's output instead of a single byte, so a frame costs one syscall and
/// one clock read per chunk rather than one of each per byte.
const STDOUT_READ_CHUNK_BYTES: usize = 8192;

/// Tokio-process implementation of the streaming local adapter process seam.
#[derive(Clone, Debug)]
pub struct LocalAdapterSpawner {
    workdir: PathBuf,
}

impl LocalAdapterSpawner {
    /// Launches adapter argv within this already-isolated local task root.
    pub fn new(workdir: impl Into<PathBuf>) -> Self {
        Self {
            workdir: workdir.into(),
        }
    }
}

impl AdapterSpawner for LocalAdapterSpawner {
    fn begin_spawn(
        &self,
        request: AdapterSpawnRequest,
    ) -> Result<Box<dyn AdapterSpawnTransaction>, AdapterSupervisionError> {
        let (program, arguments) = request
            .argv()
            .split_first()
            .ok_or(AdapterSupervisionError::InvalidSpawnRequest("argv"))?;
        let mut command = TokioCommand::new(program);
        command
            .args(arguments)
            .current_dir(&self.workdir)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .envs(request.environment())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        configure_adapter_process_group(&mut command);
        let process = spawn_adapter_child(command, request.max_stderr_bytes())?;
        Ok(Box::new(LocalAdapterSpawnTransaction {
            process: Some(process),
        }))
    }
}

/// Launch transaction which keeps a local child fenced until ownership transfers.
struct LocalAdapterSpawnTransaction {
    process: Option<Box<dyn AdapterProcess>>,
}

#[async_trait(?Send)]
impl AdapterSpawnTransaction for LocalAdapterSpawnTransaction {
    async fn await_process(&mut self) -> Result<Box<dyn AdapterProcess>, AdapterSupervisionError> {
        self.process
            .take()
            .ok_or(AdapterSupervisionError::AlreadyReaped)
    }

    async fn abort(&mut self, deadline: Duration) -> Result<(), AdapterSupervisionError> {
        let Some(mut process) = self.process.take() else {
            return Ok(());
        };
        let cancel = process.cancel(CancelReason::HostShutdown, deadline).await;
        let reap = process.reap(deadline).await;
        match (cancel, reap) {
            (Ok(()), Ok(_)) => Ok(()),
            (Err(primary), Ok(_)) => Err(primary),
            (Ok(()), Err(recovery)) => {
                self.process = Some(process);
                Err(recovery)
            }
            (Err(primary), Err(recovery)) => {
                self.process = Some(process);
                Err(AdapterSupervisionError::Recovery {
                    primary: Box::new(primary),
                    recovery: Box::new(recovery),
                })
            }
        }
    }

    fn fence(&mut self) {
        if let Some(process) = self.process.as_deref_mut() {
            process.fence();
        }
    }
}

/// Starts a process whose stdin/stdout/stderr are retained for adapter supervision.
pub fn spawn_adapter_child(
    mut command: TokioCommand,
    max_stderr_bytes: usize,
) -> Result<Box<dyn AdapterProcess>, AdapterSupervisionError> {
    let mut child = command.spawn().map_err(|error| {
        AdapterSupervisionError::Process(format!("cannot start adapter: {error}"))
    })?;
    let process_group_id = child.id().ok_or_else(|| {
        AdapterSupervisionError::Process("adapter has no process identifier".to_owned())
    })? as i32;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| AdapterSupervisionError::Process("adapter has no stdin".to_owned()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| AdapterSupervisionError::Process("adapter has no stdout".to_owned()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| AdapterSupervisionError::Process("adapter has no stderr".to_owned()))?;
    let diagnostics = Arc::new(Mutex::new(AdapterDiagnostics::default()));
    let stderr_diagnostics = diagnostics.clone();
    let stderr_task = tokio::spawn(async move {
        let mut stderr = stderr;
        let mut chunk = [0_u8; 4096];
        loop {
            let read = match stderr.read(&mut chunk).await {
                Ok(read) => read,
                Err(_) => return,
            };
            if read == 0 {
                return;
            }
            let Ok(mut diagnostics) = stderr_diagnostics.lock() else {
                return;
            };
            let remaining = max_stderr_bytes
                .saturating_add(1)
                .saturating_sub(diagnostics.bytes.len());
            let retained = remaining.min(read);
            diagnostics.bytes.extend_from_slice(&chunk[..retained]);
            diagnostics.overflowed |= retained < read;
        }
    });
    Ok(Box::new(TokioAdapterProcess {
        child,
        process_group_id,
        stdin: Some(stdin),
        stdout,
        pending_stdout: Vec::new(),
        scanned_stdout: 0,
        diagnostics,
        stderr_task,
    }))
}

#[derive(Default)]
struct AdapterDiagnostics {
    bytes: Vec<u8>,
    overflowed: bool,
}

struct TokioAdapterProcess {
    child: TokioChild,
    process_group_id: i32,
    stdin: Option<ChildStdin>,
    stdout: ChildStdout,
    /// The bytes of the frame currently being assembled: whatever a chunked
    /// read consumed past its terminator, plus every byte of an in-progress
    /// frame. Retaining them here — rather than in a call-local buffer — is what
    /// lets a chunked read never lose a frame the child already wrote, including
    /// when the frame's deadline elapses mid-frame.
    pending_stdout: Vec<u8>,
    /// Prefix of `pending_stdout` already scanned and known to hold no newline,
    /// so each read inspects only newly appended bytes.
    scanned_stdout: usize,
    diagnostics: Arc<Mutex<AdapterDiagnostics>>,
    stderr_task: tokio::task::JoinHandle<()>,
}

#[async_trait(?Send)]
impl AdapterProcess for TokioAdapterProcess {
    async fn write_frame(
        &mut self,
        frame: &[u8],
        deadline: std::time::Duration,
    ) -> Result<(), AdapterSupervisionError> {
        let stdin = self.stdin.as_mut().ok_or_else(|| {
            AdapterSupervisionError::Process("adapter stdin is closed".to_owned())
        })?;
        tokio::time::timeout(deadline, async {
            stdin.write_all(frame).await?;
            stdin.flush().await
        })
        .await
        .map_err(|_| AdapterSupervisionError::Process("adapter stdin deadline elapsed".to_owned()))?
        .map_err(|error| {
            AdapterSupervisionError::Process(format!("cannot write adapter stdin: {error}"))
        })
    }

    async fn read_stdout_frame(
        &mut self,
        max_bytes: usize,
        deadline: std::time::Duration,
    ) -> Result<Vec<u8>, AdapterSupervisionError> {
        let deadline = tokio::time::Instant::now()
            .checked_add(deadline)
            .ok_or_else(|| {
                AdapterSupervisionError::Process("adapter stdout deadline is invalid".to_owned())
            })?;
        let mut chunk = [0_u8; STDOUT_READ_CHUNK_BYTES];
        loop {
            // The retained buffer holds every byte of this frame read so far, so
            // the cap and terminator rules are the ones the byte-wise read
            // applied — applied to the whole buffered slice instead of one byte
            // at a time. A retained frame is returned before another read, and a
            // retained partial frame survives a deadline error rather than being
            // discarded with the bytes already consumed from the pipe.
            let scanned = self.scanned_stdout.min(self.pending_stdout.len());
            if let Some(offset) = self.pending_stdout[scanned..]
                .iter()
                .position(|byte| *byte == b'\n')
            {
                let count = scanned.saturating_add(offset).saturating_add(1);
                if count > max_bytes {
                    return Err(AdapterSupervisionError::bounded_stdout_frame(
                        max_bytes.saturating_add(1),
                        max_bytes,
                    ));
                }
                let remainder = self.pending_stdout.split_off(count);
                // The remainder has not been scanned.
                self.scanned_stdout = 0;
                return Ok(std::mem::replace(&mut self.pending_stdout, remainder));
            }
            self.scanned_stdout = self.pending_stdout.len();
            if self.pending_stdout.len() > max_bytes {
                return Err(AdapterSupervisionError::bounded_stdout_frame(
                    max_bytes.saturating_add(1),
                    max_bytes,
                ));
            }
            // One frame is one absolute budget: the remaining time is recomputed
            // per read, never per byte, and a read never renews it.
            let remaining = deadline
                .checked_duration_since(tokio::time::Instant::now())
                .filter(|remaining| !remaining.is_zero())
                .ok_or_else(|| {
                    AdapterSupervisionError::Process("adapter stdout deadline elapsed".to_owned())
                })?;
            let read = tokio::time::timeout(remaining, self.stdout.read(&mut chunk))
                .await
                .map_err(|_| {
                    AdapterSupervisionError::Process("adapter stdout deadline elapsed".to_owned())
                })?
                .map_err(|error| {
                    AdapterSupervisionError::Process(format!("cannot read adapter stdout: {error}"))
                })?;
            if read == 0 {
                return if self.pending_stdout.is_empty() {
                    Err(AdapterSupervisionError::EndOfStream)
                } else {
                    Err(AdapterSupervisionError::Process(
                        "adapter stdout ended before a JSONL frame terminator".to_owned(),
                    ))
                };
            }
            self.pending_stdout.extend_from_slice(&chunk[..read]);
        }
    }

    async fn drain_stderr(&mut self, max_bytes: usize) -> Result<Vec<u8>, AdapterSupervisionError> {
        let mut diagnostics = self.diagnostics.lock().map_err(|_| {
            AdapterSupervisionError::Process("adapter diagnostics lock poisoned".to_owned())
        })?;
        if diagnostics.overflowed || diagnostics.bytes.len() > max_bytes {
            return Err(AdapterSupervisionError::bounded_diagnostic_output(
                diagnostics.bytes.len(),
                max_bytes,
            ));
        }
        Ok(std::mem::take(&mut diagnostics.bytes))
    }

    async fn cancel(
        &mut self,
        _: CancelReason,
        _: std::time::Duration,
    ) -> Result<(), AdapterSupervisionError> {
        terminate_adapter_process_group(self.process_group_id)
    }

    async fn reap(
        &mut self,
        deadline: std::time::Duration,
    ) -> Result<AdapterExit, AdapterSupervisionError> {
        let deadline = tokio::time::Instant::now()
            .checked_add(deadline)
            .ok_or_else(|| {
                AdapterSupervisionError::Process("adapter reap deadline is invalid".to_owned())
            })?;
        kill_adapter_process_group(self.process_group_id)?;
        let remaining = remaining_adapter_deadline(deadline, "adapter reap deadline elapsed")?;
        tokio::time::timeout(remaining, self.child.wait())
            .await
            .map_err(|_| {
                AdapterSupervisionError::Process("adapter reap deadline elapsed".to_owned())
            })?
            .map_err(|error| {
                AdapterSupervisionError::Process(format!("cannot reap adapter: {error}"))
            })?;
        wait_for_adapter_process_group_exit(self.process_group_id, deadline).await?;
        self.stderr_task.abort();
        Ok(AdapterExit::Reaped)
    }

    fn fence(&mut self) {
        let _ = kill_adapter_process_group(self.process_group_id);
        self.stderr_task.abort();
    }

    async fn close_stdin(&mut self) -> Result<(), AdapterSupervisionError> {
        // Dropping the owned stdin handle closes the pipe, so a remote side
        // blocked reading its own stdin observes EOF and can exit on its own
        // instead of waiting out the reap budget.
        self.stdin.take();
        Ok(())
    }

    async fn await_exit(
        &mut self,
        deadline: std::time::Duration,
    ) -> Result<Option<i32>, AdapterSupervisionError> {
        let deadline = tokio::time::Instant::now()
            .checked_add(deadline)
            .ok_or_else(|| {
                AdapterSupervisionError::Process("adapter exit deadline is invalid".to_owned())
            })?;
        let remaining = remaining_adapter_deadline(deadline, "adapter exit deadline elapsed")?;
        match tokio::time::timeout(remaining, self.child.wait()).await {
            Ok(Ok(status)) => Ok(status.code()),
            Ok(Err(error)) => Err(AdapterSupervisionError::Process(format!(
                "cannot observe adapter exit: {error}"
            ))),
            Err(_) => Ok(None),
        }
    }
}

#[cfg(unix)]
pub fn configure_adapter_process_group(command: &mut TokioCommand) {
    // SAFETY: `setsid` is async-signal-safe in the forked process, giving this
    // session ownership over its direct child and every adapter descendant.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

#[cfg(not(unix))]
pub fn configure_adapter_process_group(_: &mut TokioCommand) {}

#[cfg(unix)]
fn signal_adapter_process_group(
    process_group_id: i32,
    signal: libc::c_int,
) -> Result<(), AdapterSupervisionError> {
    let result = unsafe { libc::kill(-process_group_id, signal) };
    if result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
        Ok(())
    } else {
        Err(AdapterSupervisionError::Process(format!(
            "cannot signal adapter process group: {}",
            std::io::Error::last_os_error()
        )))
    }
}

#[cfg(unix)]
fn terminate_adapter_process_group(process_group_id: i32) -> Result<(), AdapterSupervisionError> {
    signal_adapter_process_group(process_group_id, libc::SIGTERM)
}

#[cfg(unix)]
fn kill_adapter_process_group(process_group_id: i32) -> Result<(), AdapterSupervisionError> {
    signal_adapter_process_group(process_group_id, libc::SIGKILL)
}

#[cfg(not(unix))]
fn terminate_adapter_process_group(_: i32) -> Result<(), AdapterSupervisionError> {
    Err(AdapterSupervisionError::Process(
        "adapter process-group cleanup requires a Unix host".to_owned(),
    ))
}

#[cfg(not(unix))]
fn kill_adapter_process_group(_: i32) -> Result<(), AdapterSupervisionError> {
    Err(AdapterSupervisionError::Process(
        "adapter process-group cleanup requires a Unix host".to_owned(),
    ))
}

#[cfg(unix)]
async fn wait_for_adapter_process_group_exit(
    process_group_id: i32,
    deadline: tokio::time::Instant,
) -> Result<(), AdapterSupervisionError> {
    while adapter_process_group_exists(process_group_id)? {
        let remaining = remaining_adapter_deadline(deadline, "adapter reap deadline elapsed")?;
        tokio::time::sleep(remaining.min(Duration::from_millis(10))).await;
    }
    Ok(())
}

#[cfg(unix)]
fn adapter_process_group_exists(process_group_id: i32) -> Result<bool, AdapterSupervisionError> {
    let result = unsafe { libc::kill(-process_group_id, 0) };
    if result == 0 {
        return Ok(true);
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::ESRCH) => Ok(false),
        Some(libc::EPERM) => Ok(true),
        _ => Err(AdapterSupervisionError::Process(format!(
            "cannot inspect adapter process group: {}",
            std::io::Error::last_os_error()
        ))),
    }
}

fn remaining_adapter_deadline(
    deadline: tokio::time::Instant,
    message: &str,
) -> Result<Duration, AdapterSupervisionError> {
    deadline
        .checked_duration_since(tokio::time::Instant::now())
        .filter(|remaining| !remaining.is_zero())
        .ok_or_else(|| AdapterSupervisionError::Process(message.to_owned()))
}

#[cfg(not(unix))]
async fn wait_for_adapter_process_group_exit(
    _: i32,
    _: tokio::time::Instant,
) -> Result<(), AdapterSupervisionError> {
    Err(AdapterSupervisionError::Process(
        "adapter process-group cleanup requires a Unix host".to_owned(),
    ))
}

/// Selects the isolated root materialized for one evaluation participant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SandboxRole {
    /// Root in which the selected agent executes.
    Agent,
    /// Root for a verifier explicitly authorized to share the task sandbox.
    SharedVerifier,
    /// Fresh root for a separately provisioned verifier.
    SeparateVerifier,
}

/// Concrete local process provider for deterministic package execution.
#[derive(Debug, Default)]
pub struct LocalProcessSandbox;

impl LocalProcessSandbox {
    /// Creates an empty local-process provider.
    pub const fn new() -> Self {
        Self
    }

    /// Writes exactly the acquired package bytes into an isolated temporary root.
    pub fn materialize(
        &self,
        _: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        _: SandboxRole,
    ) -> Result<MaterializedSandbox, EvalExecutionError> {
        let lease = tempfile::tempdir()
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        package.materialize_source_into(lease.path())?;
        fs::create_dir_all(lease.path().join("results"))
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        Ok(MaterializedSandbox { lease })
    }

    /// Runs the package agent and an explicitly shared verifier in one temporary root.
    pub fn execute(
        &self,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        verifier_mode: VerifierMode,
    ) -> Result<LocalExecutionResult, EvalExecutionError> {
        self.execute_with_agent_command(recipe, package, package.agent_command(), verifier_mode)
    }

    /// Runs a package with a caller-supplied external agent command.
    pub fn execute_with_agent_command(
        &self,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        agent_command: &[String],
        verifier_mode: VerifierMode,
    ) -> Result<LocalExecutionResult, EvalExecutionError> {
        if verifier_mode == VerifierMode::Separate {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "separate verifier isolation",
            ));
        }
        if package.execution_plan().is_multi_step() {
            return Err(EvalExecutionError::UnsupportedMultiStep);
        }
        if package.is_standard_directory() {
            package
                .execution_plan()
                .validate_for(ProviderCapabilities::none())?;
        }
        let agent = self.materialize(recipe, package, SandboxRole::Agent)?;
        let environment = vec![(
            "AIPERF_EVAL_INSTRUCTION".to_owned(),
            package.instruction().to_owned(),
        )];
        agent.run(agent_command, &environment)?;
        let artifacts = collect_declared_artifacts(&agent, package)?;
        agent.clear_reward_files()?;
        let output = agent.run_verifier(package.verifier_command(), &environment)?;
        let exit_status =
            output
                .status
                .code()
                .ok_or(EvalExecutionError::VerifierProcessFailure {
                    stage: "task status",
                })?;
        let reward = parse_reward(&agent, exit_status)?;
        let verifier = ArtifactDigest::parse(package.verifier())
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        Ok(LocalExecutionResult {
            artifacts,
            reward,
            verifier,
            image_binding: None,
            shared_execution_receipt: None,
            verifier_output: None,
        })
    }
}

/// A live local sandbox root whose lease removes it when evaluation finishes.
#[derive(Debug)]
pub struct MaterializedSandbox {
    lease: TempDir,
}

impl MaterializedSandbox {
    /// Returns the private process root.
    pub fn root(&self) -> &Path {
        self.lease.path()
    }

    /// Maps a declared absolute artifact path into this private root.
    pub fn artifact_path(&self, declared_path: &str) -> Result<PathBuf, EvalExecutionError> {
        let relative = declared_path
            .strip_prefix('/')
            .filter(|path| {
                !path.is_empty() && !path.split('/').any(|part| part == "." || part == "..")
            })
            .ok_or_else(|| {
                EvalExecutionError::Materialization("invalid declared artifact path".to_owned())
            })?;
        Ok(self.root().join(relative))
    }

    /// Runs an argv with no inherited environment in this sandbox root.
    pub fn run(
        &self,
        argv: &[String],
        environment: &[(String, String)],
    ) -> Result<ProcessOutput, EvalExecutionError> {
        self.run_inner(argv, environment, false)
    }

    fn clear_reward_files(&self) -> Result<(), EvalExecutionError> {
        for name in ["reward.json", "reward.txt"] {
            // Unlinking the final component also removes an agent-created symlink,
            // without following it to its target.
            match fs::remove_file(self.root().join(name)) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => {
                    return Err(EvalExecutionError::ArtifactCollection(
                        "failed to clear pre-verifier reward".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn run_verifier(
        &self,
        argv: &[String],
        environment: &[(String, String)],
    ) -> Result<ProcessOutput, EvalExecutionError> {
        self.run_inner(argv, environment, true)
    }

    fn run_inner(
        &self,
        argv: &[String],
        environment: &[(String, String)],
        allow_nonzero: bool,
    ) -> Result<ProcessOutput, EvalExecutionError> {
        let (program, arguments) = argv
            .split_first()
            .ok_or(EvalExecutionError::InvalidCommand)?;
        if program.trim().is_empty() || arguments.iter().any(|argument| argument.trim().is_empty())
        {
            return Err(EvalExecutionError::InvalidCommand);
        }
        let status = Command::new(program)
            .args(arguments)
            .current_dir(self.root())
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("AIPERF_EVAL_ROOT", self.root())
            .envs(environment.iter().map(|(key, value)| (key, value)))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|_| EvalExecutionError::ProcessSpawn(program.clone()))?;
        if !allow_nonzero && !status.success() {
            return Err(EvalExecutionError::ProcessFailure(program.clone()));
        }
        Ok(ProcessOutput {
            status,
            stdout: Vec::new(),
            stderr: Vec::new(),
        })
    }
}

/// Terminal outcome of a successful local sandbox process.
#[derive(Debug)]
pub struct ProcessOutput {
    /// Terminal process status.
    pub status: ExitStatus,
    /// Standard output bytes; empty because the sandbox discards the stream.
    pub stdout: Vec<u8>,
    /// Standard error bytes; empty because the sandbox discards the stream.
    pub stderr: Vec<u8>,
}

fn collect_declared_artifacts(
    sandbox: &MaterializedSandbox,
    package: &HarborTaskPackage,
) -> Result<Vec<(String, ArtifactDigest)>, EvalExecutionError> {
    package
        .declared_artifacts()
        .iter()
        .map(|path| {
            let artifact_path = sandbox.artifact_path(path)?;
            let bytes = read_file_bounded(&artifact_path, "declared artifact")?;
            Ok((path.clone(), ArtifactDigest::from_bytes(&bytes)))
        })
        .collect()
}

fn parse_reward(
    sandbox: &MaterializedSandbox,
    exit_status: i32,
) -> Result<RewardDocument, EvalExecutionError> {
    let reward_json = read_optional_file_bounded(&sandbox.root().join("reward.json"))
        .map_err(classify_local_reward_read)?;
    let reward_txt = match reward_json.as_ref() {
        Some(_) => None,
        None => read_optional_file_bounded(&sandbox.root().join("reward.txt"))
            .map_err(classify_local_reward_read)?,
    };
    let reward = RewardDocument::parse(reward_json.as_deref(), reward_txt.as_deref())
        .map_err(|error| verifier_reward_error(exit_status, error))?;
    tracing::debug!(exit_status, "verifier reward collected");
    Ok(reward)
}

fn classify_local_reward_read(error: EvalExecutionError) -> EvalExecutionError {
    match error {
        EvalExecutionError::ArtifactCollection(_) => EvalExecutionError::VerifierProcessFailure {
            stage: "local reward evidence",
        },
        other => other,
    }
}

#[cfg(unix)]
fn read_optional_file_bounded(path: &Path) -> Result<Option<Vec<u8>>, EvalExecutionError> {
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) if error.raw_os_error() == Some(libc::ELOOP) => {
            return Err(EvalExecutionError::ArtifactCollection(format!(
                "verifier reward is not a regular file: {}",
                path.display()
            )));
        }
        Err(error) => return Err(EvalExecutionError::ArtifactCollection(error.to_string())),
    };
    ensure_regular_file(&file, path, "verifier reward")?;
    read_open_file_bounded(file).map(Some)
}

#[cfg(not(unix))]
fn read_optional_file_bounded(_path: &Path) -> Result<Option<Vec<u8>>, EvalExecutionError> {
    Err(EvalExecutionError::UnsupportedEnforcement(
        "secure local reward reads require a Unix host",
    ))
}

fn read_file_bounded(path: &Path, kind: &str) -> Result<Vec<u8>, EvalExecutionError> {
    let file = open_regular_file(path, kind)?;
    read_open_file_bounded(file)
}

#[cfg(unix)]
fn open_regular_file(path: &Path, kind: &str) -> Result<fs::File, EvalExecutionError> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
    ensure_regular_file(&file, path, kind)?;
    Ok(file)
}

#[cfg(not(unix))]
fn open_regular_file(path: &Path, _: &str) -> Result<fs::File, EvalExecutionError> {
    Err(EvalExecutionError::ArtifactCollection(format!(
        "secure local artifact reads require a Unix host: {}",
        path.display()
    )))
}

#[cfg(unix)]
fn ensure_regular_file(file: &fs::File, path: &Path, kind: &str) -> Result<(), EvalExecutionError> {
    let metadata = file
        .metadata()
        .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
    if !metadata.file_type().is_file() {
        return Err(EvalExecutionError::ArtifactCollection(format!(
            "{kind} is not a regular file: {}",
            path.display()
        )));
    }
    Ok(())
}

fn read_open_file_bounded(file: fs::File) -> Result<Vec<u8>, EvalExecutionError> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    aiperf_core::fsio::artifact_file::read_open_file_bounded(file, MAX_LOCAL_FILE_BYTES).map_err(
        |error| match error {
            BoundedReadError::TooLarge { .. } => EvalExecutionError::ArtifactCollection(
                "local artifact exceeds the maximum size".to_owned(),
            ),
            other => EvalExecutionError::ArtifactCollection(other.to_string()),
        },
    )
}

fn verifier_reward_error(
    exit_status: i32,
    _: crate::model::wire::verifier::RewardError,
) -> EvalExecutionError {
    EvalExecutionError::VerifierFailed {
        exit_status,
        reason: "verifier reward is missing or invalid".to_owned(),
    }
}
