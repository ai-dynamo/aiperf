// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Supervised stdio client for the canonical Python/Lighteval evaluator.
//!
//! This control-plane client never contacts an inference server. Rust sends LLM
//! requests and reads streaming responses through the normal AIPerf transport;
//! the child receives completed response text only for grading.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fmt::{self, Display};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
#[cfg(unix)]
use std::time::Duration;

use async_trait::async_trait;
use parking_lot::Mutex as SyncMutex;
use serde::de::DeserializeOwned;
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader, BufWriter,
};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex as AsyncMutex, oneshot};
use tokio::task::JoinHandle;

use crate::accuracy::protocol::{
    EVALUATOR_PROTOCOL_VERSION, EvaluatorGradeBatch, EvaluatorGradeItem, EvaluatorIdentity,
    EvaluatorLoadConfig, EvaluatorLoadResult, EvaluatorPreparedArchive, EvaluatorPreparedPage,
    EvaluatorProblemPage, ShutdownResult, WorkerRequest, WorkerResponse,
};

const MAX_PROTOCOL_LINE_BYTES: usize = 64 * 1024 * 1024;
const MAX_STDERR_LINE_BYTES: usize = 64 * 1024;
const REQUIRED_CAPABILITIES: &[&str] = &["load", "next_problems", "grade_batch", "shutdown"];
#[cfg(unix)]
const PROCESS_GROUP_REAP_TIMEOUT: Duration = Duration::from_secs(2);

/// Exact parent-environment keys forwarded to the evaluator subprocess.
///
/// [`PythonEvaluator::spawn`] calls `env_clear()` before installing a curated
/// allowlist: passing the full parent environment leaks unrelated host secrets
/// (cloud credentials, database URLs, foreign API tokens) into a third-party
/// Python evaluator. Only the interpreter/runtime essentials below survive
/// `env_clear()`; callers add anything else explicitly through
/// [`WorkerProcessConfig::env`].
const FORWARDED_ENVIRONMENT_KEYS: &[&str] = &[
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
];

/// Parent-environment key prefixes forwarded to the evaluator subprocess.
///
/// Namespaced runtime configuration the canonical evaluator stack genuinely
/// reads — Hugging Face hub/dataset roots and tokens, transformers caches,
/// freedesktop dirs, and AIPerf worker settings. These are the vars a curated
/// deployment would supply; unrelated host secrets outside these namespaces stay
/// cleared, matching the supervised path's intent.
const FORWARDED_ENVIRONMENT_PREFIXES: &[&str] =
    &["AIPERF_", "HF_", "HUGGINGFACE_", "TRANSFORMERS_", "XDG_"];
const GRADER_OVERRIDE_CAPABILITY: &str = "grader_override";

/// Sink for worker stderr lines.
pub trait EvaluatorLogSink: Send + Sync {
    /// Consume one lossy-decoded stderr line without its LF/CRLF terminator.
    /// Lines exceeding 64 KiB (MAX_STDERR_LINE_BYTES, including the terminator)
    /// retain only a marked prefix; the relay drains the remainder before the next line.
    fn log_line(&self, line: &str);
}

/// Default log sink forwarding evaluator diagnostics to process stderr.
#[derive(Debug, Clone, Copy, Default)]
pub struct StderrEvaluatorLogSink;

impl EvaluatorLogSink for StderrEvaluatorLogSink {
    fn log_line(&self, line: &str) {
        eprintln!("[accuracy-evaluator] {line}");
    }
}

/// Name of the environment variable overriding the Python interpreter used to
/// launch the accuracy evaluator worker.
///
/// @env type: path
/// @env default: python (evaluator worker) or the fixed sibling interpreter (grader pool)
/// @env description: Python interpreter path/name used to launch every Python accuracy process: the `aiperf.rust_shims.accuracy_worker` evaluator subprocess and the `python` grading engine's `aiperf.grader_shim` pool members. Unset falls back to `python` resolved through `PATH` for the evaluator worker and to the fixed sibling interpreter of the running `aiperf` executable for the grader pool. A set value that names neither an executable file nor a program on `PATH` is a hard error naming the variable; the override never silently falls back. Explicit relative executable paths are joined against the invoking process working directory without canonicalizing the interpreter symlink.
const ACCURACY_PYTHON_ENV: &str = "AIPERF_ACCURACY_PYTHON";

/// The `PATH`-resolved program the accuracy evaluator worker falls back to.
///
/// Test-only: the production launch passes the policy's declared interpreter to
/// [`WorkerProcessConfig::python_module_for`], so this constant exists to pin
/// the documented default in the tests that exercise it.
#[cfg(test)]
const ACCURACY_PYTHON_DEFAULT: &str = "python";

/// A configured `AIPERF_ACCURACY_PYTHON` value that cannot be launched.
///
/// Carries the refusal text, which always names the variable so the operator
/// knows which setting to correct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccuracyPythonError(String);

impl Display for AccuracyPythonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for AccuracyPythonError {}

/// Resolve the interpreter that launches one Python accuracy process.
///
/// `AIPERF_ACCURACY_PYTHON` names the interpreter when set; `default` (the
/// caller's own fallback — `python` on `PATH` for the evaluator worker, the
/// fixed sibling interpreter for the grader pool) is used verbatim otherwise.
///
/// A set value must name an executable file or a program on `PATH`; anything
/// else is a hard error naming the variable. An explicit override never
/// silently falls back to the default, matching the no-fallback rule the
/// operator's native-binary resolver applies to `AIPERF_EXEC_BIN`. The two
/// resolvers share that rule but not the
/// executable predicate: this one tests permission bits, while the operator
/// resolver probes `access(X_OK)`. That divergence is deliberate and is not
/// unified here because the two spawn different programs.
///
/// # Errors
///
/// Returns [`AccuracyPythonError`] when the variable is set to an empty value
/// or to a value that resolves to no executable.
pub fn resolve_accuracy_python(default: &OsStr) -> Result<PathBuf, AccuracyPythonError> {
    match aiperf_core::env::read_raw_os(ACCURACY_PYTHON_ENV) {
        None => Ok(PathBuf::from(default)),
        Some(value) if value.is_empty() => Err(AccuracyPythonError(format!(
            "{ACCURACY_PYTHON_ENV} must not be empty; unset it to use the default interpreter"
        ))),
        Some(value) => resolve_program(&value).map_err(|refusal| {
            AccuracyPythonError(format!(
                "{ACCURACY_PYTHON_ENV} names {}, which {}; refusing to silently fall back to the \
                 default interpreter",
                value.to_string_lossy(),
                refusal.describe()
            ))
        }),
    }
}

/// Why an explicitly configured interpreter value could not be launched.
///
/// The cases carry distinct text so an operator can tell a mistyped path from a
/// file that exists but is not executable from a bare name that is not on
/// `PATH`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProgramRefusal {
    /// A path-shaped value that names no existing file.
    Missing,
    /// A path-shaped value that exists but is not executable by this process.
    NotExecutable,
    /// A bare program name with no executable match on `PATH`.
    NotOnPath,
}

impl ProgramRefusal {
    /// The clause completing "`AIPERF_ACCURACY_PYTHON` names <value>, which …".
    const fn describe(self) -> &'static str {
        match self {
            Self::Missing => "is not an existing file",
            Self::NotExecutable => "is not executable",
            Self::NotOnPath => "is not a program on PATH",
        }
    }
}

/// Resolve one explicitly configured interpreter value to a launchable path.
///
/// A value containing a path separator is treated as a file path and must be
/// an executable file; any other value is a bare program name resolved through
/// `PATH`. A relative file path is joined against the invoking process's working
/// directory so it remains launchable after a child enters its private workdir.
/// The returned path is never canonicalized: a virtual environment's
/// `bin/python` is a symlink whose directory holds the `pyvenv.cfg` that makes
/// the environment, so resolving the link would silently drop the environment.
fn resolve_program(value: &OsStr) -> Result<PathBuf, ProgramRefusal> {
    let path = Path::new(value);
    if is_path_shaped(value) {
        if !path.is_file() {
            return Err(ProgramRefusal::Missing);
        }
        if !is_executable(path) {
            return Err(ProgramRefusal::NotExecutable);
        }
        let cwd = std::env::current_dir().ok();
        Ok(resolve_against_cwd(path.to_path_buf(), cwd.as_deref()))
    } else {
        which(value).ok_or(ProgramRefusal::NotOnPath)
    }
}

/// Whether `value` names a file path rather than a bare program name.
fn is_path_shaped(value: &OsStr) -> bool {
    let text = value.to_string_lossy();
    text.contains('/') || (cfg!(windows) && text.contains('\\'))
}

/// The `PATH` lookup, without pulling in a process-listing dependency.
///
/// A relative `PATH` entry yields a relative candidate, which `is_file()`
/// resolves against this process's working directory. The match is joined
/// against that directory before it is returned, so the resolved path stays
/// launchable by a child that sets its own `current_dir` (the grader pool's
/// private empty workdir) instead of failing there while the evaluator worker
/// succeeds. The join is not a canonicalization, so a virtual environment's
/// `bin/python` symlink is preserved.
fn which(command: &OsStr) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let cwd = std::env::current_dir().ok();
    std::env::split_paths(&path)
        .flat_map(|directory| {
            program_candidates(command)
                .into_iter()
                .map(move |name| directory.join(name))
        })
        .find(|candidate| candidate.is_file() && is_executable(candidate))
        .map(|candidate| resolve_against_cwd(candidate, cwd.as_deref()))
}

/// Join a relative executable candidate against the process working directory.
///
/// An absolute candidate is returned unchanged; when the working directory is
/// unavailable the candidate is returned as-is rather than failing the lookup.
fn resolve_against_cwd(candidate: PathBuf, cwd: Option<&Path>) -> PathBuf {
    if candidate.is_absolute() {
        return candidate;
    }
    match cwd {
        Some(cwd) => cwd.join(candidate),
        None => candidate,
    }
}

/// The file names a bare `command` may carry on this platform.
fn program_candidates(command: &OsStr) -> Vec<OsString> {
    #[cfg(windows)]
    {
        let mut candidates = vec![command.to_os_string()];
        if Path::new(command).extension().is_none() {
            let mut with_extension = command.to_os_string();
            with_extension.push(".exe");
            candidates.push(with_extension);
        }
        candidates
    }
    #[cfg(not(windows))]
    {
        vec![command.to_os_string()]
    }
}

/// Whether `path` has any execute bit set (owner, group, or other).
///
/// A permission-bit check, not an `access(X_OK)` probe: it does not account for
/// the effective uid/gid or ACLs, and no filesystem check enforces a `noexec`
/// mount (that is decided in the `execve`/`open_exec` path), so a path this
/// accepts can still fail to launch.
#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    path.metadata()
        .is_ok_and(|metadata| metadata.permissions().mode() & 0o111 != 0)
}

/// Whether `path` is executable by this process.
///
/// Windows has no execute bit; a regular file is the signal, and the caller has
/// already established the file exists.
#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// Process launch configuration for a local evaluator.
#[derive(Clone)]
pub struct WorkerProcessConfig {
    program: OsString,
    args: Vec<OsString>,
    environment: BTreeMap<OsString, OsString>,
    current_dir: Option<PathBuf>,
    log_sink: Arc<dyn EvaluatorLogSink>,
}

impl WorkerProcessConfig {
    /// Build a launch configuration without invoking a shell.
    pub fn new(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            environment: BTreeMap::new(),
            current_dir: None,
            log_sink: Arc::new(StderrEvaluatorLogSink),
        }
    }

    /// Build the standard `python -u -m aiperf.rust_shims.accuracy_worker` command.
    ///
    /// The interpreter comes from [`resolve_accuracy_python`] with the
    /// documented `python`-on-`PATH` fallback.
    ///
    /// Test-only. The production launch goes through
    /// [`WorkerProcessConfig::python_module_for`] with the interpreter the
    /// protocol-v2 accuracy policy declares, so this convenience constructor is
    /// not part of the crate's public surface.
    ///
    /// # Errors
    ///
    /// Returns the [`resolve_accuracy_python`] refusal when
    /// `AIPERF_ACCURACY_PYTHON` is set to an unusable value.
    #[cfg(test)]
    pub fn python_module() -> Result<Self, EvaluatorWorkerError> {
        Self::python_module_for(
            OsStr::new("aiperf.rust_shims.accuracy_worker"),
            OsStr::new(ACCURACY_PYTHON_DEFAULT),
        )
    }

    /// Build `python -u -m <module>` with the interpreter resolved from
    /// `AIPERF_ACCURACY_PYTHON`, falling back to `default`.
    ///
    /// `default` is the caller's own fallback interpreter: the accuracy
    /// evaluator worker passes the policy's declared interpreter, and the
    /// `grade/v1` grader pool passes its fixed sibling interpreter.
    ///
    /// # Errors
    ///
    /// Returns [`EvaluatorWorkerError::PythonProgram`] when
    /// `AIPERF_ACCURACY_PYTHON` is set to an unusable value.
    pub fn python_module_for(
        module: &OsStr,
        default: &OsStr,
    ) -> Result<Self, EvaluatorWorkerError> {
        let program = resolve_accuracy_python(default)
            .map_err(|error| EvaluatorWorkerError::PythonProgram(error.to_string()))?;
        Ok(Self::new(program)
            .arg("-u")
            .arg("-m")
            .arg(module.to_os_string()))
    }

    /// Append one literal argv element.
    pub fn arg(mut self, arg: impl Into<OsString>) -> Self {
        self.args.push(arg.into());
        self
    }

    /// Set one child environment entry.
    pub fn env(mut self, key: impl Into<OsString>, value: impl Into<OsString>) -> Self {
        self.environment.insert(key.into(), value.into());
        self
    }

    /// Set the child working directory.
    pub fn current_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.current_dir = Some(path.into());
        self
    }

    /// Inject worker-log handling.
    pub fn log_sink(mut self, sink: Arc<dyn EvaluatorLogSink>) -> Self {
        self.log_sink = sink;
        self
    }

    /// Executable path/name.
    pub fn program(&self) -> &OsStr {
        &self.program
    }

    /// Literal argument vector.
    pub fn args(&self) -> &[OsString] {
        &self.args
    }
}

impl fmt::Debug for WorkerProcessConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WorkerProcessConfig")
            .field("program", &self.program)
            .field("args", &self.args)
            .field(
                "environment_keys",
                &self.environment.keys().collect::<Vec<_>>(),
            )
            .field("current_dir", &self.current_dir)
            .finish_non_exhaustive()
    }
}

/// Native grading diagnostics retained outside the evaluator wire protocol.
#[derive(Debug)]
pub struct NativeGradeExport {
    /// Resolved oracle registry identifier, not a Rust alias or Python class.
    pub grader_name: &'static str,
    /// Results in the same order as the successfully graded batch.
    pub items: Vec<NativeGradeExportItem>,
}

/// One native result with its evaluator-owned problem and task identity.
#[derive(Debug)]
pub struct NativeGradeExportItem {
    /// Problem graded by this result; repeated requests may share this identity.
    pub problem_id: crate::accuracy::protocol::ProblemId,
    /// Task resolved from the frozen benchmark, not caller-supplied metadata.
    pub task: String,
    /// Original result, including grader-normalized gold.
    pub result: aiperf_core::model::metrics::accuracy::GradingResult,
    /// Per-item oracle grading wall time in milliseconds when the grading
    /// engine reports one (the `python` engine's grade/v1 wire); `None` under
    /// the native engine.
    pub grader_elapsed_ms: Option<f64>,
}

/// Evaluator control-plane seam used by the application layer.
#[async_trait(?Send)]
pub trait AccuracyEvaluator {
    /// Exact environment negotiated at startup.
    fn identity(&self) -> &EvaluatorIdentity;

    /// Load and freeze one benchmark.
    async fn load(
        &mut self,
        benchmark: &str,
        config: &EvaluatorLoadConfig,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError>;

    /// Load a benchmark with an optional evaluator-owned grader override.
    ///
    /// Implementations without this protocol capability retain a fail-closed
    /// default. The override never moves grading into Rust.
    async fn load_with_grader(
        &mut self,
        benchmark: &str,
        config: &EvaluatorLoadConfig,
        grader: Option<&str>,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
        if let Some(grader) = grader {
            return Err(EvaluatorWorkerError::Protocol(format!(
                "evaluator does not support grader override {grader:?}"
            )));
        }
        self.load(benchmark, config).await
    }

    /// Retrieve one ordered page of opaque problems.
    async fn next_problems(
        &mut self,
        offset: usize,
        limit: usize,
    ) -> Result<EvaluatorProblemPage, EvaluatorWorkerError>;

    /// Retrieve one private page for a portable prepared-input archive.
    async fn export_prepared_page(
        &mut self,
        _offset: usize,
        _limit: usize,
    ) -> Result<EvaluatorPreparedPage, EvaluatorWorkerError> {
        Err(EvaluatorWorkerError::Protocol(
            "evaluator cannot export source-independent grading truth".to_string(),
        ))
    }

    /// Restore private source-independent input into a fresh grader process.
    async fn import_prepared(
        &mut self,
        _archive: &EvaluatorPreparedArchive,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
        Err(EvaluatorWorkerError::Protocol(
            "evaluator cannot restore source-independent grading truth".to_string(),
        ))
    }

    /// Grade terminal Rust inference responses in one canonical batch.
    async fn grade_batch(
        &mut self,
        items: &[EvaluatorGradeItem],
    ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError>;

    /// Whether the selected evaluator can produce full native export results.
    /// This non-wire capability lets execution require UTC authority before traffic;
    /// strict-wire-only evaluators do not need that artifact projection.
    fn supports_native_grade_export(&self) -> bool {
        false
    }

    /// Transfer the last successful native batch once, before grading or reload.
    ///
    /// External evaluators do not expose gold through this non-wire seam. `None`
    /// means unavailable; consumers must not invent missing grading fields.
    fn take_native_grade_export(&mut self) -> Option<NativeGradeExport> {
        None
    }

    /// The grading engine and its recorded identity for the report's
    /// `grader_engine` block. The native evaluator
    /// populates it for both engines once loaded; the supervised Python
    /// evaluator returns `None` (it is not reachable for artifact production
    /// in the stock composition and carries its full worker identity instead).
    fn grader_engine_report(
        &self,
    ) -> Option<aiperf_core::model::report::report_output::GraderEngineReportInfo> {
        None
    }

    /// Ask the worker to shut down and wait for the child.
    async fn shutdown(&mut self) -> Result<(), EvaluatorWorkerError>;
}

/// Long-lived supervised Python evaluator process.
pub struct PythonEvaluator {
    session: Option<EvaluatorSession>,
    next_id: u64,
    identity: EvaluatorIdentity,
}

type PendingResponse = Result<WorkerResponse, EvaluatorWorkerError>;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportReady {
    ready: bool,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportProgress {
    imported: usize,
}

struct EvaluatorSession {
    stdin: Arc<AsyncMutex<BufWriter<ChildStdin>>>,
    child: Child,
    responses: Arc<SyncMutex<ResponseState>>,
    stderr_task: Option<JoinHandle<()>>,
    reader_task: Option<JoinHandle<()>>,
    #[cfg(unix)]
    process_group_id: i32,
}

#[derive(Default)]
struct ResponseState {
    pending: BTreeMap<u64, oneshot::Sender<PendingResponse>>,
    failure: Option<EvaluatorWorkerError>,
}

/// Whether a name carries deployment-injected credentials that must never cross
/// into a third-party evaluator, including the parent-to-child credential FD.
fn is_injected_credential_environment_key(key: &OsStr) -> bool {
    key.to_str().is_some_and(|name| {
        name.starts_with("AIPERF_INJECTED_") || name == "AIPERF_EXECUTION_CREDENTIALS_FD"
    })
}

/// Whether a parent-environment key is on the evaluator forwarding allowlist.
fn is_forwarded_environment_key(key: &OsStr) -> bool {
    if is_injected_credential_environment_key(key) {
        return false;
    }
    let Some(name) = key.to_str() else {
        return false;
    };
    FORWARDED_ENVIRONMENT_KEYS.contains(&name)
        || FORWARDED_ENVIRONMENT_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

/// Build the child environment as the curated parent allowlist plus explicit
/// caller entries.
///
/// The launching-process environment is filtered to interpreter/runtime
/// essentials and evaluator-owned namespaces; caller-provided entries are
/// layered last so explicit values win. Applied under `env_clear()`, this stops
/// the [`PythonEvaluator`] subprocess from inheriting the full parent
/// environment.
fn allowlisted_child_environment(
    explicit: &BTreeMap<OsString, OsString>,
) -> BTreeMap<OsString, OsString> {
    let mut environment: BTreeMap<OsString, OsString> = std::env::vars_os()
        .filter(|(key, _)| is_forwarded_environment_key(key))
        .collect();
    for (key, value) in explicit {
        if !is_injected_credential_environment_key(key) {
            environment.insert(key.clone(), value.clone());
        }
    }
    environment
}

#[cfg(unix)]
fn signal_evaluator_process_group(
    process_group_id: i32,
    signal: libc::c_int,
) -> Result<(), EvaluatorWorkerError> {
    let result = unsafe { libc::kill(-process_group_id, signal) };
    if result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
        Ok(())
    } else {
        Err(EvaluatorWorkerError::Process(format!(
            "cannot signal evaluator process group: {}",
            std::io::Error::last_os_error()
        )))
    }
}

#[cfg(unix)]
fn is_evaluator_process_group_alive(process_group_id: i32) -> Result<bool, EvaluatorWorkerError> {
    let result = unsafe { libc::kill(-process_group_id, 0) };
    if result == 0 {
        return Ok(true);
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::ESRCH) => Ok(false),
        Some(libc::EPERM) => Ok(true),
        _ => Err(EvaluatorWorkerError::Process(format!(
            "cannot inspect evaluator process group: {}",
            std::io::Error::last_os_error()
        ))),
    }
}

#[cfg(unix)]
fn remaining_evaluator_deadline(
    deadline: tokio::time::Instant,
    message: &str,
) -> Result<Duration, EvaluatorWorkerError> {
    deadline
        .checked_duration_since(tokio::time::Instant::now())
        .filter(|remaining| !remaining.is_zero())
        .ok_or_else(|| EvaluatorWorkerError::Process(message.to_owned()))
}

#[cfg(unix)]
async fn wait_for_evaluator_process_group_exit(
    process_group_id: i32,
    deadline: tokio::time::Instant,
) -> Result<(), EvaluatorWorkerError> {
    while is_evaluator_process_group_alive(process_group_id)? {
        let remaining = remaining_evaluator_deadline(
            deadline,
            "evaluator process-group reap deadline elapsed",
        )?;
        tokio::time::sleep(remaining.min(Duration::from_millis(10))).await;
    }
    Ok(())
}

fn fault_response_state(responses: &Arc<SyncMutex<ResponseState>>, error: EvaluatorWorkerError) {
    let drained = {
        let mut responses = responses.lock();
        responses.failure = Some(error.clone());
        std::mem::take(&mut responses.pending)
    };
    for sender in drained.into_values() {
        let _ = sender.send(Err(error.clone()));
    }
}

/// Read one newline-delimited response without retaining more than `maximum` bytes.
///
/// The bound includes the LF delimiter, preserving the response reader's
/// existing byte accounting. EOF after a partial frame still returns that frame
/// for decoding.
async fn read_protocol_frame(
    stdout: &mut (impl AsyncBufRead + Unpin),
    maximum: usize,
) -> Result<Option<String>, EvaluatorWorkerError> {
    let mut frame = Vec::new();
    loop {
        let buffer = stdout
            .fill_buf()
            .await
            .map_err(|error| EvaluatorWorkerError::Io(error.to_string()))?;
        if buffer.is_empty() {
            if frame.is_empty() {
                return Ok(None);
            }
            break;
        }
        let take = buffer
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(buffer.len(), |index| index + 1);
        if take > maximum.saturating_sub(frame.len()) {
            return Err(EvaluatorWorkerError::Protocol(format!(
                "evaluator response exceeded {maximum} bytes"
            )));
        }
        let has_newline = buffer[take - 1] == b'\n';
        frame.extend_from_slice(&buffer[..take]);
        stdout.consume(take);
        if has_newline {
            break;
        }
    }
    String::from_utf8(frame)
        .map(Some)
        .map_err(|_| EvaluatorWorkerError::Io("stream did not contain valid UTF-8".to_string()))
}

async fn run_response_reader(
    mut stdout: BufReader<ChildStdout>,
    responses: Arc<SyncMutex<ResponseState>>,
) {
    loop {
        let line = match read_protocol_frame(&mut stdout, MAX_PROTOCOL_LINE_BYTES).await {
            Ok(Some(line)) => line,
            Ok(None) => {
                fault_response_state(
                    &responses,
                    EvaluatorWorkerError::Crashed {
                        status: "worker exited before responding".to_string(),
                    },
                );
                break;
            }
            Err(error) => {
                fault_response_state(&responses, error);
                break;
            }
        };
        let response: WorkerResponse = match serde_json::from_str(&line) {
            Ok(response) => response,
            Err(error) => {
                fault_response_state(&responses, EvaluatorWorkerError::Json(error.to_string()));
                break;
            }
        };
        let Some(id) = response.id else {
            fault_response_state(
                &responses,
                EvaluatorWorkerError::Protocol("evaluator response omitted request id".to_string()),
            );
            break;
        };
        let sender = {
            let mut responses = responses.lock();
            responses.pending.remove(&id)
        };
        if let Some(sender) = sender {
            let _ = sender.send(Ok(response));
        } else {
            fault_response_state(
                &responses,
                EvaluatorWorkerError::Protocol(format!(
                    "evaluator response id {id} did not match a pending request"
                )),
            );
            break;
        }
    }
}

async fn run_stderr_reader(stderr: impl AsyncRead + Unpin, sink: Arc<dyn EvaluatorLogSink>) {
    let mut stderr = BufReader::new(stderr);
    let mut frame = Vec::with_capacity(MAX_STDERR_LINE_BYTES + 1);
    let mut is_discarding = false;
    loop {
        frame.clear();
        // Take bounds read_until's allocation even for a child that never emits LF.
        let read = (&mut stderr)
            .take((MAX_STDERR_LINE_BYTES + 1) as u64)
            .read_until(b'\n', &mut frame)
            .await;
        match read {
            Ok(0) => break,
            Ok(_) => {}
            Err(error) => {
                sink.log_line(&format!("failed to read evaluator stderr: {error}"));
                break;
            }
        }
        let has_newline = frame.last() == Some(&b'\n');
        if is_discarding {
            is_discarding = !has_newline;
            continue;
        }
        if frame.len() > MAX_STDERR_LINE_BYTES {
            is_discarding = !has_newline;
            frame.truncate(MAX_STDERR_LINE_BYTES);
            sink.log_line(&format!(
                "{} [evaluator stderr truncated after {MAX_STDERR_LINE_BYTES} bytes]",
                String::from_utf8_lossy(&frame)
            ));
            continue;
        }
        if has_newline {
            frame.pop();
            if frame.last() == Some(&b'\r') {
                frame.pop();
            }
        }
        sink.log_line(&String::from_utf8_lossy(&frame));
    }
}

impl PythonEvaluator {
    async fn dispatch_request<T: DeserializeOwned>(
        stdin: Arc<AsyncMutex<BufWriter<ChildStdin>>>,
        responses: Arc<SyncMutex<ResponseState>>,
        request: WorkerRequest<'_>,
    ) -> Result<T, EvaluatorWorkerError> {
        let expected_id = request.id();
        let encoded = serde_json::to_vec(&request)
            .map_err(|error| EvaluatorWorkerError::Json(error.to_string()))?;
        if encoded.len() > MAX_PROTOCOL_LINE_BYTES {
            return Err(EvaluatorWorkerError::Protocol(
                "evaluator request exceeds the bounded JSONL frame".to_string(),
            ));
        }
        let (sender, receiver) = oneshot::channel();
        {
            let mut responses = responses.lock();
            if let Some(error) = &responses.failure {
                return Err(error.clone());
            }
            match responses.pending.entry(expected_id) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(sender);
                }
                std::collections::btree_map::Entry::Occupied(_) => {
                    return Err(EvaluatorWorkerError::Protocol(format!(
                        "duplicate pending evaluator request id {expected_id}"
                    )));
                }
            }
        }

        let write_result = async {
            let mut stdin = stdin.lock().await;
            stdin.write_all(&encoded).await?;
            stdin.write_all(b"\n").await?;
            stdin.flush().await
        }
        .await;
        if let Err(error) = write_result {
            let mut responses = responses.lock();
            responses.pending.remove(&expected_id);
            return Err(EvaluatorWorkerError::io(error));
        }

        let response = match receiver.await {
            Ok(response) => response?,
            Err(_) => {
                return Err(EvaluatorWorkerError::Crashed {
                    status: "worker response channel closed".to_string(),
                });
            }
        };
        if !response.ok {
            let error = response.error.ok_or_else(|| {
                EvaluatorWorkerError::Protocol(
                    "failed evaluator response omitted error details".to_string(),
                )
            })?;
            return Err(EvaluatorWorkerError::Remote {
                kind: error.kind,
                message: error.message,
                retryable: error.retryable,
            });
        }
        let result = response.result.ok_or_else(|| {
            EvaluatorWorkerError::Protocol(
                "successful evaluator response omitted result".to_string(),
            )
        })?;
        serde_json::from_value(result)
            .map_err(|error| EvaluatorWorkerError::Json(error.to_string()))
    }

    async fn reap_session(
        mut session: EvaluatorSession,
        needs_successful_exit: bool,
    ) -> Result<(), EvaluatorWorkerError> {
        fault_response_state(
            &session.responses,
            EvaluatorWorkerError::Process("evaluator session terminated".to_string()),
        );
        {
            let mut stdin = session.stdin.lock().await;
            let _ = stdin.shutdown().await;
        }

        let status = {
            let child = &mut session.child;
            #[cfg(unix)]
            {
                let deadline = tokio::time::Instant::now()
                    .checked_add(PROCESS_GROUP_REAP_TIMEOUT)
                    .ok_or_else(|| {
                        EvaluatorWorkerError::Process(
                            "evaluator process-group reap deadline is invalid".to_string(),
                        )
                    })?;
                if !needs_successful_exit {
                    signal_evaluator_process_group(session.process_group_id, libc::SIGKILL)?;
                }
                let remaining =
                    remaining_evaluator_deadline(deadline, "evaluator reap deadline elapsed")?;
                let status = match tokio::time::timeout(remaining, child.wait()).await {
                    Ok(result) => result.map_err(EvaluatorWorkerError::io)?,
                    Err(_) => {
                        signal_evaluator_process_group(session.process_group_id, libc::SIGKILL)?;
                        let remaining = remaining_evaluator_deadline(
                            deadline,
                            "evaluator reap deadline elapsed",
                        )?;
                        tokio::time::timeout(remaining, child.wait())
                            .await
                            .map_err(|_| {
                                EvaluatorWorkerError::Process(
                                    "evaluator reap deadline elapsed".to_string(),
                                )
                            })?
                            .map_err(EvaluatorWorkerError::io)?
                    }
                };
                // The primary child exiting (even cleanly) says nothing about
                // its process-group descendants: a grandchild can double-fork,
                // detach from the reaped pid, and keep running in the same
                // group, so the group is always signalled again here.
                signal_evaluator_process_group(session.process_group_id, libc::SIGKILL)?;
                wait_for_evaluator_process_group_exit(session.process_group_id, deadline).await?;
                status
            }
            #[cfg(not(unix))]
            {
                if !needs_successful_exit
                    && child
                        .try_wait()
                        .map_err(EvaluatorWorkerError::io)?
                        .is_none()
                {
                    child.kill().await.map_err(EvaluatorWorkerError::io)?;
                }
                child.wait().await.map_err(EvaluatorWorkerError::io)?
            }
        };

        if let Some(task) = session.reader_task.take() {
            task.abort();
            let _ = task.await;
        }
        if let Some(task) = session.stderr_task.take() {
            task.abort();
            let _ = task.await;
        }

        if needs_successful_exit && !status.success() {
            return Err(EvaluatorWorkerError::Crashed {
                status: status.to_string(),
            });
        }
        Ok(())
    }

    async fn force_reap_session(&mut self) -> Result<(), EvaluatorWorkerError> {
        if let Some(session) = self.session.take() {
            Self::reap_session(session, false).await?;
        }
        Ok(())
    }

    fn needs_reap_after_request(error: &EvaluatorWorkerError) -> bool {
        !matches!(error, EvaluatorWorkerError::Remote { .. })
    }

    /// Spawn the worker, drain stderr, and negotiate protocol version 1.
    pub async fn spawn(config: WorkerProcessConfig) -> Result<Self, EvaluatorWorkerError> {
        let child_environment = allowlisted_child_environment(&config.environment);
        let mut command = Command::new(&config.program);
        command
            .args(&config.args)
            .env_clear()
            .envs(&child_environment)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        aiperf_core::fsio::process::start_new_session(command.as_std_mut());
        if let Some(current_dir) = &config.current_dir {
            command.current_dir(current_dir);
        }
        let mut child = command
            .spawn()
            .map_err(|error| EvaluatorWorkerError::Spawn {
                program: config.program.to_string_lossy().into_owned(),
                message: error.to_string(),
                from_override: aiperf_core::env::read_raw_os(ACCURACY_PYTHON_ENV).is_some(),
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or(EvaluatorWorkerError::MissingPipe("stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or(EvaluatorWorkerError::MissingPipe("stdout"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or(EvaluatorWorkerError::MissingPipe("stderr"))?;
        #[cfg(unix)]
        let process_group_id = i32::try_from(child.id().ok_or_else(|| {
            EvaluatorWorkerError::Process("evaluator child process id was unavailable".to_string())
        })?)
        .map_err(|_| {
            EvaluatorWorkerError::Process("evaluator child process id overflowed i32".to_string())
        })?;
        let sink = config.log_sink;
        let stderr_task = tokio::spawn(run_stderr_reader(stderr, sink));
        let responses = Arc::new(SyncMutex::new(ResponseState::default()));
        let reader_task = tokio::spawn(run_response_reader(
            BufReader::new(stdout),
            Arc::clone(&responses),
        ));
        let placeholder = EvaluatorIdentity {
            protocol: 0,
            worker_version: String::new(),
            python_version: String::new(),
            python_executable: String::new(),
            packages: BTreeMap::new(),
            worker_source_sha256: String::new(),
            dependency_lock_sha256: None,
            container_digest: None,
            capabilities: Vec::new(),
        };
        let mut worker = Self {
            session: Some(EvaluatorSession {
                stdin: Arc::new(AsyncMutex::new(BufWriter::new(stdin))),
                child,
                responses,
                stderr_task: Some(stderr_task),
                reader_task: Some(reader_task),
                #[cfg(unix)]
                process_group_id,
            }),
            next_id: 1,
            identity: placeholder,
        };
        let id = worker.take_id()?;
        let identity: EvaluatorIdentity = match worker
            .request(WorkerRequest::Hello {
                id,
                protocol: EVALUATOR_PROTOCOL_VERSION,
            })
            .await
        {
            Ok(identity) => identity,
            Err(error) => {
                let _ = worker.force_reap_session().await;
                return Err(error);
            }
        };
        if identity.protocol != EVALUATOR_PROTOCOL_VERSION {
            let error = EvaluatorWorkerError::Protocol(format!(
                "worker negotiated protocol {}, expected {}",
                identity.protocol, EVALUATOR_PROTOCOL_VERSION
            ));
            let _ = worker.force_reap_session().await;
            return Err(error);
        }
        if let Err(error) = validate_identity(&identity) {
            let _ = worker.force_reap_session().await;
            return Err(error);
        }
        worker.identity = identity;
        Ok(worker)
    }

    fn take_id(&mut self) -> Result<u64, EvaluatorWorkerError> {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| EvaluatorWorkerError::Protocol("request id overflow".to_string()))?;
        Ok(id)
    }

    async fn request<T: DeserializeOwned>(
        &mut self,
        request: WorkerRequest<'_>,
    ) -> Result<T, EvaluatorWorkerError> {
        let session = self.session.as_ref().ok_or_else(|| {
            EvaluatorWorkerError::Protocol("evaluator request attempted after shutdown".to_string())
        })?;
        let result = Self::dispatch_request(
            Arc::clone(&session.stdin),
            Arc::clone(&session.responses),
            request,
        )
        .await;
        if let Err(error) = &result
            && Self::needs_reap_after_request(error)
        {
            let _ = self.force_reap_session().await;
        }
        result
    }
}

impl Drop for PythonEvaluator {
    fn drop(&mut self) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if let Some(task) = &session.reader_task {
            task.abort();
        }
        if let Some(task) = &session.stderr_task {
            task.abort();
        }
        #[cfg(unix)]
        let _ = signal_evaluator_process_group(session.process_group_id, libc::SIGKILL);
    }
}

fn validate_identity(identity: &EvaluatorIdentity) -> Result<(), EvaluatorWorkerError> {
    for (field, value) in [
        ("worker_version", identity.worker_version.as_str()),
        ("python_version", identity.python_version.as_str()),
        ("python_executable", identity.python_executable.as_str()),
        (
            "worker_source_sha256",
            identity.worker_source_sha256.as_str(),
        ),
    ] {
        if value.trim().is_empty() {
            return Err(EvaluatorWorkerError::Protocol(format!(
                "evaluator identity field {field} was empty"
            )));
        }
    }
    if identity.packages.is_empty() {
        return Err(EvaluatorWorkerError::Protocol(
            "evaluator identity reported no package versions".to_string(),
        ));
    }
    if !is_sha256(&identity.worker_source_sha256) {
        return Err(EvaluatorWorkerError::Protocol(
            "evaluator worker_source_sha256 was not a 64-digit lowercase hex digest".to_string(),
        ));
    }
    if let Some(lock) = &identity.dependency_lock_sha256
        && !is_sha256(lock)
    {
        return Err(EvaluatorWorkerError::Protocol(
            "evaluator dependency_lock_sha256 was not a 64-digit lowercase hex digest".to_string(),
        ));
    }
    if let Some(container) = &identity.container_digest
        && !container.strip_prefix("sha256:").is_some_and(is_sha256)
    {
        return Err(EvaluatorWorkerError::Protocol(
            "evaluator container_digest was not a sha256 OCI digest".to_string(),
        ));
    }
    if identity.dependency_lock_sha256.is_none() && identity.container_digest.is_none() {
        return Err(EvaluatorWorkerError::Protocol(
            "evaluator identity must report a dependency lock or container digest".to_string(),
        ));
    }
    let capabilities = identity
        .capabilities
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if capabilities.len() != identity.capabilities.len() {
        return Err(EvaluatorWorkerError::Protocol(
            "evaluator identity contained duplicate capabilities".to_string(),
        ));
    }
    let missing = REQUIRED_CAPABILITIES
        .iter()
        .copied()
        .filter(|required| !capabilities.contains(required))
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(EvaluatorWorkerError::Protocol(format!(
            "evaluator identity omitted required capabilities: {}",
            missing.join(", ")
        )));
    }
    Ok(())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[async_trait(?Send)]
impl AccuracyEvaluator for PythonEvaluator {
    fn identity(&self) -> &EvaluatorIdentity {
        &self.identity
    }

    async fn load(
        &mut self,
        benchmark: &str,
        config: &EvaluatorLoadConfig,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
        self.load_with_grader(benchmark, config, None).await
    }

    async fn load_with_grader(
        &mut self,
        benchmark: &str,
        config: &EvaluatorLoadConfig,
        grader: Option<&str>,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
        if grader.is_some()
            && !self
                .identity
                .capabilities
                .iter()
                .any(|capability| capability == GRADER_OVERRIDE_CAPABILITY)
        {
            return Err(EvaluatorWorkerError::Protocol(
                "evaluator worker does not report grader_override".to_string(),
            ));
        }
        let id = self.take_id()?;
        self.request(WorkerRequest::Load {
            id,
            benchmark,
            config,
            grader,
        })
        .await
    }

    async fn next_problems(
        &mut self,
        offset: usize,
        limit: usize,
    ) -> Result<EvaluatorProblemPage, EvaluatorWorkerError> {
        if limit == 0 {
            return Err(EvaluatorWorkerError::Protocol(
                "next_problems limit must be positive".to_string(),
            ));
        }
        let id = self.take_id()?;
        self.request(WorkerRequest::NextProblems { id, offset, limit })
            .await
    }

    async fn export_prepared_page(
        &mut self,
        offset: usize,
        limit: usize,
    ) -> Result<EvaluatorPreparedPage, EvaluatorWorkerError> {
        if !self
            .identity
            .capabilities
            .iter()
            .any(|name| name == "export_prepared")
        {
            return Err(EvaluatorWorkerError::Protocol(
                "evaluator cannot export prepared grading truth".to_string(),
            ));
        }
        if !(1..=64).contains(&limit) {
            return Err(EvaluatorWorkerError::Protocol(
                "private evaluator page limit must be in 1..=64".to_string(),
            ));
        }
        let id = self.take_id()?;
        self.request(WorkerRequest::ExportPrepared { id, offset, limit })
            .await
    }

    async fn import_prepared(
        &mut self,
        archive: &EvaluatorPreparedArchive,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
        for capability in [
            "import_prepared_begin",
            "import_prepared_page",
            "import_prepared_finish",
        ] {
            if !self
                .identity
                .capabilities
                .iter()
                .any(|name| name == capability)
            {
                return Err(EvaluatorWorkerError::Protocol(format!(
                    "evaluator does not report {capability}"
                )));
            }
        }
        let producer = &archive.identity;
        if self.identity.worker_version != producer.worker_version
            || self.identity.worker_source_sha256 != producer.worker_source_sha256
            || self.identity.dependency_lock_sha256 != producer.dependency_lock_sha256
            || self.identity.container_digest != producer.container_digest
            || self.identity.packages != producer.packages
        {
            return Err(EvaluatorWorkerError::Protocol(
                "restored accuracy grader environment differs from archive producer".to_string(),
            ));
        }
        if archive.items.is_empty() || archive.items.len() != archive.loaded.problem_count {
            return Err(EvaluatorWorkerError::Protocol(
                "prepared evaluator problem count is inconsistent".to_string(),
            ));
        }
        let id = self.take_id()?;
        let ready: ImportReady = self
            .request(WorkerRequest::ImportPreparedBegin {
                id,
                benchmark: &archive.loaded.benchmark,
                dataset: &archive.loaded.dataset,
                problem_count: archive.items.len(),
                grader_override: archive.grader_override.as_deref(),
                config: &archive.config,
            })
            .await?;
        if !ready.ready {
            return Err(EvaluatorWorkerError::Protocol(
                "evaluator declined prepared import".to_string(),
            ));
        }
        let mut imported = 0;
        for page in archive.items.chunks(16) {
            let id = self.take_id()?;
            let result: ImportProgress = self
                .request(WorkerRequest::ImportPreparedPage { id, items: page })
                .await?;
            imported += page.len();
            if result.imported != imported {
                return Err(EvaluatorWorkerError::Protocol(
                    "evaluator imported a different number of prepared problems".to_string(),
                ));
            }
        }
        let id = self.take_id()?;
        let loaded: EvaluatorLoadResult = self
            .request(WorkerRequest::ImportPreparedFinish { id })
            .await?;
        if loaded != archive.loaded {
            return Err(EvaluatorWorkerError::Protocol(
                "restored evaluator identity differs from archive load receipt".to_string(),
            ));
        }
        Ok(loaded)
    }

    async fn grade_batch(
        &mut self,
        items: &[EvaluatorGradeItem],
    ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError> {
        if items.is_empty() {
            return Err(EvaluatorWorkerError::Protocol(
                "grade_batch requires at least one item".to_string(),
            ));
        }
        let id = self.take_id()?;
        self.request(WorkerRequest::GradeBatch { id, items }).await
    }

    async fn shutdown(&mut self) -> Result<(), EvaluatorWorkerError> {
        if self.session.is_none() {
            return Ok(());
        }
        let id = self.take_id()?;
        let result: ShutdownResult = match self.request(WorkerRequest::Shutdown { id }).await {
            Ok(result) => result,
            Err(error) => {
                let _ = self.force_reap_session().await;
                return Err(error);
            }
        };
        if !result.shutdown {
            let error =
                EvaluatorWorkerError::Protocol("worker did not acknowledge shutdown".to_string());
            let _ = self.force_reap_session().await;
            return Err(error);
        }
        if let Some(session) = self.session.take() {
            Self::reap_session(session, true).await?;
        }
        Ok(())
    }
}

/// Supervision, protocol, or remote evaluator failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvaluatorWorkerError {
    /// Child process could not start.
    Spawn {
        /// Executable that failed.
        program: String,
        /// OS diagnostic.
        message: String,
        /// Whether `AIPERF_ACCURACY_PYTHON` selected this interpreter, so the
        /// remedy names the setting that actually needs correcting.
        from_override: bool,
    },
    /// Required child stdio pipe was unavailable.
    MissingPipe(&'static str),
    /// The configured `AIPERF_ACCURACY_PYTHON` interpreter is unusable.
    PythonProgram(String),
    /// Stdio or process-wait failure.
    Io(String),
    /// JSON serialization/deserialization failure.
    Json(String),
    /// JSONL protocol invariant failure.
    Protocol(String),
    /// Session setup or teardown failure outside the JSONL protocol.
    Process(String),
    /// Structured worker operation error. This is infrastructure failure, not an incorrect answer.
    Remote {
        /// Python exception type.
        kind: String,
        /// Python diagnostic.
        message: String,
        /// Whether the worker declared the operation retryable.
        retryable: bool,
    },
    /// Worker exited before or during an operation.
    Crashed {
        /// Child exit status.
        status: String,
    },
}

impl EvaluatorWorkerError {
    fn io(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

impl Display for EvaluatorWorkerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn {
                program,
                message,
                from_override,
            } => {
                write!(
                    formatter,
                    "failed to spawn evaluator {program:?}: {message}."
                )?;
                if *from_override {
                    write!(
                        formatter,
                        " {ACCURACY_PYTHON_ENV} selected this interpreter; point it at one that \
                         has the accuracy extra installed."
                    )
                } else {
                    write!(
                        formatter,
                        " Set {ACCURACY_PYTHON_ENV} to an interpreter that has the accuracy extra \
                         installed."
                    )
                }
            }
            Self::MissingPipe(pipe) => write!(formatter, "evaluator child had no {pipe} pipe"),
            Self::PythonProgram(message) => formatter.write_str(message),
            Self::Io(message) => write!(formatter, "evaluator I/O failed: {message}"),
            Self::Json(message) => write!(formatter, "evaluator JSON failed: {message}"),
            Self::Protocol(message) => write!(formatter, "evaluator protocol failed: {message}"),
            Self::Process(message) => write!(formatter, "evaluator process failed: {message}"),
            Self::Remote {
                kind,
                message,
                retryable,
            } => write!(
                formatter,
                "evaluator operation failed ({kind}, retryable={retryable}): {message}"
            ),
            Self::Crashed { status } => {
                write!(formatter, "evaluator worker exited unexpectedly: {status}")
            }
        }
    }
}

impl std::error::Error for EvaluatorWorkerError {}

/// Borrowed access to the production request dispatcher for concurrent wire probes.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub struct GradeDispatcherProbe<'a> {
    stdin: &'a Arc<AsyncMutex<BufWriter<ChildStdin>>>,
    responses: &'a Arc<SyncMutex<ResponseState>>,
}

#[cfg(feature = "test-util")]
impl GradeDispatcherProbe<'_> {
    /// Dispatch one grade request through the production correlation boundary.
    pub async fn dispatch_grade(
        &self,
        id: u64,
        items: &[EvaluatorGradeItem],
    ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError> {
        PythonEvaluator::dispatch_request(
            Arc::clone(self.stdin),
            Arc::clone(self.responses),
            WorkerRequest::GradeBatch { id, items },
        )
        .await
    }
}

#[cfg(feature = "test-util")]
impl PythonEvaluator {
    /// The production protocol frame bound, including an LF delimiter.
    #[doc(hidden)]
    pub const PROBE_MAX_PROTOCOL_LINE_BYTES: usize = MAX_PROTOCOL_LINE_BYTES;

    /// The production stderr line bound.
    #[doc(hidden)]
    pub const PROBE_MAX_STDERR_LINE_BYTES: usize = MAX_STDERR_LINE_BYTES;

    /// Take the actual stderr relay task for completion observation.
    #[doc(hidden)]
    pub fn probe_take_stderr_task(&mut self) -> Option<JoinHandle<()>> {
        self.session
            .as_mut()
            .and_then(|session| session.stderr_task.take())
    }

    /// Inspect the next production request identity without changing it.
    #[doc(hidden)]
    pub const fn probe_next_request_id(&self) -> u64 {
        self.next_id
    }

    /// Allocate an identity through the production counter.
    #[doc(hidden)]
    pub fn probe_take_request_id(&mut self) -> Result<u64, EvaluatorWorkerError> {
        self.take_id()
    }

    /// Borrow the actual live stdin and response-correlation state.
    #[doc(hidden)]
    pub fn probe_grade_dispatcher(&self) -> Option<GradeDispatcherProbe<'_>> {
        self.session.as_ref().map(|session| GradeDispatcherProbe {
            stdin: &session.stdin,
            responses: &session.responses,
        })
    }

    /// Observe whether the production session is still owned.
    #[doc(hidden)]
    pub const fn probe_has_session(&self) -> bool {
        self.session.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluator_environment_excludes_injected_credentials() {
        for name in [
            "AIPERF_INJECTED_API_KEY",
            "AIPERF_INJECTED_HEADERS",
            "AIPERF_INJECTED_ENDPOINT_URLS",
            "AIPERF_INJECTED_DATASET_URLS",
            "AIPERF_EXECUTION_CREDENTIALS_FD",
        ] {
            assert!(
                !is_forwarded_environment_key(OsStr::new(name)),
                "{name} must never cross the third-party evaluator boundary"
            );
        }
        assert!(is_forwarded_environment_key(OsStr::new(
            "AIPERF_ACCURACY_PYTHON"
        )));
        assert!(is_forwarded_environment_key(OsStr::new("HF_HOME")));

        let explicit = BTreeMap::from([
            (
                OsString::from("AIPERF_INJECTED_API_KEY"),
                OsString::from("must-not-cross"),
            ),
            (
                OsString::from("AIPERF_EXECUTION_CREDENTIALS_FD"),
                OsString::from("17"),
            ),
            (
                OsString::from("AIPERF_ACCURACY_PYTHON"),
                OsString::from("python"),
            ),
        ]);
        let environment = allowlisted_child_environment(&explicit);
        assert!(!environment.contains_key(OsStr::new("AIPERF_INJECTED_API_KEY")));
        assert!(!environment.contains_key(OsStr::new("AIPERF_EXECUTION_CREDENTIALS_FD")));
        assert_eq!(
            environment.get(OsStr::new("AIPERF_ACCURACY_PYTHON")),
            Some(&OsString::from("python"))
        );
    }

    #[derive(Default)]
    struct RecordingLogSink(SyncMutex<Vec<String>>);

    impl EvaluatorLogSink for RecordingLogSink {
        fn log_line(&self, line: &str) {
            self.0.lock().push(line.to_owned());
        }
    }

    async fn stderr_lines(bytes: &[u8]) -> Vec<String> {
        let sink = Arc::new(RecordingLogSink::default());
        run_stderr_reader(bytes, sink.clone()).await;
        sink.0.lock().clone()
    }

    #[tokio::test]
    async fn stderr_replaces_invalid_utf8_and_preserves_later_lines() {
        assert_eq!(
            stderr_lines(b"before\n\xff\n\r\nafter\r\n\nlast").await,
            ["before", "\u{fffd}", "", "after", "", "last"]
        );
    }

    #[tokio::test]
    async fn stderr_preserves_codepoint_split_across_writes() {
        // A one-byte pipe ensures the reader consumes the first part before
        // the writer can complete the second write of the three-byte codepoint.
        let (mut writer, reader) = tokio::io::duplex(1);
        let sink = Arc::new(RecordingLogSink::default());
        let ((), ()) = tokio::join!(
            async {
                writer.write_all(b"\xe2").await.unwrap();
                writer.write_all(b"\x82\xac\r\nafter\n").await.unwrap();
                writer.shutdown().await.unwrap();
            },
            run_stderr_reader(reader, sink.clone()),
        );
        assert_eq!(*sink.0.lock(), ["€", "after"]);
    }

    #[tokio::test]
    async fn stderr_truncates_oversized_lines_and_drains_to_next_line() {
        let mut bytes = vec![b'x'; MAX_STDERR_LINE_BYTES - 1];
        bytes.push(b'\n');
        bytes.extend(std::iter::repeat_n(b'y', MAX_STDERR_LINE_BYTES * 3));
        bytes.extend_from_slice(b"\r\nafter\n");
        let lines = stderr_lines(&bytes).await;
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "x".repeat(MAX_STDERR_LINE_BYTES - 1));
        assert_eq!(
            lines[1],
            format!(
                "{} [evaluator stderr truncated after {MAX_STDERR_LINE_BYTES} bytes]",
                "y".repeat(MAX_STDERR_LINE_BYTES)
            )
        );
        assert_eq!(lines[2], "after");

        // The delimiter itself can be the byte that crosses the bound.
        let mut bytes = vec![b'z'; MAX_STDERR_LINE_BYTES];
        bytes.extend_from_slice(b"\nafter\n");
        let lines = stderr_lines(&bytes).await;
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("truncated"));
        assert_eq!(lines[1], "after");
    }

    #[tokio::test]
    async fn stderr_delivers_unterminated_eof_and_preserves_bare_cr() {
        assert_eq!(stderr_lines(b"line\nlast\r").await, ["line", "last\r"]);
        assert_eq!(stderr_lines(b"\xe2\x82").await, ["\u{fffd}"]);
        assert!(stderr_lines(b"").await.is_empty());
        let bytes = vec![b'x'; MAX_STDERR_LINE_BYTES * 2];
        let lines = stderr_lines(&bytes).await;
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("truncated"));
    }

    struct BrokenPipeReader {
        polls: usize,
    }

    impl AsyncRead for BrokenPipeReader {
        fn poll_read(
            mut self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
            _: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            self.polls += 1;
            assert_eq!(self.polls, 1, "terminal read errors must not be retried");
            std::task::Poll::Ready(Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "child exited",
            )))
        }
    }

    #[tokio::test]
    async fn stderr_broken_pipe_terminates_without_spinning() {
        // OS stderr reads normally report EOF on child exit; inject the
        // terminal BrokenPipe condition portably rather than relying on an OS.
        let mut reader = BrokenPipeReader { polls: 0 };
        let sink = Arc::new(RecordingLogSink::default());
        run_stderr_reader(&mut reader, sink.clone()).await;
        assert_eq!(reader.polls, 1);
        assert_eq!(
            *sink.0.lock(),
            ["failed to read evaluator stderr: child exited"]
        );
    }
}

#[cfg(test)]
mod accuracy_python_env_tests {
    use super::*;

    /// Owns the variable for the duration of one test and restores it.
    struct EnvGuard(Option<OsString>);

    impl EnvGuard {
        fn set(value: &str) -> Self {
            let previous = aiperf_core::env::read_raw_os(ACCURACY_PYTHON_ENV);
            // SAFETY: every test that touches the variable holds the crate-wide
            // ACCURACY_PYTHON_TEST_GUARD, and EnvGuard restores the prior value.
            unsafe { std::env::set_var(ACCURACY_PYTHON_ENV, value) };
            Self(previous)
        }

        fn unset() -> Self {
            let previous = aiperf_core::env::read_raw_os(ACCURACY_PYTHON_ENV);
            // SAFETY: see `set`.
            unsafe { std::env::remove_var(ACCURACY_PYTHON_ENV) };
            Self(previous)
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match self.0.take() {
                // SAFETY: see `set`.
                Some(previous) => unsafe { std::env::set_var(ACCURACY_PYTHON_ENV, previous) },
                // SAFETY: see `set`.
                None => unsafe { std::env::remove_var(ACCURACY_PYTHON_ENV) },
            }
        }
    }

    /// The crate-wide guard shared with `grader_process`'s pool-discovery tests.
    fn guard() -> std::sync::MutexGuard<'static, ()> {
        crate::accuracy::ACCURACY_PYTHON_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Write an executable stand-in interpreter and return its path.
    fn fake_interpreter(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, b"#!/bin/sh\nexit 0\n").expect("write fake interpreter");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mut permissions = std::fs::metadata(&path).expect("metadata").permissions();
            permissions.set_mode(0o755);
            std::fs::set_permissions(&path, permissions).expect("chmod");
        }
        path
    }

    #[test]
    fn unset_falls_back_to_python() {
        let _guard = guard();
        let _env = EnvGuard::unset();
        let config = WorkerProcessConfig::python_module().expect("unset must resolve");
        assert_eq!(config.program, OsString::from("python"));
        assert_eq!(
            config.args,
            vec![
                OsString::from("-u"),
                OsString::from("-m"),
                OsString::from("aiperf.rust_shims.accuracy_worker"),
            ]
        );
    }

    #[test]
    fn set_value_overrides_the_interpreter() {
        let _guard = guard();
        let dir = tempfile::tempdir().expect("tempdir");
        let interpreter = fake_interpreter(dir.path(), "venv-python");
        let _env = EnvGuard::set(&interpreter.to_string_lossy());
        let config = WorkerProcessConfig::python_module().expect("a real file must resolve");
        assert_eq!(config.program, interpreter.into_os_string());
    }

    #[test]
    fn empty_value_is_refused_by_name() {
        let _guard = guard();
        let _env = EnvGuard::set("");
        let error = WorkerProcessConfig::python_module().expect_err("empty must be refused");
        assert!(matches!(error, EvaluatorWorkerError::PythonProgram(_)));
        assert!(
            error
                .to_string()
                .contains("AIPERF_ACCURACY_PYTHON must not be empty"),
            "{error}"
        );
    }

    #[test]
    fn a_missing_path_is_refused_by_name_without_falling_back() {
        let _guard = guard();
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("no-such-interpreter");
        let _env = EnvGuard::set(&missing.to_string_lossy());
        let error =
            WorkerProcessConfig::python_module().expect_err("a missing path must be refused");
        assert!(matches!(error, EvaluatorWorkerError::PythonProgram(_)));
        let message = error.to_string();
        assert!(message.contains("AIPERF_ACCURACY_PYTHON"), "{message}");
        assert!(message.contains("is not an existing file"), "{message}");
        assert!(
            message.contains("refusing to silently fall back"),
            "{message}"
        );
    }

    #[test]
    fn a_bare_name_absent_from_path_is_refused_by_name() {
        let _guard = guard();
        let _env = EnvGuard::set("aiperf-no-such-interpreter-9d1f");
        let error =
            WorkerProcessConfig::python_module().expect_err("an absent name must be refused");
        assert!(matches!(error, EvaluatorWorkerError::PythonProgram(_)));
        let message = error.to_string();
        assert!(message.contains("AIPERF_ACCURACY_PYTHON"), "{message}");
        assert!(message.contains("is not a program on PATH"), "{message}");
        assert!(
            message.contains("refusing to silently fall back"),
            "{message}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_non_executable_path_is_refused_by_name() {
        let _guard = guard();
        let dir = tempfile::tempdir().expect("tempdir");
        let plain = dir.path().join("not-executable");
        std::fs::write(&plain, b"data\n").expect("write");
        let _env = EnvGuard::set(&plain.to_string_lossy());
        let error = WorkerProcessConfig::python_module().expect_err("a data file must be refused");
        assert!(matches!(error, EvaluatorWorkerError::PythonProgram(_)));
        let message = error.to_string();
        assert!(message.contains("AIPERF_ACCURACY_PYTHON"), "{message}");
        // Distinct from the missing-path refusal: the file exists.
        assert!(message.contains("is not executable"), "{message}");
        assert!(!message.contains("is not an existing file"), "{message}");
    }

    #[cfg(unix)]
    #[test]
    fn a_bare_name_resolves_through_path() {
        let _guard = guard();
        // `sh` is the one program every unix `PATH` carries, so this proves the
        // lookup without mutating the process-wide `PATH` that sibling tests
        // spawn through.
        let _env = EnvGuard::set("sh");
        let resolved = resolve_accuracy_python(OsStr::new("python")).expect("`sh` must resolve");
        assert!(resolved.is_absolute(), "{resolved:?}");
        assert_eq!(resolved.file_name(), Some(OsStr::new("sh")));
    }

    #[test]
    fn a_relative_path_entry_resolves_against_the_working_directory() {
        // The end-to-end form would have to mutate the process-wide `PATH` that
        // sibling tests spawn through, so the join is proven directly. The
        // grader pool launches with `current_dir` set to a private workdir, so
        // a bare-name override found through a relative `PATH` entry must not
        // stay relative or the pool would refuse it while the worker launched.
        assert_eq!(
            resolve_against_cwd(PathBuf::from("bin/python"), Some(Path::new("/work"))),
            PathBuf::from("/work/bin/python")
        );
        assert_eq!(
            resolve_against_cwd(PathBuf::from("/usr/bin/python"), Some(Path::new("/work"))),
            PathBuf::from("/usr/bin/python")
        );
        assert_eq!(
            resolve_against_cwd(PathBuf::from("bin/python"), None),
            PathBuf::from("bin/python")
        );
    }

    #[test]
    fn the_default_is_used_verbatim_when_unset() {
        let _guard = guard();
        let _env = EnvGuard::unset();
        let resolved = resolve_accuracy_python(OsStr::new("/sibling/python"))
            .expect("an unset variable must not validate the default");
        assert_eq!(resolved, PathBuf::from("/sibling/python"));
    }

    #[test]
    fn the_spawn_remedy_names_the_setting_that_actually_needs_correcting() {
        let unset = EvaluatorWorkerError::Spawn {
            program: "python".to_string(),
            message: "No such file or directory".to_string(),
            from_override: false,
        };
        assert!(
            unset.to_string().contains("Set AIPERF_ACCURACY_PYTHON"),
            "{unset}"
        );

        let overridden = EvaluatorWorkerError::Spawn {
            program: "/venv/bin/python".to_string(),
            message: "No such file or directory".to_string(),
            from_override: true,
        };
        let message = overridden.to_string();
        assert!(
            message.contains("AIPERF_ACCURACY_PYTHON selected this interpreter"),
            "{message}"
        );
        assert!(!message.contains("Set AIPERF_ACCURACY_PYTHON"), "{message}");
    }
}
