// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Process-only delegation for allowlisted Python-owned utilities.
//!
//! The public `aiperf` command is native. The small Python utility allowlist
//! (`analyze`, `plot`) executes dedicated isolated modules through external
//! Python processes, routed from `dispatch::run`, under the same lifecycle
//! guard so a cancellation or parent death never leaves an orphaned process.

use anyhow::Context;
use std::path::{Path, PathBuf};
use std::process::Command;

use aiperf_core::fsio::process::set_parent_death_signal;
use aiperf_core::host_probe::process::unblock_signals_in_child;

/// Name of the environment variable overriding the `aiperf-engine` binary a
/// delegated Python process re-execs for `--execute-v2`/`--worker-group`.
///
/// @env type: path
/// @env default: null
/// @env description: Overrides the aiperf-engine binary a delegated Python utility process re-execs for --execute-v2/--worker-group. Only checked for presence: when already set in the parent's environment, the delegating process leaves it untouched (a caller-exported override keeps the last word); when unset, it is set to the delegating binary's own current_exe() before spawning the child. Non-Unicode values pass through unchanged (read_raw_os, matching std::env::var_os).
const AIPERF_EXEC_BIN_ENV: &str = "AIPERF_EXEC_BIN";

/// Name of the environment variable selecting the Python interpreter used for
/// allowlisted Python utility subprocesses (`analyze`, `plot`).
///
/// @env type: path
/// @env default: null
/// @env description: Overrides the Python interpreter spawned for allowlisted Python utility subprocesses (analyze, plot). When unset, searches beside the canonical executable target first, then the exposed executable (also the parent of Scripts on Windows), then absolute PATH directories, for python3 or python (python.exe on Windows). Empty and relative PATH entries are skipped. An explicitly set but empty value is rejected. Non-Unicode values pass through unchanged (read_raw_os, matching std::env::var_os).
const AIPERF_PYTHON_ENV: &str = "AIPERF_PYTHON";
#[cfg(windows)]
const PYTHON_EXECUTABLES: &[&str] = &["python.exe"];
#[cfg(not(windows))]
const PYTHON_EXECUTABLES: &[&str] = &["python3", "python"];

const PYTHON_INSTALL_GUIDANCE: &str = r#"Install the `aiperf` package built from the `rust/` directory into the same Python environment (use its `plot` extra for plotting, e.g. `python -m pip install "/path/to/aiperf/rust[plot]"` from a source checkout), or set $AIPERF_PYTHON to an interpreter with that installation. Do not install the Python aiperf package from PyPI."#;

/// Spawn the configured Python interpreter for an allowlisted utility command.
///
/// Selects `$AIPERF_PYTHON`, an executable-adjacent interpreter, then PATH.
pub fn exec_python_utility(command: &str, args: &[String]) -> anyhow::Result<i32> {
    let module = match command {
        "analyze" => "aiperf.analyze",
        "plot" => "aiperf.plot",
        _ => anyhow::bail!("unsupported Python utility `{command}`"),
    };
    match python_executable()
        .and_then(|python| preflight_python_module(&python, command, module).map(|()| python))
    {
        Ok(python) => {
            let code = exec_python_module_with_lifecycle(&python, module, args, true)?;
            if command == "plot" && code == 1 {
                eprintln!("If plotting dependencies are missing: {PYTHON_INSTALL_GUIDANCE}");
            }
            Ok(code)
        }
        // A help request must never require the optional Python package:
        // `-h`/`--help` is a documented exit-0 success on stdout
        // (`docs/rust/reference/cli-exit-codes.md:13`), while the preflight turns a
        // missing package into an install error. Every other argv keeps that
        // actionable failure.
        Err(unavailable) if crate::common::clap_output::wants_help_anywhere(args) => {
            print_utility_help(command, &unavailable)?;
            Ok(0)
        }
        Err(unavailable) => Err(unavailable),
    }
}

/// Print the native summary for a delegated utility whose Python
/// implementation is unavailable.
///
/// The summary names what the command does and why its own option list is not
/// shown here, and keeps the preflight's remedy — the package is an optional
/// install, so a user asking for help on a machine without it gets help rather
/// than an error.
fn print_utility_help(command: &str, unavailable: &anyhow::Error) -> anyhow::Result<()> {
    let about = match command {
        "analyze" => {
            "Post-run analysis of completed AIPerf artifacts: per-session timelines, \
             concurrency curves, and other derived views over the `profile_export.jsonl` \
             that `aiperf profile` writes."
        }
        _ => "Plot exported benchmark records.",
    };
    aiperf_core::terminal::output::emit(&format!(
        "AIPerf {command} — Python utility\n\n\
         Usage: aiperf {command} [ARGS...]\n\n\
         {about}\n\n\
         This command is implemented by the `aiperf` Python package and runs through a \
         separate interpreter, which renders its own command list and options. That \
         implementation is not available here:\n\n\
         {unavailable:#}\n\n\
         Install it, then re-run `aiperf {command} --help` for the full surface.\n"
    ))?;
    Ok(())
}

/// Verify the selected interpreter can run `python -I -m <module>` before
/// spawning the real delegation, so a missing or version-skewed `aiperf`
/// Python package fails with an actionable message instead of the
/// interpreter's raw "Error while finding module specification".
///
/// Two probes cover both failure shapes seen in the wild:
/// 1. `aiperf` not importable at all (no package in this interpreter).
/// 2. `aiperf` importable but `<module>.__main__` missing (older aiperf
///    whose plot/analyze packages were not runnable modules).
fn preflight_python_module(python: &Path, subcommand: &str, module: &str) -> anyhow::Result<()> {
    if !run_preflight_probe(python, PROBE_PACKAGE_PRESENT, PREFLIGHT_PROBE_TIMEOUT)? {
        anyhow::bail!(
            "`{}` does not have the `aiperf` Python package installed, which \
             `aiperf {subcommand}` requires. {PYTHON_INSTALL_GUIDANCE}",
            python.display(),
        );
    }
    if !run_preflight_probe(python, &probe_entry_point(module), PREFLIGHT_PROBE_TIMEOUT)? {
        anyhow::bail!(
            "`{}` has an `aiperf` Python package too old to run `{module}` as a \
             module (`{module}.__main__` is missing). {PYTHON_INSTALL_GUIDANCE}",
            python.display(),
        );
    }
    Ok(())
}

/// Probe 1: exit 0 iff the top-level `aiperf` package spec resolves. A
/// top-level `find_spec` never imports the package.
const PROBE_PACKAGE_PRESENT: &str = "import importlib.util, sys; \
     sys.exit(0 if importlib.util.find_spec('aiperf') is not None else 1)";

/// Probe 2: exit 0 iff `<module>.__main__` exists. `find_spec` on a dotted
/// name imports every parent package — running the same heavy `__init__` the
/// delegation is about to run anyway (twice), and misclassifying a root-import
/// failure as a missing `__main__`. Resolve the nested spec without importing
/// the parent: a top-level `find_spec('aiperf')` only locates the package, and
/// `PathFinder.find_spec` against the parent's own search locations never
/// executes package code.
fn probe_entry_point(module: &str) -> String {
    format!(
        "import importlib.machinery, importlib.util, pathlib, sys; \
         top = importlib.util.find_spec('aiperf'); \
         locs = list(top.submodule_search_locations or []) if top else []; \
         spec = importlib.machinery.PathFinder.find_spec('{module}', locs) if locs else None; \
         sub = list(spec.submodule_search_locations or []) if spec else []; \
         sys.exit(0 if any((pathlib.Path(p) / '__main__.py').is_file() for p in sub) else 1)"
    )
}

/// Bound on one preflight probe subprocess. A healthy interpreter answers a
/// spec lookup in well under a second; the deadline exists for pathological
/// interpreters (network-backed site-packages, slow FUSE home dirs) so a
/// stuck interpreter cannot stall the CLI indefinitely.
const PREFLIGHT_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Poll interval while waiting on a bounded preflight probe.
const PREFLIGHT_PROBE_POLL: std::time::Duration = std::time::Duration::from_millis(25);

/// The preflight probe exited outside its 0/1 answer contract (another exit
/// code, or death by signal): the probe produced no verdict, so its answer
/// is *inconclusive* — it is not evidence that the `aiperf` package is
/// missing, and it is not proof the real delegation would fail either (a
/// wrapper can mishandle `-c` yet run `-m`, and the module spawn produces
/// the definitive outcome either way).
/// [`run_auto_plot`] downcasts to this type so an inconclusive probe falls
/// through to the real plot delegation, whose own exit code then decides —
/// the propagation contract `plot_required` has always carried.
#[derive(Debug)]
struct PreflightProbeAbnormal {
    python: PathBuf,
    outcome: String,
}

impl std::fmt::Display for PreflightProbeAbnormal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Describe the abnormal outcome without diagnosing the interpreter
        // as broken: the verdict is inconclusive (a wrapper can mishandle
        // `-c` yet run `-m` fine, and a signal death — for example a
        // terminal interrupt reaching the probe's process group off-Linux —
        // says nothing about the interpreter), which is exactly why the
        // auto-plot hook falls through to the real delegation on this error.
        write!(
            f,
            "preflight probe on `{}` exited abnormally ({}) — the probe \
             produced no verdict, so the aiperf installation could not be \
             verified (set $AIPERF_PYTHON to select a different interpreter)",
            self.python.display(),
            self.outcome
        )
    }
}

impl std::error::Error for PreflightProbeAbnormal {}

/// Run one preflight probe, returning whether it exited 0. Probe output is
/// discarded outright (only the exit status carries signal), so a noisy
/// interpreter cannot exhaust memory, and the wait is deadline-bounded: on
/// timeout the child is killed and reaped before the error is returned — on
/// Linux together with its whole process group, so no probe process,
/// grandchild, or zombie is left behind there; off Linux the direct child
/// only (grandchildren may survive a timeout). The probes exit exactly 1
/// for "not found"; any other non-zero outcome is the interpreter itself
/// failing and errors out instead of being misreported as a missing
/// package.
fn run_preflight_probe(
    python: &Path,
    probe: &str,
    timeout: std::time::Duration,
) -> anyhow::Result<bool> {
    let mut command = Command::new(python);
    command
        .arg("-I")
        .arg("-c")
        .arg(probe)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // Linux only: the probe leads its own process group so the timeout path
    // can SIGKILL a wedged interpreter together with anything it spawned.
    // Cancellation still routes through the parent (the owner's exit arms
    // the parent-death signal below), so the group detachment changes
    // nothing for a healthy run. Off Linux the probe stays in the
    // caller's process group: set_parent_death_signal is a no-op there, so
    // a detached wedged probe would be orphaned by a terminal Ctrl-C
    // (delivered to the foreground group, which a detached probe no longer
    // shares) instead of being interruptible as before. Keeping the group
    // shared preserves the pre-existing terminal-Ctrl-C reach; the timeout
    // fallback below then kills the direct child only (grandchildren may
    // survive a timeout off Linux).
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    // Signal-hygiene parity with `exec_python_module_with_lifecycle`: a probe
    // can run after the profile's cancellation owner has permanently blocked
    // SIGINT/SIGTERM on the calling thread, and that mask is inherited across
    // fork+exec — a wedged probe must still be interruptible. And if the
    // parent exits while a probe is in flight (the owner's process::exit on
    // cancellation, SIGKILL, OOM), the probe must die with it instead of
    // being reparented to init and hanging around unaccounted. The probe is
    // deliberately NOT registered with the signal forwarder: the profile
    // owner is the sole cancellation waiter and its exit is exactly what the
    // parent-death signal covers, so no second competing waiter is installed.
    unblock_signals_in_child(&mut command);
    set_parent_death_signal(&mut command);
    // A just-written or just-installed interpreter can still be held open by
    // its writer when we reach exec; the kernel answers ETXTBSY ("Text file
    // busy"). That is transient by construction, so retry briefly before
    // surfacing the spawn failure.
    let mut attempt = 0;
    let spawned = loop {
        match command.spawn() {
            Err(error) if error.raw_os_error() == Some(26 /* ETXTBSY */) && attempt < 9 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            result => break result,
        }
    };
    let mut child = match spawned {
        Ok(spawned) => spawned,
        Err(error) => {
            // The interpreter itself cannot be spawned; the lifecycle spawn
            // in the delegation path would produce the same error with its
            // own hint, so keep this message aligned with it.
            return Err(anyhow::anyhow!(
                "failed to delegate to `{}`: {error}. {PYTHON_INSTALL_GUIDANCE}",
                python.display()
            ));
        }
    };
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return match status.code() {
                    Some(0) => Ok(true),
                    // The probes exit exactly 1 for "spec/module not found".
                    Some(1) => Ok(false),
                    // Any other outcome — another code, or death by signal —
                    // is the interpreter itself failing, not a missing
                    // package, and must not be misreported as one. The typed
                    // error lets the auto-plot hook distinguish this
                    // inconclusive verdict from a definitive one.
                    other => Err(anyhow::Error::new(PreflightProbeAbnormal {
                        python: python.to_path_buf(),
                        outcome: match other {
                            Some(code) => format!("exit {code}"),
                            None => "killed by a signal".to_string(),
                        },
                    })),
                };
            }
            Ok(None) if std::time::Instant::now() >= deadline => {
                kill_process_group(&mut child);
                // Reap the killed probe so no zombie is left behind.
                let _ = child.wait();
                anyhow::bail!(
                    "preflight probe on `{}` did not finish within {timeout:?} — the \
                     interpreter is unresponsive (set $AIPERF_PYTHON to select a \
                     different interpreter)",
                    python.display(),
                );
            }
            Ok(None) => std::thread::sleep(PREFLIGHT_PROBE_POLL),
            Err(error) => {
                kill_process_group(&mut child);
                let _ = child.wait();
                return Err(error).context("waiting on a preflight probe");
            }
        }
    }
}

/// Kill a probe child and, where the platform supports it, its whole
/// process group (pgid == the probe's pid, established via
/// `process_group(0)`), so a wedged interpreter cannot strand children of
/// its own. ESRCH — the group is already gone — is fine; the direct-child
/// kill covers every platform regardless.
fn kill_process_group(child: &mut std::process::Child) {
    // Linux only, paired with the process_group(0) above: the negative-PID
    // kill targets a group that is guaranteed to exist. Off Linux the probe
    // was never detached, so there is no dedicated group to signal; the
    // direct-child kill below is the timeout cleanup there.
    #[cfg(target_os = "linux")]
    // SAFETY: kill(2) with a negative pid signals a process group and touches
    // no memory. The group id equals the not-yet-reaped child's pid, so it
    // cannot have been recycled into an unrelated group.
    unsafe {
        libc::kill(-(child.id() as i32), libc::SIGKILL);
    }
    let _ = child.kill();
}

/// Run a Python module after resetting the inherited signal mask, arming a
/// kernel parent-death signal in the child before `exec`, and registering the
/// child with the parent-side SIGINT/SIGTERM forwarder.
fn exec_python_module_with_lifecycle(
    python: &Path,
    module: &str,
    argv: &[String],
    is_isolated: bool,
) -> anyhow::Result<i32> {
    let mut command = python_module_command(python, module, is_isolated);
    command.args(argv);
    // Tell the delegated Python process exactly which `aiperf-engine` binary to
    // re-exec for `--execute-v2`/`--worker-group`
    // (`resolve_native_binary`'s `AIPERF_EXEC_BIN`
    // tier): this process IS that binary, so `current_exe()` is always
    // correct, whereas the fallback `PATH`/alongside-interpreter tiers can
    // resolve to an unrelated `aiperf` (a different install, a stale build)
    // and even a binary that does not understand `--execute-v2` at all. Only set
    // it when the parent's environment does not already carry an explicit
    // override, so a caller who exported `AIPERF_EXEC_BIN` themselves keeps
    // the last word.
    if aiperf_core::env::read_raw_os(AIPERF_EXEC_BIN_ENV).is_none() {
        let current_exe =
            std::env::current_exe().context("resolving the delegating aiperf-engine binary")?;
        command.env(AIPERF_EXEC_BIN_ENV, current_exe);
    }
    unblock_signals_in_child(&mut command);
    set_parent_death_signal(&mut command);
    // Detach the delegated child into its own process group so the
    // terminal's Ctrl-C (SIGINT to the foreground group) reaches only this
    // parent, making the forwarder armed below the child's single
    // SIGINT/SIGTERM delivery path. Sharing the group double-delivers: the
    // child receives the terminal's SIGINT AND the forward, and the second
    // KeyboardInterrupt escapes the Python utility's graceful shutdown,
    // dying by signal and surfacing here as exit 1 instead of 130. Parent
    // death is covered by the armed parent-death signal regardless, and the
    // delegation surface (analyze/plot) runs no terminal job control.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
        // The detached child writes the utility's output to the inherited
        // terminal from a background process group; under `stty tostop` those
        // writes generate SIGTTOU and would stop the child (its group is not
        // orphaned while this parent lives), hanging the delegation. The
        // utility runs no job control, so ignore SIGTTOU in the child.
        // SAFETY: pre_exec runs in the forked child before exec; libc::signal
        // is async-signal-safe and only sets this child's disposition.
        unsafe {
            command.pre_exec(|| {
                libc::signal(libc::SIGTTOU, libc::SIG_IGN);
                Ok(())
            });
        }
    }
    // Install the forwarder (and, on the calling thread, block SIGINT/SIGTERM)
    // before spawning so the fork inherits the blocked mask and the forwarder
    // is armed for the whole lifetime of the delegated child below.
    let child_pid = crate::signals::install();
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            child_pid.clear();
            return Err(anyhow::anyhow!(
                "failed to delegate to `{}`: {error}. {PYTHON_INSTALL_GUIDANCE}",
                python.display()
            ));
        }
    };
    child_pid.set(child.id());
    // The fenced reap clears the signal target with the exit observation, so
    // the forwarded signal can still reach the live child during the wait
    // while the released PID is never signal-targetable afterwards.
    let wait_result = child_pid.reap(&mut child);
    child_pid.clear();
    let status = wait_result.map_err(|error| {
        anyhow::anyhow!(
            "failed to wait for delegated `{}`: {error}",
            python.display()
        )
    })?;
    Ok(child_pid
        .cancellation_exit_code()
        .unwrap_or_else(|| status.code().unwrap_or(1)))
}

fn python_module_command(python: &Path, module: &str, is_isolated: bool) -> Command {
    let mut command = Command::new(python);
    if is_isolated {
        command.arg("-I");
    }
    command.arg("-m").arg(module);
    command
}

/// Return the interpreter selected for Python utility subprocesses.
pub fn python_executable() -> anyhow::Result<PathBuf> {
    resolve_python_executable(
        aiperf_core::env::read_raw_os(AIPERF_PYTHON_ENV).as_deref(),
        std::env::current_exe().ok().as_deref(),
        aiperf_core::env::read_raw_os("PATH").as_deref(),
    )
}

fn resolve_python_executable(
    override_python: Option<&std::ffi::OsStr>,
    executable: Option<&Path>,
    search_path: Option<&std::ffi::OsStr>,
) -> anyhow::Result<PathBuf> {
    if let Some(python) = override_python {
        anyhow::ensure!(!python.is_empty(), "AIPERF_PYTHON must not be empty");
        return Ok(PathBuf::from(python));
    }
    let adjacent = executable
        .map(adjacent_python_directories)
        .unwrap_or_default();
    let path_dirs: Vec<_> = search_path
        .map(std::env::split_paths)
        .into_iter()
        .flatten()
        .filter(|directory| directory.is_absolute())
        .collect();
    for directory in adjacent.into_iter().chain(path_dirs) {
        for name in PYTHON_EXECUTABLES {
            // Preserve the interpreter symlink so Python discovers its venv.
            let candidate = directory.join(name);
            if is_python_executable(&candidate) {
                return Ok(candidate);
            }
        }
    }
    anyhow::bail!("No Python interpreter found beside aiperf or on PATH. {PYTHON_INSTALL_GUIDANCE}")
}

fn adjacent_python_directories(executable: &Path) -> Vec<PathBuf> {
    let mut directories = Vec::new();
    // macOS current_exe may retain the installer's exposed symlink. Prefer
    // the real binary's environment over unrelated exposed-directory Python.
    let canonical = std::fs::canonicalize(executable).ok();
    #[cfg(windows)]
    let canonical = canonical.filter(|path| {
        without_windows_verbatim_prefix(path) != without_windows_verbatim_prefix(executable)
    });
    for executable in canonical
        .as_deref()
        .into_iter()
        .chain(std::iter::once(executable))
    {
        let Some(directory) = executable.parent() else {
            continue;
        };
        if !directories.iter().any(|entry| entry == directory) {
            directories.push(directory.to_path_buf());
        }
        #[cfg(windows)]
        if directory
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("Scripts"))
            && let Some(parent) = directory.parent()
            && !directories.iter().any(|entry| entry == parent)
        {
            directories.push(parent.to_path_buf());
        }
    }
    directories
}

// Normalize only for comparison; keep the original paths for filesystem access
// and spawn, including verbatim paths needed for long Windows filenames.
#[cfg(windows)]
fn without_windows_verbatim_prefix(path: &Path) -> PathBuf {
    use std::path::{Component, Prefix};

    let mut components = path.components();
    let mut normalized = match components.next() {
        Some(Component::Prefix(prefix)) => match prefix.kind() {
            Prefix::VerbatimDisk(drive) => PathBuf::from(format!("{}:", char::from(drive))),
            Prefix::VerbatimUNC(server, share) => Path::new(r"\\").join(server).join(share),
            _ => return path.to_path_buf(),
        },
        _ => return path.to_path_buf(),
    };
    normalized.extend(components);
    normalized
}

fn is_python_executable(path: &Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        nix::unistd::access(path, nix::unistd::AccessFlags::X_OK).is_ok()
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Directory the plot module writes into when auto-plot runs it without
/// `--output`: `<artifact_dir>/plots`.
const AUTO_PLOT_OUTPUT_DIR: &str = "plots";
/// The log file the plot module writes inside its output directory.
const PLOT_LOG_FILE: &str = "aiperf_plot.log";

/// The log the plot module writes for an auto-plot of `artifact_dir`.
///
/// Resolved from the real artifact directory rather than a fixed home-directory
/// path, so the diagnostic names a file that exists for this run.
pub fn auto_plot_log_path(artifact_dir: &Path) -> PathBuf {
    artifact_dir.join(AUTO_PLOT_OUTPUT_DIR).join(PLOT_LOG_FILE)
}

/// The diagnostic for a plot module that exited nonzero, naming the resolved
/// log and the manual re-run command.
fn auto_plot_failure_message(code: i32, artifact_dir: &Path) -> String {
    let hint = if code == 1 {
        format!(" If plotting dependencies are missing: {PYTHON_INSTALL_GUIDANCE}")
    } else {
        String::new()
    };
    format!(
        "auto-plot failed (exit {code}) — run artifacts intact; see {} for details, or \
         re-run `aiperf plot {}` manually if needed.{hint}",
        auto_plot_log_path(artifact_dir).display(),
        artifact_dir.display()
    )
}

/// Invoke `aiperf plot` against an artifact directory as a post-run hook.
///
/// Returns the plot exit code (`0` on success). When `plot_required` is false,
/// failures are downgraded to a warning and `0` is returned so the run is still
/// considered successful. The delegation preflight runs first, but only its
/// *definitive* verdicts gate the spawn: a missing package (probe exit 1), an
/// unspawnable interpreter, or an unresponsive one (probe timeout — re-running
/// a wedged interpreter without a deadline could hang the CLI at the end of an
/// otherwise complete run). An *inconclusive* probe (any other exit, or death
/// by signal) falls through to the real delegation so the module's own exit
/// code decides, preserving the long-standing contract that a required plot's
/// failure code propagates as the run's exit code.
pub fn run_auto_plot(artifact_dir: &Path, plot_required: bool) -> i32 {
    let python = match python_executable() {
        Ok(p) => p,
        Err(e) => {
            if plot_required {
                tracing::error!("auto-plot skipped: {e}");
                return 1;
            }
            tracing::warn!("auto-plot skipped: {e}");
            return 0;
        }
    };
    // Run the same preflight as an explicit `aiperf plot` delegation so an
    // aiperf-less or version-skewed interpreter produces the actionable
    // install/upgrade message here too, instead of the interpreter's raw
    // module-resolution failure surfacing (or hanging) inside the auto-plot
    // hook of an otherwise successful run.
    if let Err(e) = preflight_python_module(&python, "plot", "aiperf.plot") {
        if e.downcast_ref::<PreflightProbeAbnormal>().is_some() {
            // The probe could not classify the interpreter; its verdict is
            // inconclusive, not proof the delegation would fail. Trial the
            // plot anyway: the module spawn's own exit code is the definitive
            // outcome, and `plot_required` must propagate that code. Off
            // Linux the probe shares the caller's process group, so a
            // terminal Ctrl-C can be what killed it; that death reads as
            // inconclusive here, and the plot spawn it falls through to
            // stays interruptible itself.
            tracing::warn!(
                error = %e,
                "auto-plot preflight inconclusive; delegating to the plot \
                 module so its own exit code decides"
            );
        } else if plot_required {
            tracing::error!("auto-plot skipped: {e}");
            return 1;
        } else {
            tracing::warn!("auto-plot skipped: {e}");
            return 0;
        }
    }
    let mut command = python_module_command(&python, "aiperf.plot", true);
    command.arg(artifact_dir);
    // Auto-plot runs after a successful native profile, whose cancellation
    // owner has permanently blocked SIGINT/SIGTERM on this thread; the child
    // must not inherit that mask, and if this process exits while plotting
    // (the owner's process::exit on cancellation, SIGKILL, OOM) the plot
    // subprocess must die with it instead of being orphaned. Deliberately no
    // second signal forwarder and no registration in the profile owner's
    // child slot: the owner remains the sole cancellation waiter, and its
    // exit is what the parent-death signal covers.
    unblock_signals_in_child(&mut command);
    set_parent_death_signal(&mut command);
    match command.status() {
        Ok(status) => {
            let code = status.code().unwrap_or(1);
            if code != 0 {
                let msg = auto_plot_failure_message(code, artifact_dir);
                if plot_required {
                    tracing::error!("{msg}");
                } else {
                    tracing::warn!("{msg}");
                }
                if plot_required { code } else { 0 }
            } else {
                0
            }
        }
        Err(e) => {
            let msg = format!(
                "auto-plot failed: {e} — run artifacts intact; \
                 re-run `aiperf plot {}` manually if needed",
                artifact_dir.display()
            );
            if plot_required {
                tracing::error!("{msg}");
                1
            } else {
                tracing::warn!("{msg}");
                0
            }
        }
    }
}

/// Thin access to the actual bounded native interpreter probe.
#[cfg(feature = "test-util")]
pub mod integration_support;

#[cfg(test)]
#[path = "../tests/support/delegate_fixture.rs"]
mod delegate_fixture;

#[cfg(test)]
mod tests {
    use super::delegate_fixture::{temp_test_dir, write_executable_script};
    use super::*;

    /// Serializes tests that mutate `AIPERF_PYTHON`/`AIPERF_EXEC_BIN`.
    static DELEGATE_ENVIRONMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn python_executable_resolution_order() {
        let dir = tempfile::tempdir().unwrap();
        let adjacent = dir.path().join("venv");
        let path_dir = dir.path().join("path");
        std::fs::create_dir_all(&adjacent).unwrap();
        std::fs::create_dir_all(&path_dir).unwrap();
        let exe = adjacent.join("aiperf");
        let sibling = adjacent.join(PYTHON_EXECUTABLES[0]);
        let fallback = path_dir.join(PYTHON_EXECUTABLES[0]);
        write_executable_script(&sibling, "#!/bin/sh\nexit 0\n");
        write_executable_script(&fallback, "#!/bin/sh\nexit 0\n");
        let path = std::env::join_paths([&path_dir]).unwrap();
        let resolve = |value| resolve_python_executable(value, Some(&exe), Some(&path));
        let explicit = std::ffi::OsStr::new("explicit-python");
        assert_eq!(resolve(Some(explicit)).unwrap(), PathBuf::from(explicit));
        assert_eq!(resolve(None).unwrap(), sibling);
        assert!(
            resolve(Some(std::ffi::OsStr::new("")))
                .unwrap_err()
                .to_string()
                .contains("must not be empty")
        );
        std::fs::remove_file(&sibling).unwrap();
        assert_eq!(resolve(None).unwrap(), fallback);
        assert_eq!(
            resolve_python_executable(None, None, Some(&path)).unwrap(),
            fallback
        );
        std::fs::remove_file(&fallback).unwrap();
        let error = resolve(None).unwrap_err().to_string();
        assert!(error.contains("No Python interpreter"));
        assert!(error.contains("`aiperf` package built from the `rust/` directory"));
        assert!(error.contains("$AIPERF_PYTHON"));
    }

    #[test]
    fn python_executable_skips_empty_and_relative_path_entries() {
        let directory = tempfile::tempdir().unwrap();
        let python = directory.path().join(PYTHON_EXECUTABLES[0]);
        write_executable_script(&python, "#!/bin/sh\nexit 0\n");
        let relative = std::env::join_paths(["", ".", "relative-directory"]).unwrap();
        assert!(resolve_python_executable(None, None, Some(&relative)).is_err());
        #[cfg(unix)]
        {
            // An existing executable reached through a relative PATH must also
            // be skipped, without creating files in or changing the cwd.
            let mut relative_directory = PathBuf::new();
            for component in std::env::current_dir().unwrap().components() {
                if matches!(component, std::path::Component::Normal(_)) {
                    relative_directory.push("..");
                }
            }
            relative_directory.push(directory.path().strip_prefix("/").unwrap());
            assert!(relative_directory.join(PYTHON_EXECUTABLES[0]).is_file());
            let search = std::env::join_paths([relative_directory]).unwrap();
            assert!(resolve_python_executable(None, None, Some(&search)).is_err());
        }
        let search = std::env::join_paths([
            Path::new(""),
            Path::new("."),
            Path::new("relative-directory"),
            directory.path(),
        ])
        .unwrap();
        assert_eq!(
            resolve_python_executable(None, None, Some(&search)).unwrap(),
            python
        );
    }

    #[cfg(unix)]
    #[test]
    fn python_executable_follows_exposed_binary_but_preserves_python_symlink() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().unwrap();
        let exposed = directory.path().join("exposed");
        let installed = directory.path().join("installed");
        std::fs::create_dir_all(&exposed).unwrap();
        std::fs::create_dir_all(&installed).unwrap();
        let binary = installed.join("aiperf");
        std::fs::write(&binary, "binary fixture").unwrap();
        let link = exposed.join("aiperf");
        symlink(&binary, &link).unwrap();
        let interpreter = directory.path().join("interpreter");
        write_executable_script(&interpreter, "#!/bin/sh\nexit 0\n");
        let python = installed.join("python3");
        symlink(&interpreter, &python).unwrap();
        assert_eq!(
            resolve_python_executable(None, Some(&link), None).unwrap(),
            std::fs::canonicalize(&installed).unwrap().join("python3")
        );
        let exposed_python = exposed.join("python3");
        write_executable_script(&exposed_python, "#!/bin/sh\nexit 0\n");
        assert_eq!(
            resolve_python_executable(None, Some(&link), None).unwrap(),
            std::fs::canonicalize(&installed).unwrap().join("python3")
        );
        std::fs::remove_file(&python).unwrap();
        assert_eq!(
            resolve_python_executable(None, Some(&link), None).unwrap(),
            exposed_python
        );
    }

    #[cfg(windows)]
    #[test]
    fn python_executable_compares_windows_verbatim_paths_without_duplicate_searches() {
        for (verbatim, exposed) in [
            (
                r"\\?\C:\env\Scripts\aiperf.exe",
                r"C:\env\Scripts\aiperf.exe",
            ),
            (
                r"\\?\UNC\server\share\env\aiperf.exe",
                r"\\server\share\env\aiperf.exe",
            ),
        ] {
            assert_eq!(
                without_windows_verbatim_prefix(Path::new(verbatim)),
                PathBuf::from(exposed)
            );
            assert_eq!(
                without_windows_verbatim_prefix(Path::new(exposed)),
                PathBuf::from(exposed)
            );
        }
        let directory = tempfile::tempdir().unwrap();
        let binary = directory.path().join("aiperf.exe");
        std::fs::write(&binary, "binary fixture").unwrap();
        let exposed = without_windows_verbatim_prefix(&std::fs::canonicalize(&binary).unwrap());
        assert_eq!(
            adjacent_python_directories(&exposed),
            vec![exposed.parent().unwrap().to_path_buf()]
        );
    }

    #[cfg(windows)]
    #[test]
    fn python_executable_searches_scripts_then_environment_root() {
        let directory = tempfile::tempdir().unwrap();
        let scripts = directory.path().join("sCrIpTs");
        std::fs::create_dir_all(&scripts).unwrap();
        let binary = scripts.join("aiperf.exe");
        let root_python = directory.path().join("python.exe");
        std::fs::write(&root_python, "interpreter fixture").unwrap();
        assert_eq!(
            resolve_python_executable(None, Some(&binary), None).unwrap(),
            root_python
        );
        let sibling_python = scripts.join("python.exe");
        std::fs::write(&sibling_python, "interpreter fixture").unwrap();
        assert_eq!(
            resolve_python_executable(None, Some(&binary), None).unwrap(),
            sibling_python
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn python_executable_prefers_adjacent_python3_then_python() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("aiperf");
        let python3 = dir.path().join("python3");
        let python = dir.path().join("python");
        write_executable_script(&python3, "#!/bin/sh\nexit 0\n");
        write_executable_script(&python, "#!/bin/sh\nexit 0\n");
        assert_eq!(
            resolve_python_executable(None, Some(&exe), None).unwrap(),
            python3
        );
        std::fs::remove_file(&python3).unwrap();
        assert_eq!(
            resolve_python_executable(None, Some(&exe), None).unwrap(),
            python
        );
    }

    #[cfg(unix)]
    #[test]
    fn python_executable_skips_non_executable_and_directory() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("aiperf");
        std::fs::write(dir.path().join("python3"), "not executable").unwrap();
        std::fs::create_dir(dir.path().join("python")).unwrap();
        assert!(resolve_python_executable(None, Some(&exe), None).is_err());
    }

    /// Write an executable fake "python" that answers the preflight probes
    /// from a fixed table: the Nth invocation exits with the Nth code. Any
    /// invocation past the table exits 97 so tests catch the preflight
    /// falling through to the real delegation spawn. Every invocation's
    /// argv is appended to `calls-args` so tests can assert which commands
    /// the interpreter was asked to run.
    fn fake_interpreter(dir: &std::path::Path, probe_exit_codes: &[i32]) -> PathBuf {
        let path = dir.join("fake-python");
        let mut script = String::from(
            "#!/bin/sh\n\
             # fake interpreter for preflight tests: Nth call exits table[N]\n\
             state=\"$(dirname \"$0\")/calls\"\n\
             touch \"$state\"\n\
             n=$(wc -l < \"$state\")\n\
             n=$((n + 1))\n\
             echo \"$n\" >> \"$state\"\n\
             echo \"$n $*\" >> \"$(dirname \"$0\")/calls-args\"\n",
        );
        for (i, code) in probe_exit_codes.iter().enumerate() {
            let n = i + 1;
            script.push_str(&format!("if [ \"$n\" = \"{n}\" ]; then exit {code}; fi\n"));
        }
        script.push_str("exit 97\n");
        write_executable_script(&path, &script);
        path
    }

    /// In-memory tracing sink for one test: pair with
    /// `tracing::subscriber::with_default` so events emitted on the calling
    /// thread are captured for assertion without installing a process-global
    /// subscriber that would race the parallel test harness.
    #[derive(Clone, Default)]
    struct ThreadLogCapture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for ThreadLogCapture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for ThreadLogCapture {
        type Writer = ThreadLogCapture;

        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    impl ThreadLogCapture {
        fn captured(&self) -> String {
            String::from_utf8_lossy(
                &self
                    .0
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .clone(),
            )
            .into_owned()
        }
    }

    /// Block SIGINT/SIGTERM on the current (test) thread and restore the
    /// previous mask on drop, so a panicking assertion cannot leave the
    /// harness worker thread poisoned for whichever test runs on it next.
    /// `Command::spawn` forks from the calling thread, so a child spawned
    /// while the guard is held inherits exactly this blocked mask — the
    /// precondition the lifecycle signal-hygiene tests pin.
    #[cfg(target_os = "linux")]
    struct SignalMaskGuard(nix::sys::signal::SigSet);

    #[cfg(target_os = "linux")]
    impl SignalMaskGuard {
        fn block_shutdown_signals() -> Self {
            let mut set = nix::sys::signal::SigSet::empty();
            set.add(nix::sys::signal::Signal::SIGINT);
            set.add(nix::sys::signal::Signal::SIGTERM);
            let mut previous = nix::sys::signal::SigSet::empty();
            nix::sys::signal::sigprocmask(
                nix::sys::signal::SigmaskHow::SIG_SETMASK,
                Some(&set),
                Some(&mut previous),
            )
            .expect("block shutdown signals on the test thread");
            Self(previous)
        }
    }

    #[cfg(target_os = "linux")]
    impl Drop for SignalMaskGuard {
        fn drop(&mut self) {
            nix::sys::signal::sigprocmask(
                nix::sys::signal::SigmaskHow::SIG_SETMASK,
                Some(&self.0),
                None,
            )
            .expect("restore the test thread's signal mask");
        }
    }

    /// Write an executable fake "python" that appends the blocked-signal mask
    /// of every invocation (inherited across fork+exec, read back from
    /// `/proc/self/status` inside the spawned process) to `masks` next to the
    /// script and exits 0, so it satisfies every preflight probe.
    #[cfg(target_os = "linux")]
    fn mask_recording_interpreter(dir: &std::path::Path) -> PathBuf {
        let path = dir.join("mask-python");
        let script = "#!/bin/sh\n\
                      grep '^SigBlk:' /proc/self/status | awk '{print $2}' >> \"$(dirname \"$0\")/masks\"\n\
                      exit 0\n";
        write_executable_script(&path, script);
        path
    }

    /// Assert every recorded mask line is all zeros (nothing blocked).
    #[cfg(target_os = "linux")]
    fn assert_masks_unblocked(dir: &std::path::Path, expected_invocations: usize) {
        let masks = std::fs::read_to_string(dir.join("masks"))
            .expect("the fake interpreter recorded its signal masks");
        assert_eq!(
            masks.lines().count(),
            expected_invocations,
            "expected {expected_invocations} spawned children: {masks:?}"
        );
        assert!(
            masks
                .lines()
                .all(|mask| !mask.is_empty() && mask.chars().all(|c| c == '0')),
            "a spawned child inherited a blocked signal mask: {masks:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn preflight_probe_resets_the_inherited_signal_mask() {
        let dir = temp_test_dir("probe-mask");
        let python = mask_recording_interpreter(&dir);
        let _mask = SignalMaskGuard::block_shutdown_signals();
        let outcome = run_preflight_probe(&python, "anything", PREFLIGHT_PROBE_TIMEOUT);
        assert!(outcome.unwrap());
        assert_masks_unblocked(&dir, 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn auto_plot_child_spawns_reset_the_inherited_signal_mask() {
        let _guard = DELEGATE_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = temp_test_dir("auto-plot-mask");
        let python = mask_recording_interpreter(&dir);
        // SAFETY: serialized by DELEGATE_ENVIRONMENT above; restored below.
        unsafe {
            std::env::set_var(AIPERF_PYTHON_ENV, &python);
        }
        let code = {
            let _mask = SignalMaskGuard::block_shutdown_signals();
            run_auto_plot(&dir, true)
        };
        // SAFETY: see above.
        unsafe {
            std::env::remove_var(AIPERF_PYTHON_ENV);
        }
        assert_eq!(code, 0);
        // Two preflight probes plus the module spawn itself.
        assert_masks_unblocked(&dir, 3);
    }

    #[test]
    fn preflight_reports_missing_aiperf_package() {
        let dir = std::env::temp_dir().join(format!(
            "aiperf-delegate-test-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let python = fake_interpreter(&dir, &[1]);
        let error = preflight_python_module(&python, "plot", "aiperf.plot").unwrap_err();
        let message = error.to_string();
        assert!(message.contains("does not have the `aiperf` Python package installed"));
        assert!(message.contains("which `aiperf plot` requires"));
        assert!(message.contains("/path/to/aiperf/rust[plot]"));
        assert!(!message.contains("pip install 'aiperf[plot]'"));
        assert!(message.contains("AIPERF_PYTHON"));
        assert!(message.contains(&python.display().to_string()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn preflight_reports_version_skew_missing_main() {
        let dir = std::env::temp_dir().join(format!(
            "aiperf-delegate-test-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let python = fake_interpreter(&dir, &[0, 1]);
        let error = preflight_python_module(&python, "analyze", "aiperf.analyze").unwrap_err();
        let message = error.to_string();
        assert!(message.contains("too old to run `aiperf.analyze`"));
        assert!(message.contains("aiperf.analyze.__main__` is missing"));
        assert!(message.contains("`aiperf` package built from the `rust/` directory"));
        assert!(!message.contains("pip install -U aiperf"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn preflight_passes_when_package_and_entry_point_exist() {
        let dir = std::env::temp_dir().join(format!(
            "aiperf-delegate-test-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let python = fake_interpreter(&dir, &[0, 0]);
        preflight_python_module(&python, "plot", "aiperf.plot").unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn preflight_unspawnable_interpreter_keeps_delegate_hint() {
        let python = PathBuf::from("/nonexistent/definitely-not-python");
        let error = preflight_python_module(&python, "plot", "aiperf.plot").unwrap_err();
        let message = error.to_string();
        assert!(message.contains("failed to delegate to"));
        assert!(message.contains("AIPERF_PYTHON"));
    }

    /// The auto-plot hook must run the delegation preflight: when the
    /// interpreter lacks the aiperf package the module spawn is never
    /// reached, and the failure follows the plot_required contract.
    #[test]
    fn auto_plot_preflight_failure_short_circuits_the_module_spawn() {
        let _guard = DELEGATE_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = temp_test_dir("auto-plot-preflight");
        let python = fake_interpreter(&dir, &[1]);
        // SAFETY: serialized by DELEGATE_ENVIRONMENT; restored below.
        unsafe {
            std::env::set_var(AIPERF_PYTHON_ENV, &python);
        }

        assert_eq!(run_auto_plot(&dir, true), 1);
        let argv_log = std::fs::read_to_string(dir.join("calls-args")).unwrap();
        assert_eq!(argv_log.lines().count(), 1, "only the first probe ran");
        assert!(
            !argv_log.contains(" -m "),
            "module spawn must not run after a failed preflight: {argv_log}"
        );
        // SAFETY: see above.
        unsafe {
            std::env::remove_var(AIPERF_PYTHON_ENV);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn auto_plot_warns_and_succeeds_on_preflight_failure_when_not_required() {
        let _guard = DELEGATE_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = temp_test_dir("auto-plot-warn");
        let python = fake_interpreter(&dir, &[1]);
        // SAFETY: serialized by DELEGATE_ENVIRONMENT; restored below.
        unsafe {
            std::env::set_var(AIPERF_PYTHON_ENV, &python);
        }

        assert_eq!(run_auto_plot(&dir, false), 0);
        // SAFETY: see above.
        unsafe {
            std::env::remove_var(AIPERF_PYTHON_ENV);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An inconclusive preflight (the probe exits outside its 0/1 answer
    /// contract) must not gate the plot delegation: the module spawn runs
    /// and its own exit code decides, so a required plot's failure code
    /// propagates instead of collapsing to a generic exit 1.
    #[test]
    fn auto_plot_inconclusive_preflight_falls_through_to_the_module_spawn() {
        let _guard = DELEGATE_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = temp_test_dir("auto-plot-inconclusive");
        // Invocation 1 (package probe) exits 23 — outside the probes' 0/1
        // contract, hence inconclusive; invocation 2 is the module spawn,
        // which exits 42.
        let python = fake_interpreter(&dir, &[23, 42]);
        // SAFETY: serialized by DELEGATE_ENVIRONMENT; restored below.
        unsafe {
            std::env::set_var(AIPERF_PYTHON_ENV, &python);
        }

        assert_eq!(
            run_auto_plot(&dir, true),
            42,
            "the module exit code must propagate past an inconclusive preflight"
        );
        let argv_log = std::fs::read_to_string(dir.join("calls-args")).unwrap();
        assert_eq!(
            argv_log.lines().count(),
            2,
            "inconclusive probe, then the module spawn: {argv_log}"
        );
        assert!(
            argv_log
                .lines()
                .nth(1)
                .is_some_and(|line| line.contains(" -m ")),
            "the module spawn must run after an inconclusive preflight: {argv_log}"
        );
        // SAFETY: see above.
        unsafe {
            std::env::remove_var(AIPERF_PYTHON_ENV);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The same fall-through with `plot_required = false`: the module spawn
    /// still runs (a required-only bypass would change what an inconclusive
    /// interpreter is asked to do), and its failure is downgraded to a
    /// warning so the run keeps its success.
    #[test]
    fn auto_plot_inconclusive_preflight_warns_and_succeeds_when_not_required() {
        let _guard = DELEGATE_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = temp_test_dir("auto-plot-inconclusive-optional");
        let python = fake_interpreter(&dir, &[23, 42]);
        // SAFETY: serialized by DELEGATE_ENVIRONMENT; restored below.
        unsafe {
            std::env::set_var(AIPERF_PYTHON_ENV, &python);
        }

        let capture = ThreadLogCapture::default();
        assert_eq!(
            tracing::subscriber::with_default(
                tracing_subscriber::fmt()
                    .with_writer(capture.clone())
                    .with_ansi(false)
                    .finish(),
                || run_auto_plot(&dir, false),
            ),
            0
        );
        let argv_log = std::fs::read_to_string(dir.join("calls-args")).unwrap();
        assert_eq!(
            argv_log.lines().count(),
            2,
            "inconclusive probe, then the module spawn: {argv_log}"
        );
        assert!(
            argv_log
                .lines()
                .nth(1)
                .is_some_and(|line| line.contains("-m aiperf.plot")),
            "the second invocation must be the plot module delegation: {argv_log}"
        );
        let logs = capture.captured();
        assert!(
            logs.contains("auto-plot preflight inconclusive"),
            "an inconclusive preflight must warn, not stay silent: {logs}"
        );
        assert!(
            logs.contains("auto-plot failed (exit 42)"),
            "an optional plot's module failure must surface as a warning: {logs}"
        );
        // SAFETY: see above.
        unsafe {
            std::env::remove_var(AIPERF_PYTHON_ENV);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn auto_plot_runs_the_module_after_a_successful_preflight() {
        let _guard = DELEGATE_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = temp_test_dir("auto-plot-ok");
        let python = fake_interpreter(&dir, &[0, 0, 7]);
        // SAFETY: serialized by DELEGATE_ENVIRONMENT; restored below.
        unsafe {
            std::env::set_var(AIPERF_PYTHON_ENV, &python);
        }

        assert_eq!(
            run_auto_plot(&dir, true),
            7,
            "the module exit code propagates when preflight passes"
        );
        let argv_log = std::fs::read_to_string(dir.join("calls-args")).unwrap();
        assert_eq!(argv_log.lines().count(), 3, "two probes plus the module");
        assert!(
            argv_log
                .lines()
                .nth(2)
                .is_some_and(|line| line.contains("-m aiperf.plot")),
            "third invocation must be the module delegation: {argv_log}"
        );
        // SAFETY: see above.
        unsafe {
            std::env::remove_var(AIPERF_PYTHON_ENV);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn preflight_probe_crash_is_not_reported_as_a_missing_package() {
        // The probes exit exactly 1 for "not found"; a fake interpreter
        // exiting 2 (or dying otherwise) leaves the probe's verdict
        // inconclusive and must not produce the install-the-package message.
        let dir = temp_test_dir("probe-crash");
        let python = fake_interpreter(&dir, &[2]);
        let error = preflight_python_module(&python, "plot", "aiperf.plot").unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("exited abnormally (exit 2)"),
            "unexpected error: {message}"
        );
        assert!(
            !message.contains("does not have the `aiperf` Python package installed"),
            "a crashed interpreter was misreported as a missing package: {message}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The entry-point probe must resolve `<module>.__main__` WITHOUT
    /// importing the parent package: a real interpreter runs the exact
    /// production probe against a temp package whose `__init__` writes a
    /// marker file when executed, and the marker must never appear.
    #[test]
    fn entry_point_probe_does_not_import_parent_package() {
        let dir = std::env::temp_dir().join(format!(
            "aiperf-delegate-test-{}-{}",
            std::process::id(),
            line!()
        ));
        let package = dir.join("aiperf");
        let plot = package.join("plot");
        std::fs::create_dir_all(&plot).unwrap();
        let marker = dir.join("PARENT-IMPORTED-MARKER");
        std::fs::write(
            package.join("__init__.py"),
            format!(
                "import pathlib\npathlib.Path({:?}).write_text('imported')\n",
                marker.display().to_string()
            ),
        )
        .unwrap();
        std::fs::write(plot.join("__init__.py"), "").unwrap();
        std::fs::write(plot.join("__main__.py"), "").unwrap();

        let run_probe = |probe: &str| {
            Command::new("python3")
                .arg("-c")
                .arg(probe)
                .env("PYTHONPATH", &dir)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
        };
        let Ok(status) = run_probe(PROBE_PACKAGE_PRESENT) else {
            std::fs::remove_dir_all(&dir).ok();
            // No real interpreter on this host: skip, but say so in the test
            // output (visible with --nocapture) rather than passing silently.
            // The fake-interpreter tests still pin the message shapes.
            eprintln!(
                "skipping entry_point_probe_does_not_import_parent_package: \
                 no spawnable python3 on this host"
            );
            return;
        };
        assert!(status.success(), "aiperf package spec must resolve");
        assert!(
            !marker.exists(),
            "top-level find_spec imported the parent package"
        );

        let status = run_probe(&probe_entry_point("aiperf.plot")).unwrap();
        assert!(status.success(), "__main__.py must be detected");
        assert!(
            !marker.exists(),
            "entry-point probe imported the parent package"
        );

        // Version-skew shape: no plot entry point -> non-zero, still without
        // importing the parent.
        std::fs::remove_file(plot.join("__main__.py")).unwrap();
        let status = run_probe(&probe_entry_point("aiperf.plot")).unwrap();
        assert!(!status.success(), "missing __main__.py must fail the probe");
        assert!(
            !marker.exists(),
            "entry-point probe imported the parent package"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A failed plot module must name the log it actually wrote, resolved from
    /// the artifact directory (`<artifact_dir>/plots/aiperf_plot.log`, the
    /// module's default output when auto-plot runs it without `--output`). The
    /// oracle's hard-coded `~/.aiperf/plot.log` is wrong for any artifact
    /// directory and is deliberately not reproduced.
    #[test]
    fn auto_plot_failure_names_the_resolved_plot_log_path() {
        let artifact_dir = std::path::Path::new("/runs/my run");
        let message = auto_plot_failure_message(7, artifact_dir);
        assert!(message.contains("exit 7"), "{message}");
        assert!(
            message.contains("/runs/my run/plots/aiperf_plot.log"),
            "the resolved log path must be named: {message}"
        );
        assert!(!message.contains(".aiperf/plot.log"), "{message}");
        assert!(message.contains("aiperf plot"), "{message}");
        assert!(!message.contains("If plotting dependencies are missing"));
    }

    #[test]
    fn plot_dependency_hint_only_appears_for_exit_one() {
        for code in [0, 1, 2, 130, 143] {
            let message = auto_plot_failure_message(code, Path::new("/run"));
            assert_eq!(message.contains(PYTHON_INSTALL_GUIDANCE), code == 1);
        }
    }
}
