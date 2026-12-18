// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! EPIPE and stderr-write-failure contracts for the public command
//! surface.
//!
//! Help and listing output is routinely piped into `head`. The Rust runtime
//! keeps SIGPIPE ignored, so a closed reader reaches the process as
//! `ErrorKind::BrokenPipe`; every help/list path must exit quietly (no panic,
//! no `Broken pipe` diagnostic) instead of exiting 101 or 1.
//!
//! A stderr diagnostic is never classification-bearing: the exit code is
//! classified from argv alone (a usage error is 2) or from the run's own
//! outcome, so a stderr write that cannot be delivered must not change it.
//! `std` already reports two stderr failures as success — `EBADF`, which its
//! `io::stdio` swallows through `handle_ebadf`, and `BrokenPipe`, which the
//! quiet core swallows — and it reopens a descriptor closed before `exec` to
//! `/dev/null` at startup, so a closed stderr is not a delivered failure
//! either. The failures a stderr device can still produce — `ENOSPC`,
//! exercised here against `/dev/full`, and `EAGAIN`, exercised against a
//! capacity-filled pipe — are genuine errors that must not change the code
//! either.
//!
//! The same policy applies to a stdout report whose exit code is already
//! decided. An eval verdict (3/4) or terminal code is decided
//! before the summary is written, so a genuine stdout failure must keep it
//! rather than replace it with the runtime-failure 1; only a would-be-success
//! 0 is upgraded to 1, because an undelivered machine artifact is not success.

#![cfg(unix)]

use std::process::{Command, Stdio};

/// The committed `eval compare` fixtures.
///
/// Gated to Linux: the only test that reads it drives `/dev/full`, which is
/// Linux-only. On the other unix targets (`#![cfg(unix)]` keeps this file
/// compiling there) an ungated const would be dead code, and the
/// warnings-denied macOS build would fail.
#[cfg(target_os = "linux")]
const COMPARE_FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/eval_report_compare");

/// Spawn `aiperf <args>` with stdout attached to a pipe whose read end is
/// already closed, so the child's first stdout write observes EPIPE
/// regardless of output size. Returns (exit code, stderr text).
fn run_with_closed_stdout(args: &[&str]) -> (Option<i32>, String) {
    run_with_closed_stdout_at(args, None)
}

/// [`run_with_closed_stdout`] with `HOME` redirected at `home` and every shell
/// probe cleared, for commands that write into the home directory.
fn run_with_closed_stdout_at(
    args: &[&str],
    home: Option<&std::path::Path>,
) -> (Option<i32>, String) {
    let (read_end, write_end) = nix::unistd::pipe().expect("pipe");
    drop(read_end);
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(write_end))
        .stderr(Stdio::piped())
        .env_remove("AIPERF_CHAT_CONNECT_TIMEOUT")
        .env_remove("AIPERF_CHAT_READ_TIMEOUT")
        // An ambient credential is validated into the Authorization header
        // before the banner (`chat.rs`), so a key carrying a control byte would
        // fail these probes at startup instead of at the write under test.
        .env_remove("OPENAI_API_KEY");
    if let Some(home) = home {
        command
            .env("HOME", home)
            .env_remove("USERPROFILE")
            .env_remove("SHELL")
            .env_remove("ZSH")
            .env_remove("ZSH_CUSTOM")
            .env_remove("ZSH_VERSION")
            .env_remove("BASH_VERSION")
            .env_remove("FISH_VERSION");
    }
    let child = command.spawn().expect("spawn aiperf");
    let output = child.wait_with_output().expect("wait for aiperf");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn assert_quiet_epipe(args: &[&str]) {
    let (code, stderr) = run_with_closed_stdout(args);
    assert_eq!(
        code,
        Some(0),
        "`aiperf {}` must exit quietly on EPIPE, stderr:\n{stderr}",
        args.join(" ")
    );
    assert!(
        !stderr.contains("Broken pipe") && !stderr.contains("panicked"),
        "`aiperf {}` leaked an EPIPE diagnostic:\n{stderr}",
        args.join(" ")
    );
}

#[test]
fn help_and_listing_paths_exit_quietly_on_epipe() {
    for args in [
        &["--help"][..],
        &["--version"][..],
        &["profile", "--help"][..],
        &["kube", "--help"][..],
        &["metrics", "list"][..],
        &["plugins", "list"][..],
        // Nested kube leaf help takes the same emit path as the namespace
        // help; a bare `println!` here would panic on EPIPE.
        &["kube", "shutdown", "--help"][..],
        &["kube", "attach", "--help"][..],
        &["kube", "dashboard", "--help"][..],
        &["kube", "results", "--help"][..],
        &["kube", "results", "list-runs", "--help"][..],
        &["kube", "logs", "--help"][..],
        &["kube", "init", "--help"][..],
        &["kube", "validate", "--help"][..],
    ] {
        assert_quiet_epipe(args);
    }
}

/// The completion install's confirmation is a bounded stdout write: a closed
/// reader must neither panic nor turn the successful install into an error.
#[test]
fn completion_install_exits_quietly_on_epipe() {
    let home = tempfile::tempdir().expect("tempdir");
    let (code, stderr) = run_with_closed_stdout_at(
        &["--install-completion", "--shell", "fish"],
        Some(home.path()),
    );
    assert_eq!(code, Some(0), "stderr:\n{stderr}");
    assert!(
        !stderr.contains("Broken pipe") && !stderr.contains("panicked"),
        "the install leaked an EPIPE diagnostic:\n{stderr}"
    );
    assert!(
        home.path()
            .join(".config/fish/completions/aiperf.fish")
            .is_file(),
        "the install must complete even when its confirmation cannot be delivered"
    );
}

/// Spawn `aiperf <args>` with fd 2 closed before `exec`, so the child starts
/// with no stderr descriptor. `std` reopens a descriptor closed before `exec`
/// to `/dev/null` at startup and reports an `EBADF` from a `Stderr` write as
/// success, so this does not reach the emitter as a delivered failure; the
/// test pins that the classified code survives a closed stderr rather than
/// being replaced by the runtime-failure 1. Returns the exit code.
///
/// This is deliberately not `e2e_common::spawn_with_closed_stderr`, which this
/// suite can reach (registered at `tests/integration.rs`): that shared helper
/// closes the pipe's *read end*, so the child observes a delivered `EPIPE`
/// that the quiet core swallows, while this closes fd 2 before `exec`, which
/// `std` reopens to `/dev/null` and the write succeeds. The mechanisms differ,
/// so neither substitutes for the other.
fn run_with_closed_stderr(args: &[&str]) -> Option<i32> {
    use std::os::unix::process::CommandExt;
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: `close` is async-signal-safe, and the child is single-threaded
    // before `exec`; closing fd 2 leaves the child with no stderr descriptor.
    unsafe {
        command.pre_exec(|| nix::unistd::close(2).map_err(std::io::Error::from));
    }
    command
        .spawn()
        .expect("spawn aiperf")
        .wait_with_output()
        .expect("wait for aiperf")
        .status
        .code()
}

/// A closed stderr (fd 2 closed before `exec`) must not turn a
/// usage-error exit code into the runtime-failure code 1 — the code is decided
/// from argv alone.
///
/// This is not coverage of a failing write: `std` reopens a descriptor closed
/// before `exec` to `/dev/null` at startup and reports an `EBADF` from a
/// `Stderr` write as success, so the write succeeds and every arm keeps the
/// code argv decides (`--install-completion` rejects the `elvish`/`powershell`
/// arms with 2). It pins the argv-decided-code contract against a closed
/// stderr; a genuinely failing device is exercised by the `/dev/full`
/// `ENOSPC` tests and the capacity-filled-pipe test below.
#[test]
fn closed_stderr_is_reopened_to_dev_null_and_keeps_the_classified_exit_code() {
    // A closed stderr must not turn a usage-error exit code into the
    // runtime-failure code 1: the code is decided from argv alone.
    for args in [
        &["definitely-unknown"][..],
        &["config", "nope"][..],
        &["--install-completion", "tcsh"][..],
        &["--install-completion", "--shell", "tcsh"][..],
        &["--install-completion", "--shell", "elvish"][..],
        &["--install-completion", "--shell", "powershell"][..],
    ] {
        assert_eq!(
            run_with_closed_stderr(args),
            Some(2),
            "`aiperf {}` must keep its usage-error exit code with stderr closed",
            args.join(" ")
        );
    }
    // A help path writes only to stdout; a closed stderr leaves it at 0.
    for args in [&["--help"][..], &["--version"][..]] {
        assert_eq!(
            run_with_closed_stderr(args),
            Some(0),
            "`aiperf {}` must succeed with stderr closed",
            args.join(" ")
        );
    }
}

/// Spawn `aiperf <args>` with stderr attached to `/dev/full`, so the child's
/// first stderr write observes `ENOSPC` — a genuine write failure that `std`
/// does not swallow, unlike `BrokenPipe` (already quiet) or `EBADF` (reported
/// as success by `std`'s `handle_ebadf`). Returns the exit code.
#[cfg(target_os = "linux")]
fn run_with_failing_stderr(args: &[&str]) -> Option<i32> {
    let child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::from(
        std::fs::File::create("/dev/full").expect("open /dev/full"),
    ))
    .spawn()
    .expect("spawn aiperf");
    child
        .wait_with_output()
        .expect("wait for aiperf")
        .status
        .code()
}

/// A stderr write failure must not change an argv-decided exit code.
///
/// Every usage error below is classified from argv alone, so a diagnostic that
/// could not be written must not downgrade its 2 to the runtime-failure 1.
/// The `slurm` arm is the same defect as the top-level unknown-command arm and
/// is pinned alongside it; `elvish`/`powershell` are rejected because the
/// parser accepts exactly the three documented shells. The `slurm` arm also
/// writes its help body to stdout, which this test leaves healthy; the
/// both-streams test below pins that half.
#[cfg(target_os = "linux")]
#[test]
fn usage_errors_keep_exit_2_when_stderr_cannot_be_written() {
    for args in [
        &["definitely-unknown"][..],
        &["config", "bogus"][..],
        &["metrics", "bogus"][..],
        &["kube", "bogus"][..],
        &["plugins", "bogus"][..],
        &["slurm", "bogus"][..],
        &["--install-completion", "--shell", "tcsh"][..],
        &["--install-completion", "--shell", "elvish"][..],
        &["--install-completion", "--shell", "powershell"][..],
    ] {
        assert_eq!(
            run_with_failing_stderr(args),
            Some(2),
            "`aiperf {}` must keep its usage-error exit code when stderr cannot be written",
            args.join(" ")
        );
    }
}

/// A best-effort stderr warning must not turn a successful command
/// into the runtime-failure exit code. `config validate` prints its SLO
/// warning to stderr and still succeeds.
#[cfg(target_os = "linux")]
#[test]
fn success_keeps_exit_0_when_stderr_cannot_be_written() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("valid.yaml");
    std::fs::write(
        &path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: gpt-4\n  endpoint:\n    url: \"http://127.0.0.1:9/v1/chat/completions\"\n    type: chat\n    streaming: false\n  dataset:\n    prompts:\n      isl: 10\n      osl: 10\n  profiling:\n    type: concurrency\n    requests: 1\n    concurrency: 1\n  slos:\n    time_to_first_token: 100\n",
    )
    .expect("write valid config");
    let args = ["config", "validate", path.to_str().expect("utf-8 path")];
    assert_eq!(
        run_with_failing_stderr(&args),
        Some(0),
        "a warning-then-success command must keep exit 0 when stderr cannot be written"
    );
}

/// Spawn `aiperf <args>` with both stdout and stderr attached to `/dev/full`,
/// so the child's first write to either stream observes `ENOSPC`. This is the
/// realistic full-filesystem shape — `aiperf … >run.log 2>&1` on a full disk —
/// where the two streams fail together and cannot be separated by device.
/// Returns the exit code.
#[cfg(target_os = "linux")]
fn run_with_failing_stdout_and_stderr(args: &[&str]) -> Option<i32> {
    let child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    .stdin(Stdio::null())
    .stdout(Stdio::from(
        std::fs::File::create("/dev/full").expect("open /dev/full"),
    ))
    .stderr(Stdio::from(
        std::fs::File::create("/dev/full").expect("open /dev/full"),
    ))
    .spawn()
    .expect("spawn aiperf");
    child
        .wait_with_output()
        .expect("wait for aiperf")
        .status
        .code()
}

/// The reachable trigger — a full filesystem — fails stdout and
/// stderr together, so an argv-decided usage error must keep its 2 even when
/// both streams cannot be written. The `slurm` arm is the one this pins: it
/// writes its stderr notice and then the help body to stdout, so a stdout
/// failure alone would otherwise replace the 2 with the runtime-failure 1. The
/// root, kube, config, metrics and plugins arms have no stdout write (or write
/// only through `emit_err`), and are pinned by the stderr-only test above.
#[cfg(target_os = "linux")]
#[test]
fn usage_errors_keep_exit_2_when_stdout_and_stderr_cannot_be_written() {
    for args in [
        &["definitely-unknown"][..],
        &["config", "bogus"][..],
        &["metrics", "bogus"][..],
        &["kube", "bogus"][..],
        &["plugins", "bogus"][..],
        &["slurm", "bogus"][..],
        &["--install-completion", "--shell", "tcsh"][..],
        &["--install-completion", "--shell", "elvish"][..],
        &["--install-completion", "--shell", "powershell"][..],
    ] {
        assert_eq!(
            run_with_failing_stdout_and_stderr(args),
            Some(2),
            "`aiperf {}` must keep its usage-error exit code when stdout and stderr cannot be written",
            args.join(" ")
        );
    }
}

/// Set `O_NONBLOCK` on a descriptor this process owns.
fn set_nonblocking(fd: &impl std::os::unix::io::AsRawFd) {
    let raw = fd.as_raw_fd();
    // SAFETY: `F_GETFL`/`F_SETFL` on a live descriptor we own, with no
    // aliasing and no other thread touching the flags.
    unsafe {
        let flags = libc::fcntl(raw, libc::F_GETFL);
        assert!(flags != -1, "F_GETFL: {}", std::io::Error::last_os_error());
        let set = libc::fcntl(raw, libc::F_SETFL, flags | libc::O_NONBLOCK);
        assert!(set != -1, "F_SETFL: {}", std::io::Error::last_os_error());
    }
}

/// Spawn `aiperf <args>` with stderr attached to a pipe that is already full
/// and set non-blocking, so the child's first stderr write observes `EAGAIN`.
/// Returns the exit code.
///
/// This is the portable stand-in for the Linux-only `/dev/full`. `EAGAIN` is a
/// genuine write failure that `std` does not swallow, unlike `EBADF` (reported
/// as success by `std`'s `handle_ebadf`) and `BrokenPipe` (swallowed by the
/// quiet core), and it needs no special device, so macOS — which has no
/// `/dev/full` — runs the same control. The read end is held open for the
/// child's lifetime so the write fails with `EAGAIN` rather than `EPIPE`.
fn run_with_capacity_filled_stderr(args: &[&str]) -> Option<i32> {
    use std::io::Write as _;
    let (reader, mut writer) = std::io::pipe().expect("pipe");
    set_nonblocking(&writer);
    let mut filled = 0_usize;
    loop {
        match writer.write(&[0_u8; 4096]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
            Err(error) => panic!("fill the stderr pipe: {error}"),
        }
    }
    assert!(filled > 0, "a stderr pipe must hold at least one byte");
    let child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::from(writer))
    .spawn()
    .expect("spawn aiperf");
    let code = child
        .wait_with_output()
        .expect("wait for aiperf")
        .status
        .code();
    drop(reader);
    code
}

/// A stderr write failure must not change an argv-decided exit code,
/// on every unix. This is the same invariant the Linux-only `/dev/full` test
/// pins, against a device every unix can build, so macOS has a genuine
/// failing-stderr control rather than no proof at all.
#[test]
fn usage_errors_keep_exit_2_when_a_capacity_filled_stderr_cannot_be_written() {
    for args in [
        &["definitely-unknown"][..],
        &["config", "bogus"][..],
        &["metrics", "bogus"][..],
        &["kube", "bogus"][..],
        &["plugins", "bogus"][..],
        &["slurm", "bogus"][..],
        &["--install-completion", "--shell", "tcsh"][..],
        &["--install-completion", "--shell", "elvish"][..],
        &["--install-completion", "--shell", "powershell"][..],
    ] {
        assert_eq!(
            run_with_capacity_filled_stderr(args),
            Some(2),
            "`aiperf {}` must keep its usage-error exit code when stderr cannot be written",
            args.join(" ")
        );
    }
}

/// Spawn `aiperf <args>` with stdout attached to `/dev/full`, so the child's
/// first stdout write observes `ENOSPC` — a genuine write failure that `std`
/// does not swallow, unlike `BrokenPipe` (already quiet). stderr is piped so
/// the diagnostic can be read back. Returns (exit code, stderr text).
#[cfg(target_os = "linux")]
fn run_with_failing_stdout(args: &[&str]) -> (Option<i32>, String) {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    .env_remove("AIPERF_CHAT_CONNECT_TIMEOUT")
    .env_remove("AIPERF_CHAT_READ_TIMEOUT")
    // See `run_with_closed_stdout_at`: a pre-banner credential failure would
    // replace the ENOSPC diagnostic this helper exists to observe.
    .env_remove("OPENAI_API_KEY")
    .stdin(Stdio::null())
    .stdout(Stdio::from(
        std::fs::File::create("/dev/full").expect("open /dev/full"),
    ))
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn aiperf")
    .wait_with_output()
    .expect("wait for aiperf");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Reap a capabilities probe within a fixed deadline, including when a
/// regression leaves the child stuck instead of classifying its output error.
fn wait_capabilities_output(mut child: std::process::Child) -> std::process::Output {
    use wait_timeout::ChildExt as _;

    match child.wait_timeout(std::time::Duration::from_secs(30)) {
        Ok(Some(_)) => child
            .wait_with_output()
            .expect("collect capabilities output"),
        Ok(None) => {
            let _ = child.kill();
            let _ = child.wait();
            panic!("capabilities output probe exceeded its watchdog");
        }
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            panic!("capabilities output probe wait failed: {error}");
        }
    }
}

/// Run the actual capabilities mode with a test-owned failing stdout. Unlike
/// human help/list output, this JSON document is a machine contract: losing its
/// reader or failing its device must never report a successful probe.
fn run_capabilities_with_stdout(stdout: Stdio) -> std::process::Output {
    let child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--capabilities")
    .env("RUST_LOG", "error")
    .stdin(Stdio::null())
    .stdout(stdout)
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn aiperf --capabilities");
    wait_capabilities_output(child)
}

#[test]
fn capabilities_closed_stdout_is_not_a_successful_probe() {
    let (read_end, write_end) = nix::unistd::pipe().expect("pipe");
    drop(read_end);
    let output = run_capabilities_with_stdout(Stdio::from(write_end));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(2),
        "a closed catalog reader must produce the protocol write-failure exit, stderr:\n{stderr}"
    );
    assert!(!stderr.contains("panicked"), "stderr:\n{stderr}");
}

#[cfg(target_os = "linux")]
#[test]
fn capabilities_full_stdout_is_not_a_successful_probe() {
    let output = run_capabilities_with_stdout(Stdio::from(
        std::fs::File::create("/dev/full").expect("open /dev/full"),
    ));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(2),
        "a failed catalog write must produce the protocol write-failure exit, stderr:\n{stderr}"
    );
    assert!(!stderr.contains("panicked"), "stderr:\n{stderr}");
}

/// The `graph export-plan` completion line is a bounded stdout report like
/// every other command-surface printer. It was the last raw `println!` on a
/// public command path, so a closed reader aborted the command with exit 101
/// and `failed printing to stdout: Broken pipe` instead of the quiet success
/// the surface contract requires.
///
/// The export itself writes files and touches stdout only for this one line,
/// so the closed reader reaches that line after the work is done — the case a
/// `| head -0` user hits.
#[test]
fn graph_export_plan_exits_quietly_on_epipe() {
    let directory = tempfile::tempdir().expect("tempdir");
    let profile = directory.path().join("smoke.toml");
    // The minimal schema-5 streams profile the graph CLI suite uses; the
    // export needs a resolvable tree count, not a realistic workload.
    std::fs::write(
        &profile,
        "schema_version = 5\nseed = 7\n\n[load]\nnum_sessions = 2\nconcurrent_sessions = 1\n",
    )
    .expect("write profile");
    let export = directory.path().join("plan");
    let (code, stderr) = run_with_closed_stdout(&[
        "graph",
        "export-plan",
        profile.to_str().expect("utf-8 profile path"),
        "--output",
        export.to_str().expect("utf-8 export path"),
    ]);
    assert_eq!(
        code,
        Some(0),
        "`aiperf graph export-plan` must exit quietly on EPIPE, stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("Broken pipe") && !stderr.contains("panicked"),
        "`aiperf graph export-plan` leaked an EPIPE diagnostic:\n{stderr}"
    );
    // The export still happened: the quiet exit is presentation only.
    assert!(
        export.join("plan-summary.json").is_file(),
        "the plan must still be exported when the reader is gone"
    );
}

/// The interactive `chat` REPL's presentation writes go through the quiet
/// emitter, not raw `println!`s on a public command path. Its banner is written before the first
/// network read, so a closed reader reaches it deterministically: a raw
/// `println!` would panic with exit 101 and `failed printing to stdout: Broken
/// pipe` where every other command surface exits quietly.
///
/// `--url` names a closed port and stdin is `/dev/null`, so the banner and the
/// prompt and post-EOF newline are the only writes: the case needs no server and does not
/// depend on timing.
#[test]
fn chat_repl_exits_quietly_on_epipe() {
    let (code, stderr) = run_with_closed_stdout(&[
        "chat",
        "--model",
        "mock-model",
        "--url",
        "http://127.0.0.1:1",
        "--tokenizer",
        "builtin",
    ]);
    assert_eq!(
        code,
        Some(0),
        "`aiperf chat` must exit quietly on EPIPE, stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("Broken pipe") && !stderr.contains("panicked"),
        "`aiperf chat` leaked an EPIPE diagnostic:\n{stderr}"
    );
}

/// A closed reader is the only failure chat's presentation emitter swallows.
/// `emit_line` maps `BrokenPipe` to quiet success but propagates every other write error,
/// so a genuine `ENOSPC` (stdout on `/dev/full`) must fail the command instead
/// of silently discarding the user's output. The banner is the first write and
/// needs no server, so stdin is `/dev/null`.
#[cfg(target_os = "linux")]
#[test]
fn chat_repl_propagates_a_genuine_stdout_write_failure() {
    let (code, stderr) = run_with_failing_stdout(&[
        "chat",
        "--model",
        "mock-model",
        "--url",
        "http://127.0.0.1:1",
        "--tokenizer",
        "builtin",
    ]);
    assert_eq!(
        code,
        Some(1),
        "`aiperf chat` must fail when its banner cannot be written, stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("No space left on device"),
        "the failure must name the write error, stderr:\n{stderr}"
    );
}

/// `eval compare` decides its exit code from the comparison verdict before it
/// writes the report. A genuine stdout write failure must not replace a decided
/// verdict code with the runtime-failure 1: `outside` is 3 and
/// `inconclusive` is 4, and both survive an undelivered report. A `within`
/// verdict's would-be-success 0 is the one code that is upgraded to 1, because
/// the undelivered comparison document is the machine artifact.
#[cfg(target_os = "linux")]
#[test]
fn eval_compare_verdict_codes_survive_a_failed_stdout_write() {
    let compare = |a: &str, b: &str| {
        let a = format!("{COMPARE_FIXTURES}/{a}");
        let b = format!("{COMPARE_FIXTURES}/{b}");
        run_with_failing_stdout(&["eval", "compare", &a, &b])
    };

    let (outside, stderr) = compare("compare_outside_a", "compare_outside_b");
    assert_eq!(
        outside,
        Some(3),
        "an `outside` verdict must keep exit 3 when its report cannot be written, stderr:\n{stderr}"
    );

    let (inconclusive, stderr) = compare("compare_norun_a", "compare_norun_b");
    assert_eq!(
        inconclusive,
        Some(4),
        "an `inconclusive` verdict must keep exit 4 when its report cannot be written, stderr:\n{stderr}"
    );

    let (within, stderr) = compare("compare_within_a", "compare_within_b");
    assert_eq!(
        within,
        Some(1),
        "a `within` verdict must upgrade its would-be-success 0 to 1 when its report cannot be written, stderr:\n{stderr}"
    );
}
