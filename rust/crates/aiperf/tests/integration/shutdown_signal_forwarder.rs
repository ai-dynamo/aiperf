// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-signal checks for [`install`]'s shutdown forwarder.
//!
//! Each test delivers a real `SIGTERM` to an isolated copy of this test
//! executable and waits on real OS events: the forwarded child's exit and the
//! `sigwait` forwarder thread publishing the received signal. Neither event is
//! driven by an injected clock, so these checks live in the integration
//! harness rather than in the `signals` unit tests, which the repository
//! policy holds to virtual time.

use std::os::unix::process::CommandExt as _;

use aiperf::signals::install;
use nix::sys::signal::{SigSet, Signal, kill};
use nix::unistd::getpid;
use wait_timeout::ChildExt as _;

/// Marker for a test that must run in its own process: `install`'s
/// forwarder exits the process, which would take the whole harness with it.
const SIGNAL_CHILD_ENV: &str = "AIPERF_SIGNAL_FORWARDER_CHILD";

/// The shutdown set `install` takes ownership of.
fn shutdown_signals() -> SigSet {
    let mut set = SigSet::empty();
    set.add(Signal::SIGINT);
    set.add(Signal::SIGTERM);
    set
}

/// Whether this process is the isolated child for `test`.
fn in_signal_child(test: &str) -> bool {
    let (_, name) = test.split_once("::").expect("qualified test name");
    std::env::var(SIGNAL_CHILD_ENV).as_deref() == Ok(name)
}

/// Run `test` in a fresh process whose threads all block SIGINT/SIGTERM.
///
/// The child blocks both signals before `exec` so its harness thread and
/// every thread it creates start blocked: only `install`'s `sigwait` can
/// then consume a process-directed signal. Without that the harness thread
/// would take the default action and the child would die by signal
/// (`ExitStatus::code` is `None`) instead of exiting through the forwarder.
///
/// The child only leaves through the forwarder, so the wait is hard-bounded:
/// a regression that never exits must fail here rather than hang the suite.
fn run_in_signal_child(test: &str) -> std::process::Output {
    let (_, name) = test.split_once("::").expect("qualified test name");
    let mut command = std::process::Command::new(std::env::current_exe().expect("test executable"));
    command
        .args([
            "--exact",
            name,
            "--nocapture",
            "--include-ignored",
            "--test-threads=1",
        ])
        .env(SIGNAL_CHILD_ENV, name)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    // SAFETY: `pre_exec` runs in the forked child before `exec`;
    // `pthread_sigmask` is async-signal-safe and touches no shared state.
    unsafe {
        command.pre_exec(|| {
            shutdown_signals()
                .thread_block()
                .map_err(std::io::Error::from)
        });
    }
    let mut child = command.spawn().expect("spawn isolated signal test");
    let mut stdout = child.stdout.take().expect("isolated child stdout");
    let mut stderr = child.stderr.take().expect("isolated child stderr");
    let stdout_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut stdout, &mut bytes).expect("read child stdout");
        bytes
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut stderr, &mut bytes).expect("read child stderr");
        bytes
    });
    let status = match child
        .wait_timeout(std::time::Duration::from_secs(120))
        .expect("wait for isolated signal test")
    {
        Some(status) => status,
        None => {
            let _ = child.kill();
            let _ = child.wait();
            panic!("isolated signal test did not exit within 120s");
        }
    };
    std::process::Output {
        status,
        stdout: stdout_reader.join().expect("stdout reader"),
        stderr: stderr_reader.join().expect("stderr reader"),
    }
}

/// Child body: install the real forwarder, arm it with a live child that
/// reports which signal it actually received, then raise `signal` at this
/// process.
fn install_and_forward_to_a_child(signal: Signal) -> ! {
    let child_pid = install();
    // The forwarded child starts with the shutdown set blocked (it inherits
    // the isolated test process's mask), so unblock it before `exec` or its
    // trap handlers would never see the delivered signal.
    let mut command = std::process::Command::new("sh");
    command
        .args([
            "-c",
            "trap 'exit 42' TERM; trap 'exit 41' INT; echo ready; read -r line",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped());
    // SAFETY: `pre_exec` runs in the forked child before `exec`;
    // `pthread_sigmask` is async-signal-safe and touches no shared state.
    unsafe {
        command.pre_exec(|| {
            shutdown_signals()
                .thread_unblock()
                .map_err(std::io::Error::from)
        });
    }
    let mut forwarded = command.spawn().expect("spawn the forwarded child");
    let mut ready = String::new();
    std::io::BufRead::read_line(
        &mut std::io::BufReader::new(forwarded.stdout.take().expect("forwarded child stdout")),
        &mut ready,
    )
    .expect("read the forwarded child's readiness");
    assert_eq!(
        ready.trim(),
        "ready",
        "the forwarded child must arm its traps before the signal is raised"
    );
    child_pid.set(forwarded.id());
    // Keep the child's stdin open across the wait; the forwarded signal,
    // not EOF, must drive its trap.
    let _stdin = forwarded.stdin.take().expect("forwarded child stdin");
    kill(getpid(), signal).expect("raise the shutdown signal");
    let status = forwarded
        .wait_timeout(std::time::Duration::from_secs(30))
        .expect("wait for the forwarded child")
        .expect("the forwarded child must end on the delivered signal");
    println!(
        "forwarded child exit: {:?}; recorded cancellation: {:?}",
        status.code(),
        child_pid.cancellation_exit_code()
    );
    std::process::exit(0);
}

/// The forwarder must deliver the signal it received, not translate every
/// shutdown into `SIGINT`, and record that identity for the run.
///
/// Forwarding `SIGINT` and surfacing the
/// child's `130` would make a `SIGTERM`'d run report success after termination
/// was requested. The forwarded child exits `42` on `SIGTERM` and `41` on
/// `SIGINT`, so the exit code names the signal that actually arrived.
#[test]
fn install_forwards_the_received_signal_to_its_child() {
    const NAME: &str = concat!(
        module_path!(),
        "::",
        stringify!(install_forwards_the_received_signal_to_its_child)
    );
    if in_signal_child(NAME) {
        install_and_forward_to_a_child(Signal::SIGTERM);
    }
    let output = run_in_signal_child(NAME);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("forwarded child exit: Some(42)"),
        "a parent SIGTERM must reach the child as SIGTERM, not SIGINT: {stdout}{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        stdout.contains("recorded cancellation: Some(143)"),
        "a forwarded SIGTERM must record 143 for the run: {stdout}{}",
        String::from_utf8_lossy(&output.stderr),
    );
}

/// Child body: reap the slot, protect parent finalization, then raise
/// `signal` at this process.
fn install_reap_and_protect_finalization(signal: Signal) -> ! {
    let child = install();
    child.clear();
    let _finalization = child.protect_finalization();
    kill(getpid(), signal).expect("raise the shutdown signal");
    // Wait for the forwarder to publish the identity instead of racing it.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while child.cancellation_exit_code().is_none() {
        assert!(
            std::time::Instant::now() < deadline,
            "the forwarder must record the received signal"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    println!(
        "recorded cancellation: {:?}",
        child.cancellation_exit_code()
    );
    std::process::exit(0);
}

/// A signal that lands after reap, while parent finalization is protected,
/// records its identity and must not exit the process.
///
/// Without the `finalizing` arm the forwarder calls `process::exit`, which
/// skips the parent's retention and cleanup; that path exits `143` here and
/// the parent sees it instead of the `0` this test's child exits with.
#[test]
fn a_finalizing_slot_absorbs_a_post_reap_signal() {
    const NAME: &str = concat!(
        module_path!(),
        "::",
        stringify!(a_finalizing_slot_absorbs_a_post_reap_signal)
    );
    if in_signal_child(NAME) {
        install_reap_and_protect_finalization(Signal::SIGTERM);
    }
    let output = run_in_signal_child(NAME);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a protected finalization window must not exit the process: {stdout}{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        stdout.contains("recorded cancellation: Some(143)"),
        "the absorbed signal must still record 143: {stdout}{}",
        String::from_utf8_lossy(&output.stderr),
    );
}
