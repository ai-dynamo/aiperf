// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native process, pipe, filesystem, and stderr supervision controls.

#[cfg(unix)]
use std::io::Read;
use std::io::Write;
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use aiperf::profile::integration_support::*;
use aiperf_core::config::model::runtime::UiType;
#[cfg(unix)]
use anyhow::{Context, Result};
#[cfg(unix)]
use serde_json::json;

use crate::isolation;

fn progress_discarding_notices() -> Arc<RunProgress> {
    Arc::new(RunProgress::new(UiType::None, 1.0))
}

fn terminal_for_test(cancelled: bool) -> NativeTrialTerminal {
    NativeTrialTerminal::new(1, 1, false, cancelled)
}

#[cfg(unix)]
fn wait_for_native_execution_child(
    child: &mut std::process::Child,
    wait: std::time::Duration,
    stage: &str,
) -> Result<Option<std::process::ExitStatus>> {
    let deadline = std::time::Instant::now() + wait;
    loop {
        if let Some(status) = child
            .try_wait()
            .with_context(|| format!("{stage} native execution child"))?
        {
            return Ok(Some(status));
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Ok(None);
        }
        std::thread::sleep(remaining.min(std::time::Duration::from_millis(10)));
    }
}

/// Reap an execution child without leaving a terminal-producing process behind.
///
/// The parent preserves a cooperative terminal path first, then escalates only
/// when the child fails to leave after its bounded grace periods.
#[cfg(unix)]
fn reap_native_execution_child(
    child: &mut std::process::Child,
    wait: std::time::Duration,
) -> Result<ReapedNativeChild> {
    if let Some(status) = wait_for_native_execution_child(child, wait, "wait for")? {
        return Ok(ReapedNativeChild {
            status,
            escalated: false,
        });
    }

    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    // The process can exit after the first deadline but before this signal;
    // the following bounded wait remains the authority for reaping it.
    let _ = kill(Pid::from_raw(child.id() as i32), Signal::SIGTERM);

    if let Some(status) =
        wait_for_native_execution_child(child, wait, "wait for after termination")?
    {
        return Ok(ReapedNativeChild {
            status,
            escalated: true,
        });
    }

    let _ = child.kill();
    let status = wait_for_native_execution_child(child, wait, "wait for after forced termination")?
        .context("native execution child did not exit after forced termination")?;
    Ok(ReapedNativeChild {
        status,
        escalated: true,
    })
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn sent_typed_cancel_remains_healthy_until_a_later_terminal() {
    let mut command = if cfg!(windows) {
        let mut command = std::process::Command::new("cmd.exe");
        command.args(["/D", "/Q", "/C", "set /p frame="]);
        command
    } else {
        let mut command = std::process::Command::new("sh");
        command.args(["-c", "read frame"]);
        command
    };
    let mut child = command
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn control fixture");
    let stdin = child.stdin.take().expect("control fixture stdin");
    let (interrupt, interrupt_rx) = std::sync::mpsc::channel();
    let mut writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        interrupt.clone(),
        progress_discarding_notices(),
    );
    let (event_sender, event_receiver) = terminal_channel();
    interrupt
        .send(CancelWriterSignal::Interrupt)
        .expect("send typed cancellation");
    std::thread::sleep(std::time::Duration::from_millis(100));
    writer.poll_failure().expect("observe successful writer");
    std::thread::sleep(std::time::Duration::from_millis(100));
    writer
        .poll_failure()
        .expect("retain successful writer after another supervision poll");
    event_sender
        .send(Ok(terminal_for_test(false)))
        .expect("send delayed terminal");
    wait_for_native_terminal_or_writer_failure(
        &event_receiver,
        &mut writer,
        None,
        &AtomicBool::new(false),
        &AtomicU64::new(0),
        || false,
    )
    .expect("accept terminal after sent cancel");
    assert!(child.wait().expect("wait control fixture").success());
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn failed_typed_cancel_unblocks_the_terminal_wait_and_reaps_the_child() {
    let mut child = std::process::Command::new("sh")
        .args(["-c", "printf ready; while :; do :; done"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn closed-stdin fixture");
    let mut ready = [0_u8; 5];
    child
        .stdout
        .take()
        .expect("open closed-stdin fixture stdout")
        .read_exact(&mut ready)
        .expect("wait for closed-stdin fixture readiness");
    assert_eq!(&ready, b"ready");

    // The cancel write must fail deterministically: dropping the read end
    // here leaves no reader in any process, so `write_all` gets EPIPE.
    // Letting the child close its own stdin raced under full-suite load —
    // a concurrent spawn could inherit the read end first, the write then
    // succeeded, and the terminal wait looped forever.
    let (read_end, write_end) = cloexec_pipe();
    drop(read_end);
    let stdin = std::process::ChildStdin::from(write_end);
    let (interrupt, interrupt_rx) = std::sync::mpsc::channel();
    let mut writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        interrupt.clone(),
        progress_discarding_notices(),
    );
    let (event_sender, event_receiver) = terminal_channel();
    interrupt
        .send(CancelWriterSignal::Interrupt)
        .expect("request typed cancellation");
    let started = std::time::Instant::now();
    let error = wait_for_native_terminal_or_writer_failure(
        &event_receiver,
        &mut writer,
        None,
        &AtomicBool::new(false),
        &AtomicU64::new(0),
        || false,
    )
    .expect_err("closed control stdin must abort the terminal wait");
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
    assert!(
        error
            .to_string()
            .contains("write native interrupt cancel control")
    );
    drop(event_sender);
    reap_native_execution_child(&mut child, std::time::Duration::from_millis(25))
        .expect("reap closed-stdin fixture");
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn signal_first_broken_cancel_pipe_preserves_confirmed_terminal() {
    let (read_end, write_end) = cloexec_pipe();
    drop(read_end);
    let stdin = std::process::ChildStdin::from(write_end);
    let (interrupt, interrupt_rx) = std::sync::mpsc::channel();
    // Signal is already queued before the writer can run.
    interrupt.send(CancelWriterSignal::Interrupt).unwrap();
    let mut writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        interrupt.clone(),
        Arc::new(RunProgress::new(UiType::None, 1.0)),
    );
    let (events, receiver) = terminal_channel();
    let producer = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(150));
        events.send(Ok(terminal_for_test(true))).unwrap();
    });
    let terminal = wait_for_native_terminal_or_writer_failure(
        &receiver,
        &mut writer,
        None,
        &AtomicBool::new(false),
        &AtomicU64::new(0),
        || true,
    )
    .unwrap();
    assert!(terminal.cancelled());
    assert!(!writer.stop_and_join().unwrap());
    producer.join().unwrap();
}

/// The parent's stop notice must wake the writer at once instead of waiting
/// for the control-drain interval to expire. The writer blocks on a typed
/// signal channel, so `Stop` is a message rather than a flag polled after a
/// timeout. A poll would make this join take the remainder of the current
/// 50 ms interval; the bound here is well under that.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn stop_notice_wakes_the_cancel_writer_without_waiting_for_the_control_interval() {
    let mut child = std::process::Command::new("sh")
        .args(["-c", "read frame || true"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn control fixture");
    let stdin = child.stdin.take().expect("control fixture stdin");
    let (interrupt, interrupt_rx) = std::sync::mpsc::channel();
    let writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        interrupt.clone(),
        progress_discarding_notices(),
    );
    // Let the writer reach its blocking wait. The control interval is 50 ms,
    // so a 10 ms head start would leave roughly 40 ms of a poll outstanding.
    std::thread::sleep(std::time::Duration::from_millis(10));
    let started = std::time::Instant::now();
    assert!(
        !writer.stop_and_join().expect("join stopped writer"),
        "a stop notice alone must not write a cancel frame"
    );
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(25),
        "stop must wake the writer, not wait out the control interval: {elapsed:?}"
    );
    assert!(child.wait().expect("wait control fixture").success());
}

/// Dropping the writer is a shutdown path too: it must stop and join without
/// waiting out the control interval, and without writing a cancel frame the
/// parent never asked for.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn dropping_the_cancel_writer_joins_without_sending_a_cancel() {
    let mut child = std::process::Command::new("sh")
        .args(["-c", "read frame || true"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn control fixture");
    let stdin = child.stdin.take().expect("control fixture stdin");
    let (interrupt, interrupt_rx) = std::sync::mpsc::channel();
    let writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        interrupt.clone(),
        progress_discarding_notices(),
    );
    std::thread::sleep(std::time::Duration::from_millis(10));
    let started = std::time::Instant::now();
    drop(writer);
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(25),
        "drop must wake the writer, not wait out the control interval: {elapsed:?}"
    );
    // The writer owned stdin; dropping it gives the fixture EOF.
    assert!(child.wait().expect("wait control fixture").success());
}

/// A signal queued before the stop notice is still a real frontend command.
/// The signal channel is FIFO, so the interrupt reaches the writer first and
/// the writer forwards exactly one typed cancel.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn interrupt_queued_before_stop_is_still_forwarded() {
    let mut child = std::process::Command::new("sh")
        .args(["-c", "read frame; printf '%s' \"$frame\""])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn control fixture");
    let stdin = child.stdin.take().expect("control fixture stdin");
    let (interrupt, interrupt_rx) = std::sync::mpsc::channel();
    let writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        interrupt.clone(),
        progress_discarding_notices(),
    );
    interrupt
        .send(CancelWriterSignal::Interrupt)
        .expect("queue first interrupt");
    interrupt
        .send(CancelWriterSignal::Stop)
        .expect("queue stop after the interrupt");
    assert!(
        writer.stop_and_join().expect("join control writer"),
        "an interrupt queued before stop must still be forwarded"
    );
    let mut frame = String::new();
    child
        .stdout
        .take()
        .expect("control fixture stdout")
        .read_to_string(&mut frame)
        .expect("read control fixture stdout");
    assert!(child.wait().expect("wait control fixture").success());
    let control: serde_json::Value = serde_json::from_str(&frame).expect("decode control frame");
    assert_eq!(control["command_id"], "native-profile-interrupt-cancel");
    assert_eq!(control["command"]["type"], "cancel");
}

/// The control-drain timeout keeps the writer alive and healthy; it bounds
/// presentation latency only and must never become a shutdown deadline.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn control_interval_timeout_keeps_the_writer_healthy() {
    let mut child = std::process::Command::new("sh")
        .args(["-c", "read frame || true"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn control fixture");
    let stdin = child.stdin.take().expect("control fixture stdin");
    let (interrupt, interrupt_rx) = std::sync::mpsc::channel();
    let mut writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        interrupt.clone(),
        progress_discarding_notices(),
    );
    // Span at least two control intervals with no signal: every timeout must
    // loop rather than end the writer.
    std::thread::sleep(std::time::Duration::from_millis(120));
    writer
        .poll_failure()
        .expect("writer stays healthy across control intervals");
    assert!(!writer.stop_and_join().expect("join after intervals"));
    assert!(child.wait().expect("wait control fixture").success());
}

/// A writer whose control pipe is already closed must surface the failure from
/// the join instead of hanging or reporting a sent cancel.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn closed_control_pipe_fails_the_cancel_writer_join() {
    let (read_end, write_end) = cloexec_pipe();
    drop(read_end);
    let stdin = std::process::ChildStdin::from(write_end);
    let (interrupt, interrupt_rx) = std::sync::mpsc::channel();
    let writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        interrupt.clone(),
        progress_discarding_notices(),
    );
    interrupt
        .send(CancelWriterSignal::Interrupt)
        .expect("request typed cancellation");
    let error = writer
        .stop_and_join()
        .expect_err("a closed control pipe must fail the join");
    assert!(
        error
            .to_string()
            .contains("write native interrupt cancel control"),
        "{error}"
    );
}

/// Characterises the parent's event-reader stop contract, not the event
/// writer's terminal delivery: this is the property that a reader must end when
/// `stop` is set even though its pipe never reaches EOF), and it says nothing
/// about whether the child's terminal frame was written. It lives in the serial
/// real-clock tier with its siblings in this file, and is registered in
/// `profile_supervision_unix_suites` so the tier actually runs it.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn the_event_reader_ends_when_stop_is_set_though_the_pipe_stays_open() {
    // The contract E2a's parent depends on: a reader whose pipe is still held
    // open -- by a descendant, so it never reaches EOF -- must still end once
    // `stop` is set. If this ever hangs, the parent's bounded reap reports
    // `native event reader did not stop after child exit`.
    let (read_end, write_end) = cloexec_pipe();
    set_native_pipe_nonblocking(&read_end).expect("set fixture read end nonblocking");
    let mut writer = std::fs::File::from(write_end);
    // A partial frame with no newline, so the reader is mid-frame rather than
    // parked on a frame boundary when `stop` lands.
    writer
        .write_all(b"{\"protocol_version\":2,\"event\":\"run_started\"")
        .expect("write partial frame");

    let stop = Arc::new(AtomicBool::new(false));
    let stop_for_reader = Arc::clone(&stop);
    let reader = std::thread::spawn(move || {
        consume_run_events(
            std::fs::File::from(read_end),
            "bm-1",
            &AtomicBool::new(false),
            &stop_for_reader,
            &RunProgress::new(UiType::None, 1.0),
            None,
            &SecretSnapshot::default(),
        )
    });

    std::thread::sleep(std::time::Duration::from_millis(100));
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    let started = std::time::Instant::now();
    let outcome = reader.join().expect("reader thread does not panic");
    let elapsed = started.elapsed();
    // The write end is deliberately still open here: no EOF is coming.
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "the reader must honour stop within its poll interval, took {elapsed:?}"
    );
    assert!(
        outcome.is_err(),
        "a stream stopped before its terminal is not a successful run"
    );
    drop(writer);
}

/// Characterises the production reap path that sets `reader_stop` -- the E2a
/// contract, not the event writer's terminal delivery. The tests above pass
/// `child: None`, which skips that path entirely; this is the idle half of
/// its coverage (the progressing half follows), registered in
/// `profile_supervision_unix_suites` so the serial real-clock tier actually
/// runs it. It is not evidence for whether a child's terminal frame was
/// written.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn an_exited_child_with_a_silent_reader_sets_reader_stop_and_fails_bounded() {
    // The tests above pass `child: None`, which skips the production reap path
    // entirely -- `reader_stop` is only ever set inside it. This drives that
    // path: the direct child exits, the reader never
    // delivers a terminal, and the wait must bound itself, set the flag, and
    // report the reader rather than blocking forever.
    let mut child = std::process::Command::new("sh")
        .args(["-c", "exit 0"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn exited fixture");
    let (_interrupt, interrupt_rx) = std::sync::mpsc::channel();
    let stdin = child.stdin.take().expect("exited fixture stdin");
    let mut writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        _interrupt,
        progress_discarding_notices(),
    );
    let (_event_sender, event_receiver) = terminal_channel();
    let reader_stop = AtomicBool::new(false);
    // Mirror the production call site: the drain observes the direct child's
    // exit and must disarm this slot in the same fenced step.
    let child_pid = aiperf::signals::ChildPid::default();
    child_pid.set(child.id());
    let started = std::time::Instant::now();
    let error = wait_for_native_terminal_or_writer_failure(
        &event_receiver,
        &mut writer,
        Some((&mut child, &child_pid)),
        &reader_stop,
        &AtomicU64::new(0),
        || false,
    )
    .expect_err("a silent reader must not be accepted as a terminal");
    assert!(
        error.to_string().contains("did not stop after child exit"),
        "{error}"
    );
    assert!(
        reader_stop.load(std::sync::atomic::Ordering::SeqCst),
        "the reap path must set reader_stop"
    );
    // Two CHILD_REAP_WAIT (5s) windows: one to observe the exit, one to bound
    // the reader. Generous upper bound to absorb scheduling jitter.
    assert!(
        started.elapsed() < std::time::Duration::from_secs(30),
        "the wait must bound itself, took {:?}",
        started.elapsed()
    );
}

/// The E2a progress half: an exited child whose reader is still delivering
/// frames is draining, not wedged. The supervisor must keep waiting past the
/// fixed idle grace while the reader makes progress -- force-stopping it
/// would discard a completed run's terminal, the exact "native event reader
/// did not stop after child exit" nightly class on loaded hosts. Registered
/// in `profile_supervision_unix_suites` so the serial real-clock tier runs it.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn an_exited_child_with_a_progressing_reader_is_not_force_stopped() {
    let mut child = std::process::Command::new("sh")
        .args(["-c", "exit 0"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn exited fixture");
    let (_interrupt, interrupt_rx) = std::sync::mpsc::channel();
    let stdin = child.stdin.take().expect("exited fixture stdin");
    let mut writer = spawn_native_cancel_writer(
        stdin,
        interrupt_rx,
        _interrupt,
        progress_discarding_notices(),
    );
    let (event_sender, event_receiver) = terminal_channel();
    let reader_stop = AtomicBool::new(false);
    let reader_activity = Arc::new(AtomicU64::new(0));
    // Mirror the production call site: the drain observes the direct child's
    // exit and must disarm this slot in the same fenced step.
    let child_pid = aiperf::signals::ChildPid::default();
    child_pid.set(child.id());
    // The terminal lands past a fixed 5s + 5s reap window, but the
    // reader reports progress once a second until then: every idle-grace
    // window sees movement, so the wait must extend instead of stopping.
    // The clock starts before the spawn: the producer's own timeline must
    // never run ahead of the assertion's baseline.
    let started = std::time::Instant::now();
    let producer = {
        let reader_activity = Arc::clone(&reader_activity);
        std::thread::spawn(move || {
            for _ in 0..12 {
                std::thread::sleep(std::time::Duration::from_secs(1));
                reader_activity.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            event_sender
                .send(Ok(terminal_for_test(false)))
                .expect("send delayed terminal");
        })
    };
    let terminal = wait_for_native_terminal_or_writer_failure(
        &event_receiver,
        &mut writer,
        Some((&mut child, &child_pid)),
        &reader_stop,
        &reader_activity,
        || false,
    )
    .expect("a progressing reader's terminal must be accepted");
    assert!(!terminal.cancelled());
    producer.join().expect("producer thread does not panic");
    assert!(
        started.elapsed() >= std::time::Duration::from_secs(12),
        "the wait must track reader progress past the fixed grace, took {:?}",
        started.elapsed()
    );
    assert!(
        !reader_stop.load(std::sync::atomic::Ordering::SeqCst),
        "a progressing reader must never be force-stopped"
    );
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn parent_reaper_terminates_a_child_that_misses_its_terminal_wait() {
    let mut child = std::process::Command::new("sh")
        .args([
            "-c",
            "trap 'exit 42' TERM; printf ready; while :; do :; done",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn termination fixture");
    let mut ready = [0_u8; 5];
    child
        .stdout
        .take()
        .expect("open termination fixture stdout")
        .read_exact(&mut ready)
        .expect("wait for termination fixture trap");
    assert_eq!(&ready, b"ready");

    let reaped = reap_native_execution_child(&mut child, std::time::Duration::from_millis(25))
        .expect("reap termination fixture");
    assert!(reaped.escalated);
    assert_eq!(reaped.status.code(), Some(42));
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn escalated_post_terminal_reap_rejects_failed_and_cancelled_terminals() {
    let mut child = std::process::Command::new("sh")
        .args(["-c", "trap '' TERM; while :; do :; done"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn stuck fixture");
    let reaped = reap_native_execution_child(&mut child, std::time::Duration::from_millis(25))
        .expect("reap stuck fixture");
    assert!(reaped.escalated);
    assert!(validate_native_terminal_exit(&terminal_for_test(false), &reaped).is_err());
    assert!(validate_native_terminal_exit(&terminal_for_test(true), &reaped).is_err());
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn terminal_exit_code_must_match_the_typed_outcome() {
    let mut child = std::process::Command::new("sh")
        .args(["-c", "exit 2"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn exit fixture");
    let reaped = reap_native_execution_child(&mut child, std::time::Duration::from_millis(25))
        .expect("reap exit fixture");
    assert!(!reaped.escalated);
    assert!(validate_native_terminal_exit(&terminal_for_test(true), &reaped).is_err());
}

#[cfg(unix)]
#[test]
fn detached_stderr_capture_keeps_late_output_in_its_own_trial_log() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let first_log = artifacts.path().join("first/logs/aiperf.log");
    let second_log = artifacts.path().join("second/logs/aiperf.log");
    std::fs::create_dir_all(first_log.parent().expect("first log parent"))
        .expect("create first log parent");
    std::fs::create_dir_all(second_log.parent().expect("second log parent"))
        .expect("create second log parent");

    let mut first_child = std::process::Command::new("sh")
        .args(["-c", "(sleep 0.1; printf first-late >&2) & exit 0"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn first inherited stderr fixture");
    let first_stderr = first_child
        .stderr
        .take()
        .expect("open first fixture stderr");
    set_native_pipe_nonblocking(&first_stderr).expect("set first fixture stderr nonblocking");
    let first_capture = spawn_native_stderr_capture(
        first_stderr,
        Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&first_log)
                .expect("open first log"),
        ),
        Arc::new(RunProgress::new(UiType::Simple, 1.0)),
        SecretSnapshot::default(),
    );
    reap_native_execution_child(&mut first_child, std::time::Duration::from_millis(25))
        .expect("reap first fixture");
    let mut second_child = std::process::Command::new("sh")
        .args(["-c", "printf second >&2"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn second stderr fixture");
    let second_stderr = second_child
        .stderr
        .take()
        .expect("open second fixture stderr");
    set_native_pipe_nonblocking(&second_stderr).expect("set second fixture stderr nonblocking");
    let second_capture = spawn_native_stderr_capture(
        second_stderr,
        Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&second_log)
                .expect("open second log"),
        ),
        Arc::new(RunProgress::new(UiType::Simple, 1.0)),
        SecretSnapshot::default(),
    );
    reap_native_execution_child(&mut second_child, std::time::Duration::from_millis(25))
        .expect("reap second fixture");
    second_capture
        .finish(std::time::Duration::from_secs(1))
        .expect("capture second stderr");
    first_capture
        .finish(std::time::Duration::from_secs(1))
        .expect("capture late first stderr");

    assert_eq!(
        std::fs::read(&first_log).expect("read first log"),
        b"first-late"
    );
    assert_eq!(
        std::fs::read(&second_log).expect("read second log"),
        b"second"
    );
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn stderr_capture_does_not_wait_for_a_descendant_holding_the_pipe() {
    let mut child = std::process::Command::new("sh")
        .args(["-c", "sleep 1 >&2 & exit 0"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn inherited stderr fixture");
    let stderr = child.stderr.take().expect("open fixture stderr");
    set_native_pipe_nonblocking(&stderr).expect("set fixture stderr nonblocking");
    let stderr_capture = spawn_native_stderr_capture(
        stderr,
        None,
        Arc::new(RunProgress::new(UiType::Simple, 1.0)),
        SecretSnapshot::default(),
    );
    let reaped = reap_native_execution_child(&mut child, std::time::Duration::from_millis(25))
        .expect("reap inherited stderr fixture");
    assert!(!reaped.escalated);
    assert!(matches!(
        stderr_capture.finish(std::time::Duration::from_millis(25)),
        Err(NativeStderrCaptureError::TimedOut)
    ));
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn stderr_capture_timeout_reclaims_each_trial_reader() {
    let started = std::time::Instant::now();
    for _ in 0..3 {
        let mut child = std::process::Command::new("sh")
            .args(["-c", "sleep 1 >&2 & exit 0"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn inherited stderr fixture");
        let stderr = child.stderr.take().expect("open fixture stderr");
        set_native_pipe_nonblocking(&stderr).expect("set fixture stderr nonblocking");
        let stderr_capture = spawn_native_stderr_capture(
            stderr,
            None,
            Arc::new(RunProgress::new(UiType::Simple, 1.0)),
            SecretSnapshot::default(),
        );
        reap_native_execution_child(&mut child, std::time::Duration::from_millis(25))
            .expect("reap inherited stderr fixture");
        assert!(matches!(
            stderr_capture.finish(std::time::Duration::from_millis(25)),
            Err(NativeStderrCaptureError::TimedOut)
        ));
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(1));
}

#[cfg(windows)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn windows_stderr_capture_timeout_reclaims_reader_with_open_writer() {
    let mut child = std::process::Command::new("ping")
        .args(["-n", "10", "127.0.0.1"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn open-pipe fixture");
    let stderr = child.stderr.take().expect("open fixture stderr");
    let capture = spawn_native_stderr_capture(
        stderr,
        None,
        Arc::new(RunProgress::new(UiType::Simple, 1.0)),
        SecretSnapshot::default(),
    );
    let started = std::time::Instant::now();
    let result = capture.finish(std::time::Duration::from_millis(50));
    let _ = child.kill();
    let _ = child.wait();
    assert!(matches!(result, Err(NativeStderrCaptureError::TimedOut)));
    assert!(started.elapsed() < std::time::Duration::from_secs(2));
}

#[test]
fn native_stderr_slow_consumer_drains_burst_before_summary_ack() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::native_stderr_slow_consumer_drains_burst_before_summary_ack"
        ),
        &[],
    ) {
        return;
    }
    struct GatedSink {
        bytes: Vec<u8>,
        release: std::sync::mpsc::Receiver<()>,
    }
    impl Write for GatedSink {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.bytes.is_empty() {
                // Hold the first write until the console channel is provably full,
                // rather than hoping a 1ms sleep creates consumer backpressure.
                self.release
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .expect("release console sink after filling the channel");
            }
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let (release, gate) = std::sync::mpsc::channel();
    let (full, filled) = std::sync::mpsc::channel();
    let (sender, receiver) = std::sync::mpsc::sync_channel(32);
    let consumer = std::thread::spawn(move || {
        let mut stdout = GatedSink {
            bytes: Vec::new(),
            release: gate,
        };
        let mut stderr = Vec::new();
        forward_child_console_records(
            receiver,
            &AtomicBool::new(false),
            &RunProgress::new(UiType::None, 1.0),
            Some(&mut stdout),
            Some(&mut stderr),
        );
        (stdout.bytes, stderr)
    });
    let producer = std::thread::spawn(move || {
        for index in 0..128 {
            sender
                .send(format!("12:34:56.789 INFO     record {index} (profile.rs:1)\n").into_bytes())
                .unwrap();
            if index == 32 {
                // One record is held in write(); the other 32 fill the channel.
                full.send(()).unwrap();
            }
        }
    });
    filled
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("producer fills the console channel while the sink is parked");
    assert!(
        !producer.is_finished(),
        "gated sink must backpressure the burst"
    );
    assert!(
        !consumer.is_finished(),
        "gated sink must delay the drain acknowledgement"
    );
    release.send(()).unwrap();
    producer.join().unwrap();
    let (mut stdout, stderr) = consumer.join().unwrap();
    stdout.extend_from_slice(b"SUMMARY\n");
    let text = String::from_utf8(stdout).unwrap();
    assert_eq!(text.matches("INFO").count(), 128);
    assert!(text.find("record 127").unwrap() < text.find("SUMMARY").unwrap());
    assert!(stderr.is_empty());
}

#[test]
fn native_child_stderr_log_opens_and_appends_a_regular_file() {
    let artifact = tempfile::tempdir().unwrap();
    let log_path = artifact.path().join("logs/aiperf.log");

    let mut log = open_native_child_stderr_log(artifact.path()).expect("create child log");
    log.write_all(b"first\n").unwrap();
    drop(log);
    let mut log = open_native_child_stderr_log(artifact.path()).expect("reopen child log");
    log.write_all(b"second\n").unwrap();
    drop(log);

    assert_eq!(
        std::fs::read_to_string(log_path).unwrap(),
        "first\nsecond\n"
    );
}

#[cfg(unix)]
#[test]
fn native_child_stderr_log_follows_a_symlinked_artifact_root() {
    use std::os::unix::fs::symlink;

    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("target");
    std::fs::create_dir(&target).unwrap();
    let alias = parent.path().join("alias");
    symlink(&target, &alias).unwrap();

    let mut log =
        open_native_child_stderr_log(&alias).expect("create child log through the root alias");
    log.write_all(b"through-alias\n").unwrap();
    drop(log);

    assert_eq!(
        std::fs::read_to_string(target.join("logs/aiperf.log")).unwrap(),
        "through-alias\n"
    );
}

#[cfg(unix)]
#[test]
fn native_child_stderr_log_refuses_a_symlinked_log_directory() {
    use std::os::unix::fs::symlink;

    let artifact = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let outside_log = outside.path().join("aiperf.log");
    std::fs::write(&outside_log, b"outside\n").unwrap();
    symlink(outside.path(), artifact.path().join("logs")).unwrap();

    assert!(open_native_child_stderr_log(artifact.path()).is_none());
    assert_eq!(std::fs::read(&outside_log).unwrap(), b"outside\n");
}

#[cfg(unix)]
#[test]
fn native_child_stderr_log_refuses_a_symlinked_log_file() {
    use std::os::unix::fs::symlink;

    let artifact = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let outside_log = outside.path().join("outside.log");
    std::fs::write(&outside_log, b"outside\n").unwrap();
    std::fs::create_dir(artifact.path().join("logs")).unwrap();
    symlink(&outside_log, artifact.path().join("logs/aiperf.log")).unwrap();

    assert!(open_native_child_stderr_log(artifact.path()).is_none());
    assert_eq!(std::fs::read(&outside_log).unwrap(), b"outside\n");
}

#[cfg(unix)]
#[test]
fn native_profile_parent_and_child_logs_refuse_preplanted_symlinks_in_order() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::native_profile_parent_and_child_logs_refuse_preplanted_symlinks_in_order"
        ),
        &[(aiperf::logging::LOG_ENV, Some("info"))],
    ) {
        return;
    }
    use std::os::unix::fs::symlink;

    aiperf::logging::init(&["profile".to_owned()]);
    for symlink_directory in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let artifact = root.path().join("artifact");
        let outside = root.path().join("outside");
        std::fs::create_dir(&artifact).unwrap();
        std::fs::create_dir(&outside).unwrap();
        let outside_log = outside.join("aiperf.log");
        std::fs::write(&outside_log, b"outside\n").unwrap();
        if symlink_directory {
            symlink(&outside, artifact.join("logs")).unwrap();
        } else {
            std::fs::create_dir(artifact.join("logs")).unwrap();
            symlink(&outside_log, artifact.join("logs/aiperf.log")).unwrap();
        }

        // Match run_native_request's actual order: the parent binds and writes
        // SystemStarting before the native child stderr sink is opened.
        aiperf::logging::set_log_file(&artifact);
        aiperf_core::oracle_log!(aiperf_core::model::report::oracle_log::system::SystemStarting);
        assert_eq!(
            std::fs::read(&outside_log).unwrap(),
            b"outside\n",
            "parent sink followed symlink_directory={symlink_directory}"
        );

        assert!(
            open_native_child_stderr_log(&artifact).is_none(),
            "child sink followed symlink_directory={symlink_directory}"
        );
        assert_eq!(
            std::fs::read(&outside_log).unwrap(),
            b"outside\n",
            "child sink modified symlink_directory={symlink_directory} target"
        );
    }
}

/// A matrix leaf's failed log rebind must not divert that leaf's diagnostics
/// into the previous leaf's log.
///
/// Leaves execute serially and each rebinds the sink to its own root, so the
/// failure path is the supervision boundary itself, not only the sink: leaf 2's
/// records must never be attributed to leaf 1.
#[cfg(unix)]
#[test]
fn failed_leaf_log_rebind_keeps_the_previous_leaf_log_clean() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::failed_leaf_log_rebind_keeps_the_previous_leaf_log_clean"
        ),
        &[(aiperf::logging::LOG_ENV, Some("info"))],
    ) {
        return;
    }
    use std::os::unix::fs::symlink;

    aiperf::logging::init(&["profile".to_owned()]);
    let root = tempfile::tempdir().unwrap();
    let first_leaf = root.path().join("cell-0001");
    std::fs::create_dir(&first_leaf).unwrap();
    aiperf::logging::set_log_file(&first_leaf);
    tracing::info!("leaf-one-diagnostic");

    // The second leaf's root exists, but its `logs` entry is a link the pinned
    // open refuses, so the rebind fails.
    let second_leaf = root.path().join("cell-0002");
    std::fs::create_dir(&second_leaf).unwrap();
    let elsewhere = root.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    symlink(&elsewhere, second_leaf.join("logs")).unwrap();
    aiperf::logging::set_log_file(&second_leaf);
    tracing::info!("leaf-two-diagnostic");

    let first_log =
        std::fs::read_to_string(first_leaf.join("logs/aiperf.log")).expect("first leaf log");
    assert!(first_log.contains("leaf-one-diagnostic"), "{first_log}");
    assert!(
        !first_log.contains("leaf-two-diagnostic"),
        "leaf two's diagnostics were appended to leaf one's log: {first_log}"
    );
    assert!(
        !elsewhere.join("aiperf.log").exists(),
        "the refused link's target must not receive any leaf log"
    );
}

#[cfg(unix)]
#[test]
fn native_terminal_failure_late_stderr_source_fixture() {
    if std::env::var("TEST_NATIVE_TERMINAL_LATE_STDERR_SOURCE").as_deref() != Ok("1") {
        return;
    }
    aiperf::logging::init(&["--execute-v2".to_owned()]);
    // The parent decodes the terminal before releasing this explicit gate.
    let mut release = [0];
    std::io::stdin().read_exact(&mut release).unwrap();
    assert_eq!(release, [1]);
    tracing::info!("late child selection summary");
}

#[cfg(unix)]
#[test]
fn native_terminal_failure_late_stderr_fixture() {
    let Some(artifact) = std::env::var_os("TEST_NATIVE_TERMINAL_LATE_STDERR_ARTIFACT") else {
        return;
    };
    let artifact = PathBuf::from(artifact);
    aiperf::logging::init(&["profile".to_owned()]);
    aiperf::logging::set_log_file(&artifact);
    open_bootstrap();
    let bootstrap = std::env::var("TEST_NATIVE_TERMINAL_BOOTSTRAP").unwrap();
    match bootstrap.as_str() {
        "open" => {}
        "closed" => handoff_bootstrap(),
        _ => panic!("unknown bootstrap fixture mode"),
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "profile_native_supervision::native_terminal_failure_late_stderr_source_fixture",
            "--nocapture",
        ])
        .env("TEST_NATIVE_TERMINAL_LATE_STDERR_SOURCE", "1")
        .env_remove("TEST_NATIVE_TERMINAL_LATE_STDERR_ARTIFACT")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let stderr = child.stderr.take().unwrap();
    set_native_pipe_nonblocking(&stderr).unwrap();
    let capture = spawn_native_stderr_capture(
        stderr,
        open_native_child_stderr_log(&artifact),
        Arc::new(RunProgress::new(UiType::None, 1.0)),
        SecretSnapshot::default(),
    );
    let event = json!({
        "protocol_version": 2, "sequence": 1, "event": "run_terminal",
        "success": false, "outcome": "failed", "stage": "preparation",
        "errors": [{"code": "preparation_failed", "message": "late stderr rejection"}]
    });
    let terminal = consume_run_events(
        std::io::Cursor::new(format!("{event}\n")),
        "test",
        &AtomicBool::new(false),
        &AtomicBool::new(false),
        &RunProgress::new(UiType::None, 1.0),
        None,
        &SecretSnapshot::default(),
    )
    .unwrap();
    let log_path = artifact.join("logs/aiperf.log");
    let before = std::fs::read_to_string(&log_path).unwrap();
    let was_published_early = before.contains("AIPerf run failed");
    assert!(!before.contains("late child selection summary"));
    child.stdin.take().unwrap().write_all(&[1]).unwrap();
    let reaped =
        reap_native_execution_child(&mut child, std::time::Duration::from_secs(2)).unwrap();
    assert!(reaped.status.success());
    capture.finish(std::time::Duration::from_secs(2)).unwrap();
    // Exercise the production post-reap/post-drain publication and handoff.
    finish_native_terminal_logging(Some(&terminal));
    assert!(
        !was_published_early,
        "failure published before child stderr drain: {before}"
    );
}

#[cfg(unix)]
#[test]
fn native_terminal_failure_follows_late_child_stderr_on_console_and_file() {
    for bootstrap in ["open", "closed"] {
        let directory = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "profile_native_supervision::native_terminal_failure_late_stderr_fixture",
                "--nocapture",
            ])
            .env(
                "TEST_NATIVE_TERMINAL_LATE_STDERR_ARTIFACT",
                directory.path(),
            )
            .env("TEST_NATIVE_TERMINAL_BOOTSTRAP", bootstrap)
            .env_remove("TEST_NATIVE_TERMINAL_LATE_STDERR_SOURCE")
            .env(aiperf::logging::LOG_ENV, "info")
            .env("PYTHONIOENCODING", "utf-8")
            .env("NO_COLOR", "1")
            .env("CLICOLOR_FORCE", "0")
            .output()
            .unwrap();
        assert!(output.status.success(), "{bootstrap}: {output:?}");
        let console = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        let file = std::fs::read_to_string(directory.path().join("logs/aiperf.log")).unwrap();
        let summary = "late child selection summary";
        let failure = "AIPerf run failed: preparation_failed: late stderr rejection";
        for (sink, text) in [("console", console), ("file", file)] {
            assert_eq!(
                text.matches(summary).count(),
                1,
                "{bootstrap}/{sink}: {text}"
            );
            assert_eq!(
                text.matches(failure).count(),
                1,
                "{bootstrap}/{sink}: {text}"
            );
            assert!(
                text.find(summary).unwrap() < text.find(failure).unwrap(),
                "{bootstrap}/{sink}: {text}"
            );
        }
        let expected_echoes = usize::from(bootstrap == "open");
        assert_eq!(
            stderr.matches(summary).count(),
            expected_echoes,
            "{bootstrap}: {stderr}"
        );
        assert_eq!(
            stderr.matches(failure).count(),
            expected_echoes,
            "{bootstrap}: {stderr}"
        );
        if bootstrap == "open" {
            assert!(
                stderr.find(summary).unwrap() < stderr.find(failure).unwrap(),
                "{stderr}"
            );
        }
    }
}

/// A pipe whose descriptors close on exec, so children spawned by
/// concurrently running tests cannot inherit (and keep open) the read end a
/// broken-pipe fixture drops.
#[cfg(unix)]
fn cloexec_pipe() -> (std::os::fd::OwnedFd, std::os::fd::OwnedFd) {
    use std::os::fd::FromRawFd;
    let mut fds = [0; 2];
    // SAFETY: `fds` has room for the two descriptors the call writes.
    #[cfg(target_os = "linux")]
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    #[cfg(not(target_os = "linux"))]
    let rc = {
        // SAFETY: as above; FD_CLOEXEC is set before the test spawns anything.
        let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
        for fd in fds {
            unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
        }
        rc
    };
    assert_eq!(rc, 0, "create cloexec pipe");
    // SAFETY: both descriptors were just created and are owned here.
    unsafe {
        (
            std::os::fd::OwnedFd::from_raw_fd(fds[0]),
            std::os::fd::OwnedFd::from_raw_fd(fds[1]),
        )
    }
}
