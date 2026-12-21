// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin access to actual private profile supervision owners.

use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::mpsc::{Receiver, Sender};
use std::time::Duration;

use aiperf_core::config::model::runtime::UiType;
use anyhow::Result;

pub use crate::signals::CancelWriterSignal;

/// Actual profile presentation state, without exposing its private owner.
pub struct RunProgress(Arc<super::RunProgress>);

impl RunProgress {
    /// Construct the owning presentation with caller-supplied policy.
    pub fn new(ui: UiType, update_interval: f64) -> Self {
        Self(Arc::new(super::RunProgress::new(ui, update_interval)))
    }
}

/// Actual secret snapshot used by the native reader.
#[derive(Default)]
pub struct SecretSnapshot(aiperf_workloads::resolve::options::config::template::SecretSnapshot);

/// Actual terminal facts, without exposing private presentation attachments.
#[derive(Debug)]
pub struct NativeTrialTerminal(super::NativeTrialTerminal);

impl NativeTrialTerminal {
    /// Construct terminal facts supplied by the caller, with no presentation attachments.
    pub fn new(exit_code: i32, expected_exit_code: i32, success: bool, cancelled: bool) -> Self {
        Self(super::NativeTrialTerminal {
            exit_code,
            expected_exit_code,
            success,
            cancelled,
            summary_observation: None,
            error: None,
            interrupted_code: None,
            no_profile_results: false,
            terminal_sequence: None,
            console_summary: None,
            failure_diagnostics: None,
            processing_diagnostics: Vec::new(),
            run_origin_utc_ns: None,
            incomplete_reason: None,
            fatal_errors: Vec::new(),
            runtime_submission_invalid_reasons: Vec::new(),
            reporting_failures: Vec::new(),
        })
    }

    /// Read the actual terminal classification.
    pub fn cancelled(&self) -> bool {
        self.0.cancelled
    }
}

/// Process exit observations supplied to the actual terminal validator.
pub struct ReapedNativeChild {
    /// Actual reaped process status.
    pub status: std::process::ExitStatus,
    /// Whether reaping required escalation.
    pub escalated: bool,
}

/// Sender for the actual owner's typed terminal channel.
pub struct TerminalSender(Sender<Result<super::NativeTrialTerminal>>);

/// Receiver for the actual owner's typed terminal channel.
pub struct TerminalReceiver(Receiver<Result<super::NativeTrialTerminal>>);

impl TerminalSender {
    /// Send caller-owned terminal evidence without changing its classification.
    pub fn send(&self, terminal: Result<NativeTrialTerminal>) -> Result<()> {
        self.0
            .send(terminal.map(|terminal| terminal.0))
            .map_err(|_| anyhow::anyhow!("terminal receiver disconnected"))
    }
}

/// Create a typed channel accepted by the actual supervision owner.
pub fn terminal_channel() -> (TerminalSender, TerminalReceiver) {
    let (sender, receiver) = std::sync::mpsc::channel();
    (TerminalSender(sender), TerminalReceiver(receiver))
}

/// Actual native cancel writer and its owned thread.
pub struct NativeCancelWriter(super::NativeCancelWriter);

impl NativeCancelWriter {
    /// Poll the actual writer result.
    pub fn poll_failure(&mut self) -> Result<()> {
        self.0.poll_failure()
    }

    /// Stop and join the actual writer.
    pub fn stop_and_join(self) -> Result<bool> {
        self.0.stop_and_join()
    }
}

/// Start the actual writer for the caller's child and typed signal channel.
pub fn spawn_native_cancel_writer(
    stdin: std::process::ChildStdin,
    signals: Receiver<CancelWriterSignal>,
    stop: Sender<CancelWriterSignal>,
    progress: Arc<RunProgress>,
) -> NativeCancelWriter {
    NativeCancelWriter(super::spawn_native_cancel_writer(
        stdin,
        signals,
        stop,
        progress.0.clone(),
    ))
}

/// Supervise the actual writer and terminal receiver.
///
/// `reader_stop` is the event reader's cancellation flag, supplied by the
/// caller exactly as the production owner requires it: the owner sets it when
/// the direct child has exited but a descendant still holds stdout, so bounded
/// drainage ends instead of waiting on a pipe that will never close. This
/// wrapper drives a caller-owned terminal channel rather than an event reader,
/// so it cannot supply the flag itself; callers that supervise a real reader
/// pass that reader's flag, matching `consume_run_events` and
/// `forward_child_console_records`.
///
/// `child` is the direct child together with its signal slot, exactly as the
/// production owner passes it, so the exit observation can disarm the slot in
/// the same fenced step and the pairing cannot be dropped at a call site.
pub fn wait_for_native_terminal_or_writer_failure(
    receiver: &TerminalReceiver,
    writer: &mut NativeCancelWriter,
    child: Option<(&mut std::process::Child, &crate::signals::ChildPid)>,
    reader_stop: &AtomicBool,
    reader_activity: &AtomicU64,
    signal_received: impl Fn() -> bool,
) -> Result<NativeTrialTerminal> {
    super::wait_for_native_terminal_or_writer_failure(
        &receiver.0,
        &mut writer.0,
        child,
        reader_stop,
        reader_activity,
        signal_received,
    )
    .map(NativeTrialTerminal)
}

/// Validate actual process exit observations against the supplied terminal.
pub fn validate_native_terminal_exit(
    terminal: &NativeTrialTerminal,
    reaped: &ReapedNativeChild,
) -> Result<i32> {
    super::validate_native_terminal_exit(
        &terminal.0,
        &super::ReapedNativeChild {
            status: reaped.status,
            escalated: reaped.escalated,
        },
    )
}

/// Native stderr reader failure observed from the actual owner.
#[derive(Debug)]
pub enum NativeStderrCaptureError {
    /// The grace period elapsed while a writer remained open.
    TimedOut,
    /// The reader disconnected without a result.
    Disconnected,
    /// The reader thread panicked.
    Panicked,
}

/// Actual cancellable native stderr reader.
pub struct NativeStderrCapture(super::NativeStderrCapture);

impl NativeStderrCapture {
    /// Finish the actual reader; these controls inspect completion, not captured bytes.
    pub fn finish(self, wait: Duration) -> std::result::Result<(), NativeStderrCaptureError> {
        self.0
            .finish(wait)
            .map(|_| ())
            .map_err(|error| match error {
                super::NativeStderrCaptureError::TimedOut => NativeStderrCaptureError::TimedOut,
                super::NativeStderrCaptureError::Disconnected => {
                    NativeStderrCaptureError::Disconnected
                }
                super::NativeStderrCaptureError::Panicked => NativeStderrCaptureError::Panicked,
            })
    }
}

/// Start the actual reader on the caller's child pipe and trial log.
pub fn spawn_native_stderr_capture(
    stderr: std::process::ChildStderr,
    log: Option<std::fs::File>,
    progress: Arc<RunProgress>,
    secrets: SecretSnapshot,
) -> NativeStderrCapture {
    NativeStderrCapture(super::spawn_native_stderr_capture(
        stderr,
        log,
        progress.0.clone(),
        secrets.0,
    ))
}

/// Set nonblocking mode on the actual owned pipe.
#[cfg(unix)]
pub fn set_native_pipe_nonblocking(pipe: &impl std::os::fd::AsRawFd) -> Result<()> {
    super::set_native_pipe_nonblocking(pipe)
}

/// Open the actual trial-owned stderr log sink.
pub fn open_native_child_stderr_log(artifact_dir: &Path) -> Option<std::fs::File> {
    super::open_native_child_stderr_log(artifact_dir)
}

/// Consume the actual native event stream without reconstructing its terminal.
///
/// Test-support entry point: presentation executes inline on the caller's
/// view (the production drainer's ordering without its thread), so the
/// caller's assertions observe every admitted event before return.
pub fn consume_run_events(
    stdout: impl Read,
    expected_benchmark_id: &str,
    interrupt_control_result_seen: &AtomicBool,
    stop: &AtomicBool,
    progress: &RunProgress,
    observer: Option<&dyn crate::live::observation::LiveObservation>,
    secrets: &SecretSnapshot,
) -> Result<NativeTrialTerminal> {
    let view = Arc::clone(&progress.0);
    let present = move |task: super::PresentationTask| task(&*view, observer);
    super::consume_run_events(
        stdout,
        expected_benchmark_id,
        interrupt_control_result_seen,
        stop,
        &AtomicU64::new(0),
        &present,
        &secrets.0,
    )
    .map(NativeTrialTerminal)
}

/// Forward the caller's actual console-record channel through the production owner.
pub fn forward_child_console_records<'a>(
    receiver: Receiver<Vec<u8>>,
    stop: &AtomicBool,
    progress: &RunProgress,
    stdout: Option<&'a mut dyn Write>,
    stderr: Option<&'a mut dyn Write>,
) -> bool {
    super::forward_child_console_records(receiver, stop, progress.0.as_ref(), stdout, stderr)
}

/// Publish the actual post-drain terminal log and bootstrap handoff.
pub fn finish_native_terminal_logging(terminal: Option<&NativeTrialTerminal>) {
    super::finish_native_terminal_logging(terminal.map(|terminal| &terminal.0));
}

/// Open the actual bootstrap echo owner.
pub fn open_bootstrap() {
    crate::logging::bootstrap::open();
}

/// Close the actual bootstrap echo owner.
pub fn handoff_bootstrap() {
    crate::logging::bootstrap::handoff();
}

#[cfg(test)]
mod tests {
    use super::NativeTrialTerminal;

    /// The test-util constructor must inventory every field of the owning
    /// typed terminal. This module is compiled only with `test-util` (the
    /// parent declares it under that feature), so a default-feature sweep never
    /// sees this constructor; the `--all-features` test and Clippy graphs do.
    /// Keeping the construction exercised here makes the adapter's field set a
    /// compile-time contract instead of a textual claim: adding, removing or
    /// renaming an owning field without updating this adapter fails the
    /// feature-gated build.
    #[test]
    fn constructor_builds_the_owning_typed_terminal() {
        let succeeded = NativeTrialTerminal::new(0, 0, true, false);
        assert!(!succeeded.cancelled());

        let cancelled = NativeTrialTerminal::new(130, 130, false, true);
        assert!(cancelled.cancelled());
    }
}
