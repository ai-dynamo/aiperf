// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The bounded stdin control-frame reader thread.
//!
//! Reads newline-delimited [`ControlV2`] frames from stdin (or, in tests,
//! any `BufRead`), applies each through the shared [`ControlAuthority`], and
//! queues the resulting `control_result` event for the stdout event writer.
//! A malformed or over-limit frame stops the loop immediately and returns a
//! typed outcome for the caller (the session driver) to translate into a
//! protocol failure; clean EOF is reported distinctly so the caller can
//! latch the same graceful cancellation a SIGINT would, without conflating
//! frontend disappearance with a protocol error.

use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use aiperf_core::clock::cancellation::CancelOutcome;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_core::protocol::runner_v2::event::ControlResultV2;
use aiperf_core::protocol::runner_v2::framing::{self, MAX_CONTROL_FRAME_BYTES};
use aiperf_core::protocol::runner_v2::{
    ControlCommandV2, ControlOutcomeV2, ControlRejectReasonV2, ControlV2, PROTOCOL_V2, RunEventV2,
};

use crate::kernel::event_writer::EventWriterHandle;
use crate::kernel::event_writer::Sequencer;

/// The run's live GPU telemetry publication switch, shared by the control
/// authority (which flips it on `enable_live_gpu_telemetry`) and the GPU
/// telemetry sidecar (which publishes `gpu_telemetry` while it is on).
#[derive(Debug)]
pub struct LiveGpuTelemetry {
    is_available: bool,
    is_enabled: AtomicBool,
}

impl LiveGpuTelemetry {
    /// A switch for a run that does (`is_available`) or does not collect GPU
    /// telemetry, optionally publishing from the start (realtime dashboard
    /// mode, or a dashboard UI, mirroring the oracle's forced realtime mode).
    #[must_use]
    pub fn new(is_available: bool, is_enabled_from_start: bool) -> Arc<Self> {
        Arc::new(Self {
            is_available,
            is_enabled: AtomicBool::new(is_available && is_enabled_from_start),
        })
    }

    /// A switch for a run without GPU telemetry.
    #[must_use]
    pub fn unavailable() -> Arc<Self> {
        Self::new(false, false)
    }

    /// Whether live publication is on.
    pub fn is_enabled(&self) -> bool {
        self.is_enabled.load(Ordering::SeqCst)
    }

    fn enable(&self) -> (ControlOutcomeV2, Option<ControlRejectReasonV2>) {
        if !self.is_available {
            return (
                ControlOutcomeV2::Rejected,
                Some(ControlRejectReasonV2::GpuTelemetryUnavailable),
            );
        }
        if self.is_enabled.swap(true, Ordering::SeqCst) {
            (ControlOutcomeV2::AlreadyApplied, None)
        } else {
            (ControlOutcomeV2::Accepted, None)
        }
    }
}

/// The engine's single decision point for every accepted or rejected
/// [`ControlV2`] command, sharing exactly one cancellation authority with
/// signal-driven and frontend-EOF-driven cancellation.
#[derive(Clone)]
pub struct ControlAuthority {
    cancellation: RunCancellation,
    terminal_started: Arc<AtomicBool>,
    command_in_flight: Arc<AtomicBool>,
    accepted_cancel_id: Arc<Mutex<Option<String>>>,
    live_gpu_telemetry: Arc<LiveGpuTelemetry>,
    memory_census_trigger:
        Option<Arc<aiperf_workloads::scheduling::memory_inventory::MemoryCensusTrigger>>,
}

impl ControlAuthority {
    /// Wrap an existing run-scoped cancellation source and the run's live
    /// GPU telemetry switch.
    #[must_use]
    pub fn new(cancellation: RunCancellation, live_gpu_telemetry: Arc<LiveGpuTelemetry>) -> Self {
        Self {
            cancellation,
            terminal_started: Arc::new(AtomicBool::new(false)),
            command_in_flight: Arc::new(AtomicBool::new(false)),
            accepted_cancel_id: Arc::new(Mutex::new(None)),
            live_gpu_telemetry,
            memory_census_trigger: None,
        }
    }

    /// Attach the run's on-demand census request cell (the same instance the
    /// engine's live publisher inputs carry). Without it, a
    /// `capture_memory_inventory` command is rejected as unavailable rather
    /// than silently dropped.
    #[must_use]
    pub fn with_memory_census_trigger(
        mut self,
        trigger: Arc<aiperf_workloads::scheduling::memory_inventory::MemoryCensusTrigger>,
    ) -> Self {
        self.memory_census_trigger = Some(trigger);
        self
    }

    /// Mark that terminal serialization has begun; every later command is rejected.
    pub fn begin_terminal(&self) {
        self.terminal_started.store(true, Ordering::SeqCst);
    }

    /// The first accepted typed cancellation's frontend command ID, if any.
    /// Signal and EOF cancellations leave this absent. The lock is shared with
    /// [`Self::apply`] so a cancellation waiter cannot observe the source's
    /// wakeup before the accepted ID is published.
    pub fn accepted_cancel_id(&self) -> Option<String> {
        self.accepted_cancel_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Apply one command, returning its outcome and rejection reason, if any.
    ///
    /// The caller must call [`Self::clear_in_flight`] once the resulting
    /// `control_result` event has been queued for the writer.
    pub fn apply(
        &self,
        command_id: &str,
        command: ControlCommandV2,
    ) -> (ControlOutcomeV2, Option<ControlRejectReasonV2>) {
        if self.terminal_started.load(Ordering::SeqCst) {
            return (
                ControlOutcomeV2::Rejected,
                Some(ControlRejectReasonV2::TerminalStarted),
            );
        }
        if self.command_in_flight.swap(true, Ordering::SeqCst) {
            return (
                ControlOutcomeV2::Rejected,
                Some(ControlRejectReasonV2::CommandInFlight),
            );
        }
        match command {
            ControlCommandV2::Cancel => {
                let mut accepted = self
                    .accepted_cancel_id
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match self.cancellation.cancel_with_outcome() {
                    CancelOutcome::Accepted => {
                        *accepted = Some(command_id.to_owned());
                        (ControlOutcomeV2::Accepted, None)
                    }
                    CancelOutcome::AlreadyApplied => (ControlOutcomeV2::AlreadyApplied, None),
                }
            }
            ControlCommandV2::EnableLiveGpuTelemetry => self.live_gpu_telemetry.enable(),
            ControlCommandV2::CaptureMemoryInventory => match &self.memory_census_trigger {
                // An attached cell that no census observer ever armed (a run
                // without the census driver, e.g. non-graph engines or a
                // virtual-clock run) rejects as unavailable — a command is
                // never accepted without a consumer.
                Some(trigger) if !trigger.is_armed() => (
                    ControlOutcomeV2::Rejected,
                    Some(ControlRejectReasonV2::ControlUnavailable),
                ),
                Some(trigger) => {
                    if trigger.request() {
                        (ControlOutcomeV2::Accepted, None)
                    } else {
                        // A census is already pending; requests never queue or
                        // coalesce into multiple publications.
                        (ControlOutcomeV2::AlreadyApplied, None)
                    }
                }
                None => (
                    ControlOutcomeV2::Rejected,
                    Some(ControlRejectReasonV2::ControlUnavailable),
                ),
            },
        }
    }

    /// Release the in-flight guard after the command's result has been queued.
    pub fn clear_in_flight(&self) {
        self.command_in_flight.store(false, Ordering::SeqCst);
    }
}

/// The terminal disposition of one control-reader thread's run.
#[derive(Debug)]
pub enum ControlReaderOutcome {
    /// The reader hit clean end-of-stream without any framing error.
    Eof,
    /// A frame failed to decode as a strict [`ControlV2`] command, or named
    /// an unsupported protocol version. Carries a human-readable reason.
    Malformed(String),
    /// A frame exceeded [`MAX_CONTROL_FRAME_BYTES`].
    OverLimit,
}

/// Drive the control-reader loop to completion on the calling thread.
///
/// [`spawn`] wraps this in a dedicated OS thread; tests call it directly on
/// an in-memory reader.
pub fn run_control_loop(
    mut reader: impl BufRead,
    authority: ControlAuthority,
    events: EventWriterHandle,
    sequencer: Arc<Sequencer>,
    benchmark_id: String,
) -> ControlReaderOutcome {
    loop {
        let bytes = match framing::read_bounded_frame(&mut reader, MAX_CONTROL_FRAME_BYTES) {
            Ok(None) => return ControlReaderOutcome::Eof,
            Ok(Some(bytes)) => bytes,
            Err(framing::FrameError::OverLimit { .. }) => return ControlReaderOutcome::OverLimit,
            Err(error) => return ControlReaderOutcome::Malformed(error.to_string()),
        };

        let command: ControlV2 = match serde_json::from_slice(&bytes) {
            Ok(command) => command,
            Err(error) => {
                return ControlReaderOutcome::Malformed(format!(
                    "control frame failed the typed wire contract: {error}"
                ));
            }
        };
        if command.protocol_version != PROTOCOL_V2 {
            return ControlReaderOutcome::Malformed(format!(
                "control frame protocol_version {} is unsupported; expected {PROTOCOL_V2}",
                command.protocol_version
            ));
        }

        let command_id = command.command_id;
        let (outcome, reason) = authority.apply(&command_id, command.command);
        let result = |sequence| {
            RunEventV2::ControlResult(ControlResultV2 {
                protocol_version: PROTOCOL_V2,
                event: aiperf_core::protocol::runner_v2::RunEventKindV2::ControlResult,
                sequence,
                benchmark_id: benchmark_id.clone(),
                command_id: command_id.clone(),
                command: command.command,
                outcome,
                reason,
            })
        };
        if let Err(writer_outcome) = events.enqueue_reliable_with(&sequencer, result) {
            // The event writer thread has already stopped accepting new
            // reliable input (queue exhaustion or an earlier terminal
            // writer exit). The control-result can no longer be delivered,
            // but the authority's decision was already applied and the
            // frontend will observe the run's outcome through the terminal
            // frame; keep reading in case a later frame still matters.
            tracing::warn!(
                ?writer_outcome,
                command_id = %command_id,
                "control_result event could not be queued"
            );
        }
        authority.clear_in_flight();
    }
}

/// Spawn the dedicated stdin control-reader thread.
pub fn spawn(
    reader: impl BufRead + Send + 'static,
    authority: ControlAuthority,
    events: EventWriterHandle,
    sequencer: Arc<Sequencer>,
    benchmark_id: String,
) -> JoinHandle<ControlReaderOutcome> {
    thread::spawn(move || run_control_loop(reader, authority, events, sequencer, benchmark_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn cancel_frame_applies_and_queues_control_result() {
        let input = b"{\"protocol_version\":2,\"command_id\":\"cmd-1\",\"command\":{\"type\":\"cancel\"}}\n";
        let reader = Cursor::new(input.to_vec());
        let authority = ControlAuthority::new(
            aiperf_core::clock::cancellation::RunCancellation::new(),
            LiveGpuTelemetry::unavailable(),
        );
        let (events, received) = crate::kernel::event_writer::test_support::recording_handle();
        let sequencer = Arc::new(Sequencer::new());
        let outcome = run_control_loop(
            reader,
            authority.clone(),
            events,
            sequencer,
            "bm-1".to_string(),
        );
        assert!(matches!(outcome, ControlReaderOutcome::Eof));
        assert_eq!(authority.accepted_cancel_id().as_deref(), Some("cmd-1"));
        let queued: Vec<_> = received.try_iter().collect();
        assert_eq!(queued.len(), 1);
        match &queued[0] {
            RunEventV2::ControlResult(result) => {
                assert_eq!(result.command_id, "cmd-1");
                assert_eq!(result.outcome, ControlOutcomeV2::Accepted);
            }
            other => panic!("expected a control_result event, got {other:?}"),
        }
    }

    #[test]
    fn malformed_frame_stops_the_loop() {
        let reader = Cursor::new(b"not json\n".to_vec());
        let authority = ControlAuthority::new(
            aiperf_core::clock::cancellation::RunCancellation::new(),
            LiveGpuTelemetry::unavailable(),
        );
        let (events, _received) = crate::kernel::event_writer::test_support::recording_handle();
        let sequencer = Arc::new(Sequencer::new());
        let outcome = run_control_loop(reader, authority, events, sequencer, "bm-1".to_string());
        assert!(matches!(outcome, ControlReaderOutcome::Malformed(_)));
    }

    #[test]
    fn clean_eof_with_no_frames_is_eof() {
        let reader = Cursor::new(Vec::new());
        let authority = ControlAuthority::new(
            aiperf_core::clock::cancellation::RunCancellation::new(),
            LiveGpuTelemetry::unavailable(),
        );
        let (events, _received) = crate::kernel::event_writer::test_support::recording_handle();
        let sequencer = Arc::new(Sequencer::new());
        let outcome = run_control_loop(reader, authority, events, sequencer, "bm-1".to_string());
        assert!(matches!(outcome, ControlReaderOutcome::Eof));
    }

    #[test]
    fn memory_census_command_requests_once_then_reports_pending() {
        let trigger = Arc::new(
            aiperf_workloads::scheduling::memory_inventory::MemoryCensusTrigger::default(),
        );
        trigger.arm();
        let authority = ControlAuthority::new(
            aiperf_core::clock::cancellation::RunCancellation::new(),
            LiveGpuTelemetry::unavailable(),
        )
        .with_memory_census_trigger(trigger.clone());
        let (outcome, reason) = authority.apply("mem-1", ControlCommandV2::CaptureMemoryInventory);
        assert_eq!(outcome, ControlOutcomeV2::Accepted);
        assert_eq!(reason, None);
        assert!(trigger.is_pending());
        authority.clear_in_flight();
        let (outcome, reason) = authority.apply("mem-2", ControlCommandV2::CaptureMemoryInventory);
        assert_eq!(outcome, ControlOutcomeV2::AlreadyApplied);
        assert_eq!(reason, None);
        assert!(
            trigger.take(),
            "the pending request survives until observed"
        );
    }

    #[test]
    fn memory_census_command_rejected_when_unarmed() {
        // An attached cell that no observer armed (non-graph engine, virtual
        // clock, or no live channel) rejects as unavailable rather than
        // accepting a census nothing would observe.
        let trigger = Arc::new(
            aiperf_workloads::scheduling::memory_inventory::MemoryCensusTrigger::default(),
        );
        let authority = ControlAuthority::new(
            aiperf_core::clock::cancellation::RunCancellation::new(),
            LiveGpuTelemetry::unavailable(),
        )
        .with_memory_census_trigger(trigger);
        let (outcome, reason) = authority.apply("mem-1", ControlCommandV2::CaptureMemoryInventory);
        assert_eq!(outcome, ControlOutcomeV2::Rejected);
        assert_eq!(reason, Some(ControlRejectReasonV2::ControlUnavailable));
    }

    #[test]
    fn memory_census_command_rejected_without_a_trigger_cell() {
        let authority = ControlAuthority::new(
            aiperf_core::clock::cancellation::RunCancellation::new(),
            LiveGpuTelemetry::unavailable(),
        );
        let (outcome, reason) = authority.apply("mem-1", ControlCommandV2::CaptureMemoryInventory);
        assert_eq!(outcome, ControlOutcomeV2::Rejected);
        assert_eq!(reason, Some(ControlRejectReasonV2::ControlUnavailable));
    }

    #[test]
    fn first_cancel_is_accepted_second_is_already_applied() {
        let authority =
            ControlAuthority::new(RunCancellation::new(), LiveGpuTelemetry::unavailable());
        let (outcome, reason) = authority.apply("cmd-1", ControlCommandV2::Cancel);
        assert_eq!(outcome, ControlOutcomeV2::Accepted);
        assert!(reason.is_none());
        authority.clear_in_flight();
        let (outcome, reason) = authority.apply("cmd-2", ControlCommandV2::Cancel);
        assert_eq!(outcome, ControlOutcomeV2::AlreadyApplied);
        assert!(reason.is_none());
        assert_eq!(authority.accepted_cancel_id().as_deref(), Some("cmd-1"));
    }

    #[test]
    fn signal_cancel_does_not_claim_frontend_command_id() {
        let cancellation = RunCancellation::new();
        cancellation.cancel();
        let authority = ControlAuthority::new(cancellation, LiveGpuTelemetry::unavailable());
        let (outcome, _) = authority.apply("late-cancel", ControlCommandV2::Cancel);
        assert_eq!(outcome, ControlOutcomeV2::AlreadyApplied);
        assert_eq!(authority.accepted_cancel_id(), None);
    }

    #[test]
    fn command_while_in_flight_is_rejected() {
        let authority =
            ControlAuthority::new(RunCancellation::new(), LiveGpuTelemetry::unavailable());
        let (first_outcome, _) = authority.apply("cmd-1", ControlCommandV2::Cancel);
        assert_eq!(first_outcome, ControlOutcomeV2::Accepted);
        let (second_outcome, second_reason) = authority.apply("cmd-1", ControlCommandV2::Cancel);
        assert_eq!(second_outcome, ControlOutcomeV2::Rejected);
        assert_eq!(second_reason, Some(ControlRejectReasonV2::CommandInFlight));
    }

    #[test]
    fn command_after_terminal_started_is_rejected() {
        let authority =
            ControlAuthority::new(RunCancellation::new(), LiveGpuTelemetry::unavailable());
        authority.begin_terminal();
        let (outcome, reason) = authority.apply("cmd-1", ControlCommandV2::Cancel);
        assert_eq!(outcome, ControlOutcomeV2::Rejected);
        assert_eq!(reason, Some(ControlRejectReasonV2::TerminalStarted));
    }

    #[test]
    fn enable_live_gpu_telemetry_follows_run_availability() {
        let unavailable =
            ControlAuthority::new(RunCancellation::new(), LiveGpuTelemetry::unavailable());
        assert_eq!(
            unavailable.apply("gpu-1", ControlCommandV2::EnableLiveGpuTelemetry),
            (
                ControlOutcomeV2::Rejected,
                Some(ControlRejectReasonV2::GpuTelemetryUnavailable)
            )
        );
        unavailable.clear_in_flight();

        let switch = LiveGpuTelemetry::new(true, false);
        let authority = ControlAuthority::new(RunCancellation::new(), switch.clone());
        assert!(!switch.is_enabled());
        assert_eq!(
            authority.apply("gpu-2", ControlCommandV2::EnableLiveGpuTelemetry),
            (ControlOutcomeV2::Accepted, None)
        );
        authority.clear_in_flight();
        assert!(switch.is_enabled());
        assert_eq!(
            authority.apply("gpu-3", ControlCommandV2::EnableLiveGpuTelemetry),
            (ControlOutcomeV2::AlreadyApplied, None)
        );
        authority.clear_in_flight();
        // Dashboard runs publish from the start; enabling is then a no-op.
        let dashboard = LiveGpuTelemetry::new(true, true);
        assert!(dashboard.is_enabled());
        assert!(!LiveGpuTelemetry::new(false, true).is_enabled());
    }
}
