// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The read-only live observation sink.
//!
//! The event reader owns exactly one child pipe, one terminal/control owner,
//! and one presentation consumer. This sink is a second, strictly read-only
//! consumer of the *same admitted* payloads: the reader decodes each frame
//! once and hands the typed value to both. It never owns control, release, or
//! the pipe, and it can never change what the run does.
//!
//! Contract for implementers:
//!
//! - Do not block. The per-event methods run on the presentation drainer
//!   thread, which renders every admitted event in frame order before the
//!   run's outcome is reported. A blocking implementation does not stall
//!   event drainage, child reaping, or the control writer, but it does delay
//!   all later presentation and the reader's bounded flush wait. Two
//!   exceptions run synchronously elsewhere and must be strictly
//!   non-blocking: [`LiveObservation::on_terminal`] and
//!   [`LiveObservation::on_observation_loss`] run on the reader thread just
//!   before the outcome is delivered, and [`LiveObservation::finalize`] runs
//!   on the parent thread.
//! - Do not panic. A panic on the drainer thread kills it: the run outcome
//!   still proceeds (the reader's completion channel reports it), but every
//!   queued and later render is silently lost. The queue is bounded: events
//!   that overflow it are dropped and reported through
//!   [`LiveObservation::on_observation_loss`], and a session abandoned past
//!   the flush deadline drops its remaining backlog the same way — admission
//!   is not a guarantee of rendering.
//! - Own your bounds. Keep your own bounded queue, coalesce or drop under
//!   pressure, and report the loss through [`LiveObservation::on_observation_loss`]
//!   instead of growing without limit or silently discarding facts.
//! - Never treat observation as authority. A lossy or unavailable observation
//!   stream is reported as such; it is never repaired by inventing a terminal
//!   or by re-deriving a measured value.

use aiperf_core::protocol::runner_v2::RunOutcomeV2;
use aiperf_core::protocol::runner_v2::event::{
    GpuTelemetryV2, LiveMetricsV2, MetricsSnapshotV2, PhaseProgressV2, PhaseStateV2,
    RunEventKindV2, RunStartedV2, WorkerStatusV2,
};

/// The terminal outcome as the reader validated it.
///
/// The reader already proves `success` agrees with `outcome` before this is
/// constructed, so the observation side never re-interprets the terminal
/// frame's raw JSON.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservedTerminal {
    /// The closed terminal outcome.
    pub outcome: RunOutcomeV2,
    /// Whether execution completed and committed its report.
    pub success: bool,
    /// The producer's sequence for the terminal event, so an observer's
    /// coverage includes it rather than stopping at the last pre-terminal
    /// observation.
    pub sequence: u64,
    /// Runtime UTC origin for epoch-based results timestamps, when the run has
    /// a wall clock. Not available from the serialized native-v2 report.
    pub run_origin_utc_ns: Option<i64>,
    /// Runtime degradation reason, absent from the serialized native-v2 report.
    pub incomplete_reason: Option<String>,
    /// Explicit terminal marker for a run with no profiling results to publish.
    pub no_profile_results: bool,
    /// Typed terminal diagnostics that belong to result-processing channels.
    pub processing_diagnostics: Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
    /// Profile-results validation diagnostics for `fatal_errors`.
    pub fatal_errors: Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
    /// Runtime submission invalid reasons from the committed scenario envelope.
    pub runtime_submission_invalid_reasons: Vec<String>,
}

/// A bounded observation gap the sink must surface rather than hide.
///
/// A source-v2 sequence gap is deliberately not a variant. The producer
/// coalesces live views, so the contract allows gaps and states that missing
/// sequence values identify coalesced snapshots; a gap alone is not
/// proof that the observer missed a fact. Reporting one would claim loss the
/// stream does not establish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationLoss {
    /// A frame the observation side needed could not be decoded strictly.
    /// The presentation path's own admission is unaffected.
    DecodeRejected {
        /// The event kind that was rejected.
        kind: &'static str,
    },
    /// The sink's own bounded queue overflowed and dropped observations.
    IngestOverflow,
}

/// A read-only consumer of validated protocol-v2 observations.
///
/// Every method has a no-op default so an implementation declares only what it
/// consumes. See the module documentation for the non-blocking contract.
pub trait LiveObservation: Send + Sync {
    /// The run announced itself. Called only when the frame decodes strictly.
    fn on_run_started(&self, _event: &RunStartedObservation) {}

    /// A reliable phase lifecycle transition.
    fn on_phase_state(&self, _event: &PhaseStateV2) {}

    /// A coalesced phase progress observation.
    fn on_phase_progress(&self, _event: &PhaseProgressV2) {}

    /// A coalesced catalog-tag average snapshot.
    fn on_metrics_snapshot(&self, _event: &MetricsSnapshotV2) {}

    /// A coalesced full-statistics live metric table.
    fn on_live_metrics(&self, _event: &LiveMetricsV2) {}

    /// A coalesced execution-unit health table.
    fn on_worker_status(&self, _event: &WorkerStatusV2) {}

    /// A coalesced live GPU telemetry table.
    fn on_gpu_telemetry(&self, _event: &GpuTelemetryV2) {}

    /// The run reached its terminal event. This is a *received* terminal, not
    /// a verified process outcome; the host reports the verified outcome
    /// separately through [`LiveObservation::finalize`].
    fn on_terminal(&self, _terminal: ObservedTerminal) {}

    /// The observation stream lost facts. Implementations must surface this
    /// instead of presenting an incomplete view as complete.
    fn on_observation_loss(&self, _loss: ObservationLoss) {}

    /// The host verified the process outcome after reaping. Called at most
    /// once per run, after [`LiveObservation::on_terminal`] when a terminal
    /// was observed.
    fn finalize(&self, _success: bool) {}
}

/// The strictly decoded `run_started` facts an observer consumes.
///
/// The observation side carries only the fields it uses, so a later change to
/// the wire struct's unrelated fields cannot widen what the view sees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunStartedObservation {
    /// Benchmark identity the child announced.
    pub benchmark_id: String,
    /// Wall-clock start of the run.
    pub started_at_ns: i64,
    /// The producer's sequence for this event.
    pub sequence: u64,
}

impl RunStartedObservation {
    /// Decodes the observation fields from a validated `run_started` frame.
    ///
    /// # Errors
    ///
    /// Returns the decode error when the frame is not a strict `run_started`
    /// payload, including when its own discriminator disagrees with the
    /// envelope kind the reader dispatched on; the caller reports observation
    /// loss and continues, because the observation channel never fails a run.
    pub fn decode(frame: &[u8]) -> Result<Self, serde_json::Error> {
        let wire: RunStartedV2 = serde_json::from_slice(frame)?;
        // The DTO's `event` field is a closed vocabulary, not a check that the
        // body matches the variant the reader dispatched on: a non-conforming
        // producer could tag a `run_started` envelope with another kind's
        // spelling. Pin it here so the observation side never admits a body
        // whose discriminator disagrees with the envelope.
        if wire.event != RunEventKindV2::RunStarted {
            return Err(serde::de::Error::custom(
                "run_started observation discriminator disagrees with the envelope kind",
            ));
        }
        Ok(Self {
            benchmark_id: wire.benchmark_id,
            started_at_ns: wire.started_at_ns,
            sequence: wire.sequence,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_started_observation_decodes_the_fields_the_view_needs() {
        let frame = br#"{"protocol_version":2,"event":"run_started","sequence":1,
            "benchmark_id":"bench-1","started_at_ns":1700000000000000000}"#;
        let observation = RunStartedObservation::decode(frame).expect("decodes");
        assert_eq!(observation.benchmark_id, "bench-1");
        assert_eq!(observation.started_at_ns, 1_700_000_000_000_000_000);
        assert_eq!(observation.sequence, 1);
    }

    #[test]
    fn run_started_observation_rejects_unknown_fields_and_wrong_kinds() {
        let unknown = br#"{"protocol_version":2,"event":"run_started","sequence":1,
            "benchmark_id":"bench-1","started_at_ns":1,"extra":true}"#;
        assert!(RunStartedObservation::decode(unknown).is_err());

        let wrong_kind = br#"{"protocol_version":2,"event":"phase_state","sequence":1,
            "benchmark_id":"bench-1","started_at_ns":1}"#;
        assert!(RunStartedObservation::decode(wrong_kind).is_err());
    }

    #[test]
    fn run_started_observation_rejects_a_body_whose_discriminator_disagrees() {
        // The DTO's `event` field is a closed vocabulary, so a body tagged
        // with another valid kind still decodes; the observation side must
        // refuse it because the envelope said `run_started`.
        let mismatched = br#"{"protocol_version":2,"event":"run_terminal","sequence":1,
            "benchmark_id":"bench-1","started_at_ns":1}"#;
        assert!(RunStartedObservation::decode(mismatched).is_err());
    }
}
