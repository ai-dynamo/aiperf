// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Playback Bundle v1 producer wiring for recorded-agent replay.
//!
//! Every event captured here reflects a genuinely observed transition — a model call or
//! tool command actually dispatched by [`super::EngineGraphSink`] — never a value
//! reconstructed after the fact from [`aiperf_workloads::graph::supplement::TraceTerminalSupplement`].
//! The capture stays non-terminal until the owning trace's dispatch loop resolves its real
//! completion outcome and finalizes it; this module never invents a result, integrity, or
//! comparability class on its own.

pub mod ordering;
#[cfg(test)]
mod ordering_tests;

use ordering::CaptureOrder;
pub(super) use ordering::{CaptureReceipt, PlaybackCaptureError, ReservedModelTerminal};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use {
    aiperf_results::playback::bundle::EventDetail,
    aiperf_results::playback::bundle::ModelCallDetail,
    aiperf_results::playback::bundle::PlaybackArtifactFailure,
    aiperf_results::playback::bundle::PlaybackOutcomeAxes,
    aiperf_results::playback::bundle::ToolDetail, aiperf_results::playback::capture::CaptureBudget,
    aiperf_results::playback::capture::CaptureError,
    aiperf_results::playback::capture::CaptureEvent,
    aiperf_results::playback::capture::PlaybackEventCapture,
};

/// Source kind recorded for every recorded-agent-replay-produced bundle.
pub(super) const RECORDED_AGENT_REPLAY_SOURCE_KIND: &str = "recorded_agent_replay";

/// Converts the injected clock's signed nanosecond reading to the bundle contract's
/// unsigned offset domain. A real monotonic clock never yields a negative value in
/// practice; a negative reading yields no timestamp at all — the capture contract
/// forbids clamping to a fabricated origin, so the caller must fail honestly.
fn clock_now_ns(clock: &dyn Clock) -> Option<u64> {
    u64::try_from(clock.now_ns()).ok()
}

/// One in-progress capture plus the causal cursor needed to chain new events, owned
/// entirely by the [`super::EngineGraphSink`] that dispatches one recorded-replay trace.
///
/// Unlike a capture shared between an executor and its callback via `Rc<RefCell<_>>`,
/// this capture has exactly one owner — the sink itself — so it lives directly behind a
/// plain `RefCell` on the sink, with no extra `Rc` layer and no `Rc::try_unwrap` at
/// finalize time.
pub(super) struct RecordedReplayPlaybackCapture {
    clock: Rc<dyn Clock>,
    capture: PlaybackEventCapture,
    order: CaptureOrder,
    last_event_id: String,
    next_model_call_ordinal: u64,
    next_tool_call_ordinal: u64,
    terminal_observed_ns: Option<u64>,
}

impl RecordedReplayPlaybackCapture {
    /// Attaches a fresh capture at the current clock origin and records `execution_started`.
    ///
    /// `clock` is the owning worker's injected clock, the same domain that stamps the
    /// dispatch outcomes whose elapsed times these events carry.
    /// `budget` bounds the optional capture; exceeding it fails only the capture, never
    /// the trace (the caller degrades to a recorded `PlaybackArtifactFailure`).
    pub(super) fn attach_and_start(
        clock: Rc<dyn Clock>,
        budget: CaptureBudget,
    ) -> Result<Self, CaptureError> {
        let origin_ns = clock_now_ns(clock.as_ref()).ok_or(CaptureError::ClockBeforeOrigin)?;
        let mut capture = PlaybackEventCapture::attach(origin_ns, budget);
        let event_id = "playback-started".to_owned();
        let started_ns = clock_now_ns(clock.as_ref()).ok_or(CaptureError::ClockBeforeOrigin)?;
        capture.capture(CaptureEvent {
            event_id: event_id.clone(),
            observed_ns: started_ns,
            parent_event_ids: Vec::new(),
            detail: EventDetail::ExecutionStarted {
                source_kind: RECORDED_AGENT_REPLAY_SOURCE_KIND.to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "running".to_owned(),
                    integrity_state: "pending".to_owned(),
                    comparability: true,
                },
            },
        })?;
        Ok(Self {
            clock,
            capture,
            order: CaptureOrder::default(),
            last_event_id: event_id,
            next_model_call_ordinal: 0,
            next_tool_call_ordinal: 0,
            terminal_observed_ns: None,
        })
    }

    #[cfg(feature = "test-util")]
    pub(super) fn model_terminal_cursor(&self) -> (u64, &str) {
        (self.next_model_call_ordinal, &self.last_event_id)
    }

    /// Records one genuinely observed, completed model call.
    ///
    /// `node_id` is the dispatching graph node's identity, the only stable identifier
    /// available at this layer (no request/response digest is computed here — recorded
    /// replay's `TraceCallMeasurement` retains timing and token facts only, never payload
    /// bytes, and this capture does not invent a digest it was never given).
    pub(super) fn reserve_model_call_terminal(
        &mut self,
        node_id: &str,
        status_class: &str,
        elapsed_ns: Option<u64>,
        observed_ns: u64,
    ) -> Result<ReservedModelTerminal, PlaybackCaptureError> {
        let event_id = format!("model-call-{}", self.next_model_call_ordinal);
        let reservation = self.order.reserve(CaptureEvent {
            event_id: event_id.clone(),
            observed_ns,
            parent_event_ids: vec![self.last_event_id.clone()],
            detail: EventDetail::ModelCallTerminal(ModelCallDetail {
                trace_id: node_id.to_owned(),
                request_digest: None,
                response_digest: None,
                elapsed_ns,
                input_tokens: None,
                output_tokens: None,
                retry: None,
                status_class: status_class.to_owned(),
            }),
        })?;
        self.next_model_call_ordinal += 1;
        self.last_event_id = event_id;
        Ok(reservation)
    }

    pub(super) fn complete_model_call_terminal(
        &mut self,
        mut reservation: ReservedModelTerminal,
        input_tokens: Option<u64>,
        output_tokens: Option<u64>,
    ) -> Result<CaptureReceipt, PlaybackCaptureError> {
        let EventDetail::ModelCallTerminal(detail) = &mut reservation.event.detail else {
            return Err(PlaybackCaptureError::InvalidLifecycle);
        };
        detail.input_tokens = input_tokens;
        detail.output_tokens = output_tokens;
        let receipt = self.order.complete(reservation)?;
        self.order.flush(&mut self.capture)?;
        Ok(receipt)
    }

    #[cfg(test)]
    fn capture_model_call_terminal(
        &mut self,
        node_id: &str,
        status_class: &str,
        elapsed_ns: Option<u64>,
        input_tokens: Option<u64>,
        output_tokens: Option<u64>,
    ) -> Result<(), PlaybackCaptureError> {
        let reservation = self.reserve_model_call_terminal(
            node_id,
            status_class,
            elapsed_ns,
            clock_now_ns(self.clock.as_ref()).ok_or(CaptureError::ClockBeforeOrigin)?,
        )?;
        self.complete_model_call_terminal(reservation, input_tokens, output_tokens)?;
        Ok(())
    }

    /// Records one genuinely observed, completed tool command.
    ///
    /// `tool_class` is the resolved execution backend identity (e.g. `docker`, `host`) —
    /// the only stable, non-command-text classification `ToolDispatchResult` carries.
    pub(super) fn capture_tool_call_terminal(
        &mut self,
        tool_class: &str,
        status_class: &str,
        elapsed_ns: Option<u64>,
    ) -> Result<(), PlaybackCaptureError> {
        let event_id = format!("tool-call-{}", self.next_tool_call_ordinal);
        self.next_tool_call_ordinal += 1;
        let reservation = self.order.reserve(CaptureEvent {
            event_id: event_id.clone(),
            observed_ns: clock_now_ns(self.clock.as_ref())
                .ok_or(CaptureError::ClockBeforeOrigin)?,
            parent_event_ids: vec![self.last_event_id.clone()],
            detail: EventDetail::ToolTerminal(ToolDetail {
                tool_class: tool_class.to_owned(),
                elapsed_ns,
                status_class: status_class.to_owned(),
                command_digest: None,
                output_digest: None,
            }),
        })?;
        self.order.complete(reservation)?;
        self.order.flush(&mut self.capture)?;
        self.last_event_id = event_id;
        Ok(())
    }

    /// Freeze the original trace terminal before report and environment cleanup.
    pub(super) fn freeze_trace_terminal(&mut self) {
        if let Some(observed_ns) = clock_now_ns(self.clock.as_ref()) {
            self.terminal_observed_ns.get_or_insert(observed_ns);
        }
    }

    /// Records `trial_terminal` and returns the finalized, terminal capture.
    ///
    /// Takes real `result_state`/`integrity_state`/`comparability` classes the caller
    /// derived from the trace's own dispatch outcome — this module never guesses them.
    pub(super) fn finalize(
        mut self,
        axes: PlaybackOutcomeAxes,
        terminal_reason: &str,
    ) -> Result<PlaybackEventCapture, PlaybackCaptureError> {
        self.order.ensure_drained()?;
        self.capture.capture(CaptureEvent {
            event_id: "playback-terminal".to_owned(),
            observed_ns: self
                .terminal_observed_ns
                .or_else(|| clock_now_ns(self.clock.as_ref()))
                .ok_or(CaptureError::ClockBeforeOrigin)?,
            parent_event_ids: vec![self.last_event_id.clone()],
            detail: EventDetail::ExecutionTerminal {
                source_kind: RECORDED_AGENT_REPLAY_SOURCE_KIND.to_owned(),
                axes,
                terminal_reason: terminal_reason.to_owned(),
            },
        })?;
        Ok(self.capture)
    }
}

impl super::EngineGraphSink {
    /// Drop a failed optional capture without changing the original dispatch result.
    pub(super) fn observe_playback_capture(
        &self,
        observe: impl FnOnce(&mut RecordedReplayPlaybackCapture) -> Result<(), PlaybackCaptureError>,
    ) {
        let mut capture = self.playback_capture.borrow_mut();
        if capture
            .as_mut()
            .is_some_and(|active| observe(active).is_err())
        {
            *capture = None;
            self.playback_capture_failure
                .set(Some(PlaybackArtifactFailure::CaptureFailed));
        }
    }
}

/// Finalizes an in-progress capture with the trace's real completion axes and writes the
/// terminal Playback Bundle v1 directory.
///
/// `trial_id` is the recorded-replay trace's own stable identity — the only identity
/// this layer has authority over, since dispatch has no evaluator or checkpoint authority.
///
/// Failures travel as [`PlaybackArtifactFailure`]: the optional bundle never fails the
/// measured trace it describes.
pub(super) fn write_playback_bundle(
    output_root: &std::path::Path,
    trial_id: &str,
    axes: PlaybackOutcomeAxes,
    terminal_reason: &str,
    capture: RecordedReplayPlaybackCapture,
) -> Result<(), PlaybackArtifactFailure> {
    let events = capture
        .finalize(axes.clone(), terminal_reason)
        .map_err(|_| PlaybackArtifactFailure::CaptureFailed)?;
    let source_definition_digest = blake3::hash(trial_id.as_bytes()).to_hex().to_string();
    let sanitized_trial_id = sanitize_path_component(trial_id);
    let bundle_dir = output_root.join(&sanitized_trial_id);
    aiperf_results::playback::write::write_bundle(
        &bundle_dir,
        &aiperf_results::playback::write::BundleContent {
            bundle_id: &sanitized_trial_id,
            execution_id: &sanitized_trial_id,
            source_definition_digest: &source_definition_digest,
            source_kind: RECORDED_AGENT_REPLAY_SOURCE_KIND,
            result_state: &axes.result_state,
            integrity_state: &axes.integrity_state,
            comparability: axes.comparability,
            redaction_policy: "aiperf.playback.v1",
            events: events.events(),
            artifacts: &[],
        },
    )
    .map_err(|error| match error {
        aiperf_results::playback::write::WriteError::Io(_) => {
            PlaybackArtifactFailure::PublicationFailed
        }
        aiperf_results::playback::write::WriteError::InvalidBundle(error) => {
            tracing::warn!(
                trial = %trial_id,
                %error,
                "playback bundle failed reader validation"
            );
            PlaybackArtifactFailure::CaptureFailed
        }
        aiperf_results::playback::write::WriteError::Serialize(_)
        | aiperf_results::playback::write::WriteError::Invalid(_) => {
            PlaybackArtifactFailure::CaptureFailed
        }
    })
}

/// Bounds one trial identity to a safe, single-segment directory name.
///
/// The bundle contract's own identity validation happens inside `write_bundle`; this only
/// prevents a trial identifier containing a path separator or other unsafe byte from
/// escaping the configured output root.
fn sanitize_path_component(value: &str) -> String {
    let mut out: String = value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '-' || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect();
    out.truncate(200);
    if out.is_empty() {
        out.push_str("trial");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axes(result_state: &str) -> PlaybackOutcomeAxes {
        PlaybackOutcomeAxes {
            result_state: result_state.to_owned(),
            integrity_state: "valid".to_owned(),
            comparability: true,
        }
    }

    #[test]
    fn attach_start_capture_finalize_produces_a_causally_ordered_ledger() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        sim.advance_to(1_000);
        let mut capture =
            RecordedReplayPlaybackCapture::attach_and_start(sim.clone(), CaptureBudget::default())
                .expect("fresh capture accepts execution_started");
        sim.advance_to(1_250);
        capture
            .capture_model_call_terminal("llm_node", "completed", Some(1_000), Some(4), Some(8))
            .expect("model call terminal is accepted");
        sim.advance_to(3_000);
        capture
            .capture_tool_call_terminal("docker", "completed", Some(2_000))
            .expect("tool call terminal is accepted");
        sim.advance_to(3_500);
        let events = capture
            .finalize(axes("completed"), "exhausted")
            .expect("trial_terminal is accepted")
            .events()
            .to_vec();

        assert_eq!(events.len(), 4);
        // Offsets come from the injected clock relative to the attach origin, so they
        // share a domain with the dispatch outcomes' own elapsed times.
        let offsets: Vec<_> = events.iter().map(|event| event.offset_ns).collect();
        assert_eq!(offsets, [0, 250, 2_000, 2_500]);
        let kinds: Vec<_> = events.iter().map(|event| event.detail.kind()).collect();
        assert_eq!(
            kinds,
            [
                aiperf_results::playback::bundle::EventKind::ExecutionStarted,
                aiperf_results::playback::bundle::EventKind::ModelCallTerminal,
                aiperf_results::playback::bundle::EventKind::ToolTerminal,
                aiperf_results::playback::bundle::EventKind::ExecutionTerminal,
            ]
        );
        for (index, event) in events.iter().enumerate() {
            assert_eq!(event.sequence, index as u64);
        }
        assert!(
            events
                .windows(2)
                .all(|pair| pair[0].offset_ns <= pair[1].offset_ns)
        );
        // Every non-root event names its immediate predecessor as parent, forming
        // one causal chain rather than a set of disconnected roots.
        for pair in events.windows(2) {
            assert_eq!(pair[1].parent_event_ids, vec![pair[0].event_id.clone()]);
        }
    }

    #[test]
    fn write_playback_bundle_round_trips_through_read_bundle() {
        let mut capture = RecordedReplayPlaybackCapture::attach_and_start(
            Rc::new(aiperf_core::clock::SimClock::new()),
            CaptureBudget::default(),
        )
        .expect("fresh capture accepts execution_started");
        capture
            .capture_tool_call_terminal("host", "failed", Some(500))
            .expect("tool call terminal is accepted");

        let output = tempfile::tempdir().expect("temporary bundle output directory");
        write_playback_bundle(
            output.path(),
            "trace/with spaces",
            axes("failed"),
            "failed",
            capture,
        )
        .expect("bundle write succeeds");

        let mut entries: Vec<_> = std::fs::read_dir(output.path())
            .expect("read output directory")
            .map(|entry| entry.expect("readable entry").path())
            .collect();
        assert_eq!(entries.len(), 1, "exactly one bundle directory");
        let bundle_dir = entries.pop().expect("one entry");
        // The unsafe `/` and space in the trial id never escape or split the
        // configured output root into more than one directory.
        assert_eq!(
            bundle_dir.file_name().and_then(|name| name.to_str()),
            Some("trace_with_spaces")
        );

        let bundle = aiperf_results::playback::decode::read_bundle(&bundle_dir)
            .expect("decode the written bundle");
        assert_eq!(
            bundle.manifest.source_kind,
            RECORDED_AGENT_REPLAY_SOURCE_KIND
        );
        assert_eq!(bundle.manifest.result_state, "failed");
        assert_eq!(bundle.events.len(), 3);
    }

    #[test]
    fn sanitize_path_component_falls_back_when_every_byte_is_unsafe() {
        assert_eq!(sanitize_path_component("///"), "___");
        assert_eq!(sanitize_path_component(""), "trial");
    }
}
