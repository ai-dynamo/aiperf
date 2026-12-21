// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Capture-seam admission tests: redaction-before-retention, budget exhaustion,
//! and ordering invariants at the point of capture (before anything reaches a
//! bundle file).

use aiperf_results::playback::capture::CaptureError;
use aiperf_results::playback::{
    CaptureBudget, CaptureEvent, EventDetail, PlaybackEventCapture, PlaybackOutcomeAxes,
};

fn started(id: &str, observed_ns: u64) -> CaptureEvent {
    CaptureEvent {
        event_id: id.to_owned(),
        observed_ns,
        parent_event_ids: vec![],
        detail: EventDetail::ExecutionStarted {
            source_kind: "recorded_agent_replay".to_owned(),
            axes: PlaybackOutcomeAxes {
                result_state: "running".to_owned(),
                integrity_state: "verified".to_owned(),
                comparability: true,
            },
        },
    }
}

fn terminal(id: &str, observed_ns: u64, parents: Vec<String>) -> CaptureEvent {
    CaptureEvent {
        event_id: id.to_owned(),
        observed_ns,
        parent_event_ids: parents,
        detail: EventDetail::ExecutionTerminal {
            source_kind: "recorded_agent_replay".to_owned(),
            axes: PlaybackOutcomeAxes {
                result_state: "succeeded".to_owned(),
                integrity_state: "verified".to_owned(),
                comparability: true,
            },
            terminal_reason: "completed".to_owned(),
        },
    }
}

#[test]
fn clock_before_origin_is_rejected() {
    let mut capture = PlaybackEventCapture::attach(1_000, CaptureBudget::default());
    let result = capture.capture(started("ev-0", 500));
    assert_eq!(result, Err(CaptureError::ClockBeforeOrigin));
}

#[test]
fn backward_offset_is_rejected_at_capture() {
    let mut capture = PlaybackEventCapture::attach(0, CaptureBudget::default());
    capture.capture(started("ev-0", 100)).unwrap();
    let result = capture.capture(terminal("ev-1", 50, vec!["ev-0".to_owned()]));
    assert_eq!(result, Err(CaptureError::BackwardOffset));
}

#[test]
fn event_after_terminal_is_rejected_at_capture() {
    let mut capture = PlaybackEventCapture::attach(0, CaptureBudget::default());
    capture.capture(started("ev-0", 0)).unwrap();
    capture
        .capture(terminal("ev-1", 10, vec!["ev-0".to_owned()]))
        .unwrap();
    let result = capture.capture(started("ev-2", 20));
    assert_eq!(result, Err(CaptureError::AfterTerminal));
}

#[test]
fn unknown_parent_is_rejected_at_capture() {
    let mut capture = PlaybackEventCapture::attach(0, CaptureBudget::default());
    let result = capture.capture(terminal("ev-0", 0, vec!["does-not-exist".to_owned()]));
    assert_eq!(result, Err(CaptureError::UnknownParent));
}

/// An event naming itself as its parent is refused by the producer for the same
/// reason the decoder refuses it: the id is admitted only after its parents are
/// checked, so the event's own id is not yet a known parent. Pinning this keeps
/// the producer and reader seams symmetric: neither accepts a self-parent.
#[test]
fn self_parent_is_rejected_at_capture() {
    let mut capture = PlaybackEventCapture::attach(0, CaptureBudget::default());
    let result = capture.capture(terminal("ev-0", 0, vec!["ev-0".to_owned()]));
    assert_eq!(result, Err(CaptureError::UnknownParent));
}

#[test]
fn duplicate_parent_is_rejected_at_capture() {
    let mut capture = PlaybackEventCapture::attach(0, CaptureBudget::default());
    capture.capture(started("ev-0", 0)).unwrap();
    let result = capture.capture(terminal(
        "ev-1",
        10,
        vec!["ev-0".to_owned(), "ev-0".to_owned()],
    ));
    assert_eq!(result, Err(CaptureError::UnknownParent));
}

#[test]
fn event_budget_exhaustion_is_rejected() {
    let mut capture = PlaybackEventCapture::attach(
        0,
        CaptureBudget {
            max_events: 1,
            max_bytes: 1_000_000,
        },
    );
    capture.capture(started("ev-0", 0)).unwrap();
    let result = capture.capture(terminal("ev-1", 10, vec!["ev-0".to_owned()]));
    assert_eq!(result, Err(CaptureError::BudgetExhausted));
}

#[test]
fn byte_budget_exhaustion_is_rejected() {
    let mut capture = PlaybackEventCapture::attach(
        0,
        CaptureBudget {
            max_events: 1_000,
            max_bytes: 1,
        },
    );
    let result = capture.capture(started("ev-0", 0));
    assert_eq!(result, Err(CaptureError::ByteBudgetExhausted));
}

#[test]
fn redaction_before_retention_rejects_non_finite_score_at_admission() {
    let mut capture = PlaybackEventCapture::attach(0, CaptureBudget::default());
    capture.capture(started("ev-0", 0)).unwrap();
    let result = capture.capture(CaptureEvent {
        event_id: "ev-score".to_owned(),
        observed_ns: 5,
        parent_event_ids: vec!["ev-0".to_owned()],
        detail: EventDetail::ScoreSelected(aiperf_results::playback::VerifierDetail {
            verifier_id: "verifier".to_owned(),
            score_name: Some("acc".to_owned()),
            score_value: Some(f64::INFINITY),
            score_version: None,
            evidence_digests: vec![],
        }),
    });
    assert!(matches!(result, Err(CaptureError::Invalid(_))));
    // The rejected event must never have entered the retained buffer.
    assert_eq!(capture.events().len(), 1);
}

#[test]
fn successful_capture_orders_events_and_reports_terminal() {
    let mut capture = PlaybackEventCapture::attach(1_000, CaptureBudget::default());
    capture.capture(started("ev-0", 1_000)).unwrap();
    assert!(!capture.is_terminal());
    capture
        .capture(terminal("ev-1", 2_000, vec!["ev-0".to_owned()]))
        .unwrap();
    assert!(capture.is_terminal());
    let events = capture.events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].sequence, 0);
    assert_eq!(events[0].offset_ns, 0);
    assert_eq!(events[1].sequence, 1);
    assert_eq!(events[1].offset_ns, 1_000);
}

#[test]
fn byte_budget_counts_canonical_jsonl_newlines() {
    let mut reference = PlaybackEventCapture::attach(0, CaptureBudget::default());
    reference.capture(started("ev-0", 0)).unwrap();
    let serialized = serde_json::to_vec(&reference.events()[0]).unwrap().len();
    assert_eq!(
        CaptureBudget::default().max_bytes as u64,
        aiperf_results::playback::bundle::MAX_LEDGER_BYTES
    );
    let mut capture = PlaybackEventCapture::attach(
        0,
        CaptureBudget {
            max_events: 1_000,
            max_bytes: serialized,
        },
    );
    let result = capture.capture(started("ev-0", 0));
    assert_eq!(result, Err(CaptureError::ByteBudgetExhausted));
    assert!(capture.events().is_empty());
    let mut exact = PlaybackEventCapture::attach(
        0,
        CaptureBudget {
            max_bytes: serialized + 1,
            ..CaptureBudget::default()
        },
    );
    exact.capture(started("ev-0", 0)).unwrap();
    assert_eq!(exact.events().len(), 1);
}

#[test]
fn long_parent_chains_keep_original_sequences() {
    let mut capture = PlaybackEventCapture::attach(1_000, CaptureBudget::default());
    capture.capture(started("ev-0", 1_000)).unwrap();
    assert!(!capture.is_terminal());
    for index in 1..=8192_u64 {
        capture
            .capture(CaptureEvent {
                event_id: format!("ev-{index}"),
                observed_ns: 1_000 + index,
                parent_event_ids: vec![format!("ev-{}", index - 1)],
                detail: EventDetail::AgentDecision(
                    aiperf_results::playback::bundle::AgentDecisionDetail {
                        transition_kind: "observed".to_owned(),
                        input_digest: None,
                        output_digest: None,
                    },
                ),
            })
            .unwrap();
    }
    capture
        .capture(terminal("terminal", 10_000, vec!["ev-8192".to_owned()]))
        .unwrap();
    assert!(capture.is_terminal());
    let events = capture.events();
    assert_eq!(events.len(), 8194);
    assert_eq!(events[0].sequence, 0);
    assert_eq!(events[0].offset_ns, 0);
    assert_eq!(events[1].sequence, 1);
    assert_eq!(events[1].offset_ns, 1);
    for (index, event) in events.iter().enumerate().skip(1).take(8192) {
        assert_eq!(event.sequence, index as u64);
        assert_eq!(event.parent_event_ids, vec![format!("ev-{}", index - 1)]);
    }
}
