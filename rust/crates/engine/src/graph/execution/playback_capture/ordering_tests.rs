// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Required model evidence preserves original event time, order and parents.

use super::*;
use std::future::Future;
use std::task::{Context, Poll, Waker};

fn receipt_state(receipt: &CaptureReceipt) -> Poll<Result<(), PlaybackCaptureError>> {
    let mut wait = Box::pin(receipt.wait());
    wait.as_mut().poll(&mut Context::from_waker(Waker::noop()))
}

fn cancelled_axes() -> PlaybackOutcomeAxes {
    PlaybackOutcomeAxes {
        result_state: "failed".into(),
        integrity_state: "invalid_runtime".into(),
        comparability: false,
    }
}

#[test]
fn out_of_order_required_counts_cannot_reorder_model_tool_or_cancelled_trace_facts() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    clock.advance_to(1_000);
    let mut capture = RecordedReplayPlaybackCapture::attach_and_start(
        clock.clone(),
        aiperf_results::playback::capture::CaptureBudget::default(),
    )
    .unwrap();
    clock.advance_to(1_100);
    let first = capture
        .reserve_model_call_terminal("first", "completed", Some(100), 1_100)
        .unwrap();
    clock.advance_to(1_200);
    let second = capture
        .reserve_model_call_terminal("second", "completed", Some(200), 1_200)
        .unwrap();
    clock.advance_to(1_300);
    capture
        .capture_tool_call_terminal("host", "completed", Some(10))
        .unwrap();
    clock.advance_to(1_400);
    capture.freeze_trace_terminal();
    // A cancelled trace still owes the genuine prefix: counts can finish
    // later, but cannot turn its original terminal into report-processing time.
    clock.advance_to(9_000);
    let second = capture
        .complete_model_call_terminal(second, Some(3), Some(7))
        .unwrap();
    assert!(receipt_state(&second).is_pending());
    assert_eq!(
        capture.capture.events().len(),
        1,
        "unresolved original predecessor is not a missing-count event"
    );
    let first = capture
        .complete_model_call_terminal(first, Some(2), Some(5))
        .unwrap();
    assert!(matches!(receipt_state(&first), Poll::Ready(Ok(()))));
    assert!(matches!(receipt_state(&second), Poll::Ready(Ok(()))));
    let events = capture
        .finalize(cancelled_axes(), "cancelled")
        .unwrap()
        .events()
        .to_vec();
    assert_eq!(
        events
            .iter()
            .map(|event| event.offset_ns)
            .collect::<Vec<_>>(),
        [0, 100, 200, 300, 400]
    );
    assert_eq!(
        events
            .iter()
            .map(|event| event.event_id.as_str())
            .collect::<Vec<_>>(),
        [
            "playback-started",
            "model-call-0",
            "model-call-1",
            "tool-call-0",
            "playback-terminal"
        ]
    );
    for (sequence, event) in events.iter().enumerate() {
        assert_eq!(event.sequence, sequence as u64);
    }
    for pair in events.windows(2) {
        assert_eq!(pair[1].parent_event_ids, [pair[0].event_id.clone()]);
    }
    match &events[1].detail {
        EventDetail::ModelCallTerminal(detail) => {
            assert_eq!(detail.input_tokens, Some(2));
            assert_eq!(detail.output_tokens, Some(5));
        }
        _ => panic!("first event retained its actual model terminal"),
    }
    match &events[2].detail {
        EventDetail::ModelCallTerminal(detail) => {
            assert_eq!(detail.input_tokens, Some(3));
            assert_eq!(detail.output_tokens, Some(7));
        }
        _ => panic!("second event retained its actual model terminal"),
    }
}

#[test]
fn lost_required_count_owner_wakes_dependents_and_refuses_terminal_bundle() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let mut capture = RecordedReplayPlaybackCapture::attach_and_start(
        clock.clone(),
        aiperf_results::playback::capture::CaptureBudget::default(),
    )
    .unwrap();
    let first = capture
        .reserve_model_call_terminal("first", "completed", Some(0), 0)
        .unwrap();
    let second = capture
        .reserve_model_call_terminal("second", "completed", Some(0), 0)
        .unwrap();
    let second = capture
        .complete_model_call_terminal(second, None, Some(1))
        .unwrap();
    assert!(receipt_state(&second).is_pending());
    drop(first);
    assert!(matches!(
        receipt_state(&second),
        Poll::Ready(Err(PlaybackCaptureError::RequiredEvidence))
    ));
    assert!(matches!(
        capture.capture_tool_call_terminal("host", "completed", Some(0)),
        Err(PlaybackCaptureError::RequiredEvidence)
    ));
    assert!(matches!(
        capture.finalize(cancelled_axes(), "cancelled"),
        Err(PlaybackCaptureError::RequiredEvidence)
    ));
}
