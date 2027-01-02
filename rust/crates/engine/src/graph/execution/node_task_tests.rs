// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Producer-time playback witness and causal ordering controls.

use super::*;
use {
    aiperf_results::playback::bundle::EventDetail,
    aiperf_results::playback::bundle::PlaybackOutcomeAxes,
};

fn fixture() -> (Rc<EngineGraphSink>, Rc<aiperf_core::clock::SimClock>) {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    clock.advance_to(1_000);
    let mut sink = super::super::tests::empty_engine_graph_sink();
    sink.clock = clock.clone();
    sink.run_origin_ns = 1_000;
    *sink.playback_capture.borrow_mut() = Some(
        playback_capture::RecordedReplayPlaybackCapture::attach_and_start(
            clock.clone(),
            aiperf_results::playback::capture::CaptureBudget::default(),
        )
        .unwrap(),
    );
    (Rc::new(sink), clock)
}

#[test]
fn producer_witness_reserves_before_parallel_tool_and_late_counts() {
    let (sink, clock) = fixture();
    let uuid = Uuid::from_u128(1);
    let first = PlaybackTerminalObserver::new(sink.clone(), uuid, "first".into());
    clock.advance_to(1_100);
    first.on_operation_settled(uuid, ReplayTerminalStatus::Completed, 10, 100);
    first.on_operation_settled(uuid, ReplayTerminalStatus::Completed, 10, 100);
    let second_id = Uuid::from_u128(2);
    let second = PlaybackTerminalObserver::new(sink.clone(), second_id, "second".into());
    clock.advance_to(1_200);
    second.on_operation_settled(second_id, ReplayTerminalStatus::Canceled, 20, 200);
    clock.advance_to(1_300);
    let mut capture_slot = sink.playback_capture.borrow_mut();
    let capture = capture_slot.as_mut().unwrap();
    capture
        .capture_tool_call_terminal("host", "completed", Some(5))
        .unwrap();
    capture.freeze_trace_terminal();
    let fallback = OperationSettlement {
        terminal: ReplayTerminalStatus::Failed,
        at_ns: 9_000,
    };
    let second = second
        .take_reservation(fallback)
        .unwrap()
        .expect("reservation exists while the capture is enabled");
    assert_eq!(second.event.observed_ns, 1_200);
    assert_eq!(second.event.event_id, "model-call-1");
    let second = capture
        .complete_model_call_terminal(second, Some(3), Some(7))
        .unwrap();
    let mut waiting = Box::pin(second.wait());
    assert!(
        waiting
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
            .is_pending()
    );
    let first = first
        .take_reservation(fallback)
        .unwrap()
        .expect("reservation exists while the capture is enabled");
    assert_eq!(first.event.observed_ns, 1_100);
    let EventDetail::ModelCallTerminal(detail) = &first.event.detail else {
        panic!("model terminal")
    };
    assert_eq!(detail.elapsed_ns, Some(90));
    capture
        .complete_model_call_terminal(first, Some(2), Some(5))
        .unwrap();
    assert!(
        waiting
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
            .is_ready()
    );
    drop(waiting);
    drop(second);
    drop(capture_slot);
    // Take the same capture; no replacement event is synthesized at report time.
    let capture = sink.playback_capture.borrow_mut().take().unwrap();
    let events = capture
        .finalize(
            PlaybackOutcomeAxes {
                result_state: "failed".into(),
                integrity_state: "invalid_runtime".into(),
                comparability: false,
            },
            "cancelled",
        )
        .unwrap()
        .events()
        .to_vec();
    assert_eq!(
        events
            .iter()
            .map(|event| event.offset_ns)
            .collect::<Vec<_>>(),
        [0, 100, 200, 300, 300]
    );
    for pair in events.windows(2) {
        assert_eq!(pair[1].parent_event_ids, [pair[0].event_id.clone()]);
    }
}

#[test]
fn conflicting_or_failed_original_witness_never_falls_back() {
    let (sink, _) = fixture();
    let uuid = Uuid::from_u128(3);
    let observer = PlaybackTerminalObserver::new(sink.clone(), uuid, "conflict".into());
    observer.on_operation_settled(uuid, ReplayTerminalStatus::Completed, 0, 100);
    observer.on_operation_settled(uuid, ReplayTerminalStatus::Canceled, 0, 100);
    assert!(
        observer
            .take_reservation(OperationSettlement {
                terminal: ReplayTerminalStatus::Completed,
                at_ns: 200,
            })
            .is_err()
    );
    let failed = PlaybackTerminalObserver::new(sink.clone(), uuid, "busy".into());
    let held = sink.playback_capture.borrow_mut();
    failed.on_operation_settled(uuid, ReplayTerminalStatus::Completed, 0, 100);
    drop(held);
    assert!(failed.original.get().is_some());
    assert!(
        failed
            .take_reservation(OperationSettlement {
                terminal: ReplayTerminalStatus::Completed,
                at_ns: 200,
            })
            .is_err()
    );
}

#[test]
fn missing_original_span_fallback_does_not_invent_elapsed_time() {
    let (sink, _) = fixture();
    let observer = PlaybackTerminalObserver::new(sink, Uuid::from_u128(4), "prewire".into());
    let reservation = observer
        .take_reservation(OperationSettlement {
            terminal: ReplayTerminalStatus::Canceled,
            at_ns: 200,
        })
        .unwrap()
        .expect("reservation exists while the capture is enabled");
    assert_eq!(reservation.event.observed_ns, 1_200);
    let EventDetail::ModelCallTerminal(detail) = &reservation.event.detail else {
        panic!("model terminal")
    };
    assert_eq!(detail.elapsed_ns, None);
    assert_eq!(detail.status_class, "cancelled");
}
