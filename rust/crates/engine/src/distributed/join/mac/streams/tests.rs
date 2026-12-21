// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn channels(side: SessionSide) -> MacChannels {
    MacChannels::new(
        SessionKeys {
            worker_to_controller: [1; 32],
            controller_to_worker: [2; 32],
        },
        side,
    )
}

#[test]
fn marker_floor_domains_are_stable_directional_bounded_and_replay_protected() {
    assert_eq!(MacPurpose::PhaseSignalReceipt as u16, 46);
    assert_eq!(MacPurpose::MarkerFloorRequest as u16, 47);
    assert_eq!(MacPurpose::MarkerFloorReply as u16, 48);
    for (purpose, side) in [
        (MacPurpose::MarkerFloorRequest, SessionSide::Worker),
        (MacPurpose::MarkerFloorReply, SessionSide::Controller),
    ] {
        let mut send = channels(side);
        let mut receive = channels(side.opposite());
        assert!(channels(side.opposite()).take_sender(purpose).is_err());
        let mut sender = send.take_sender(purpose).unwrap();
        let mut receiver = receive.take_receiver(purpose).unwrap();
        assert!(matches!(
            sender.seal(&vec![0; purpose.max_payload_bytes() + 1]),
            Err(JoinRejection::Limit)
        ));
        let wire = sender.seal(b"widths").unwrap().encode();
        let mut oversized_frame = wire.clone();
        oversized_frame.resize(MAC_FRAME_HEADER_BYTES + purpose.max_payload_bytes() + 1, 0);
        assert!(matches!(
            MacFrame::decode(&oversized_frame),
            Err(JoinRejection::Limit)
        ));
        let other = if purpose == MacPurpose::MarkerFloorRequest {
            MacPurpose::PhaseSignal
        } else {
            MacPurpose::PhaseSignalReceipt
        };
        let mut unrelated = channels(side.opposite()).take_receiver(other).unwrap();
        assert_eq!(
            unrelated.open(MacFrame::decode(&wire).unwrap()),
            Err(JoinRejection::Authentication)
        );
        assert_eq!(
            receiver.open(MacFrame::decode(&wire).unwrap()).unwrap(),
            b"widths"
        );
        assert_eq!(
            receiver.open(MacFrame::decode(&wire).unwrap()),
            Err(JoinRejection::Replay)
        );
    }
}

#[test]
fn closed_registry_and_directional_handles_are_take_once() {
    for side in [SessionSide::Worker, SessionSide::Controller] {
        let mut send = channels(side);
        let mut receive = channels(side.opposite());
        for (index, purpose) in MacPurpose::ALL.into_iter().enumerate() {
            assert_eq!(purpose.index(), index);
            assert_eq!(MacPurpose::from_wire(purpose as u16), Ok(purpose));
            if purpose.allows_sender(side) {
                let mut sender = send.take_sender(purpose).unwrap();
                let mut receiver = receive.take_receiver(purpose).unwrap();
                assert_eq!(receiver.open(sender.seal(b"x").unwrap()).unwrap(), b"x");
            } else {
                assert!(send.take_sender(purpose).is_err());
                assert!(receive.take_receiver(purpose).is_err());
            }
            assert!(send.take_sender(purpose).is_err());
            assert!(receive.take_receiver(purpose).is_err());
        }
    }
    for id in [0, RESERVED_PURPOSE_ID, u16::MAX] {
        assert!(MacPurpose::from_wire(id).is_err());
    }
    // The reserved id is skipped rather than reused: the neighbours keep
    // their authenticated wire ids.
    assert_eq!(MacPurpose::ArtifactDone as u16, 11);
    assert_eq!(MacPurpose::StreamingPlacementEvent as u16, 13);
    assert_eq!(MacPurpose::WorkerGroupFinalized as u16, 22);
    assert_eq!(MacPurpose::DatasetSubscribeReply as u16, 36);
    assert_eq!(MacPurpose::TerminalPartitionChunk as u16, 49);
}

#[test]
fn same_purpose_unary_reply_keys_reject_reflection_without_consuming_replay() {
    for purpose in [MacPurpose::Partition, MacPurpose::Heartbeat] {
        let mut worker = channels(SessionSide::Worker);
        let mut controller = channels(SessionSide::Controller);
        let mut worker_sender = worker.take_sender(purpose).unwrap();
        let mut worker_receiver = worker.take_receiver(purpose).unwrap();
        let mut controller_sender = controller.take_sender(purpose).unwrap();
        let mut controller_receiver = controller.take_receiver(purpose).unwrap();
        let request = worker_sender.seal(b"request").unwrap().encode();
        assert_eq!(
            worker_receiver.open(MacFrame::decode(&request).unwrap()),
            Err(JoinRejection::Authentication)
        );
        assert_eq!(
            controller_receiver
                .open(MacFrame::decode(&request).unwrap())
                .unwrap(),
            b"request"
        );
        let response = controller_sender.seal(b"reply").unwrap().encode();
        assert_eq!(
            controller_receiver.open(MacFrame::decode(&response).unwrap()),
            Err(JoinRejection::Authentication)
        );
        assert_eq!(
            worker_receiver
                .open(MacFrame::decode(&response).unwrap())
                .unwrap(),
            b"reply"
        );
    }
}

#[test]
fn pull_registry_caps_and_directional_keys_are_independent() {
    for (id, purpose, cap) in [
        (37, MacPurpose::PullMetadataRequest, 4096),
        (38, MacPurpose::PullMetadataReply, 4096),
        (39, MacPurpose::PullChunkRequest, 4096),
        (40, MacPurpose::PullChunkReply, 64 * 1024 + 4096),
        (41, MacPurpose::PullReleaseRequest, 4096),
        (42, MacPurpose::PullReleaseReply, 4096),
    ] {
        assert_eq!(purpose as u16, id);
        assert_eq!(MacPurpose::from_wire(id), Ok(purpose));
        assert_eq!(purpose.max_payload_bytes(), cap);
        // Dataset requests travel worker-to-controller; artifact requests
        // travel controller-to-worker. Replies use the opposite keyed root.
        for side in [SessionSide::Worker, SessionSide::Controller] {
            let mut sending = channels(side);
            let mut receiving = channels(side.opposite());
            let mut sender = sending.take_sender(purpose).unwrap();
            let mut reflected = sending.take_receiver(purpose).unwrap();
            let mut receiver = receiving.take_receiver(purpose).unwrap();
            let payload = vec![73; cap];
            let bytes = sender.seal(&payload).unwrap().encode();
            assert_eq!(
                reflected.open(MacFrame::decode(&bytes).unwrap()),
                Err(JoinRejection::Authentication)
            );
            assert_eq!((reflected.highest, reflected.seen), (0, 0));
            assert_eq!(
                receiver.open(MacFrame::decode(&bytes).unwrap()).unwrap(),
                payload
            );
            assert_eq!(
                receiver.open(MacFrame::decode(&bytes).unwrap()),
                Err(JoinRejection::Replay)
            );
            assert!(matches!(
                sender.seal(&vec![0; cap + 1]),
                Err(JoinRejection::Limit)
            ));
            let mut oversized = bytes;
            oversized.push(0);
            assert!(matches!(
                MacFrame::decode(&oversized),
                Err(JoinRejection::Limit)
            ));
            let next = sender.seal(b"after rejected oversize").unwrap();
            assert_eq!(next.sequence(), 2);
            assert_eq!(receiver.open(next).unwrap(), b"after rejected oversize");
        }
    }
}

#[test]
fn pull_request_and_reply_domains_cannot_be_relabelled() {
    for (request, reply) in [
        (
            MacPurpose::PullMetadataRequest,
            MacPurpose::PullMetadataReply,
        ),
        (MacPurpose::PullChunkRequest, MacPurpose::PullChunkReply),
        (MacPurpose::PullReleaseRequest, MacPurpose::PullReleaseReply),
    ] {
        for side in [SessionSide::Worker, SessionSide::Controller] {
            for (source, target) in [(request, reply), (reply, request)] {
                let mut sending = channels(side);
                let mut receiving = channels(side.opposite());
                let mut sender = sending.take_sender(source).unwrap();
                let mut receiver = receiving.take_receiver(source).unwrap();
                let mut wrong_domain = receiving.take_receiver(target).unwrap();
                let bytes = sender.seal(b"bound domain").unwrap().encode();
                let mut relabelled = bytes.clone();
                relabelled[8..10].copy_from_slice(&(target as u16).to_le_bytes());
                assert_eq!(
                    wrong_domain.open(MacFrame::decode(&relabelled).unwrap()),
                    Err(JoinRejection::Authentication)
                );
                assert_eq!((wrong_domain.highest, wrong_domain.seen), (0, 0));
                assert_eq!(
                    receiver.open(MacFrame::decode(&bytes).unwrap()).unwrap(),
                    b"bound domain"
                );
            }
        }
    }
}

#[tokio::test]
async fn delayed_control_and_credit_cannot_evict_each_other_in_either_direction() {
    for (side, delayed, busy) in [
        (
            SessionSide::Worker,
            MacPurpose::ControlAck,
            MacPurpose::CreditEvent,
        ),
        (
            SessionSide::Controller,
            MacPurpose::ControlPush,
            MacPurpose::CreditCommand,
        ),
        (
            SessionSide::Worker,
            MacPurpose::CreditEvent,
            MacPurpose::ControlAck,
        ),
        (
            SessionSide::Controller,
            MacPurpose::CreditCommand,
            MacPurpose::ControlPush,
        ),
        (
            SessionSide::Worker,
            MacPurpose::PullChunkReply,
            MacPurpose::CreditEvent,
        ),
        (
            SessionSide::Controller,
            MacPurpose::PullChunkReply,
            MacPurpose::CreditCommand,
        ),
        (
            SessionSide::Worker,
            MacPurpose::CreditEvent,
            MacPurpose::PullChunkReply,
        ),
        (
            SessionSide::Controller,
            MacPurpose::CreditCommand,
            MacPurpose::PullChunkReply,
        ),
    ] {
        let other = if side == SessionSide::Worker {
            SessionSide::Controller
        } else {
            SessionSide::Worker
        };
        let mut sending = channels(side);
        let mut receiving = channels(other);
        let mut delayed_send = sending.take_sender(delayed).unwrap();
        let mut delayed_receive = receiving.take_receiver(delayed).unwrap();
        let mut busy_send = sending.take_sender(busy).unwrap();
        let mut busy_receive = receiving.take_receiver(busy).unwrap();
        let (ready, held) = tokio::sync::oneshot::channel();
        let (release, wait) = tokio::sync::oneshot::channel();
        let pending = delayed_send.submit(b"delayed", |frame| async move {
            ready.send(frame.encode()).unwrap();
            wait.await.unwrap();
        });
        tokio::pin!(pending);
        let bytes = tokio::select! { bytes = held => bytes.unwrap(), _ = &mut pending => panic!("submission must be held") };
        // Exactly one busy frame in flight; no unbounded test queue hides loss.
        for _ in 0..512 {
            let frame = busy_send
                .submit(b"busy", |frame| async move { frame })
                .await
                .unwrap();
            assert_eq!(busy_receive.open(frame).unwrap(), b"busy");
        }
        assert_eq!(
            delayed_receive
                .open(MacFrame::decode(&bytes).unwrap())
                .unwrap(),
            b"delayed"
        );
        assert_eq!(
            delayed_receive.open(MacFrame::decode(&bytes).unwrap()),
            Err(JoinRejection::Replay)
        );
        release.send(()).unwrap();
        pending.await.unwrap();
    }
}

#[tokio::test]
async fn same_purpose_submits_keep_order_and_failed_sends_do_not_reuse_sequences() {
    let mut sender = channels(SessionSide::Worker)
        .take_sender(MacPurpose::Heartbeat)
        .unwrap();
    let mut receiver = channels(SessionSide::Controller)
        .take_receiver(MacPurpose::Heartbeat)
        .unwrap();
    for expected in 1..=3 {
        let frame = sender
            .submit(b"ordered", |frame| async move { frame })
            .await
            .unwrap();
        assert_eq!(frame.sequence(), expected);
        assert_eq!(receiver.open(frame).unwrap(), b"ordered");
    }
    for _ in 0..256 {
        sender
            .submit(b"lost", |_| async { Err::<(), _>(()) })
            .await
            .unwrap()
            .unwrap_err();
    }
    let frame = sender
        .submit(b"after gap", |frame| async move { frame })
        .await
        .unwrap();
    assert_eq!(frame.sequence(), 260);
    assert_eq!(receiver.open(frame).unwrap(), b"after gap");
}

#[test]
fn bounds_and_unknown_purposes_are_checked_before_allocation() {
    for size in [0, 1, MAC_FRAME_HEADER_BYTES - 1] {
        assert!(matches!(
            MacFrame::decode(&vec![0; size]),
            Err(JoinRejection::InvalidData)
        ));
    }
    let mut bytes = vec![0; MAC_FRAME_HEADER_BYTES];
    let unknown = u16::MAX;
    bytes[8..10].copy_from_slice(&unknown.to_le_bytes());
    assert!(matches!(
        MacFrame::decode(&bytes),
        Err(JoinRejection::InvalidData)
    ));
    let mut sender = channels(SessionSide::Controller)
        .take_sender(MacPurpose::JoinReply)
        .unwrap();
    let frame = sender
        .seal(&vec![42; MAX_JOIN_REPLY_PAYLOAD_BYTES])
        .unwrap();
    let mut bytes = frame.encode();
    assert!(MacFrame::decode(&bytes).is_ok());
    bytes[8..10].copy_from_slice(&(MacPurpose::ControlPush as u16).to_le_bytes());
    assert!(matches!(
        MacFrame::decode(&bytes),
        Err(JoinRejection::Limit)
    ));
    assert!(matches!(
        sender.seal(&vec![0; MAX_JOIN_REPLY_PAYLOAD_BYTES + 1]),
        Err(JoinRejection::Limit)
    ));
}

#[test]
fn preflight_receipt_has_its_own_controller_only_bounded_domain() {
    assert_eq!(MacPurpose::PreflightReceipt as u16, 45);
    assert_eq!(MacPurpose::PreflightReceipt.max_payload_bytes(), 33);
    assert!(
        channels(SessionSide::Worker)
            .take_sender(MacPurpose::PreflightReceipt)
            .is_err()
    );
    assert!(
        channels(SessionSide::Controller)
            .take_receiver(MacPurpose::PreflightReceipt)
            .is_err()
    );
    assert!(
        channels(SessionSide::Controller)
            .take_sender(MacPurpose::PreflightReceipt)
            .is_ok()
    );
    assert!(
        channels(SessionSide::Worker)
            .take_receiver(MacPurpose::PreflightReceipt)
            .is_ok()
    );
}

#[test]
fn phase_signal_receipt_is_a_separate_controller_only_domain() {
    assert_eq!(MacPurpose::PhaseSignalReceipt as u16, 46);
    assert_eq!(MacPurpose::PhaseSignalReceipt.max_payload_bytes(), 33);
    assert!(
        channels(SessionSide::Worker)
            .take_sender(MacPurpose::PhaseSignalReceipt)
            .is_err()
    );
    assert!(
        channels(SessionSide::Controller)
            .take_receiver(MacPurpose::PhaseSignalReceipt)
            .is_err()
    );
    assert!(
        channels(SessionSide::Controller)
            .take_sender(MacPurpose::PhaseSignalReceipt)
            .is_ok()
    );
    assert!(
        channels(SessionSide::Worker)
            .take_receiver(MacPurpose::PhaseSignalReceipt)
            .is_ok()
    );
}

#[test]
fn credit_receipts_are_role_directed_exactly_sized_and_replay_bound() {
    use aiperf_core::model::distributed::credit_flow::{
        CreditBatchReceipt, FlowDirection, ReceiptStatus,
    };
    // The registry cap is exactly the owning codec's fixed wire size.
    for (id, purpose) in [
        (43, MacPurpose::CreditCommandReceipt),
        (44, MacPurpose::CreditEventReceipt),
    ] {
        assert_eq!(purpose as u16, id);
        assert_eq!(MacPurpose::from_wire(id), Ok(purpose));
        assert_eq!(purpose.max_payload_bytes(), CreditBatchReceipt::WIRE_BYTES);
    }
    // Command receipts are only worker-sent; event receipts only
    // controller-sent; neither side holds the opposite handle.
    let mut worker = channels(SessionSide::Worker);
    let mut controller = channels(SessionSide::Controller);
    let mut command_receipt_sender = worker
        .take_sender(MacPurpose::CreditCommandReceipt)
        .unwrap();
    let mut command_receipt_receiver = controller
        .take_receiver(MacPurpose::CreditCommandReceipt)
        .unwrap();
    assert!(
        worker
            .take_receiver(MacPurpose::CreditCommandReceipt)
            .is_err()
    );
    assert!(
        controller
            .take_sender(MacPurpose::CreditCommandReceipt)
            .is_err()
    );
    let mut event_receipt_sender = controller
        .take_sender(MacPurpose::CreditEventReceipt)
        .unwrap();
    let mut event_receipt_receiver = worker
        .take_receiver(MacPurpose::CreditEventReceipt)
        .unwrap();
    assert!(
        controller
            .take_receiver(MacPurpose::CreditEventReceipt)
            .is_err()
    );
    assert!(worker.take_sender(MacPurpose::CreditEventReceipt).is_err());

    // A real fixed receipt round-trips each direction at exactly its cap.
    let receipt = CreditBatchReceipt {
        session_id: [7; 16],
        worker_group_id: 3,
        direction: FlowDirection::Commands,
        first_sequence: 1,
        last_sequence: 2,
        items: 2,
        sealed_bytes: 256,
        body_digest: [9; 32],
        status: ReceiptStatus::Dequeued,
    };
    let body = receipt.encode().unwrap();
    assert_eq!(body.len(), CreditBatchReceipt::WIRE_BYTES);
    let frame = command_receipt_sender.seal(&body).unwrap().encode();
    let opened = command_receipt_receiver
        .open(MacFrame::decode(&frame).unwrap())
        .unwrap();
    assert_eq!(CreditBatchReceipt::decode(&opened).unwrap(), receipt);
    // A re-delivered frame is replay, never a second receipt.
    assert_eq!(
        command_receipt_receiver.open(MacFrame::decode(&frame).unwrap()),
        Err(JoinRejection::Replay)
    );
    // One byte over the fixed receipt size is refused before allocation, and
    // the rejection consumes neither a sequence nor a replay position.
    assert!(matches!(
        command_receipt_sender.seal(&[0; CreditBatchReceipt::WIRE_BYTES + 1]),
        Err(JoinRejection::Limit)
    ));
    let mut oversized = frame.clone();
    oversized.push(0);
    assert!(matches!(
        MacFrame::decode(&oversized),
        Err(JoinRejection::Limit)
    ));
    let next = command_receipt_sender.seal(&body).unwrap();
    assert_eq!(next.sequence(), 2);
    assert_eq!(command_receipt_receiver.open(next).unwrap(), body);

    // The event receipt direction has its own key and counter.
    let event_receipt = CreditBatchReceipt {
        direction: FlowDirection::Events,
        ..receipt
    };
    let body = event_receipt.encode().unwrap();
    let frame = event_receipt_sender.seal(&body).unwrap();
    assert_eq!(frame.sequence(), 1);
    let opened = event_receipt_receiver
        .open(MacFrame::decode(&frame.encode()).unwrap())
        .unwrap();
    assert_eq!(CreditBatchReceipt::decode(&opened).unwrap(), event_receipt);
}

#[test]
fn credit_receipt_domains_cannot_be_relabelled_or_reflected() {
    // A command receipt relabelled as an event receipt fails authentication:
    // the purpose id rides inside the authenticator, and the two receipt
    // domains use opposite directional key roots.
    let mut worker = channels(SessionSide::Worker);
    let mut command_receipt_sender = worker
        .take_sender(MacPurpose::CreditCommandReceipt)
        .unwrap();
    let mut event_receipt_receiver = worker
        .take_receiver(MacPurpose::CreditEventReceipt)
        .unwrap();
    let bytes = command_receipt_sender.seal(b"receipt").unwrap().encode();
    let mut relabelled = bytes.clone();
    relabelled[8..10].copy_from_slice(&(MacPurpose::CreditEventReceipt as u16).to_le_bytes());
    assert_eq!(
        event_receipt_receiver.open(MacFrame::decode(&relabelled).unwrap()),
        Err(JoinRejection::Authentication)
    );
    assert_eq!(
        (event_receipt_receiver.highest, event_receipt_receiver.seen),
        (0, 0)
    );

    // Neither request stream opens under the opposite receipt domain, and a
    // receipt never opens under its request's domain.
    for (sender_side, wire_purpose, receive_purpose) in [
        (
            SessionSide::Controller,
            MacPurpose::CreditCommand,
            MacPurpose::CreditEventReceipt,
        ),
        (
            SessionSide::Worker,
            MacPurpose::CreditEvent,
            MacPurpose::CreditCommandReceipt,
        ),
        (
            SessionSide::Worker,
            MacPurpose::CreditCommandReceipt,
            MacPurpose::CreditEvent,
        ),
        (
            SessionSide::Controller,
            MacPurpose::CreditEventReceipt,
            MacPurpose::CreditCommand,
        ),
    ] {
        let mut sending = channels(sender_side);
        let mut receiving = channels(sender_side.opposite());
        let mut sender = sending.take_sender(wire_purpose).unwrap();
        let mut wrong = receiving.take_receiver(receive_purpose).unwrap();
        let bytes = sender.seal(b"batch").unwrap().encode();
        assert_eq!(
            wrong.open(MacFrame::decode(&bytes).unwrap()),
            Err(JoinRejection::Authentication)
        );
        assert_eq!((wrong.highest, wrong.seen), (0, 0));
    }
}

#[test]
fn terminal_partition_caps_preserve_eager_frame_ceiling_without_raising_other_purposes() {
    use crate::distributed::transport::{HANDLER_PARTITION, HANDLER_STORE_PARTITION};
    for purpose in MacPurpose::ALL {
        let expected = match purpose {
            MacPurpose::Partition | MacPurpose::StorePartition => {
                MAX_TERMINAL_PARTITION_PAYLOAD_BYTES
            }
            MacPurpose::JoinReply => MAX_JOIN_REPLY_PAYLOAD_BYTES,
            MacPurpose::PullChunkReply => 64 * 1024 + 4096,
            MacPurpose::PullMetadataRequest
            | MacPurpose::PullMetadataReply
            | MacPurpose::PullChunkRequest
            | MacPurpose::PullReleaseRequest
            | MacPurpose::PullReleaseReply => 4096,
            MacPurpose::CreditCommandReceipt | MacPurpose::CreditEventReceipt => 88,
            MacPurpose::PreflightReceipt | MacPurpose::PhaseSignalReceipt => 33,
            _ => MAX_MAC_PAYLOAD_BYTES,
        };
        assert_eq!(purpose.max_payload_bytes(), expected);
    }
    for (purpose, handler) in [
        (MacPurpose::Partition, HANDLER_PARTITION),
        (MacPurpose::StorePartition, HANDLER_STORE_PARTITION),
    ] {
        let payload = vec![73; MAX_TERMINAL_PARTITION_PAYLOAD_BYTES];
        assert!(payload.len() > MAX_MAC_PAYLOAD_BYTES);
        let mut sender = channels(SessionSide::Worker).take_sender(purpose).unwrap();
        let mut receiver = channels(SessionSide::Controller)
            .take_receiver(purpose)
            .unwrap();
        let frame = sender.seal(&payload).unwrap();
        let bytes = frame.encode();
        assert!(
            bytes.len() + ACTIVE_MESSAGE_FIXED_HEADER_BYTES + handler.len()
                <= TERMINAL_TRANSPORT_FRAME_BYTES
        );
        assert_eq!(
            receiver.open(MacFrame::decode(&bytes).unwrap()).unwrap(),
            payload
        );
        assert!(matches!(
            sender.seal(&vec![0; MAX_TERMINAL_PARTITION_PAYLOAD_BYTES + 1]),
            Err(JoinRejection::Limit)
        ));
        let mut oversized = bytes;
        oversized.push(0);
        assert!(matches!(
            MacFrame::decode(&oversized),
            Err(JoinRejection::Limit)
        ));
        // Rejection did not consume the next sequence or replay position.
        let next = sender.seal(b"after rejected oversize").unwrap();
        assert_eq!(next.sequence(), 2);
        assert_eq!(receiver.open(next).unwrap(), b"after rejected oversize");
    }
}

#[test]
fn sequence_exhaustion_forgery_and_zero_do_not_mutate_accepted_state() {
    let purpose = MacPurpose::Heartbeat;
    let mut sender = MacPurposeSender {
        purpose,
        key: [1; 32],
        next_sequence: u64::MAX - 1,
    };
    assert!(matches!(
        sender.seal(&vec![0; MAX_MAC_PAYLOAD_BYTES + 1]),
        Err(JoinRejection::Limit)
    ));
    assert_eq!(sender.next_sequence, u64::MAX - 1);
    assert_eq!(sender.seal(b"last").unwrap().sequence(), u64::MAX - 1);
    assert!(matches!(
        sender.seal(b"exhausted"),
        Err(JoinRejection::SequenceExhausted)
    ));
    let mut receiver = MacPurposeReceiver {
        purpose,
        key: [1; 32],
        highest: 0,
        seen: 0,
    };
    let zero = MacFrame {
        sequence: 0,
        purpose,
        payload: b"x".to_vec(),
        authenticator: frame_tag(&[1; 32], 0, purpose, b"x"),
    };
    assert_eq!(receiver.open(zero), Err(JoinRejection::Replay));
    let mut sender = MacPurposeSender {
        purpose,
        key: [1; 32],
        next_sequence: 1,
    };
    let bytes = sender.seal(b"x").unwrap().encode();
    let mut forged = bytes.clone();
    forged[0] = 2;
    assert_eq!(
        receiver.open(MacFrame::decode(&forged).unwrap()),
        Err(JoinRejection::Authentication)
    );
    assert_eq!((receiver.highest, receiver.seen), (0, 0));
    assert_eq!(
        receiver.open(MacFrame::decode(&bytes).unwrap()).unwrap(),
        b"x"
    );
}
