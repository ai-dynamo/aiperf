// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cold-tail receipts retain recovery data without changing the settled result.

use super::*;
use crate::distributed::transport::{
    RequestCheckpointBundle, RequestCheckpointChunk, WorkerGroupTransportError,
};
use aiperf_core::clock::SimClock;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

enum End {
    Pending,
    Eof,
    Error,
}

struct Tail {
    messages: VecDeque<WorkerGroupMessage>,
    end: End,
    polls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl ControllerTransport for Tail {
    async fn recv(
        &mut self,
    ) -> std::result::Result<Option<Inbound<WorkerGroupMessage>>, WorkerGroupTransportError> {
        self.polls.fetch_add(1, Ordering::SeqCst);
        if let Some(message) = self.messages.pop_front() {
            return Ok(Some(Inbound::scripted(message)));
        }
        match self.end {
            End::Pending => std::future::pending().await,
            End::Eof => Ok(None),
            End::Error => Err(WorkerGroupTransportError::Io("tail fault".into())),
        }
    }

    fn try_recv(
        &mut self,
    ) -> std::result::Result<Option<Inbound<WorkerGroupMessage>>, WorkerGroupTransportError> {
        if let Some(message) = self.messages.pop_front() {
            return Ok(Some(Inbound::scripted(message)));
        }
        match self.end {
            End::Pending | End::Eof => Ok(None),
            End::Error => Err(WorkerGroupTransportError::Io("tail fault".into())),
        }
    }
}

fn chunk(sequence: u64, bytes: &[u8]) -> WorkerGroupMessage {
    WorkerGroupMessage::RequestCheckpointChunk(Box::new(RequestCheckpointChunk {
        worker_group_id: 0,
        sequence,
        bytes: bytes.to_vec(),
    }))
}

fn bundle(row_count: u64, bytes: usize) -> WorkerGroupMessage {
    WorkerGroupMessage::RequestCheckpointBundle(Box::new(RequestCheckpointBundle {
        worker_group_id: 0,
        chunk_count: 1,
        row_count,
        byte_length: bytes as u64,
    }))
}

struct ChannelTail(tokio::sync::mpsc::Receiver<WorkerGroupMessage>);

#[async_trait::async_trait]
impl ControllerTransport for ChannelTail {
    async fn recv(
        &mut self,
    ) -> std::result::Result<Option<Inbound<WorkerGroupMessage>>, WorkerGroupTransportError> {
        Ok(self.0.recv().await.map(Inbound::scripted))
    }

    fn try_recv(
        &mut self,
    ) -> std::result::Result<Option<Inbound<WorkerGroupMessage>>, WorkerGroupTransportError> {
        match self.0.try_recv() {
            Ok(message) => Ok(Some(Inbound::scripted(message))),
            Err(
                tokio::sync::mpsc::error::TryRecvError::Empty
                | tokio::sync::mpsc::error::TryRecvError::Disconnected,
            ) => Ok(None),
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn replacement_freezes_advisory_prefix_without_successor_rows_or_retirement() {
    let root = tempfile::tempdir().unwrap();
    let predecessor = b"{\"metadata\":{\"x_request_id\":\"predecessor\"}}\n";
    let successor = b"{\"metadata\":{\"x_request_id\":\"successor\"}}\n";
    let mut writer =
        RequestCheckpointWriter::new(root.path().into(), "records.jsonl".into(), 1, 1).await;
    writer.accept_chunk(
        RequestCheckpointChunk {
            worker_group_id: 0,
            sequence: 0,
            bytes: predecessor.to_vec(),
        },
        0,
    );
    writer.degrade("worker replacement froze the advisory predecessor checkpoint".to_owned());
    // Even a contiguous sequence cannot extend the retired population.
    writer.accept_chunk(
        RequestCheckpointChunk {
            worker_group_id: 0,
            sequence: 1,
            bytes: successor.to_vec(),
        },
        1,
    );
    let (receipt, failure) = writer.close(&BTreeMap::new()).await;
    assert!(failure.unwrap().contains("worker replacement"));
    let checkpoint = root.path().join("checkpoints/records.jsonl");
    assert_eq!(std::fs::read(&checkpoint).unwrap(), predecessor);
    let canonical =
        aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path()).unwrap();
    canonical
        .publish_artifact_replace(Path::new("records.jsonl"), successor)
        .unwrap();
    drop(receipt); // No successor export may exercise predecessor retirement authority.
    assert_eq!(
        std::fs::read(root.path().join("records.jsonl")).unwrap(),
        successor
    );
    assert_eq!(std::fs::read(checkpoint).unwrap(), predecessor);
}

#[tokio::test(flavor = "current_thread")]
async fn real_mpsc_final_pass_drains_when_cooperative_budget_is_exhausted() {
    tokio::task::LocalSet::new()
        .run_until(async {
            tokio::task::spawn_local(async {
                let root = tempfile::tempdir().unwrap();
                let clock = SimClock::new();
                let row = b"{\"metadata\":{\"x_request_id\":\"budget-tail\"}}\n";
                let mut writer = Some(
                    RequestCheckpointWriter::new(root.path().into(), "records.jsonl".into(), 1, 1)
                        .await,
                );
                let (sender, receiver) = tokio::sync::mpsc::channel(1024);
                // Cross the pinned Tokio cooperative allowance (128 receives)
                // inside the final pass, not before select! can refresh it. Only
                // the final two frames reach the bounded checkpoint writer.
                for index in 0..256 {
                    sender
                        .try_send(WorkerGroupMessage::PhaseSignal {
                            worker_group_id: 0,
                            phase: format!("stopped-{index}"),
                            signal: crate::distributed::transport::WorkerGroupPhaseSignal::Complete,
                        })
                        .unwrap();
                }
                sender.try_send(chunk(0, row)).unwrap();
                sender.try_send(bundle(1, row.len())).unwrap();
                let mut transport = ChannelTail(receiver);
                assert_eq!(transport.0.len(), 258);
                let result = drive_checkpoint_tail(
                    std::future::ready(42),
                    Some(&mut transport),
                    &mut writer,
                    &clock,
                    None,
                )
                .await;
                assert_eq!(result, 42);
                assert_eq!(
                    transport.0.len(),
                    0,
                    "cooperative Pending must not be mistaken for an empty receipt queue"
                );
                let (receipt, failure) = writer.take().unwrap().close(&BTreeMap::new()).await;
                assert!(failure.is_none(), "{failure:?}");
                assert_eq!(receipt.unwrap().row_count, 1);
                assert_eq!(
                    std::fs::read(root.path().join("checkpoints/records.jsonl")).unwrap(),
                    row
                );
            })
            .await
            .unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn finalization_ready_with_queued_closing_bundle_retains_exact_rows() {
    let root = tempfile::tempdir().unwrap();
    let clock = SimClock::new();
    let row = b"{\"metadata\":{\"x_request_id\":\"late-sibling\"}}\n";
    let mut writer =
        Some(RequestCheckpointWriter::new(root.path().into(), "records.jsonl".into(), 1, 1).await);
    let mut transport = Tail {
        messages: [chunk(0, row), bundle(1, row.len())].into(),
        end: End::Pending,
        polls: Arc::default(),
    };
    let result = drive_checkpoint_tail(
        std::future::ready(Err::<(), _>("original failure")),
        Some(&mut transport),
        &mut writer,
        &clock,
        None,
    )
    .await;
    assert_eq!(result, Err("original failure"));
    let (receipt, failure) = writer.take().unwrap().close(&BTreeMap::new()).await;
    assert!(failure.is_none(), "{failure:?}");
    let receipt = receipt.unwrap();
    assert_eq!(receipt.row_count, 1);
    assert_eq!(receipt.byte_length, row.len() as u64);
    assert_eq!(
        std::fs::read(root.path().join("checkpoints/records.jsonl")).unwrap(),
        row
    );
    assert!(!root.path().join(".aiperf_results_ready.json").exists());
}

#[tokio::test(flavor = "current_thread")]
async fn closed_or_failed_tail_is_disabled_without_restarting_the_wait() {
    for end in [End::Eof, End::Error] {
        let polls = Arc::new(AtomicUsize::new(0));
        let mut transport = Tail {
            messages: VecDeque::new(),
            end,
            polls: polls.clone(),
        };
        let mut writer = None;
        let clock = SimClock::new();
        let wait = async {
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            Err::<(), _>("original failure")
        };
        assert_eq!(
            drive_checkpoint_tail(wait, Some(&mut transport), &mut writer, &clock, None).await,
            Err("original failure")
        );
        assert_eq!(
            polls.load(Ordering::SeqCst),
            1,
            "EOF/error cannot spin or be polled again"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn late_tail_preserves_sequence_row_and_byte_guards() {
    let row = b"{\"metadata\":{\"x_request_id\":\"retained\"}}\n";
    let cases = [
        (
            "gap",
            vec![chunk(0, row), chunk(2, row), bundle(1, row.len())],
        ),
        (
            "duplicate chunk",
            vec![chunk(0, row), chunk(0, row), bundle(1, row.len())],
        ),
        (
            "duplicate bundle",
            vec![chunk(0, row), bundle(1, row.len()), bundle(1, row.len())],
        ),
        (
            "partial row",
            vec![
                chunk(0, row),
                chunk(1, &row[..row.len() - 1]),
                WorkerGroupMessage::RequestCheckpointBundle(Box::new(RequestCheckpointBundle {
                    worker_group_id: 0,
                    chunk_count: 2,
                    row_count: 1,
                    byte_length: (row.len() * 2 - 1) as u64,
                })),
            ],
        ),
        ("wrong row count", vec![chunk(0, row), bundle(2, row.len())]),
        (
            "wrong byte count",
            vec![chunk(0, row), bundle(1, row.len() + 1)],
        ),
    ];
    for (label, messages) in cases {
        let root = tempfile::tempdir().unwrap();
        let clock = SimClock::new();
        let mut writer = Some(
            RequestCheckpointWriter::new(root.path().into(), "records.jsonl".into(), 1, 1).await,
        );
        let mut transport = Tail {
            messages: messages.into(),
            end: End::Eof,
            polls: Arc::default(),
        };
        let original = drive_checkpoint_tail(
            std::future::ready("settled failure"),
            Some(&mut transport),
            &mut writer,
            &clock,
            None,
        )
        .await;
        assert_eq!(original, "settled failure");
        let (_, failure) = writer.take().unwrap().close(&BTreeMap::new()).await;
        let expected = match label {
            "gap" | "duplicate chunk" => "sequence mismatch",
            "duplicate bundle" => "duplicate request checkpoint closing bundle",
            "partial row" => "incomplete JSONL row",
            "wrong row count" => "row count mismatch",
            "wrong byte count" => "byte count mismatch",
            _ => panic!("unexpected test case"),
        };
        assert!(
            failure
                .as_deref()
                .is_some_and(|error| error.contains(expected)),
            "{label}: expected {expected}, got {failure:?}"
        );
        assert_eq!(
            std::fs::read(root.path().join("checkpoints/records.jsonl")).unwrap(),
            row,
            "{label}: retain the exact valid prefix before the rejected receipt"
        );
        assert!(!root.path().join(".aiperf_results_ready.json").exists());
    }
}
