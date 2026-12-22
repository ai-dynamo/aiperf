// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One suite-owned IO thread for bounded native completion records.

use std::{
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    thread::JoinHandle,
};

use aiperf_results::records::record_lane::EvalNodeRecordArtifact;
use aiperf_results::records::writers::{
    CompletedRecordPermit, CompletedRecordSink, CompletionRecord, EvalRunRecordRow,
    RecordReservation,
};
use tokio::sync::{mpsc, oneshot};

type Delivery = Result<EvalRunRecordRow, String>;

#[derive(Clone)]
pub(crate) struct NodeRecordSender {
    sender: mpsc::Sender<Delivery>,
}

struct RecordPermit {
    permit: mpsc::OwnedPermit<Delivery>,
}

impl CompletedRecordPermit for RecordPermit {
    fn publish(self: Box<Self>, row: CompletionRecord) {
        self.permit.send(row.map_err(|error| format!("{error:#}")));
    }
}

impl CompletedRecordSink for NodeRecordSender {
    fn reserve(&self) -> RecordReservation<'_> {
        Box::pin(async move {
            let permit = self.sender.clone().reserve_owned().await.map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "node-record writer closed before capacity admission",
                )
            })?;
            Ok(Box::new(RecordPermit { permit }) as Box<dyn CompletedRecordPermit>)
        })
    }
}

/// Holds no producer sender: closing worker contexts must establish receiver EOF.
pub(crate) struct NodeRecordLane {
    terminal: oneshot::Receiver<Result<(), String>>,
    thread: Option<JoinHandle<Result<(), String>>>,
}

impl NodeRecordLane {
    pub(crate) fn start(
        artifact: EvalNodeRecordArtifact,
        capacity: NonZeroUsize,
    ) -> Result<(Self, NodeRecordSender), String> {
        Self::start_with(artifact, capacity, write_records)
    }

    fn start_with(
        artifact: EvalNodeRecordArtifact,
        capacity: NonZeroUsize,
        write: impl FnOnce(EvalNodeRecordArtifact, mpsc::Receiver<Delivery>) -> Result<(), String>
        + Send
        + 'static,
    ) -> Result<(Self, NodeRecordSender), String> {
        let (sender, receiver) = mpsc::channel(capacity.get());
        let (terminal, observed) = oneshot::channel();
        let thread = std::thread::Builder::new()
            .name("eval-record-writer".into())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| write(artifact, receiver)))
                    .unwrap_or_else(|_| Err("node-record writer panicked".into()));
                // An early wakeup is not the authority: finish joins and checks
                // the same result even when nobody was polling this receiver.
                let _ = terminal.send(result.clone());
                result
            })
            .map_err(|error| format!("starting node-record writer: {error}"))?;
        Ok((
            Self {
                terminal: observed,
                thread: Some(thread),
            },
            NodeRecordSender { sender },
        ))
    }

    pub(crate) async fn terminal(&mut self) -> Result<(), String> {
        (&mut self.terminal)
            .await
            .map_err(|_| "node-record writer terminal status was lost".to_owned())?
    }

    /// Call after worker shutdown has retired every producer/permit.
    pub(crate) fn finish(mut self) -> Result<(), String> {
        self.join()
    }

    fn join(&mut self) -> Result<(), String> {
        match self.thread.take() {
            Some(thread) => thread
                .join()
                .map_err(|_| "joining node-record writer failed".to_owned())?,
            None => Ok(()),
        }
    }
}

impl Drop for NodeRecordLane {
    fn drop(&mut self) {
        // The lane is created before the worker pool. Its independent receiver
        // keeps progressing while pool Drop settles and joins worker threads.
        if let Err(error) = self.join() {
            tracing::error!(%error, "node-record writer failed during suite cleanup");
        }
    }
}

fn write_records(
    artifact: EvalNodeRecordArtifact,
    mut receiver: mpsc::Receiver<Delivery>,
) -> Result<(), String> {
    while let Some(row) = receiver.blocking_recv() {
        let row = row?;
        artifact.append_row(&row).map_err(|error| {
            format!(
                "appending node-record artifact {}: {error:#}",
                artifact.destination()
            )
        })?;
    }
    artifact.finish().map_err(|error| {
        format!(
            "finishing node-record artifact {}: {error:#}",
            artifact.destination()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::captured::{CapturedModelOutput, CapturedRecord};

    fn row(id: u128) -> EvalRunRecordRow {
        EvalRunRecordRow::from_eval_node(&CapturedRecord {
            uuid: uuid::Uuid::from_u128(id),
            x_correlation_id: format!("completion-{id}"),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: aiperf_core::model::metrics::RecordIngest::minimal(
                1,
                2,
                aiperf_core::model::metrics::Phase::Profiling,
            ),
        })
    }

    #[tokio::test(flavor = "current_thread")]
    async fn capacity_one_waits_and_writer_progresses_through_synchronous_join() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("completion.jsonl");
        let artifact = EvalNodeRecordArtifact::open(&path).unwrap();
        let (release, gate) = std::sync::mpsc::sync_channel(1);
        let (lane, sender) =
            NodeRecordLane::start_with(artifact, NonZeroUsize::MIN, move |artifact, receiver| {
                gate.recv().unwrap();
                write_records(artifact, receiver)
            })
            .unwrap();
        sender.reserve().await.unwrap().publish(Ok(row(2)));
        {
            let next = sender.reserve();
            tokio::pin!(next);
            tokio::select! {
                biased;
                _ = &mut next => panic!("full capacity-one lane must await"),
                _ = tokio::task::yield_now() => {},
            }
            release.send(()).unwrap();
            next.await.unwrap().publish(Ok(row(1)));
        }
        let worker_sender = sender.clone();
        let worker = std::thread::spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
                .block_on(async move {
                    worker_sender.reserve().await.unwrap().publish(Ok(row(3)));
                });
        });
        drop(sender);
        worker.join().unwrap();
        lane.finish().unwrap();
        let rows: Vec<serde_json::Value> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            rows.iter()
                .map(|row| row["metadata"]["x_correlation_id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["completion-2", "completion-1", "completion-3"]
        );
    }

    #[tokio::test]
    async fn writer_failure_or_panic_closes_reservations_and_remains_fatal_at_join() {
        for panic in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let artifact =
                EvalNodeRecordArtifact::open(&directory.path().join("rows.jsonl")).unwrap();
            let (mut lane, sender) = NodeRecordLane::start_with(
                artifact,
                NonZeroUsize::MIN,
                move |_artifact, mut receiver| {
                    assert!(receiver.blocking_recv().unwrap().is_ok());
                    assert!(!panic, "fixture writer panic");
                    Err("fixture writer failure".into())
                },
            )
            .unwrap();
            sender.reserve().await.unwrap().publish(Ok(row(1)));
            assert!(lane.terminal().await.is_err());
            assert!(sender.reserve().await.is_err());
            drop(sender);
            assert!(lane.finish().is_err());
        }
    }

    #[tokio::test]
    async fn projection_failure_and_zero_row_final_failure_suppress_success() {
        let directory = tempfile::tempdir().unwrap();
        let artifact =
            EvalNodeRecordArtifact::open(&directory.path().join("projection.jsonl")).unwrap();
        let (mut lane, sender) = NodeRecordLane::start(artifact, NonZeroUsize::MIN).unwrap();
        sender
            .reserve()
            .await
            .unwrap()
            .publish(Err(
                std::io::Error::other("fixture projection failure").into()
            ));
        assert!(lane.terminal().await.is_err());
        drop(sender);
        assert!(lane.finish().is_err());

        let artifact = EvalNodeRecordArtifact::open(&directory.path().join("empty.jsonl")).unwrap();
        let (mut lane, sender) =
            NodeRecordLane::start_with(artifact, NonZeroUsize::MIN, |_artifact, mut receiver| {
                assert!(receiver.blocking_recv().is_none());
                Err("fixture final-flush failure".into())
            })
            .unwrap();
        drop(sender);
        assert!(lane.terminal().await.is_err());
        assert!(lane.finish().is_err());
    }
}
