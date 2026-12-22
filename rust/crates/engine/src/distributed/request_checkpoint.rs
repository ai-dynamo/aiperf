// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, explicitly degraded worker-side request checkpoint production.

use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use flume::Sender;

use aiperf_core::model::metrics::accumulator::{MetricsConfig, RecordMetricValues};
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_results::records::request_checkpoint::RequestCheckpointSink;
use aiperf_results::records::writers::OutputsWallClock;
use anyhow::{Context, Result, ensure};

use crate::distributed::transport::{
    RequestCheckpointBundle, RequestCheckpointChunk, WorkerGroupMessage,
};
use crate::distributed::worker_group::WorkerGroupRecordsShipper;

// Allow several 512 KiB chunks' worth of ordinary multi-KiB rows to queue while
// one acknowledged transport frame is in flight. Saturation remains an explicit
// degraded condition rather than reactor-blocking backpressure.
const CHECKPOINT_QUEUE_MESSAGES: usize = 256;

#[derive(Debug)]
struct CheckpointChunker {
    worker_group_id: u32,
    next_sequence: u64,
    row_count: u64,
    byte_length: u64,
    pending: VecDeque<u8>,
}

impl CheckpointChunker {
    fn new(worker_group_id: u32) -> Self {
        Self {
            worker_group_id,
            next_sequence: 0,
            row_count: 0,
            byte_length: 0,
            pending: VecDeque::new(),
        }
    }

    fn push_row(
        &mut self,
        row: Vec<u8>,
        mut send: impl FnMut(WorkerGroupMessage) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            !row.is_empty(),
            "checkpoint serializer emitted an empty row"
        );
        ensure!(
            row.last() == Some(&b'\n'),
            "checkpoint serializer emitted a row without its newline"
        );
        self.row_count = self
            .row_count
            .checked_add(1)
            .context("request checkpoint row count overflow")?;
        self.byte_length = self
            .byte_length
            .checked_add(row.len() as u64)
            .context("request checkpoint byte count overflow")?;
        self.pending.extend(row);
        self.drain_full_chunks(&mut send)
    }

    fn drain_full_chunks(
        &mut self,
        send: &mut impl FnMut(WorkerGroupMessage) -> Result<()>,
    ) -> Result<()> {
        while self.pending.len() >= crate::distributed::DEFAULT_CHUNK_BYTES {
            send(self.next_chunk(crate::distributed::DEFAULT_CHUNK_BYTES))?;
        }
        Ok(())
    }

    fn flush_partial(
        &mut self,
        send: &mut impl FnMut(WorkerGroupMessage) -> Result<()>,
    ) -> Result<()> {
        if !self.pending.is_empty() {
            let length = self.pending.len();
            send(self.next_chunk(length))?;
        }
        Ok(())
    }

    fn next_chunk(&mut self, length: usize) -> WorkerGroupMessage {
        let bytes: Vec<_> = self.pending.drain(..length).collect();
        let chunk = RequestCheckpointChunk {
            worker_group_id: self.worker_group_id,
            sequence: self.next_sequence,
            bytes,
        };
        self.next_sequence += 1;
        WorkerGroupMessage::RequestCheckpointChunk(Box::new(chunk))
    }

    fn finish(mut self, mut send: impl FnMut(WorkerGroupMessage) -> Result<()>) -> Result<()> {
        self.drain_full_chunks(&mut send)?;
        if !self.pending.is_empty() {
            let length = self.pending.len();
            send(self.next_chunk(length))?;
        }
        send(WorkerGroupMessage::RequestCheckpointBundle(Box::new(
            RequestCheckpointBundle {
                worker_group_id: self.worker_group_id,
                chunk_count: self.next_sequence,
                row_count: self.row_count,
                byte_length: self.byte_length,
            },
        )))
    }
}

#[derive(Debug)]
pub(crate) enum CheckpointCommand {
    Row(Vec<u8>),
    Flush,
    Finish { certify: bool },
}

struct CheckpointProducer {
    sender: Sender<CheckpointCommand>,
    degraded: Option<String>,
}

impl CheckpointProducer {
    fn degrade(&mut self, cause: String) {
        if self.degraded.is_none() {
            tracing::warn!(
                error = %cause,
                "live request checkpoint degraded; canonical final export continues"
            );
            self.degraded = Some(cause);
        }
    }
}

/// Drive one chunker and one transport in order. A failed send stops all later
/// writes and never emits a closing bundle, but the command queue is drained
/// so finish and shutdown cannot deadlock the producer.
pub(crate) fn run_checkpoint_transport(
    worker_group_id: u32,
    receiver: flume::Receiver<CheckpointCommand>,
    mut send: impl FnMut(WorkerGroupMessage) -> Result<()> + Send + 'static,
) -> Result<()> {
    let mut chunker = CheckpointChunker::new(worker_group_id);
    let mut first_error = None;
    let mut failed = false;
    while let Ok(command) = receiver.recv() {
        match command {
            CheckpointCommand::Row(row) => {
                if failed {
                    continue;
                }
                if let Err(error) = chunker.push_row(row, &mut send) {
                    first_error.get_or_insert(error);
                    failed = true;
                }
            }
            CheckpointCommand::Flush => {
                if failed {
                    continue;
                }
                if let Err(error) = chunker.flush_partial(&mut send) {
                    first_error.get_or_insert(error);
                    failed = true;
                }
            }
            CheckpointCommand::Finish { certify } => {
                if let Some(error) = first_error {
                    return Err(error);
                }
                ensure!(
                    certify,
                    "request checkpoint incomplete after an earlier degraded write"
                );
                return chunker.finish(send);
            }
        }
    }
    Err(anyhow::anyhow!(
        "request checkpoint stream closed before a closing bundle"
    ))
}

/// Owns a bounded command queue and the dedicated transport thread.
pub struct WorkerGroupRequestCheckpointSession {
    producer: Mutex<Option<CheckpointProducer>>,
    thread: Mutex<Option<std::thread::JoinHandle<Result<()>>>>,
    flush_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    #[cfg(test)]
    flush_probe: Option<Arc<tokio::sync::Notify>>,
}

impl Drop for WorkerGroupRequestCheckpointSession {
    fn drop(&mut self) {
        if let Some(task) = self
            .flush_task
            .get_mut()
            .unwrap_or_else(|error| error.into_inner())
            .take()
        {
            task.abort();
        }
        let producer = self
            .producer
            .get_mut()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        let can_join = producer
            .as_ref()
            .is_none_or(|producer| producer.degraded.is_none());
        drop(producer);
        if let Some(thread) = self
            .thread
            .get_mut()
            .unwrap_or_else(|error| error.into_inner())
            .take()
        {
            if can_join {
                let _ = thread.join();
            } else {
                drop(thread);
            }
        }
    }
}

impl std::fmt::Debug for WorkerGroupRequestCheckpointSession {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WorkerGroupRequestCheckpointSession")
            .finish_non_exhaustive()
    }
}

impl WorkerGroupRequestCheckpointSession {
    /// Build this worker group's live checkpoint producer and transport thread.
    pub fn from_env(clock: Rc<dyn Clock>) -> Result<Option<Arc<Self>>> {
        let Some(shipper) = WorkerGroupRecordsShipper::from_env()? else {
            return Ok(None);
        };
        let interval_ns = aiperf_workloads::timing::phase::record_checkpoint_interval_ns()?;
        let worker_group_id = shipper.worker_group_id();
        let (sender, receiver) = flume::bounded(CHECKPOINT_QUEUE_MESSAGES);
        let thread = std::thread::Builder::new()
            .name(format!("aiperf-checkpoint-wg-{worker_group_id}"))
            .spawn(move || shipper.ship_request_checkpoint_stream(receiver))
            .context("spawning request checkpoint transport")?;
        let session = Arc::new(Self {
            producer: Mutex::new(Some(CheckpointProducer {
                sender,
                degraded: None,
            })),
            thread: Mutex::new(Some(thread)),
            flush_task: Mutex::new(None),
            #[cfg(test)]
            flush_probe: None,
        });
        Self::spawn_flush_task(&session, clock, interval_ns);
        Ok(Some(session))
    }

    fn spawn_flush_task(session: &Arc<Self>, clock: Rc<dyn Clock>, interval_ns: i64) {
        if interval_ns <= 0 {
            return;
        }
        let weak = Arc::downgrade(session);
        let mut next_flush_ns = clock.now_ns().saturating_add(interval_ns);
        let task = tokio::task::spawn_local(async move {
            loop {
                clock
                    .clone()
                    .sleep(next_flush_ns.saturating_sub(clock.now_ns()).max(0))
                    .await;
                next_flush_ns = next_flush_ns.saturating_add(interval_ns);
                let Some(session) = weak.upgrade() else {
                    break;
                };
                let mut guard = session
                    .producer
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                let Some(producer) = guard.as_mut() else {
                    break;
                };
                match producer.sender.try_send(CheckpointCommand::Flush) {
                    Ok(()) | Err(flume::TrySendError::Full(_)) => {}
                    Err(flume::TrySendError::Disconnected(_)) => {
                        producer.degrade(
                            "request checkpoint transport closed during timed flush".to_owned(),
                        );
                        break;
                    }
                }
                #[cfg(test)]
                if let Some(probe) = &session.flush_probe {
                    probe.notify_one();
                }
            }
        });
        *session
            .flush_task
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = Some(task);
    }

    fn degrade(&self, cause: String) {
        let mut guard = self
            .producer
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(producer) = guard.as_mut() {
            producer.degrade(cause);
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn new_with_sender(
        worker_group_id: u32,
        sender: impl Fn(WorkerGroupMessage) -> Result<()> + Send + 'static,
    ) -> Arc<Self> {
        let (queue, receiver) = flume::bounded(CHECKPOINT_QUEUE_MESSAGES);
        let thread =
            std::thread::spawn(move || run_checkpoint_transport(worker_group_id, receiver, sender));
        Arc::new(Self {
            producer: Mutex::new(Some(CheckpointProducer {
                sender: queue,
                degraded: None,
            })),
            thread: Mutex::new(Some(thread)),
            flush_task: Mutex::new(None),
            #[cfg(test)]
            flush_probe: None,
        })
    }
}

impl RequestCheckpointSink for WorkerGroupRequestCheckpointSession {
    fn write(
        &self,
        captured: &CapturedRecord,
        config: &MetricsConfig,
        values: Option<&RecordMetricValues>,
        include_trace: bool,
        wall_clock: &OutputsWallClock,
    ) -> Result<()> {
        if !aiperf_results::records::writers::is_records_side(captured) {
            return Ok(());
        }
        {
            let guard = self
                .producer
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            let producer = guard
                .as_ref()
                .context("request checkpoint stream is already closed")?;
            if let Some(cause) = &producer.degraded {
                anyhow::bail!("request checkpoint incomplete: {cause}");
            }
        }
        let mut row = Vec::new();
        let serialized = match values {
            Some(values) => aiperf_results::records::write_record_jsonl_row_with_values(
                &mut row,
                captured,
                config,
                include_trace,
                wall_clock,
                values,
            ),
            None => aiperf_results::records::write_record_jsonl_row(
                &mut row,
                captured,
                config,
                include_trace,
                wall_clock,
            ),
        };
        let emitted = match serialized {
            Ok(emitted) => emitted,
            Err(error) => {
                self.degrade(format!(
                    "serializing request checkpoint row failed: {error:#}"
                ));
                return Err(error);
            }
        };
        if !emitted {
            return Ok(());
        }
        let mut guard = self
            .producer
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let producer = guard
            .as_mut()
            .context("request checkpoint stream is already closed")?;
        if let Some(cause) = &producer.degraded {
            anyhow::bail!("request checkpoint incomplete: {cause}");
        }
        #[cfg(debug_assertions)]
        if matches!(
            aiperf_core::env::read_raw("AIPERF_TEST_FAIL_REQUEST_CHECKPOINT"),
            Ok(Some(value)) if value == "1"
        ) {
            let cause = "injected request checkpoint write failure".to_owned();
            producer.degrade(cause.clone());
            return Err(anyhow::anyhow!("request_checkpoint_incomplete: {cause}"));
        }
        let result = producer.sender.try_send(CheckpointCommand::Row(row));
        match result {
            Ok(()) => Ok(()),
            Err(error) => {
                let cause = match error {
                    flume::TrySendError::Full(_) => {
                        "request checkpoint queue capacity exceeded".to_owned()
                    }
                    flume::TrySendError::Disconnected(_) => {
                        "request checkpoint transport closed".to_owned()
                    }
                };
                producer.degrade(cause.clone());
                Err(anyhow::anyhow!("request_checkpoint_incomplete: {cause}"))
            }
        }
    }

    fn finish(
        &self,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + '_>> {
        Box::pin(async move {
            let flush_task = self
                .flush_task
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .take();
            if let Some(task) = flush_task {
                task.abort();
                let _ = task.await;
            }
            let producer = self
                .producer
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .take();
            let mut first_error = None;
            let mut join_transport = true;
            if let Some(producer) = producer {
                let CheckpointProducer { sender, degraded } = producer;
                if let Some(cause) = degraded {
                    first_error = Some(anyhow::anyhow!("request_checkpoint_incomplete: {cause}"));
                }
                match sender.try_send(CheckpointCommand::Finish {
                    certify: first_error.is_none(),
                }) {
                    Ok(()) => {}
                    Err(flume::TrySendError::Full(_)) => {
                        first_error.get_or_insert_with(|| {
                            anyhow::anyhow!(
                                "request_checkpoint_incomplete: checkpoint queue remained saturated during close"
                            )
                        });
                        // A permanently stalled transport cannot be joined without
                        // blocking canonical finalization. Its queue and thread count
                        // remain bounded, and disconnecting prevents a closing bundle.
                        join_transport = false;
                    }
                    Err(flume::TrySendError::Disconnected(_)) => {
                        first_error.get_or_insert_with(|| {
                            anyhow::anyhow!(
                                "request_checkpoint_incomplete: checkpoint transport closed during finish"
                            )
                        });
                    }
                }
                drop(sender);
            }
            let thread = self
                .thread
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .take();
            let join_result = if join_transport {
                if let Some(thread) = thread {
                    tokio::task::spawn_blocking(move || {
                        thread
                            .join()
                            .map_err(|_| {
                                anyhow::anyhow!("request checkpoint transport thread panicked")
                            })
                            .and_then(|result| result)
                    })
                    .await
                    .map_err(|error| {
                        anyhow::anyhow!("request checkpoint join task failed: {error}")
                    })
                    .and_then(|result| result)
                } else {
                    Ok(())
                }
            } else {
                drop(thread);
                Ok(())
            };
            if let Some(error) = first_error {
                return Err(error);
            }
            join_result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::{Phase, RecordIngest};
    use uuid::Uuid;

    fn checkpoint_ingest(index: u128) -> RecordIngest {
        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.request_index = Some(usize::try_from(index).unwrap());
        ingest.global_dispatch_index = Some(usize::try_from(index).unwrap());
        ingest.first_token_ns = Some(1_000_000);
        ingest.last_token_ns = Some(2_000_000);
        ingest
    }

    fn canonical_row(captured: &CapturedRecord) -> Vec<u8> {
        let mut row = Vec::new();
        assert!(
            aiperf_results::records::write_record_jsonl_row(
                &mut row,
                captured,
                &MetricsConfig::default(),
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap()
        );
        row
    }

    fn run_with_watchdog(
        receiver: flume::Receiver<CheckpointCommand>,
        body: impl FnOnce() + Send + 'static,
    ) {
        let (entered, entry) = std::sync::mpsc::channel();
        let (done, completed) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _ = entered.send(());
            body();
            let _ = done.send(());
        });
        entry
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("checkpoint watchdog worker never entered");
        match completed.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                worker.join().unwrap();
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                // Disconnecting releases a deliberately blocking mutant too, so
                // the watchdog cannot leave a stuck transport thread behind.
                drop(receiver);
                let _ = worker.join();
                panic!("checkpoint operation blocked the reactor past the watchdog");
            }
        }
    }

    #[tokio::test]
    async fn canonical_rows_and_terminal_counts_reach_the_transport() {
        let messages = Arc::new(Mutex::new(Vec::new()));
        let captured_messages = messages.clone();
        let session = WorkerGroupRequestCheckpointSession::new_with_sender(3, move |message| {
            captured_messages.lock().unwrap().push(message);
            Ok(())
        });
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "session".to_owned(),
            output: Default::default(),
            raw: None,
            ingest: checkpoint_ingest(7),
        };
        let mut expected = Vec::new();
        assert!(
            aiperf_results::records::write_record_jsonl_row(
                &mut expected,
                &captured,
                &MetricsConfig::default(),
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap()
        );
        session
            .write(
                &captured,
                &MetricsConfig::default(),
                None,
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
        session.finish().await.unwrap();

        let messages = messages.lock().unwrap();
        assert_eq!(messages.len(), 2);
        let WorkerGroupMessage::RequestCheckpointChunk(chunk) = &messages[0] else {
            panic!("first message must be a data chunk")
        };
        assert_eq!(chunk.worker_group_id, 3);
        assert_eq!(chunk.sequence, 0);
        assert_eq!(chunk.bytes, expected);
        let WorkerGroupMessage::RequestCheckpointBundle(bundle) = &messages[1] else {
            panic!("last message must be the closing bundle")
        };
        assert_eq!(bundle.chunk_count, 1);
        assert_eq!(bundle.row_count, 1);
        assert_eq!(bundle.byte_length, expected.len() as u64);
    }

    #[test]
    fn synchronous_write_does_not_block_reactor_progress() {
        let (sender, receiver) = flume::bounded(CHECKPOINT_QUEUE_MESSAGES);
        let session = WorkerGroupRequestCheckpointSession {
            producer: Mutex::new(Some(CheckpointProducer {
                sender: sender.clone(),
                degraded: None,
            })),
            thread: Mutex::new(None),
            flush_task: Mutex::new(None),
            #[cfg(test)]
            flush_probe: None,
        };
        for _ in 0..CHECKPOINT_QUEUE_MESSAGES {
            sender.send(CheckpointCommand::Flush).unwrap();
        }
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(13),
            // Canonical records serialize this metadata, not response text.
            x_correlation_id: "x".repeat(crate::distributed::DEFAULT_CHUNK_BYTES + 1),
            output: Default::default(),
            raw: None,
            ingest: checkpoint_ingest(13),
        };
        run_with_watchdog(receiver, move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            tokio::task::LocalSet::new().block_on(&runtime, async {
                let state = Rc::new(std::cell::Cell::new(0_u8));
                let peer_state = state.clone();
                let peer = tokio::task::spawn_local(async move {
                    peer_state.set(1);
                    tokio::task::yield_now().await;
                    peer_state.set(2);
                });
                tokio::task::yield_now().await;
                assert_eq!(
                    state.get(),
                    1,
                    "the peer is pending inside the write window"
                );
                let error = session
                    .write(
                        &captured,
                        &MetricsConfig::default(),
                        None,
                        false,
                        &OutputsWallClock::Virtual,
                    )
                    .expect_err("a full checkpoint queue is explicitly degraded");
                assert!(error.to_string().contains("capacity exceeded"));
                let sticky = session
                    .write(
                        &captured,
                        &MetricsConfig::default(),
                        None,
                        false,
                        &OutputsWallClock::Virtual,
                    )
                    .expect_err("every later row remains unaccepted after degradation");
                assert!(sticky.to_string().contains("incomplete"));
                tokio::task::yield_now().await;
                peer.await.unwrap();
                assert_eq!(state.get(), 2, "the pending peer resumed after the write");
                session
                    .finish()
                    .await
                    .expect_err("closing the permanently saturated queue is still reported");
            });
        });
    }

    #[tokio::test]
    async fn finish_closes_and_joins_after_a_disconnected_send() {
        let (sender, receiver) = flume::bounded(1);
        drop(receiver);
        let session = WorkerGroupRequestCheckpointSession {
            producer: Mutex::new(Some(CheckpointProducer {
                sender,
                degraded: None,
            })),
            thread: Mutex::new(Some(std::thread::spawn(|| Ok(())))),
            flush_task: Mutex::new(None),
            #[cfg(test)]
            flush_probe: None,
        };

        let error = session
            .finish()
            .await
            .expect_err("the disconnected close must fail");
        assert!(error.to_string().contains("transport closed"));
        assert!(session.thread.lock().unwrap().is_none());
    }

    #[tokio::test]
    async fn concurrent_writers_cannot_reorder_checkpoint_sequences() {
        let messages = Arc::new(Mutex::new(Vec::new()));
        let captured_messages = messages.clone();
        let session = WorkerGroupRequestCheckpointSession::new_with_sender(0, move |message| {
            captured_messages.lock().unwrap().push(message);
            Ok(())
        });
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut expected_rows = std::collections::BTreeMap::new();
        let mut writers = Vec::new();
        for index in 0..8_u128 {
            let session = session.clone();
            let barrier = barrier.clone();
            let captured = CapturedRecord {
                uuid: Uuid::from_u128(index + 1),
                x_correlation_id: "x".repeat(crate::distributed::DEFAULT_CHUNK_BYTES),
                output: Default::default(),
                raw: None,
                ingest: checkpoint_ingest(index + 1),
            };
            expected_rows.insert(captured.uuid.to_string(), canonical_row(&captured));
            writers.push(std::thread::spawn(move || {
                barrier.wait();
                session
                    .write(
                        &captured,
                        &MetricsConfig::default(),
                        None,
                        false,
                        &OutputsWallClock::Virtual,
                    )
                    .unwrap();
            }));
        }
        for writer in writers {
            writer.join().unwrap();
        }
        session.finish().await.unwrap();
        let messages = messages.lock().unwrap();
        let mut chunks = std::collections::BTreeMap::new();
        let mut bundles = Vec::new();
        for message in messages.iter() {
            match message {
                WorkerGroupMessage::RequestCheckpointChunk(chunk) => {
                    chunks.insert(chunk.sequence, chunk.bytes.clone());
                }
                WorkerGroupMessage::RequestCheckpointBundle(bundle) => bundles.push(bundle),
                _ => panic!("only checkpoint chunks and one closing bundle are expected"),
            }
        }
        let sequences = chunks.keys().copied().collect::<Vec<_>>();
        assert!(
            sequences.len() > 8,
            "writers must fill multiple real transport chunks"
        );
        assert_eq!(sequences, (0..sequences.len() as u64).collect::<Vec<_>>());
        let reassembled = chunks.into_values().flatten().collect::<Vec<_>>();
        let mut actual_rows = std::collections::BTreeMap::new();
        for row in reassembled.split_inclusive(|byte| *byte == b'\n') {
            let value: serde_json::Value = serde_json::from_slice(row).unwrap();
            actual_rows.insert(
                value["metadata"]["x_request_id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                row.to_vec(),
            );
        }
        assert_eq!(actual_rows, expected_rows);
        assert_eq!(bundles.len(), 1);
        assert_eq!(bundles[0].chunk_count, sequences.len() as u64);
        assert_eq!(bundles[0].row_count, expected_rows.len() as u64);
        assert_eq!(
            bundles[0].byte_length,
            expected_rows
                .values()
                .map(|row| row.len() as u64)
                .sum::<u64>()
        );
    }

    #[test]
    fn degraded_finish_never_emits_a_valid_closing_bundle() {
        let (sender, receiver) = flume::bounded(2);
        let messages = Arc::new(Mutex::new(Vec::new()));
        let captured_messages = messages.clone();
        let transport = std::thread::spawn(move || {
            run_checkpoint_transport(0, receiver, move |message| {
                captured_messages.lock().unwrap().push(message);
                Ok(())
            })
        });
        sender
            .send(CheckpointCommand::Row(b"{\"row\":1}\n".to_vec()))
            .unwrap();
        sender
            .send(CheckpointCommand::Finish { certify: false })
            .unwrap();
        drop(sender);
        let error = transport
            .join()
            .unwrap()
            .expect_err("degraded streams have no completion receipt");
        assert!(error.to_string().contains("incomplete"));
        assert!(
            messages.lock().unwrap().iter().all(|message| {
                !matches!(message, WorkerGroupMessage::RequestCheckpointBundle(_))
            })
        );
    }

    #[tokio::test]
    async fn real_chunks_beyond_queue_capacity_degrade_without_a_closing_bundle() {
        let messages = Arc::new(Mutex::new(Vec::new()));
        let captured_messages = messages.clone();
        let (first_started, first) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let first_send = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let session = WorkerGroupRequestCheckpointSession::new_with_sender(0, move |message| {
            if first_send.swap(false, std::sync::atomic::Ordering::SeqCst) {
                first_started.send(()).unwrap();
                released.recv().unwrap();
            }
            captured_messages.lock().unwrap().push(message);
            Ok(())
        });
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(9),
            x_correlation_id: "x".repeat(crate::distributed::DEFAULT_CHUNK_BYTES + 1),
            output: Default::default(),
            raw: None,
            ingest: checkpoint_ingest(9),
        };
        session
            .write(
                &captured,
                &MetricsConfig::default(),
                None,
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
        first
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("transport admits the first real chunk");
        let mut rejected = 0;
        for _ in 0..=CHECKPOINT_QUEUE_MESSAGES {
            if session
                .write(
                    &captured,
                    &MetricsConfig::default(),
                    None,
                    false,
                    &OutputsWallClock::Virtual,
                )
                .is_err()
            {
                rejected += 1;
                break;
            }
        }
        assert_eq!(
            rejected, 1,
            "the bounded queue rejects a real canonical row"
        );
        release.send(()).unwrap();
        session
            .finish()
            .await
            .expect_err("rejected rows make the stream permanently incomplete");
        assert!(
            messages.lock().unwrap().iter().all(|message| {
                !matches!(message, WorkerGroupMessage::RequestCheckpointBundle(_))
            })
        );
    }

    #[tokio::test]
    async fn context_overflow_records_follow_the_canonical_filter() {
        let messages = Arc::new(Mutex::new(Vec::new()));
        let captured_messages = messages.clone();
        let session = WorkerGroupRequestCheckpointSession::new_with_sender(0, move |message| {
            captured_messages.lock().unwrap().push(message);
            Ok(())
        });
        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.context_overflow_skip = true;
        ingest.errored = true;
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(9),
            x_correlation_id: "session".to_owned(),
            output: Default::default(),
            raw: None,
            ingest,
        };
        session
            .write(
                &captured,
                &MetricsConfig::default(),
                None,
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
        session.finish().await.unwrap();
        let messages = messages.lock().unwrap();
        assert_eq!(
            messages.len(),
            1,
            "only the zero-row closing bundle remains"
        );
        let WorkerGroupMessage::RequestCheckpointBundle(bundle) = &messages[0] else {
            panic!("closing bundle")
        };
        assert_eq!(bundle.row_count, 0);
        assert_eq!(bundle.chunk_count, 0);
        assert_eq!(bundle.byte_length, 0);
    }

    #[test]
    fn partial_chunk_flushes_before_the_terminal_bundle() {
        let mut chunker = CheckpointChunker::new(2);
        let mut chunks = Vec::new();
        chunker
            .push_row(b"{\"small\":true}\n".to_vec(), |message| {
                chunks.push(message);
                Ok(())
            })
            .unwrap();
        assert!(chunks.is_empty(), "a small row starts below the chunk cap");
        chunker
            .flush_partial(&mut |message| {
                chunks.push(message);
                Ok(())
            })
            .unwrap();
        assert_eq!(chunks.len(), 1, "the timed flush emits the partial row");
        let WorkerGroupMessage::RequestCheckpointChunk(chunk) = &chunks[0] else {
            panic!("partial data chunk")
        };
        assert_eq!(chunk.bytes, b"{\"small\":true}\n");
        chunker
            .finish(|message| {
                chunks.push(message);
                Ok(())
            })
            .unwrap();
        assert_eq!(chunks.len(), 2, "only the closing bundle remains");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn injected_clock_flushes_a_quiet_partial_chunk() {
        let messages = Arc::new(Mutex::new(Vec::new()));
        let captured_messages = messages.clone();
        let (notify, notified) = std::sync::mpsc::channel();
        let session = WorkerGroupRequestCheckpointSession::new_with_sender(0, move |message| {
            captured_messages.lock().unwrap().push(message);
            notify.send(()).unwrap();
            Ok(())
        });
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        tokio::task::LocalSet::new()
            .run_until(async {
                WorkerGroupRequestCheckpointSession::spawn_flush_task(&session, clock.clone(), 10);
                let captured = CapturedRecord {
                    uuid: Uuid::from_u128(11),
                    x_correlation_id: "session".to_owned(),
                    output: Default::default(),
                    raw: None,
                    ingest: checkpoint_ingest(11),
                };
                session
                    .write(
                        &captured,
                        &MetricsConfig::default(),
                        None,
                        false,
                        &OutputsWallClock::Virtual,
                    )
                    .unwrap();
                tokio::task::yield_now().await;
                clock.advance_to(10);
                tokio::task::yield_now().await;
                tokio::task::yield_now().await;
                notified
                    .recv_timeout(std::time::Duration::from_secs(1))
                    .expect("the transport thread consumes the clock-driven chunk");
                assert_eq!(messages.lock().unwrap().len(), 1, "the tick ships the row");
                session.finish().await.unwrap();
            })
            .await;
        assert_eq!(messages.lock().unwrap().len(), 2);
    }

    #[test]
    fn saturated_flush_does_not_starve_local_tasks() {
        let (sender, receiver) = flume::bounded(CHECKPOINT_QUEUE_MESSAGES);
        let probe = Arc::new(tokio::sync::Notify::new());
        let session = Arc::new(WorkerGroupRequestCheckpointSession {
            producer: Mutex::new(Some(CheckpointProducer {
                sender: sender.clone(),
                degraded: None,
            })),
            thread: Mutex::new(None),
            flush_task: Mutex::new(None),
            flush_probe: Some(probe.clone()),
        });
        for _ in 0..CHECKPOINT_QUEUE_MESSAGES {
            sender.send(CheckpointCommand::Flush).unwrap();
        }
        run_with_watchdog(receiver, move || {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            tokio::task::LocalSet::new().block_on(&runtime, async {
                WorkerGroupRequestCheckpointSession::spawn_flush_task(&session, clock.clone(), 10);
                let state = Rc::new(std::cell::Cell::new(0_u8));
                let peer_state = state.clone();
                let peer_probe = probe.clone();
                let peer = tokio::task::spawn_local(async move {
                    peer_state.set(1);
                    peer_probe.notified().await;
                    peer_state.set(2);
                });
                tokio::task::yield_now().await;
                assert_eq!(state.get(), 1, "the peer awaits the saturated flush");
                clock.advance_to(10);
                tokio::task::yield_now().await;
                peer.await.unwrap();
                assert_eq!(
                    state.get(),
                    2,
                    "the pending peer resumed after the nonblocking flush"
                );
                session
                    .finish()
                    .await
                    .expect_err("closing the saturated queue is explicitly degraded");
            });
        });
    }

    #[test]
    fn chunker_preserves_bytes_across_large_rows() {
        let mut chunker = CheckpointChunker::new(2);
        let mut row = vec![b'x'; crate::distributed::DEFAULT_CHUNK_BYTES * 2 + 17];
        row.push(b'\n');
        let mut chunks = Vec::new();
        chunker
            .push_row(row.clone(), |message| {
                chunks.push(message);
                Ok(())
            })
            .unwrap();
        chunker
            .push_row(row.clone(), |message| {
                chunks.push(message);
                Ok(())
            })
            .unwrap();
        chunker
            .finish(|message| {
                chunks.push(message);
                Ok(())
            })
            .unwrap();
        let mut decoded = Vec::new();
        let mut sequences = Vec::new();
        for message in &chunks {
            if let WorkerGroupMessage::RequestCheckpointChunk(chunk) = message {
                sequences.push(chunk.sequence);
                decoded.extend_from_slice(&chunk.bytes);
            }
        }
        assert_eq!(decoded, [row.clone(), row.clone()].concat());
        assert_eq!(sequences, (0..sequences.len() as u64).collect::<Vec<_>>());
        let WorkerGroupMessage::RequestCheckpointBundle(bundle) = chunks.last().unwrap() else {
            panic!("closing bundle")
        };
        assert_eq!(bundle.chunk_count, sequences.len() as u64);
        assert_eq!(bundle.row_count, 2);
        assert_eq!(bundle.byte_length, (row.len() * 2) as u64);
    }
}
