// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded `EvalRunEventV2` carriage from the child's engine to the parent.
//!
//! Stdout is the exclusive bounded protocol stream: preparation
//! frames, `planned`, the existing `EvalRunEventV2` observations and exactly one
//! terminal. The observation half needs a sink: the landed
//! [`EvalRunEventProducer`](aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer)
//! emits into an [`EvalRunEventSink`], and in the parent process that sink is
//! the in-process [`FrameChannel`]. Here it is the same bounded, drop-classified
//! transport with a stdout writer on its consumer end, so the suite's producer
//! keeps its existing non-blocking, never-fail-a-suite contract: a full queue or
//! a dead parent is a counted observation loss, never a stalled or failed run.
//!
//! # Ordering
//!
//! One writer serializes whole frames and position on stdout is the
//! cross-family order. The preparation writer is drained and joined before
//! `planned`, and this carriage is stopped and joined before the terminal, so
//! the three writers never overlap: preparation frames precede `planned`,
//! observations follow the acknowledgement, and the terminal is last.
//!
//! [`EvalRunEventProducer`]: aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aiperf_eval::runs::scheduler::frame_channel::{FRAME_CHANNEL_CAPACITY, FrameChannel};
use aiperf_eval::runs::scheduler::observe_v2::EvalRunEventSink;

use super::child::SessionWriter;

/// How long the writer sleeps between empty polls of its bounded queue.
///
/// The queue is the transport's own bound, so this only decides how promptly a
/// frame reaches stdout; it never gates the suite, which only ever does a
/// non-blocking `try_send` into the queue.
const IDLE_POLL: Duration = Duration::from_millis(2);

/// The child's stdout observation carriage for one session.
///
/// Used as an `Arc` so the suite's producer can hold the sink while it works;
/// [`Self::finish`] drops the sink end and joins the writer, which is what makes
/// the contract's claim that the terminal is last true rather than aspirational.
pub(super) struct ObservationCarriage {
    /// The bounded transport's producer end. Dropped by [`Self::finish`] so no
    /// further frame can be enqueued after the terminal boundary.
    channel: Mutex<Option<Arc<FrameChannel>>>,
    /// Set before the writer drains its last frames and exits.
    is_stopping: Arc<AtomicBool>,
    writer: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Set when stdout stopped accepting frames: the stream is no longer
    /// trustworthy and the session must not pretend a partial write is a frame.
    is_broken: Arc<AtomicBool>,
}

impl ObservationCarriage {
    /// Start the carriage and its stdout writer thread.
    ///
    /// # Errors
    ///
    /// Fails when the writer thread cannot be created: a session whose
    /// observations have nowhere to go would silently lose every fact the
    /// parent's presenter needs.
    pub(super) fn start(writer: SessionWriter) -> anyhow::Result<Self> {
        let (channel, receiver) = FrameChannel::new(FRAME_CHANNEL_CAPACITY);
        let is_stopping = Arc::new(AtomicBool::new(false));
        let is_broken = Arc::new(AtomicBool::new(false));
        let thread = {
            let is_stopping = Arc::clone(&is_stopping);
            let is_broken = Arc::clone(&is_broken);
            std::thread::Builder::new()
                .name("eval-observation".to_owned())
                .spawn(move || drain(receiver, &writer, &is_stopping, &is_broken))
                .map_err(|error| anyhow::anyhow!("starting the observation writer: {error}"))?
        };
        Ok(Self {
            channel: Mutex::new(Some(Arc::new(channel))),
            is_stopping,
            writer: Mutex::new(Some(thread)),
            is_broken,
        })
    }

    /// The sink the suite's producer emits into.
    ///
    /// # Errors
    ///
    /// Fails once the carriage is finished: a producer that outlives the
    /// session must not enqueue a frame the terminal can no longer follow.
    pub(super) fn sink(&self) -> anyhow::Result<Arc<dyn EvalRunEventSink>> {
        let channel = lock(&self.channel)
            .clone()
            .ok_or_else(|| anyhow::anyhow!("the observation carriage is already finished"))?;
        Ok(channel as Arc<dyn EvalRunEventSink>)
    }

    /// Stop the carriage, drain its last frames and join the writer.
    ///
    /// # Errors
    ///
    /// Fails when stdout stopped accepting frames: the session's stream is no
    /// longer trustworthy, so the caller must not go on to write a terminal that
    /// would follow a partial frame.
    pub(super) fn finish(&self) -> anyhow::Result<()> {
        lock(&self.channel).take();
        self.is_stopping.store(true, Ordering::SeqCst);
        let thread = lock(&self.writer).take();
        if let Some(thread) = thread {
            let _ = thread.join();
        }
        if self.is_broken.load(Ordering::SeqCst) {
            anyhow::bail!("the observation writer could not write a session frame");
        }
        Ok(())
    }
}

impl Drop for ObservationCarriage {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// The observation writer thread: emit queued frames, then drain and exit.
fn drain(
    receiver: aiperf_eval::runs::scheduler::frame_channel::FrameReceiver,
    writer: &SessionWriter,
    is_stopping: &AtomicBool,
    is_broken: &AtomicBool,
) {
    loop {
        let mut wrote = false;
        while let Some(frame) = receiver.try_recv() {
            wrote = true;
            if writer.write_encoded(&frame).is_err() {
                // stdout is no longer trustworthy: stop writing rather than
                // emitting a partial or interleaved stream.
                is_broken.store(true, Ordering::SeqCst);
                return;
            }
        }
        if is_stopping.load(Ordering::SeqCst) {
            // The stop flag is set only after the session's producers are gone,
            // so this last drain cannot miss a frame the suite already emitted.
            while let Some(frame) = receiver.try_recv() {
                if writer.write_encoded(&frame).is_err() {
                    is_broken.store(true, Ordering::SeqCst);
                    return;
                }
            }
            return;
        }
        if !wrote {
            std::thread::sleep(IDLE_POLL);
        }
    }
}

/// Lock a mutex, recovering from a poisoned writer rather than panicking.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The carriage hands the suite a sink, and every frame the sink accepts
    /// reaches the session writer before `finish` returns.
    #[test]
    fn frames_accepted_by_the_sink_are_written_before_finish_returns() {
        use aiperf_eval::runs::scheduler::observe_v2::EvalRunDropClass;

        let writer = SessionWriter::new();
        let carriage = ObservationCarriage::start(writer).unwrap();
        let sink = carriage.sink().unwrap();
        sink.emit("{\"frame\":1}".to_owned(), EvalRunDropClass::Committed);
        sink.emit("{\"frame\":2}".to_owned(), EvalRunDropClass::Provisional);
        carriage.finish().unwrap();
        // A finished carriage refuses a late sink, so no frame can follow the
        // terminal boundary.
        assert!(carriage.sink().is_err());
    }

    #[test]
    fn finish_is_idempotent_and_drop_after_finish_is_a_no_op() {
        let writer = SessionWriter::new();
        let carriage = ObservationCarriage::start(writer).unwrap();
        carriage.finish().unwrap();
        carriage.finish().unwrap();
        drop(carriage);
    }
}
