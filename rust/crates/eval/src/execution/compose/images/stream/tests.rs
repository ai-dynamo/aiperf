// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real held-file/LocalSet/reaper controls, not provider image-import proof.

use std::{
    io::{Seek, SeekFrom, Write},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use aiperf_core::clock::SimClock;
use tokio::io::AsyncReadExt;

use super::*;
use crate::execution::compose::images::tests::fixture;

#[derive(Clone)]
pub(super) struct Gate {
    started: Arc<AtomicBool>,
    release: Arc<AtomicBool>,
    local_thread: std::thread::ThreadId,
}

impl Gate {
    pub(super) fn wait(self) {
        self.started.store(true, Ordering::Release);
        assert_ne!(self.local_thread, std::thread::current().id());
        while !self.release.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    }
}

struct Release(Arc<AtomicBool>);
impl Drop for Release {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn independent_async_image_reads_use_the_actual_reaper_without_shared_cursors() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let reaper = EnvironmentReaper::new(Rc::new(SimClock::new()), 1, 1_000_000_000);
            let (payloads, expected) = fixture();
            let mut cursor = payloads.files[0].archive.try_clone().unwrap();
            cursor.seek(SeekFrom::Start(91)).unwrap();
            let mut first = ArchiveStream::new(&payloads, 0, reaper.clone()).unwrap();
            let mut second = ArchiveStream::new(&payloads, 0, reaper.clone()).unwrap();
            let mut a = Vec::new();
            let mut b = Vec::new();
            let (a_result, b_result) =
                tokio::join!(first.read_to_end(&mut a), second.read_to_end(&mut b));
            a_result.unwrap();
            b_result.unwrap();
            assert_eq!(a, expected);
            assert_eq!(b, expected);
            assert_eq!(cursor.stream_position().unwrap(), 91);
            drop((first, second));
            reaper.drain().await;
            assert_eq!(Arc::strong_count(&payloads.files[0].archive), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn pending_refill_resets_cursor_and_invalid_ranges_fail_without_underflow() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let reaper = EnvironmentReaper::new(Rc::new(SimClock::new()), 1, 1_000_000_000);
            let (payloads, expected) = fixture();
            let mut stream = ArchiveStream::new(&payloads, 0, reaper.clone()).unwrap();
            let mut prefix = vec![0; READ_CHUNK_BYTES];
            stream.read_exact(&mut prefix).await.unwrap();
            assert_eq!(prefix, expected[..READ_CHUNK_BYTES]);
            assert_eq!(stream.position, READ_CHUNK_BYTES);
            let gate = Gate {
                started: Arc::new(AtomicBool::new(false)),
                release: Arc::new(AtomicBool::new(false)),
                local_thread: std::thread::current().id(),
            };
            let _release = Release(gate.release.clone());
            stream.gate = Some(gate.clone());
            let mut tail = Vec::new();
            let mut reading = Box::pin(stream.read_to_end(&mut tail));
            let mut context = Context::from_waker(std::task::Waker::noop());
            assert!(reading.as_mut().poll(&mut context).is_pending());
            while !gate.started.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
            // Poll again while the consumed buffer is lent to the worker. A
            // second poll must not skip the pending receiver or subtract a
            // stale cursor.
            assert!(reading.as_mut().poll(&mut context).is_pending());
            gate.release.store(true, Ordering::Release);
            reading.await.unwrap();
            assert_eq!(tail, expected[READ_CHUNK_BYTES..]);
            assert!(stream.is_eof);
            drop(stream);

            let mut invalid = ArchiveStream::new(&payloads, 0, reaper.clone()).unwrap();
            invalid.position = 1;
            assert!(invalid.read(&mut [0]).await.is_err());
            assert!(invalid.has_failed);
            assert!(invalid.read(&mut [0]).await.is_err());
            drop(invalid);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn async_reader_requires_checked_eof_and_keeps_failure_sticky() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let reaper = EnvironmentReaper::new(Rc::new(SimClock::new()), 1, 1_000_000_000);
            let (payloads, _) = fixture();
            let mut writer = payloads.files[0].archive.try_clone().unwrap();
            writer.seek(SeekFrom::Start(0)).unwrap();
            writer.write_all(b"private changed bytes").unwrap();
            let mut stream = ArchiveStream::new(&payloads, 0, reaper.clone()).unwrap();
            let mut empty = [];
            assert_eq!(stream.read(&mut empty).await.unwrap(), 0);
            assert!(stream.read_to_end(&mut Vec::new()).await.is_err());
            let error = stream.read(&mut [0]).await.unwrap_err();
            assert!(!error.to_string().contains("private changed bytes"));
            drop(stream);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn abandoned_positional_read_remains_pending_until_actual_worker_cleanup() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let reaper = EnvironmentReaper::new(Rc::new(SimClock::new()), 1, 1_000_000_000);
            let (payloads, _) = fixture();
            let gate = Gate {
                started: Arc::new(AtomicBool::new(false)),
                release: Arc::new(AtomicBool::new(false)),
                local_thread: std::thread::current().id(),
            };
            let _release = Release(gate.release.clone());
            let mut stream = ArchiveStream::new(&payloads, 0, reaper.clone()).unwrap();
            stream.gate = Some(gate.clone());
            let mut byte = [0_u8];
            let mut reading = Box::pin(stream.read(&mut byte));
            let mut context = Context::from_waker(std::task::Waker::noop());
            assert!(reading.as_mut().poll(&mut context).is_pending());
            while !gate.started.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
            drop(reading);
            drop(stream);
            let mut draining = Box::pin(reaper.drain());
            assert!(draining.as_mut().poll(&mut context).is_pending());
            assert!(Arc::strong_count(&payloads.files[0].archive) > 1);
            gate.release.store(true, Ordering::Release);
            draining.await;
            assert_eq!(Arc::strong_count(&payloads.files[0].archive), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn sent_but_unaccepted_image_delivery_is_disposed_before_actual_reaper_drain() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let reaper = EnvironmentReaper::new(Rc::new(SimClock::new()), 1, 1_000_000_000);
            let (payloads, _) = fixture();
            let delivery = Delivery {
                result: Some(Ok((payloads.archive_reader(0).unwrap(), vec![1, 2, 3]))),
                pending: Some(reaper.register_pending_work()),
            };
            let (sender, receiver) = oneshot::channel();
            assert!(sender.send(delivery).is_ok());
            assert_eq!(Arc::strong_count(&payloads.files[0].archive), 2);
            drop(receiver);
            reaper.drain().await;
            assert_eq!(Arc::strong_count(&payloads.files[0].archive), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn source_length_is_rechecked_by_the_blocking_owner_before_framed_use() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let reaper = EnvironmentReaper::new(Rc::new(SimClock::new()), 1, 1_000_000_000);
            let (payloads, _) = fixture();
            assert!(ArchiveStream::new(&payloads, usize::MAX, reaper.clone()).is_err());
            let mut stream = ArchiveStream::new(&payloads, 0, reaper.clone()).unwrap();
            payloads.files[0].archive.set_len(1).unwrap();
            assert!(stream.read(&mut [0]).await.is_err());
            drop(stream);
            reaper.drain().await;
        })
        .await;
}
