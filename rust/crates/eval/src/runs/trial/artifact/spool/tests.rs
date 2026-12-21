// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Positional cursor and current-thread executor proofs for held private spools.

use super::*;
use std::{
    io::Write,
    pin::Pin,
    task::{Context, Poll, Waker},
};
use tokio::io::{AsyncRead, AsyncReadExt, ReadBuf};

fn spool() -> ArtifactSpool {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(b"0123456789abcdef").unwrap();
    ArtifactSpool::Temporary(file)
}

#[tokio::test(flavor = "current_thread")]
async fn independent_async_ranges_do_not_share_seek_cursors() {
    let spool = spool();
    let mut first = spool.reader().unwrap().range(2, 6).unwrap();
    let mut second = spool.reader().unwrap().range(9, 5).unwrap();
    let mut left = [0; 6];
    let mut right = [0; 5];
    let (left_result, right_result) = tokio::join!(
        AsyncReadExt::read_exact(&mut first, &mut left),
        AsyncReadExt::read_exact(&mut second, &mut right)
    );
    left_result.unwrap();
    right_result.unwrap();
    assert_eq!(&left, b"234567");
    assert_eq!(&right, b"9abcd");
    Seek::seek(&mut first, SeekFrom::Start(1)).unwrap();
    let mut byte = [0];
    AsyncReadExt::read_exact(&mut first, &mut byte)
        .await
        .unwrap();
    assert_eq!(&byte, b"3");
    assert_eq!(AsyncReadExt::read(&mut second, &mut byte).await.unwrap(), 0);
}

#[test]
fn poll_read_queues_blocking_work_and_cancellation_seek_and_drop_release_custody() {
    // Occupy the sole blocking worker before polling. A synchronous read in
    // poll_read would incorrectly become Ready instead of yielding Pending.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    struct Release(Option<std::sync::mpsc::Sender<()>>);
    impl Drop for Release {
        fn drop(&mut self) {
            if let Some(sender) = self.0.take() {
                let _ = sender.send(());
            }
        }
    }
    let mut release = Release(Some(release_tx));
    let gate = runtime.spawn_blocking(move || {
        started_tx.send(()).unwrap();
        let _ = release_rx.recv();
    });
    started_rx.recv().unwrap();
    runtime.block_on(async {
        let spool = spool();
        let mut reader = spool.reader().unwrap();
        let mut bytes = [0; 16];
        let mut output = ReadBuf::new(&mut bytes);
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(
            Pin::new(&mut reader).poll_read(&mut context, &mut output),
            Poll::Pending
        ));
        assert_eq!(output.filled().len(), 0);
        assert!(reader.pending.is_some());
        tokio::task::yield_now().await;
        // Cancel the awaiting read without losing buffered cursor authority.
        Seek::seek(&mut reader, SeekFrom::Start(5)).unwrap();
        assert!(reader.pending.is_none());
        let mut dropped = spool.reader().unwrap();
        assert!(
            Pin::new(&mut dropped)
                .poll_read(&mut context, &mut output)
                .is_pending()
        );
        drop(dropped);
        release.0.take().unwrap().send(()).unwrap();
        gate.await.unwrap();
        let mut result = [0; 4];
        AsyncReadExt::read_exact(&mut reader, &mut result)
            .await
            .unwrap();
        assert_eq!(&result, b"5678");
        // A smaller buffer after the first read receives the pending chunk's
        // remainder rather than skipping bytes already read by the worker.
        let mut byte = [0];
        AsyncReadExt::read_exact(&mut reader, &mut byte)
            .await
            .unwrap();
        assert_eq!(&byte, b"9");
        Seek::seek(&mut reader, SeekFrom::Start(0)).unwrap();
        AsyncReadExt::read_exact(&mut reader, &mut byte)
            .await
            .unwrap();
        assert_eq!(&byte, b"0");
    });
}

#[tokio::test(flavor = "current_thread")]
async fn truncation_after_reader_creation_is_not_a_successful_early_eof() {
    let spool = spool();
    let mut reader = spool.reader().unwrap();
    #[cfg(unix)]
    let ArtifactSpool::Temporary(file) = &spool else {
        panic!("unexpected test case");
    };
    #[cfg(not(unix))]
    let ArtifactSpool::Temporary(file) = &spool;
    file.as_file().set_len(0).unwrap();
    let mut byte = [0];
    assert_eq!(
        AsyncReadExt::read(&mut reader, &mut byte)
            .await
            .unwrap_err()
            .kind(),
        io::ErrorKind::UnexpectedEof
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn async_reader_never_reopens_the_original_path() {
    let spool = spool();
    let mut reader = spool.reader().unwrap();
    let ArtifactSpool::Temporary(file) = &spool else {
        panic!("unexpected test case");
    };
    std::fs::remove_file(file.path()).unwrap();
    std::os::unix::fs::symlink("/dev/null", file.path()).unwrap();
    let mut bytes = [0; 16];
    AsyncReadExt::read_exact(&mut reader, &mut bytes)
        .await
        .unwrap();
    assert_eq!(&bytes, b"0123456789abcdef");
}
