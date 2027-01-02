// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bound stalled socket writes without imposing a connection or stream lifetime.

use std::{
    future::Future,
    io,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

/// The timer exists only while a write/flush/shutdown is blocked. Successful
/// writes reset it; waiting for the next body frame or WebSocket message does
/// not arm it. Kernel-buffer acceptance is progress, not proof of peer receipt.
pub(super) struct WriteProgressIo<T> {
    inner: T,
    timeout: Duration,
    stalled: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl<T> WriteProgressIo<T> {
    pub(super) fn new(inner: T, timeout: Duration) -> Self {
        Self {
            inner,
            timeout,
            stalled: None,
        }
    }

    fn progress<R>(
        &mut self,
        cx: &mut Context<'_>,
        result: Poll<io::Result<R>>,
    ) -> Poll<io::Result<R>> {
        if result.is_ready() {
            self.stalled = None;
            return result;
        }
        let timer = self
            .stalled
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(self.timeout)));
        if timer.as_mut().poll(cx).is_ready() {
            tracing::debug!("role socket write progress deadline elapsed");
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "role socket write stalled",
            )));
        }
        Poll::Pending
    }
}

impl<T: AsyncRead + Unpin> AsyncRead for WriteProgressIo<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buffer)
    }
}

impl<T: AsyncWrite + Unpin> AsyncWrite for WriteProgressIo<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &[u8],
    ) -> Poll<io::Result<usize>> {
        let result = Pin::new(&mut self.inner).poll_write(cx, buffer);
        self.progress(cx, result)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffers: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let result = Pin::new(&mut self.inner).poll_write_vectored(cx, buffers);
        self.progress(cx, result)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let result = Pin::new(&mut self.inner).poll_flush(cx);
        self.progress(cx, result)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let result = Pin::new(&mut self.inner).poll_shutdown(cx);
        self.progress(cx, result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    struct ScriptedWrite {
        blocked: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl AsyncWrite for ScriptedWrite {
        fn poll_write(
            self: Pin<&mut Self>,
            _: &mut Context<'_>,
            bytes: &[u8],
        ) -> Poll<io::Result<usize>> {
            Poll::Ready(Ok(bytes.len()))
        }
        fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            if self.blocked.load(std::sync::atomic::Ordering::SeqCst) {
                Poll::Pending
            } else {
                Poll::Ready(Ok(()))
            }
        }
        fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            self.poll_flush(cx)
        }
    }

    async fn scripted_operation(
        writer: &mut WriteProgressIo<ScriptedWrite>,
        shutdown: bool,
    ) -> io::Result<()> {
        if shutdown {
            writer.shutdown().await
        } else {
            writer.flush().await
        }
    }

    #[tokio::test(start_paused = true)]
    async fn role_server_pending_flush_and_shutdown_expire_and_success_resets_the_deadline() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        for shutdown in [false, true] {
            let blocked = Arc::new(AtomicBool::new(true));
            let mut writer = WriteProgressIo::new(
                ScriptedWrite {
                    blocked: blocked.clone(),
                },
                Duration::from_secs(10),
            );
            {
                let pending = scripted_operation(&mut writer, shutdown);
                tokio::pin!(pending);
                assert!(futures::poll!(&mut pending).is_pending());
                tokio::time::advance(Duration::from_secs(9)).await;
                blocked.store(false, Ordering::SeqCst);
                pending.await.unwrap();
            }
            blocked.store(true, Ordering::SeqCst);
            let pending = scripted_operation(&mut writer, shutdown);
            tokio::pin!(pending);
            assert!(futures::poll!(&mut pending).is_pending());
            tokio::time::advance(Duration::from_secs(9)).await;
            assert!(
                futures::poll!(&mut pending).is_pending(),
                "successful operation must reset the timer"
            );
            tokio::time::advance(Duration::from_secs(2)).await;
            assert_eq!(pending.await.unwrap_err().kind(), io::ErrorKind::TimedOut);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn role_server_stalled_write_releases_with_timeout() {
        let (writer, _reader) = tokio::io::duplex(1);
        let mut writer = WriteProgressIo::new(writer, Duration::from_secs(10));
        let task = tokio::spawn(async move { writer.write_all(b"ab").await });
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(11)).await;
        assert_eq!(
            task.await.unwrap().unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
    }

    #[tokio::test(start_paused = true)]
    async fn role_server_progressing_writes_outlive_multiple_stall_windows() {
        let (writer, mut reader) = tokio::io::duplex(1);
        let mut writer = WriteProgressIo::new(writer, Duration::from_secs(10));
        let task = tokio::spawn(async move { writer.write_all(b"abcd").await });
        tokio::task::yield_now().await;
        for expected in b"abcd" {
            tokio::time::advance(Duration::from_secs(9)).await;
            let mut byte = [0];
            reader.read_exact(&mut byte).await.unwrap();
            assert_eq!(byte[0], *expected);
            tokio::task::yield_now().await;
        }
        task.await.unwrap().unwrap();
    }
}
