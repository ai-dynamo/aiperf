// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic short-read controls shared by the two owned io_uring drains.

use std::future::Future;
use std::task::{Context, Poll, Waker};

use monoio::buf::{IoBufMut, IoVecBufMut};
use monoio::io::{AsyncReadRent, CancelHandle, CancelableAsyncReadRent, Canceller};

use super::{MAX_REFUSAL_DRAIN_BYTES, drain_refusal_bytes};

struct FragmentedReader {
    first: usize,
    emitted: usize,
    last_read: usize,
}

impl AsyncReadRent for FragmentedReader {
    async fn read<T: IoBufMut>(&mut self, buf: T) -> monoio::BufResult<usize, T> {
        (Err(std::io::ErrorKind::Unsupported.into()), buf)
    }

    async fn readv<T: IoVecBufMut>(&mut self, buf: T) -> monoio::BufResult<usize, T> {
        (Err(std::io::ErrorKind::Unsupported.into()), buf)
    }
}

impl CancelableAsyncReadRent for FragmentedReader {
    async fn cancelable_read<T: IoBufMut>(
        &mut self,
        mut buf: T,
        _: CancelHandle,
    ) -> monoio::BufResult<usize, T> {
        self.last_read = buf.bytes_total();
        let n = if self.emitted == 0 {
            self.first.min(self.last_read)
        } else {
            self.last_read
        };
        self.emitted += n;
        assert!(self.emitted <= MAX_REFUSAL_DRAIN_BYTES);
        // The drain initializes its entire scratch buffer; this fake observes
        // requested/returned lengths only and never accesses uninitialized data.
        (Ok(n), buf)
    }

    async fn cancelable_readv<T: IoVecBufMut>(
        &mut self,
        buf: T,
        _: CancelHandle,
    ) -> monoio::BufResult<usize, T> {
        (Err(std::io::ErrorKind::Unsupported.into()), buf)
    }
}

#[test]
fn fragmented_reads_stop_at_the_exact_byte_cap() {
    for first in [1, 7, 8191] {
        let mut reader = FragmentedReader {
            first,
            emitted: 0,
            last_read: 0,
        };
        let result = {
            let mut future =
                std::pin::pin!(drain_refusal_bytes(&mut reader, Canceller::new().handle()));
            future
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
        };
        assert_eq!(result, Poll::Ready(MAX_REFUSAL_DRAIN_BYTES));
        assert_eq!(reader.emitted, MAX_REFUSAL_DRAIN_BYTES);
        assert_eq!(reader.last_read, 8192 - first);
    }
}
