// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pinned immutable body slices crossing the store-free transport boundary.

use std::fmt;
use std::io::IoSlice;
use std::sync::Arc;

use crate::host_probe::memory_footprint::{MemoryFootprintSource, MemoryTracker};
use bytes::{Buf, Bytes, BytesMut};

/// Immutable byte slices whose owner keeps their backing storage alive.
/// Implementations may retain a store pin without exposing store types to plugins.
pub trait BodyChunks: Send + Sync {
    /// Record retained backing storage, or explicitly report unavailable accounting.
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.unknown("transport.body.chunk_owner");
    }

    /// Number of nonempty slices in this body.
    fn chunk_count(&self) -> usize;
    /// Borrow one slice. Its contents and length must never change.
    fn chunk(&self, index: usize) -> &[u8];
}

/// One request-local cursor over a shared pinned body, with no fragment clones.
#[derive(Clone)]
pub struct PinnedBody {
    chunks: Arc<dyn BodyChunks>,
    count: usize,
    index: usize,
    offset: usize,
    remaining: usize,
}

impl PinnedBody {
    /// Validate slice lengths once before handing the immutable body to a transport.
    pub fn new(chunks: Arc<dyn BodyChunks>) -> Result<Self, &'static str> {
        let count = chunks.chunk_count();
        let mut remaining = 0_usize;
        for index in 0..count {
            let len = chunks.chunk(index).len();
            if len == 0 {
                return Err("pinned body contains an empty slice");
            }
            remaining = remaining
                .checked_add(len)
                .ok_or("pinned body length overflow")?;
        }
        Ok(Self {
            chunks,
            count,
            index: 0,
            offset: 0,
            remaining,
        })
    }

    /// Copy the remaining wire into one exact-capacity allocation.
    pub fn to_wire(&self) -> Bytes {
        let mut wire = BytesMut::with_capacity(self.remaining);
        for index in self.index..self.count {
            let chunk = self.chunks.chunk(index);
            wire.extend_from_slice(if index == self.index {
                &chunk[self.offset..]
            } else {
                chunk
            });
        }
        wire.freeze()
    }

    fn bytes(&self) -> impl Iterator<Item = &u8> {
        (self.index..self.count).flat_map(move |index| {
            let chunk = self.chunks.chunk(index);
            if index == self.index {
                &chunk[self.offset..]
            } else {
                chunk
            }
        })
    }
}

impl MemoryFootprintSource for PinnedBody {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if tracker.enter_shared(&self.chunks) {
            tracker.inline_value("transport.body.chunk_owner", self.chunks.as_ref());
            self.chunks.record_memory(tracker);
        }
    }
}

impl fmt::Debug for PinnedBody {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PinnedBody")
            .field("remaining", &self.remaining)
            .field("slices", &(self.count - self.index))
            .finish()
    }
}

impl PartialEq for PinnedBody {
    fn eq(&self, other: &Self) -> bool {
        self.remaining == other.remaining && self.bytes().eq(other.bytes())
    }
}

impl Buf for PinnedBody {
    fn remaining(&self) -> usize {
        self.remaining
    }

    fn chunk(&self) -> &[u8] {
        if self.remaining == 0 {
            &[]
        } else {
            &self.chunks.chunk(self.index)[self.offset..]
        }
    }

    fn advance(&mut self, mut count: usize) {
        assert!(
            count <= self.remaining,
            "body advance exceeds remaining bytes"
        );
        self.remaining -= count;
        while count != 0 {
            let available = self.chunks.chunk(self.index).len() - self.offset;
            if count < available {
                self.offset += count;
                break;
            }
            count -= available;
            self.index += 1;
            self.offset = 0;
        }
    }

    fn chunks_vectored<'a>(&'a self, slices: &mut [IoSlice<'a>]) -> usize {
        let count = slices.len().min(self.count - self.index);
        for (slot, index) in slices.iter_mut().zip(self.index..).take(count) {
            let chunk = self.chunks.chunk(index);
            *slot = IoSlice::new(if index == self.index {
                &chunk[self.offset..]
            } else {
                chunk
            });
        }
        count
    }
}

/// Exact wire data passed to an HTTP encoder as one full frame.
#[derive(Clone, Debug)]
pub enum WireBody {
    /// Already contiguous bytes, including protocol-specific fallbacks.
    Contiguous(Bytes),
    /// Pinned slices that a vectored encoder can consume in place.
    Views(PinnedBody),
}

impl WireBody {
    /// Remaining wire length, independent of its storage layout.
    pub fn len(&self) -> usize {
        self.remaining()
    }

    /// Whether the wire has no remaining bytes.
    pub fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    /// Materialize for a consumer requiring one contiguous byte slice.
    pub fn into_contiguous(self) -> Bytes {
        match self {
            Self::Contiguous(bytes) => bytes,
            Self::Views(body) => body.to_wire(),
        }
    }
}

impl MemoryFootprintSource for WireBody {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        match self {
            Self::Contiguous(bytes) => tracker.shared_bytes("transport.body.contiguous", bytes),
            Self::Views(body) => MemoryFootprintSource::record_memory(body, tracker),
        }
    }
}

impl Default for WireBody {
    fn default() -> Self {
        Self::Contiguous(Bytes::new())
    }
}

impl From<Bytes> for WireBody {
    fn from(bytes: Bytes) -> Self {
        Self::Contiguous(bytes)
    }
}

impl From<PinnedBody> for WireBody {
    fn from(body: PinnedBody) -> Self {
        Self::Views(body)
    }
}

impl Buf for WireBody {
    fn remaining(&self) -> usize {
        match self {
            Self::Contiguous(bytes) => bytes.remaining(),
            Self::Views(body) => body.remaining(),
        }
    }
    fn chunk(&self) -> &[u8] {
        match self {
            Self::Contiguous(bytes) => bytes.chunk(),
            Self::Views(body) => body.chunk(),
        }
    }
    fn advance(&mut self, count: usize) {
        match self {
            Self::Contiguous(bytes) => bytes.advance(count),
            Self::Views(body) => body.advance(count),
        }
    }
    fn chunks_vectored<'a>(&'a self, slices: &mut [IoSlice<'a>]) -> usize {
        match self {
            Self::Contiguous(bytes) => bytes.chunks_vectored(slices),
            Self::Views(body) => body.chunks_vectored(slices),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Chunks(Vec<Bytes>);
    impl BodyChunks for Chunks {
        fn chunk_count(&self) -> usize {
            self.0.len()
        }
        fn chunk(&self, index: usize) -> &[u8] {
            &self.0[index]
        }
    }

    #[test]
    fn pinned_body_clones_only_the_owner_and_keeps_independent_cursors() {
        let owner = Arc::new(Chunks(vec![
            Bytes::from_static(b"abc"),
            Bytes::from_static(b"def"),
        ]));
        let mut body = PinnedBody::new(owner.clone()).unwrap();
        let copy = body.clone();
        assert_eq!(Arc::strong_count(&owner), 3);
        body.advance(4);
        assert_eq!(body.chunk(), b"ef");
        assert_eq!(body.remaining(), 2);
        {
            let mut slices = [IoSlice::new(&[]); 2];
            assert_eq!(body.chunks_vectored(&mut slices), 1);
            assert_eq!(&*slices[0], b"ef");
        }
        assert_eq!(copy.to_wire(), b"abcdef"[..]);
        assert_eq!(body.to_wire(), b"ef"[..]);
        drop(owner);
        assert_eq!(body.to_wire(), b"ef"[..]);
        body.advance(2);
        assert_eq!(body.chunk(), b"");
        let mut slices = [IoSlice::new(&[]); 2];
        assert_eq!(body.chunks_vectored(&mut slices), 0);
    }

    #[test]
    fn pinned_body_equality_is_independent_of_fragment_boundaries() {
        let body = PinnedBody::new(Arc::new(Chunks(vec![
            Bytes::from_static(b"abc"),
            Bytes::from_static(b"def"),
        ])))
        .unwrap();
        let other = PinnedBody::new(Arc::new(Chunks(vec![Bytes::from_static(b"abcdef")]))).unwrap();
        assert_eq!(body, other);
        assert!(PinnedBody::new(Arc::new(Chunks(vec![Bytes::new()]))).is_err());
        let empty = PinnedBody::new(Arc::new(Chunks(Vec::new()))).unwrap();
        assert_eq!(empty.remaining(), 0);
        assert_eq!(empty.chunk(), b"");
    }
}
