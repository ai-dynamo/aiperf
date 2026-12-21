// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contiguous and vectored body sinks over a worker-local snapshot pin.

use std::io::IoSlice;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use crate::host_probe::memory_footprint::MemoryFootprintSource;
use crate::host_probe::memory_footprint::MemoryTracker;
use bytes::{Buf, Bytes, BytesMut};
use smallvec::SmallVec;

use crate::segment_store::error::{SegmentError, SegmentResult};
use crate::segment_store::program::{BodySink, ByteView};
use crate::segment_store::segment::SegmentStore;

/// Default body-slice budget: unbounded, so a body always keeps its views.
///
/// A trace-replay body routinely carries hundreds to thousands of slices, so any
/// finite default collapses it to one contiguous payload copy at construction,
/// before a transport sees it. Views avoid that copy; what they retain instead is
/// per-slice metadata — one [`Fragment`] per slice, plus the store pin — while the
/// payload bytes stay borrowed from the pinned snapshot. That metadata is smaller
/// than the copy it replaces for a large body but is not free, and it scales with
/// the slice count. Each write stays bounded either way: the transport spans as
/// many vectored writes as it needs, so this budget governs representation, not
/// write size. `AIPERF_BODY_MAX_SLICES` accepts a finite value to restore the
/// contiguous fallback for a controlled A/B.
pub const MAX_BODY_SLICES: usize = usize::MAX;
const SMALL_FRAGMENT_BYTES: usize = 128;

/// Retained body-view budget, read once per process for controlled transport A/B runs.
///
/// @env type: usize (> 0)
/// @env default: unbounded
/// @env description: Maximum retained body slices before contiguous fallback. Read once per process; unset is unbounded (every body keeps its views). Positive decimal integers only; invalid values reject body materialization. A finite value enables the contiguous fallback above that many slices; it does not change the transport's per-write iovec limit.
pub const BODY_MAX_SLICES_ENV: &str = "AIPERF_BODY_MAX_SLICES";

fn parse_body_max_slices(raw: Option<&str>) -> Result<usize, crate::env::EnvError> {
    let Some(raw) = raw else {
        return Ok(MAX_BODY_SLICES);
    };
    raw.parse::<usize>()
        .ok()
        .filter(|value| *value > 0 && raw.bytes().all(|byte| byte.is_ascii_digit()))
        .ok_or_else(|| {
            crate::env::EnvError::new(
                BODY_MAX_SLICES_ENV,
                "expected a positive decimal integer fitting usize",
            )
        })
}

/// Read and validate the process-wide retained-view budget before execution.
/// The first result, including an invalid setting, is cached for the process.
pub fn configured_body_max_slices() -> SegmentResult<usize> {
    static LIMIT: OnceLock<Result<usize, crate::env::EnvError>> = OnceLock::new();
    match LIMIT.get_or_init(|| {
        let raw = crate::env::read_raw(BODY_MAX_SLICES_ENV)?;
        parse_body_max_slices(raw.as_deref())
    }) {
        Ok(value) => Ok(*value),
        Err(error) => Err(SegmentError::Environment(crate::env::EnvError::new(
            error.var(),
            error.message(),
        ))),
    }
}

/// One worker's pin; request clones touch only its worker-private outer count.
/// Hyper requires `Body::Data: Send` even on a local executor, so the pin uses
/// an `Arc` without sharing that outer refcount between workers.
#[derive(Clone)]
pub struct StorePin(Arc<Arc<dyn SegmentStore>>);

impl StorePin {
    /// Pin a phase snapshot once when preparing a worker.
    pub fn new(store: Arc<dyn SegmentStore>) -> Self {
        Self(Arc::new(store))
    }

    /// Borrow the snapshot without cloning any fragment handles.
    pub fn store(&self) -> &dyn SegmentStore {
        self.0.as_ref().as_ref()
    }

    /// Worker-scope census: count this pin's outer owner once and label the
    /// pinned store as root-owned, without walking its shared chunk backing.
    ///
    /// Precondition: a root census separately accounts the pinned store (the
    /// [`MemoryFootprintSource`] implementation is the claim-mode path). This
    /// method never implies backing bytes were counted — a scope without a
    /// root census must not use it.
    pub fn record_worker_scope_memory(&self, tracker: &mut MemoryTracker) {
        if tracker.enter_shared(&self.0) {
            tracker.inline_value("program.body.pin_owner", self.0.as_ref());
            tracker.unknown("program.body.pin_store_root_owned");
        }
    }
}

impl MemoryFootprintSource for StorePin {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if tracker.enter_shared(&self.0) {
            tracker.inline_value("program.body.pin_owner", self.0.as_ref());
        }
        if tracker.enter_shared(self.0.as_ref()) {
            tracker.inline_value("program.body.store_owner", self.store());
            self.store().record_store_memory(tracker);
        }
    }
}

/// Exact-capacity sink for exports and non-vectored transports.
pub struct ContiguousBody<'store> {
    store: &'store dyn SegmentStore,
    bytes: BytesMut,
    exact_len: usize,
    messages: usize,
    error: Option<SegmentError>,
}

impl<'store> ContiguousBody<'store> {
    /// Allocate the complete body once from its precomputed exact length.
    pub fn new(store: &'store dyn SegmentStore, exact_len: usize) -> Self {
        Self {
            store,
            bytes: BytesMut::with_capacity(exact_len),
            exact_len,
            messages: 0,
            error: None,
        }
    }

    /// Return the assembled body or the first invalid view error.
    pub fn finish(self) -> SegmentResult<Bytes> {
        match self.error {
            Some(error) => Err(error),
            None if self.bytes.len() != self.exact_len => Err(SegmentError::Validation(
                "body length differs from its exact-size plan".into(),
            )),
            None => Ok(self.bytes.freeze()),
        }
    }

    fn append(&mut self, bytes: &[u8]) {
        if self.error.is_some() {
            return;
        }
        if self
            .bytes
            .len()
            .checked_add(bytes.len())
            .is_none_or(|len| len > self.exact_len)
        {
            self.error = Some(SegmentError::Validation(
                "body exceeds its exact-size plan".into(),
            ));
            return;
        }
        self.bytes.extend_from_slice(bytes);
    }
}

impl BodySink for ContiguousBody<'_> {
    fn message(&mut self) {
        if self.messages != 0 {
            self.append(b",");
        }
        self.messages += 1;
    }

    fn view(&mut self, view: ByteView) {
        match view.bytes(self.store) {
            Ok(bytes) => self.append(bytes),
            Err(error) => {
                self.error.get_or_insert(error);
            }
        }
    }

    fn owned(&mut self, bytes: &Bytes) {
        self.append(bytes);
    }

    fn inline(&mut self, bytes: &[u8]) {
        self.append(bytes);
    }
}

#[derive(Debug)]
enum Fragment {
    View(ByteView),
    Owned(Bytes),
    Inline(Range<usize>),
}

/// One exact-length `Buf`, retaining views rather than static `Bytes` handles.
///
/// It is intentionally worker-local. Hyper receives it in one `Full` data frame;
/// bodies exceeding the slice budget are flattened before that frame is created.
pub struct VectoredBody {
    pin: StorePin,
    fragments: SmallVec<[Fragment; 8]>,
    inline: SmallVec<[u8; 256]>,
    remaining: usize,
    index: usize,
    offset: usize,
}

impl VectoredBody {
    #[expect(
        clippy::expect_used,
        reason = "invariant: the sink validated every view against this immutable pin before publication"
    )]
    fn fragment(&self, index: usize) -> &[u8] {
        match &self.fragments[index] {
            Fragment::View(view) => {
                // The sink verified this range against this immutable pin.
                view.bytes(self.pin.store())
                    .expect("body view validated before publication")
            }
            Fragment::Owned(bytes) => bytes,
            Fragment::Inline(range) => &self.inline[range.clone()],
        }
    }

    /// Number of nonempty remaining slices under the configured body budget.
    pub fn slice_count(&self) -> usize {
        self.fragments.len() - self.index
    }

    /// Move an already-contiguous fallback out without retaining its store pin.
    pub(crate) fn take_contiguous(&mut self) -> Option<Bytes> {
        if self.remaining == 0 {
            return Some(Bytes::new());
        }
        if self.slice_count() != 1 {
            return None;
        }
        // With one slice left, the remaining fragment is the last one.
        let mut bytes = match self.fragments.pop() {
            Some(Fragment::Owned(bytes)) => bytes,
            other => {
                self.fragments.extend(other);
                return None;
            }
        };
        bytes.advance(self.offset);
        self.remaining = 0;
        self.index = self.fragments.len();
        self.offset = 0;
        Some(bytes)
    }

    /// Copy into one exact-size buffer for a transport without vectored writes.
    pub fn into_contiguous(mut self) -> Bytes {
        if let Some(bytes) = self.take_contiguous() {
            return bytes;
        }
        let mut bytes = BytesMut::with_capacity(self.remaining);
        while self.has_remaining() {
            let chunk = self.chunk();
            let count = chunk.len();
            bytes.extend_from_slice(chunk);
            self.advance(count);
        }
        bytes.freeze()
    }
}

impl MemoryFootprintSource for VectoredBody {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.pin.record_memory(tracker);
        tracker.small_vector("program.body.fragments", &self.fragments);
        tracker.small_vector("program.body.inline", &self.inline);
        for fragment in &self.fragments {
            if let Fragment::Owned(bytes) = fragment {
                tracker.shared_bytes("program.body.dynamic_wire", bytes);
            }
        }
    }
}

impl crate::model::exchange::transport::body_views::BodyChunks for VectoredBody {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        MemoryFootprintSource::record_memory(self, tracker);
    }

    fn chunk_count(&self) -> usize {
        self.slice_count()
    }

    fn chunk(&self, index: usize) -> &[u8] {
        let bytes = self.fragment(self.index + index);
        if index == 0 {
            &bytes[self.offset..]
        } else {
            bytes
        }
    }
}

impl Buf for VectoredBody {
    fn remaining(&self) -> usize {
        self.remaining
    }

    fn chunk(&self) -> &[u8] {
        if self.remaining == 0 {
            &[]
        } else {
            &self.fragment(self.index)[self.offset..]
        }
    }

    fn advance(&mut self, mut count: usize) {
        assert!(
            count <= self.remaining,
            "body advance exceeds remaining bytes"
        );
        self.remaining -= count;
        while count > 0 {
            let available = self.fragment(self.index).len() - self.offset;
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
        let count = slices.len().min(self.slice_count());
        for (slot, index) in slices.iter_mut().zip(self.index..).take(count) {
            let bytes = self.fragment(index);
            *slot = IoSlice::new(if index == self.index {
                &bytes[self.offset..]
            } else {
                bytes
            });
        }
        count
    }
}

/// Fragment-collecting sink that coalesces small adjacent fragments.
pub struct VectoredBodySink {
    body: VectoredBody,
    contiguous: Option<BytesMut>,
    exact_len: Option<usize>,
    messages: usize,
    max_slices: usize,
    error: Option<SegmentError>,
}

impl VectoredBodySink {
    /// Start a body under the worker's pin and process-wide slice budget.
    pub fn new(pin: StorePin) -> Self {
        let (max_slices, error) = match configured_body_max_slices() {
            Ok(value) => (value, None),
            Err(error) => (MAX_BODY_SLICES, Some(error)),
        };
        Self {
            body: VectoredBody {
                pin,
                fragments: SmallVec::new(),
                inline: SmallVec::new(),
                remaining: 0,
                index: 0,
                offset: 0,
            },
            contiguous: None,
            exact_len: None,
            messages: 0,
            max_slices,
            error,
        }
    }

    /// Complete one body, using one contiguous slice when the budget is exceeded.
    pub fn finish(mut self) -> SegmentResult<VectoredBody> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if self.exact_len.is_some_and(|len| len != self.body.remaining) {
            return Err(SegmentError::Validation(
                "body length differs from its exact-size plan".into(),
            ));
        }
        if let Some(bytes) = self.contiguous {
            self.body.fragments.push(Fragment::Owned(bytes.freeze()));
        }
        tracing::trace!(
            target: "aiperf_body_slices",
            messages = self.messages,
            slices = self.body.slice_count(),
            limit = self.max_slices,
            body_bytes = self.body.remaining,
            "request body slices ready"
        );
        Ok(self.body)
    }

    fn add_len(&mut self, len: usize) {
        match self.body.remaining.checked_add(len) {
            Some(total) => self.body.remaining = total,
            None => {
                self.error
                    .get_or_insert_with(|| SegmentError::Validation("body length overflow".into()));
            }
        }
    }

    #[inline]
    fn collapse_over_budget(&mut self) {
        if self.body.fragments.len() > self.max_slices {
            self.collapse();
        }
    }

    #[cold]
    fn collapse(&mut self) {
        tracing::trace!(
            target: "aiperf_body_slices",
            slices = self.body.fragments.len(),
            limit = self.max_slices,
            body_bytes = self.body.remaining,
            planned_body_bytes = self.exact_len,
            "request body slice budget exceeded"
        );
        let mut bytes = BytesMut::with_capacity(self.exact_len.unwrap_or(self.body.remaining));
        for index in 0..self.body.fragments.len() {
            bytes.extend_from_slice(self.body.fragment(index));
        }
        self.body.fragments = SmallVec::new();
        self.body.inline = SmallVec::new();
        self.contiguous = Some(bytes);
    }

    fn push_inline(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.add_len(bytes.len());
        if let Some(contiguous) = &mut self.contiguous {
            contiguous.extend_from_slice(bytes);
            return;
        }
        let start = self.body.inline.len();
        self.body.inline.extend_from_slice(bytes);
        let end = self.body.inline.len();
        match self.body.fragments.last_mut() {
            Some(Fragment::Inline(range)) if range.end == start => range.end = end,
            _ => {
                self.body.fragments.push(Fragment::Inline(start..end));
                self.collapse_over_budget();
            }
        }
    }
}

impl BodySink for VectoredBodySink {
    fn body_len(&mut self, len: usize) {
        self.exact_len = Some(len);
    }

    fn message(&mut self) {
        if self.messages != 0 {
            self.push_inline(b",");
        }
        self.messages += 1;
    }

    fn view(&mut self, view: ByteView) {
        match view.bytes(self.body.pin.store()) {
            Ok(bytes) if self.contiguous.is_some() => {
                let len = bytes.len();
                if let Some(contiguous) = &mut self.contiguous {
                    contiguous.extend_from_slice(bytes);
                }
                self.add_len(len);
            }
            Ok(bytes) if bytes.len() <= SMALL_FRAGMENT_BYTES => {
                let len = bytes.len();
                if len == 0 {
                    return;
                }
                let start = self.body.inline.len();
                self.body.inline.extend_from_slice(bytes);
                let end = self.body.inline.len();
                match self.body.fragments.last_mut() {
                    Some(Fragment::Inline(range)) if range.end == start => range.end = end,
                    _ => self.body.fragments.push(Fragment::Inline(start..end)),
                }
                self.add_len(len);
            }
            Ok(bytes) => {
                self.add_len(bytes.len());
                self.body.fragments.push(Fragment::View(view));
            }
            Err(error) => {
                self.error.get_or_insert(error);
            }
        }
        self.collapse_over_budget();
    }

    fn owned(&mut self, bytes: &Bytes) {
        if self.contiguous.is_some() || bytes.len() <= SMALL_FRAGMENT_BYTES {
            self.push_inline(bytes);
        } else {
            self.add_len(bytes.len());
            self.body.fragments.push(Fragment::Owned(bytes.clone()));
            self.collapse_over_budget();
        }
    }

    fn inline(&mut self, bytes: &[u8]) {
        self.push_inline(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment_store::LayeredSegmentBuilder;

    #[test]
    fn body_slice_budget_defaults_and_validation() {
        assert_eq!(parse_body_max_slices(None).unwrap(), MAX_BODY_SLICES);
        assert_eq!(parse_body_max_slices(Some("4096")).unwrap(), 4096);
        for raw in ["", "0", "-1", "+64", " 64", "64 ", "invalid"] {
            let error = parse_body_max_slices(Some(raw)).unwrap_err();
            assert!(error.to_string().contains("AIPERF_BODY_MAX_SLICES"));
        }
    }

    #[test]
    fn raised_budget_keeps_views_across_bounded_vectored_reads() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = store.intern_raw(Bytes::from(vec![b'x'; 256])).unwrap();
        let store = Arc::new(store.freeze().unwrap());
        let view = ByteView::new(store.as_ref(), handle).unwrap();
        let mut sink = VectoredBodySink::new(StorePin::new(store));
        sink.max_slices = 4096;
        sink.body_len(256_000);
        for _ in 0..1000 {
            sink.view(view);
        }
        let body = sink.finish().unwrap();
        assert_eq!(body.slice_count(), 1000);
        let mut pinned =
            crate::model::exchange::transport::body_views::PinnedBody::new(Arc::new(body)).unwrap();
        let mut batches = 0;
        let mut total = 0;
        while pinned.has_remaining() {
            let bytes = {
                let mut slices = [IoSlice::new(&[]); 64];
                let count = pinned.chunks_vectored(&mut slices);
                assert!((1..=64).contains(&count));
                for slice in &slices[..count] {
                    assert!(slice.iter().all(|byte| *byte == b'x'));
                }
                slices[..count]
                    .iter()
                    .map(|slice| slice.len())
                    .sum::<usize>()
            };
            pinned.advance(bytes);
            total += bytes;
            batches += 1;
        }
        assert_eq!(total, 256_000);
        assert_eq!(batches, 16);
    }

    #[test]
    fn over_budget_emission_keeps_bounded_fragments_and_one_fallback_allocation() {
        let mut store = LayeredSegmentBuilder::new();
        let wire = Bytes::from(vec![b'x'; 200]);
        let handle = store.intern_raw(wire.clone()).unwrap();
        let store = Arc::new(store.freeze().unwrap());
        let view = ByteView::new(store.as_ref(), handle).unwrap();
        let mut sink = VectoredBodySink::new(StorePin::new(store));
        // Pin a finite budget: the production default is unbounded, so it would
        // never exercise the over-budget collapse this test exists to cover.
        sink.max_slices = 63;
        sink.body_len(402_000);
        let mut fallback_pointer = None;
        for _ in 0..1000 {
            sink.view(view);
            sink.inline(b",");
            sink.owned(&wire);
            sink.inline(b";");
            assert!(sink.body.fragments.len() <= 63);
            if let Some(bytes) = &sink.contiguous {
                let pointer = *fallback_pointer.get_or_insert(bytes.as_ptr());
                assert_eq!(bytes.as_ptr(), pointer);
            }
        }
        let body = sink.finish().unwrap();
        assert_eq!(body.slice_count(), 1);
        let bytes = body.into_contiguous();
        assert_eq!(bytes.as_ptr(), fallback_pointer.unwrap());
        assert_eq!(bytes.len(), 402_000);
        for group in bytes.as_chunks::<402>().0 {
            assert_eq!(&group[..200], wire.as_ref());
            assert_eq!(group[200], b',');
            assert_eq!(&group[201..401], wire.as_ref());
            assert_eq!(group[401], b';');
        }
    }

    #[test]
    fn vectored_body_rejects_an_incorrect_enclosing_length() {
        let store = Arc::new(LayeredSegmentBuilder::new().freeze().unwrap());
        let mut sink = VectoredBodySink::new(StorePin::new(store));
        sink.body_len(2);
        sink.inline(b"abc");
        assert!(sink.finish().is_err());
    }

    #[test]
    fn worker_scope_pin_census_dedups_owners_and_never_walks_store_backing() {
        let mut builder = LayeredSegmentBuilder::new();
        builder.intern_raw(Bytes::from(vec![b'x'; 4096])).unwrap();
        let store: Arc<dyn SegmentStore> = Arc::new(builder.freeze().unwrap());
        let pin = StorePin::new(store);
        let mut tracker = MemoryTracker::default();
        pin.record_worker_scope_memory(&mut tracker);
        pin.clone().record_worker_scope_memory(&mut tracker);
        let report = tracker.finish();
        // The pinned store's chunk backing is labelled root-owned, never walked.
        assert!(
            report
                .components
                .iter()
                .all(|row| !row.name.starts_with("segments."))
        );
        assert_eq!(
            report.untracked_owners,
            ["program.body.pin_store_root_owned"]
        );
        // Cloned pins share one outer owner, counted once.
        assert_eq!(report.shared_objects, 1);
        let owner = report
            .components
            .iter()
            .find(|row| row.name == "program.body.pin_owner")
            .unwrap();
        assert_eq!(owner.elements, 1);
    }

    #[test]
    fn envelope_punctuation_stays_inline_until_its_bounded_capacity() {
        let store = Arc::new(LayeredSegmentBuilder::new().freeze().unwrap());
        let mut sink = VectoredBodySink::new(StorePin::new(store));
        for _ in 0..256 {
            sink.inline(b"x");
        }
        assert!(!sink.body.inline.spilled());
        assert_eq!(sink.body.fragments.len(), 1);
        sink.inline(b"y");
        assert!(sink.body.inline.spilled());
        let body = sink.finish().unwrap().into_contiguous();
        assert_eq!(&body[..256], &[b'x'; 256]);
        assert_eq!(body[256], b'y');
    }
}
