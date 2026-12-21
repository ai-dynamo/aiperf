// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Borrowed program invocation inside a dialect's reserved request field.

use bytes::Bytes;

use super::body::ContiguousBody;
use super::{BodySink, ProgramArena, ProgramCursor, ProgramId, PromptCounts, SpliceSource};
use crate::segment_store::error::{SegmentError, SegmentResult};
use crate::segment_store::segment::SegmentStore;

/// One dispatch's borrowed program and worker-local evaluation state.
/// No fragment list or static payload owner is created by this binding.
pub struct ProgramEmission<'a> {
    arena: &'a ProgramArena,
    program: ProgramId,
    store: &'a dyn SegmentStore,
    splices: &'a dyn SpliceSource,
    cursor: &'a mut ProgramCursor,
    counts: Option<PromptCounts>,
}

impl<'a> ProgramEmission<'a> {
    /// Bind one program under the worker's immutable store pin.
    pub fn new(
        arena: &'a ProgramArena,
        program: ProgramId,
        store: &'a dyn SegmentStore,
        splices: &'a dyn SpliceSource,
        cursor: &'a mut ProgramCursor,
    ) -> Self {
        Self {
            arena,
            program,
            store,
            splices,
            cursor,
            counts: None,
        }
    }

    /// Borrow the store used by every static view in this invocation.
    pub fn store(&self) -> &'a dyn SegmentStore {
        self.store
    }

    /// Measure the exact prompt, including dynamic wires and patched holes.
    /// The result is retained only for this immutable borrowed invocation.
    pub fn counts(&mut self) -> SegmentResult<PromptCounts> {
        if let Some(counts) = self.counts {
            return Ok(counts);
        }
        let counts = self.arena.measure(self.program, self.splices)?;
        self.counts = Some(counts);
        Ok(counts)
    }

    /// Exact JSON array length, including brackets and message separators.
    pub fn array_len(&mut self) -> SegmentResult<usize> {
        let counts = self.counts()?;
        let bytes = counts
            .bytes
            .checked_add(counts.messages.saturating_sub(1))
            .and_then(|bytes| bytes.checked_add(2))
            .ok_or_else(|| SegmentError::Validation("prompt array length overflow".into()))?;
        usize::try_from(bytes)
            .map_err(|_| SegmentError::Validation("prompt array exceeds address space".into()))
    }

    /// Stream messages directly into the enclosing body's sink.
    pub fn emit(&mut self, sink: &mut dyn BodySink) -> SegmentResult<PromptCounts> {
        self.cursor
            .evaluate(self.arena, self.program, self.splices, sink)
    }

    /// Materialize one array for a transport which consumes a structured value.
    pub fn materialize(&mut self) -> SegmentResult<Bytes> {
        let len = self.array_len()?;
        let mut sink = ContiguousBody::new(self.store, len);
        sink.inline(b"[");
        self.emit(&mut sink)?;
        sink.inline(b"]");
        sink.finish()
    }
}
