// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed failures for segment-store access, configuration, and materialization.

use crate::model::exchange::endpoint::Handle;

/// Errors returned by segment-store reads, preparation, and body materialization.
#[derive(Debug, thiserror::Error)]
pub enum SegmentError {
    /// A dense segment handle does not exist in the selected store.
    #[error("unknown segment handle {0}")]
    UnknownHandle(Handle),
    /// A retaining read attempted to pin a chunk still being appended.
    #[error("chunk {0} is not sealed; publish it before retaining shared bytes")]
    UnsealedChunk(u32),
    /// A `u32` segment-store quantity overflowed: more than `u32::MAX` unique
    /// segments interned, a text segment's token count, or a parent handle
    /// shifted past the arena's capacity while concatenating disjoint pools.
    #[error("segment arena exceeded the u32 handle capacity")]
    SegmentCapacityExceeded,
    /// A payload was used in a materialization position that requires another kind.
    #[error("segment handle {handle} contains {actual}, expected {expected}")]
    PayloadKind {
        /// Dense handle of the incompatible payload.
        handle: Handle,
        /// Human-readable expected payload kind.
        expected: &'static str,
        /// Human-readable actual payload kind.
        actual: &'static str,
    },
    /// A supposedly pre-serialized JSON slice is malformed for the requested operation.
    #[error("invalid pre-serialized wire JSON: {0}")]
    InvalidWire(String),
    /// A dynamic assembly program referenced an unresolved splice key.
    #[error("unresolved dynamic message splice {0:?}")]
    MissingSplice(String),
    /// A [`BodyPlan`](crate::segment_store::body_plan::BodyPlan) reserved field slot was left
    /// unfilled at materialization, or a fill named a slot the plan never
    /// reserved.
    #[error("invalid body-plan field reservation: {0}")]
    ReservedField(String),
    /// A parsed or composed dataset row violates its format contract.
    #[error("invalid dataset: {0}")]
    Validation(String),
    /// A process-local segment-store setting is invalid.
    #[error(transparent)]
    Environment(#[from] crate::env::EnvError),
    /// A writer panicked while holding a [`SegmentCatalog`](crate::segment_store::SegmentCatalog)
    /// lock, so the catalog may hold a half-published layer whose content and
    /// program views disagree. Reusing it could publish a torn layer, so the
    /// catalog fails closed instead.
    #[error("segment catalog lock poisoned by a panicking writer")]
    CatalogPoisoned,
    /// A portable segment-store archive is malformed, unsupported, corrupt, or
    /// exceeds a caller-selected resource limit.
    #[error("invalid segment-store archive: {0}")]
    Archive(String),
}

/// Convenience alias for results from segment-layer operations.
pub type SegmentResult<T> = std::result::Result<T, SegmentError>;
