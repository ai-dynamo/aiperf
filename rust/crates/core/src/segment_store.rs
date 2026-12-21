// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Content-addressed segment arena and declarative request-body planning.
//!
//! This crate owns the segment interner, the read seam over a frozen arena, and
//! the body plan that endpoints fill at lowering time. It sits between the
//! exchange vocabulary (`crate::model::exchange`) and `aiperf-engine`.
//!
//! It is deliberately its own crate rather than part of the vocabulary, for
//! two reasons. First, decomposition is the point: folding 3500 lines of
//! arena and body-plan logic into the vocabulary would make it a grab-bag
//! rather than a boundary. Second, `crate::transport_http_wire` and
//! `aiperf_engine::grpc_wire` depend on the vocabulary, and a body plan
//! closes over the run's segment arena and therefore cannot leave the
//! engine -- which is why `crate::request_execution::project` exists.
//! Putting [`segment::SegmentStore`] in the vocabulary would make the arena
//! visible in exactly the crates the design keeps it out of, and would pull
//! `blake3` into every vocabulary dependent.

#![deny(missing_docs)]

pub mod archive;
pub mod body_plan;
pub mod catalog;
pub mod error;
mod hash_filter;
pub mod layered;
pub mod materialize;
pub mod program;
pub mod segment;
pub mod splice_set;

pub use archive::{SegmentStoreArchive, SegmentStoreArchiveLimits};
pub use body_plan::{BodyPlan, FieldName, FieldProgram, FieldValue, RequestBody};
pub use catalog::SegmentCatalog;
pub use error::SegmentError;
#[cfg(any(test, feature = "test-util"))]
pub use layered::LayerFootprint;
pub use layered::{AdoptionSource, LayeredSegmentBuilder, LayeredSegmentStore, StoreRelocation};
pub use segment::{
    ContentId, ContentIdentity, ContentKind, ContentMetadata, MediaKind, NodeView, SegmentStore,
    SnapshotLayout,
};
