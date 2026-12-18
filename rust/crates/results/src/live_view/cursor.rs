// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Projection cursors and upstream coverage.
//!
//! Two orderings exist and never cross-compare. The **upstream** ordering is
//! the producer's observation sequence (protocol-v2 `sequence`, and for
//! distributed sources the controller's own sequence). The **projection**
//! ordering is the reducer's revision counter, which the browser uses as its
//! cursor. A projection reset re-seeds the reducer without renumbering
//! upstream events, and an upstream reset does not silently continue a browser
//! cursor.

use serde::{Deserialize, Serialize};

use crate::live_view::identity::LiveIdentity;
use crate::live_view::value::DecimalU64;

/// What the projection has actually observed upstream.
///
/// Coverage is reported, not assumed: a view that has seen no upstream event
/// says so instead of presenting zeroed facts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpstreamCoverage {
    /// Highest upstream sequence folded into this projection, when any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_sequence: Option<DecimalU64>,
    /// Whether the projection is known to have lost observations (bounded
    /// ingest overflow, a refused observation, or a re-seed). A source-v2
    /// sequence gap is not loss: the producer's coalescing creates gaps by
    /// contract, so the coverage high-water mark advances across one without
    /// setting this flag. A lossy projection says so and never claims
    /// completeness.
    pub lossy: bool,
    /// Upstream resets observed since the projection started. A non-zero count
    /// means earlier facts came from a superseded upstream incarnation.
    pub upstream_resets: u64,
}

/// A browser's exact resume point in one projection incarnation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectionCursor {
    /// The projection this cursor belongs to.
    pub identity: LiveIdentity,
    /// The projection revision the client has fully applied.
    pub cursor: DecimalU64,
}

impl ProjectionCursor {
    /// Whether this cursor can resume against `identity` without a resync.
    #[must_use]
    pub fn resumes(&self, identity: &LiveIdentity) -> bool {
        self.identity.matches(identity)
    }
}

/// Why a client must discard its state and install a fresh snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResyncReason {
    /// The projection incarnation changed (history discarded or re-seeded).
    IncarnationChanged,
    /// The requested base cursor is older than the retained diff window.
    CursorExpired,
    /// The requested base cursor is ahead of the projection (client/server
    /// disagreement, or a cursor from another projection).
    CursorAhead,
    /// The subject identity does not match the subscription.
    IdentityMismatch,
    /// The projection could not provide a bounded, decodable snapshot.
    SnapshotUnavailable,
    /// The client's schema version is not the one this projection serves.
    SchemaMismatch,
}
