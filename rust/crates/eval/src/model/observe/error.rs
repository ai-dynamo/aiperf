// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed, content-free observation errors.
//!
//! Errors name the violated boundary (schema, size, identity, cursor) without
//! echoing protected payload content, protected paths, or raw upstream bodies.

use crate::model::observe::bounds;

/// Why a subscription cursor cannot be served from the retained window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResyncReason {
    /// The cursor predates the bounded replay window; replay would silently
    /// drop events, so the client must refetch a snapshot.
    WindowEvicted,
    /// The producer restarted; the cursor's observation epoch is stale.
    /// Committed state is repairable from journal replay; old ephemeral
    /// events remain explicitly incomplete.
    EpochChanged,
    /// The cursor's run identity does not match the served run. Cross-run
    /// merges are always refused.
    RunMismatch,
    /// The cursor's filter/sort or snapshot boundary no longer matches the
    /// request that minted it — including a page token whose trial rows
    /// moved past its minted boundary.
    QueryChanged,
    /// A journal repair restored a committed fact at or behind the
    /// projection's journal high-water: a client's journal-position
    /// precedence suppresses the restored fact's bare event frame, so the
    /// client must refetch the repaired snapshot to re-anchor.
    JournalRepaired,
}

/// An observation contract violation, content-free by construction.
#[derive(Debug, thiserror::Error)]
pub enum ObserveError {
    /// The envelope declared a schema other than [`crate::model::observe::schema::OBSERVE_SCHEMA`].
    #[error("observation schema mismatch: expected {expected}, found {found:?}")]
    SchemaMismatch {
        /// The schema this build decodes.
        expected: &'static str,
        /// The declared schema (bounded).
        found: String,
    },
    /// A frame, page, or field exceeded its documented bound.
    #[error("observation {what} is {actual} bytes, over the {limit}-byte bound")]
    Oversize {
        /// Which bound was violated (e.g. `event frame`, `snapshot`).
        what: &'static str,
        /// The bound.
        limit: usize,
        /// The observed size.
        actual: usize,
    },
    /// The bytes were not a well-formed observation value. The display
    /// names the serde error class only, never the input text — see
    /// [`MalformedError`].
    #[error("malformed observation value: {0}")]
    Malformed(#[from] MalformedError),
    /// A cursor could not be decoded or failed its binding checks.
    #[error("invalid observation cursor: {reason}")]
    CursorInvalid {
        /// What failed (never the cursor's protected content).
        reason: String,
    },
    /// The requested stream position cannot be served; the client must
    /// refetch a snapshot and resubscribe.
    #[error("resync required: {reason:?}")]
    ResyncRequired {
        /// Why replay cannot serve the cursor.
        reason: ResyncReason,
    },
    /// An update's identity (run, epoch, entity) is inconsistent with the
    /// projection it was applied to.
    #[error("observation identity mismatch: {reason}")]
    IdentityMismatch {
        /// Which identity dimension conflicted.
        reason: String,
    },
}

impl ObserveError {
    /// The bounded human-readable detail of a schema's declared version.
    pub(crate) fn bounded_found(found: &str) -> String {
        found.chars().take(bounds::MAX_REASON_CHARS).collect()
    }
}

/// The malformed-value diagnostic behind [`ObserveError::Malformed`].
///
/// `Display` is content-free by construction: it names only the serde
/// error class, never the input text — a serde syntax or data diagnostic
/// quotes the offending bytes verbatim, and those bytes can carry
/// sensitive content. The wrapped diagnostic stays available through
/// [`std::error::Error::source`] for structured handling that owns the
/// disclosure decision.
#[derive(Debug)]
pub struct MalformedError(serde_json::Error);

impl MalformedError {
    /// The serde error class named by the content-free display.
    fn class(&self) -> &'static str {
        match self.0.classify() {
            serde_json::error::Category::Io => "io error",
            serde_json::error::Category::Syntax => "syntax error",
            serde_json::error::Category::Data => "data error",
            serde_json::error::Category::Eof => "truncated input",
        }
    }
}

impl std::fmt::Display for MalformedError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.class())
    }
}

impl std::error::Error for MalformedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

impl From<serde_json::Error> for MalformedError {
    fn from(error: serde_json::Error) -> Self {
        Self(error)
    }
}
