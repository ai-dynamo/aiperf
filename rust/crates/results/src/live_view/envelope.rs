// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The wire frames a browser receives.
//!
//! One closed vocabulary carries every projection fact: a paged bootstrap
//! snapshot, bounded keyed diffs, an explicit reset, and typed refusals. A
//! client installs a snapshot atomically and then applies diffs whose base
//! cursor it holds exactly; anything else is a reset, never a partial
//! interpretation.

use serde::{Deserialize, Serialize};

use crate::live_view::bounds::{MAX_DIFF_FRAME_BYTES, MAX_SNAPSHOT_PARTS};
use crate::live_view::cursor::{ProjectionCursor, ResyncReason, UpstreamCoverage};
use crate::live_view::diff::DiffBatch;
use crate::live_view::error::LiveViewError;
use crate::live_view::identity::LiveIdentity;
use crate::live_view::schema::LIVE_VIEW_SCHEMA;
use crate::live_view::sweep::SweepView;
use crate::live_view::value::DecimalU64;
use crate::live_view::view::RunView;

/// Opens a paged snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotBegin {
    /// Always [`LIVE_VIEW_SCHEMA`].
    pub schema: String,
    /// The projection this snapshot describes.
    pub identity: LiveIdentity,
    /// The revision the completed snapshot will be at.
    pub cursor: DecimalU64,
    /// What the projection has observed upstream.
    pub coverage: UpstreamCoverage,
    /// How many parts follow, at most [`MAX_SNAPSHOT_PARTS`].
    pub parts_total: u32,
}

/// The subject-typed body of one snapshot page.
///
/// The envelope family names its members for the run they observe, so a page
/// carries the view of its own subject rather than one subject's shape with a
/// second meaning bolted on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "subject", rename_all = "snake_case", deny_unknown_fields)]
pub enum SnapshotPayload {
    /// One benchmark run's view.
    Run {
        /// The run view.
        view: Box<RunView>,
    },
    /// One sweep's view.
    Sweep {
        /// The sweep view.
        view: Box<SweepView>,
    },
}

/// One page of a snapshot.
///
/// Parts are bounded and installed atomically: an incomplete page set never
/// replaces a valid view.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotPart {
    /// Zero-based part index.
    pub index: u32,
    /// The subject-typed view sections this part carries.
    pub payload: SnapshotPayload,
}

/// Closes a snapshot once every part has been installed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotEnd {
    /// The revision the installed snapshot is at; diffs resume from here.
    pub cursor: DecimalU64,
}

/// A bounded keyed update from `base_cursor` to `cursor`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffFrame {
    /// Always [`LIVE_VIEW_SCHEMA`].
    pub schema: String,
    /// The projection this diff belongs to.
    pub identity: LiveIdentity,
    /// The exact revision the client must currently hold.
    pub base_cursor: DecimalU64,
    /// The revision the client holds after applying the batch.
    pub cursor: DecimalU64,
    /// The keyed operations.
    pub batch: DiffBatch,
}

/// Tells a client to discard its state and install a fresh snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResetFrame {
    /// Always [`LIVE_VIEW_SCHEMA`].
    pub schema: String,
    /// The projection the client must resubscribe to.
    pub identity: LiveIdentity,
    /// Why the resync is required.
    pub reason: ResyncReason,
}

/// A typed refusal: the requested subscription cannot be served.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefusalFrame {
    /// Always [`LIVE_VIEW_SCHEMA`].
    pub schema: String,
    /// The refusal reason.
    pub reason: ResyncReason,
    /// A bounded, non-sensitive explanation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// One frame on the `aiperf.live.view.v1` stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "frame", rename_all = "snake_case", deny_unknown_fields)]
pub enum LiveFrame {
    /// A snapshot begins.
    SnapshotBegin(SnapshotBegin),
    /// One snapshot page.
    SnapshotPart(SnapshotPart),
    /// The snapshot is complete.
    SnapshotEnd(SnapshotEnd),
    /// A bounded keyed update.
    Diff(DiffFrame),
    /// The client must resync.
    Reset(ResetFrame),
    /// The subscription is refused.
    Refusal(RefusalFrame),
}

impl LiveFrame {
    /// Decodes one frame with the contract's byte budget.
    ///
    /// # Errors
    ///
    /// - [`LiveViewError::Oversize`] when the frame exceeds
    ///   [`MAX_DIFF_FRAME_BYTES`].
    /// - [`LiveViewError::SchemaMismatch`] when the frame's schema is not
    ///   [`LIVE_VIEW_SCHEMA`].
    /// - [`LiveViewError::Unrepresentable`] when the bytes are not a frame.
    pub fn decode(bytes: &[u8]) -> Result<Self, LiveViewError> {
        if bytes.len() > MAX_DIFF_FRAME_BYTES {
            return Err(LiveViewError::Oversize {
                bytes: bytes.len(),
                limit: MAX_DIFF_FRAME_BYTES,
            });
        }
        let frame: Self =
            serde_json::from_slice(bytes).map_err(|error| LiveViewError::Unrepresentable {
                detail: error.to_string(),
            })?;
        frame.check_schema()?;
        Ok(frame)
    }

    /// Encodes one frame, refusing an oversized result.
    ///
    /// # Errors
    ///
    /// [`LiveViewError::Oversize`] when the encoded frame exceeds the budget.
    pub fn encode(&self) -> Result<Vec<u8>, LiveViewError> {
        let bytes = match serde_json::to_vec(self) {
            Ok(bytes) => bytes,
            Err(error) => {
                // Path tracking is an error-only cost. Keep the normal encoding
                // allocation-free beyond serde_json's own output buffer.
                let mut bytes = Vec::new();
                let mut serializer = serde_json::Serializer::new(&mut bytes);
                let path = match serde_path_to_error::serialize(self, &mut serializer) {
                    Ok(()) => "<unknown>".to_owned(),
                    Err(path_error) => path_error.path().to_string(),
                };
                return Err(LiveViewError::Unrepresentable {
                    detail: format!("{path}: {error}"),
                });
            }
        };
        if bytes.len() > MAX_DIFF_FRAME_BYTES {
            return Err(LiveViewError::Oversize {
                bytes: bytes.len(),
                limit: MAX_DIFF_FRAME_BYTES,
            });
        }
        Ok(bytes)
    }

    /// The schema this frame declares, when it declares one.
    #[must_use]
    pub fn schema(&self) -> &str {
        match self {
            Self::SnapshotBegin(frame) => &frame.schema,
            Self::SnapshotEnd(_) => LIVE_VIEW_SCHEMA,
            Self::SnapshotPart(_) => LIVE_VIEW_SCHEMA,
            Self::Diff(frame) => &frame.schema,
            Self::Reset(frame) => &frame.schema,
            Self::Refusal(frame) => &frame.schema,
        }
    }

    fn check_schema(&self) -> Result<(), LiveViewError> {
        let found = self.schema();
        if found == LIVE_VIEW_SCHEMA {
            return Ok(());
        }
        Err(LiveViewError::SchemaMismatch {
            expected: LIVE_VIEW_SCHEMA.to_owned(),
            found: found.to_owned(),
        })
    }
}

/// A cursor bound to a projection, for a client that has installed a snapshot.
#[must_use]
pub fn cursor_for(identity: &LiveIdentity, revision: u64) -> ProjectionCursor {
    ProjectionCursor {
        identity: identity.clone(),
        cursor: DecimalU64(revision),
    }
}

/// Validates a snapshot's declared part count.
///
/// A snapshot always carries at least one part: an empty view is still one
/// part, so a zero count is a contract violation rather than a shorthand for
/// "nothing to install". The browser refuses a zero count, and a publisher
/// that emitted one would otherwise drive it into an endless resync.
///
/// # Errors
///
/// [`LiveViewError::BoundExceeded`] when the snapshot declares zero parts or
/// more than [`MAX_SNAPSHOT_PARTS`].
pub fn validate_snapshot_begin(frame: &SnapshotBegin) -> Result<(), LiveViewError> {
    if frame.parts_total == 0 || frame.parts_total > MAX_SNAPSHOT_PARTS {
        return Err(LiveViewError::BoundExceeded {
            bound: "snapshot parts",
        });
    }
    Ok(())
}
