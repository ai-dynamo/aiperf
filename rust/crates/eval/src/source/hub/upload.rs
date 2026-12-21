// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The Harbor Hub upload write plane: PostgREST table/RPC writes and probes,
//! the small-object storage endpoint, and the TUS resumable-upload subset,
//! pinned to harbor-framework/harbor @ [`HARBOR_UPLOAD_REVISION`].
//!
//! Ordering is a hard requirement of the pinned contract: a trial row is
//! reserved before its archive write (the storage RLS policy joins the object
//! path's trial id to an existing trial→job row, as the oracle does), and
//! `archive_path` is published last — it doubles as the "finalized" sentinel.
//!
//! [`HARBOR_UPLOAD_REVISION`]: crate::source::hub::config::HARBOR_UPLOAD_REVISION

pub mod db;
pub mod rows;
pub mod tus;

use crate::source::hub::HubError;
use crate::source::hub::authentication::AuthError;

/// One upload-plane failure. Never carries key, token or response-body
/// material.
#[derive(Debug)]
pub enum UploadError {
    /// The auth preflight or exchange failed.
    Auth(AuthError),
    /// Transport, protocol or HTTP failure from the Hub.
    Hub(HubError),
    /// The requested owner organization cannot own the job (the oracle's
    /// `OwnerOrgError`): a non-member explicit
    /// org, an explicit org against a Hub that predates org ownership, a
    /// missing personal org, or an ownership conflict on re-upload. The
    /// message is user-facing, mirroring the oracle's.
    OwnerOrg(String),
    /// A write that must return exactly one confirmed row did not (oracle
    /// `finalize_trial_artifacts`).
    NotConfirmed(&'static str),
}

impl std::fmt::Display for UploadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auth(error) => write!(f, "{error}"),
            Self::Hub(error) => write!(f, "{error}"),
            Self::OwnerOrg(message) => f.write_str(message),
            Self::NotConfirmed(stage) => write!(
                f,
                "Harbor Hub did not confirm the {stage} update for the target row"
            ),
        }
    }
}
impl std::error::Error for UploadError {}

impl From<AuthError> for UploadError {
    fn from(error: AuthError) -> Self {
        Self::Auth(error)
    }
}

impl From<HubError> for UploadError {
    fn from(error: HubError) -> Self {
        Self::Hub(error)
    }
}
