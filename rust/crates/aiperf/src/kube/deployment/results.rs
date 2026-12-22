// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public-only eval report-generation egress, storage and serving primitives.
//!
//! This crate owns the data plane between a native eval controller and
//! the existing results service. The results service never mounts the protected
//! run root: after publishing an immutable generation, the trusted writer uploads
//! its allowlisted public members and manifest with a pod-bound projected
//! ServiceAccount token whose audience is this service. Uploads are bounded,
//! no-follow reads of the public generation only, idempotent by member digest.
//! Until a validated result receipt binds a manifest digest, pushed generations
//! are served only as labelled provisional progress; receipt validation marks the
//! matching generation sealed and current. Egress is a data upload, never a
//! control channel or terminal authority: its failure cannot block a seal or
//! change a score.
//!
//! - [`store`] is the results-service side: a digest-verified, no-replace,
//!   content-addressed store for manifests and allowlisted members.
//! - [`auth`] is the pure upload-admission decision over an admitted TokenReview
//!   result; the Kubernetes calls that produce its inputs live with the caller.
//! - [`seal`] resolves the receipt-bound sealed/current decision from canonical
//!   AIPerfEval status and a validated result receipt.
//! - [`upload`] is the controller-side uploader over plain HTTP.
//!
//! Wire contracts (`ReportGeneration`, `ReportPointer`, `PublicMember`,
//! `ResultReceipt`, `AllocationSlot`) are imported from their owning crates,
//! never duplicated here.

pub mod auth;
pub mod key;
mod paths;
pub mod seal;
pub mod store;
pub mod upload;

pub use key::{EvalKey, GENERATION_STATE_HEADER, GenerationKey, WRITER_EPOCH_HEADER};

/// The chart-facing feature gate for the detached eval-observation plane
/// (`evalObservation.enabled`). The results server serves its session, read
/// and asset routes only when this variable is "1"; the detached eval
/// controller constructs its observation bridge only when the materializer
/// propagated "1" into the pod env. Absent or any other value is off — both
/// sides fail closed toward not serving and not pushing.
pub const OBSERVE_ENABLED_ENV: &str = "AIPERF_EVAL_OBSERVE_ENABLED";
