// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Concrete streaming source implementations and their built-in registration.
//!
//! Each source is gated by the feature that owns its dependency graph, so a
//! build without `streaming-s3` links none of the AWS SDK. The sources register into
//! `crate::streaming::declaration` through `linkme`, so a composition root that
//! wants them in the builtin inventory must link this crate.

#[cfg(feature = "streaming-s3")]
pub mod aws;
pub mod hf_credentials;
pub mod hf_rows;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub mod local;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
#[path = "sources/local_unsupported.rs"]
pub mod local;

/// Narrow provider-neutral S3 listing and object-read seam.
#[cfg(feature = "streaming-s3")]
pub mod s3_client;

/// S3 reconciliation policy, identity, and finite/follow source.
#[cfg(feature = "streaming-s3")]
pub mod s3;

// Sources that need host-resolved authority to exist at all — `hf_rows` binds
// an [`hf_rows::HfPageTransportFactory`] carrying credentials and the HTTP
// client — are constructed by the run composition root only after that
// authority exists. Static source declarations cover fully compiled shapes.

/// Whether S3 source and object-store support are compiled.
pub const STREAMING_S3_COMPILED: bool = cfg!(feature = "streaming-s3");
