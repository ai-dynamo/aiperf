// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AWS SDK credential-chain loader for SigV4 request signing.
//!
//! The `sigv4` feature adds this loader; the crate owns the signing machinery
//! (per-profile caching, singleflight refresh, periodic re-resolution) but deliberately
//! does not link the AWS SDK runtime: `aws-config` and its
//! `aws-smithy-runtime`/`aws-sdk-sts` subtree would otherwise sit on the
//! workspace build's critical path ahead of every transport consumer. This
//! module owns the one SDK touchpoint — resolving the default or
//! profile-named credential chain — and the `aiperf` command host installs it
//! process-wide at startup through [`install`]. A binary that never installs
//! a loader fails closed at the first signed request or credential preflight
//! with a linkage diagnostic, never the oracle's missing-credentials message
//! and never a silently unsigned request.
//!
//! The load resolves the SDK's default chain, scoped to the authored profile
//! when one is named. The SDK's region is deliberately not read: the signing
//! scope comes from authored intent alone.

use std::future::Future;
use std::pin::Pin;

use crate::transport_http_wire::sigv4::{SigV4RuntimeConfig, install_sigv4_chain_loader};
use aws_config::BehaviorVersion;

/// Install the AWS SDK credential-chain loader process-wide.
///
/// Idempotent (the loader is a pure function of the process environment), so
/// every entry point and test binary can call it without coordination. Call
/// once at binary startup, before any command dispatch.
pub fn install() {
    install_sigv4_chain_loader(load);
}

fn load(profile: Option<&str>) -> Pin<Box<dyn Future<Output = SigV4RuntimeConfig> + Send + '_>> {
    Box::pin(async move {
        let loader = aws_config::defaults(BehaviorVersion::latest());
        let loader = match profile {
            Some(profile) => loader.profile_name(profile),
            None => loader,
        };
        let config = loader.load().await;
        SigV4RuntimeConfig::from_chain(config.credentials_provider())
    })
}
