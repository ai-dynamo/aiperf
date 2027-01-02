// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Digest-bound OCI Distribution transport; artifact semantics belong to consumers.
//! Credentials are runtime-only, origin-scoped and absent from diagnostics.

#![deny(missing_docs)]

mod auth;
mod client;
mod publication;

pub use auth::RegistryCredentials;
pub use client::RegistryClient;

/// Closed registry failures. Server bodies, URLs, challenges and credentials are never echoed.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RegistryError {
    /// Invalid origin, repository, digest, bounds or request metadata.
    #[error("invalid OCI registry request")]
    Request,
    /// The explicit credentials do not authorize the contacted origin.
    #[error("OCI registry credential origin is not authorized")]
    CredentialOrigin,
    /// Explicit credential file is absent, unsafe, malformed or does not cover the origin.
    #[error("OCI registry credential file admission failed")]
    CredentialFile,
    /// Docker identity tokens and credential-helper/store execution are not supported.
    #[error("OCI registry credential helpers, stores and identity tokens are unsupported")]
    UnsupportedCredentials,
    /// Unsupported, malformed or refused authentication.
    #[error("OCI registry authentication failed")]
    Authentication,
    /// A verified-TLS request or bounded response stream failed.
    #[error("OCI registry transport failed")]
    Transport,
    /// HTTP status, without its potentially sensitive response body.
    #[error("OCI registry returned HTTP {0}")]
    Http(u16),
    /// Descriptor bounds, exact length or SHA-256 did not match.
    #[error("OCI registry payload identity or bounds failed")]
    Integrity,
    /// The caller's private staging input or output failed.
    #[error("OCI registry staging write failed")]
    Staging,
}

/// An exact SHA-256 blob descriptor and admitted transfer ceiling.
/// Media-type and artifact-layout validation remain with the owning consumer.
pub struct BlobRequest<'a> {
    /// Canonical `sha256:`-prefixed content identity.
    pub digest: &'a str,
    /// Exact descriptor byte length.
    pub size: u64,
    /// Maximum bytes admitted by the caller, independently of the descriptor.
    pub maximum: u64,
}

fn valid_digest(value: &str) -> bool {
    value.strip_prefix("sha256:").is_some_and(|hex| {
        hex.len() == 64
            && hex
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    })
}

fn valid_repository(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 255
        && value.split('/').all(|component| {
            !component.is_empty()
                && component
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphanumeric)
                && component
                    .as_bytes()
                    .last()
                    .is_some_and(u8::is_ascii_alphanumeric)
                && component.bytes().all(|byte| {
                    byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || matches!(byte, b'.' | b'_' | b'-')
                })
        })
}
