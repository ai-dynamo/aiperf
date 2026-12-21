// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, fail-closed resolution of authored endpoint TLS material paths.
//!
//! Config-v2 endpoints may author paths to a PEM trust bundle and an mTLS
//! client identity (`ssl_ca_bundle_path`, `ssl_client_cert_path`,
//! `ssl_client_key_path`). Resolution runs before any connection — in
//! `validate_endpoint_profiles_v2` (crate::endpoints::profile_validation) on every host
//! that prepares or re-validates the run, and in the server-metrics worker
//! for the endpoint-bound metrics fetcher. Every failure names only the field
//! and path, never the material contents, per the TLS trust semantics contract.
//!
//! Unlike the template/fixed-schedule file probes, these reads FOLLOW
//! symlinks: Kubernetes Secret volumes mount each key through a symlinked
//! `..data/` tree, so rejecting links would break the documented Secret-mount
//! flow.

use crate::transport_http_wire::config::PreparedTlsClientConfig;
use anyhow::{Result, ensure};

/// Maximum bytes read per authored TLS material file. Generous for PEM trust
/// bundles (the full Mozilla CA bundle is ~200 KiB) while still bounding a
/// mis-pointed path.
const MAX_TLS_MATERIAL_BYTES: usize = 1024 * 1024;

/// Resolve authored endpoint TLS material paths into a fully verifying client
/// policy.
///
/// Returns `None` when no material is authored. `context` labels errors (for
/// example `endpoint profile 0`); the individual field is named alongside it.
/// The client certificate chain and private key must be authored together or
/// both omitted.
pub fn resolve_authored_endpoint_tls(
    context: &str,
    ca_bundle_path: Option<&str>,
    client_cert_path: Option<&str>,
    client_key_path: Option<&str>,
) -> Result<Option<PreparedTlsClientConfig>> {
    if ca_bundle_path.is_none() && client_cert_path.is_none() && client_key_path.is_none() {
        return Ok(None);
    }
    ensure!(
        client_cert_path.is_some() == client_key_path.is_some(),
        "{context}: ssl_client_cert_path and ssl_client_key_path must be authored together"
    );
    let ca = ca_bundle_path
        .map(|path| read_tls_material(context, "ssl_ca_bundle_path", path))
        .transpose()?;
    let cert = client_cert_path
        .map(|path| read_tls_material(context, "ssl_client_cert_path", path))
        .transpose()?;
    let key = client_key_path
        .map(|path| read_tls_material(context, "ssl_client_key_path", path))
        .transpose()?;
    let prepared =
        PreparedTlsClientConfig::from_provider_pem(ca.as_deref(), cert.as_deref(), key.as_deref())
            .map_err(|error| {
                anyhow::anyhow!("{context}: invalid authored TLS material: {error}")
            })?;
    Ok(Some(prepared))
}

/// Read one authored TLS material file: a regular file of at most
/// [`MAX_TLS_MATERIAL_BYTES`], following symlinks (Kubernetes Secret volumes
/// mount through symlinked `..data/` trees). The opened descriptor is
/// re-checked so a path swapped between inspection and open cannot
/// substitute a non-regular file. Errors name the field and path only.
fn read_tls_material(context: &str, field: &str, path: &str) -> Result<Vec<u8>> {
    read_tls_material_with(
        context,
        field,
        path,
        crate::fsio::artifact_file::read_regular_following_bounded,
    )
}

/// [`read_tls_material`] with an injectable bounded read, so a test can drive
/// the admission -> open substitution race through the same error mapping.
fn read_tls_material_with(
    context: &str,
    field: &str,
    path: &str,
    read: impl FnOnce(
        &std::path::Path,
        u64,
    ) -> std::result::Result<Vec<u8>, crate::fsio::artifact_file::BoundedReadError>,
) -> Result<Vec<u8>> {
    let path = crate::fsio::path::expand_home_tilde(path);
    read(&path, MAX_TLS_MATERIAL_BYTES as u64).map_err(|error| {
        anyhow::anyhow!(
            "{context}: {field}: read TLS material file {}: {error}",
            path.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tls_material_rejects_same_length_substitution_between_admission_and_open() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ca.pem");
        let replacement = directory.path().join("replacement.pem");
        std::fs::write(&path, b"trusted").unwrap();
        std::fs::write(&replacement, b"decoyed").unwrap();
        let result = read_tls_material_with(
            "test",
            "ssl_ca_bundle_path",
            path.to_str().unwrap(),
            |path, limit| {
                crate::fsio::artifact_file::read_regular_following_bounded_with(
                    path,
                    limit,
                    |path| {
                        std::fs::remove_file(path).unwrap();
                        std::fs::rename(&replacement, path).unwrap();
                        std::fs::File::open(path)
                    },
                )
            },
        );
        assert!(result.is_err(), "a substituted file must not be read");
    }

    #[test]
    fn tls_material_rejects_oversized_file_before_decoding() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("large.pem");
        std::fs::write(&path, vec![b'x'; MAX_TLS_MATERIAL_BYTES + 1]).unwrap();
        let error = read_tls_material("test", "ssl_ca_bundle_path", path.to_str().unwrap())
            .expect_err("oversized material must fail");
        assert!(error.to_string().contains("byte limit"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn tls_material_rejects_fifo_without_reading() {
        use std::os::unix::ffi::OsStrExt as _;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("material.fifo");
        let path_c = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(path_c.as_ptr(), 0o600) }, 0);
        assert!(read_tls_material("test", "ssl_ca_bundle_path", path.to_str().unwrap()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn tls_material_follows_secret_symlink() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target.pem");
        let link = directory.path().join("link.pem");
        std::fs::write(&target, b"trusted").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_eq!(
            read_tls_material("test", "ssl_ca_bundle_path", link.to_str().unwrap()).unwrap(),
            b"trusted"
        );
    }
}
