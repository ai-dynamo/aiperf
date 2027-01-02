// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trusted-controller registry credentials and TLS roots from admitted Secret projections.

use std::{
    fs::OpenOptions,
    io::Read,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::Path,
    time::Duration,
};

use crate::kube::deployment::contracts::registry::RegistryAccess;
use aiperf_eval::oci::{RegistryClient, RegistryCredentials};

use crate::kube::deployment::credentials::open_projected;

/// Fixed controller-only projection root; auth file is ordinal `0`, optional CA ordinal `1`.
pub const REGISTRY_ACCESS_PATH: &str = "/var/run/aiperf-eval/registry-access";
const MAX_CA_BYTES: u64 = 256 * 1024;

/// Runtime-only credential/trust snapshot; never serialized or copied into task authority.
pub struct ControllerRegistryAccess {
    credentials: Option<RegistryCredentials>,
    roots_pem: Option<Vec<u8>>,
}

/// Content-free registry credential or TLS-root admission refusal.
#[derive(Debug, thiserror::Error)]
#[error("controller registry credential admission failed")]
pub struct RegistryAdmissionError;

impl ControllerRegistryAccess {
    /// Snapshot an already slot-admitted descriptor from a pinned projected-volume root.
    /// Ordinary Kubernetes `..data` symlinks are allowed only beneath that root through
    /// the shared verified projection opener. A mismatch refuses before reading files.
    /// `None` means anonymous/public trust, without touching root or ambient credentials.
    pub fn load(
        access: Option<&RegistryAccess>,
        expected_origin: &str,
        root: &Path,
    ) -> Result<Self, RegistryAdmissionError> {
        let Some(access) = access else {
            return Ok(Self {
                credentials: None,
                roots_pem: None,
            });
        };
        if !access.authorizes(expected_origin) {
            return Err(RegistryAdmissionError);
        }
        let root = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(root)
            .map_err(|_| RegistryAdmissionError)?;
        let credentials = if access.credentials.is_some() {
            let file = open_projected(&root, 0).map_err(|_| RegistryAdmissionError)?;
            let origins = access
                .token_origins
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>();
            Some(
                RegistryCredentials::from_open_file(&file, expected_origin, &origins)
                    .map_err(|_| RegistryAdmissionError)?,
            )
        } else {
            None
        };
        let roots_pem = if access.ca.is_some() {
            let file = open_projected(&root, 1).map_err(|_| RegistryAdmissionError)?;
            let metadata = file.metadata().map_err(|_| RegistryAdmissionError)?;
            if !metadata.is_file()
                || metadata.len() == 0
                || metadata.len() > MAX_CA_BYTES
                || metadata.mode() & 0o022 != 0
            {
                return Err(RegistryAdmissionError);
            }
            let mut bytes = Vec::new();
            file.take(MAX_CA_BYTES + 1)
                .read_to_end(&mut bytes)
                .map_err(|_| RegistryAdmissionError)?;
            if bytes.is_empty() || bytes.len() as u64 > MAX_CA_BYTES {
                return Err(RegistryAdmissionError);
            }
            // Reuse transport's complete PEM validation and verified-TLS construction,
            // without any request or registry credential consumption.
            RegistryClient::new(expected_origin, None, Duration::from_secs(1), Some(&bytes))
                .map_err(|_| RegistryAdmissionError)?;
            Some(bytes)
        } else {
            None
        };
        Ok(Self {
            credentials,
            roots_pem,
        })
    }

    /// Move the admitted runtime values directly into immutable input acquisition.
    pub fn into_parts(self) -> (Option<RegistryCredentials>, Option<Vec<u8>>) {
        (self.credentials, self.roots_pem)
    }
}

#[cfg(test)]
#[path = "registry_credentials_tests.rs"]
mod tests;
