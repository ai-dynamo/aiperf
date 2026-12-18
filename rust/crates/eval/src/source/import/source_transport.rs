// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Invocation-private Git transport credentials, separate from public lock identity.

use std::{collections::BTreeMap, fmt};

use crate::model::wire::import::registry::{HarborDatasetMetadataLockV1, HarborRegistryLockError};
use crate::model::wire::import::source_transport::HarborGitTransport;

/// Private per-invocation HTTP authority retained across source acquisition stages.
#[derive(Clone, Default)]
pub struct HarborGitCredentials {
    sources: BTreeMap<String, HarborGitTransport>,
}

impl fmt::Debug for HarborGitCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HarborGitCredentials(<redacted>)")
    }
}

impl HarborGitCredentials {
    /// Looks up explicit invocation credentials by the public locked URL identity.
    pub fn transport(&self, public_url: &str) -> Option<&HarborGitTransport> {
        self.sources.get(public_url)
    }

    pub(super) fn retain(
        &mut self,
        source: HarborGitTransport,
    ) -> Result<(), HarborRegistryLockError> {
        if source.has_credentials() {
            if self
                .sources
                .get(source.public_url())
                .is_some_and(|existing| existing != &source)
            {
                return Err(HarborRegistryLockError::Invalid(
                    "ambiguous Git credentials for one public source",
                ));
            }
            self.sources.insert(source.public_url().to_owned(), source);
        }
        Ok(())
    }
}

/// Registry resolution plus nonserialized private transport authority for this invocation.
#[derive(Debug)]
pub struct HarborRegistryResolution {
    /// Public metadata safe for lock serialization.
    pub metadata: HarborDatasetMetadataLockV1,
    /// Private HTTP credentials; never serialized into metadata or execution config.
    pub credentials: HarborGitCredentials,
}

impl HarborRegistryResolution {
    /// Resolves one pinned registry reference while retaining its original HTTP authority.
    pub fn resolve_reference(
        bytes: &[u8],
        url: &str,
        revision: &str,
        reference: &str,
    ) -> Result<Self, HarborRegistryLockError> {
        super::registry::resolve_reference(bytes, url, revision, reference)
    }
}
