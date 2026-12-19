// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free constructors and observations of the original credential owners.

use super::*;

impl OperatorConfig {
    /// Construct the explicitly empty operator authority used by an inline fixture.
    pub fn empty_for_probe() -> Self {
        Self {
            values: Vec::new(),
            conversion: Vec::new(),
            environment: Vec::new(),
        }
    }
}

impl PreparedTransport {
    /// Bind the original fixture URL and its explicitly prepared credential custody.
    pub fn with_credentials_for_probe(
        url: String,
        operator: OperatorConfig,
        credentials: PrivateCredentials,
    ) -> Self {
        Self {
            url,
            operator,
            credentials: Some(credentials),
        }
    }

    /// Observe the captured operator values without exposing mutable authority fields.
    pub fn operator_values_for_probe(&self) -> &[(String, OsString)] {
        &self.operator.values
    }

    /// Observe the credential owner retained by this exact transport.
    pub fn credentials_for_probe(&self) -> Option<&PrivateCredentials> {
        self.credentials.as_ref()
    }
}

impl GitFetch<'_> {
    /// Access the already prepared owner for explicit daemon-loss fault injection.
    pub fn credentials_mut_for_probe(&mut self) -> Option<&mut PrivateCredentials> {
        self.prepared.as_mut()?.credentials.as_mut()
    }
}

impl PrivateCredentials {
    /// Observe the owned private helper directory without exposing the TempDir owner.
    pub fn directory_for_probe(&self) -> &std::path::Path {
        self.directory.path()
    }

    /// Observe the exact captured request, never an ambient credential refill.
    pub fn request_for_probe(&self) -> &[u8] {
        &self.request
    }

    /// Request the same worker action as periodic refresh; the caller owns its acknowledgment wait.
    pub fn request_refresh_for_probe(
        &self,
        acknowledge: mpsc::Sender<bool>,
        deadline: Option<Instant>,
    ) -> anyhow::Result<()> {
        self.keepalive
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("credential keepalive is absent"))?
            .control
            .send(CredentialRefresh::Now(acknowledge, deadline))
            .map_err(|_| anyhow::anyhow!("credential keepalive is closed"))
    }

    /// Observe the exact daemon child identity owned by this credential custody.
    pub fn daemon_id_for_probe(&self) -> anyhow::Result<u32> {
        self.daemon
            .as_ref()
            .map(|daemon| daemon._child.0.id())
            .ok_or_else(|| anyhow::anyhow!("credential daemon is absent"))
    }

    /// Poll only the exact owned child, retaining the normal production reaper owner.
    pub fn daemon_status_for_probe(&mut self) -> anyhow::Result<Option<std::process::ExitStatus>> {
        Ok(self
            .daemon
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("credential daemon is absent"))?
            ._child
            .0
            .try_wait()?)
    }

    /// Drop the actual daemon guard to test that verified retention fails closed.
    pub fn remove_daemon_for_probe(&mut self) {
        drop(self.daemon.take());
    }
}

impl ConversionConfig {
    /// Observe captured attribute-file identities without mutating operator configuration.
    pub fn attribute_files_for_probe(&self) -> &[std::path::PathBuf] {
        &self.attribute_files
    }
}
