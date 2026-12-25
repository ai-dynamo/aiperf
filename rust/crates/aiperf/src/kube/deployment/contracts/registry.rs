// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-only immutable-input registry authority, separate from model credentials.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::kube::deployment::contracts::{ContractError, is_dns_label};

/// Existing control-namespace Secret data reference; never a value or ambient path.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SecretKeyReference {
    /// Existing Secret name in the selected slot's trusted namespace.
    pub secret_name: String,
    /// Explicit data key projected into the controller only.
    pub secret_key: String,
}

impl SecretKeyReference {
    /// Validate bounded Kubernetes Secret reference syntax without reading its data.
    pub fn validate(&self) -> Result<(), ContractError> {
        if !is_dns_label(&self.secret_name)
            || self.secret_key.is_empty()
            || self.secret_key.len() > 253
            || !self
                .secret_key
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        {
            return Err(ContractError::Credentials);
        }
        Ok(())
    }
}

/// Exact registry/token-service authority selected from the immutable slot allowlist.
/// This admits input acquisition only; it grants no implicit publication permission.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RegistryAccess {
    /// Canonical HTTPS registry origin, exactly matching the immutable input reference.
    pub registry_origin: String,
    /// Docker `auths` JSON Secret; absent means anonymous, never ambient discovery.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credentials: Option<SecretKeyReference>,
    /// Additional exact HTTPS token-service origins authorized to receive Basic credentials.
    /// The registry's own origin is already authorized by the transport.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_origins: Vec<String>,
    /// Explicit PEM trust-root bundle Secret, independent of registry authentication.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ca: Option<SecretKeyReference>,
}

impl RegistryAccess {
    /// Reject ambiguous origins, unbounded references and uncredentialed token authority.
    pub fn validate(&self) -> Result<(), ContractError> {
        validate_origin(&self.registry_origin)?;
        if self.credentials.is_none() && self.ca.is_none()
            || self.token_origins.len() > 32
            || self.credentials.is_none() && !self.token_origins.is_empty()
        {
            return Err(ContractError::Credentials);
        }
        if let Some(reference) = &self.credentials {
            reference.validate()?;
        }
        if let Some(reference) = &self.ca {
            reference.validate()?;
        }
        let mut seen = BTreeSet::new();
        for origin in &self.token_origins {
            validate_origin(origin)?;
            if !seen.insert(origin) {
                return Err(ContractError::Credentials);
            }
        }
        Ok(())
    }

    /// Bind the descriptor to one expected canonical input-registry origin.
    pub fn authorizes(&self, expected_origin: &str) -> bool {
        self.validate().is_ok() && self.registry_origin == expected_origin
    }
}

fn validate_origin(origin: &str) -> Result<(), ContractError> {
    if origin.len() > 2048 {
        return Err(ContractError::Credentials);
    }
    let url = url::Url::parse(origin).map_err(|_| ContractError::Credentials)?;
    if url.scheme() != "https"
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.path() != "/"
        || url.origin().ascii_serialization() != origin
    {
        return Err(ContractError::Credentials);
    }
    Ok(())
}

#[cfg(test)]
#[path = "registry_tests.rs"]
mod tests;
