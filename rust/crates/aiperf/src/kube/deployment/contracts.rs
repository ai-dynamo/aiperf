// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict detached eval deployment contracts, independent of Kubernetes clients and scoring.

pub mod allocation;
pub mod deployment;
pub mod materialization;
pub mod receipt;
pub mod registry;

#[cfg(test)]
mod dind_tests;
#[cfg(test)]
mod tests;

/// Kubernetes resource identity: a name is a lookup key; UID establishes ownership.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ObjectIdentity {
    /// Exact API object name.
    pub name: String,
    /// Exact immutable Kubernetes UID.
    pub uid: String,
}

impl ObjectIdentity {
    /// Validates bounded API identity without consulting live state.
    pub fn validate(&self) -> Result<(), ContractError> {
        if !is_dns_label(&self.name) || !is_uid(&self.uid) {
            return Err(ContractError::Identity);
        }
        Ok(())
    }
}

/// Closed, content-free rejection vocabulary for untrusted deployment documents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ContractError {
    /// Invalid resource identity or protected namespace.
    #[error("invalid eval deployment resource identity")]
    Identity,
    /// A schema, digest, image or immutable input binding is invalid.
    #[error("invalid eval deployment immutable input binding")]
    Input,
    /// A resource/capacity limit is invalid or unsupported.
    #[error("invalid eval deployment resource envelope")]
    Capacity,
    /// A selected credential binding is not admitted.
    #[error("invalid eval deployment credential binding")]
    Credentials,
    /// An update changes immutable semantics or regresses cancellation/recovery.
    #[error("eval deployment update changes immutable semantics or regresses authority")]
    Mutation,
    /// Receipt binding, coverage or release evidence is invalid.
    #[error("invalid eval deployment receipt")]
    Receipt,
}

impl ContractError {
    /// Existing bounded operator rejection channel; no authored values are reflected.
    pub fn diagnostic(self) -> aiperf_core::model::exchange::diagnostics::RejectionDiagnostic {
        use aiperf_core::model::exchange::diagnostics::{DiagnosticCode, RejectionDiagnostic};
        let (path, code) = match self {
            Self::Identity => ("spec.runtime.slot", DiagnosticCode::InvalidValue),
            Self::Input => ("spec.input", DiagnosticCode::InvalidValue),
            Self::Capacity => ("spec.execution", DiagnosticCode::OutOfRange),
            Self::Credentials => ("spec.credentials", DiagnosticCode::InvalidValue),
            Self::Mutation => ("spec", DiagnosticCode::Conflict),
            Self::Receipt => ("receipt", DiagnosticCode::InvalidValue),
        };
        RejectionDiagnostic::new(path, code)
    }
}

/// Kubernetes DNS label syntax used by the fixed slot resource topology.
pub fn is_dns_label(value: &str) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 63
        && bytes[0].is_ascii_alphanumeric()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
}

/// Valid nonprotected namespace for an explicitly provisioned eval allocation.
pub fn is_workload_namespace(value: &str) -> bool {
    is_dns_label(value)
        && !value.starts_with("kube-")
        && !matches!(value, "default" | "dynamo-system")
}

/// Bounded Kubernetes UID; it is opaque, not assumed to have UUID formatting.
pub fn is_uid(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

/// Stable lowercase SHA-256 over a deterministic strict contract encoding.
pub fn contract_digest(value: &impl serde::Serialize) -> Result<String, ContractError> {
    use sha2::{Digest, Sha256};
    let bytes = serde_json::to_vec(value).map_err(|_| ContractError::Input)?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}
