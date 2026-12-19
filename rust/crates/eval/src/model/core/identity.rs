// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Validated immutable identifiers used by native evaluation records.

use serde::{Deserialize, Serialize};

/// A validated `blake3:` artifact digest, boundary-owned by `aiperf_core::digest`.
use aiperf_core::digest::artifact_digest::{ArtifactDigest, EvalIdentityError};

/// A task identifier within the `eval` namespace.
#[derive(Clone, Debug, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EvalTaskId(String);

impl EvalTaskId {
    /// Constructs a nonempty task identifier.
    pub fn new(value: impl Into<String>) -> Result<Self, EvalIdentityError> {
        let value = value.into();
        if value.trim().is_empty() {
            return Err(EvalIdentityError::Empty("task id"));
        }
        Ok(Self(value))
    }

    /// Borrows the task identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for EvalTaskId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Self::new(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Immutable reference to one content-addressed evaluation task.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(deny_unknown_fields)]
pub struct EvalTaskRef {
    /// Logical task identifier.
    pub id: EvalTaskId,
    /// Canonical task digest.
    pub digest: ArtifactDigest,
}

impl EvalTaskRef {
    /// Constructs an immutable task reference.
    pub fn new(id: impl Into<String>, digest: ArtifactDigest) -> Result<Self, EvalIdentityError> {
        Ok(Self {
            id: EvalTaskId::new(id)?,
            digest,
        })
    }
}

/// Immutable selected agent variant.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(transparent)]
pub struct AgentVariantRef(String);

impl AgentVariantRef {
    /// Constructs a nonempty agent variant reference.
    pub fn new(value: impl Into<String>) -> Result<Self, EvalIdentityError> {
        nonempty(value, "agent variant").map(Self)
    }

    /// Borrows the agent variant reference.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Immutable provider/model selection.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(deny_unknown_fields)]
pub struct ModelIdentity {
    /// Provider identity.
    pub provider: String,
    /// Provider-local model identity.
    pub model: String,
}

impl ModelIdentity {
    /// Constructs a provider/model pair.
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
    ) -> Result<Self, EvalIdentityError> {
        Ok(Self {
            provider: nonempty(provider, "model provider")?,
            model: nonempty(model, "model")?,
        })
    }
}

/// Immutable policy snapshot identity.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(transparent)]
pub struct PolicyIdentity(pub ArtifactDigest);

impl PolicyIdentity {
    /// Constructs a policy identity from its canonical digest.
    pub fn new(digest: ArtifactDigest) -> Self {
        Self(digest)
    }

    /// Borrows the policy digest.
    pub fn digest(&self) -> &ArtifactDigest {
        &self.0
    }
}

/// Immutable runtime identity.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(transparent)]
pub struct RuntimeIdentity(String);

impl RuntimeIdentity {
    /// Constructs a nonempty runtime identity.
    pub fn new(value: impl Into<String>) -> Result<Self, EvalIdentityError> {
        nonempty(value, "runtime").map(Self)
    }

    /// Borrows the runtime identity.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

fn nonempty(value: impl Into<String>, field: &'static str) -> Result<String, EvalIdentityError> {
    let value = value.into();
    if value.trim().is_empty() {
        Err(EvalIdentityError::Empty(field))
    } else {
        Ok(value)
    }
}

/// Appends one length-framed `tag`/`value` field to identity digest material:
/// each part is prefixed by its little-endian `u64` byte length, so no
/// sequence of fields can be re-split into a different one.
pub fn append_identity_field(material: &mut Vec<u8>, tag: &str, value: &[u8]) {
    material.extend_from_slice(&(tag.len() as u64).to_le_bytes());
    material.extend_from_slice(tag.as_bytes());
    material.extend_from_slice(&(value.len() as u64).to_le_bytes());
    material.extend_from_slice(value);
}
