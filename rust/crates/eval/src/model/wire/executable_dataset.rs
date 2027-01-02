// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Schema-dispatched executable dataset identities; V1 and V2 retain distinct digest domains.

use crate::model::wire::{
    dataset::{DatasetLockError, DatasetLockV2},
    import::HarborDatasetLockV1,
};

/// Accepted external executable-lock schemas, without conversion or re-digesting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutableDatasetLock {
    /// V1 full-release Git lock with its original selection semantics.
    V1(HarborDatasetLockV1),
    /// Source-neutral resolved membership with an exact acquired selection.
    V2(DatasetLockV2),
}

impl ExecutableDatasetLock {
    /// Strictly decodes the schema named by the bytes, never guessing another version.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, DatasetLockError> {
        #[derive(serde::Deserialize)]
        struct Tag {
            schema: String,
        }
        let tag: Tag = serde_json::from_slice(bytes)
            .map_err(|_| DatasetLockError::Invalid("executable lock JSON"))?;
        match tag.schema.as_str() {
            "harbor-dataset-lock-v1" => HarborDatasetLockV1::from_json_bytes(bytes)
                .map(Self::V1)
                .map_err(|_| DatasetLockError::Invalid("V1 executable lock")),
            "harbor-dataset-lock-v2" => DatasetLockV2::from_json_bytes(bytes).map(Self::V2),
            _ => Err(DatasetLockError::Invalid("executable lock schema")),
        }
    }

    /// Encodes using the owning schema's unchanged serializer and digest domain.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, DatasetLockError> {
        match self {
            Self::V1(lock) => lock
                .to_json_bytes()
                .map_err(|_| DatasetLockError::Invalid("V1 executable lock")),
            Self::V2(lock) => lock.to_json_bytes(),
        }
    }

    /// Exact executable content identity, opaque to suite scheduling and journals.
    pub fn digest_sha256(&self) -> &str {
        match self {
            Self::V1(lock) => lock.digest_sha256(),
            Self::V2(lock) => lock.digest_sha256(),
        }
    }

    /// Exact resolved dataset name.
    pub fn name(&self) -> &str {
        match self {
            Self::V1(lock) => lock.metadata().name(),
            Self::V2(lock) => lock.release().name(),
        }
    }

    /// Exact resolved version, never a mutable reference to resolve during replay.
    pub fn version(&self) -> &str {
        match self {
            Self::V1(lock) => lock.metadata().version(),
            Self::V2(lock) => lock.release().version(),
        }
    }

    /// Validates a persisted ordered selection and returns its original identity.
    /// V2 selection is embedded before acquisition and cannot be silently reselected.
    pub fn selection_identity_for(&self, names: &[String]) -> Result<String, DatasetLockError> {
        match self {
            Self::V1(lock) => lock
                .select(names, None)
                .map(|selection| selection.digest_sha256().to_owned())
                .map_err(|_| DatasetLockError::Invalid("V1 selected tasks")),
            Self::V2(lock) => {
                lock.to_json_bytes()?;
                if names
                    .iter()
                    .map(String::as_str)
                    .ne(lock.acquired().iter().map(|member| member.name.as_str()))
                {
                    return Err(DatasetLockError::Invalid(
                        "V2 selected tasks differ from acquired selection",
                    ));
                }
                Ok(lock.selection().digest_sha256().to_owned())
            }
        }
    }
}
