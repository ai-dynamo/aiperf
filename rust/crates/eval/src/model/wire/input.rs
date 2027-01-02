// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable platform-independent eval inputs, without deployment or client ownership.

use serde::{Deserialize, Serialize};

use crate::model::wire::image::{is_sha256_digest, is_sha256_hex, validate_repository};

/// Invalid input identity or extraction bounds; never includes supplied values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvalInputError;

impl std::fmt::Display for EvalInputError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("invalid immutable eval input identity or extraction bounds")
    }
}

impl std::error::Error for EvalInputError {}

/// Explicit immutable OCI input bundle, with extraction bounds fixed before download.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvalInput {
    /// Registry host/repository, without a mutable tag or credentials.
    pub repository: String,
    /// Platform-independent artifact manifest digest, including sha256 prefix.
    pub manifest_digest: String,
    /// Bare SHA-256 of the exact bounded input-manifest bytes.
    pub input_manifest_sha256: String,
    /// Maximum downloaded compressed layer bytes.
    pub max_compressed_bytes: u64,
    /// Maximum expanded input bytes.
    pub max_expanded_bytes: u64,
    /// Maximum archive entries.
    pub max_entries: u32,
}

impl EvalInput {
    /// Checks immutable registry identity and explicit positive extraction ceilings.
    pub fn validate(&self) -> Result<(), EvalInputError> {
        validate_repository(&self.repository).map_err(|_| EvalInputError)?;
        if !is_sha256_digest(&self.manifest_digest)
            || !is_sha256_hex(&self.input_manifest_sha256)
            || self.max_compressed_bytes == 0
            || self.max_expanded_bytes == 0
            || self.max_compressed_bytes > i64::MAX as u64
            || self.max_expanded_bytes > i64::MAX as u64
            || self.max_entries == 0
        {
            return Err(EvalInputError);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> EvalInput {
        EvalInput {
            repository: "registry.example/eval/input".into(),
            manifest_digest: format!("sha256:{}", "a".repeat(64)),
            input_manifest_sha256: "b".repeat(64),
            max_compressed_bytes: 1024,
            max_expanded_bytes: 4096,
            max_entries: 100,
        }
    }

    #[test]
    fn immutable_input_reference_is_strict_and_keeps_its_wire_shape() {
        let input = fixture();
        input.validate().unwrap();
        let mut value = serde_json::to_value(&input).unwrap();
        assert_eq!(value["maxExpandedBytes"], 4096);
        assert_eq!(
            serde_json::from_value::<EvalInput>(value.clone()).unwrap(),
            input
        );
        value["token"] = "not-a-credential".into();
        assert!(serde_json::from_value::<EvalInput>(value).is_err());
    }

    #[test]
    fn input_identity_and_limits_are_content_free_refusals() {
        let mut input = fixture();
        input.repository = "registry.example/eval/input:mutable".into();
        assert!(input.validate().is_err());
        let mut input = fixture();
        input.manifest_digest = "secret-value".into();
        let error = input.validate().unwrap_err().to_string();
        assert!(!error.contains("secret-value"));
        for input in [
            EvalInput {
                max_compressed_bytes: 0,
                ..fixture()
            },
            EvalInput {
                max_expanded_bytes: u64::MAX,
                ..fixture()
            },
            EvalInput {
                max_entries: 0,
                ..fixture()
            },
        ] {
            assert!(input.validate().is_err());
        }
    }
}
