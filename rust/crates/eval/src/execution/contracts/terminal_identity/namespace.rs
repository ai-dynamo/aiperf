// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Independent nonsecret direct-terminal nonce and domain-separated run namespace.

use crate::execution::contracts::resolved_trial::{EvalRunId, append_field};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use serde::{Deserialize, Serialize};

/// Exactly 32 independent OS-random bytes, encoded as a strict fixed-length byte array.
/// This is nonsecret namespace material, never a report hash key or a private-input fingerprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TerminalRunNonce([u8; 32]);

impl TerminalRunNonce {
    /// Retains caller-issued bytes; the issuer must obtain independent OS entropy.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
    /// Borrows the exact nonsecret bytes for durable association.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
    /// Derives the caller-owned direct run namespace without any private inputs.
    pub fn namespace(&self) -> EvalRunId {
        let mut material = Vec::new();
        append_field(
            &mut material,
            "domain",
            b"aiperf-eval-terminal-run-namespace-v1",
        );
        append_field(&mut material, "nonce", &self.0);
        EvalRunId::new(ArtifactDigest::from_bytes(&material))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn terminal_nonce_is_strict_fixed_length_and_domain_separated() {
        let nonce = TerminalRunNonce::from_bytes([0; 32]);
        let bytes = serde_json::to_vec(&nonce).unwrap();
        assert_eq!(
            serde_json::from_slice::<TerminalRunNonce>(&bytes).unwrap(),
            nonce
        );
        for invalid in [
            "[]",
            "[0]",
            "{}",
            "null",
            "\"00000000000000000000000000000000\"",
        ] {
            assert!(serde_json::from_str::<TerminalRunNonce>(invalid).is_err());
        }
        let mut invalid = vec![0; 32];
        invalid[0] = 256;
        assert!(serde_json::from_value::<TerminalRunNonce>(serde_json::json!(invalid)).is_err());
        assert!(
            serde_json::from_value::<TerminalRunNonce>(serde_json::json!(vec![0; 33])).is_err()
        );
        assert_ne!(
            nonce.namespace().digest(),
            &ArtifactDigest::from_bytes(nonce.as_bytes())
        );
        let mut expected =
            b"6:domain=37:aiperf-eval-terminal-run-namespace-v1\x1f5:nonce=32:".to_vec();
        expected.extend_from_slice(&[0; 32]);
        expected.push(0x1f);
        assert_eq!(
            nonce.namespace().digest(),
            &ArtifactDigest::from_bytes(&expected)
        );
        for index in 0..32 {
            let mut changed = [0; 32];
            changed[index] = 1;
            assert_ne!(
                TerminalRunNonce::from_bytes(changed).namespace(),
                nonce.namespace()
            );
        }
    }
}
