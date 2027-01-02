// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Grading-input classification, separate from evidence completeness and trust.

use serde::{Deserialize, Serialize};

/// The inputs a verifier consumes. This classification alone does not prove
/// sealing, payload integrity, task identity or replay eligibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationAuthority {
    /// The exact retained agent environment, including its live state.
    LiveEnvironment,
    /// Ordered sealed artifacts restored into an independently pinned grader.
    DeclaredArtifacts,
    /// A frozen patch applied against its proven provisioned baseline.
    FrozenPatch,
}

impl VerificationAuthority {
    /// Stable wire label; absent evidence has no implied default.
    pub const fn label(self) -> &'static str {
        match self {
            Self::LiveEnvironment => "live_environment",
            Self::DeclaredArtifacts => "declared_artifacts",
            Self::FrozenPatch => "frozen_patch",
        }
    }

    /// Whether this input kind can support independent verification. Callers
    /// must separately validate its complete trusted seal and retained inputs.
    pub const fn is_replayable_kind(self) -> bool {
        !matches!(self, Self::LiveEnvironment)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_roundtrip_and_reject_unknown_or_implicit_authority() {
        for authority in [
            VerificationAuthority::LiveEnvironment,
            VerificationAuthority::DeclaredArtifacts,
            VerificationAuthority::FrozenPatch,
        ] {
            let value = serde_json::to_value(authority).unwrap();
            assert_eq!(value, serde_json::json!(authority.label()));
            assert_eq!(
                serde_json::from_value::<VerificationAuthority>(value).unwrap(),
                authority
            );
        }
        for invalid in ["null", "\"live\"", "\"fresh\"", "\"unknown\""] {
            assert!(serde_json::from_str::<VerificationAuthority>(invalid).is_err());
        }
    }

    #[test]
    fn only_retained_input_kinds_can_support_independent_replay() {
        assert!(!VerificationAuthority::LiveEnvironment.is_replayable_kind());
        assert!(VerificationAuthority::DeclaredArtifacts.is_replayable_kind());
        assert!(VerificationAuthority::FrozenPatch.is_replayable_kind());
    }
}
