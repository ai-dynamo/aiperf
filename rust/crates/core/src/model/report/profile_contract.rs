// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The explicitly selected profile artifact contract.
//!
//! [`ProfileArtifactContract`] is the single closed set of profile artifact
//! contracts: [`ProfileArtifactContract::Native`]
//! (the default; the accepted native artifact shapes) and
//! [`ProfileArtifactContract::AgentX1_0_12`] (the AgentX harness 1.0.12
//! shapes, permanently bound to AgentX harness source
//! `e4bb2f835ffedbbe6b76252ea5c93caec68c5faf`). Configuration, records,
//! exporters, and protocol adapters import the type from here directly; no
//! crate re-exports it across a workspace boundary.
//!
//! Wire semantics (`cfg.artifacts.profile_contract`): an absent key resolves
//! to [`ProfileArtifactContract::Native`] and never serializes, so unselected
//! runs keep their prior wire bytes. An explicitly authored `native` stays
//! explicit in the serialized provenance. A selected `agentx-1.0.12` always
//! serializes; older strict engines reject the unknown field rather than
//! silently falling back to Native. An explicit `null` or any unknown
//! spelling is rejected on both the authoring and wire surfaces — the field
//! is optional-but-non-null, decoded through
//! [`deserialize_optional_profile_contract`].

use serde::{Deserialize, Serialize};

/// The closed set of profile artifact contracts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProfileArtifactContract {
    /// The native artifact contract (the default). Public spelling `native`.
    #[default]
    #[serde(rename = "native")]
    Native,
    /// The AgentX harness 1.0.12 artifact contract, permanently bound to
    /// AgentX harness source `e4bb2f835ffedbbe6b76252ea5c93caec68c5faf`.
    /// Public spelling `agentx-1.0.12`.
    #[serde(rename = "agentx-1.0.12")]
    AgentX1_0_12,
}

impl ProfileArtifactContract {
    /// The public authoring/wire spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::AgentX1_0_12 => "agentx-1.0.12",
        }
    }

    /// Whether the selection is the native default contract.
    pub const fn is_native(self) -> bool {
        matches!(self, Self::Native)
    }

    /// Whether the selection is the AgentX harness 1.0.12 contract.
    pub const fn is_agentx_1_0_12(self) -> bool {
        matches!(self, Self::AgentX1_0_12)
    }

    /// Parse one public spelling, rejecting every other token.
    pub fn parse(value: &str) -> Result<Self, ProfileArtifactContractError> {
        match value {
            "native" => Ok(Self::Native),
            "agentx-1.0.12" => Ok(Self::AgentX1_0_12),
            other => Err(ProfileArtifactContractError(other.to_owned())),
        }
    }
}

impl std::fmt::Display for ProfileArtifactContract {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A spelled profile artifact contract outside the closed set.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown profile artifact contract {0:?}; expected `native` or `agentx-1.0.12`")]
pub struct ProfileArtifactContractError(String);

/// Serde field deserializer for `Option<ProfileArtifactContract>` carriers
/// (`cfg.artifacts.profile_contract`, the runtime and distributed artifact
/// specs): the key may be absent (the field's `#[serde(default)]` resolves
/// `None`, i.e. the native default), but a PRESENT key must carry a contract
/// spelling — an explicit `null` is rejected, unlike the sibling optional
/// paths whose plain `Option` decode treats `null` as omission.
pub fn deserialize_optional_profile_contract<'de, D>(
    deserializer: D,
) -> Result<Option<ProfileArtifactContract>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    ProfileArtifactContract::deserialize(deserializer).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_spellings_round_trip() {
        for (contract, spelling) in [
            (ProfileArtifactContract::Native, "native"),
            (ProfileArtifactContract::AgentX1_0_12, "agentx-1.0.12"),
        ] {
            assert_eq!(contract.as_str(), spelling);
            assert_eq!(ProfileArtifactContract::parse(spelling), Ok(contract));
            assert_eq!(contract.to_string(), spelling);
            assert_eq!(
                serde_json::to_string(&contract).expect("serialize"),
                format!("\"{spelling}\"")
            );
            let decoded: ProfileArtifactContract =
                serde_json::from_str(&format!("\"{spelling}\"")).expect("decode");
            assert_eq!(decoded, contract);
        }
        assert!(ProfileArtifactContract::default().is_native());
        assert!(ProfileArtifactContract::AgentX1_0_12.is_agentx_1_0_12());
    }

    #[test]
    fn parse_rejects_unknown_spellings() {
        for bogus in ["Native", "agentx", "agentx-1.0.13", "", "1"] {
            assert!(ProfileArtifactContract::parse(bogus).is_err(), "{bogus:?}");
        }
    }

    /// The carrier-field contract: absence resolves through
    /// `#[serde(default)]`; a present `null`, unknown spelling, or non-string
    /// is rejected.
    #[test]
    fn optional_field_rejects_null_and_unknown() {
        #[derive(Deserialize)]
        struct Carrier {
            #[serde(default, deserialize_with = "deserialize_optional_profile_contract")]
            profile_contract: Option<ProfileArtifactContract>,
        }
        let absent: Carrier = serde_json::from_str("{}").expect("absent decodes");
        assert_eq!(absent.profile_contract, None);
        let native: Carrier =
            serde_json::from_str(r#"{"profile_contract":"native"}"#).expect("native decodes");
        assert_eq!(
            native.profile_contract,
            Some(ProfileArtifactContract::Native)
        );
        for bad in [
            r#"{"profile_contract":null}"#,
            r#"{"profile_contract":"bogus"}"#,
            r#"{"profile_contract":42}"#,
            r#"{"profile_contract":{}}"#,
        ] {
            assert!(
                serde_json::from_str::<Carrier>(bad).is_err(),
                "{bad} must be rejected"
            );
        }
    }
}
