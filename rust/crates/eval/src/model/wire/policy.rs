// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared selected phase policies and requested verification qualifications.

use crate::model::wire::plan::NetworkPolicy;
use serde::{Deserialize, Serialize};

/// How a frozen trial is verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyMode {
    /// Follow the task's Harbor mode: shared live state or a separate verifier
    /// receiving only declared artifacts.
    #[default]
    Authored,
    /// A new container from the same image whose staged work tree must
    /// reproduce the baseline tree; the frozen patch is applied with the
    /// fallback ladder (`git apply --index`, then `--3way`, `--reject`, then
    /// `patch --batch --fuzz=5 -p1` + `git add -A`, each later rung
    /// restarting from the baseline tree). Fidelity label `fresh_verify`:
    /// the patch-only, agent-state-independent grade — comparability-grade
    /// against this program's pinned-Harbor-Verifier fresh-container
    /// comparison arm (the B2/cross-grade adapter, labelled
    /// `not_harbor_provider`), never Harbor parity: Harbor's default verifier
    /// runs shared, inside the agent's container (the `InPlace` topology).
    /// The pinned-corpus proof is recorded in the agent-workload
    /// spec.
    Fresh,
    /// The verifier runs in the agent's own container after the freeze —
    /// Harbor's default topology, so stock Harbor shares the exposure.
    /// Fidelity label `in_place`: agent-state-exposed, opt-in, not
    /// comparability-grade against the comparison arm.
    InPlace,
}

impl VerifyMode {
    /// The fidelity label recorded with every trial.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Authored => "authored",
            Self::Fresh => "fresh_verify",
            Self::InPlace => "in_place",
        }
    }

    /// The mode a recorded fidelity label names; any other string (including
    /// the configuration spelling `fresh`) is not a label this producer
    /// writes.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "authored" => Some(Self::Authored),
            "fresh_verify" => Some(Self::Fresh),
            "in_place" => Some(Self::InPlace),
            _ => None,
        }
    }
}

/// Serde `with` codec recording [`VerifyMode`] under its fidelity label
/// (`fresh_verify`, never the configuration spelling `fresh`).
pub mod verify_mode_label {
    use serde::{Deserialize as _, Deserializer, Serializer};

    use super::VerifyMode;

    /// Writes the mode's fidelity label.
    pub fn serialize<S: Serializer>(mode: &VerifyMode, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(mode.label())
    }

    /// Reads a recorded fidelity label; any other string fails closed.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<VerifyMode, D::Error> {
        let label = String::deserialize(deserializer)?;
        VerifyMode::from_label(&label).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown verify fidelity label: {label}"))
        })
    }
}

/// The verifier's network mode (egress).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifierEgress {
    /// The task's authored verifier-phase policy, exactly as Harbor runs it:
    /// `public` (Harbor's default) reaches PyPI and the test-time internet
    /// directly, with no proxy and no trust-store override; `no-network`
    /// runs with no network.
    #[default]
    Authored,
    /// No network whatever the task authors: a verifier that needs the
    /// network fails closed.
    None,
    /// No network, with the operator asserting the image already holds every
    /// verifier dependency. The assertion is a label: this release does not
    /// prove prewarming (`aiperf eval images` records an image's uv version,
    /// not its prewarmed dependencies).
    OfflinePrewarmed,
}

impl VerifierEgress {
    /// The egress label recorded with every trial.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Authored => "authored",
            Self::None => "none",
            Self::OfflinePrewarmed => "offline_prewarmed",
        }
    }

    /// The egress a recorded label names; any other string is not a label
    /// this producer writes.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "authored" => Some(Self::Authored),
            "none" => Some(Self::None),
            "offline_prewarmed" => Some(Self::OfflinePrewarmed),
            _ => None,
        }
    }
}

/// Serde `with` codec recording [`VerifierEgress`] under its egress label.
pub mod verifier_egress_label {
    use serde::{Deserialize as _, Deserializer, Serializer};

    use super::VerifierEgress;

    /// Writes the egress's label.
    pub fn serialize<S: Serializer>(
        egress: &VerifierEgress,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(egress.label())
    }

    /// Reads a recorded egress label; any other string fails closed.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<VerifierEgress, D::Error> {
        let label = String::deserialize(deserializer)?;
        VerifierEgress::from_label(&label).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown verifier egress label: {label}"))
        })
    }
}

/// One trial phase's container network: the two Harbor policies `eval run`
/// runs exactly. `allowlist` has no representation, so it can never reach a
/// container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseNetwork {
    /// Harbor's default `public` policy: a routable bridge with no proxy,
    /// trust-store override or extra hardening.
    Public,
    /// Harbor's `no-network` policy: `--network none`.
    NoNetwork,
}

impl PhaseNetwork {
    /// The policy's Harbor name, recorded in plan and trial labels.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::NoNetwork => "no-network",
        }
    }

    /// The phase network of a resolved policy; `None` for an allowlist.
    pub fn from_policy(policy: &NetworkPolicy) -> Option<Self> {
        if policy.is_public() {
            Some(Self::Public)
        } else if policy.is_no_network() {
            Some(Self::NoNetwork)
        } else {
            None
        }
    }
}

/// One trial's container networks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrialNetworks {
    /// The agent container's network: the task's agent-phase policy.
    pub agent: PhaseNetwork,
    /// The verifier's network: the task's verifier-phase policy, or no
    /// network when the operator narrows it.
    pub verifier: PhaseNetwork,
}

/// A recorded phase network, restricted to the two executable policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisclosedNetwork {
    /// Routable task-authored network.
    #[serde(rename = "public")]
    Public,
    /// No container network.
    #[serde(rename = "no-network")]
    NoNetwork,
}

impl From<PhaseNetwork> for DisclosedNetwork {
    fn from(network: PhaseNetwork) -> Self {
        match network {
            PhaseNetwork::Public => Self::Public,
            PhaseNetwork::NoNetwork => Self::NoNetwork,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record holding the postures through the label codec, mirroring the
    /// durable eligibility key's fields.
    #[derive(Serialize, Deserialize)]
    struct Labelled {
        #[serde(with = "verify_mode_label")]
        verify: VerifyMode,
        #[serde(with = "verifier_egress_label")]
        verifier_egress: VerifierEgress,
    }

    #[test]
    fn fidelity_labels_round_trip_and_serialize_as_label_bytes() {
        for (verify, verify_label) in [
            (VerifyMode::Authored, "authored"),
            (VerifyMode::Fresh, "fresh_verify"),
            (VerifyMode::InPlace, "in_place"),
        ] {
            assert_eq!(verify.label(), verify_label);
            assert_eq!(VerifyMode::from_label(verify_label), Some(verify));
            for (egress, egress_label) in [
                (VerifierEgress::Authored, "authored"),
                (VerifierEgress::None, "none"),
                (VerifierEgress::OfflinePrewarmed, "offline_prewarmed"),
            ] {
                assert_eq!(egress.label(), egress_label);
                assert_eq!(VerifierEgress::from_label(egress_label), Some(egress));
                let record = Labelled {
                    verify,
                    verifier_egress: egress,
                };
                let bytes = serde_json::to_vec(&record).unwrap();
                assert_eq!(
                    bytes,
                    format!(
                        "{{\"verify\":\"{verify_label}\",\"verifier_egress\":\"{egress_label}\"}}"
                    )
                    .into_bytes()
                );
                let decoded: Labelled = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(decoded.verify, verify);
                assert_eq!(decoded.verifier_egress, egress);
            }
        }
    }

    #[test]
    fn label_codec_refuses_the_configuration_spelling_and_unknown_strings() {
        for spelling in ["fresh", "Fresh", "", "verified", "unrecorded"] {
            let bytes = format!("{{\"verify\":\"{spelling}\",\"verifier_egress\":\"none\"}}");
            assert!(
                serde_json::from_str::<Labelled>(&bytes).is_err(),
                "{spelling}"
            );
        }
        for spelling in ["offline", "None", "", "prewarmed", "unknown"] {
            let bytes = format!("{{\"verify\":\"authored\",\"verifier_egress\":\"{spelling}\"}}");
            assert!(
                serde_json::from_str::<Labelled>(&bytes).is_err(),
                "{spelling}"
            );
        }
    }
}
