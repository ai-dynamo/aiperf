// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Complete descriptive original terminal outcomes; never live execution or grading capabilities.

use crate::model::core::verification::VerificationAuthority;
use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::artifact_transfer::ArtifactTransferIssue;
use crate::model::wire::external_agent::ExternalTerminalRecord;
use crate::model::wire::trial::clock::{TrialClock, TrialClockDomain};
use crate::model::wire::trial::record::VerifyRecord;
use serde::{Deserialize, Deserializer, Serialize};

#[cfg(test)]
mod tests;

/// Why original terminal result publication cannot establish its claimed shape.
#[derive(Debug, thiserror::Error)]
#[error("invalid original terminal result: {0}")]
pub struct TerminalResultError(&'static str);

/// Original command disposition, separate from process settlement and grading authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalCommandDisposition {
    /// The terminal command finished without the CLI's infrastructure/interruption
    /// exit. This means only "not operator-interrupted and not a verification
    /// failure"; verification and journal facts independently qualify the run.
    Completed,
    /// Original operator interruption. It excludes the trial as cancelled, but
    /// a settled `sandbox_lost`/`harness_fault` stop (or a persisted delegated
    /// child fault) keeps its own fault attribution on the derive path.
    Interrupted,
    /// The original terminal verification record carries a lifecycle failure,
    /// including a proven-clean admission refusal. This is not itself a report
    /// infrastructure classification or proof that the run is incomplete.
    InfrastructureFailed,
}
impl TerminalCommandDisposition {
    /// Projects one original post-cleanup cancellation snapshot and verification record.
    pub fn from_original(interrupted: bool, verification: &VerifyRecord) -> Self {
        if interrupted {
            Self::Interrupted
        } else if matches!(verification, VerifyRecord::Failed(_)) {
            Self::InfrastructureFailed
        } else {
            Self::Completed
        }
    }
}
impl<'de> Deserialize<'de> for TerminalCommandDisposition {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match String::deserialize(deserializer)?.as_str() {
            "completed" => Ok(Self::Completed),
            "interrupted" => Ok(Self::Interrupted),
            "infrastructure_failed" => Ok(Self::InfrastructureFailed),
            _ => Err(serde::de::Error::custom(
                "unknown terminal command disposition",
            )),
        }
    }
}

/// Versioned descriptive command fact, not a standalone completion token.
///
/// The enclosing artifact owns the projection: every writer derives it with
/// [`TerminalCommandDisposition::from_original`] from the live cancellation
/// flag and the verification record it publishes beside, and a
/// [`TerminalTrialRecord`] validates it against that record. A `Completed` in a
/// seed `trial.json` therefore means only "not operator-interrupted and not a
/// verification failure"; it does not assert successful cleanup or a closed
/// program journal. Readers must not equate `InfrastructureFailed` with a report
/// fault bucket or replace an authoritative journal verdict with this
/// projection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalCompletionRecord {
    #[serde(deserialize_with = "completion_schema")]
    schema: String,
    /// Original command disposition; no settlement, cleanup or capture authority is implied.
    pub disposition: TerminalCommandDisposition,
}
impl TerminalCompletionRecord {
    /// Records a descriptive original publication fact.
    pub fn new(disposition: TerminalCommandDisposition) -> Self {
        Self {
            schema: "aiperf.eval.terminal-completion/1".into(),
            disposition,
        }
    }
}
fn completion_schema<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let schema = String::deserialize(d)?;
    if schema != "aiperf.eval.terminal-completion/1" {
        return Err(serde::de::Error::custom(
            "unknown terminal completion schema",
        ));
    }
    Ok(schema)
}

/// Original wire labels, retaining fresh_verify versus authoring's fresh spelling.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalSandboxRecord {
    /// Original verification label.
    pub verify: String,
    /// Original requested verifier egress label.
    pub verifier_egress: String,
    /// Original selected verifier network label.
    pub verifier_network: String,
    /// Original enforced versus operator-asserted disclosure.
    pub egress_assertion: String,
    /// Original selected Agent network label.
    pub agent_network: String,
}
impl TerminalSandboxRecord {
    /// Projects the same policy labels as the original Harbor raw assembler.
    pub fn new(
        verify: crate::model::wire::policy::VerifyMode,
        egress: crate::model::wire::policy::VerifierEgress,
        networks: crate::model::wire::policy::TrialNetworks,
    ) -> Self {
        Self {
            verify: verify.label().into(),
            verifier_egress: egress.label().into(),
            verifier_network: networks.verifier.label().into(),
            egress_assertion: if egress
                == crate::model::wire::policy::VerifierEgress::OfflinePrewarmed
            {
                "operator_asserted_unverified"
            } else {
                "enforced"
            }
            .into(),
            agent_network: networks.agent.label().into(),
        }
    }
    fn validate(&self) -> bool {
        crate::model::wire::policy::VerifyMode::from_label(&self.verify).is_some()
            && crate::model::wire::policy::VerifierEgress::from_label(&self.verifier_egress)
                .is_some()
            && matches!(self.verifier_network.as_str(), "public" | "no-network")
            && matches!(self.agent_network.as_str(), "public" | "no-network")
            && self.egress_assertion
                == if crate::model::wire::policy::VerifierEgress::from_label(&self.verifier_egress)
                    == Some(crate::model::wire::policy::VerifierEgress::OfflinePrewarmed)
                {
                    "operator_asserted_unverified"
                } else {
                    "enforced"
                }
    }
}

/// Original patch descriptor; the reader must independently check retained patch bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalPatchRecord {
    /// Original fixed patch leaf.
    pub path: String,
    /// Original byte length, without a scoring cap.
    pub bytes: u64,
    /// Original SHA-256, not self-authenticating provenance.
    pub sha256: String,
}

/// Complete original raw terminal record, with no extensible or native-outcome field bag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalTrialRecord {
    /// Original admitted storage key, not an authored source name.
    pub task_id: String,
    /// Original logical repetition index.
    pub repetition_index: u32,
    /// Original trial coordinate.
    pub trial_index: u32,
    /// Native observations are explicitly unavailable on this route.
    pub stop: (),
    /// Native observations are explicitly unavailable on this route.
    pub counters: (),
    /// Native observations are explicitly unavailable on this route.
    pub ledger: (),
    /// Native observations are explicitly unavailable on this route.
    pub trajectory: (),
    /// An omitted clock stays unrecorded, never inferred.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "read_clock"
    )]
    pub clock: Option<TrialClock>,
    /// Accepted original terminal reporting facts, not live settlement authority.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub external_terminal: Option<ExternalTerminalRecord>,
    /// Original private transfer observations, not captured inputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifact_transfer: Vec<ArtifactTransferIssue>,
    /// Original requested/effective network disclosures.
    pub sandbox: TerminalSandboxRecord,
    /// Required nullable original agent image observation.
    #[serde(deserialize_with = "Option::deserialize")]
    pub image_id: Option<String>,
    /// Original independent verifier selection; not evidence it ran.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub selected_verifier_image_id: Option<String>,
    /// Original observed verifier image, distinct from selection.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub verifier_image_id: Option<String>,
    /// Original classification, never live grading capability.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "read_authority"
    )]
    pub verification_authority: Option<VerificationAuthority>,
    /// Independently optional original Git baseline observations.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub base_commit: Option<String>,
    /// Independently optional original Git baseline observations.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub base_tree: Option<String>,
    /// Original retained patch descriptor, if observed.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub patch: Option<TerminalPatchRecord>,
    /// Complete original verifier terminal, not a partial report projection.
    pub verification: VerifyRecord,
    /// Redundant original scalar; must equal the complete verification record's meaning.
    #[serde(deserialize_with = "Option::deserialize")]
    pub reward: Option<f64>,
    /// Original cleanup diagnostics, never inferred release/settlement proof.
    pub teardown_errors: Vec<String>,
    /// Original observed leak count, not a cleanup capability.
    pub leaked_environments: u64,
    /// Original expected capture identities; an omitted field stays absent.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub artifact_capture: Option<ArtifactCaptureSeal>,
    /// Fixed original external route label.
    pub agent_kind: String,
    /// Original missing model-capture label.
    pub capture: String,
    /// Original absent model-metrics label.
    pub model_metrics: String,
    /// Untrusted original diagnostic annotations, not collected payload authority.
    pub artifacts: Vec<TerminalArtifactRecord>,
    /// Actual original external elapsed time; no fabricated zero when absent.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub external_wall_time_ns: Option<u64>,
    /// Absence is unknown disposition, not success or permission to rerun.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub completion: Option<TerminalCompletionRecord>,
}
impl TerminalTrialRecord {
    /// Validates internal recorded meaning only; independent original correspondence is still required.
    pub fn validate(&self) -> Result<(), TerminalResultError> {
        if self.agent_kind != "external"
            || self.capture != "missing"
            || self.model_metrics != "absent"
            || !self.sandbox.validate()
        {
            return Err(TerminalResultError("terminal labels"));
        }
        if let Some(clock) = self.clock {
            clock
                .validate()
                .map_err(|_| TerminalResultError("clock anchor"))?;
        }
        if self.reward.is_some_and(|value| !value.is_finite())
            || self.reward != self.verification.reward()
        {
            return Err(TerminalResultError("verification reward"));
        }
        if let Some(completion) = &self.completion {
            let interrupted = completion.disposition == TerminalCommandDisposition::Interrupted;
            if completion.disposition
                != TerminalCommandDisposition::from_original(interrupted, &self.verification)
                || (interrupted && !matches!(self.verification, VerifyRecord::NotRun {}))
            {
                return Err(TerminalResultError("original command disposition"));
            }
        }
        if self
            .patch
            .as_ref()
            .is_some_and(|patch| patch.path != "patch.diff")
        {
            return Err(TerminalResultError("patch leaf"));
        }
        for (ordinal, artifact) in self.artifacts.iter().enumerate() {
            if !artifact.validate(ordinal) {
                return Err(TerminalResultError("artifact annotation"));
            }
        }
        Ok(())
    }
}
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}
fn read_authority<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<VerificationAuthority>, D::Error> {
    match String::deserialize(d)?.as_str() {
        "live_environment" => Ok(Some(VerificationAuthority::LiveEnvironment)),
        "declared_artifacts" => Ok(Some(VerificationAuthority::DeclaredArtifacts)),
        "frozen_patch" => Ok(Some(VerificationAuthority::FrozenPatch)),
        _ => Err(serde::de::Error::custom(
            "unknown original verification classification",
        )),
    }
}
fn read_clock<'de, D: Deserializer<'de>>(d: D) -> Result<Option<TrialClock>, D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct OriginalClock {
        domain: String,
        utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    }
    let clock = OriginalClock::deserialize(d)?;
    let domain = match clock.domain.as_str() {
        "real" => TrialClockDomain::Real,
        "virtual" => TrialClockDomain::Virtual,
        _ => return Err(serde::de::Error::custom("unknown original clock domain")),
    };
    Ok(Some(TrialClock {
        domain,
        utc_anchor: clock.utc_anchor,
    }))
}

/// Closed original annotation shapes; neither form grants artifact or grading authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TerminalArtifactRecord {
    /// Original six-field Harbor annotation plus private untrusted/inventory disclosures.
    Captured(TerminalCapturedArtifact),
    /// Unrecorded provenance, without invented service or collection kind.
    ProvenanceUnavailable(TerminalUnavailableArtifact),
}
/// Original declared-artifact annotation, not the permissive external Harbor manifest decoder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalCapturedArtifact {
    /// Original authored source label.
    pub source: String,
    /// Original relative diagnostic destination, not permission to extract there.
    pub destination: String,
    /// Original file/directory selection.
    #[serde(rename = "type")]
    pub kind: String,
    /// Original collection/persistence outcome.
    pub status: String,
    /// Required nullable explicit service provenance.
    #[serde(deserialize_with = "Option::deserialize")]
    pub service: Option<String>,
    /// Required nullable original exclusion provenance.
    #[serde(deserialize_with = "Option::deserialize")]
    pub exclude: Option<Vec<String>>,
    /// Explicitly unavailable host manifest side effect, if recorded.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub manifest: Option<String>,
    /// Original bounded side-effect cause, not inferred cleanup.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub manifest_cause: Option<String>,
    /// Fixed untrusted annotation.
    pub trust: String,
    /// Original ordinal's inventory label, only for a successful persistence.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub inventory: Option<String>,
}
/// Unavailable-provenance shape without fabricated normal fields.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalUnavailableArtifact {
    /// Original source label.
    pub source: String,
    /// Original collection/persistence outcome.
    pub status: String,
    /// Original diagnostic destination.
    pub destination: String,
    /// Explicitly unavailable original manifest provenance.
    pub manifest: String,
    /// Exact original missing-provenance cause.
    pub cause: String,
    /// Original optional side-effect observation.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub manifest_cause: Option<String>,
    /// Fixed untrusted annotation.
    pub trust: String,
    /// Original ordinal's inventory label, only for successful persistence.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub inventory: Option<String>,
}
impl TerminalArtifactRecord {
    fn validate(&self, ordinal: usize) -> bool {
        let (status, trust, inventory, cause) = match self {
            Self::Captured(entry) => {
                if !matches!(entry.kind.as_str(), "file" | "directory")
                    || entry
                        .manifest
                        .as_deref()
                        .is_some_and(|value| value != "unavailable")
                    || entry.manifest.is_some() != entry.manifest_cause.is_some()
                {
                    return false;
                }
                (
                    &entry.status,
                    &entry.trust,
                    &entry.inventory,
                    &entry.manifest_cause,
                )
            }
            Self::ProvenanceUnavailable(entry) => {
                if entry.manifest != "unavailable"
                    || !matches!(
                        entry.cause.as_str(),
                        "declaration_provenance_unavailable"
                            | "collection_kind_provenance_unavailable"
                    )
                {
                    return false;
                }
                (
                    &entry.status,
                    &entry.trust,
                    &entry.inventory,
                    &entry.manifest_cause,
                )
            }
        };
        matches!(status.as_str(), "ok" | "failed" | "empty" | "skipped")
            && trust == "untrusted"
            && cause
                .as_deref()
                .is_none_or(|value| matches!(value, "host_authority_boundary" | "write_failed"))
            && if status == "ok" {
                inventory.as_deref()
                    == Some(format!("artifact-inventory/{ordinal:06}.json").as_str())
            } else {
                inventory.is_none()
            }
    }
}
