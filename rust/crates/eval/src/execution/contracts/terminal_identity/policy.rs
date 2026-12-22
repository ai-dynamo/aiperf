// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Secret-free direct terminal policy projection, not import or execution authority.

use crate::execution::contracts::resolved_trial::append_field;
use crate::model::core::verification::VerificationAuthority;
use crate::model::core::{EvalTaskRef, ModelIdentity};
use crate::model::wire::budget::nonnegative_duration;
use crate::model::wire::image::ImageSourceKind;
use crate::model::wire::package::{
    AdapterId, AdapterRole, ExternalDriverFactoryId, NativeGraphProfile,
};
use crate::model::wire::policy::{DisclosedNetwork, VerifierEgress, VerifyMode};
use crate::model::wire::verifier::VerifierMode;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use serde::{Deserialize, Serialize};

/// Public selection without disclosing a private operator image selector.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TerminalImageSelection {
    /// Immutable package input provenance, not an observed image content pin.
    PackageSource {
        /// Package-authored source kind.
        source_kind: ImageSourceKind,
        /// Immutable source recipe or selector digest.
        source_digest: ArtifactDigest,
    },
    /// Original prepared-image entry identity; plain lower-case SHA-256, not BLAKE3.
    PreparedLedger {
        /// Existing image-ledger-entry-v2 domain identity for the complete Agent/verifier pair.
        entry_sha256: String,
    },
    /// Exact operator selector stays in private execution custody.
    OperatorOverride,
}

/// Working-directory selection before exact-image observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalWorkdirSelection {
    /// The unchanged package authored the directory.
    PackageAuthored,
    /// The directory is private and operator supplied.
    OperatorOverride,
    /// The later exact image must establish its default directory.
    ImageDefault,
    /// Exact verifier directory retained by the selected prepared-image ledger entry.
    PreparedLedger,
}

/// Effective input comparison scope; no private values or value hashes appear.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TerminalInputQualification {
    /// Retained authored identities completely represent the effective inputs.
    AuthoredInputsOnly,
    /// Cross-run effective-input comparison is not established.
    OpaqueRunScopedInputs {
        /// Fresh run namespace, independent of private inputs.
        namespace: ArtifactDigest,
    },
}

/// The only admitted capture/credential posture of the initial terminal route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalCaptureContract {
    /// Keyless model binding, no sidecar and honestly missing model capture.
    KeylessNoSidecarMissing,
}

/// Untrusted policy fields; validation establishes shape, never import correspondence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalPolicyFields {
    /// Projection version; only one is recognized.
    pub version: u32,
    /// Original imported source identity.
    pub source_digest: ArtifactDigest,
    /// Immutable normalized package identity.
    pub package_digest: ArtifactDigest,
    /// Content-addressed task.
    pub task: EvalTaskRef,
    /// Configured profile/model labels, not observed Driver model use.
    pub operator_model_label: ModelIdentity,
    /// Selected package execution profile.
    pub profile: NativeGraphProfile,
    /// Exact selected adapter.
    pub driver_adapter: AdapterId,
    /// Selected adapter responsibility.
    pub driver_role: AdapterRole,
    /// Closed registered factory selector.
    pub factory_selector: ExternalDriverFactoryId,
    /// Immutable selected executable source identity.
    pub executable_source_digest: ArtifactDigest,
    /// Operator-requested verification mode.
    pub requested_verify: VerifyMode,
    /// Operator-requested verifier egress.
    pub requested_verifier_egress: VerifierEgress,
    /// Authored verifier topology.
    pub verifier_mode: VerifierMode,
    /// Effective independent grading input class.
    pub verification_authority: VerificationAuthority,
    /// Effective Agent network.
    pub agent_network: DisclosedNetwork,
    /// Effective verifier network.
    pub verifier_network: DisclosedNetwork,
    /// Independent outer Agent allowance.
    pub outer_agent_seconds: f64,
    /// Driver allowance after authored capping.
    pub driver_seconds: f64,
    /// Independent verifier allowance.
    pub verifier_seconds: f64,
    /// Explicit scaled build override, preserving absence versus zero.
    pub environment_build_override_seconds: Option<f64>,
    /// Agent image selection request; never applies to an independent verifier.
    pub force_build: bool,
    /// Selected Agent image source, not observed image content.
    pub agent_image: TerminalImageSelection,
    /// Independently selected verifier image source.
    pub verifier_image: TerminalImageSelection,
    /// Agent workdir selection, not its private value.
    pub agent_workdir: TerminalWorkdirSelection,
    /// Verifier workdir selection, independent of Agent overrides.
    pub verifier_workdir: TerminalWorkdirSelection,
    /// Original raw-capture request, including absence.
    pub requested_raw_capture: Option<bool>,
    /// Admitted capture and credential posture.
    pub capture_contract: TerminalCaptureContract,
    /// Authored-only or fresh run-scoped effective inputs.
    pub effective_inputs: TerminalInputQualification,
}

/// Validated secret-free policy identity; not provider or preparation authority.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TerminalPolicyFields", into = "TerminalPolicyFields")]
pub struct TerminalPolicyV1(TerminalPolicyFields);

/// Content-free refusal of an unsupported or inconsistent policy projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid terminal policy identity")]
pub struct TerminalPolicyError;

impl From<TerminalPolicyV1> for TerminalPolicyFields {
    fn from(value: TerminalPolicyV1) -> Self {
        value.0
    }
}

impl TryFrom<TerminalPolicyFields> for TerminalPolicyV1 {
    type Error = TerminalPolicyError;
    fn try_from(fields: TerminalPolicyFields) -> Result<Self, Self::Error> {
        let invalid = || TerminalPolicyError;
        if fields.version != 1
            || fields.profile != NativeGraphProfile::ExternallyDriven
            || fields.driver_role != AdapterRole::Driver
            || fields.factory_selector.as_str()
                != crate::model::wire::external_driver::TERMINAL_V1_SELECTOR
            || fields.verifier_mode != VerifierMode::Separate
            || fields.verification_authority != VerificationAuthority::DeclaredArtifacts
            || fields.agent_network != DisclosedNetwork::Public
        {
            return Err(invalid());
        }
        ModelIdentity::new(
            fields.operator_model_label.provider.clone(),
            fields.operator_model_label.model.clone(),
        )
        .map_err(|_| invalid())?;
        let outer = nonnegative_duration(fields.outer_agent_seconds).map_err(|_| invalid())?;
        let driver = nonnegative_duration(fields.driver_seconds).map_err(|_| invalid())?;
        nonnegative_duration(fields.verifier_seconds).map_err(|_| invalid())?;
        if driver > outer || driver.is_zero() != outer.is_zero() {
            return Err(invalid());
        }
        if let Some(seconds) = fields.environment_build_override_seconds {
            nonnegative_duration(seconds).map_err(|_| invalid())?;
        }
        match (&fields.agent_image, &fields.verifier_image) {
            (
                TerminalImageSelection::PreparedLedger {
                    entry_sha256: agent,
                },
                TerminalImageSelection::PreparedLedger {
                    entry_sha256: verifier,
                },
            ) if agent == verifier
                && crate::model::wire::image::is_sha256_hex(agent)
                && fields.verifier_workdir == TerminalWorkdirSelection::PreparedLedger => {}
            (TerminalImageSelection::PreparedLedger { .. }, _)
            | (_, TerminalImageSelection::PreparedLedger { .. }) => return Err(invalid()),
            _ if fields.verifier_workdir == TerminalWorkdirSelection::PreparedLedger => {
                return Err(invalid());
            }
            _ => {}
        }
        if fields.agent_workdir == TerminalWorkdirSelection::PreparedLedger {
            return Err(invalid());
        }
        let has_override = matches!(fields.agent_image, TerminalImageSelection::OperatorOverride)
            || matches!(
                fields.verifier_image,
                TerminalImageSelection::OperatorOverride
            )
            || fields.agent_workdir == TerminalWorkdirSelection::OperatorOverride
            || fields.verifier_workdir == TerminalWorkdirSelection::OperatorOverride;
        if has_override
            && matches!(
                fields.effective_inputs,
                TerminalInputQualification::AuthoredInputsOnly
            )
        {
            return Err(invalid());
        }
        Ok(Self(fields))
    }
}

impl TerminalPolicyV1 {
    /// Borrows validated descriptive inputs; no mutable or execution handle is exposed.
    pub fn fields(&self) -> &TerminalPolicyFields {
        &self.0
    }
    /// Computes the versioned identity from fixed field order and explicit tokens.
    pub fn identity_digest(&self) -> ArtifactDigest {
        ArtifactDigest::from_bytes(&self.canonical_bytes())
    }
    fn canonical_bytes(&self) -> Vec<u8> {
        let fields = &self.0;
        let mut material = Vec::new();
        append_field(&mut material, "domain", b"aiperf-eval-terminal-policy-v1");
        append_field(&mut material, "version", &fields.version.to_le_bytes());
        append_field(
            &mut material,
            "source",
            fields.source_digest.as_str().as_bytes(),
        );
        append_field(
            &mut material,
            "package",
            fields.package_digest.as_str().as_bytes(),
        );
        append_field(&mut material, "task-id", fields.task.id.as_str().as_bytes());
        append_field(
            &mut material,
            "task-digest",
            fields.task.digest.as_str().as_bytes(),
        );
        append_field(
            &mut material,
            "operator-profile-id",
            fields.operator_model_label.provider.as_bytes(),
        );
        append_field(
            &mut material,
            "operator-model-label",
            fields.operator_model_label.model.as_bytes(),
        );
        append_field(&mut material, "profile", b"externally_driven");
        append_field(
            &mut material,
            "driver-adapter",
            fields.driver_adapter.as_str().as_bytes(),
        );
        append_field(&mut material, "driver-role", b"driver");
        append_field(
            &mut material,
            "factory-selector",
            fields.factory_selector.as_str().as_bytes(),
        );
        append_field(
            &mut material,
            "executable-source",
            fields.executable_source_digest.as_str().as_bytes(),
        );
        append_field(
            &mut material,
            "requested-verify",
            match fields.requested_verify {
                VerifyMode::Authored => b"authored",
                VerifyMode::Fresh => b"fresh",
                VerifyMode::InPlace => b"in_place",
            },
        );
        append_field(
            &mut material,
            "requested-verifier-egress",
            match fields.requested_verifier_egress {
                VerifierEgress::Authored => b"authored",
                VerifierEgress::None => b"none",
                VerifierEgress::OfflinePrewarmed => b"offline_prewarmed",
            },
        );
        append_field(&mut material, "verifier-mode", b"separate");
        append_field(
            &mut material,
            "verification-authority",
            b"declared_artifacts",
        );
        append_field(&mut material, "agent-network", b"public");
        append_field(
            &mut material,
            "verifier-network",
            match fields.verifier_network {
                DisclosedNetwork::Public => b"public",
                DisclosedNetwork::NoNetwork => b"no-network",
            },
        );
        append_field(
            &mut material,
            "outer-agent-seconds",
            &fields.outer_agent_seconds.to_bits().to_le_bytes(),
        );
        append_field(
            &mut material,
            "driver-seconds",
            &fields.driver_seconds.to_bits().to_le_bytes(),
        );
        append_field(
            &mut material,
            "verifier-seconds",
            &fields.verifier_seconds.to_bits().to_le_bytes(),
        );
        append_field(
            &mut material,
            "environment-build-override-present",
            &[u8::from(
                fields.environment_build_override_seconds.is_some(),
            )],
        );
        if let Some(seconds) = fields.environment_build_override_seconds {
            append_field(
                &mut material,
                "environment-build-override-seconds",
                &seconds.to_bits().to_le_bytes(),
            );
        }
        append_field(
            &mut material,
            "force-build",
            &[u8::from(fields.force_build)],
        );
        for (selection, kind, digest, image) in [
            (
                "agent-image-selection",
                "agent-image-source-kind",
                "agent-image-source-digest",
                &fields.agent_image,
            ),
            (
                "verifier-image-selection",
                "verifier-image-source-kind",
                "verifier-image-source-digest",
                &fields.verifier_image,
            ),
        ] {
            match image {
                TerminalImageSelection::PreparedLedger { entry_sha256 } => {
                    append_field(&mut material, selection, b"prepared_ledger");
                    append_field(&mut material, kind, b"image_ledger_entry_v2_sha256");
                    append_field(&mut material, digest, entry_sha256.as_bytes());
                }
                TerminalImageSelection::OperatorOverride => {
                    append_field(&mut material, selection, b"operator_override")
                }
                TerminalImageSelection::PackageSource {
                    source_kind,
                    source_digest,
                } => {
                    append_field(&mut material, selection, b"package_source");
                    append_field(
                        &mut material,
                        kind,
                        match source_kind {
                            ImageSourceKind::TaskDockerfile => b"task_dockerfile",
                            ImageSourceKind::Prebuilt => b"prebuilt",
                            ImageSourceKind::LegacyArtifact => b"legacy_artifact",
                        },
                    );
                    append_field(&mut material, digest, source_digest.as_str().as_bytes());
                }
            }
        }
        for (name, selection) in [
            ("agent-workdir-selection", fields.agent_workdir),
            ("verifier-workdir-selection", fields.verifier_workdir),
        ] {
            append_field(
                &mut material,
                name,
                match selection {
                    TerminalWorkdirSelection::PackageAuthored => b"package_authored",
                    TerminalWorkdirSelection::OperatorOverride => b"operator_override",
                    TerminalWorkdirSelection::ImageDefault => b"image_default",
                    TerminalWorkdirSelection::PreparedLedger => b"prepared_ledger",
                },
            );
        }
        append_field(
            &mut material,
            "requested-raw-capture-present",
            &[u8::from(fields.requested_raw_capture.is_some())],
        );
        if let Some(value) = fields.requested_raw_capture {
            append_field(&mut material, "requested-raw-capture", &[u8::from(value)]);
        }
        append_field(
            &mut material,
            "capture-contract",
            b"keyless_no_sidecar_missing",
        );
        match &fields.effective_inputs {
            TerminalInputQualification::AuthoredInputsOnly => append_field(
                &mut material,
                "effective-input-qualification",
                b"authored_inputs_only",
            ),
            TerminalInputQualification::OpaqueRunScopedInputs { namespace } => {
                append_field(
                    &mut material,
                    "effective-input-qualification",
                    b"opaque_run_scoped_inputs",
                );
                append_field(
                    &mut material,
                    "effective-input-namespace",
                    namespace.as_str().as_bytes(),
                );
            }
        }
        material
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy() -> TerminalPolicyFields {
        use crate::execution::contracts::external_driver::test_support;
        let (imported, scheduled) =
            test_support::terminal_fixture(test_support::TERMINAL_TASK, b"terminal-protocol");
        TerminalPolicyFields {
            version: 1,
            source_digest: imported.package.source_digest(),
            package_digest: imported.package.identity_digest(),
            task: imported.task.clone(),
            operator_model_label: scheduled.trial().model.clone(),
            profile: NativeGraphProfile::ExternallyDriven,
            driver_adapter: imported
                .package
                .native_graph()
                .unwrap()
                .driver_adapter()
                .unwrap()
                .id
                .clone(),
            driver_role: AdapterRole::Driver,
            factory_selector: imported
                .package
                .native_graph()
                .unwrap()
                .external_driver_factory_id()
                .unwrap()
                .clone(),
            executable_source_digest: ArtifactDigest::from_bytes(b"fixture-executable"),
            requested_verify: VerifyMode::Authored,
            requested_verifier_egress: VerifierEgress::Authored,
            verifier_mode: VerifierMode::Separate,
            verification_authority: VerificationAuthority::DeclaredArtifacts,
            agent_network: DisclosedNetwork::Public,
            verifier_network: DisclosedNetwork::Public,
            outer_agent_seconds: 30.0,
            driver_seconds: 30.0,
            verifier_seconds: 30.0,
            environment_build_override_seconds: None,
            force_build: false,
            agent_image: TerminalImageSelection::PackageSource {
                source_kind: ImageSourceKind::TaskDockerfile,
                source_digest: ArtifactDigest::from_bytes(b"fixture-agent-image"),
            },
            verifier_image: TerminalImageSelection::PackageSource {
                source_kind: ImageSourceKind::TaskDockerfile,
                source_digest: ArtifactDigest::from_bytes(b"fixture-verifier-image"),
            },
            agent_workdir: TerminalWorkdirSelection::ImageDefault,
            verifier_workdir: TerminalWorkdirSelection::ImageDefault,
            requested_raw_capture: None,
            capture_contract: TerminalCaptureContract::KeylessNoSidecarMissing,
            effective_inputs: TerminalInputQualification::AuthoredInputsOnly,
        }
    }
    #[test]
    fn terminal_policy_strict_original_bytes_and_zero_allowances() {
        let fields = policy();
        let original = TerminalPolicyV1::try_from(fields.clone()).unwrap();
        let bytes = serde_json::to_vec(&original).unwrap();
        assert_eq!(
            serde_json::from_slice::<TerminalPolicyV1>(&bytes).unwrap(),
            original
        );
        let duplicate = String::from_utf8(bytes)
            .unwrap()
            .replacen("{", "{\"version\":1,", 1);
        assert!(serde_json::from_str::<TerminalPolicyV1>(&duplicate).is_err());
        for (outer, driver, verifier, valid) in [
            (0.0, 0.0, 30.0, true),
            (30.0, 30.0, 0.0, true),
            (0.0, 0.0, 0.0, true),
            (30.0, 0.0, 30.0, false),
            (0.0, 30.0, 30.0, false),
            (30.0, 31.0, 30.0, false),
            (-0.0, 0.0, 30.0, false),
            (1e-15, 1e-15, 30.0, false),
        ] {
            let mut changed = fields.clone();
            changed.outer_agent_seconds = outer;
            changed.driver_seconds = driver;
            changed.verifier_seconds = verifier;
            assert_eq!(TerminalPolicyV1::try_from(changed).is_ok(), valid);
        }
        let value = serde_json::to_value(&original).unwrap();
        for (name, replacement) in [
            ("version", serde_json::json!(2)),
            ("unknown", serde_json::json!(true)),
            ("profile", serde_json::json!("native_graph")),
            ("driver_role", serde_json::json!("tool")),
            ("verifier_mode", serde_json::json!("shared")),
            (
                "verification_authority",
                serde_json::json!("live_environment"),
            ),
            ("agent_network", serde_json::json!("no-network")),
        ] {
            let mut invalid = value.clone();
            invalid[name] = replacement;
            assert!(
                serde_json::from_value::<TerminalPolicyV1>(invalid).is_err(),
                "{name}"
            );
        }
    }
    #[test]
    fn prepared_ledger_policy_requires_exact_sha256_pair_and_workdir_correspondence() {
        let mut fields = policy();
        fields.agent_image = TerminalImageSelection::PreparedLedger {
            entry_sha256: "a".repeat(64),
        };
        fields.verifier_image = fields.agent_image.clone();
        fields.verifier_workdir = TerminalWorkdirSelection::PreparedLedger;
        let original = TerminalPolicyV1::try_from(fields.clone()).unwrap();
        let bytes = serde_json::to_vec(&original).unwrap();
        assert_eq!(
            serde_json::from_slice::<TerminalPolicyV1>(&bytes).unwrap(),
            original
        );

        for bad in [
            "",
            "a",
            &"a".repeat(63),
            &"A".repeat(64),
            &"g".repeat(64),
            &format!("blake3:{}", "a".repeat(64)),
        ] {
            let mut changed = fields.clone();
            changed.agent_image = TerminalImageSelection::PreparedLedger {
                entry_sha256: bad.to_owned(),
            };
            changed.verifier_image = changed.agent_image.clone();
            assert!(TerminalPolicyV1::try_from(changed).is_err());
        }
        let mut changed = fields.clone();
        changed.verifier_image = TerminalImageSelection::PreparedLedger {
            entry_sha256: "b".repeat(64),
        };
        assert!(TerminalPolicyV1::try_from(changed.clone()).is_err());
        changed.agent_image = changed.verifier_image.clone();
        assert_ne!(
            TerminalPolicyV1::try_from(changed)
                .unwrap()
                .identity_digest(),
            original.identity_digest()
        );
        for agent in [true, false] {
            let mut changed = fields.clone();
            if agent {
                changed.agent_image = policy().agent_image;
            } else {
                changed.verifier_image = policy().verifier_image;
            }
            assert!(TerminalPolicyV1::try_from(changed).is_err());
        }
        let mut changed = fields.clone();
        changed.verifier_workdir = TerminalWorkdirSelection::ImageDefault;
        assert!(TerminalPolicyV1::try_from(changed).is_err());
        let mut changed = fields;
        changed.agent_workdir = TerminalWorkdirSelection::PreparedLedger;
        assert!(TerminalPolicyV1::try_from(changed).is_err());
    }

    #[test]
    fn terminal_policy_qualifies_overrides_and_binds_every_effective_selection() {
        let fields = policy();
        let original = TerminalPolicyV1::try_from(fields.clone()).unwrap();
        let mut changed = fields.clone();
        changed.agent_image = TerminalImageSelection::OperatorOverride;
        assert!(TerminalPolicyV1::try_from(changed.clone()).is_err());
        changed.effective_inputs = TerminalInputQualification::OpaqueRunScopedInputs {
            namespace: ArtifactDigest::from_bytes(b"run-a"),
        };
        let opaque = TerminalPolicyV1::try_from(changed.clone()).unwrap();
        assert_ne!(opaque.identity_digest(), original.identity_digest());
        changed.effective_inputs = TerminalInputQualification::OpaqueRunScopedInputs {
            namespace: ArtifactDigest::from_bytes(b"run-b"),
        };
        assert_ne!(
            TerminalPolicyV1::try_from(changed)
                .unwrap()
                .identity_digest(),
            opaque.identity_digest()
        );
        let mut variants = Vec::new();
        for raw in [Some(false), Some(true)] {
            let mut changed = fields.clone();
            changed.requested_raw_capture = raw;
            variants.push(changed);
        }
        let mut changed = fields.clone();
        changed.environment_build_override_seconds = Some(0.0);
        variants.push(changed);
        let mut changed = fields.clone();
        changed.force_build = true;
        variants.push(changed);
        let mut changed = fields.clone();
        changed.verifier_network = DisclosedNetwork::NoNetwork;
        variants.push(changed);
        let mut changed = fields.clone();
        changed.agent_workdir = TerminalWorkdirSelection::PackageAuthored;
        variants.push(changed);
        let mut changed = fields.clone();
        changed.verifier_workdir = TerminalWorkdirSelection::PackageAuthored;
        variants.push(changed);
        let mut changed = fields.clone();
        changed.driver_seconds = 20.0;
        variants.push(changed);
        let mut changed = fields.clone();
        changed.outer_agent_seconds = 40.0;
        variants.push(changed);
        let mut changed = fields.clone();
        changed.verifier_seconds = 40.0;
        variants.push(changed);
        let mut changed = fields.clone();
        changed.executable_source_digest = ArtifactDigest::from_bytes(b"different-executable");
        variants.push(changed);
        let mut changed = fields.clone();
        changed.source_digest = ArtifactDigest::from_bytes(b"different-source");
        variants.push(changed);
        let mut changed = fields.clone();
        changed.package_digest = ArtifactDigest::from_bytes(b"different-package");
        variants.push(changed);
        for changed in variants {
            assert_ne!(
                TerminalPolicyV1::try_from(changed)
                    .unwrap()
                    .identity_digest(),
                original.identity_digest()
            );
        }
    }
    #[test]
    fn terminal_policy_canonical_bytes_and_remaining_fields_are_stable() {
        let mut fields = policy();
        let zero = ArtifactDigest::parse(
            "blake3:0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();
        fields.source_digest = zero.clone();
        fields.package_digest = zero.clone();
        fields.executable_source_digest = zero.clone();
        fields.task = EvalTaskRef::new("fixture", zero.clone()).unwrap();
        fields.agent_image = TerminalImageSelection::PackageSource {
            source_kind: ImageSourceKind::TaskDockerfile,
            source_digest: zero.clone(),
        };
        fields.verifier_image = fields.agent_image.clone();
        let original = TerminalPolicyV1::try_from(fields.clone()).unwrap();
        assert_eq!(original.canonical_bytes(), b"6:domain=30:aiperf-eval-terminal-policy-v1\x1f7:version=4:\x01\x00\x00\x00\x1f6:source=71:blake3:0000000000000000000000000000000000000000000000000000000000000000\x1f7:package=71:blake3:0000000000000000000000000000000000000000000000000000000000000000\x1f7:task-id=7:fixture\x1f11:task-digest=71:blake3:0000000000000000000000000000000000000000000000000000000000000000\x1f19:operator-profile-id=13:compatibility\x1f20:operator-model-label=13:opaque-driver\x1f7:profile=17:externally_driven\x1f14:driver-adapter=14:driver-adapter\x1f11:driver-role=6:driver\x1f16:factory-selector=11:terminal_v1\x1f17:executable-source=71:blake3:0000000000000000000000000000000000000000000000000000000000000000\x1f16:requested-verify=8:authored\x1f25:requested-verifier-egress=8:authored\x1f13:verifier-mode=8:separate\x1f22:verification-authority=18:declared_artifacts\x1f13:agent-network=6:public\x1f16:verifier-network=6:public\x1f19:outer-agent-seconds=8:\x00\x00\x00\x00\x00\x00>@\x1f14:driver-seconds=8:\x00\x00\x00\x00\x00\x00>@\x1f16:verifier-seconds=8:\x00\x00\x00\x00\x00\x00>@\x1f34:environment-build-override-present=1:\x00\x1f11:force-build=1:\x00\x1f21:agent-image-selection=14:package_source\x1f23:agent-image-source-kind=15:task_dockerfile\x1f25:agent-image-source-digest=71:blake3:0000000000000000000000000000000000000000000000000000000000000000\x1f24:verifier-image-selection=14:package_source\x1f26:verifier-image-source-kind=15:task_dockerfile\x1f28:verifier-image-source-digest=71:blake3:0000000000000000000000000000000000000000000000000000000000000000\x1f23:agent-workdir-selection=13:image_default\x1f26:verifier-workdir-selection=13:image_default\x1f29:requested-raw-capture-present=1:\x00\x1f16:capture-contract=26:keyless_no_sidecar_missing\x1f29:effective-input-qualification=20:authored_inputs_only\x1f");
        let mut variants = Vec::new();
        let mut changed = fields.clone();
        changed.task.id = crate::model::core::EvalTaskId::new("other").unwrap();
        variants.push(changed);
        let mut changed = fields.clone();
        changed.task.digest = ArtifactDigest::from_bytes(b"other-task");
        variants.push(changed);
        let mut changed = fields.clone();
        changed.operator_model_label.provider = "other-profile".into();
        variants.push(changed);
        let mut changed = fields.clone();
        changed.operator_model_label.model = "other-model".into();
        variants.push(changed);
        let mut changed = fields.clone();
        changed.driver_adapter = serde_json::from_str("\"other-driver\"").unwrap();
        variants.push(changed);
        for mode in [VerifyMode::Fresh, VerifyMode::InPlace] {
            let mut changed = fields.clone();
            changed.requested_verify = mode;
            variants.push(changed);
        }
        for egress in [VerifierEgress::None, VerifierEgress::OfflinePrewarmed] {
            let mut changed = fields.clone();
            changed.requested_verifier_egress = egress;
            variants.push(changed);
        }
        for kind in [ImageSourceKind::Prebuilt, ImageSourceKind::LegacyArtifact] {
            let mut changed = fields.clone();
            changed.agent_image = TerminalImageSelection::PackageSource {
                source_kind: kind,
                source_digest: zero.clone(),
            };
            variants.push(changed);
            let mut changed = fields.clone();
            changed.verifier_image = TerminalImageSelection::PackageSource {
                source_kind: kind,
                source_digest: zero.clone(),
            };
            variants.push(changed);
        }
        for is_agent in [true, false] {
            let mut changed = fields.clone();
            let image = TerminalImageSelection::PackageSource {
                source_kind: ImageSourceKind::TaskDockerfile,
                source_digest: ArtifactDigest::from_bytes(b"other-image"),
            };
            if is_agent {
                changed.agent_image = image;
            } else {
                changed.verifier_image = image;
            }
            variants.push(changed);
        }
        for changed in variants {
            assert_ne!(
                TerminalPolicyV1::try_from(changed)
                    .unwrap()
                    .identity_digest(),
                original.identity_digest()
            );
        }
    }

    #[test]
    fn terminal_policy_refuses_a_foreign_factory_selector_with_the_content_free_error() {
        let mut fields = policy();
        fields.factory_selector =
            serde_json::from_str("\"terminal_v2\"").expect("charset-valid foreign selector");
        let error = TerminalPolicyV1::try_from(fields).unwrap_err();
        assert_eq!(error.to_string(), "invalid terminal policy identity");
    }
}
