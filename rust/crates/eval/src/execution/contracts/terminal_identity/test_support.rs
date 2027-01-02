// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Canonical test-only terminal identity fixtures shared by contract and artifact consumers.

use super::{
    TerminalRuntimeV1, association::TerminalAssociationV1, namespace::TerminalRunNonce, policy::*,
};
use crate::model::wire::external_driver::ExternalDriverAllowance;
use crate::model::wire::image::ImageSourceKind;

use crate::execution::contracts::resolved_trial::ResolvedTrial;
use crate::model::core::verification::VerificationAuthority;
use crate::model::wire::budget::{BudgetPolicy, BudgetSource, ResolvedBudgets};
use crate::model::wire::package::{AdapterRole, NativeGraphProfile};
use crate::model::wire::policy::{DisclosedNetwork, VerifierEgress, VerifyMode};
use crate::model::wire::task::runtime::{TaskMechanismBackend, TaskMechanismFacts};
use crate::model::wire::verifier::VerifierMode;
use crate::source::import::ImportedTask;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

/// Test-only terminal_policy_fields; grants no provider or process authority.
pub fn terminal_policy_fields() -> TerminalPolicyFields {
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
        executable_source_digest: imported
            .package
            .native_graph()
            .unwrap()
            .executable_source_digest()
            .clone(),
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

/// Test-only terminal_runtime; grants no provider or process authority.
pub fn terminal_runtime() -> TerminalRuntimeV1 {
    let current = ResolvedBudgets {
        policy: BudgetPolicy::CurrentV1,
        admission_wait_seconds: None,
        agent_provision_seconds: None,
        verifier_provision_seconds: None,
        sources: [BudgetSource::CurrentPolicy; 3],
    };
    TerminalRuntimeV1::new(
        TaskMechanismFacts {
            backend: TaskMechanismBackend::Scripted,
            helper_protocol_version: crate::model::wire::task::protocol::VERSION,
            supports_agent_protocol: true,
            startup: None,
        },
        current,
        "fixture-version".into(),
    )
    .unwrap()
}

/// Test-only terminal_association_fixture; grants no provider or process authority.
pub fn terminal_association_fixture(zero: bool) -> (ImportedTask, TerminalAssociationV1) {
    let (imported, scheduled) =
        crate::execution::contracts::external_driver::test_support::terminal_fixture(
            crate::execution::contracts::external_driver::test_support::TERMINAL_TASK,
            b"terminal-protocol",
        );
    let mut fields = terminal_policy_fields();
    if zero {
        fields.outer_agent_seconds = 0.0;
        fields.driver_seconds = 0.0;
        fields.verifier_seconds = 0.0;
    }
    let policy = TerminalPolicyV1::try_from(fields).unwrap();
    let runtime = terminal_runtime();
    let mut trial = scheduled.trial().clone();
    trial.agent =
        crate::model::core::AgentVariantRef::new(policy.fields().driver_adapter.as_str()).unwrap();
    trial.model = policy.fields().operator_model_label.clone();
    trial.environment = ArtifactDigest::parse(imported.package.environment()).unwrap();
    trial.verifier = ArtifactDigest::parse(imported.package.verifier()).unwrap();
    trial.policy = crate::model::core::PolicyIdentity::new(policy.identity_digest());
    trial.runtime = crate::model::core::RuntimeIdentity::new(format!(
        "aiperf-eval-terminal-runtime-v1:{}",
        runtime.identity_digest().as_str()
    ))
    .unwrap();
    trial.budget.execution_seconds = policy.fields().driver_seconds;
    trial.budget.verifier_seconds = policy.fields().verifier_seconds;
    let nonce = TerminalRunNonce::from_bytes([17; 32]);
    let resolved = ResolvedTrial::direct_external(
        imported.clone(),
        trial,
        nonce.namespace(),
        ExternalDriverAllowance::ResolvedAgent {
            allowance: crate::model::wire::budget::nonnegative_duration(
                policy.fields().outer_agent_seconds,
            )
            .unwrap(),
        },
    )
    .unwrap();
    (
        imported,
        TerminalAssociationV1::from_resolved(nonce, policy, runtime, &resolved).unwrap(),
    )
}
