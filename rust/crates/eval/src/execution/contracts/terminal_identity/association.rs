// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Strict direct-terminal association data and descriptive identity reconstruction.

use super::{
    TerminalRuntimeV1,
    namespace::TerminalRunNonce,
    policy::{TerminalInputQualification, TerminalPolicyV1},
};
use crate::execution::contracts::resolved_trial::ResolvedTrial;
use crate::model::core::{TrialDefinition, TrialId};
use crate::model::wire::external_driver::ExternalDriverAllowance;
use crate::model::wire::task::runtime::TrialExecutionContext;
use crate::model::wire::task::runtime::TrialKeyExecution;
use crate::model::wire::trial::identity::{RepetitionKey, TrialKey};
use crate::source::import::ImportedTask;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use serde::{Deserialize, Serialize};

/// Untrusted strict association data; validation grants no preparation or rerun authority.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalAssociationV1 {
    /// Association schema version; only one is accepted.
    pub version: u32,
    /// Validated descriptive policy, never execution authority.
    pub policy: TerminalPolicyV1,
    /// Original selected runtime disclosure, not a qualification receipt.
    pub runtime: TerminalRuntimeV1,
    /// Complete unchanged trial input projection.
    pub trial: TrialDefinition,
    /// Canonical content digest of the original trial definition.
    pub trial_definition_digest: ArtifactDigest,
    /// Canonical direct singleton identity.
    pub resolved_digest: ArtifactDigest,
    /// Original protocol trial correlation.
    pub trial_id: TrialId,
    /// Independently issued nonsecret run entropy.
    pub nonce: TerminalRunNonce,
    /// Domain-separated namespace derived from the original nonce.
    pub namespace: ArtifactDigest,
    /// Original direct singleton storage coordinates.
    pub trial_key: TrialKey,
    /// Exact initial logical execution coordinates.
    pub execution: TrialExecutionContext,
    /// Canonical direct assignment identity.
    pub assignment_id: ArtifactDigest,
}

/// Content-free refusal of an inconsistent descriptive association.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid terminal run association")]
pub struct TerminalAssociationError;

/// Derives the direct singleton storage coordinates without narrowing raw authored names.
pub fn direct_trial_key(
    policy: &TerminalPolicyV1,
    task: &crate::model::core::EvalTaskRef,
) -> TrialKey {
    TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: policy.fields().operator_model_label.provider.clone(),
            task_id: crate::model::wire::task::identity::direct_execution_task_id(task),
            repetition_index: 0,
        },
        trial_index: 0,
    }
}

/// Checks import-independent terminal policy/runtime/trial correspondence.
/// This descriptive check grants no package, preparation or execution authority.
pub fn validate_terminal_trial_description(
    policy: &TerminalPolicyV1,
    runtime: &TerminalRuntimeV1,
    trial: &TrialDefinition,
) -> Result<(), TerminalAssociationError> {
    let invalid = || TerminalAssociationError;
    let fields = policy.fields();
    if fields.task != trial.task
        || fields.task.digest != fields.package_digest
        || !crate::model::wire::trial::identity::is_safe_path_segment(
            &fields.operator_model_label.provider,
        )
        || !runtime.mechanism().supports_agent_protocol
        || trial.agent.as_str() != fields.driver_adapter.as_str()
        || trial.model != fields.operator_model_label
        || trial.policy.digest() != &policy.identity_digest()
        || trial.runtime.as_str()
            != format!(
                "aiperf-eval-terminal-runtime-v1:{}",
                runtime.identity_digest().as_str()
            )
        || trial.budget.execution_seconds.to_bits() != fields.driver_seconds.to_bits()
        || trial.budget.verifier_seconds.to_bits() != fields.verifier_seconds.to_bits()
        || fields.outer_agent_seconds.to_bits() != fields.driver_seconds.to_bits()
    {
        return Err(invalid());
    }
    Ok(())
}

impl TerminalAssociationV1 {
    /// Projects a coherent direct descriptor without granting process or verifier authority.
    pub fn from_resolved(
        nonce: TerminalRunNonce,
        policy: TerminalPolicyV1,
        runtime: TerminalRuntimeV1,
        resolved: &ResolvedTrial,
    ) -> Result<Self, TerminalAssociationError> {
        let invalid = || TerminalAssociationError;
        if resolved.scheduled_specification().is_ok() {
            return Err(invalid());
        }
        let trial_key = direct_trial_key(&policy, &resolved.trial().task);
        let value = Self {
            version: 1,
            policy,
            runtime,
            trial: resolved.trial().clone(),
            trial_definition_digest: resolved.trial_definition_digest().clone(),
            resolved_digest: resolved.resolved_digest().clone(),
            trial_id: resolved.trial_id().clone(),
            namespace: nonce.namespace().digest().clone(),
            nonce,
            execution: trial_key.execution_identity(0),
            trial_key,
            assignment_id: resolved.assignment_id().digest().clone(),
        };
        if value.validate_for(resolved.imported())? != *resolved {
            return Err(invalid());
        }
        Ok(value)
    }

    /// Reconstructs identities from an independently retained original import.
    /// This returns descriptive data only: no sealed Driver, live state or permission to rerun.
    pub fn validate_for(
        &self,
        imported: &ImportedTask,
    ) -> Result<ResolvedTrial, TerminalAssociationError> {
        let invalid = || TerminalAssociationError;
        let fields = self.policy.fields();
        let namespace = self.nonce.namespace();
        let expected_key = direct_trial_key(&self.policy, &imported.task);
        if self.version != 1
            || !crate::model::wire::trial::identity::is_safe_path_segment(
                &expected_key.repetition.endpoint_profile_id,
            )
            || self.namespace != *namespace.digest()
            || self.trial_key != expected_key
            || self.execution != expected_key.execution_identity(0)
            || !self.execution.is_valid()
            || !self.runtime.mechanism().supports_agent_protocol
        {
            return Err(invalid());
        }
        if let TerminalInputQualification::OpaqueRunScopedInputs {
            namespace: qualification,
        } = &fields.effective_inputs
            && qualification != namespace.digest()
        {
            return Err(invalid());
        }
        validate_terminal_trial_description(&self.policy, &self.runtime, &self.trial)?;
        let native = imported.package.native_graph().ok_or_else(invalid)?;
        let adapter = native.driver_adapter().ok_or_else(invalid)?;
        let selector = native.external_driver_factory_id().ok_or_else(invalid)?;
        if fields.source_digest != imported.report.source_digest
            || fields.package_digest != imported.package.identity_digest()
            || fields.task != imported.task
            || fields.profile != native.profile()
            || fields.driver_adapter != adapter.id
            || fields.driver_role != adapter.role
            || &fields.factory_selector != selector
            || fields.executable_source_digest != *native.executable_source_digest()
        {
            return Err(invalid());
        }
        let allowance =
            crate::model::wire::budget::nonnegative_duration(fields.outer_agent_seconds)
                .map_err(|_| invalid())?;
        let resolved = ResolvedTrial::direct_external(
            imported.clone(),
            self.trial.clone(),
            namespace,
            ExternalDriverAllowance::ResolvedAgent { allowance },
        )
        .map_err(|_| invalid())?;
        if &self.trial_definition_digest != resolved.trial_definition_digest()
            || &self.resolved_digest != resolved.resolved_digest()
            || &self.assignment_id != resolved.assignment_id().digest()
            || &self.trial_id != resolved.trial_id()
        {
            return Err(invalid());
        }
        Ok(resolved)
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{
        terminal_association_fixture, terminal_policy_fields, terminal_runtime,
    };
    use super::*;

    fn association_for_profile(
        profile: &str,
    ) -> Result<TerminalAssociationV1, TerminalAssociationError> {
        let (imported, scheduled) =
            crate::execution::contracts::external_driver::test_support::terminal_fixture(
                crate::execution::contracts::external_driver::test_support::TERMINAL_TASK,
                b"terminal-protocol",
            );
        let mut fields = terminal_policy_fields();
        fields.operator_model_label.provider = profile.into();
        let policy = TerminalPolicyV1::try_from(fields).unwrap();
        let runtime = terminal_runtime();
        let mut trial = scheduled.trial().clone();
        trial.agent =
            crate::model::core::AgentVariantRef::new(policy.fields().driver_adapter.as_str())
                .unwrap();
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
        TerminalAssociationV1::from_resolved(nonce, policy, runtime, &resolved)
    }
    #[test]
    fn terminal_description_check_preserves_zero_and_rejects_uncoupled_trial_inputs() {
        for zero in [false, true] {
            let (_, association) = terminal_association_fixture(zero);
            validate_terminal_trial_description(
                &association.policy,
                &association.runtime,
                &association.trial,
            )
            .unwrap();
            for mutation in 0..7 {
                let mut trial = association.trial.clone();
                match mutation {
                    0 => trial.budget.execution_seconds = f64::NAN,
                    1 => trial.budget.verifier_seconds = f64::INFINITY,
                    2 => trial.model.model.push_str("-foreign"),
                    3 => {
                        trial.agent =
                            crate::model::core::AgentVariantRef::new("foreign-driver").unwrap()
                    }
                    4 => trial.task.digest = ArtifactDigest::from_bytes(b"foreign-package"),
                    5 => {
                        trial.policy = crate::model::core::PolicyIdentity::new(
                            ArtifactDigest::from_bytes(b"foreign-policy"),
                        )
                    }
                    6 => {
                        trial.runtime =
                            crate::model::core::RuntimeIdentity::new("foreign-runtime").unwrap()
                    }
                    _ => panic!("unexpected test case"),
                }
                assert!(
                    validate_terminal_trial_description(
                        &association.policy,
                        &association.runtime,
                        &trial
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn association_constructor_refuses_profiles_that_cannot_roundtrip_its_key() {
        assert!(association_for_profile("p:q").is_err());
        let admitted = association_for_profile("bf16").unwrap();
        let bytes = serde_json::to_vec(&admitted).unwrap();
        let decoded: TerminalAssociationV1 = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, admitted);
    }

    #[test]
    fn association_serializes_the_trial_definition_digest_without_an_old_key_alias() {
        let (_, association) = terminal_association_fixture(false);
        let mut wire = serde_json::to_value(&association).unwrap();
        assert_eq!(
            wire["trial_definition_digest"],
            serde_json::to_value(&association.trial_definition_digest).unwrap()
        );
        let object = wire.as_object_mut().unwrap();
        assert!(!object.contains_key("trial_digest"));
        let digest = object.remove("trial_definition_digest").unwrap();
        object.insert("trial_digest".to_owned(), digest);
        assert!(serde_json::from_value::<TerminalAssociationV1>(wire).is_err());
    }

    #[test]
    fn association_reconstructs_strict_original_identities_and_preserves_zero() {
        for zero in [false, true] {
            let (imported, original) = terminal_association_fixture(zero);
            let bytes = serde_json::to_vec(&original).unwrap();
            let decoded: TerminalAssociationV1 = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(decoded, original);
            let resolved = decoded.validate_for(&imported).unwrap();
            assert!(resolved.scheduled_specification().is_err());
            assert!(resolved.trial().budget.execution_seconds.is_sign_positive());
            assert_eq!(resolved.trial().budget.execution_seconds == 0.0, zero);
            let duplicate = String::from_utf8(bytes)
                .unwrap()
                .replacen("{", r#"{"version":1,"#, 1);
            assert!(serde_json::from_str::<TerminalAssociationV1>(&duplicate).is_err());
            let mut value = serde_json::to_value(&original).unwrap();
            value["unknown"] = true.into();
            assert!(serde_json::from_value::<TerminalAssociationV1>(value).is_err());
            for mutation in 0..12 {
                let mut changed = original.clone();
                match mutation {
                    0 => changed.version += 1,
                    1 => changed.nonce = TerminalRunNonce::from_bytes([18; 32]),
                    2 => changed.namespace = ArtifactDigest::from_bytes(b"foreign-namespace"),
                    3 => changed.trial_key.repetition.task_id = "safe-but-not-this-task".into(),
                    4 => changed.execution.generation = 1,
                    5 => changed.trial.seed += 1,
                    6 => {
                        changed.trial_definition_digest =
                            ArtifactDigest::from_bytes(b"foreign-trial")
                    }
                    7 => changed.resolved_digest = ArtifactDigest::from_bytes(b"foreign-resolved"),
                    8 => changed.assignment_id = ArtifactDigest::from_bytes(b"foreign-assignment"),
                    9 => changed.trial_key.trial_index = 1,
                    10 => changed.trial.budget.verifier_seconds += 1.0,
                    _ => changed.trial.budget.execution_seconds = -0.0,
                }
                assert!(
                    changed.validate_for(&imported).is_err(),
                    "mutation {mutation}"
                );
            }
        }
    }
}
