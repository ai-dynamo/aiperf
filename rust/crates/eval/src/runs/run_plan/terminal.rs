// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict direct-terminal plans, without native AgentSpec or container-only runtime inference.

use super::{random_32, write_create_new};
use crate::execution::contracts::terminal_identity::association::{
    direct_trial_key, validate_terminal_trial_description,
};
use crate::execution::contracts::terminal_identity::{TerminalRuntimeV1, policy::TerminalPolicyV1};
use crate::model::core::TrialDefinition;
use crate::model::wire::trial::identity::TrialKey;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_core::digest::lower_hex;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Artifact schema, separate from the original configuration schema.
pub const TERMINAL_PLAN_SCHEMA: &str = "aiperf.eval.direct-terminal-plan/1";

/// Retained source labels, never execution path components or source acquisition authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalPlanSource {
    /// Original logical member name, separate from execution storage coordinates.
    pub name: String,
    /// Actual ordinal in the retained lock.
    pub ordinal: u32,
    /// Dataset release name, empty for a standalone package.
    pub dataset_name: String,
    /// Exact retained lock SHA-256, empty for a standalone package.
    pub lock_sha256: String,
    /// Exact retained selection SHA-256, empty for a standalone package.
    pub selection_sha256: String,
    /// Original member Harbor identity, empty for a standalone package.
    pub harbor_sha256: String,
    /// Original acquired source identity.
    pub source_digest: ArtifactDigest,
    /// Normalized imported package identity.
    pub normalized_package_digest: ArtifactDigest,
}

/// Closed external Agent label; no native program is implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalPlanAgent {
    /// Package-owned external Driver.
    External,
}
/// Closed model-capture observation; protocol completion is not model capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalPlanCapture {
    /// No model capture was established.
    Missing,
}
/// Closed model measurement posture; opaque Agent counters are not invented.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalPlanMetrics {
    /// No opaque-Agent model measurements were established.
    Absent,
}

/// Untrusted strict artifact fields; descriptive validation never grants launch authority.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalPlanFields {
    /// Versioned artifact schema, not authoring syntax.
    pub schema: String,
    /// Original authoring schema retained independently of this artifact version.
    pub configuration_schema: String,
    /// Original acquired labels and source identities.
    pub source: TerminalPlanSource,
    /// Operator-selected visibility; source labels remain separate from storage keys.
    pub is_public: bool,
    /// Original descriptive trial_key; never execution authority.
    pub trial_key: TrialKey,
    /// Original descriptive policy; never execution authority.
    pub policy: TerminalPolicyV1,
    /// Original descriptive runtime; never execution authority.
    pub runtime: TerminalRuntimeV1,
    /// Original descriptive trial; never execution authority.
    pub trial: TrialDefinition,
    /// External Agent, never native ToolLoop.
    pub agent_kind: TerminalPlanAgent,
    /// Honestly missing model capture.
    pub capture: TerminalPlanCapture,
    /// Honestly absent opaque-Agent model metrics.
    pub model_metrics: TerminalPlanMetrics,
    /// Independent private reporting entropy, not a terminal run nonce.
    pub report_hash_key: String,
    /// Independently required original input archive; absence remains unrecorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_archive: Option<crate::runs::run_plan::terminal_inputs::TerminalInputIdentity>,
}

/// Checked descriptive terminal plan; package/preparation correspondence remains with product composition.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TerminalPlanFields", into = "TerminalPlanFields")]
pub struct TerminalPlanV1(TerminalPlanFields);

/// Content-free terminal plan refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid terminal plan")]
pub struct TerminalPlanError;

impl From<TerminalPlanV1> for TerminalPlanFields {
    fn from(value: TerminalPlanV1) -> Self {
        value.0
    }
}
impl TryFrom<TerminalPlanFields> for TerminalPlanV1 {
    type Error = TerminalPlanError;
    fn try_from(fields: TerminalPlanFields) -> Result<Self, Self::Error> {
        let invalid = || TerminalPlanError;
        if fields.schema != TERMINAL_PLAN_SCHEMA
            || !matches!(
                fields.configuration_schema.as_str(),
                crate::capture::run_config::EVAL_SCHEMA_ID
                    | crate::capture::run_config::EVAL_SCHEMA_V2_ID
            )
            || fields.source.source_digest != fields.policy.fields().source_digest
            || fields.source.normalized_package_digest != fields.policy.fields().package_digest
            || fields.trial_key != direct_trial_key(&fields.policy, &fields.trial.task)
            || fields.report_hash_key.len() != 64
            || !fields
                .report_hash_key
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(invalid());
        }
        for value in [
            &fields.source.lock_sha256,
            &fields.source.selection_sha256,
            &fields.source.harbor_sha256,
        ] {
            if !value.is_empty()
                && (value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()))
            {
                return Err(invalid());
            }
        }
        validate_terminal_trial_description(&fields.policy, &fields.runtime, &fields.trial)
            .map_err(|_| invalid())?;
        Ok(Self(fields))
    }
}
impl TerminalPlanV1 {
    /// Validates original bytes directly, preserving duplicate-field detection.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, TerminalPlanError> {
        serde_json::from_slice(bytes).map_err(|_| TerminalPlanError)
    }
    /// Immutable validated artifact projection; never live execution state.
    pub fn fields(&self) -> &TerminalPlanFields {
        &self.0
    }
}

/// Original descriptive inputs before private report-key issuance and publication.
pub struct TerminalPlanInputs {
    /// Original authoring schema.
    pub configuration_schema: String,
    /// Retained source projection, not an execution path.
    pub source: TerminalPlanSource,
    /// Operator-selected source visibility.
    pub is_public: bool,
    /// Original validated policy.
    pub policy: TerminalPolicyV1,
    /// Actual selected runtime facts, including Scripted without inventing Docker.
    pub runtime: TerminalRuntimeV1,
    /// Original complete direct trial.
    pub trial: TrialDefinition,
    /// Original byte identities required before execution, if this entrance retains an archive.
    pub input_archive: Option<crate::runs::run_plan::terminal_inputs::TerminalInputIdentity>,
}

/// Creates one typed terminal plan with separate report entropy and original create-new/no-follow storage.
/// Publication does not acquire ownership, establish the protected association or qualify a provider.
pub fn write_terminal_plan(
    run_dir: &Path,
    inputs: TerminalPlanInputs,
) -> anyhow::Result<TerminalPlanV1> {
    let key = random_32("the OS RNG could not mint the report hash key")?;

    let plan = TerminalPlanV1::try_from(TerminalPlanFields {
        schema: TERMINAL_PLAN_SCHEMA.into(),
        configuration_schema: inputs.configuration_schema,
        source: inputs.source,
        is_public: inputs.is_public,
        trial_key: direct_trial_key(&inputs.policy, &inputs.trial.task),
        policy: inputs.policy,
        runtime: inputs.runtime,
        trial: inputs.trial,
        agent_kind: TerminalPlanAgent::External,
        capture: TerminalPlanCapture::Missing,
        model_metrics: TerminalPlanMetrics::Absent,
        report_hash_key: lower_hex(&key),
        input_archive: inputs.input_archive,
    })?;
    write_create_new(
        &run_dir.join("plan.json"),
        &serde_json::to_vec_pretty(&plan)?,
    )?;
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::contracts::terminal_identity::test_support::terminal_association_fixture;
    use crate::model::wire::task::runtime::TaskMechanismBackend;

    fn inputs(zero: bool) -> TerminalPlanInputs {
        let (imported, association) = terminal_association_fixture(zero);
        let name = "group/\u{03bb}";
        let source = {
            TerminalPlanSource {
                name: name.to_owned(),
                ordinal: 0,
                dataset_name: String::new(),
                lock_sha256: String::new(),
                selection_sha256: String::new(),
                harbor_sha256: String::new(),
                source_digest: imported.report.source_digest.clone(),
                normalized_package_digest: imported.report.normalized_digest.clone(),
            }
        };
        TerminalPlanInputs {
            configuration_schema: "aiperf.eval/1".into(),
            source,
            is_public: false,
            policy: association.policy,
            runtime: association.runtime,
            trial: association.trial,
            input_archive: None,
        }
    }
    #[test]
    fn terminal_plan_preserves_actual_source_storage_runtime_and_zero_observations() {
        for zero in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let plan = write_terminal_plan(root.path(), inputs(zero)).unwrap();
            let path = root.path().join("plan.json");
            let bytes = std::fs::read(&path).unwrap();
            assert!(TerminalPlanV1::from_slice(&bytes).unwrap() == plan);
            let fields = plan.fields();
            assert_eq!(fields.source.name, "group/\u{03bb}");
            assert_ne!(fields.trial_key.repetition.task_id, fields.source.name);
            assert_eq!(
                fields.runtime.mechanism().backend,
                TaskMechanismBackend::Scripted
            );
            assert_eq!(fields.trial.budget.execution_seconds == 0.0, zero);
            assert_eq!(fields.trial.budget.verifier_seconds == 0.0, zero);
            assert_eq!(fields.capture, TerminalPlanCapture::Missing);
            assert_eq!(fields.model_metrics, TerminalPlanMetrics::Absent);
            assert!(write_terminal_plan(root.path(), inputs(zero)).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            for mutation in 0..10 {
                let mut value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                match mutation {
                    0 => value["schema"] = "unknown".into(),
                    1 => value["unknown"] = true.into(),
                    2 => value["source"]["unknown"] = true.into(),
                    3 => {
                        value["trial_key"]["repetition"]["task_id"] =
                            fields.source.name.clone().into()
                    }
                    4 => value["trial"]["model"]["model"] = "foreign-model".into(),
                    5 => value["capture"] = "captured".into(),
                    6 => value["model_metrics"] = "native".into(),
                    7 => value["report_hash_key"] = "short".into(),
                    8 => value
                        .as_object_mut()
                        .unwrap()
                        .remove("source")
                        .map(|_| ())
                        .unwrap(),
                    9 => {
                        value["source"]["normalized_package_digest"] =
                            ArtifactDigest::from_bytes(b"foreign-package")
                                .as_str()
                                .into()
                    }
                    _ => panic!("unexpected test case"),
                }
                assert!(TerminalPlanV1::from_slice(&serde_json::to_vec(&value).unwrap()).is_err());
            }
            let text = String::from_utf8(bytes).unwrap();
            let duplicate = text.replacen('{', "{\"schema\":\"duplicate\",", 1);
            assert!(TerminalPlanV1::from_slice(duplicate.as_bytes()).is_err());
        }
    }
}
