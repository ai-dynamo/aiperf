// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict immutable descriptor for one native Open Lab overlay suite.

use std::{
    collections::HashSet,
    fmt,
    path::{Component, Path},
};

use serde::{Deserialize, Serialize};

use super::OpenLabLivePolicyV1;

const SCHEMA_VERSION: &str = "1";
const MAX_IDENTIFIER_BYTES: usize = 256;
const MAX_TASKS: usize = 1_024;
const MAXIMUM_ATTEMPTS: u8 = 8;
const MAX_OPENLAB_ACTION_COMMAND_BYTES: u64 = 65_536;
const MAX_OPENLAB_ACTION_TIMEOUT_MS: u64 = 3_600_000;

/// Control semantics for an Open Lab overlay task. `LiveAgentEvaluation` is the
/// only accepted mode; whole-system replay lives in `aiperf eval replay`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabOverlayMode {
    /// Live inference selects admitted native actions and an independent verifier scores them.
    LiveAgentEvaluation,
}

/// The only strict source format accepted by the first overlay version.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabSourceFormatV1 {
    /// A strict Mini-SWE-Agent recording with source response/action linkage.
    MiniSweAgent,
}

/// Cache-isolation behavior selected immutably by a suite.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabCacheIsolationV1 {
    /// Apply the fixed-shape first-message cache isolation policy during profiling.
    FixedShapeFirstMessage,
    /// Do not use a profiling cache isolation marker.
    Disabled,
}

/// Environment containment class requested by an overlay task.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabEnvironmentClassV1 {
    /// An explicitly selected local execution environment.
    Local,
    /// A native Docker environment.
    Docker,
    /// Docker with enforced no-network and guarded command containment.
    GuardedDocker,
}

/// Network policy selected by an overlay task.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenLabNetworkPolicyV1 {
    /// No task-network access is permitted.
    None,
}

/// Pinned upstream/curation provenance for an overlay suite.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenLabOverlaySourceV1 {
    /// The source producer, fixed to `open_lab` for this profile.
    pub producer: String,
    /// Immutable producer revision selected by curation.
    pub producer_revision: String,
    /// Digest of the retained complete source bundle.
    pub bundle_digest: String,
    /// Explicit license and redistribution policy identity.
    pub license_and_redistribution: String,
}

/// Immutable model-measurement policy for an overlay suite.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenLabMeasurementPolicyV1 {
    /// Cache isolation behavior.
    pub cache_isolation: OpenLabCacheIsolationV1,
    /// Fixed prefix length used by `fixed_shape_first_message`.
    pub first_message_prefix_digits: u8,
    /// Whether measured calls must stream.
    pub streaming_required: bool,
    /// Maximum live trials for one recorded call or live turn.
    pub maximum_attempts: u8,
}

/// Immutable comparison policy selected by curation.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenLabComparisonPolicyV1 {
    /// Whether explicitly exploratory comparisons may be emitted as annotated results.
    pub allow_exploratory_comparison: bool,
}

/// Pinned environment and platform binding for an overlay task.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenLabEnvironmentBindingV1 {
    /// Required containment class.
    pub class: OpenLabEnvironmentClassV1,
    /// Source-root-relative workspace asset or package reference.
    pub workspace: String,
    /// Immutable OCI registry host and repository path, without a tag or digest.
    pub image_reference: String,
    /// Immutable OCI image manifest digest.
    pub image_digest: String,
    /// Requested image platform.
    pub requested_platform: String,
    /// Resolved image platform.
    pub resolved_image_platform: String,
    /// Actual execution platform.
    pub execution_platform: String,
    /// Declared task network policy.
    pub network_policy: OpenLabNetworkPolicyV1,
}

/// Immutable declaration of the native actions a live task may select.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenLabActionPolicyV1 {
    /// Explicit action capabilities; an empty policy permits submissions but no commands.
    pub capabilities: Vec<OpenLabActionCapabilityV1>,
}

/// One explicitly versioned action capability supported by the native Open Lab overlay.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenLabActionCapabilityV1 {
    /// Permits arbitrary shell text without token parsing or command allowlisting.
    GeneralShellV1 {
        /// Inclusive command UTF-8 byte cap.
        max_command_bytes: u64,
        /// Inclusive per-command timeout cap in milliseconds.
        max_timeout_ms: u64,
    },
}

/// Recorded-source shape assertions used before replay begins.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenLabSourceExpectationsV1 {
    /// Whether the source must contain at least one linked tool action.
    pub requires_tool_calls: bool,
    /// Whether the source must declare a checked terminal condition.
    pub requires_terminal: bool,
}

/// Immutable independent verifier binding for a live-agent task.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenLabVerifierBindingV1 {
    /// Stable verifier identity.
    pub id: String,
    /// Source-root-relative verifier package reference.
    pub path: String,
    /// Digest of the verifier source/package.
    pub digest: String,
}

/// One ordered immutable Open Lab overlay task.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenLabOverlayTaskV1 {
    /// Stable suite-local task identifier.
    pub id: String,
    /// Source-root-relative strict recording reference.
    pub recording: String,
    /// Strict source input format.
    pub source_format: OpenLabSourceFormatV1,
    /// Non-overlapping trajectory control mode.
    pub mode: OpenLabOverlayMode,
    /// Source-root-relative Harbor package reference.
    pub harbor_package: String,
    /// Immutable environment binding.
    pub environment: OpenLabEnvironmentBindingV1,
    /// Required source-shape semantics.
    pub source_expectations: OpenLabSourceExpectationsV1,
    /// Explicit live-action admission policy; required for live-agent tasks and
    /// refused on any other mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_policy: Option<OpenLabActionPolicyV1>,
    /// Resolved live controls; omission selects the current native defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live: Option<OpenLabLivePolicyV1>,
    /// Independent verifier required for live-agent evaluation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<OpenLabVerifierBindingV1>,
}

/// Closed version-one native Open Lab overlay suite descriptor.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenLabOverlaySuiteV1 {
    /// Wire/schema version, fixed to `1`.
    pub schema_version: String,
    /// Stable suite identity.
    pub id: String,
    /// Producer and curation provenance.
    pub source: OpenLabOverlaySourceV1,
    /// Measurement policy that participates in canonical identity.
    pub measurement: OpenLabMeasurementPolicyV1,
    /// Ordered nonempty task list.
    pub tasks: Vec<OpenLabOverlayTaskV1>,
    /// Cross-result comparison policy.
    pub comparison: OpenLabComparisonPolicyV1,
}

impl OpenLabOverlaySuiteV1 {
    /// Parses and validates a strict TOML descriptor before any external effects.
    pub fn parse_toml(bytes: &str) -> Result<Self, OpenLabSuiteError> {
        let suite: Self = toml::from_str(bytes).map_err(|_| {
            OpenLabSuiteError::InvalidDescriptor("malformed or unsupported suite fields".to_owned())
        })?;
        suite.validate()?;
        Ok(suite)
    }

    /// Validates descriptor invariants that serde's structural checks cannot express.
    pub fn validate(&self) -> Result<(), OpenLabSuiteError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(OpenLabSuiteError::UnsupportedSchemaVersion(
                self.schema_version.clone(),
            ));
        }
        validate_identifier(&self.id, "suite id")?;
        if self.source.producer != "open_lab" {
            return Err(OpenLabSuiteError::InvalidDescriptor(
                "source.producer must be \"open_lab\"".to_owned(),
            ));
        }
        validate_identifier(&self.source.producer_revision, "source producer revision")?;
        validate_digest(&self.source.bundle_digest, "source bundle digest")?;
        validate_identifier(
            &self.source.license_and_redistribution,
            "source license and redistribution policy",
        )?;
        validate_measurement(&self.measurement)?;
        if self.tasks.is_empty() || self.tasks.len() > MAX_TASKS {
            return Err(OpenLabSuiteError::InvalidDescriptor(format!(
                "tasks must contain between one and {MAX_TASKS} entries"
            )));
        }

        let mut task_ids = HashSet::with_capacity(self.tasks.len());
        let mut recordings = HashSet::with_capacity(self.tasks.len());
        for task in &self.tasks {
            validate_task(task)?;
            if !task_ids.insert(task.id.as_str()) {
                return Err(OpenLabSuiteError::DuplicateTaskId(task.id.clone()));
            }
            if !recordings.insert(task.recording.as_str()) {
                return Err(OpenLabSuiteError::DuplicateRecording(
                    task.recording.clone(),
                ));
            }
        }
        Ok(())
    }

    /// Computes a deterministic digest over the complete normalized descriptor.
    pub fn identity_digest(&self) -> Result<String, OpenLabSuiteError> {
        self.validate()?;
        let mut resolved = self.clone();
        for task in &mut resolved.tasks {
            if task.mode == OpenLabOverlayMode::LiveAgentEvaluation {
                task.live.get_or_insert_with(OpenLabLivePolicyV1::default);
            }
        }
        let bytes = serde_json::to_vec(&resolved)
            .map_err(|error| OpenLabSuiteError::InvalidDescriptor(error.to_string()))?;
        Ok(format!("blake3:{}", blake3::hash(&bytes).to_hex()))
    }
}

fn validate_measurement(policy: &OpenLabMeasurementPolicyV1) -> Result<(), OpenLabSuiteError> {
    if policy.maximum_attempts == 0 || policy.maximum_attempts > MAXIMUM_ATTEMPTS {
        return Err(OpenLabSuiteError::InvalidDescriptor(format!(
            "measurement.maximum_attempts must be between one and {MAXIMUM_ATTEMPTS}"
        )));
    }
    match policy.cache_isolation {
        OpenLabCacheIsolationV1::FixedShapeFirstMessage
            if policy.first_message_prefix_digits != 32 =>
        {
            Err(OpenLabSuiteError::InvalidDescriptor(
                "fixed_shape_first_message requires a 32-digit prefix".to_owned(),
            ))
        }
        OpenLabCacheIsolationV1::Disabled if policy.first_message_prefix_digits != 0 => {
            Err(OpenLabSuiteError::InvalidDescriptor(
                "disabled cache isolation requires a zero-digit prefix".to_owned(),
            ))
        }
        _ => Ok(()),
    }
}

fn validate_action_policy(policy: &OpenLabActionPolicyV1) -> Result<(), OpenLabSuiteError> {
    let mut has_general_shell = false;
    for capability in &policy.capabilities {
        match capability {
            OpenLabActionCapabilityV1::GeneralShellV1 {
                max_command_bytes,
                max_timeout_ms,
            } => {
                if has_general_shell {
                    return Err(OpenLabSuiteError::InvalidDescriptor(
                        "action_policy must not declare general_shell_v1 more than once".to_owned(),
                    ));
                }
                has_general_shell = true;
                if *max_command_bytes == 0 || *max_command_bytes > MAX_OPENLAB_ACTION_COMMAND_BYTES
                {
                    return Err(OpenLabSuiteError::InvalidDescriptor(format!(
                        "general_shell_v1.max_command_bytes must be between one and {MAX_OPENLAB_ACTION_COMMAND_BYTES}"
                    )));
                }
                if *max_timeout_ms == 0 || *max_timeout_ms > MAX_OPENLAB_ACTION_TIMEOUT_MS {
                    return Err(OpenLabSuiteError::InvalidDescriptor(format!(
                        "general_shell_v1.max_timeout_ms must be between one and {MAX_OPENLAB_ACTION_TIMEOUT_MS}"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn validate_task(task: &OpenLabOverlayTaskV1) -> Result<(), OpenLabSuiteError> {
    validate_identifier(&task.id, "task id")?;
    validate_reference(&task.recording, "recording")?;
    validate_reference(&task.harbor_package, "harbor_package")?;
    validate_reference(&task.environment.workspace, "environment.workspace")?;
    validate_image_reference(&task.environment.image_reference)?;
    validate_oci_digest(&task.environment.image_digest, "environment.image_digest")?;
    validate_identifier(&task.environment.requested_platform, "requested platform")?;
    validate_identifier(
        &task.environment.resolved_image_platform,
        "resolved image platform",
    )?;
    validate_identifier(&task.environment.execution_platform, "execution platform")?;
    if task.mode == OpenLabOverlayMode::LiveAgentEvaluation {
        let action_policy = task.action_policy.as_ref().ok_or_else(|| {
            OpenLabSuiteError::InvalidDescriptor(format!(
                "live-agent task {:?} requires an explicit action_policy",
                task.id
            ))
        })?;
        validate_action_policy(action_policy)?;
        if task.live.is_some_and(|policy| {
            policy.environment != super::OpenLabLiveEnvironmentV1::GuardedDocker
        }) {
            return Err(OpenLabSuiteError::InvalidDescriptor(
                "environment-free policies cannot override an environment-bound overlay task"
                    .to_owned(),
            ));
        }
        task.live
            .as_ref()
            .unwrap_or(&OpenLabLivePolicyV1::default())
            .validate()
            .map_err(|error| OpenLabSuiteError::InvalidDescriptor(error.to_string()))?;
        let verifier = task.verifier.as_ref().ok_or_else(|| {
            OpenLabSuiteError::InvalidDescriptor(format!(
                "live-agent task {:?} requires an independent verifier",
                task.id
            ))
        })?;
        validate_identifier(&verifier.id, "verifier id")?;
        validate_reference(&verifier.path, "verifier.path")?;
        validate_digest(&verifier.digest, "verifier.digest")?;
    } else if task.action_policy.is_some() || task.live.is_some() {
        return Err(OpenLabSuiteError::InvalidDescriptor(
            "deterministic-replay task must not declare live controls or action_policy".to_owned(),
        ));
    }
    Ok(())
}

fn validate_identifier(value: &str, field: &str) -> Result<(), OpenLabSuiteError> {
    if value.trim().is_empty() || value.len() > MAX_IDENTIFIER_BYTES {
        return Err(OpenLabSuiteError::InvalidDescriptor(format!(
            "{field} must be non-empty and at most {MAX_IDENTIFIER_BYTES} bytes"
        )));
    }
    Ok(())
}

fn validate_reference(value: &str, field: &str) -> Result<(), OpenLabSuiteError> {
    let path = Path::new(value);
    if value.trim().is_empty()
        || path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(OpenLabSuiteError::UnsafeReference {
            field: field.to_owned(),
            value: value.to_owned(),
        });
    }
    Ok(())
}

fn validate_image_reference(value: &str) -> Result<(), OpenLabSuiteError> {
    let value = value.trim();
    if value.is_empty()
        || value.contains(char::is_whitespace)
        || value.contains('@')
        || value
            .rsplit('/')
            .next()
            .is_some_and(|component| component.contains(':'))
    {
        return Err(OpenLabSuiteError::InvalidDescriptor(
            "environment.image_reference must be a nonempty OCI repository without a tag or digest"
                .to_owned(),
        ));
    }
    crate::model::wire::image::validate_repository(value).map_err(|_| {
        OpenLabSuiteError::InvalidDescriptor(
            "environment.image_reference must include an explicit registry host and repository path (for example docker.io/library/alpine), without a tag or digest"
                .to_owned(),
        )
    })?;
    Ok(())
}

fn validate_oci_digest(value: &str, field: &str) -> Result<(), OpenLabSuiteError> {
    let Some(hex) = value.strip_prefix("sha256:") else {
        return Err(OpenLabSuiteError::InvalidDescriptor(format!(
            "{field} must be a sha256 digest"
        )));
    };
    if !crate::model::wire::image::is_sha256_hex(hex) {
        return Err(OpenLabSuiteError::InvalidDescriptor(format!(
            "{field} must contain 64 lowercase hexadecimal bytes"
        )));
    }
    Ok(())
}

fn validate_digest(value: &str, field: &str) -> Result<(), OpenLabSuiteError> {
    let Some(hex) = value.strip_prefix("blake3:") else {
        return Err(OpenLabSuiteError::InvalidDescriptor(format!(
            "{field} must be a blake3 digest"
        )));
    };
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(OpenLabSuiteError::InvalidDescriptor(format!(
            "{field} must contain 64 lowercase hexadecimal bytes"
        )));
    }
    Ok(())
}

/// Invalid immutable Open Lab suite input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenLabSuiteError {
    /// The descriptor is not a supported version.
    UnsupportedSchemaVersion(String),
    /// The descriptor is structurally invalid or violates a bounded invariant.
    InvalidDescriptor(String),
    /// Two tasks claim the same suite-local identity.
    DuplicateTaskId(String),
    /// Two tasks resolve to the same strict recording reference.
    DuplicateRecording(String),
    /// Retained source acquisition failed before any execution effects.
    Acquisition(String),
    /// A descriptor reference is not a safe suite-root-relative path.
    UnsafeReference {
        /// Field containing the unsafe path.
        field: String,
        /// Rejected value.
        value: String,
    },
}

impl fmt::Display for OpenLabSuiteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion(version) => {
                write!(
                    formatter,
                    "unsupported Open Lab overlay schema version {version:?}"
                )
            }
            Self::InvalidDescriptor(message) => {
                write!(formatter, "invalid Open Lab overlay descriptor: {message}")
            }
            Self::DuplicateTaskId(id) => {
                write!(formatter, "duplicate Open Lab overlay task id {id:?}")
            }
            Self::DuplicateRecording(recording) => {
                write!(
                    formatter,
                    "duplicate Open Lab overlay recording {recording:?}"
                )
            }
            Self::Acquisition(message) => {
                write!(
                    formatter,
                    "Open Lab overlay source acquisition failed: {message}"
                )
            }
            Self::UnsafeReference { field, value } => {
                write!(
                    formatter,
                    "Open Lab overlay {field} is not a safe relative reference: {value:?}"
                )
            }
        }
    }
}

impl std::error::Error for OpenLabSuiteError {}
