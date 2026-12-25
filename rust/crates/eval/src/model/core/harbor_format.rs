// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Bounded Harbor v0.23.0 result documents, owned by native evaluation export.
//!
//! Pinned harbor-framework/harbor @ 1e5c5c6db.
//! Harbor writes job `result.json` without `trial_results`; individual trial directories
//! hold their own `result.json`. Free-form metadata/kwargs are intentionally JSON values.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Write};
use std::net::IpAddr;
use std::path::{Component, Path};

use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{self, DeserializeOwned, DeserializeSeed, MapAccess, SeqAccess, Visitor},
};
use serde_json::Value;
use uuid::Uuid;

/// Exact upstream release used for these DTOs; changes require fixture parity.
pub const HARBOR_SOURCE_VERSION: &str = "v0.23.0 (1e5c5c6db929a10a140d05e606882c671ae20729)";

/// Upload-plane read-back DTOs and Hub column dumps (job `config.json`,
/// trial `lock.json`, and the exclude_defaults/exclude_none serializations
/// the Hub upload derives from the tree documents).
pub mod upload;
/// Maximum size of one job or trial result document, in bytes.
pub const MAX_RESULT_BYTES: usize = 8 * 1024 * 1024;
const MAX_DEPTH: usize = 32;
const MAX_NODES: usize = 100_000;
const MAX_COLLECTION_ITEMS: usize = 10_000;

/// A bounded result-document failure; never contains untrusted input or a path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarborFormatError {
    /// Input or output exceeds the fixed document budget.
    TooLarge,
    /// Nesting, collection size or total JSON node budget exceeded.
    TooComplex,
    /// Invalid JSON, DTO shape, identifier, timestamp or non-finite number.
    InvalidDocument,
    /// Read or write failed; the OS error is deliberately not surfaced.
    Io,
}

impl fmt::Display for HarborFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooLarge => "Harbor result exceeds size limit",
            Self::TooComplex => "Harbor result exceeds structural limits",
            Self::InvalidDocument => "invalid pinned Harbor result document",
            Self::Io => "Harbor result I/O failed",
        })
    }
}

impl std::error::Error for HarborFormatError {}

/// A JSON floating-point value that cannot be NaN or infinite, including when serialized.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct FiniteF64(f64);

impl FiniteF64 {
    /// One, the neutral multiplier.
    pub const ONE: Self = Self(1.0);

    /// An unsigned count as a finite value; every u64 converts to a finite f64.
    pub fn from_u64(value: u64) -> Self {
        Self(value as f64)
    }

    /// Construct a finite value for a derived export.
    pub fn new(value: f64) -> Result<Self, HarborFormatError> {
        value
            .is_finite()
            .then_some(Self(value))
            .ok_or(HarborFormatError::InvalidDocument)
    }

    /// Return the finite numeric value.
    pub fn get(self) -> f64 {
        self.0
    }
}

impl Serialize for FiniteF64 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !self.0.is_finite() {
            return Err(serde::ser::Error::custom("non-finite"));
        }
        serializer.serialize_f64(self.0)
    }
}

impl<'de> Deserialize<'de> for FiniteF64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = f64::deserialize(deserializer)?;
        Self::new(value).map_err(|_| serde::de::Error::custom("non-finite"))
    }
}

/// Pinned job `result.json`; `trial_results` is absent on disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "JobResult")]
pub struct HarborJobResult {
    /// Job UUID as a string.
    pub id: String,
    /// ISO 8601 start timestamp (Harbor jobs may use naive local time).
    pub started_at: String,
    /// Last update timestamp.
    #[serde(default)]
    pub updated_at: Option<String>,
    /// Completion timestamp.
    #[serde(default)]
    pub finished_at: Option<String>,
    /// Number of planned trials.
    pub n_total_trials: u64,
    /// Aggregate job statistics.
    pub stats: HarborJobStats,
    /// Only in in-memory Harbor models; not emitted in job files.
    #[serde(default, skip_serializing)]
    pub trial_results: Vec<HarborTrialResult>,
}

/// Pinned `JobStats`, including per-agent/dataset statistics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
#[serde(rename = "JobStats")]
pub struct HarborJobStats {
    /// Finished trial count.
    pub n_completed_trials: u64,
    /// Errored trial count.
    pub n_errored_trials: u64,
    /// Active trial count.
    pub n_running_trials: u64,
    /// Pending trial count.
    pub n_pending_trials: u64,
    /// Cancelled trial count.
    pub n_cancelled_trials: u64,
    /// Retry count.
    pub n_retries: u64,
    /// Agent/model/dataset keyed summaries.
    pub evals: BTreeMap<String, AgentDatasetStats>,
    /// Total input tokens, including cached tokens.
    pub n_input_tokens: Option<u64>,
    /// Cached tokens.
    pub n_cache_tokens: Option<u64>,
    /// Output tokens.
    pub n_output_tokens: Option<u64>,
    /// Total USD cost.
    pub cost_usd: Option<FiniteF64>,
}

/// Pinned `AgentDatasetStats`; metrics are open-ended Harbor plugin records.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AgentDatasetStats {
    /// Trials with rewards.
    pub n_trials: u64,
    /// Trials with exceptions.
    pub n_errors: u64,
    /// Plugin-defined metric records.
    pub metrics: Vec<BTreeMap<String, Value>>,
    /// Pass-at-k values; JSON object keys are decimal k values.
    pub pass_at_k: BTreeMap<String, FiniteF64>,
    /// Reward values serialize as JSON object keys, mapped to trial names.
    pub reward_stats: BTreeMap<String, BTreeMap<String, Vec<String>>>,
    /// Exception types mapped to trial names.
    pub exception_stats: BTreeMap<String, Vec<String>>,
}

/// Pinned trial `result.json`; the config can contain credentials and must remain protected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborTrialResult {
    /// Trial UUID.
    pub id: String,
    /// Task name.
    pub task_name: String,
    /// Trial name.
    pub trial_name: String,
    /// Harbor URI (not safe to expose in diagnostics).
    pub trial_uri: String,
    /// Local, git or package task identity.
    pub task_id: HarborTaskId,
    /// Source dataset.
    #[serde(default)]
    pub source: Option<String>,
    /// Task checksum.
    pub task_checksum: String,
    /// Pinned resolved trial configuration.
    pub config: HarborTrialConfig,
    /// Agent identity.
    pub agent_info: AgentInfo,
    /// Agent output.
    #[serde(default)]
    pub agent_result: Option<AgentContext>,
    /// Nullable verifier score; absent is not a zero score.
    #[serde(default)]
    pub verifier_result: Option<VerifierResult>,
    /// Resolved verifier environment.
    #[serde(default)]
    pub verifier_environment_mode: Option<VerifierEnvironmentMode>,
    /// Nullable exception evidence; may coexist with a verifier score.
    #[serde(default)]
    pub exception_info: Option<ExceptionInfo>,
    /// Trial start timestamp.
    #[serde(default)]
    pub started_at: Option<String>,
    /// Trial finish timestamp.
    #[serde(default)]
    pub finished_at: Option<String>,
    /// Environment setup timing.
    #[serde(default)]
    pub environment_setup: Option<TimingInfo>,
    /// Agent setup timing.
    #[serde(default)]
    pub agent_setup: Option<TimingInfo>,
    /// Agent execution timing.
    #[serde(default)]
    pub agent_execution: Option<TimingInfo>,
    /// Verification timing.
    #[serde(default)]
    pub verifier: Option<TimingInfo>,
    /// Multi-step results, when present.
    #[serde(default)]
    pub step_results: Option<Vec<StepResult>>,
}

/// Harbor's three task ID alternatives, discriminated by their object keys.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[serde(rename = "TaskId")]
pub enum HarborTaskId {
    /// Git task (must be tried before local path).
    Git(HarborGitTaskId),
    /// Package task.
    Package(HarborPackageTaskId),
    /// Local path task.
    Local(HarborLocalTaskId),
}

/// Git task identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "GitTaskId")]
pub struct HarborGitTaskId {
    /// Git source URL.
    pub git_url: String,
    /// Optional pinned commit.
    pub git_commit_id: Option<String>,
    /// Path inside the repository.
    pub path: String,
}

/// Package task identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "PackageTaskId")]
pub struct HarborPackageTaskId {
    /// Package organization.
    pub org: String,
    /// Package name.
    pub name: String,
    /// Package reference.
    pub r#ref: Option<String>,
}

/// Local task identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "LocalTaskId")]
pub struct HarborLocalTaskId {
    /// Task directory path.
    pub path: String,
}

/// Resolved pinned Harbor trial configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborTrialConfig {
    /// Task source configuration.
    pub task: TaskConfig,
    /// Trial name.
    pub trial_name: String,
    /// Trial directory.
    pub trials_dir: String,
    /// Installation-only run.
    pub install_only: bool,
    /// Global timeout multiplier.
    pub timeout_multiplier: FiniteF64,
    /// Agent timeout multiplier.
    pub agent_timeout_multiplier: Option<FiniteF64>,
    /// Verifier timeout multiplier.
    pub verifier_timeout_multiplier: Option<FiniteF64>,
    /// Agent setup timeout multiplier.
    pub agent_setup_timeout_multiplier: Option<FiniteF64>,
    /// Environment build timeout multiplier.
    pub environment_build_timeout_multiplier: Option<FiniteF64>,
    /// Agent configuration.
    pub agent: AgentConfig,
    /// Simulated-user agent config (currently not exported by native runs).
    pub user_agent: Option<Value>,
    /// Environment configuration.
    pub environment: EnvironmentConfig,
    /// Verifier configuration.
    pub verifier: VerifierConfig,
    /// String or object artifact selectors.
    pub artifacts: Vec<ArtifactSelector>,
    /// Instruction paths.
    pub extra_instruction_paths: Vec<String>,
    /// Inline instructions.
    pub extra_instructions: Vec<String>,
    /// Parent job UUID.
    pub job_id: Option<String>,
    /// Regrade source.
    pub source_trial: Option<HarborSourceTrialConfig>,
}

/// String artifact path or structured pinned Harbor artifact selector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ArtifactSelector {
    /// Artifact path.
    Path(String),
    /// Artifact configuration.
    Config(ArtifactConfig),
}

/// Structured artifact selector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactConfig {
    /// Source inside the container.
    pub source: String,
    /// Optional destination.
    pub destination: Option<String>,
    /// Exclusion patterns.
    #[serde(default)]
    pub exclude: Vec<String>,
    /// Compose service name.
    pub service: Option<String>,
}

/// Task source fields recorded in a trial config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskConfig {
    /// Local task path.
    pub path: Option<String>,
    /// Git remote.
    pub git_url: Option<String>,
    /// Git commit.
    pub git_commit_id: Option<String>,
    /// Package name.
    pub name: Option<String>,
    /// Package ref.
    pub r#ref: Option<String>,
    /// Whether the source may be overwritten.
    pub overwrite: bool,
    /// Download directory.
    pub download_dir: Option<String>,
    /// Dataset source.
    pub source: Option<String>,
}

/// Regrade source trial reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "SourceTrialConfig")]
pub struct HarborSourceTrialConfig {
    /// Only `regrade` is supported by the pin.
    pub action: String,
    /// Local or hub source.
    pub r#type: String,
    /// Source UUID.
    pub trial_id: Option<String>,
    /// Source path.
    pub path: Option<String>,
}

/// Harbor agent configuration; kwargs are arbitrary plugin inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentConfig {
    /// Agent name.
    pub name: Option<String>,
    /// Agent import path.
    pub import_path: Option<String>,
    /// Model name.
    pub model_name: Option<String>,
    /// Agent concurrency cap.
    pub n_concurrent: Option<u64>,
    /// Shared concurrency group.
    pub concurrency_group: Option<String>,
    /// Skill paths.
    pub skills: Vec<String>,
    /// Run timeout.
    pub override_timeout_sec: Option<FiniteF64>,
    /// Setup timeout.
    pub override_setup_timeout_sec: Option<FiniteF64>,
    /// Maximum timeout.
    pub max_timeout_sec: Option<FiniteF64>,
    /// Resume flag.
    pub resume_trajectory: bool,
    /// Load trajectory path.
    pub load_trajectory: Option<String>,
    /// Allowed hosts.
    pub extra_allowed_hosts: Vec<String>,
    /// Optional log inclusion patterns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub include_logs: Vec<String>,
    /// Optional log exclusion patterns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude_logs: Vec<String>,
    /// Agent-specific arguments.
    pub kwargs: BTreeMap<String, Value>,
    /// Optional environment variables (may contain sensitive data).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// MCP server configurations.
    pub mcp_servers: Vec<McpServerConfig>,
}

/// MCP server config recorded in an agent config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerConfig {
    /// Server name.
    pub name: String,
    /// Transport kind.
    pub transport: String,
    /// HTTP URL.
    pub url: Option<String>,
    /// Stdio command.
    pub command: Option<String>,
    /// Stdio arguments.
    pub args: Vec<String>,
}

/// Harbor environment config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentConfig {
    /// Environment provider type.
    pub r#type: Option<String>,
    /// Provider import path.
    pub import_path: Option<String>,
    /// Force image build.
    pub force_build: bool,
    /// Delete environment afterward.
    pub delete: bool,
    /// CPU enforcement policy.
    pub cpu_enforcement_policy: String,
    /// Memory enforcement policy.
    pub memory_enforcement_policy: String,
    /// CPU override.
    pub override_cpus: Option<u64>,
    /// Memory override.
    pub override_memory_mb: Option<u64>,
    /// Storage override.
    pub override_storage_mb: Option<u64>,
    /// GPU count.
    pub override_gpus: Option<u64>,
    /// TPU spec.
    pub override_tpu: Option<TpuSpec>,
    /// Service mounts.
    pub mounts: Option<Vec<ServiceVolumeConfig>>,
    /// Compose overlays.
    pub extra_docker_compose: Vec<String>,
    /// Environment variables (may contain sensitive data).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Provider-specific arguments.
    pub kwargs: BTreeMap<String, Value>,
    /// Allowed hosts.
    pub extra_allowed_hosts: Vec<String>,
}

/// TPU specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TpuSpec {
    /// Accelerator type.
    pub r#type: String,
    /// Slice topology.
    pub topology: String,
}

/// Docker service volume mapping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServiceVolumeConfig {
    /// Mount type.
    pub r#type: String,
    /// Host or volume source.
    pub source: String,
    /// Container target.
    pub target: String,
    /// Read-only marker.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub read_only: Option<bool>,
    /// Bind configuration.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub bind: Option<ServiceVolumeBind>,
    /// Named volume configuration.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub volume: Option<ServiceVolumeSubpath>,
    /// Image configuration.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub image: Option<ServiceVolumeSubpath>,
}

/// Optional bind-volume settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServiceVolumeBind {
    /// Pinned schema permits only false.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub create_host_path: Option<bool>,
    /// SELinux mount mode.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub selinux: Option<String>,
}

/// Optional volume/image subpath.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServiceVolumeSubpath {
    /// Mount subpath.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub subpath: Option<String>,
}

/// Verifier config recorded in trial config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierConfig {
    /// Override timeout.
    pub override_timeout_sec: Option<FiniteF64>,
    /// Maximum timeout.
    pub max_timeout_sec: Option<FiniteF64>,
    /// Optional log inclusion patterns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub include_logs: Vec<String>,
    /// Optional log exclusion patterns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude_logs: Vec<String>,
    /// Optional environment variables.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Optional plugin path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import_path: Option<String>,
    /// Plugin arguments.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kwargs: BTreeMap<String, Value>,
    /// Disable verification.
    pub disable: bool,
}

/// Pinned agent identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentInfo {
    /// Agent name.
    pub name: String,
    /// Agent version.
    pub version: String,
    /// Optional model identity.
    pub model_info: Option<ModelInfo>,
}

/// Agent model identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelInfo {
    /// Model name.
    pub name: String,
    /// Provider name.
    pub provider: Option<String>,
}

/// Pinned agent outcome with optional token, cost, rollout and metadata fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentContext {
    /// Input tokens including cached tokens.
    pub n_input_tokens: Option<u64>,
    /// Cached tokens.
    pub n_cache_tokens: Option<u64>,
    /// Output tokens.
    pub n_output_tokens: Option<u64>,
    /// Cost in USD.
    pub cost_usd: Option<FiniteF64>,
    /// Per-model token usage.
    pub model_usage: Option<BTreeMap<String, ModelUsage>>,
    /// Token-level rollout details.
    pub rollout_details: Option<Vec<HarborRolloutDetail>>,
    /// Open-ended agent metadata.
    pub metadata: Option<BTreeMap<String, Value>>,
}

/// Per-model token usage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelUsage {
    /// Input token count (defaults to zero when omitted).
    #[serde(default)]
    pub n_input_tokens: u64,
    /// Cache token count (defaults to zero when omitted).
    #[serde(default)]
    pub n_cache_tokens: u64,
    /// Output token count (defaults to zero when omitted).
    #[serde(default)]
    pub n_output_tokens: u64,
    /// Cost in USD.
    pub cost_usd: Option<FiniteF64>,
}

fn deserialize_present<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

/// Token-level rollout details (Harbor `RolloutDetail`, optional non-null keys).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "RolloutDetail")]
pub struct HarborRolloutDetail {
    /// Prompt tokens per turn.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub prompt_token_ids: Option<Vec<Vec<u64>>>,
    /// Completion tokens per turn.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub completion_token_ids: Option<Vec<Vec<u64>>>,
    /// Log probabilities per turn.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub logprobs: Option<Vec<Vec<FiniteF64>>>,
    /// Provider-specific per-turn data.
    #[serde(
        default,
        deserialize_with = "deserialize_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub extra: Option<BTreeMap<String, Vec<Value>>>,
}

/// Pinned verifier result (nullable rewards differ from a verified zero).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierResult {
    /// Reward name to finite number.
    pub rewards: Option<BTreeMap<String, FiniteF64>>,
}

/// Resolved verifier environment mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifierEnvironmentMode {
    /// Agent and verifier share the environment.
    Shared,
    /// Verifier uses a separate environment.
    Separate,
}

/// Pinned exception data. The message and traceback must never enter diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExceptionInfo {
    /// Harbor exception class.
    pub exception_type: String,
    /// Untrusted potentially sensitive diagnostics.
    pub exception_message: String,
    /// Untrusted potentially sensitive traceback.
    pub exception_traceback: String,
    /// RFC 3339 occurrence time.
    pub occurred_at: String,
}

/// Optional phase start and finish timestamps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimingInfo {
    /// Phase start.
    pub started_at: Option<String>,
    /// Phase finish.
    pub finished_at: Option<String>,
}

/// Harbor multi-step trial entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepResult {
    /// Step name.
    pub step_name: String,
    /// Step agent result.
    pub agent_result: Option<AgentContext>,
    /// Step verifier result.
    pub verifier_result: Option<VerifierResult>,
    /// Step exception.
    pub exception_info: Option<ExceptionInfo>,
    /// Step agent timing.
    pub agent_execution: Option<TimingInfo>,
    /// Step verifier timing.
    pub verifier: Option<TimingInfo>,
}

#[derive(Default)]
struct JsonBudget {
    nodes: usize,
    exceeded: bool,
}

struct BoundedValue<'a> {
    depth: usize,
    budget: &'a mut JsonBudget,
}

impl<'de> DeserializeSeed<'de> for BoundedValue<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        self.budget.nodes += 1;
        if self.depth > MAX_DEPTH || self.budget.nodes > MAX_NODES {
            self.budget.exceeded = true;
            return Err(de::Error::custom("JSON structure limit"));
        }
        deserializer.deserialize_any(BoundedVisitor {
            depth: self.depth,
            budget: &mut *self.budget,
        })
    }
}

struct BoundedVisitor<'a> {
    depth: usize,
    budget: &'a mut JsonBudget,
}

impl<'de> Visitor<'de> for BoundedVisitor<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("bounded JSON value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Value, E> {
        serde_json::Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| de::Error::custom("invalid number"))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Value, E> {
        Ok(Value::String(value))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = seq.next_element_seed(BoundedValue {
            depth: self.depth + 1,
            budget: &mut *self.budget,
        })? {
            if values.len() >= MAX_COLLECTION_ITEMS {
                self.budget.exceeded = true;
                return Err(de::Error::custom("JSON array limit"));
            }
            values.push(value);
        }
        Ok(Value::Array(values))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut values = serde_json::Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if values.len() >= MAX_COLLECTION_ITEMS {
                self.budget.exceeded = true;
                return Err(de::Error::custom("JSON object limit"));
            }
            let value = map.next_value_seed(BoundedValue {
                depth: self.depth + 1,
                budget: &mut *self.budget,
            })?;
            if values.insert(key, value).is_some() {
                return Err(de::Error::custom("duplicate JSON key"));
            }
        }
        Ok(Value::Object(values))
    }
}

fn decode_bounded_value(bytes: &[u8]) -> Result<Value, HarborFormatError> {
    let mut budget = JsonBudget::default();
    let mut decoder = serde_json::Deserializer::from_slice(bytes);
    let result = BoundedValue {
        depth: 0,
        budget: &mut budget,
    }
    .deserialize(&mut decoder);
    let value = result.map_err(|_| {
        if budget.exceeded {
            HarborFormatError::TooComplex
        } else {
            HarborFormatError::InvalidDocument
        }
    })?;
    decoder
        .end()
        .map_err(|_| HarborFormatError::InvalidDocument)?;
    Ok(value)
}

const ENVIRONMENT_TYPES: &[&str] = &[
    "docker",
    "podman",
    "daytona",
    "e2b",
    "modal",
    "runloop",
    "langsmith",
    "ec2",
    "gke",
    "ack",
    "openshift",
    "novita",
    "apple-container",
    "singularity",
    "islo",
    "tensorlake",
    "cwsandbox",
    "wandb",
    "use-computer",
    "cua-cloud",
    "blaxel",
    "opensandbox",
    "beam",
    "skypilot",
    "hf-sandbox",
    "hyperbrowser",
    "vercel",
    "runta",
    "kata",
];

fn valid_timestamp(value: &str) -> bool {
    chrono::DateTime::parse_from_rfc3339(value).is_ok()
        || chrono::NaiveDateTime::parse_from_str(value, "%Y-%m-%dT%H:%M:%S%.f").is_ok()
}

fn check_timestamp(value: Option<&str>) -> Result<(), HarborFormatError> {
    if value.is_some_and(|value| !valid_timestamp(value)) {
        return Err(HarborFormatError::InvalidDocument);
    }
    Ok(())
}

trait ValidatedDocument {
    fn validate(&self) -> Result<(), HarborFormatError>;

    fn validate_for_write(&self) -> Result<(), HarborFormatError> {
        self.validate()
    }
}

impl ValidatedDocument for HarborJobStats {
    fn validate(&self) -> Result<(), HarborFormatError> {
        for stats in self.evals.values() {
            if stats
                .pass_at_k
                .keys()
                .any(|key| key.parse::<u64>().is_err())
                || stats.reward_stats.values().any(|rewards| {
                    rewards
                        .keys()
                        .any(|key| key.parse::<f64>().map_or(true, |value| !value.is_finite()))
                })
            {
                return Err(HarborFormatError::InvalidDocument);
            }
        }
        Ok(())
    }
}

impl ValidatedDocument for HarborJobResult {
    fn validate(&self) -> Result<(), HarborFormatError> {
        Uuid::parse_str(&self.id).map_err(|_| HarborFormatError::InvalidDocument)?;
        check_timestamp(Some(&self.started_at))?;
        check_timestamp(self.updated_at.as_deref())?;
        check_timestamp(self.finished_at.as_deref())?;
        self.stats.validate()?;
        for trial in &self.trial_results {
            trial.validate()?;
        }
        Ok(())
    }
}

fn is_sensitive_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    ["KEY", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH"]
        .iter()
        .any(|part| upper.contains(part))
        || upper.match_indices("TOKEN").any(|(index, _)| {
            upper
                .as_bytes()
                .get(index + 5)
                .is_none_or(|next| *next != b'S')
        })
}

fn is_safe_env_template(value: &str) -> bool {
    value
        .strip_prefix("${")
        .and_then(|rest| rest.strip_suffix('}'))
        .is_some_and(|name| {
            !name.is_empty()
                && name.bytes().enumerate().all(|(index, byte)| {
                    byte == b'_'
                        || byte.is_ascii_alphabetic()
                        || (index > 0 && byte.is_ascii_digit())
                })
        })
}

fn validate_env(env: &BTreeMap<String, String>) -> Result<(), HarborFormatError> {
    if env
        .iter()
        .any(|(key, value)| is_sensitive_env_key(key) && !is_safe_env_template(value))
    {
        return Err(HarborFormatError::InvalidDocument);
    }
    Ok(())
}

fn safe_relative_path(value: &str) -> bool {
    !value.is_empty()
        && !value.contains('\\')
        && !Path::new(value).components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
}

fn valid_artifact(artifact: &ArtifactConfig) -> bool {
    if artifact.source.split('/').any(|segment| segment == "..") {
        return false;
    }
    if artifact.destination.as_deref().is_some_and(|destination| {
        !safe_relative_path(destination) || destination.trim_end_matches('/') == "manifest.json"
    }) {
        return false;
    }
    if let Some(service) = &artifact.service {
        let mut characters = service.chars();
        if !characters.next().is_some_and(|c| c.is_ascii_alphanumeric())
            || !characters.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
            || (service != "main"
                && !artifact.source.starts_with('/')
                && !(artifact
                    .source
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphabetic)
                    && artifact
                        .source
                        .as_bytes()
                        .get(1..3)
                        .is_some_and(|bytes| bytes == b":/" || bytes == b":\\")))
        {
            return false;
        }
    }
    true
}

fn valid_allowed_host(host: &str) -> bool {
    if host.is_empty()
        || host.trim() != host
        || host.ends_with('.')
        || host != host.to_ascii_lowercase()
    {
        return false;
    }
    if let Some((address, prefix)) = host.split_once('/') {
        let Ok(address) = address.parse::<IpAddr>() else {
            return false;
        };
        let Ok(prefix) = prefix.parse::<u32>() else {
            return false;
        };
        let (bits, width) = match address {
            IpAddr::V4(address) => (u32::from(address) as u128, 32),
            IpAddr::V6(address) => (u128::from(address), 128),
        };
        return address.to_string() == host.split_once('/').map_or("", |(address, _)| address)
            && prefix <= width
            && (if prefix == 0 {
                bits == 0
            } else {
                bits & ((1_u128 << (width - prefix)) - 1) == 0
            })
            && prefix.to_string() == host.split_once('/').map_or("", |(_, prefix)| prefix);
    }
    if host.contains(':') {
        return host
            .parse::<IpAddr>()
            .is_ok_and(|address| address.is_ipv6() && address.to_string() == host);
    }
    if host.contains('[') || host.contains(']') {
        return false;
    }
    let (wildcard, hostname) = host
        .strip_prefix("*.")
        .map_or((false, host), |name| (true, name));
    if hostname.contains('*') || (wildcard && hostname.parse::<IpAddr>().is_ok()) {
        return false;
    }
    hostname.split('.').all(|label| {
        let bytes = label.as_bytes();
        !bytes.is_empty()
            && bytes.len() <= 63
            && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
            && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
            && bytes
                .iter()
                .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'-')
    })
}

fn valid_tpu(spec: &TpuSpec) -> bool {
    !spec.r#type.is_empty()
        && spec.topology.contains('x')
        && spec.topology.split('x').all(|dimension| {
            dimension
                .as_bytes()
                .first()
                .is_some_and(|byte| (b'1'..=b'9').contains(byte))
                && dimension.as_bytes()[1..].iter().all(u8::is_ascii_digit)
        })
}

fn validate_agent(agent: &AgentConfig) -> Result<(), HarborFormatError> {
    if agent
        .extra_allowed_hosts
        .iter()
        .any(|host| !valid_allowed_host(host))
        || agent.n_concurrent == Some(0)
        || agent
            .mcp_servers
            .iter()
            .any(|server| match server.transport.as_str() {
                "sse" | "streamable-http" => server.url.as_deref().is_none_or(str::is_empty),
                "stdio" => server.command.as_deref().is_none_or(str::is_empty),
                _ => true,
            })
    {
        return Err(HarborFormatError::InvalidDocument);
    }
    Ok(())
}

impl ValidatedDocument for HarborTrialResult {
    fn validate(&self) -> Result<(), HarborFormatError> {
        Uuid::parse_str(&self.id).map_err(|_| HarborFormatError::InvalidDocument)?;
        if let Some(job_id) = &self.config.job_id {
            Uuid::parse_str(job_id).map_err(|_| HarborFormatError::InvalidDocument)?;
        }
        if let Some(source) = &self.config.source_trial {
            if let Some(trial_id) = &source.trial_id {
                Uuid::parse_str(trial_id).map_err(|_| HarborFormatError::InvalidDocument)?;
            }
            let is_valid_source = source.action == "regrade"
                && match source.r#type.as_str() {
                    "hub" => source.trial_id.is_some() && source.path.is_none(),
                    "local" => source.path.is_some(),
                    _ => false,
                };
            if !is_valid_source {
                return Err(HarborFormatError::InvalidDocument);
            }
        }
        let task = &self.config.task;
        if task.path.is_some() == task.name.is_some()
            || (task.r#ref.is_some() && task.name.is_none())
            || (task.git_commit_id.is_some() && task.git_url.is_none())
            || (task.git_url.is_some()
                && task
                    .path
                    .as_deref()
                    .is_none_or(|path| !safe_relative_path(path)))
            || matches!(&self.task_id, HarborTaskId::Git(git) if !safe_relative_path(&git.path))
            || (self.config.source_trial.is_some() && self.config.install_only)
            || (self.config.user_agent.is_some() && self.config.agent.load_trajectory.is_some())
            || self.config.artifacts.iter().any(|artifact| match artifact {
                ArtifactSelector::Path(_) => false,
                ArtifactSelector::Config(config) => !valid_artifact(config),
            })
        {
            return Err(HarborFormatError::InvalidDocument);
        }
        validate_agent(&self.config.agent)?;
        let environment = &self.config.environment;
        if environment
            .r#type
            .as_deref()
            .is_some_and(|kind| !ENVIRONMENT_TYPES.contains(&kind))
            || !matches!(
                environment.cpu_enforcement_policy.as_str(),
                "auto" | "limit" | "request" | "guarantee" | "ignore"
            )
            || !matches!(
                environment.memory_enforcement_policy.as_str(),
                "auto" | "limit" | "request" | "guarantee" | "ignore"
            )
            || environment
                .override_tpu
                .as_ref()
                .is_some_and(|spec| !valid_tpu(spec))
            || environment
                .extra_allowed_hosts
                .iter()
                .any(|host| !valid_allowed_host(host))
        {
            return Err(HarborFormatError::InvalidDocument);
        }
        check_timestamp(self.started_at.as_deref())?;
        check_timestamp(self.finished_at.as_deref())?;
        for timing in [
            &self.environment_setup,
            &self.agent_setup,
            &self.agent_execution,
            &self.verifier,
        ]
        .into_iter()
        .flatten()
        {
            check_timestamp(timing.started_at.as_deref())?;
            check_timestamp(timing.finished_at.as_deref())?;
        }
        if let Some(exception) = &self.exception_info {
            check_timestamp(Some(&exception.occurred_at))?;
        }
        if let Some(steps) = &self.step_results {
            for step in steps {
                if let Some(exception) = &step.exception_info {
                    check_timestamp(Some(&exception.occurred_at))?;
                }
                for timing in [&step.agent_execution, &step.verifier]
                    .into_iter()
                    .flatten()
                {
                    check_timestamp(timing.started_at.as_deref())?;
                    check_timestamp(timing.finished_at.as_deref())?;
                }
            }
        }
        if let Some(user_agent) = &self.config.user_agent {
            let mut agent = user_agent
                .as_object()
                .cloned()
                .ok_or(HarborFormatError::InvalidDocument)?;
            let bridge = agent
                .remove("bridge")
                .ok_or(HarborFormatError::InvalidDocument)?;
            let bridge: BridgeConfig =
                serde_json::from_value(bridge).map_err(|_| HarborFormatError::InvalidDocument)?;
            if bridge.kind != "acp" {
                return Err(HarborFormatError::InvalidDocument);
            }
            for key in ["user_persona_path", "user_prompt_template_path"] {
                if agent
                    .remove(key)
                    .is_some_and(|value| !value.is_null() && !value.is_string())
                {
                    return Err(HarborFormatError::InvalidDocument);
                }
            }
            let user_agent: AgentConfig = serde_json::from_value(Value::Object(agent))
                .map_err(|_| HarborFormatError::InvalidDocument)?;
            validate_agent(&user_agent)?;
        }
        if self
            .config
            .environment
            .mounts
            .as_ref()
            .is_some_and(|mounts| {
                mounts.iter().any(|mount| {
                    !matches!(mount.r#type.as_str(), "bind" | "volume" | "image")
                        || mount.read_only == Some(false)
                        || mount
                            .bind
                            .as_ref()
                            .is_some_and(|bind| bind.create_host_path == Some(true))
                        || mount
                            .bind
                            .as_ref()
                            .and_then(|bind| bind.selinux.as_deref())
                            .is_some_and(|mode| !matches!(mode, "z" | "Z"))
                })
            })
        {
            return Err(HarborFormatError::InvalidDocument);
        }
        Ok(())
    }

    fn validate_for_write(&self) -> Result<(), HarborFormatError> {
        self.validate()?;
        for env in [
            &self.config.agent.env,
            &self.config.environment.env,
            &self.config.verifier.env,
        ] {
            validate_env(env)?;
        }
        if let Some(env) = self
            .config
            .user_agent
            .as_ref()
            .and_then(|agent| agent.get("env"))
        {
            let env = env.as_object().ok_or(HarborFormatError::InvalidDocument)?;
            if env.iter().any(|(key, value)| {
                is_sensitive_env_key(key) && !value.as_str().is_some_and(is_safe_env_template)
            }) {
                return Err(HarborFormatError::InvalidDocument);
            }
        }
        Ok(())
    }
}

/// Pinned simulated-user bridge settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeConfig {
    /// Pinned bridge kind (`acp`).
    pub kind: String,
    /// Prompt template path.
    pub prompt_path: Option<String>,
    /// Bridge plugin arguments.
    pub kwargs: BTreeMap<String, Value>,
}

fn read_document<T: DeserializeOwned + ValidatedDocument>(
    mut reader: impl Read,
) -> Result<T, HarborFormatError> {
    let mut bytes = Vec::new();
    reader
        .by_ref()
        .take(MAX_RESULT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| HarborFormatError::Io)?;
    if bytes.len() > MAX_RESULT_BYTES {
        return Err(HarborFormatError::TooLarge);
    }
    let value = decode_bounded_value(&bytes)?;
    let document: T =
        serde_json::from_value(value).map_err(|_| HarborFormatError::InvalidDocument)?;
    document.validate()?;
    Ok(document)
}

fn write_document<T: Serialize + ValidatedDocument>(
    value: &T,
    mut writer: impl Write,
) -> Result<(), HarborFormatError> {
    struct Limited {
        bytes: Vec<u8>,
        exceeded: bool,
    }
    impl Write for Limited {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > MAX_RESULT_BYTES.saturating_sub(self.bytes.len()) {
                self.exceeded = true;
                return Err(std::io::Error::other("Harbor result size limit"));
            }
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    value.validate_for_write()?;
    let mut output = Limited {
        bytes: Vec::new(),
        exceeded: false,
    };
    if serde_json::to_writer(&mut output, value).is_err() {
        return Err(if output.exceeded {
            HarborFormatError::TooLarge
        } else {
            HarborFormatError::InvalidDocument
        });
    }
    decode_bounded_value(&output.bytes)?;
    writer
        .write_all(&output.bytes)
        .map_err(|_| HarborFormatError::Io)
}

/// Decode one bounded pinned Harbor job result without exposing parser data in errors.
pub fn read_job_result(reader: impl Read) -> Result<HarborJobResult, HarborFormatError> {
    read_document(reader)
}

/// Decode one bounded pinned Harbor trial result without exposing parser data in errors.
pub fn read_trial_result(reader: impl Read) -> Result<HarborTrialResult, HarborFormatError> {
    read_document(reader)
}

/// Decode one bounded pinned Harbor job statistics document.
pub fn read_job_stats(reader: impl Read) -> Result<HarborJobStats, HarborFormatError> {
    read_document(reader)
}

/// Write a protected job result; embedded trials are always omitted from job files.
/// This does not sanitize arbitrary fields for a shareable export.
pub fn write_job_result(
    value: &HarborJobResult,
    writer: impl Write,
) -> Result<(), HarborFormatError> {
    write_document(value, writer)
}

/// Write one bounded trial result to protected storage, never directly to a public export.
/// Callers must derive a redacted public projection before calling this writer.
pub fn write_trial_result(
    value: &HarborTrialResult,
    writer: impl Write,
) -> Result<(), HarborFormatError> {
    write_document(value, writer)
}

/// Write one bounded job statistics document to protected storage.
pub fn write_job_stats(
    value: &HarborJobStats,
    writer: impl Write,
) -> Result<(), HarborFormatError> {
    write_document(value, writer)
}
