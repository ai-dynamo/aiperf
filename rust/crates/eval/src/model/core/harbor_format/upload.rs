// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Upload-plane read-back of the pinned Harbor tree documents and the Hub
//! column projections the upload derives from them (pinned
//! harbor-framework/harbor @ `bfc6c005e9a572ba22fd7e2d3b414bf014ae1ab0`).
//!
//! The upload reads each document at exactly the point the oracle reads it:
//! the job `config.json` eagerly (`_load_job_from_disk`) and each trial's
//! `lock.json` at that trial's own upload attempt
//! (`_read_trial_lock_for_upload`).
//! The trial `config.json` files are never parsed for upload — the trial
//! `config` column is re-serialized from the `TrialResult`'s embedded config
//! (`:621-623`).
//!
//! Unlike the result-document DTOs in the parent module (written in full by
//! `model_dump_json`), the standalone `config.json` is written with
//! `exclude_defaults=True`, so every field here is optional on read with the
//! oracle's pydantic defaults applied. All DTOs keep the pinned strict
//! posture: `deny_unknown_fields`, pinned validators, and no synthesized
//! content.
//!
//! Three dump shapes are the upload's outbound columns:
//!
//! * `*_exclude_defaults` — the `config` columns, reproducing
//!   `model_dump(mode="json", exclude_defaults=True)`: a field is omitted when
//!   it equals its pinned default, and the rule recurses through nested models
//!   and array elements.
//! * [`HarborTrialLock::dump_exclude_none`](crate::model::core::harbor_format::upload::HarborTrialLock::dump_exclude_none) — the trial `lock` column, reproducing
//!   `model_dump(mode="json", exclude_none=True)`: `None` fields drop at every
//!   depth; empty lists and maps are kept.
//!
//! Pin-skew posture: these DTOs carry the upload pin's field sets. Fields the
//! document pin (v0.23.0 @ 1e5c5c6db) predates — agent `base_url`,
//! `model_api_key_name`, `model_api_format`, `skip_model_parsing`,
//! environment `stream`, verifier `extra_allowed_hosts`, MCP `headers`,
//! job `skip_credential_checks` — are optional-with-default, so both pins'
//! trees parse; the result-document readers in the parent module stay at the
//! document pin and still gate `result.json`. The oracle's env-map dump
//! redaction (`templatize_sensitive_env`) is host
//! environment-dependent and not reproduced: exported trees always carry
//! empty `env` maps, and a foreign tree with non-empty `env` compares
//! conservatively (refuse, never silently skip) — a labeled gap.
//! `user_agent` blocks are carried as raw values like the parent module's
//! `HarborStoredTrialConfig`, so oracle-side default pruning inside them is not
//! reproduced either (exports never set `user_agent`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};
use serde_json::{Map, Value};

use super::{
    ArtifactSelector, FiniteF64, HarborFormatError, HarborSourceTrialConfig, TpuSpec,
    ValidatedDocument, VerifierEnvironmentMode, read_document,
};

/// The oracle's digest rule for every lock digest field.
const DIGEST_PREFIX: &str = "sha256:";

fn default_jobs_dir() -> String {
    "jobs".to_owned()
}

fn default_trials_dir() -> String {
    "trials".to_owned()
}

fn default_one_u64() -> u64 {
    1
}

fn default_n_concurrent_trials() -> u64 {
    4
}

fn default_finite_one() -> FiniteF64 {
    FiniteF64::ONE
}

/// Wraps a literal finite value; the literal is finite by inspection.
#[cfg(test)]
fn finite(value: f64) -> FiniteF64 {
    FiniteF64::new(value).unwrap_or_else(|_| panic!("literal is finite"))
}

fn default_policy_auto() -> String {
    "auto".to_owned()
}

fn default_true() -> bool {
    true
}

fn default_mcp_transport() -> String {
    "sse".to_owned()
}

fn default_metric_type() -> String {
    "mean".to_owned()
}

fn default_agents() -> Vec<AgentConfig> {
    vec![AgentConfig::default()]
}

fn default_lock_schema_version() -> u64 {
    2
}

/// The pinned `RetryConfig.exclude_exceptions` default set (the job config's
/// default_factory at the upload pin).
fn default_exclude_exceptions() -> BTreeSet<String> {
    [
        "AgentTimeoutError",
        "VerifierTimeoutError",
        "RewardFileNotFoundError",
        "RewardFileEmptyError",
        "VerifierOutputParseError",
        "ApiUsageLimitError",
        "AgentSafetyRefusalError",
        "AgentAuthenticationError",
        "ModelNotFoundError",
        "UnsupportedModelParametersError",
    ]
    .iter()
    .map(|name| (*name).to_owned())
    .collect()
}

/// Inserts a serialized field into an exclude_defaults dump.
fn insert_field(map: &mut Map<String, Value>, name: &str, value: impl Serialize) {
    map.insert(
        name.to_owned(),
        serde_json::to_value(value).unwrap_or(Value::Null),
    );
}

/// The oracle's `normalize_cpus` collapse: a whole-number float dumps as an
/// integer.
fn dump_number_collapsing_whole(value: FiniteF64) -> Value {
    let raw = value.get();
    if raw.fract() == 0.0 && raw >= 0.0 && raw <= u64::MAX as f64 {
        Value::from(raw as u64)
    } else {
        serde_json::to_value(value).unwrap_or(Value::Null)
    }
}

/// The trial/job `AgentConfig` read-back, every field optional with the
/// oracle's pydantic defaults.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentConfig {
    /// Agent name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Agent import path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import_path: Option<String>,
    /// Model name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    /// Inference endpoint override (upload pin only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Env var holding the inference API key (upload pin only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_api_key_name: Option<String>,
    /// Inference API format (upload pin only; carried as a string so enum
    /// additions upstream are tolerated on read).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_api_format: Option<String>,
    /// Pass the model string unchanged (upload pin only).
    #[serde(default)]
    pub skip_model_parsing: bool,
    /// Per-agent concurrency cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_concurrent: Option<u64>,
    /// Shared concurrency group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency_group: Option<String>,
    /// Skill paths.
    #[serde(default)]
    pub skills: Vec<String>,
    /// Run timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_timeout_sec: Option<FiniteF64>,
    /// Setup timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_setup_timeout_sec: Option<FiniteF64>,
    /// Maximum timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_timeout_sec: Option<FiniteF64>,
    /// Resume flag.
    #[serde(default)]
    pub resume_trajectory: bool,
    /// Load trajectory path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_trajectory: Option<String>,
    /// Allowed hosts.
    #[serde(default)]
    pub extra_allowed_hosts: Vec<String>,
    /// Optional log inclusion patterns.
    #[serde(default)]
    pub include_logs: Vec<String>,
    /// Optional log exclusion patterns.
    #[serde(default)]
    pub exclude_logs: Vec<String>,
    /// Agent-specific arguments.
    #[serde(default)]
    pub kwargs: BTreeMap<String, Value>,
    /// Optional environment variables (may contain sensitive data).
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// MCP server configurations.
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
}

impl AgentConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for this block.
    pub fn dump_exclude_defaults(&self) -> Value {
        let default = Self::default();
        let mut map = Map::new();
        if let Some(value) = &self.name {
            insert_field(&mut map, "name", value);
        }
        if let Some(value) = &self.import_path {
            insert_field(&mut map, "import_path", value);
        }
        if let Some(value) = &self.model_name {
            insert_field(&mut map, "model_name", value);
        }
        if let Some(value) = &self.base_url {
            insert_field(&mut map, "base_url", value);
        }
        if let Some(value) = &self.model_api_key_name {
            insert_field(&mut map, "model_api_key_name", value);
        }
        if let Some(value) = &self.model_api_format {
            insert_field(&mut map, "model_api_format", value);
        }
        if self.skip_model_parsing != default.skip_model_parsing {
            insert_field(&mut map, "skip_model_parsing", self.skip_model_parsing);
        }
        if let Some(value) = &self.n_concurrent {
            insert_field(&mut map, "n_concurrent", value);
        }
        if let Some(value) = &self.concurrency_group {
            insert_field(&mut map, "concurrency_group", value);
        }
        if self.skills != default.skills {
            insert_field(&mut map, "skills", &self.skills);
        }
        if let Some(value) = &self.override_timeout_sec {
            insert_field(&mut map, "override_timeout_sec", value);
        }
        if let Some(value) = &self.override_setup_timeout_sec {
            insert_field(&mut map, "override_setup_timeout_sec", value);
        }
        if let Some(value) = &self.max_timeout_sec {
            insert_field(&mut map, "max_timeout_sec", value);
        }
        if self.resume_trajectory != default.resume_trajectory {
            insert_field(&mut map, "resume_trajectory", self.resume_trajectory);
        }
        if let Some(value) = &self.load_trajectory {
            insert_field(&mut map, "load_trajectory", value);
        }
        if self.extra_allowed_hosts != default.extra_allowed_hosts {
            insert_field(&mut map, "extra_allowed_hosts", &self.extra_allowed_hosts);
        }
        if self.include_logs != default.include_logs {
            insert_field(&mut map, "include_logs", &self.include_logs);
        }
        if self.exclude_logs != default.exclude_logs {
            insert_field(&mut map, "exclude_logs", &self.exclude_logs);
        }
        if self.kwargs != default.kwargs {
            insert_field(&mut map, "kwargs", &self.kwargs);
        }
        if self.env != default.env {
            insert_field(&mut map, "env", &self.env);
        }
        if self.mcp_servers != default.mcp_servers {
            insert_field(
                &mut map,
                "mcp_servers",
                self.mcp_servers
                    .iter()
                    .map(McpServerConfig::dump_exclude_defaults)
                    .collect::<Vec<_>>(),
            );
        }
        Value::Object(map)
    }
}

impl From<&super::AgentConfig> for AgentConfig {
    fn from(strict: &super::AgentConfig) -> Self {
        Self {
            name: strict.name.clone(),
            import_path: strict.import_path.clone(),
            model_name: strict.model_name.clone(),
            // Fields the upload pin added and the document pin predates.
            base_url: None,
            model_api_key_name: None,
            model_api_format: None,
            skip_model_parsing: false,
            n_concurrent: strict.n_concurrent,
            concurrency_group: strict.concurrency_group.clone(),
            skills: strict.skills.clone(),
            override_timeout_sec: strict.override_timeout_sec,
            override_setup_timeout_sec: strict.override_setup_timeout_sec,
            max_timeout_sec: strict.max_timeout_sec,
            resume_trajectory: strict.resume_trajectory,
            load_trajectory: strict.load_trajectory.clone(),
            extra_allowed_hosts: strict.extra_allowed_hosts.clone(),
            include_logs: strict.include_logs.clone(),
            exclude_logs: strict.exclude_logs.clone(),
            kwargs: strict.kwargs.clone(),
            env: strict.env.clone(),
            mcp_servers: strict.mcp_servers.iter().map(Into::into).collect(),
        }
    }
}

/// The `MCPServerConfig` read-back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerConfig {
    /// Server name (required in the oracle).
    pub name: String,
    /// Transport kind.
    #[serde(default = "default_mcp_transport")]
    pub transport: String,
    /// HTTP URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Stdio command.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Stdio arguments.
    #[serde(default)]
    pub args: Vec<String>,
    /// HTTP headers (upload pin only).
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
}

impl McpServerConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for this block; the
    /// required `name` is always kept.
    pub fn dump_exclude_defaults(&self) -> Value {
        let default_transport = default_mcp_transport();
        let mut map = Map::new();
        insert_field(&mut map, "name", &self.name);
        if self.transport != default_transport {
            insert_field(&mut map, "transport", &self.transport);
        }
        if let Some(value) = &self.url {
            insert_field(&mut map, "url", value);
        }
        if let Some(value) = &self.command {
            insert_field(&mut map, "command", value);
        }
        if !self.args.is_empty() {
            insert_field(&mut map, "args", &self.args);
        }
        if !self.headers.is_empty() {
            insert_field(&mut map, "headers", &self.headers);
        }
        Value::Object(map)
    }
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            transport: default_mcp_transport(),
            url: None,
            command: None,
            args: Vec::new(),
            headers: BTreeMap::new(),
        }
    }
}

impl From<&super::McpServerConfig> for McpServerConfig {
    fn from(strict: &super::McpServerConfig) -> Self {
        Self {
            name: strict.name.clone(),
            transport: strict.transport.clone(),
            url: strict.url.clone(),
            command: strict.command.clone(),
            args: strict.args.clone(),
            headers: BTreeMap::new(),
        }
    }
}

/// The `EnvironmentConfig` read-back. `delete` defaults to `true` at both
/// pins.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentConfig {
    /// Environment provider type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    /// Provider import path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import_path: Option<String>,
    /// Force image build.
    #[serde(default)]
    pub force_build: bool,
    /// Delete environment afterward (oracle default `true` at both pins).
    #[serde(default = "default_true")]
    pub delete: bool,
    /// Stream environment logs (upload pin only).
    #[serde(default)]
    pub stream: bool,
    /// CPU enforcement policy.
    #[serde(default = "default_policy_auto")]
    pub cpu_enforcement_policy: String,
    /// Memory enforcement policy.
    #[serde(default = "default_policy_auto")]
    pub memory_enforcement_policy: String,
    /// CPU override; whole-number floats collapse to integers on dump
    /// (`normalize_cpus`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_cpus: Option<FiniteF64>,
    /// Memory override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_memory_mb: Option<u64>,
    /// Storage override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_storage_mb: Option<u64>,
    /// GPU count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_gpus: Option<u64>,
    /// TPU spec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_tpu: Option<TpuSpec>,
    /// Service mounts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mounts: Option<Vec<super::ServiceVolumeConfig>>,
    /// Compose overlays.
    #[serde(default)]
    pub extra_docker_compose: Vec<String>,
    /// Environment variables (may contain sensitive data).
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Provider-specific arguments.
    #[serde(default)]
    pub kwargs: BTreeMap<String, Value>,
    /// Allowed hosts.
    #[serde(default)]
    pub extra_allowed_hosts: Vec<String>,
}

impl Default for EnvironmentConfig {
    fn default() -> Self {
        Self {
            r#type: None,
            import_path: None,
            force_build: false,
            delete: true,
            stream: false,
            cpu_enforcement_policy: default_policy_auto(),
            memory_enforcement_policy: default_policy_auto(),
            override_cpus: None,
            override_memory_mb: None,
            override_storage_mb: None,
            override_gpus: None,
            override_tpu: None,
            mounts: None,
            extra_docker_compose: Vec::new(),
            env: BTreeMap::new(),
            kwargs: BTreeMap::new(),
            extra_allowed_hosts: Vec::new(),
        }
    }
}

impl EnvironmentConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for this block.
    pub fn dump_exclude_defaults(&self) -> Value {
        let default = Self::default();
        let mut map = Map::new();
        if let Some(value) = &self.r#type {
            insert_field(&mut map, "type", value);
        }
        if let Some(value) = &self.import_path {
            insert_field(&mut map, "import_path", value);
        }
        if self.force_build != default.force_build {
            insert_field(&mut map, "force_build", self.force_build);
        }
        if self.delete != default.delete {
            insert_field(&mut map, "delete", self.delete);
        }
        if self.stream != default.stream {
            insert_field(&mut map, "stream", self.stream);
        }
        if self.cpu_enforcement_policy != default.cpu_enforcement_policy {
            insert_field(
                &mut map,
                "cpu_enforcement_policy",
                &self.cpu_enforcement_policy,
            );
        }
        if self.memory_enforcement_policy != default.memory_enforcement_policy {
            insert_field(
                &mut map,
                "memory_enforcement_policy",
                &self.memory_enforcement_policy,
            );
        }
        if let Some(value) = self.override_cpus {
            map.insert(
                "override_cpus".to_owned(),
                dump_number_collapsing_whole(value),
            );
        }
        if let Some(value) = &self.override_memory_mb {
            insert_field(&mut map, "override_memory_mb", value);
        }
        if let Some(value) = &self.override_storage_mb {
            insert_field(&mut map, "override_storage_mb", value);
        }
        if let Some(value) = &self.override_gpus {
            insert_field(&mut map, "override_gpus", value);
        }
        if let Some(value) = &self.override_tpu {
            insert_field(&mut map, "override_tpu", value);
        }
        if let Some(value) = &self.mounts {
            insert_field(&mut map, "mounts", value);
        }
        if self.extra_docker_compose != default.extra_docker_compose {
            insert_field(&mut map, "extra_docker_compose", &self.extra_docker_compose);
        }
        if self.env != default.env {
            insert_field(&mut map, "env", &self.env);
        }
        if self.kwargs != default.kwargs {
            insert_field(&mut map, "kwargs", &self.kwargs);
        }
        if self.extra_allowed_hosts != default.extra_allowed_hosts {
            insert_field(&mut map, "extra_allowed_hosts", &self.extra_allowed_hosts);
        }
        Value::Object(map)
    }
}

impl From<&super::EnvironmentConfig> for EnvironmentConfig {
    fn from(strict: &super::EnvironmentConfig) -> Self {
        Self {
            r#type: strict.r#type.clone(),
            import_path: strict.import_path.clone(),
            force_build: strict.force_build,
            delete: strict.delete,
            stream: false,
            cpu_enforcement_policy: strict.cpu_enforcement_policy.clone(),
            memory_enforcement_policy: strict.memory_enforcement_policy.clone(),
            override_cpus: strict.override_cpus.map(FiniteF64::from_u64),
            override_memory_mb: strict.override_memory_mb,
            override_storage_mb: strict.override_storage_mb,
            override_gpus: strict.override_gpus,
            override_tpu: strict.override_tpu.clone(),
            mounts: strict.mounts.clone(),
            extra_docker_compose: strict.extra_docker_compose.clone(),
            env: strict.env.clone(),
            kwargs: strict.kwargs.clone(),
            extra_allowed_hosts: strict.extra_allowed_hosts.clone(),
        }
    }
}

/// The trial `VerifierConfig` read-back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierConfig {
    /// Override timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_timeout_sec: Option<FiniteF64>,
    /// Maximum timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_timeout_sec: Option<FiniteF64>,
    /// Optional log inclusion patterns.
    #[serde(default)]
    pub include_logs: Vec<String>,
    /// Optional log exclusion patterns.
    #[serde(default)]
    pub exclude_logs: Vec<String>,
    /// Optional environment variables (may contain sensitive data).
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Optional plugin path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import_path: Option<String>,
    /// Plugin arguments.
    #[serde(default)]
    pub kwargs: BTreeMap<String, Value>,
    /// Disable verification.
    #[serde(default)]
    pub disable: bool,
    /// Verifier-phase allowed hosts (upload pin only).
    #[serde(default)]
    pub extra_allowed_hosts: Vec<String>,
}

impl VerifierConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for this block.
    pub fn dump_exclude_defaults(&self) -> Value {
        let default = Self::default();
        let mut map = Map::new();
        if let Some(value) = &self.override_timeout_sec {
            insert_field(&mut map, "override_timeout_sec", value);
        }
        if let Some(value) = &self.max_timeout_sec {
            insert_field(&mut map, "max_timeout_sec", value);
        }
        if self.include_logs != default.include_logs {
            insert_field(&mut map, "include_logs", &self.include_logs);
        }
        if self.exclude_logs != default.exclude_logs {
            insert_field(&mut map, "exclude_logs", &self.exclude_logs);
        }
        if self.env != default.env {
            insert_field(&mut map, "env", &self.env);
        }
        if let Some(value) = &self.import_path {
            insert_field(&mut map, "import_path", value);
        }
        if self.kwargs != default.kwargs {
            insert_field(&mut map, "kwargs", &self.kwargs);
        }
        if self.disable != default.disable {
            insert_field(&mut map, "disable", self.disable);
        }
        if self.extra_allowed_hosts != default.extra_allowed_hosts {
            insert_field(&mut map, "extra_allowed_hosts", &self.extra_allowed_hosts);
        }
        Value::Object(map)
    }
}

impl From<&super::VerifierConfig> for VerifierConfig {
    fn from(strict: &super::VerifierConfig) -> Self {
        Self {
            override_timeout_sec: strict.override_timeout_sec,
            max_timeout_sec: strict.max_timeout_sec,
            include_logs: strict.include_logs.clone(),
            exclude_logs: strict.exclude_logs.clone(),
            env: strict.env.clone(),
            import_path: strict.import_path.clone(),
            kwargs: strict.kwargs.clone(),
            disable: strict.disable,
            extra_allowed_hosts: Vec::new(),
        }
    }
}

/// The `TaskConfig` read-back shared by trial and job configs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskConfig {
    /// Local task path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Git remote.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_url: Option<String>,
    /// Git commit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit_id: Option<String>,
    /// Package name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Package ref.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#ref: Option<String>,
    /// Whether the source may be overwritten.
    #[serde(default)]
    pub overwrite: bool,
    /// Download directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_dir: Option<String>,
    /// Dataset source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

impl TaskConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for this block.
    pub fn dump_exclude_defaults(&self) -> Value {
        let mut map = Map::new();
        if let Some(value) = &self.path {
            insert_field(&mut map, "path", value);
        }
        if let Some(value) = &self.git_url {
            insert_field(&mut map, "git_url", value);
        }
        if let Some(value) = &self.git_commit_id {
            insert_field(&mut map, "git_commit_id", value);
        }
        if let Some(value) = &self.name {
            insert_field(&mut map, "name", value);
        }
        if let Some(value) = &self.r#ref {
            insert_field(&mut map, "ref", value);
        }
        if self.overwrite {
            insert_field(&mut map, "overwrite", self.overwrite);
        }
        if let Some(value) = &self.download_dir {
            insert_field(&mut map, "download_dir", value);
        }
        if let Some(value) = &self.source {
            insert_field(&mut map, "source", value);
        }
        Value::Object(map)
    }

    /// The oracle's `validate_task_source` model validator: exactly one of
    /// `path`/`name`, `ref` requires `name`, `git_commit_id` requires
    /// `git_url`.
    fn validate_source(&self) -> Result<(), HarborFormatError> {
        let has_path = self.path.is_some();
        let has_name = self.name.is_some();
        if has_path == has_name {
            return Err(HarborFormatError::InvalidDocument);
        }
        if self.r#ref.is_some() && !has_name {
            return Err(HarborFormatError::InvalidDocument);
        }
        if self.git_commit_id.is_some() && self.git_url.is_none() {
            return Err(HarborFormatError::InvalidDocument);
        }
        Ok(())
    }
}

impl From<&super::TaskConfig> for TaskConfig {
    fn from(strict: &super::TaskConfig) -> Self {
        Self {
            path: strict.path.clone(),
            git_url: strict.git_url.clone(),
            git_commit_id: strict.git_commit_id.clone(),
            name: strict.name.clone(),
            r#ref: strict.r#ref.clone(),
            overwrite: strict.overwrite,
            download_dir: strict.download_dir.clone(),
            source: strict.source.clone(),
        }
    }
}

/// One artifact selector's exclude_defaults dump (the parent module's
/// `ArtifactConfig` does not skip its empty `exclude` list on serialize, so
/// the dump is explicit).
fn dump_artifact_selector(selector: &ArtifactSelector) -> Value {
    match selector {
        ArtifactSelector::Path(path) => Value::String(path.clone()),
        ArtifactSelector::Config(config) => {
            let mut map = Map::new();
            insert_field(&mut map, "source", &config.source);
            if let Some(value) = &config.destination {
                insert_field(&mut map, "destination", value);
            }
            if !config.exclude.is_empty() {
                insert_field(&mut map, "exclude", &config.exclude);
            }
            if let Some(value) = &config.service {
                insert_field(&mut map, "service", value);
            }
            Value::Object(map)
        }
    }
}

/// The `HarborStoredTrialConfig` read-back,
/// used to canonicalize a stored trial `config` column for the changed-content
/// comparison and as the single dump shape for the local config column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborStoredTrialConfig {
    /// Task source configuration (required in the oracle).
    pub task: TaskConfig,
    /// Trial name (oracle default `""`).
    #[serde(default)]
    pub trial_name: String,
    /// Trial directory (oracle default `"trials"`).
    #[serde(default = "default_trials_dir")]
    pub trials_dir: String,
    /// Installation-only run.
    #[serde(default)]
    pub install_only: bool,
    /// Global timeout multiplier.
    #[serde(default = "default_finite_one")]
    pub timeout_multiplier: FiniteF64,
    /// Agent timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_timeout_multiplier: Option<FiniteF64>,
    /// Verifier timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_timeout_multiplier: Option<FiniteF64>,
    /// Agent setup timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_setup_timeout_multiplier: Option<FiniteF64>,
    /// Environment build timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_build_timeout_multiplier: Option<FiniteF64>,
    /// Agent configuration.
    #[serde(default)]
    pub agent: AgentConfig,
    /// Simulated-user agent config (raw value; see the module note).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_agent: Option<Value>,
    /// Environment configuration.
    #[serde(default)]
    pub environment: EnvironmentConfig,
    /// Verifier configuration.
    #[serde(default)]
    pub verifier: VerifierConfig,
    /// String or object artifact selectors.
    #[serde(default)]
    pub artifacts: Vec<ArtifactSelector>,
    /// Instruction paths.
    #[serde(default)]
    pub extra_instruction_paths: Vec<String>,
    /// Inline instructions.
    #[serde(default)]
    pub extra_instructions: Vec<String>,
    /// Parent job UUID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// Regrade source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_trial: Option<HarborSourceTrialConfig>,
}

impl Default for HarborStoredTrialConfig {
    fn default() -> Self {
        Self {
            task: TaskConfig::default(),
            trial_name: String::new(),
            trials_dir: default_trials_dir(),
            install_only: false,
            timeout_multiplier: default_finite_one(),
            agent_timeout_multiplier: None,
            verifier_timeout_multiplier: None,
            agent_setup_timeout_multiplier: None,
            environment_build_timeout_multiplier: None,
            agent: AgentConfig::default(),
            user_agent: None,
            environment: EnvironmentConfig::default(),
            verifier: VerifierConfig::default(),
            artifacts: Vec::new(),
            extra_instruction_paths: Vec::new(),
            extra_instructions: Vec::new(),
            job_id: None,
            source_trial: None,
        }
    }
}

impl ValidatedDocument for HarborStoredTrialConfig {
    fn validate(&self) -> Result<(), HarborFormatError> {
        self.task.validate_source()
    }
}

impl HarborStoredTrialConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for the trial config
    /// column. The required `task` block is always kept.
    pub fn dump_exclude_defaults(&self) -> Value {
        let default = Self::default();
        let mut map = Map::new();
        map.insert("task".to_owned(), self.task.dump_exclude_defaults());
        if self.trial_name != default.trial_name {
            insert_field(&mut map, "trial_name", &self.trial_name);
        }
        if self.trials_dir != default.trials_dir {
            insert_field(&mut map, "trials_dir", &self.trials_dir);
        }
        if self.install_only != default.install_only {
            insert_field(&mut map, "install_only", self.install_only);
        }
        if self.timeout_multiplier != default.timeout_multiplier {
            insert_field(&mut map, "timeout_multiplier", self.timeout_multiplier);
        }
        if let Some(value) = &self.agent_timeout_multiplier {
            insert_field(&mut map, "agent_timeout_multiplier", value);
        }
        if let Some(value) = &self.verifier_timeout_multiplier {
            insert_field(&mut map, "verifier_timeout_multiplier", value);
        }
        if let Some(value) = &self.agent_setup_timeout_multiplier {
            insert_field(&mut map, "agent_setup_timeout_multiplier", value);
        }
        if let Some(value) = &self.environment_build_timeout_multiplier {
            insert_field(&mut map, "environment_build_timeout_multiplier", value);
        }
        if self.agent != default.agent {
            map.insert("agent".to_owned(), self.agent.dump_exclude_defaults());
        }
        if let Some(value) = &self.user_agent {
            map.insert("user_agent".to_owned(), value.clone());
        }
        if self.environment != default.environment {
            map.insert(
                "environment".to_owned(),
                self.environment.dump_exclude_defaults(),
            );
        }
        if self.verifier != default.verifier {
            map.insert("verifier".to_owned(), self.verifier.dump_exclude_defaults());
        }
        if self.artifacts != default.artifacts {
            map.insert(
                "artifacts".to_owned(),
                Value::Array(self.artifacts.iter().map(dump_artifact_selector).collect()),
            );
        }
        if self.extra_instruction_paths != default.extra_instruction_paths {
            insert_field(
                &mut map,
                "extra_instruction_paths",
                &self.extra_instruction_paths,
            );
        }
        if self.extra_instructions != default.extra_instructions {
            insert_field(&mut map, "extra_instructions", &self.extra_instructions);
        }
        if let Some(value) = &self.job_id {
            insert_field(&mut map, "job_id", value);
        }
        if let Some(value) = &self.source_trial {
            map.insert("source_trial".to_owned(), dump_source_trial_config(value));
        }
        Value::Object(map)
    }
}

impl From<&super::HarborTrialConfig> for HarborStoredTrialConfig {
    fn from(strict: &super::HarborTrialConfig) -> Self {
        Self {
            task: TaskConfig::from(&strict.task),
            trial_name: strict.trial_name.clone(),
            trials_dir: strict.trials_dir.clone(),
            install_only: strict.install_only,
            timeout_multiplier: strict.timeout_multiplier,
            agent_timeout_multiplier: strict.agent_timeout_multiplier,
            verifier_timeout_multiplier: strict.verifier_timeout_multiplier,
            agent_setup_timeout_multiplier: strict.agent_setup_timeout_multiplier,
            environment_build_timeout_multiplier: strict.environment_build_timeout_multiplier,
            agent: AgentConfig::from(&strict.agent),
            user_agent: strict.user_agent.clone(),
            environment: EnvironmentConfig::from(&strict.environment),
            verifier: VerifierConfig::from(&strict.verifier),
            artifacts: strict.artifacts.clone(),
            extra_instruction_paths: strict.extra_instruction_paths.clone(),
            extra_instructions: strict.extra_instructions.clone(),
            job_id: strict.job_id.clone(),
            source_trial: strict.source_trial.clone(),
        }
    }
}

/// The trial config's `source_trial` exclude_defaults dump (the parent
/// module's DTO serializes its `None` options as explicit nulls, which the
/// oracle omits).
fn dump_source_trial_config(source: &HarborSourceTrialConfig) -> Value {
    let mut map = Map::new();
    insert_field(&mut map, "action", &source.action);
    insert_field(&mut map, "type", &source.r#type);
    if let Some(value) = &source.trial_id {
        insert_field(&mut map, "trial_id", value);
    }
    if let Some(value) = &source.path {
        insert_field(&mut map, "path", value);
    }
    Value::Object(map)
}

/// The job config's `RetryConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetryConfig {
    /// Maximum retry trials.
    #[serde(default)]
    pub max_retries: u64,
    /// Exception types to retry on (all when unset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_exceptions: Option<BTreeSet<String>>,
    /// Exception types to never retry; the oracle's default is a fixed set,
    /// serialized as a sorted array for determinism (the oracle's own set
    /// order is hash-dependent, so comparisons canonicalize through this
    /// DTO).
    #[serde(default = "default_exclude_exceptions")]
    pub exclude_exceptions: BTreeSet<String>,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 0,
            include_exceptions: None,
            exclude_exceptions: default_exclude_exceptions(),
        }
    }
}

impl RetryConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for this block.
    pub fn dump_exclude_defaults(&self) -> Value {
        let default = Self::default();
        let mut map = Map::new();
        if self.max_retries != default.max_retries {
            insert_field(&mut map, "max_retries", self.max_retries);
        }
        if let Some(value) = &self.include_exceptions {
            insert_field(&mut map, "include_exceptions", value);
        }
        if self.exclude_exceptions != default.exclude_exceptions {
            insert_field(&mut map, "exclude_exceptions", &self.exclude_exceptions);
        }
        Value::Object(map)
    }
}

/// The job config's `MetricConfig`; the type enum is carried as a string so
/// upstream additions are tolerated on read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricConfig {
    /// Metric kind (oracle default `"mean"`).
    #[serde(default = "default_metric_type")]
    pub r#type: String,
    /// Metric arguments.
    #[serde(default)]
    pub kwargs: BTreeMap<String, Value>,
}

impl Default for MetricConfig {
    fn default() -> Self {
        Self {
            r#type: default_metric_type(),
            kwargs: BTreeMap::new(),
        }
    }
}

impl MetricConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for this block.
    pub fn dump_exclude_defaults(&self) -> Value {
        let default = Self::default();
        let mut map = Map::new();
        if self.r#type != default.r#type {
            insert_field(&mut map, "type", &self.r#type);
        }
        if self.kwargs != default.kwargs {
            insert_field(&mut map, "kwargs", &self.kwargs);
        }
        Value::Object(map)
    }
}

/// The job config's `DatasetConfig`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetConfig {
    /// Local dataset path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Registry dataset name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Dataset version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Dataset ref.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#ref: Option<String>,
    /// Registry URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_url: Option<String>,
    /// Registry path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_path: Option<String>,
    /// Repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// Overwrite cached remote tasks.
    #[serde(default)]
    pub overwrite: bool,
    /// Download cache directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_dir: Option<String>,
    /// Task include globs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_names: Option<Vec<String>>,
    /// Task exclude globs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude_task_names: Option<Vec<String>>,
    /// Maximum task count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_tasks: Option<u64>,
}

impl DatasetConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for this block.
    pub fn dump_exclude_defaults(&self) -> Value {
        let mut map = Map::new();
        if let Some(value) = &self.path {
            insert_field(&mut map, "path", value);
        }
        if let Some(value) = &self.name {
            insert_field(&mut map, "name", value);
        }
        if let Some(value) = &self.version {
            insert_field(&mut map, "version", value);
        }
        if let Some(value) = &self.r#ref {
            insert_field(&mut map, "ref", value);
        }
        if let Some(value) = &self.registry_url {
            insert_field(&mut map, "registry_url", value);
        }
        if let Some(value) = &self.registry_path {
            insert_field(&mut map, "registry_path", value);
        }
        if let Some(value) = &self.repo {
            insert_field(&mut map, "repo", value);
        }
        if self.overwrite {
            insert_field(&mut map, "overwrite", self.overwrite);
        }
        if let Some(value) = &self.download_dir {
            insert_field(&mut map, "download_dir", value);
        }
        if let Some(value) = &self.task_names {
            insert_field(&mut map, "task_names", value);
        }
        if let Some(value) = &self.exclude_task_names {
            insert_field(&mut map, "exclude_task_names", value);
        }
        if let Some(value) = &self.n_tasks {
            insert_field(&mut map, "n_tasks", value);
        }
        Value::Object(map)
    }
}

/// The job config's `SourceJobConfig.action`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceJobAction {
    /// One regrade trial per matching source trial.
    Regrade,
    /// Diff-driven regrades and reruns (upload pin only).
    Diff,
}

/// The job config's `SourceJobConfig.type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceJobType {
    /// Local job directory source.
    Local,
    /// Hub job source.
    Hub,
}

/// The job config's `SourceJobConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceJobConfig {
    /// Derivation action.
    pub action: SourceJobAction,
    /// Source kind.
    pub r#type: SourceJobType,
    /// Hub source's job UUID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// Local source's directory path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

impl SourceJobConfig {
    /// The oracle's `_validate_source`: a hub source requires `job_id` and
    /// forbids `path`; a local source requires `path`.
    fn validate_source(&self) -> Result<(), HarborFormatError> {
        match self.r#type {
            SourceJobType::Hub => {
                if self.job_id.is_none() || self.path.is_some() {
                    return Err(HarborFormatError::InvalidDocument);
                }
            }
            SourceJobType::Local => {
                if self.path.is_none() {
                    return Err(HarborFormatError::InvalidDocument);
                }
            }
        }
        Ok(())
    }
}

/// The job-level `config.json` read-back. `job_name` is required: every
/// writer emits it and the oracle's
/// `default_factory` timestamp means an exclude_defaults dump never omits it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "JobConfig")]
pub struct HarborJobConfig {
    /// Job name.
    pub job_name: String,
    /// Jobs root directory.
    #[serde(default = "default_jobs_dir")]
    pub jobs_dir: String,
    /// Trials per task (oracle: `ge=1`).
    #[serde(default = "default_one_u64")]
    pub n_attempts: u64,
    /// Installation-only run.
    #[serde(default)]
    pub install_only: bool,
    /// Defer agent credential checks (upload pin only).
    #[serde(default)]
    pub skip_credential_checks: bool,
    /// Global timeout multiplier.
    #[serde(default = "default_finite_one")]
    pub timeout_multiplier: FiniteF64,
    /// Agent timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_timeout_multiplier: Option<FiniteF64>,
    /// Verifier timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_timeout_multiplier: Option<FiniteF64>,
    /// Agent setup timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_setup_timeout_multiplier: Option<FiniteF64>,
    /// Environment build timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_build_timeout_multiplier: Option<FiniteF64>,
    /// Debug logging flag.
    #[serde(default)]
    pub debug: bool,
    /// Maximum concurrent trials (oracle: `ge=1`).
    #[serde(default = "default_n_concurrent_trials")]
    pub n_concurrent_trials: u64,
    /// Suppress trial progress displays.
    #[serde(default)]
    pub quiet: bool,
    /// Retry policy.
    #[serde(default)]
    pub retry: RetryConfig,
    /// Environment configuration.
    #[serde(default)]
    pub environment: EnvironmentConfig,
    /// Verifier configuration.
    #[serde(default)]
    pub verifier: VerifierConfig,
    /// Metrics.
    #[serde(default)]
    pub metrics: Vec<MetricConfig>,
    /// The producing agents (oracle default: one default agent).
    #[serde(default = "default_agents")]
    pub agents: Vec<AgentConfig>,
    /// Simulated-user agent (raw value; see the module note).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_agent: Option<Value>,
    /// Datasets.
    #[serde(default)]
    pub datasets: Vec<DatasetConfig>,
    /// Selected tasks.
    #[serde(default)]
    pub tasks: Vec<TaskConfig>,
    /// Artifact selectors.
    #[serde(default)]
    pub artifacts: Vec<ArtifactSelector>,
    /// Instruction paths.
    #[serde(default)]
    pub extra_instruction_paths: Vec<String>,
    /// Inline instructions.
    #[serde(default)]
    pub extra_instructions: Vec<String>,
    /// Source jobs this job derives from.
    #[serde(default)]
    pub source_jobs: Vec<SourceJobConfig>,
}

impl Default for HarborJobConfig {
    fn default() -> Self {
        Self {
            job_name: String::new(),
            jobs_dir: default_jobs_dir(),
            n_attempts: 1,
            install_only: false,
            skip_credential_checks: false,
            timeout_multiplier: default_finite_one(),
            agent_timeout_multiplier: None,
            verifier_timeout_multiplier: None,
            agent_setup_timeout_multiplier: None,
            environment_build_timeout_multiplier: None,
            debug: false,
            n_concurrent_trials: default_n_concurrent_trials(),
            quiet: false,
            retry: RetryConfig::default(),
            environment: EnvironmentConfig::default(),
            verifier: VerifierConfig::default(),
            metrics: Vec::new(),
            agents: default_agents(),
            user_agent: None,
            datasets: Vec::new(),
            tasks: Vec::new(),
            artifacts: Vec::new(),
            extra_instruction_paths: Vec::new(),
            extra_instructions: Vec::new(),
            source_jobs: Vec::new(),
        }
    }
}

impl ValidatedDocument for HarborJobConfig {
    fn validate(&self) -> Result<(), HarborFormatError> {
        if self.n_attempts < 1 || self.n_concurrent_trials < 1 {
            return Err(HarborFormatError::InvalidDocument);
        }
        for task in &self.tasks {
            task.validate_source()?;
        }
        for source in &self.source_jobs {
            source.validate_source()?;
        }
        Ok(())
    }
}

impl HarborJobConfig {
    /// `model_dump(mode="json", exclude_defaults=True)` for the job config
    /// column. `job_name` is always kept.
    pub fn dump_exclude_defaults(&self) -> Value {
        let default = Self::default();
        let mut map = Map::new();
        insert_field(&mut map, "job_name", &self.job_name);
        if self.jobs_dir != default.jobs_dir {
            insert_field(&mut map, "jobs_dir", &self.jobs_dir);
        }
        if self.n_attempts != default.n_attempts {
            insert_field(&mut map, "n_attempts", self.n_attempts);
        }
        if self.install_only != default.install_only {
            insert_field(&mut map, "install_only", self.install_only);
        }
        if self.skip_credential_checks != default.skip_credential_checks {
            insert_field(
                &mut map,
                "skip_credential_checks",
                self.skip_credential_checks,
            );
        }
        if self.timeout_multiplier != default.timeout_multiplier {
            insert_field(&mut map, "timeout_multiplier", self.timeout_multiplier);
        }
        if let Some(value) = &self.agent_timeout_multiplier {
            insert_field(&mut map, "agent_timeout_multiplier", value);
        }
        if let Some(value) = &self.verifier_timeout_multiplier {
            insert_field(&mut map, "verifier_timeout_multiplier", value);
        }
        if let Some(value) = &self.agent_setup_timeout_multiplier {
            insert_field(&mut map, "agent_setup_timeout_multiplier", value);
        }
        if let Some(value) = &self.environment_build_timeout_multiplier {
            insert_field(&mut map, "environment_build_timeout_multiplier", value);
        }
        if self.debug != default.debug {
            insert_field(&mut map, "debug", self.debug);
        }
        if self.n_concurrent_trials != default.n_concurrent_trials {
            insert_field(&mut map, "n_concurrent_trials", self.n_concurrent_trials);
        }
        if self.quiet != default.quiet {
            insert_field(&mut map, "quiet", self.quiet);
        }
        if self.retry != default.retry {
            map.insert("retry".to_owned(), self.retry.dump_exclude_defaults());
        }
        if self.environment != default.environment {
            map.insert(
                "environment".to_owned(),
                self.environment.dump_exclude_defaults(),
            );
        }
        if self.verifier != default.verifier {
            map.insert("verifier".to_owned(), self.verifier.dump_exclude_defaults());
        }
        if self.metrics != default.metrics {
            map.insert(
                "metrics".to_owned(),
                Value::Array(
                    self.metrics
                        .iter()
                        .map(MetricConfig::dump_exclude_defaults)
                        .collect(),
                ),
            );
        }
        if self.agents != default.agents {
            map.insert(
                "agents".to_owned(),
                Value::Array(
                    self.agents
                        .iter()
                        .map(AgentConfig::dump_exclude_defaults)
                        .collect(),
                ),
            );
        }
        if let Some(value) = &self.user_agent {
            map.insert("user_agent".to_owned(), value.clone());
        }
        if self.datasets != default.datasets {
            map.insert(
                "datasets".to_owned(),
                Value::Array(
                    self.datasets
                        .iter()
                        .map(DatasetConfig::dump_exclude_defaults)
                        .collect(),
                ),
            );
        }
        if self.tasks != default.tasks {
            map.insert(
                "tasks".to_owned(),
                Value::Array(
                    self.tasks
                        .iter()
                        .map(TaskConfig::dump_exclude_defaults)
                        .collect(),
                ),
            );
        }
        if self.artifacts != default.artifacts {
            map.insert(
                "artifacts".to_owned(),
                Value::Array(self.artifacts.iter().map(dump_artifact_selector).collect()),
            );
        }
        if self.extra_instruction_paths != default.extra_instruction_paths {
            insert_field(
                &mut map,
                "extra_instruction_paths",
                &self.extra_instruction_paths,
            );
        }
        if self.extra_instructions != default.extra_instructions {
            insert_field(&mut map, "extra_instructions", &self.extra_instructions);
        }
        if self.source_jobs != default.source_jobs {
            insert_field(&mut map, "source_jobs", &self.source_jobs);
        }
        Value::Object(map)
    }
}

/// A validated lock digest (`sha256:<64 lowercase hex>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockDigest(String);

impl LockDigest {
    /// The full `sha256:<hex>` digest.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The trial row's `task_content_hash`: the digest minus the `sha256:`
    /// prefix.
    pub fn content_hash(&self) -> &str {
        &self.0[DIGEST_PREFIX.len()..]
    }
}

impl Serialize for LockDigest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for LockDigest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        let hex = value
            .strip_prefix(DIGEST_PREFIX)
            .ok_or_else(|| D::Error::custom("lock digest prefix"))?;
        if hex.len() != 64
            || !hex
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        {
            return Err(D::Error::custom("lock digest shape"));
        }
        Ok(Self(value))
    }
}

/// The lock's `TaskLock.type` literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[serde(rename = "TaskLockType")]
pub enum HarborTaskLockType {
    /// Local task path.
    Local,
    /// Git task.
    Git,
    /// Registry package task.
    Package,
}

/// The lock's `TaskLock` (unchanged from the document pin).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskLock {
    /// Task name.
    pub name: String,
    /// Task version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Task kind.
    pub r#type: HarborTaskLockType,
    /// Task content digest.
    pub digest: LockDigest,
    /// Task source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Local task path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Git remote.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_url: Option<String>,
    /// Git commit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit_id: Option<String>,
}

/// The lock's `ExtraInstructionLock`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtraInstructionLock {
    /// Instruction file path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Instruction content digest.
    pub digest: LockDigest,
}

/// The lock's `AgentSkillLock`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentSkillLock {
    /// Skill name.
    pub name: String,
    /// Skill source path.
    pub source: String,
    /// Skill content digest.
    pub digest: LockDigest,
    /// Skill git remote.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_url: Option<String>,
    /// Skill git commit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit_id: Option<String>,
}

/// The lock's `ExtraDockerComposeLock`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtraDockerComposeLock {
    /// Compose overlay path.
    pub path: String,
    /// Compose overlay digest.
    pub digest: LockDigest,
}

/// The lock's `SourceTrialLock.action` literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[serde(rename = "SourceTrialLockAction")]
pub enum HarborSourceTrialLockAction {
    /// Regrade derivation (the only pinned action).
    Regrade,
}

/// The lock's `SourceTrialLock.type` literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[serde(rename = "SourceTrialLockType")]
pub enum HarborSourceTrialLockType {
    /// Local trial source.
    Local,
    /// Hub trial source.
    Hub,
}

/// The lock's `SourceTrialLock`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "SourceTrialLock")]
pub struct HarborSourceTrialLock {
    /// Derivation action.
    pub action: HarborSourceTrialLockAction,
    /// Source kind.
    pub r#type: HarborSourceTrialLockType,
    /// Source trial UUID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trial_id: Option<String>,
    /// Source trial path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// The source trial's own task lock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<Box<TaskLock>>,
}

/// The lock's `VerifierLock`: the trial verifier block plus the resolved
/// environment mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierLock {
    /// Override timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_timeout_sec: Option<FiniteF64>,
    /// Maximum timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_timeout_sec: Option<FiniteF64>,
    /// Optional log inclusion patterns.
    #[serde(default)]
    pub include_logs: Vec<String>,
    /// Optional log exclusion patterns.
    #[serde(default)]
    pub exclude_logs: Vec<String>,
    /// Optional environment variables (may contain sensitive data).
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Optional plugin path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import_path: Option<String>,
    /// Plugin arguments.
    #[serde(default)]
    pub kwargs: BTreeMap<String, Value>,
    /// Disable verification.
    #[serde(default)]
    pub disable: bool,
    /// Verifier-phase allowed hosts (upload pin only).
    #[serde(default)]
    pub extra_allowed_hosts: Vec<String>,
    /// The resolved verifier environment mode (None for multi-step tasks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_mode: Option<VerifierEnvironmentMode>,
}

/// The per-trial `lock.json` read-back (`HarborTrialLock`, unchanged from the
/// document pin). The embedded agent and environment blocks are the upload
/// pin's config blocks; the oracle writes the file with `exclude_none=True`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborTrialLock {
    /// The pinned lock format version.
    #[serde(default = "default_lock_schema_version")]
    pub schema_version: u64,
    /// The task identity and recorded content digest.
    pub task: TaskLock,
    /// Installation-only flag.
    #[serde(default)]
    pub install_only: bool,
    /// Global timeout multiplier.
    #[serde(default = "default_finite_one")]
    pub timeout_multiplier: FiniteF64,
    /// Agent timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_timeout_multiplier: Option<FiniteF64>,
    /// Verifier timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_timeout_multiplier: Option<FiniteF64>,
    /// Agent setup timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_setup_timeout_multiplier: Option<FiniteF64>,
    /// Environment build timeout multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_build_timeout_multiplier: Option<FiniteF64>,
    /// Extra instruction locks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_instructions: Option<Vec<ExtraInstructionLock>>,
    /// The producing agent block.
    pub agent: AgentConfig,
    /// Simulated-user agent config (raw value; see the module note).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_agent: Option<Value>,
    /// User persona instruction lock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_persona: Option<ExtraInstructionLock>,
    /// User prompt template lock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_prompt_template: Option<ExtraInstructionLock>,
    /// Bridge prompt lock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_prompt: Option<ExtraInstructionLock>,
    /// Bridge input locks (kept even when empty: exclude_none drops only
    /// `None`).
    #[serde(default)]
    pub bridge_inputs: BTreeMap<String, ExtraInstructionLock>,
    /// Agent skill locks.
    #[serde(default)]
    pub skills: Vec<AgentSkillLock>,
    /// The environment block.
    pub environment: EnvironmentConfig,
    /// Compose overlay locks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_docker_compose: Option<Vec<ExtraDockerComposeLock>>,
    /// The verifier block plus the recorded verify topology.
    pub verifier: VerifierLock,
    /// Regrade source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_trial: Option<HarborSourceTrialLock>,
}

impl ValidatedDocument for HarborTrialLock {
    fn validate(&self) -> Result<(), HarborFormatError> {
        // Shape and digest validation happen in the DTOs' `Deserialize`;
        // the pinned model carries no cross-field validators.
        Ok(())
    }
}

impl HarborTrialLock {
    /// The trial row's `task_content_hash`.
    pub fn task_content_hash(&self) -> &str {
        self.task.digest.content_hash()
    }

    /// The oracle's `lock=trial_lock.model_dump(mode="json",
    /// exclude_none=True)` column: `None` fields drop at
    /// every depth, empty lists and maps are kept. Infallible in practice —
    /// the DTOs serialize validated strings and finite numbers; a failure
    /// maps onto the invalid-document vocabulary.
    pub fn dump_exclude_none(&self) -> Result<Value, HarborFormatError> {
        serde_json::to_value(self).map_err(|_| HarborFormatError::InvalidDocument)
    }
}

/// Decode one bounded pinned Harbor job `config.json`.
pub fn read_job_config(reader: impl Read) -> Result<HarborJobConfig, HarborFormatError> {
    read_document(reader)
}

/// Decode one bounded pinned Harbor trial `lock.json`.
pub fn read_trial_lock(reader: impl Read) -> Result<HarborTrialLock, HarborFormatError> {
    read_document(reader)
}

/// Canonicalize a stored job `config` column value through the read-back
/// DTO (the changed-content comparison's remote side); invalid shapes fail
/// closed.
pub fn job_config_from_value(value: Value) -> Result<HarborJobConfig, HarborFormatError> {
    let config: HarborJobConfig =
        serde_json::from_value(value).map_err(|_| HarborFormatError::InvalidDocument)?;
    config.validate()?;
    Ok(config)
}

/// Canonicalize a stored trial `config` column value through the read-back
/// DTO (the changed-content comparison's remote side); invalid shapes fail
/// closed.
pub fn trial_config_from_value(value: Value) -> Result<HarborStoredTrialConfig, HarborFormatError> {
    let config: HarborStoredTrialConfig =
        serde_json::from_value(value).map_err(|_| HarborFormatError::InvalidDocument)?;
    config.validate()?;
    Ok(config)
}

/// Canonicalize a stored trial `lock` column value through the read-back DTO
/// (the changed-content comparison's remote side); invalid shapes fail
/// closed.
pub fn trial_lock_from_value(value: Value) -> Result<HarborTrialLock, HarborFormatError> {
    let lock: HarborTrialLock =
        serde_json::from_value(value).map_err(|_| HarborFormatError::InvalidDocument)?;
    lock.validate()?;
    Ok(lock)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::model::core::harbor_format::MAX_RESULT_BYTES;

    const DIGEST: &str = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    /// The job `config.json` shape the native export writes (full blocks with
    /// explicit nulls, exactly the `HarborJobConfigProjection` serialization).
    fn export_job_config_json() -> Value {
        json!({
            "job_name": "my-profile",
            "n_attempts": 1,
            "agents": [{
                "name": "aiperf",
                "import_path": null,
                "model_name": null,
                "n_concurrent": null,
                "concurrency_group": null,
                "skills": [],
                "override_timeout_sec": null,
                "override_setup_timeout_sec": null,
                "max_timeout_sec": null,
                "resume_trajectory": false,
                "load_trajectory": null,
                "extra_allowed_hosts": [],
                "kwargs": {},
                "mcp_servers": []
            }],
            "tasks": [{
                "path": null,
                "git_url": null,
                "git_commit_id": null,
                "name": "org/task",
                "ref": null,
                "overwrite": false,
                "download_dir": null,
                "source": null
            }],
            "environment": {
                "type": null,
                "import_path": null,
                "force_build": false,
                "delete": false,
                "cpu_enforcement_policy": "auto",
                "memory_enforcement_policy": "auto",
                "override_cpus": null,
                "override_memory_mb": null,
                "override_storage_mb": null,
                "override_gpus": null,
                "override_tpu": null,
                "mounts": null,
                "extra_docker_compose": [],
                "kwargs": {},
                "extra_allowed_hosts": []
            },
            "verifier": {
                "override_timeout_sec": null,
                "max_timeout_sec": null,
                "disable": false
            }
        })
    }

    #[test]
    fn job_config_export_shape_dumps_exclude_defaults() {
        let config: HarborJobConfig =
            serde_json::from_value(export_job_config_json()).expect("export shape parses");
        config.validate().expect("export shape validates");
        assert_eq!(
            config.dump_exclude_defaults(),
            json!({
                "job_name": "my-profile",
                "agents": [{"name": "aiperf"}],
                "tasks": [{"name": "org/task"}],
                "environment": {"delete": false}
            })
        );
    }

    #[test]
    fn job_config_nondefault_fields_survive() {
        let mut document = export_job_config_json();
        document["n_attempts"] = json!(3);
        document["quiet"] = json!(true);
        document["retry"] = json!({"max_retries": 2});
        let config: HarborJobConfig = serde_json::from_value(document).expect("parses");
        config.validate().expect("validates");
        let dump = config.dump_exclude_defaults();
        assert_eq!(dump["n_attempts"], json!(3));
        assert_eq!(dump["quiet"], json!(true));
        assert_eq!(dump["retry"], json!({"max_retries": 2}));
    }

    #[test]
    fn job_config_retry_default_set_roundtrip() {
        // The pinned default exclude set is omitted from the dump; a custom
        // set is kept (sorted for determinism — the oracle's set order is
        // hash-dependent, so the comparison canonicalizes through this DTO).
        let mut document = export_job_config_json();
        document["retry"] = json!({"exclude_exceptions": ["ZuluError", "AlphaError"]});
        let config: HarborJobConfig = serde_json::from_value(document).expect("parses");
        let dump = config.dump_exclude_defaults();
        assert_eq!(
            dump["retry"]["exclude_exceptions"],
            json!(["AlphaError", "ZuluError"])
        );
    }

    #[test]
    fn job_config_rejects_unknown_fields() {
        let mut document = export_job_config_json();
        document["orchestrator"] = json!({});
        assert!(serde_json::from_value::<HarborJobConfig>(document).is_err());
    }

    #[test]
    fn job_config_rejects_zero_attempts() {
        let mut document = export_job_config_json();
        document["n_attempts"] = json!(0);
        let config: HarborJobConfig = serde_json::from_value(document).expect("parses");
        assert_eq!(config.validate(), Err(HarborFormatError::InvalidDocument));
    }

    #[test]
    fn task_source_validation_matches_oracle() {
        // Neither path nor name: rejected.
        let task = TaskConfig::default();
        assert_eq!(
            task.validate_source(),
            Err(HarborFormatError::InvalidDocument)
        );
        // Both: rejected (:419-421).
        let task = TaskConfig {
            path: Some("x".into()),
            name: Some("y".into()),
            ..TaskConfig::default()
        };
        assert_eq!(
            task.validate_source(),
            Err(HarborFormatError::InvalidDocument)
        );
        // ref without name: rejected (:423-424).
        let task = TaskConfig {
            path: Some("x".into()),
            r#ref: Some("latest".into()),
            ..TaskConfig::default()
        };
        assert_eq!(
            task.validate_source(),
            Err(HarborFormatError::InvalidDocument)
        );
        // git_commit_id without git_url: rejected (:426-427).
        let task = TaskConfig {
            path: Some("x".into()),
            git_commit_id: Some("abc".into()),
            ..TaskConfig::default()
        };
        assert_eq!(
            task.validate_source(),
            Err(HarborFormatError::InvalidDocument)
        );
        // name alone: accepted.
        let task = TaskConfig {
            name: Some("org/task".into()),
            r#ref: Some("latest".into()),
            ..TaskConfig::default()
        };
        assert_eq!(task.validate_source(), Ok(()));
    }

    #[test]
    fn source_job_validation_matches_oracle() {
        // hub requires job_id and forbids path.
        let source = SourceJobConfig {
            action: SourceJobAction::Regrade,
            r#type: SourceJobType::Hub,
            job_id: None,
            path: None,
        };
        assert_eq!(
            source.validate_source(),
            Err(HarborFormatError::InvalidDocument)
        );
        let source = SourceJobConfig {
            action: SourceJobAction::Regrade,
            r#type: SourceJobType::Hub,
            job_id: Some("id".into()),
            path: Some("p".into()),
        };
        assert_eq!(
            source.validate_source(),
            Err(HarborFormatError::InvalidDocument)
        );
        // local requires path (:352-353).
        let source = SourceJobConfig {
            action: SourceJobAction::Diff,
            r#type: SourceJobType::Local,
            job_id: None,
            path: None,
        };
        assert_eq!(
            source.validate_source(),
            Err(HarborFormatError::InvalidDocument)
        );
    }

    #[test]
    fn trial_config_canonicalizes_exclude_defaults_shape() {
        // The stored trial config column (exclude_defaults shape) parses with
        // defaults applied and re-dumps identically.
        let stored = json!({
            "task": {"name": "org/task"},
            "trial_name": "task__rep-0",
            "trials_dir": "redacted",
            "agent": {"name": "aiperf"},
            "environment": {"delete": false},
            "job_id": "6c643d10-3d3f-4c8a-9b4d-3b7d2f7f2b6f"
        });
        let config = trial_config_from_value(stored.clone()).expect("stored shape parses");
        assert_eq!(config.dump_exclude_defaults(), stored);
    }

    #[test]
    fn trial_config_from_strict_document_dumps() {
        // The full embedded config of a result.json (every field explicit)
        // converts and dumps to the oracle's exclude_defaults shape.
        let strict: super::super::HarborTrialConfig = serde_json::from_value(json!({
            "task": {
                "path": null,
                "git_url": null,
                "git_commit_id": null,
                "name": "org/task",
                "ref": null,
                "overwrite": false,
                "download_dir": null,
                "source": null
            },
            "trial_name": "task__rep-0",
            "trials_dir": "redacted",
            "install_only": false,
            "timeout_multiplier": 1.0,
            "agent_timeout_multiplier": null,
            "verifier_timeout_multiplier": null,
            "agent_setup_timeout_multiplier": null,
            "environment_build_timeout_multiplier": null,
            "agent": {
                "name": "aiperf",
                "import_path": null,
                "model_name": null,
                "n_concurrent": null,
                "concurrency_group": null,
                "skills": [],
                "override_timeout_sec": null,
                "override_setup_timeout_sec": null,
                "max_timeout_sec": null,
                "resume_trajectory": false,
                "load_trajectory": null,
                "extra_allowed_hosts": [],
                "kwargs": {},
                "mcp_servers": []
            },
            "user_agent": null,
            "environment": {
                "type": null,
                "import_path": null,
                "force_build": false,
                "delete": false,
                "cpu_enforcement_policy": "auto",
                "memory_enforcement_policy": "auto",
                "override_cpus": null,
                "override_memory_mb": null,
                "override_storage_mb": null,
                "override_gpus": null,
                "override_tpu": null,
                "mounts": null,
                "extra_docker_compose": [],
                "kwargs": {},
                "extra_allowed_hosts": []
            },
            "verifier": {
                "override_timeout_sec": null,
                "max_timeout_sec": null,
                "disable": false
            },
            "artifacts": [],
            "extra_instruction_paths": [],
            "extra_instructions": [],
            "job_id": "6c643d10-3d3f-4c8a-9b4d-3b7d2f7f2b6f",
            "source_trial": null
        }))
        .expect("strict trial config parses");
        let upload = HarborStoredTrialConfig::from(&strict);
        assert_eq!(
            upload.dump_exclude_defaults(),
            json!({
                "task": {"name": "org/task"},
                "trial_name": "task__rep-0",
                "trials_dir": "redacted",
                "agent": {"name": "aiperf"},
                "environment": {"delete": false},
                "job_id": "6c643d10-3d3f-4c8a-9b4d-3b7d2f7f2b6f"
            })
        );
    }

    #[test]
    fn override_cpus_collapses_whole_floats() {
        // `normalize_cpus`: 2.0 dumps as 2.
        let environment = EnvironmentConfig {
            override_cpus: Some(finite(2.0)),
            override_memory_mb: Some(4096),
            ..EnvironmentConfig::default()
        };
        let dump = environment.dump_exclude_defaults();
        assert_eq!(dump["override_cpus"], json!(2));
        assert_eq!(dump["override_memory_mb"], json!(4096));
        let environment = EnvironmentConfig {
            override_cpus: Some(finite(2.5)),
            ..EnvironmentConfig::default()
        };
        assert_eq!(
            environment.dump_exclude_defaults()["override_cpus"],
            json!(2.5)
        );
    }

    fn export_lock_json() -> Value {
        json!({
            "schema_version": 2,
            "task": {"name": "org/task", "type": "package", "digest": DIGEST},
            "install_only": false,
            "timeout_multiplier": 1.0,
            "agent": {
                "name": "aiperf",
                "import_path": null,
                "model_name": null,
                "n_concurrent": null,
                "concurrency_group": null,
                "skills": [],
                "override_timeout_sec": null,
                "override_setup_timeout_sec": null,
                "max_timeout_sec": null,
                "resume_trajectory": false,
                "load_trajectory": null,
                "extra_allowed_hosts": [],
                "kwargs": {},
                "mcp_servers": []
            },
            "environment": {
                "type": null,
                "import_path": null,
                "force_build": false,
                "delete": false,
                "cpu_enforcement_policy": "auto",
                "memory_enforcement_policy": "auto",
                "override_cpus": null,
                "override_memory_mb": null,
                "override_storage_mb": null,
                "override_gpus": null,
                "override_tpu": null,
                "mounts": null,
                "extra_docker_compose": [],
                "kwargs": {},
                "extra_allowed_hosts": []
            },
            "verifier": {
                "override_timeout_sec": null,
                "max_timeout_sec": null,
                "disable": false,
                "environment_mode": "separate"
            }
        })
    }

    #[test]
    fn lock_parses_and_dumps_exclude_none() {
        let lock: HarborTrialLock =
            serde_json::from_value(export_lock_json()).expect("export lock parses");
        assert_eq!(
            lock.task_content_hash(),
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        );
        let dump = lock.dump_exclude_none().expect("dump is infallible here");
        // exclude_none keeps explicit structure: empty lists/maps and false
        // bools stay, `None` fields drop, `environment_mode` survives.
        assert_eq!(
            dump,
            json!({
                "schema_version": 2,
                "task": {"name": "org/task", "type": "package", "digest": DIGEST},
                "install_only": false,
                "timeout_multiplier": 1.0,
                "agent": {
                    "name": "aiperf",
                    "skip_model_parsing": false,
                    "skills": [],
                    "resume_trajectory": false,
                    "extra_allowed_hosts": [],
                    "include_logs": [],
                    "exclude_logs": [],
                    "kwargs": {},
                    "env": {},
                    "mcp_servers": []
                },
                "bridge_inputs": {},
                "skills": [],
                "environment": {
                    "force_build": false,
                    "delete": false,
                    "stream": false,
                    "cpu_enforcement_policy": "auto",
                    "memory_enforcement_policy": "auto",
                    "extra_docker_compose": [],
                    "env": {},
                    "kwargs": {},
                    "extra_allowed_hosts": []
                },
                "verifier": {
                    "include_logs": [],
                    "exclude_logs": [],
                    "env": {},
                    "kwargs": {},
                    "disable": false,
                    "extra_allowed_hosts": [],
                    "environment_mode": "separate"
                }
            })
        );
        // The remote-side canonicalizer round-trips the dump.
        let reparsed = trial_lock_from_value(dump.clone()).expect("dump reparses");
        assert_eq!(reparsed.dump_exclude_none().expect("redump"), dump);
    }

    #[test]
    fn lock_rejects_bad_digests() {
        for bad in [
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "sha256:0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef",
            "sha256:abc",
            "md5:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        ] {
            let mut document = export_lock_json();
            document["task"]["digest"] = json!(bad);
            assert!(
                serde_json::from_value::<HarborTrialLock>(document).is_err(),
                "digest {bad} must be rejected"
            );
        }
    }

    #[test]
    fn lock_rejects_unknown_fields() {
        let mut document = export_lock_json();
        document["harbor"] = json!({});
        assert!(serde_json::from_value::<HarborTrialLock>(document).is_err());
    }

    #[test]
    fn read_job_config_is_bounded() {
        let oversized = vec![b' '; MAX_RESULT_BYTES + 1];
        assert_eq!(
            read_job_config(&oversized[..]),
            Err(HarborFormatError::TooLarge)
        );
        let document = serde_json::to_vec(&export_job_config_json()).expect("serialize");
        read_job_config(&document[..]).expect("export config reads");
    }

    #[test]
    fn read_trial_lock_is_bounded() {
        let oversized = vec![b' '; MAX_RESULT_BYTES + 1];
        assert_eq!(
            read_trial_lock(&oversized[..]),
            Err(HarborFormatError::TooLarge)
        );
        let document = serde_json::to_vec(&export_lock_json()).expect("serialize");
        read_trial_lock(&document[..]).expect("export lock reads");
    }

    #[test]
    fn foreign_lock_with_lock_lists_roundtrips() {
        let mut document = export_lock_json();
        document["extra_instructions"] = json!([{"path": null, "digest": DIGEST}]);
        document["skills"] = json!([{
            "name": "skill",
            "source": "/skills/skill",
            "digest": DIGEST
        }]);
        document["extra_docker_compose"] = json!([{"path": "compose.yml", "digest": DIGEST}]);
        let lock: HarborTrialLock = serde_json::from_value(document).expect("foreign lock parses");
        let dump = lock.dump_exclude_none().expect("dump");
        // `path: null` drops under exclude_none; present digests stay.
        assert_eq!(dump["extra_instructions"], json!([{"digest": DIGEST}]));
        assert_eq!(dump["skills"][0]["name"], json!("skill"));
        assert_eq!(
            dump["extra_docker_compose"],
            json!([{"path": "compose.yml", "digest": DIGEST}])
        );
    }
}
