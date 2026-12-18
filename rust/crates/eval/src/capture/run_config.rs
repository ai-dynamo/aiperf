// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict eval run authoring: `aiperf.eval/1` retains current-time Docker
//! semantics; `aiperf.eval/2` adds ready-time budgets and explicit Kubernetes.
//!
//! Supported shapes: the Docker-free `dataset.kind: instruction` with
//! `agent.kind: native` and `preset: echo`; `dataset.kind: harbor` over an
//! existing `harbor-dataset-lock-v1` lock, the `aiperf-shell-v1` /
//! `aiperf-shell-editor-v1` presets and the `sandbox:` section (`verify`,
//! `verifier_egress`); Harbor **suites** with several locked members, several
//! endpoint profiles and the `run:` section (repetitions, interleaved order,
//! seed, retries, pool sizes), run by the suite scheduler
//! (`crate::runs::scheduler::`). A Harbor document with one member, one
//! profile and no `run:` section is a single trial. Local and pinned-Git
//! packages and command-only external agents (an omitted command uses the
//! package's installed agent) are supported. The external keyless model
//! binding is optional; when absent there is no endpoint profile or model
//! request plane. The DTO is strict: unsupported
//! sections and combinations are refused, never silently narrowed.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::model::wire::budget::{BudgetPolicy, BudgetSource, ResolvedBudgets};
use crate::model::wire::policy::{VerifierEgress, VerifyMode};
use crate::model::wire::trial::identity::is_safe_path_segment;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

mod environment;

/// The schema tag every `aiperf.eval/1` document carries.
pub const EVAL_SCHEMA_ID: &str = "aiperf.eval/1";

/// Ready-time budgets and explicit Kubernetes task placement.
pub const EVAL_SCHEMA_V2_ID: &str = "aiperf.eval/2";

/// The parsed and statically validated `aiperf.eval/1` or `aiperf.eval/2` document.
/// Serialization is a safe persistence view; execution retains original phase values.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunConfig {
    /// Schema tag; must equal [`EVAL_SCHEMA_ID`] or [`EVAL_SCHEMA_V2_ID`].
    pub schema: String,
    /// The strict instruction, Harbor-lock, local or pinned-Git task source.
    pub dataset: DatasetConfig,
    /// Endpoint profiles by run-local id: none for command-only external
    /// agents, one for native single trials or keyless external agents,
    /// and one or more (the A/B arms) for a Harbor suite.
    #[serde(default)]
    pub endpoint_profiles: BTreeMap<String, EndpointProfileConfig>,
    /// A native preset or an external command with optional model binding.
    pub agent: AgentConfig,
    /// Run-level verifier environment overrides, resolved only for task execution.
    #[serde(default, skip_serializing_if = "VerifierConfig::is_empty")]
    pub verifier: VerifierConfig,
    /// Explicit CLI env-file values; never serialized into plans or published inputs.
    #[serde(skip)]
    pub task_environment: BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>,
    /// The task sandbox. Required for Harbor/local/Git packages and refused for
    /// the environment-free instruction dataset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox: Option<SandboxConfig>,
    /// The suite section: repetitions, order, retries and pools. Its
    /// presence makes a Harbor document a suite even with one member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<RunConfig>,
    /// The capture section: the native client raw-capture lane.
    /// Absent means no raw capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture: Option<CaptureConfig>,
}

/// Run-level verifier settings, merged after the task's verifier environment.
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierConfig {
    /// Literal or Harbor whole-value host environment templates.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "environment::serialize"
    )]
    pub env: BTreeMap<String, String>,
}

impl VerifierConfig {
    fn is_empty(&self) -> bool {
        self.env.is_empty()
    }
}

/// The capture section.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureConfig {
    /// The client raw-capture lane: the native trial's
    /// request plane retains settled exchanges and the trial publishes
    /// `raw.jsonl` beside `records.jsonl`, labelled `client_capture`
    /// on `trial.json`. The lane sits off the request route — a writer
    /// fault is labelled `partial` and never voids the score. Ordinary native
    /// wire requests survive a mid-flight abort as counted request-only rows,
    /// labelled `partial(exchange_incomplete)`; confirmed cancellation projects
    /// a typed raw error while metadata remains metric-ingest-derived. Missing
    /// payloads are explicit `rows_skipped` with `partial(payload_missing)`.
    ///
    /// Three states: absent enables supported native eval capture, `false`
    /// is an explicit off recorded in `plan.json`, and `true` explicitly enables
    /// it. Memory/hot-path measurements remain unproven; this default does not
    /// claim performance parity. Native trials only: an external agent's
    /// model client runs inside the task container, off this plane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<bool>,
}

impl CaptureConfig {
    /// Whether the trial's client raw-capture lane is enabled. Absent
    /// resolves to the supported native eval default; explicit `false` stays off.
    pub fn is_raw_enabled(&self) -> bool {
        self.raw.unwrap_or(RAW_CAPTURE_DEFAULT)
    }
}

/// Supported native eval capture is on by default; non-eval defaults are separate.
/// Memory and hot-path measurements remain unproven (operator default-on decision).
pub const RAW_CAPTURE_DEFAULT: bool = true;

/// The dataset section, strictly tagged by `kind`: instruction, local, Git,
/// locked Harbor, or live Open Lab overlay tasks.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DatasetConfig {
    /// One ordinary task directory, resolved relative to the configuration file.
    Local {
        /// Path to the task directory.
        path: PathBuf,
    },
    /// One ordinary task package at an immutable Git commit.
    Git {
        /// Repository URL or local repository path (relative to the configuration file).
        repository: String,
        /// Full 40- or 64-hex immutable commit identifier; authored case is preserved.
        revision: String,
        /// Repository-relative task directory or task.toml path.
        path: String,
    },
    /// One inline instruction task.
    Instruction {
        /// The task instruction text.
        instruction: String,
    },
    /// Live Open Lab overlay tasks, executed by the native ToolLoop and
    /// shared trial lifecycle; recordings never control the agent.
    Openlab {
        /// Retained overlay root, relative to the configuration file.
        overlay: PathBuf,
        /// Exact suite-local live task ids, in authored order.
        tasks: Vec<String>,
    },
    /// Members of an existing executable V1 or acquired-subset V2 Harbor lock.
    /// Locked sources are re-acquired and verified; binding never resolves new
    /// release membership. V2 task names must match its ordered acquired members.
    Harbor {
        /// The existing executable lock file.
        lock: PathBuf,
        /// Exact locked task-repository URL to local Git repository mappings
        /// (`aiperf eval dataset`'s `--repository URL=PATH` mappings).
        #[serde(default)]
        repositories: BTreeMap<String, PathBuf>,
        /// Explicitly allow network Git fetching at the exact locked commits.
        #[serde(default)]
        fetch: bool,
        /// Optional positive aggregate byte budget; absent means no policy ceiling.
        #[serde(default = "default_source_byte_budget")]
        max_source_bytes: u64,
        /// Optional positive aggregate entry budget; absent means no policy ceiling.
        #[serde(default = "default_source_entry_budget")]
        max_source_entries: usize,
        /// Task identity disclosure in shareable reports and Harbor exports.
        /// Private by default; public is an explicit author or catalog marking.
        #[serde(default, skip_serializing_if = "DatasetVisibility::is_private")]
        visibility: DatasetVisibility,
        /// Ordered selected member names, without a policy count ceiling; a V1
        /// name selects every matching lock member and V2 names match its
        /// acquired selection. One name without a `run:` section is a single
        /// trial; more use the suite scheduler.
        tasks: Vec<String>,
        /// Exact existing lock ordinals when names cannot represent a sampled
        /// subset. Every ordinal must match a selected name at lock binding.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selected_ordinals: Option<Vec<u32>>,
    },
}

const fn default_source_byte_budget() -> u64 {
    u64::MAX
}

const fn default_source_entry_budget() -> usize {
    usize::MAX
}

/// Whether task identities may appear verbatim in shareable artifacts.
/// This disclosure policy does not affect score comparability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetVisibility {
    /// Task identities are rendered as run-keyed hashes.
    #[default]
    Private,
    /// Task identities are public and may be printed verbatim.
    Public,
}

impl DatasetVisibility {
    fn is_private(&self) -> bool {
        *self == Self::Private
    }
}

/// The dataset kinds, for diagnostics and plan output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetKind {
    /// One local task directory.
    Local,
    /// One pinned Git task package.
    Git,
    /// One inline instruction task.
    Instruction,
    /// Live Open Lab overlay tasks.
    Openlab,
    /// One Harbor lock member.
    Harbor,
}

impl DatasetConfig {
    /// This dataset's kind.
    pub fn kind(&self) -> DatasetKind {
        match self {
            Self::Local { .. } => DatasetKind::Local,
            Self::Git { .. } => DatasetKind::Git,
            Self::Instruction { .. } => DatasetKind::Instruction,
            Self::Openlab { .. } => DatasetKind::Openlab,
            Self::Harbor { .. } => DatasetKind::Harbor,
        }
    }
}

/// The sandbox section: how a frozen trial is verified and
/// what network the verifier gets. The agent phase always runs the task's
/// authored network policy; a keyless external agent (`agent.kind:
/// external`) additionally requires that policy to be public.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxConfig {
    /// Explicit ordered Harbor Compose overlays, relative to the configuration file.
    /// Captured bytes are layered after the task's own Compose document.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_docker_compose: Vec<PathBuf>,
    /// Build the authored environment even when Harbor declares a prebuilt image.
    #[serde(default, skip_serializing_if = "is_false")]
    pub force_build: bool,
    /// Explicit Docker image override for a local or Git task (resolved to an image ID).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Absolute task workdir override for a local or Git task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workdir: Option<String>,
    /// Explicit Kubernetes placement; admitted only under `aiperf.eval/2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kubernetes: Option<KubernetesSandboxConfig>,
    /// Task backend; Auto retains its existing Docker resolution.
    #[serde(default, skip_serializing_if = "SandboxBackend::is_auto")]
    pub backend: SandboxBackend,
    /// Verification mode; authored Harbor shared/separate behavior by default.
    #[serde(default)]
    pub verify: VerifyMode,
    /// The verifier's network mode; `authored` (the task's own policy, as
    /// Harbor runs it) by default.
    #[serde(default)]
    pub verifier_egress: VerifierEgress,
    /// The `images.jsonl` ledger: package-wide `aiperf.eval.image/2` rows
    /// and explicit `aiperf.eval.image/3` authored-ordinal rows, written by
    /// `aiperf eval images`, read by `eval run` and `eval eligibility`.
    /// Relative to the configuration file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_ledger: Option<PathBuf>,
    /// The effective eval source-cache root of a lazy (per-trial) shortcut
    /// run, which authors no image ledger to record it through. Resume
    /// rebinds locked sources from it instead of the environment default
    /// cache. Relative to the configuration file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_cache: Option<PathBuf>,
    /// The run's offline image posture: image acquisition is daemon-local
    /// only, and a confirmed local miss is an offline-labeled refusal. A
    /// shortcut `--offline` run stamps it explicitly; a document may also
    /// author it directly with the same effect — a fresh run binds it and
    /// resume/regrade restore exactly this policy. Absent means ordinary
    /// online acquisition. This is deliberately explicit — `dataset.fetch`
    /// governs source acquisition and defaults to false, so it cannot stand
    /// in for the image policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offline_images: Option<bool>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// The supported task sandbox backends. Host-local execution is retired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxBackend {
    /// Select Docker for ordinary task directories.
    #[default]
    Auto,
    /// Explicit Docker selection.
    Docker,
    /// Explicit Kubernetes task pods, without a Docker fallback.
    Kubernetes,
}

/// Foreground Kubernetes placement. Authentication remains in the trusted CLI.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KubernetesSandboxConfig {
    /// Exact kubeconfig context; never the ambient current context.
    pub context: String,
    /// Existing user workload namespace; never created implicitly.
    pub namespace: String,
    /// Immutable init image and static helper binary identity.
    pub helper: crate::model::wire::image::HelperImageIdentity,
    /// Explicit prepared registry-image manifest, relative to the config file.
    pub prepared_images: PathBuf,
    /// Explicit namespace-local kubelet credentials for both task and helper pulls.
    /// Empty retains ServiceAccount defaults; no Secret bytes enter task containers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_pull_secrets: Vec<String>,
    /// Admitted digest-pinned DinD image identity for the privileged Harbor
    /// Compose profile. Absent: a Compose task topology is refused at
    /// admission, never silently flattened to a single container. No unpinned
    /// default exists and nothing is pulled or published implicitly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dind_image: Option<crate::model::wire::image::RegistryImageIdentity>,
    /// Lazy publication of the selected task images this run needs.
    ///
    /// Absent (the default): every selected task must already have an entry in
    /// `prepared_images`, and a missing one is refused. Present: a selected
    /// task with no entry is acquired locally and published now, and the entry
    /// is appended to `prepared_images` before the run starts — so a resumed
    /// run reuses it instead of publishing again, and the manifest the run
    /// reads is always the one it just wrote.
    ///
    /// Publication is an external effect, so it is never implicit: the
    /// repository and the credential are named here, and nothing is pulled or
    /// pushed unless this section is authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_publication: Option<ImagePublicationConfig>,
}

/// Explicit lazy task-image publication for a Kubernetes run.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ImagePublicationConfig {
    /// Registry host and repository path, without tag or scheme. Each task's
    /// reference is `<repository>:pkg-<normalized package digest>-<os>-<arch>`.
    pub repository: String,
    /// Explicit Docker `auths` document the push authenticates with, relative
    /// to the config file. A path, never a credential value.
    pub credentials: PathBuf,
}

impl ImagePublicationConfig {
    /// Validates the repository and credential path without reading either.
    pub fn validate(&self) -> Result<(), EvalRunConfigError> {
        let unsupported = |message: &str| EvalRunConfigError::Unsupported(message.to_owned());
        // A colon is legal in the host (a registry port) but never in the final
        // path segment, where it would be a tag this command does not honor.
        let tagged = self
            .repository
            .rsplit('/')
            .next()
            .is_some_and(|segment| segment.contains(':'));
        if self.repository.is_empty()
            || self.repository.trim() != self.repository
            || self.repository.chars().any(char::is_control)
            || self.repository.contains("://")
            || self.repository.contains('@')
            || tagged
        {
            return Err(unsupported(
                "sandbox.kubernetes.image_publication.repository must be a registry host and \
                 repository path, without a scheme, tag or credential",
            ));
        }
        if self.credentials.as_os_str().is_empty() {
            return Err(unsupported(
                "sandbox.kubernetes.image_publication.credentials must name the Docker auths \
                 document the push authenticates with",
            ));
        }
        Ok(())
    }
}

impl KubernetesSandboxConfig {
    /// Validates syntax and immutable identities without contacting a cluster.
    pub fn validate(&self) -> Result<(), EvalRunConfigError> {
        let unsupported = |message: &str| EvalRunConfigError::Unsupported(message.to_owned());
        if self.context.is_empty()
            || self.context.trim() != self.context
            || self.context.chars().any(char::is_control)
        {
            return Err(unsupported(
                "sandbox.kubernetes.context must name an explicit kubeconfig context",
            ));
        }
        if !crate::model::wire::image::image_pull_secrets_are_valid(&self.image_pull_secrets) {
            return Err(unsupported(
                "sandbox.kubernetes.image_pull_secrets must be unique namespace-local Secret names",
            ));
        }
        let namespace = self.namespace.as_bytes();
        if namespace.is_empty()
            || namespace.len() > 63
            || !namespace[0].is_ascii_lowercase() && !namespace[0].is_ascii_digit()
            || !namespace[namespace.len() - 1].is_ascii_alphanumeric()
            || !namespace
                .iter()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
            || matches!(
                self.namespace.as_str(),
                "default" | "dynamo-system" | "kube-system" | "kube-public" | "kube-node-lease"
            )
            || self.namespace.starts_with("kube-")
        {
            return Err(unsupported(
                "sandbox.kubernetes.namespace must be an explicit, non-protected user namespace (DNS label)",
            ));
        }
        if self.prepared_images.as_os_str().is_empty() {
            return Err(unsupported(
                "sandbox.kubernetes.prepared_images must name an explicit registry-image manifest; no build or push is implicit",
            ));
        }
        self.helper.validate().map_err(|error| {
            EvalRunConfigError::Unsupported(format!("sandbox.kubernetes.helper: {error}"))
        })?;
        if let Some(dind_image) = &self.dind_image {
            dind_image.validate().map_err(|error| {
                EvalRunConfigError::Unsupported(format!("sandbox.kubernetes.dind_image: {error}"))
            })?;
        }
        if let Some(publication) = &self.image_publication {
            publication.validate()?;
        }
        Ok(())
    }

    /// Refuses unknown contexts before client creation; never selects a fallback.
    pub fn validate_context_names<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<(), EvalRunConfigError> {
        self.validate()?;
        if names.into_iter().any(|name| name == self.context) {
            Ok(())
        } else {
            Err(EvalRunConfigError::Unsupported("sandbox.kubernetes.context is absent from kubeconfig; no current-context or Docker fallback is permitted".to_owned()))
        }
    }
}

impl SandboxBackend {
    fn is_auto(&self) -> bool {
        *self == Self::Auto
    }
}

/// One endpoint profile entry. The field set is a subset of the
/// existing endpoint profile schema the entries lower to.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EndpointProfileConfig {
    /// Canonical streamed agent endpoint: `chat`, `responses`, or `messages`.
    #[serde(rename = "type", default = "default_endpoint_id")]
    pub endpoint_id: String,
    /// Ordered endpoint base URLs.
    pub urls: Vec<String>,
    /// Effective wire model.
    pub model: String,
    /// Response framing: Chat supports SSE or ordinary JSON; other agent
    /// dialects require their modeled streaming lifecycle.
    pub streaming: bool,
    /// Use max_tokens instead of max_completion_tokens when a cap is authored.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub use_legacy_max_tokens: bool,
    /// Environment variable holding the endpoint credential. Only the name is
    /// configured; the value is read from the worker's environment at run time
    /// and never enters the run directory.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Explicit Messages credential mode; absent retains API-key auth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_type: Option<aiperf_core::model::exchange::endpoint::EndpointAuthType>,
    /// Host environment variable holding the Messages bearer token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bearer_token_env: Option<String>,
    /// Environment-backed provider headers; only names enter artifacts.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers_env: BTreeMap<String, String>,
    /// Explicit provider request path (for example `/responses` for Codex).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Endpoint-level extra body fields, merged as the endpoint formatter
    /// merges them.
    #[serde(default)]
    pub extra: Option<Map<String, Value>>,
    /// The profile's model concurrency in a suite: live Agent stages on this
    /// profile (a scheduler-owned permit pool). Unbounded beyond
    /// the trials pool when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
}

fn default_endpoint_id() -> String {
    "chat".to_owned()
}

/// The agent section. `kind` selects which fields apply: `native` takes
/// `preset`, `limits` (with `model_calls`), `sampling` and `delegation`;
/// `external` takes `command`, `model_binding` and `limits.wall_time_seconds`.
/// [`AgentConfig::native`] and [`AgentConfig::external`] are the validated
/// views; [`EvalRunConfig::validate`] refuses every field the kind does not
/// take.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AgentConfig {
    /// Run-level task command environment overrides; values are not model credentials.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "environment::serialize"
    )]
    pub env: BTreeMap<String, String>,
    /// Agent kind: the native ToolLoop runner or an external command.
    pub kind: AgentKind,
    /// Preset id (`kind: native`; required there).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<AgentPreset>,
    /// Session limits.
    #[serde(default)]
    pub limits: LimitsConfig,
    /// Sampling policy (`kind: native`; required there). Each field must be
    /// authored, with null selecting the server default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingConfig>,
    /// Delegation policy; absent disables the built-in `delegate` tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delegation: Option<DelegationConfig>,
    /// The external agent's argv (`kind: external`); absent uses the package's installed agent. It runs
    /// inside the trial's task container (on the task's authored agent
    /// network, which the keyless binding requires to be public) as one
    /// exec, in the task workdir, as the task's agent user.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<Vec<String>>,
    /// The external agent's keyless model binding file (`kind: external`;
    /// optional; absent runs command-only): the versioned
    /// `[external_driver_binding]` runtime file
    /// (`crate::execution::task::binding`). Relative paths resolve against
    /// the configuration file's directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_binding: Option<PathBuf>,
    /// The external agent provider (`kind: external`): builds the installed
    /// third-party CLI's command, environment and transcript format. Absent
    /// runs the authored `command` (or the package's installed argv) exactly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ExternalAgentProvider>,
    /// Optional installed-provider version or channel (Harbor's `version`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// The most argv elements an external agent command may carry.
pub const MAX_EXTERNAL_COMMAND_ARGS: usize = 256;
/// The most bytes an external agent command may carry once encoded as the
/// one shell command it runs as
/// ([`crate::capture::shell::shell_command`]: `exec` and each
/// argument single-quoted, a `'` expanding to four bytes). The encoding is
/// one exec argument, so this stays well under Linux's 128 KiB
/// `MAX_ARG_STRLEN`: a valid argv never fails at exec.
pub const MAX_EXTERNAL_COMMAND_BYTES: usize = 64 * 1024;

/// A validated `kind: native` agent section.
#[derive(Clone, Copy, Debug)]
pub struct NativeAgent<'a> {
    /// The preset.
    pub preset: AgentPreset,
    /// Planned model calls (positive).
    pub model_calls: u32,
    /// The limits section.
    pub limits: &'a LimitsConfig,
    /// The sampling section.
    pub sampling: &'a SamplingConfig,
    /// The delegation section, when present.
    pub delegation: Option<&'a DelegationConfig>,
}

/// A validated `kind: external` agent section.
#[derive(Clone, Copy, Debug)]
pub struct ExternalAgent<'a> {
    /// The command argv (non-empty, bounded, no empty or NUL-bearing
    /// element).
    pub command: Option<&'a [String]>,
    /// The optional keyless model binding file; absent means command-only.
    pub model_binding: Option<&'a std::path::Path>,
    /// The wall-clock limit in seconds, when set; the task's
    /// `[agent].timeout_sec` otherwise.
    pub wall_time_seconds: Option<f64>,
    /// The external agent provider, when the command is built from the
    /// installed third-party CLI rather than authored argv.
    pub provider: Option<ExternalAgentProvider>,
    /// Authored installed-provider version or channel.
    pub version: Option<&'a str>,
}

impl AgentConfig {
    /// The native view: the kind is `native` and its required fields are
    /// present.
    pub fn native(&self) -> Result<NativeAgent<'_>, EvalRunConfigError> {
        let unsupported = |message: &str| EvalRunConfigError::Unsupported(message.to_owned());
        if self.kind != AgentKind::Native {
            return Err(unsupported(
                "agent.kind: external runs its own command; it has no native preset",
            ));
        }
        if self.command.is_some()
            || self.model_binding.is_some()
            || self.provider.is_some()
            || self.version.is_some()
        {
            return Err(unsupported(
                "agent.command, agent.model_binding, agent.provider and agent.version configure \
                 agent.kind: external; agent.kind: native runs a preset",
            ));
        }
        let preset = self
            .preset
            .ok_or_else(|| unsupported("agent.kind: native requires agent.preset"))?;
        // Harbor's Terminus-2 defaults to 1,000,000 episodes (turns) when max_turns
        // is absent (pinned bf991e49). The task's
        // agent timeout, resolved by eval-task timing, is the practical
        // stop. Explicitly authored caps remain recorded as-run policy.
        let model_calls = match (self.limits.model_calls, preset) {
            (Some(calls), _) => calls,
            (None, AgentPreset::AiperfShellV1 | AgentPreset::AiperfShellEditorV1) => {
                HARBOR_DEFAULT_MODEL_CALLS
            }
            (None, AgentPreset::Echo) => {
                return Err(unsupported(
                    "the echo preset requires agent.limits.model_calls",
                ));
            }
        };
        let sampling = self
            .sampling
            .as_ref()
            .ok_or_else(|| unsupported("agent.kind: native requires agent.sampling"))?;
        Ok(NativeAgent {
            preset,
            model_calls,
            limits: &self.limits,
            sampling,
            delegation: self.delegation.as_ref(),
        })
    }

    /// The external view: the kind is `external`, the command and binding
    /// are present and well formed, and no native-runner field is set (an
    /// external agent's model calls never pass through AIPerf, so the native
    /// runner's limits and sampling cannot apply).
    pub fn external(&self) -> Result<ExternalAgent<'_>, EvalRunConfigError> {
        let unsupported = |message: String| EvalRunConfigError::Unsupported(message);
        if self.kind != AgentKind::External {
            return Err(unsupported(
                "agent.kind: native runs a preset; it has no external command".to_owned(),
            ));
        }
        for (field, present) in [
            ("agent.preset", self.preset.is_some()),
            ("agent.sampling", self.sampling.is_some()),
            ("agent.delegation", self.delegation.is_some()),
            (
                "agent.limits.model_calls",
                self.limits.model_calls.is_some(),
            ),
            (
                "agent.limits.command_timeout_seconds",
                self.limits.command_timeout_seconds.is_some(),
            ),
            (
                "agent.limits.context_tokens",
                self.limits.context_tokens.is_some(),
            ),
            (
                "agent.limits.enable_summarize",
                self.limits.enable_summarize.is_some(),
            ),
            (
                "agent.limits.proactive_summarization_threshold",
                self.limits.proactive_summarization_threshold.is_some(),
            ),
            (
                "agent.limits.response_allocation_bytes",
                self.limits.response_allocation_bytes.is_some(),
            ),
            (
                "agent.limits.max_parallel_tool_calls",
                self.limits.max_parallel_tool_calls.is_some(),
            ),
        ] {
            if present {
                return Err(unsupported(format!(
                    "{field} configures the native runner; agent.kind: external runs its own \
                     command and takes only agent.limits.wall_time_seconds (AIPerf never sees \
                     an external agent's model calls)"
                )));
            }
        }
        let command = self.command.as_deref();
        if let Some(command) = command {
            if command.is_empty() || command.len() > MAX_EXTERNAL_COMMAND_ARGS {
                return Err(unsupported(format!(
                    "agent.command must hold 1..={MAX_EXTERNAL_COMMAND_ARGS} arguments"
                )));
            }
            if command
                .iter()
                .any(|argument| argument.is_empty() || argument.contains('\0'))
            {
                return Err(unsupported(
                    "agent.command arguments must be non-empty and free of NUL bytes".to_owned(),
                ));
            }
            if crate::capture::shell::shell_command(command).len() > MAX_EXTERNAL_COMMAND_BYTES {
                return Err(unsupported(format!(
                    "agent.command must encode to at most {MAX_EXTERNAL_COMMAND_BYTES} bytes as its \
                 shell command"
                )));
            }
        }
        let model_binding = self.model_binding.as_deref();
        if model_binding.is_some_and(|path| path.as_os_str().is_empty()) {
            return Err(unsupported(
                "agent.model_binding must name a file".to_owned(),
            ));
        }
        // A provider builds the installed CLI's command; an authored command
        // runs that argv exactly. The two are mutually exclusive.
        if self.provider.is_some() && command.is_some() {
            return Err(unsupported(
                "agent.provider builds the installed CLI's command; drop agent.command".to_owned(),
            ));
        }
        // A provider's endpoint is its own profile URL, not a keyless binding:
        // a model_binding would be silently ignored (the provider never reads
        // it), so the combination is refused rather than dropped.
        if self.provider.is_some() && model_binding.is_some() {
            return Err(unsupported(
                "agent.provider takes its endpoint from the profile, not agent.model_binding; \
                 drop agent.model_binding"
                    .to_owned(),
            ));
        }
        if let Some(version) = &self.version {
            if self.provider.is_none() {
                return Err(unsupported(
                    "agent.version requires an installed agent.provider".to_owned(),
                ));
            }
            if !crate::capture::provider_version::is_valid(version) {
                return Err(unsupported(
                    crate::capture::provider_version::validation_message("agent.version"),
                ));
            }
        }
        Ok(ExternalAgent {
            command,
            model_binding,
            wall_time_seconds: self.limits.wall_time_seconds,
            provider: self.provider,
            version: self.version.as_deref(),
        })
    }
}

/// The delegation section: enables the preset's built-in `delegate`
/// tool. A child runs the preset's program with the delegate call's
/// `instruction` as its task, under the minimum of the configured request
/// and the parent's remaining limits.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DelegationConfig {
    /// Maximum delegation depth below the root session (positive).
    pub max_depth: u32,
    /// Maximum simultaneously live children per session (positive).
    pub max_live: u32,
    /// Maximum children per session over its lifetime (positive).
    pub max_total: u32,
    /// Model calls each child requests (positive); a child's model calls
    /// charge its parent's `model_calls` budget.
    pub child_model_calls: u32,
}

/// The agent kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentKind {
    /// The native ToolLoop runner.
    Native,
    /// A third-party agent command run inside the trial's task container
    /// on the task's authored (necessarily public) agent network, its model
    /// endpoint bound by a keyless binding file.
    External,
}

/// The external agent provider (a `kind: external` agent whose command is
/// built from the installed third-party CLI, not authored argv).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExternalAgentProvider {
    /// OpenAI's Codex CLI (`codex exec --json`), reached over an
    /// OpenAI-compatible endpoint.
    Codex,
    /// Anthropic's Claude Code CLI (`claude --output-format=stream-json
    /// --print`), reached over an Anthropic-compatible endpoint.
    ClaudeCode,
    /// The Pi coding agent (`pi --print --mode json`), reached over a custom
    /// endpoint wired through its `models.json` `harbor-endpoint` provider.
    Pi,
}

impl ExternalAgentProvider {
    /// The configuration spelling.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::ClaudeCode => "claude-code",
            Self::Pi => "pi",
        }
    }
}

/// The preset ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentPreset {
    /// The deterministic environment-free echo loop (instruction datasets).
    Echo,
    /// The AIPerf shell agent preset, v1 (Harbor datasets).
    AiperfShellV1,
    /// The AIPerf shell agent preset with the `str_replace_editor` tool, v1 (Harbor datasets).
    AiperfShellEditorV1,
}

impl AgentPreset {
    /// The agent-model preset id.
    pub const fn id(self) -> aiperf_core::model::agent::spec::AgentPresetId {
        use aiperf_core::model::agent::spec::AgentPresetId;
        match self {
            Self::Echo => AgentPresetId::Echo,
            Self::AiperfShellV1 => AgentPresetId::AiperfShellV1,
            Self::AiperfShellEditorV1 => AgentPresetId::AiperfShellEditorV1,
        }
    }

    /// The configuration spelling.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Echo => "echo",
            Self::AiperfShellV1 => "aiperf-shell-v1",
            Self::AiperfShellEditorV1 => "aiperf-shell-editor-v1",
        }
    }
}

/// Harbor's first-party Terminus-2 default model-call ceiling (bf991e49).
/// The task wall budget is
/// the practical binding constraint, not a small harness-owned call cap.
pub const HARBOR_DEFAULT_MODEL_CALLS: u32 = 1_000_000;

/// The limits section. `model_calls` defaults to Harbor's model-call ceiling
/// for the aiperf-shell presets, is required for echo, and is refused for external agents.
/// Explicit overrides are preserved and disclosed in the plan/trajectory.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LimitsConfig {
    /// Planned model calls; the session's `num_turns` (`kind: native`).
    #[serde(default)]
    pub model_calls: Option<u32>,
    /// Wall-clock session limit in seconds (finite, positive when set). A
    /// Harbor task without one uses its `[agent].timeout_sec`.
    #[serde(default)]
    pub wall_time_seconds: Option<f64>,
    /// Per-command timeout in seconds (finite, positive when set); the preset
    /// default otherwise (60 s for the aiperf-shell presets).
    #[serde(default)]
    pub command_timeout_seconds: Option<f64>,
    /// Context-window size in tokens for the pre-issue projection and
    /// the summarization triggers (Harbor derives it from litellm model info;
    /// the native runner takes it explicitly).
    #[serde(default)]
    pub context_tokens: Option<u32>,
    /// Harbor terminus_2 `enable_summarize`: compact the history by
    /// summarization and continue on context overflow instead of stopping
    /// (the preset default otherwise — on for the aiperf-shell presets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_summarize: Option<bool>,
    /// Harbor terminus_2 `proactive_summarization_threshold`: with
    /// `context_tokens` set, compact proactively when the estimated free
    /// context drops below this many tokens; 0 disables the proactive
    /// trigger (the preset default otherwise — 8000 for the aiperf-shell
    /// presets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proactive_summarization_threshold: Option<u32>,
    /// Per-representation response allocation envelope in charged bytes,
    /// finite and positive. Raw/typed budgets each use this value (not RSS,
    /// tokens or cumulative history); absent uses the preset's sized guard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_allocation_bytes: Option<u32>,
    /// How many `Shared` tool calls one turn may run concurrently. Absent keeps
    /// the preset default of one, which reproduces the reference harness's
    /// strictly-sequential command semantics; a value above one is a deliberate
    /// capability the reference does not have, so it is a distinct
    /// comparability input rather than a free tuning knob.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_parallel_tool_calls: Option<u32>,
}

/// The sampling section.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingConfig {
    /// Authored temperature; explicit null uses the server default.
    #[serde(deserialize_with = "required_nullable")]
    pub temperature: Option<f64>,
    /// Authored output cap; explicit null omits the request cap.
    #[serde(deserialize_with = "required_nullable")]
    pub max_output_tokens: Option<u32>,
}

// A deserialize_with field has no implicit Option default: missing refuses,
// while an authored null is preserved as None.
fn required_nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

/// The most endpoint profiles (A/B arms) one suite compares.
pub const MAX_ENDPOINT_PROFILES: usize = 16;
/// The suite section (`run:`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    /// Repetitions of every (task, profile) trial; 1 by default.
    #[serde(default = "default_repetitions")]
    pub repetitions: u32,
    /// The repetition order; `interleaved` is the only order.
    #[serde(default)]
    pub order: RunOrder,
    /// Seeds the deterministic task shuffle.
    #[serde(default)]
    pub seed: u64,
    /// Infrastructure retry policy.
    #[serde(default)]
    pub retry: RetryConfig,
    /// Pool sizes.
    #[serde(default)]
    pub concurrency: ConcurrencyConfig,
    /// Versioned provision/execution charging policy (`aiperf.eval/2` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budgets: Option<BudgetConfig>,
    /// Harbor phase timeout scaling; absent preserves existing task budgets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_multipliers: Option<TimeoutMultipliers>,
}

/// Harbor's global timeout multiplier and independent phase overrides.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TimeoutMultipliers {
    /// Fallback multiplier for every phase; one when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub general: Option<f64>,
    /// Agent execution override, replacing rather than multiplying the global value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<f64>,
    /// Verifier execution override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<f64>,
    /// Installed-agent setup override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_setup: Option<f64>,
    /// Environment build override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_build: Option<f64>,
}

impl TimeoutMultipliers {
    /// Reject nonfinite authored values; finite nonpositive factors expire the phase.
    pub fn validate(&self) -> Result<(), EvalRunConfigError> {
        if [
            self.general,
            self.agent,
            self.verifier,
            self.agent_setup,
            self.environment_build,
        ]
        .into_iter()
        .flatten()
        .any(|value| !value.is_finite())
        {
            return Err(EvalRunConfigError::InvalidNumber(
                "timeout multipliers must be finite".into(),
            ));
        }
        Ok(())
    }

    /// Scale a resolved base by a phase override or the global fallback.
    pub fn scale(
        &self,
        base: std::time::Duration,
        phase: Option<f64>,
    ) -> Result<std::time::Duration, EvalRunConfigError> {
        self.validate()?;
        let factor = phase.or(self.general).unwrap_or(1.0);
        if !factor.is_finite() {
            return Err(EvalRunConfigError::InvalidNumber(
                "timeout multipliers must be finite".into(),
            ));
        }
        if factor <= 0.0 {
            return Ok(std::time::Duration::ZERO);
        }
        let seconds = base.as_secs_f64() * factor;
        if !seconds.is_finite() {
            return Err(EvalRunConfigError::InvalidNumber(
                "scaled timeout must be finite".into(),
            ));
        }
        // asyncio.wait_for cancels a fresh phase coroutine before executing
        // it when its timeout is nonpositive. Zero is expired, never untimed.
        std::time::Duration::try_from_secs_f64(seconds.max(0.0)).map_err(|_| {
            EvalRunConfigError::InvalidNumber(
                "scaled timeout must be a representable duration".into(),
            )
        })
    }
}

/// Optional overrides. Omitted ready-time bounds use task startup allowance,
/// or 600 seconds when absent, never a shorter cumulative cap.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetConfig {
    /// Explicit policy; omitted under the new schema means `ready_v2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<BudgetPolicy>,
    /// Separate quota/scheduler admission allowance in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admission_wait_seconds: Option<f64>,
    /// Agent environment startup allowance, excluding setup/harness preparation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_provision_seconds: Option<f64>,
    /// Fresh-verifier startup allowance, excluding patch/test staging and execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_provision_seconds: Option<f64>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            repetitions: default_repetitions(),
            order: RunOrder::default(),
            seed: 0,
            retry: RetryConfig::default(),
            concurrency: ConcurrencyConfig::default(),
            budgets: None,
            timeout_multipliers: None,
        }
    }
}

fn default_repetitions() -> u32 {
    1
}

/// The repetition order: `(repetition, shuffled(task; seed), endpoint
/// profile)`, so profiles interleave task by task. The suite scheduler
/// (`crate::runs::scheduler::plan::repetition_order`) always derives this exact order
/// from `repetitions` and `seed`; with a single variant the field records the
/// only legal value rather than selecting among behaviors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunOrder {
    /// Repetition-major, seeded task shuffle, then every profile.
    #[default]
    Interleaved,
}

/// The infrastructure retry policy.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RetryConfig {
    /// Executions one trial may consume (the first plus its retries,
    /// verify-only reruns included); 3 by default.
    #[serde(default = "default_max_trials")]
    pub max_trials: u32,
    /// Physical tries within one logical model call, including the first; separate
    /// from whole-trial reruns. Finite and positive; three by default.
    #[serde(default = "default_model_call_max_attempts")]
    pub model_call_max_attempts: std::num::NonZeroU32,
}

fn default_model_call_max_attempts() -> std::num::NonZeroU32 {
    // Three physical tries matches the finite call-entrypoint bound, not a
    // claim of identical Harbor scheduling or a nested wire-request ceiling.
    std::num::NonZeroU32::new(3).unwrap_or(std::num::NonZeroU32::MIN)
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_trials: default_max_trials(),
            model_call_max_attempts: default_model_call_max_attempts(),
        }
    }
}

fn default_max_trials() -> u32 {
    3
}

/// The scheduler's pools.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ConcurrencyConfig {
    /// Concurrent trials (the worker pool): `auto` is
    /// `min(⌊0.75·cores⌋, 24, ⌊memory / 4 GiB⌋)`, at least 1.
    #[serde(default)]
    pub trials: PoolSize,
    /// Concurrent verifications, a separate pool; `auto` equals the resolved
    /// trials pool.
    #[serde(default)]
    pub verifiers: PoolSize,
    /// Concurrent image builds and environment opens; 8 by default.
    #[serde(default = "default_docker_ops")]
    pub docker_ops: u32,
}

impl Default for ConcurrencyConfig {
    fn default() -> Self {
        Self {
            trials: PoolSize::Auto,
            verifiers: PoolSize::Auto,
            docker_ops: default_docker_ops(),
        }
    }
}

fn default_docker_ops() -> u32 {
    8
}

/// A pool size: `auto` or an explicit positive count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PoolSize {
    /// Sized from the host.
    #[default]
    Auto,
    /// An explicit positive size.
    Fixed(u32),
}

impl Serialize for PoolSize {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Fixed(size) => serializer.serialize_u32(*size),
        }
    }
}

impl<'de> Deserialize<'de> for PoolSize {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Name(String),
            Size(u32),
        }
        match Raw::deserialize(deserializer)? {
            Raw::Name(name) if name == "auto" => Ok(Self::Auto),
            Raw::Name(name) => Err(serde::de::Error::custom(format!(
                "pool size must be \"auto\" or a positive integer, not {name:?}"
            ))),
            Raw::Size(size) => Ok(Self::Fixed(size)),
        }
    }
}

/// The static validation failures of an `aiperf.eval/1` or `aiperf.eval/2` document.
#[derive(Debug, thiserror::Error)]
pub enum EvalRunConfigError {
    /// The schema tag is absent or unsupported.
    #[error("schema must be \"aiperf.eval/1\" or \"aiperf.eval/2\"")]
    Schema,
    /// The single-trial subset is exceeded.
    #[error("{0}")]
    Unsupported(String),
    /// An image ledger cannot be attached without a real Harbor lock identity.
    #[error(
        "sandbox.image_ledger is not supported for local/git tasks; no lock provenance is fabricated"
    )]
    LocalImageLedger,
    /// A numeric field is not finite and positive.
    #[error("{0}")]
    InvalidNumber(String),
}

/// The envelope keys the session tail serializes itself. An authored extra
/// naming one would either duplicate the key on the agent wire (`messages`,
/// `tools` — written outside the override map and also refused at the shared
/// runtime constructor's `BYTE_SPLICED_PROFILE_EXTRA_KEYS`)
/// or silently replace the tail's value and break the envelope-equality claim
/// (the override map's insert is last-wins) — refuse the divergence at the
/// DTO boundary.
const RESERVED_EXTRA_KEYS: &[&str] = &[
    "messages",
    "tools",
    "model",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
];

impl EvalRunConfig {
    /// Statically validate the document.
    pub fn validate(&self) -> Result<(), EvalRunConfigError> {
        if self.schema != EVAL_SCHEMA_ID && self.schema != EVAL_SCHEMA_V2_ID {
            return Err(EvalRunConfigError::Schema);
        }
        self.validate_runtime_authoring()?;
        self.validate_dataset_binding()?;
        let is_suite_dataset = matches!(
            self.dataset.kind(),
            DatasetKind::Harbor | DatasetKind::Openlab
        );
        let command_only = self.agent.kind == AgentKind::External
            && self.agent.model_binding.is_none()
            && self.agent.provider.is_none();
        if (self.endpoint_profiles.is_empty() && !command_only)
            || (command_only && !self.endpoint_profiles.is_empty())
            || (!command_only && !is_suite_dataset && self.endpoint_profiles.len() != 1)
            || self.endpoint_profiles.len() > MAX_ENDPOINT_PROFILES
        {
            return Err(EvalRunConfigError::Unsupported(format!(
                "aiperf.eval/1 runs exactly one endpoint profile for an instruction, local or \
                 Git dataset, 1..={MAX_ENDPOINT_PROFILES} for a Harbor or Open Lab dataset; a \
                 command-only external agent takes no endpoint_profiles"
            )));
        }
        for (profile_id, profile) in &self.endpoint_profiles {
            validate_profile(profile_id, profile, self.agent.provider.is_some())?;
            if profile.endpoint_id == "responses"
                && self.agent.sampling.as_ref().is_some_and(|sampling| {
                    sampling.temperature.is_some() || sampling.max_output_tokens.is_some()
                })
            {
                return Err(EvalRunConfigError::Unsupported("responses agent sampling must use null defaults; provider generation options are explicit profile extra fields".into()));
            }
        }
        match self.agent.kind {
            AgentKind::Native => self.validate_native_agent()?,
            AgentKind::External => self.validate_external_agent()?,
        }
        self.validate_capture()?;
        self.validate_run()
    }

    /// Validates the direct terminal product's timing/seed section without scheduler admission.
    /// Ordinary validation remains unchanged; nondefault scheduling controls refuse.
    pub fn validate_terminal_product(&self) -> Result<(), EvalRunConfigError> {
        if self.agent.kind != AgentKind::External
            || self.agent.provider.is_some()
            || self.agent.command.is_some()
            || self.agent.model_binding.is_none()
            || self.task_count() != 1
            || self.endpoint_profiles.len() != 1
        {
            return Err(EvalRunConfigError::Unsupported(
                "terminal product requires one keyless package Driver and model/profile label"
                    .into(),
            ));
        }
        if let Some(run) = &self.run {
            let defaults = RunConfig::default();
            if run.repetitions != 1
                || run.retry.max_trials != defaults.retry.max_trials
                || run.retry.model_call_max_attempts != defaults.retry.model_call_max_attempts
                || run.concurrency.trials != defaults.concurrency.trials
                || run.concurrency.verifiers != defaults.concurrency.verifiers
                || run.concurrency.docker_ops != defaults.concurrency.docker_ops
            {
                return Err(EvalRunConfigError::Unsupported("terminal product has no suite admission; nondefault scheduling controls are not supported".into()));
            }
        }
        // Reuse the exact single-trial validators, then validate the original
        // timing policy and bounds. No field of the retained input is mutated.
        let mut single = self.clone();
        single.run = None;
        // A prepared ledger owns the selected image; a shadowed selector grants
        // no override authority. Keep local-ledger and Kubernetes admission intact.
        if matches!(single.dataset, DatasetConfig::Harbor { .. })
            && let Some(sandbox) = single.sandbox.as_mut()
            && sandbox.image_ledger.is_some()
        {
            sandbox.image = None;
        }
        single.validate()?;
        self.validate_runtime_authoring()?;
        self.validate_run()
    }

    /// Resolve policy and bounds before effects, preserving explicit task startup
    /// allowances. Setup, harness, execution and cleanup budgets are independent.
    pub fn resolve_budgets(
        &self,
        task_startup_seconds: Option<f64>,
    ) -> Result<ResolvedBudgets, EvalRunConfigError> {
        let authored = self.run.as_ref().and_then(|run| run.budgets.as_ref());
        let policy = authored.and_then(|budgets| budgets.policy).unwrap_or(
            if self.schema == EVAL_SCHEMA_V2_ID {
                BudgetPolicy::ReadyV2
            } else {
                BudgetPolicy::CurrentV1
            },
        );
        let overrides = authored.map_or([None; 3], |budgets| {
            [
                budgets.admission_wait_seconds,
                budgets.agent_provision_seconds,
                budgets.verifier_provision_seconds,
            ]
        });
        for value in overrides.into_iter().flatten().chain(task_startup_seconds) {
            if !value.is_finite()
                || value <= 0.0
                || !std::time::Duration::try_from_secs_f64(value)
                    .is_ok_and(|duration| !duration.is_zero())
            {
                return Err(EvalRunConfigError::InvalidNumber(
                    "run.budgets allowances must be finite, positive and representable durations"
                        .to_owned(),
                ));
            }
        }
        if policy == BudgetPolicy::CurrentV1 {
            if overrides.iter().any(Option::is_some) {
                return Err(EvalRunConfigError::Unsupported("current_v1 has no separate provisioning bounds; select ready_v2 in a new-schema run".to_owned()));
            }
            return Ok(ResolvedBudgets {
                policy,
                admission_wait_seconds: None,
                agent_provision_seconds: None,
                verifier_provision_seconds: None,
                sources: [BudgetSource::CurrentPolicy; 3],
            });
        }
        let default = task_startup_seconds.unwrap_or(600.0);
        let source = if task_startup_seconds.is_some() {
            BudgetSource::TaskEnvironment
        } else {
            BudgetSource::HarborDefault
        };
        Ok(ResolvedBudgets {
            policy,
            admission_wait_seconds: Some(overrides[0].unwrap_or(default)),
            agent_provision_seconds: Some(overrides[1].unwrap_or(default)),
            verifier_provision_seconds: Some(overrides[2].unwrap_or(default)),
            sources: overrides.map(|value| {
                if value.is_some() {
                    BudgetSource::Operator
                } else {
                    source
                }
            }),
        })
    }

    /// Resolve Compose startup stages before effects, preserving explicitly authored
    /// global or task aggregate bounds rather than silently widening them.
    pub fn resolve_topology_budgets(
        &self,
        task_startup_seconds: Option<f64>,
        compose: Option<&crate::model::wire::task::topology::HarborComposeTopology>,
    ) -> Result<ResolvedBudgets, EvalRunConfigError> {
        let mut resolved = self.resolve_budgets(task_startup_seconds)?;
        let Some(compose) = compose else {
            return Ok(resolved);
        };
        if resolved.policy != BudgetPolicy::ReadyV2 {
            return Ok(resolved);
        }
        use crate::model::wire::task::topology::{
            ComposeDocument, HELPER_COMPOSE_NAME, TaskStartupStep, build_dind_startup_plan,
        };
        // The same typed plan owns timed stages; don't duplicate a hand-maintained
        // list that forgets observation or later startup work. These placeholder
        // names affect argv only, never stage duration or execution identity.
        let plan = build_dind_startup_plan(
            compose,
            "budget-resolution",
            &std::collections::BTreeMap::new(),
            ComposeDocument {
                target: HELPER_COMPOSE_NAME.into(),
                bytes: Vec::new(),
            },
            "budget-resolution",
            None,
            None,
        )
        .map_err(|_| EvalRunConfigError::Unsupported("invalid Compose startup plan".into()))?;
        let total = plan
            .steps
            .iter()
            .filter_map(|step| match step {
                TaskStartupStep::Run { timeout, .. }
                | TaskStartupStep::Poll { timeout, .. }
                | TaskStartupStep::ObserveService { timeout, .. } => Some(*timeout),
                TaskStartupStep::InstallEnvironment { .. }
                | TaskStartupStep::InstallFile { .. }
                | TaskStartupStep::BeginReadiness { .. } => None,
            })
            .try_fold(std::time::Duration::from_secs(300), |sum, part| {
                sum.checked_add(part)
            })
            .ok_or_else(|| {
                EvalRunConfigError::Unsupported(
                    "Compose startup envelope overflows duration".into(),
                )
            })?;
        for (index, bound) in [
            (1, &mut resolved.agent_provision_seconds),
            (2, &mut resolved.verifier_provision_seconds),
        ] {
            if resolved.sources[index] == BudgetSource::HarborDefault {
                *bound = Some(total.as_secs_f64());
                resolved.sources[index] = BudgetSource::ComposeStages;
            }
        }
        Ok(resolved)
    }

    fn validate_runtime_authoring(&self) -> Result<(), EvalRunConfigError> {
        let unsupported = |message: &str| EvalRunConfigError::Unsupported(message.to_owned());
        let budgets = self.run.as_ref().and_then(|run| run.budgets.as_ref());
        let sandbox = self.sandbox.as_ref();
        let kubernetes =
            sandbox.is_some_and(|sandbox| sandbox.backend == SandboxBackend::Kubernetes);
        if self.schema == EVAL_SCHEMA_ID
            && (budgets.is_some()
                || kubernetes
                || sandbox.is_some_and(|sandbox| sandbox.kubernetes.is_some()))
        {
            return Err(unsupported(
                "aiperf.eval/1 retains current_v1 Docker behavior; Kubernetes and run.budgets require schema aiperf.eval/2",
            ));
        }
        let resolved = self.resolve_budgets(None)?;
        if !kubernetes {
            if sandbox.is_some_and(|sandbox| sandbox.kubernetes.is_some()) {
                return Err(unsupported(
                    "sandbox.kubernetes requires explicit sandbox.backend: kubernetes; auto remains Docker",
                ));
            }
            return Ok(());
        }
        let sandbox =
            sandbox.ok_or_else(|| unsupported("Kubernetes requires sandbox configuration"))?;
        let configuration = sandbox.kubernetes.as_ref().ok_or_else(|| unsupported("sandbox.backend: kubernetes requires sandbox.kubernetes with explicit context, namespace, helper and prepared_images"))?;
        configuration.validate()?;
        if resolved.policy != BudgetPolicy::ReadyV2 {
            return Err(unsupported(
                "Kubernetes requires ready_v2 budgets; no current_v1 fallback is permitted",
            ));
        }
        if !matches!(
            self.dataset.kind(),
            DatasetKind::Harbor | DatasetKind::Local | DatasetKind::Git
        ) {
            return Err(unsupported(
                "Kubernetes supports explicit Harbor/local/Git task packages; no dataset is silently substituted",
            ));
        }
        // Installed providers run on Kubernetes with Harbor-shaped credentials:
        // the endpoint's real model credential rides the task's secret
        // environment and reaches the pod only as the protected helper stdin
        // overlay, never the Pod spec (pinned Harbor c3cc0d2ec0 installed
        // agents).
        if self.agent.kind == AgentKind::External && self.agent.provider.is_none() {
            return Err(unsupported(
                "Kubernetes agent.kind: external requires agent.provider: the installed CLI \
                 receives the endpoint's model credential through the task's secret \
                 environment, which reaches the pod only as the protected helper stdin \
                 overlay; a command-only external agent has no Kubernetes mechanism",
            ));
        }
        if sandbox.image.is_some() || sandbox.image_ledger.is_some() {
            return Err(unsupported(
                "Kubernetes consumes sandbox.kubernetes.prepared_images; Docker image overrides and local image ledgers are not registry identities",
            ));
        }
        if sandbox.offline_images.is_some() {
            return Err(unsupported(
                "sandbox.offline_images is a Docker-daemon acquisition posture; Kubernetes pulls follow sandbox.kubernetes.prepared_images",
            ));
        }
        Ok(())
    }

    /// The capture section's placement and bounds rules.
    fn validate_capture(&self) -> Result<(), EvalRunConfigError> {
        let Some(capture) = &self.capture else {
            return Ok(());
        };
        // The client raw-capture lane is the native trial's own request
        // plane; an external agent's model client runs inside the task
        // container, where this lane can never reach. Refuse the combination
        // rather than silently capturing nothing.
        if capture.raw == Some(true) && self.agent.kind != AgentKind::Native {
            return Err(EvalRunConfigError::Unsupported(
                "capture.raw applies to agent.kind: native (the external agent's model client \
                 runs inside the task container, off the native client plane)"
                    .to_owned(),
            ));
        }
        if capture.raw == Some(true)
            && matches!(
                self.dataset,
                DatasetConfig::Local { .. } | DatasetConfig::Git { .. }
            )
        {
            return Err(EvalRunConfigError::Unsupported(
                "capture.raw is not yet supported for dataset.kind: local or git".to_owned(),
            ));
        }
        Ok(())
    }

    /// The native agent's numeric bounds.
    fn validate_native_agent(&self) -> Result<(), EvalRunConfigError> {
        let agent = self.agent.native()?;
        if agent.model_calls == 0 {
            return Err(EvalRunConfigError::Unsupported(
                "agent.limits.model_calls must be positive".to_owned(),
            ));
        }
        if agent
            .sampling
            .temperature
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(EvalRunConfigError::InvalidNumber(
                "agent.sampling.temperature must be finite and non-negative".to_owned(),
            ));
        }
        if agent.sampling.max_output_tokens == Some(0) {
            return Err(EvalRunConfigError::InvalidNumber(
                "agent.sampling.max_output_tokens must be positive".to_owned(),
            ));
        }
        if let Some(wall) = agent.limits.wall_time_seconds
            && (!wall.is_finite() || wall <= 0.0)
        {
            return Err(EvalRunConfigError::InvalidNumber(
                "agent.limits.wall_time_seconds must be finite and positive".to_owned(),
            ));
        }
        // The runner resolves this value with `Duration::try_from_secs_f64`
        // (`crate::execution::task::timing::resolve_agent_allowance`), so
        // a finite positive value above `u64::MAX` seconds is refused there.
        // Refusing it here keeps `--print-config`, `eval images` and
        // `eval eligibility` from green-lighting a document `eval run` then
        // rejects.
        if let Some(wall) = agent.limits.wall_time_seconds
            && std::time::Duration::try_from_secs_f64(wall).is_err()
        {
            return Err(EvalRunConfigError::InvalidNumber(
                "agent.limits.wall_time_seconds is out of range".to_owned(),
            ));
        }
        if let Some(timeout) = agent.limits.command_timeout_seconds
            && (!timeout.is_finite() || timeout <= 0.0)
        {
            return Err(EvalRunConfigError::InvalidNumber(
                "agent.limits.command_timeout_seconds must be finite and positive".to_owned(),
            ));
        }
        if agent.limits.response_allocation_bytes == Some(0) {
            return Err(EvalRunConfigError::InvalidNumber(
                "agent.limits.response_allocation_bytes must be positive".to_owned(),
            ));
        }
        if let Some(context) = agent.limits.context_tokens
            && context == 0
        {
            return Err(EvalRunConfigError::InvalidNumber(
                "agent.limits.context_tokens must be positive".to_owned(),
            ));
        }
        if let Some(delegation) = agent.delegation {
            for (field, value) in [
                ("max_depth", delegation.max_depth),
                ("max_live", delegation.max_live),
                ("max_total", delegation.max_total),
                ("child_model_calls", delegation.child_model_calls),
            ] {
                if value == 0 {
                    return Err(EvalRunConfigError::InvalidNumber(format!(
                        "agent.delegation.{field} must be positive"
                    )));
                }
            }
        }
        Ok(())
    }

    /// The external agent's shape and its credential boundary.
    ///
    /// **Keyed-profile refusal (command-only and keyless-binding forms).** An
    /// external agent is third-party code in a task container that reaches the
    /// network; a host upstream key bound to it would be exposed to that code,
    /// its logs and its egress. The authored-command and keyless-binding forms
    /// therefore refuse any endpoint profile naming `api_key_env` here, at
    /// static validation, before any environment variable is read (the only
    /// reader, `crate::capture::endpoint_profile::prepare_endpoint_profile`, runs after
    /// validation and is never reached by those external runs). The refusal
    /// names the profile id, never the variable or its value.
    ///
    /// **Provider forms (Harbor parity).** `agent.provider: claude-code|codex|pi`
    /// runs the installed third-party CLI, whose model credential is its own
    /// container environment variable (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`),
    /// exactly as Harbor delivers it. Refusing the keyed profile
    /// there would make the provider unusable for any endpoint with a
    /// credential, which is Harbor's own shape; the credential is therefore
    /// admitted for provider forms and delivered through the Docker
    /// `secret_environment` seam (redacted from retained output and not
    /// serialized into public artifacts; host Docker argv remains a residual
    /// risk). This is a credential-reverse-ingress relaxation, narrowed to
    /// provider forms and labelled in `plan.json`.
    fn validate_external_agent(&self) -> Result<(), EvalRunConfigError> {
        let provider_bound = self.agent.provider.is_some();
        if !provider_bound
            && let Some((profile_id, _)) = self.endpoint_profiles.iter().find(|(_, profile)| {
                profile.api_key_env.is_some()
                    || profile.bearer_token_env.is_some()
                    || !profile.headers_env.is_empty()
            })
        {
            return Err(EvalRunConfigError::Unsupported(format!(
                "agent.kind: external refuses endpoint profile {profile_id:?}: it names \
                 api_key_env, and an upstream key never enters a third-party agent's sandbox; \
                 bind a keyless endpoint (or set agent.provider to run the installed CLI, which \
                 delivers its own credential)"
            )));
        }
        // A provider builds the installed CLI's own request headers; the
        // profile's `headers_env` would never reach it, so it is refused
        // rather than silently dropped.
        if provider_bound
            && let Some((profile_id, _)) = self
                .endpoint_profiles
                .iter()
                .find(|(_, profile)| !profile.headers_env.is_empty())
        {
            return Err(EvalRunConfigError::Unsupported(format!(
                "agent.provider refuses endpoint profile {profile_id:?}'s headers_env: the \
                 installed CLI builds its own request headers, so it would never apply"
            )));
        }
        if provider_bound
            && let Some((profile_id, field)) =
                self.endpoint_profiles.iter().find_map(|(id, profile)| {
                    if profile.path.is_some() {
                        Some((id, "path"))
                    } else if profile.urls.len() > 1 {
                        Some((id, "urls"))
                    } else {
                        None
                    }
                })
        {
            return Err(EvalRunConfigError::Unsupported(format!(
                "agent.provider refuses endpoint profile {profile_id:?}'s {field}: \
                 the installed CLI takes one base URL and builds its own request paths"
            )));
        }
        // The external agent picks its own request fields and concurrency:
        // a profile's `extra` and `concurrency` would never reach it. Its
        // `model` is the operator's label for the arm, recorded in plan.json
        // and neither passed to nor enforced on the agent.
        if let Some((profile_id, field)) =
            self.endpoint_profiles.iter().find_map(|(id, profile)| {
                if profile.extra.is_some() {
                    Some((id, "extra"))
                } else if profile.concurrency.is_some() {
                    Some((id, "concurrency"))
                } else if profile.use_legacy_max_tokens {
                    Some((id, "use_legacy_max_tokens"))
                } else {
                    None
                }
            })
        {
            return Err(EvalRunConfigError::Unsupported(format!(
                "agent.kind: external refuses endpoint profile {profile_id:?}'s {field}: the \
                 external agent builds its own requests, so it would never apply"
            )));
        }
        let agent = self.agent.external()?;
        if self.is_suite() && agent.provider.is_none() {
            return Err(EvalRunConfigError::Unsupported(
                "agent.kind: external with an authored command or keyless binding runs one \
                 Harbor member against one endpoint profile per run (no run: section); \
                 agent.provider: claude-code|codex|pi runs the suite scheduler"
                    .to_owned(),
            ));
        }
        // A provider agent's endpoint profile is its own single URL: the
        // installed CLI builds its own requests, so it takes exactly one
        // profile (the suite's A/B pairing over multiple profiles has no
        // meaning for a third-party CLI that reads one base URL).
        if agent.provider.is_some() && self.endpoint_profiles.len() != 1 {
            return Err(EvalRunConfigError::Unsupported(
                "agent.provider: claude-code|codex|pi takes exactly one endpoint profile (the \
                 installed CLI reads one base URL)"
                    .to_owned(),
            ));
        }
        // Pi's custom endpoint is its `models.json` `harbor-endpoint`
        // provider, whose `apiKey` is an environment-variable *reference* the
        // CLI resolves; Harbor refuses a custom endpoint without one
        // ("Pi custom endpoints require an API-key environment-variable
        // reference").
        // Only the API-key mode fills it: Harbor's bearer/OAuth path applies
        // to the real Anthropic provider, and Pi's Anthropic client would
        // send a bearer token as `x-api-key`.
        if agent.provider == Some(ExternalAgentProvider::Pi)
            && let Some((profile_id, _)) = self
                .endpoint_profiles
                .iter()
                .find(|(_, profile)| profile.api_key_env.is_none())
        {
            return Err(EvalRunConfigError::Unsupported(format!(
                "agent.provider: pi refuses endpoint profile {profile_id:?}: Pi custom \
                 endpoints require an API-key environment-variable reference; name \
                 api_key_env on the profile (--api-key-env on the eval shortcut)"
            )));
        }
        if let Some(wall) = agent.wall_time_seconds
            && (!wall.is_finite() || wall <= 0.0)
        {
            return Err(EvalRunConfigError::InvalidNumber(
                "agent.limits.wall_time_seconds must be finite and positive".to_owned(),
            ));
        }
        // The external driver resolves this value with
        // `Duration::try_from_secs_f64` too, so the same representability
        // check the native arm applies belongs here.
        if let Some(wall) = agent.wall_time_seconds
            && std::time::Duration::try_from_secs_f64(wall).is_err()
        {
            return Err(EvalRunConfigError::InvalidNumber(
                "agent.limits.wall_time_seconds is out of range".to_owned(),
            ));
        }
        Ok(())
    }

    /// The dataset, preset and sandbox must agree: the echo preset runs
    /// environment-free instruction tasks with no sandbox; the aiperf-shell presets run
    /// Harbor lock members in a sandbox and offer no `delegate` tool, so
    /// `agent.delegation` is refused with them.
    fn validate_dataset_binding(&self) -> Result<(), EvalRunConfigError> {
        let unsupported = |message: String| Err(EvalRunConfigError::Unsupported(message));
        if let Some(sandbox) = &self.sandbox {
            let local = matches!(
                self.dataset,
                DatasetConfig::Local { .. } | DatasetConfig::Git { .. }
            );
            if !local
                && (sandbox.image.is_some()
                    || sandbox.workdir.is_some()
                    || (self.schema == EVAL_SCHEMA_ID && sandbox.backend != SandboxBackend::Auto))
            {
                return unsupported("sandbox.image, workdir and backend overrides apply only to dataset.kind: local or git".to_owned());
            }
            if sandbox.image.as_ref().is_some_and(|image| {
                image.trim().is_empty() || image.starts_with('-') || image.contains('\0')
            }) {
                return unsupported("sandbox.image must name a Docker image".to_owned());
            }
            if sandbox.workdir.as_ref().is_some_and(|workdir| {
                !workdir.starts_with('/')
                    || workdir.contains('\0')
                    || workdir.split('/').any(|part| part == "." || part == "..")
            }) {
                return unsupported(
                    "sandbox.workdir must be an absolute normalized container path".to_owned(),
                );
            }
        }
        match &self.dataset {
            DatasetConfig::Local { path } => {
                if path.as_os_str().is_empty() {
                    return unsupported("dataset.path must name a task directory".to_owned());
                }
                self.validate_single_package()?;
            }
            DatasetConfig::Git {
                repository,
                revision,
                path,
            } => {
                if repository.contains("://") {
                    let url = url::Url::parse(repository).map_err(|_| {
                        EvalRunConfigError::Unsupported(
                            "dataset.repository must be a valid credential-free Git URL".to_owned(),
                        )
                    })?;
                    if !url.username().is_empty() || url.password().is_some() {
                        return unsupported("dataset.repository refuses URL credentials; use an external Git credential helper, never record credentials in the eval document".to_owned());
                    }
                }
                crate::source::import::HarborSource::pinned_git(
                    repository.clone(),
                    revision.clone(),
                    path.clone(),
                )
                .map_err(|error| EvalRunConfigError::Unsupported(error.to_string()))?;
                self.validate_single_package()?;
            }
            DatasetConfig::Instruction { instruction } => {
                if instruction.is_empty() {
                    return unsupported("dataset.instruction must be non-empty".to_owned());
                }
                if self.agent.kind == AgentKind::External {
                    return unsupported(
                        "agent.kind: external runs in a Harbor task sandbox (dataset.kind: \
                         harbor); dataset.kind: instruction is environment-free"
                            .to_owned(),
                    );
                }
                if let Some(preset) = self.agent.preset
                    && preset != AgentPreset::Echo
                {
                    return unsupported(format!(
                        "preset {} needs a task sandbox; dataset.kind: instruction runs only the \
                         environment-free echo preset",
                        preset.name()
                    ));
                }
                if self.sandbox.is_some() {
                    return unsupported(
                        "dataset.kind: instruction is environment-free; remove the sandbox section"
                            .to_owned(),
                    );
                }
                if self.run.is_some() {
                    return unsupported(
                        "the run section schedules Harbor suites; dataset.kind: instruction runs \
                         one trial"
                            .to_owned(),
                    );
                }
            }
            DatasetConfig::Openlab { overlay, tasks } => {
                if overlay.as_os_str().is_empty() {
                    return unsupported("dataset.overlay must be non-empty".to_owned());
                }
                if self.agent.kind != AgentKind::Native
                    || self.agent.preset != Some(AgentPreset::AiperfShellV1)
                    || self.agent.delegation.is_some()
                {
                    return unsupported(
                        "dataset.kind: openlab runs the native aiperf-shell-v1 ToolLoop only"
                            .to_owned(),
                    );
                }
                // Open Lab ids directly select one descriptor ordinal each; a
                // repeated id cannot form a second distinct suite execution.
                self.validate_task_names(tasks, false)?;
                self.validate_task_sandbox()?;
            }
            DatasetConfig::Harbor {
                max_source_bytes,
                max_source_entries,
                tasks,
                selected_ordinals,
                ..
            } => {
                if self.agent.preset == Some(AgentPreset::Echo) {
                    return unsupported(
                        "dataset.kind: harbor runs an aiperf-shell preset (aiperf-shell-v1 or aiperf-shell-editor-v1), \
                         not echo"
                            .to_owned(),
                    );
                }
                if self.agent.kind == AgentKind::Native && self.agent.delegation.is_some() {
                    return unsupported(
                        "agent.delegation enables the echo preset's built-in delegate tool; the \
                         aiperf-shell presets (dataset.kind: harbor) have none"
                            .to_owned(),
                    );
                }
                if *max_source_bytes == 0 || *max_source_entries == 0 {
                    return Err(EvalRunConfigError::InvalidNumber(
                        "dataset.max_source_bytes and dataset.max_source_entries must be positive"
                            .to_owned(),
                    ));
                }
                // Harbor V1 names are set-like filters over distinct lock
                // ordinals; V2 selections may repeat an authored name.
                self.validate_task_names(tasks, true)?;
                if let Some(ordinals) = selected_ordinals
                    && (ordinals.is_empty() || ordinals.windows(2).any(|pair| pair[0] >= pair[1]))
                {
                    return unsupported("dataset.selected_ordinals must be a nonempty increasing list of existing lock ordinals".to_owned());
                }
                self.validate_task_sandbox()?;
            }
        }
        Ok(())
    }

    fn validate_single_package(&self) -> Result<(), EvalRunConfigError> {
        let unsupported = |message: &str| EvalRunConfigError::Unsupported(message.to_owned());
        if self.run.is_some() {
            return Err(unsupported(
                "dataset.kind: local or git runs one trial; run: schedules Harbor suites",
            ));
        }
        let sandbox = self
            .sandbox
            .as_ref()
            .ok_or_else(|| unsupported("dataset.kind: local or git requires a sandbox section"))?;
        if sandbox.image_ledger.is_some() {
            return Err(EvalRunConfigError::LocalImageLedger);
        }
        if sandbox.source_cache.is_some() {
            return Err(unsupported(
                "sandbox.source_cache is not supported for local/git tasks; no lock provenance is fabricated",
            ));
        }
        if sandbox.offline_images.is_some() {
            return Err(unsupported(
                "sandbox.offline_images is not supported for local/git tasks; their image acquisition is already daemon-local",
            ));
        }
        if self.agent.kind == AgentKind::Native
            && (self.agent.preset == Some(AgentPreset::Echo) || self.agent.delegation.is_some())
        {
            return Err(unsupported(
                "local and Git task sandboxes run aiperf-shell presets without delegation, not echo",
            ));
        }
        Ok(())
    }

    /// The selected members' authored names, without a policy count ceiling.
    /// Harbor V1 names are set-like filters and V2 selections may repeat a
    /// name for distinct members; execution identity is ordinal-qualified
    /// downstream (`crate::model::wire::task::identity::execution_task_ids`), so only
    /// Open Lab's id-addressed overlay tasks (`allow_duplicates: false`) must
    /// be unique.
    fn validate_task_names(
        &self,
        tasks: &[String],
        allow_duplicates: bool,
    ) -> Result<(), EvalRunConfigError> {
        if tasks.is_empty() {
            return Err(EvalRunConfigError::Unsupported(
                "dataset.tasks must name at least one member".to_owned(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for task in tasks {
            if !crate::model::wire::task::identity::is_safe_task_name(task) {
                return Err(EvalRunConfigError::Unsupported(format!(
                    "dataset task {task:?} is not a safe task path component"
                )));
            }
            if !allow_duplicates && !seen.insert(task.as_str()) {
                return Err(EvalRunConfigError::Unsupported(format!(
                    "dataset task {task:?} is named twice"
                )));
            }
        }
        Ok(())
    }

    fn validate_task_sandbox(&self) -> Result<(), EvalRunConfigError> {
        self.sandbox.as_ref().ok_or_else(|| {
            EvalRunConfigError::Unsupported("a task dataset requires a sandbox section".to_owned())
        })?;
        Ok(())
    }

    /// The suite section's bounds.
    fn validate_run(&self) -> Result<(), EvalRunConfigError> {
        let Some(run) = &self.run else {
            return Ok(());
        };
        let invalid = |message: String| Err(EvalRunConfigError::InvalidNumber(message));
        if let Some(multipliers) = run.timeout_multipliers {
            multipliers.validate()?;
        }
        if run.repetitions == 0 {
            return invalid("run.repetitions must be positive".into());
        }
        if run.retry.max_trials == 0 {
            return invalid("run.retry.max_trials must be positive".into());
        }
        for (name, size) in [
            ("trials", run.concurrency.trials),
            ("verifiers", run.concurrency.verifiers),
        ] {
            if let PoolSize::Fixed(0) = size {
                return invalid(format!("run.concurrency.{name} must be auto or positive"));
            }
        }
        if run.concurrency.docker_ops == 0 {
            return invalid("run.concurrency.docker_ops must be positive".into());
        }
        self.task_count()
            .checked_mul(self.endpoint_profiles.len())
            .and_then(|count| count.checked_mul(run.repetitions as usize))
            .ok_or_else(|| {
                EvalRunConfigError::InvalidNumber(
                    "suite trial count is not representable on this host".into(),
                )
            })?;
        Ok(())
    }

    fn task_count(&self) -> usize {
        match &self.dataset {
            DatasetConfig::Instruction { .. }
            | DatasetConfig::Local { .. }
            | DatasetConfig::Git { .. } => 1,
            DatasetConfig::Harbor {
                tasks,
                selected_ordinals,
                ..
            } => selected_ordinals.as_ref().map_or(tasks.len(), Vec::len),
            DatasetConfig::Openlab { tasks, .. } => tasks.len(),
        }
    }

    /// Whether the document runs on the suite scheduler: a Harbor dataset
    /// with a `run:` section, more than one task, or more than one profile.
    /// Everything else is one trial on the single-trial driver.
    pub fn is_suite(&self) -> bool {
        match &self.dataset {
            DatasetConfig::Instruction { .. }
            | DatasetConfig::Local { .. }
            | DatasetConfig::Git { .. } => false,
            // Open Lab's immutable retry ceiling belongs to the shared scheduler,
            // including one task with one endpoint profile.
            DatasetConfig::Openlab { .. } => true,
            DatasetConfig::Harbor { .. } => {
                self.run.is_some() || self.task_count() > 1 || self.endpoint_profiles.len() > 1
            }
        }
    }

    /// The suite section, defaulted when a multi-task or multi-profile
    /// Harbor document omits it.
    pub fn run_or_default(&self) -> RunConfig {
        self.run.clone().unwrap_or_default()
    }

    /// The first endpoint profile and its run-local id: the single-trial
    /// run's one profile. Only a run that is not command-only has one: a
    /// command-only external agent (no `model_binding`, no `provider`) takes
    /// no endpoint profile and runs under `COMMAND_PROFILE_ID`, so callers
    /// reach this only for a native agent, a keyless model binding, or an
    /// installed provider.
    #[expect(
        clippy::expect_used,
        reason = "invariant: validate() requires at least one endpoint profile for every run \
                  except a command-only external agent, and no caller takes the profile of a \
                  command-only run"
    )]
    pub fn endpoint_profile(&self) -> (&str, &EndpointProfileConfig) {
        self.endpoint_profiles
            .iter()
            .next()
            .map(|(id, profile)| (id.as_str(), profile))
            .expect("only a command-only external run has no endpoint profile")
    }

    /// The trial's one raw-capture decision: whether the client
    /// raw-capture lane retains settled exchanges for `raw.jsonl`. This is
    /// the single source the request plane's two flags are set from.
    pub fn capture_raw_enabled(&self) -> bool {
        self.agent.kind == AgentKind::Native
            // Keep unproven local/Git capture off even before admission, and
            // under any default-on setting, until that capture is proven.
            && !matches!(self.dataset, DatasetConfig::Local { .. } | DatasetConfig::Git { .. })
            && self
                .capture
                .as_ref()
                .map_or(RAW_CAPTURE_DEFAULT, CaptureConfig::is_raw_enabled)
    }
}

/// One endpoint profile's static checks. `provider_bound` is true when the
/// run's agent is a `claude-code`/`codex`/`pi` provider: the provider owns the
/// credential carrier, so its bearer token is not constrained to the Messages
/// envelope (Claude Code reads `ANTHROPIC_AUTH_TOKEN`, Codex a ChatGPT
/// `auth.json`, Pi the referenced key variable in its `models.json` custom
/// provider), matching Harbor's installed-agent delivery.
pub fn validate_profile(
    profile_id: &str,
    profile: &EndpointProfileConfig,
    provider_bound: bool,
) -> Result<(), EvalRunConfigError> {
    if !is_safe_path_segment(profile_id) {
        return Err(EvalRunConfigError::Unsupported(format!(
            "endpoint profile id {profile_id:?} is not a safe run-directory segment \
             (one [A-Za-z0-9._-]+ component; \".\" and \"..\" are refused) — the id \
             names directories under the run directory verbatim"
        )));
    }
    if !matches!(
        profile.endpoint_id.as_str(),
        "chat" | "responses" | "messages"
    ) {
        return Err(EvalRunConfigError::Unsupported(format!(
            "endpoint profile type {:?} is not supported by aiperf eval run (chat, responses, messages)",
            profile.endpoint_id
        )));
    }
    if profile.api_key_env.is_some() && profile.bearer_token_env.is_some() {
        return Err(EvalRunConfigError::Unsupported(
            "api_key_env and bearer_token_env are both set; choose one credential mode".into(),
        ));
    }
    if profile.auth_type.is_some() || profile.bearer_token_env.is_some() {
        if !provider_bound
            && (profile.endpoint_id != "messages"
                || profile.auth_type
                    != Some(aiperf_core::model::exchange::endpoint::EndpointAuthType::Bearer)
                || profile.bearer_token_env.is_none()
                || profile.api_key_env.is_some())
        {
            return Err(EvalRunConfigError::Unsupported(
                "bearer auth requires a messages profile with auth_type: bearer and bearer_token_env, without api_key_env".into(),
            ));
        }
        let variable = profile.bearer_token_env.as_deref().unwrap_or_default();
        if !variable
            .as_bytes()
            .first()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
            || !variable
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(EvalRunConfigError::Unsupported(
                "bearer_token_env requires a safe environment variable name".into(),
            ));
        }
    }
    if profile.endpoint_id != "chat" && profile.use_legacy_max_tokens {
        return Err(EvalRunConfigError::Unsupported(
            "use_legacy_max_tokens applies only to chat".into(),
        ));
    }
    if profile.path.as_ref().is_some_and(|path| {
        !path.starts_with('/') || path.starts_with("//") || path.contains(['?', '#'])
    }) {
        return Err(EvalRunConfigError::Unsupported(
            "endpoint path must be an absolute URL path without query or fragment".into(),
        ));
    }
    let mut seen_headers = std::collections::BTreeSet::new();
    for (header, variable) in &profile.headers_env {
        if !seen_headers.insert(header.to_ascii_lowercase())
            || header.is_empty()
            || !header
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            || matches!(
                header.to_ascii_lowercase().as_str(),
                "authorization"
                    | "x-api-key"
                    | "host"
                    | "content-length"
                    | "transfer-encoding"
                    | "connection"
            )
            || !variable
                .as_bytes()
                .first()
                .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
            || !variable
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(EvalRunConfigError::Unsupported("headers_env requires safe header and environment names; credential and transport headers are reserved".into()));
        }
    }
    if let Some(extra) = &profile.extra
        && let Some(key) = extra.keys().find(|key| {
            (RESERVED_EXTRA_KEYS.contains(&key.as_str())
                && !(profile.endpoint_id == "responses" && key.as_str() == "temperature"))
                || (profile.endpoint_id != "chat"
                    && matches!(key.as_str(), "input" | "store" | "previous_response_id"))
                || (profile.endpoint_id == "responses" && key.as_str() == "instructions")
                || (profile.endpoint_id == "messages"
                    && matches!(key.as_str(), "system" | "max_output_tokens"))
        })
    {
        return Err(EvalRunConfigError::Unsupported(format!(
            "endpoint profile extra key {key:?} is reserved (the agent session serializes the envelope itself)"
        )));
    }
    if profile.endpoint_id == "responses"
        && let Some(cap) = profile
            .extra
            .as_ref()
            .and_then(|extra| extra.get("max_output_tokens"))
        && !cap.is_null()
        && !cap
            .as_u64()
            .is_some_and(|cap| cap > 0 && cap <= u64::from(u32::MAX))
    {
        return Err(EvalRunConfigError::InvalidNumber(
            "Responses extra.max_output_tokens must be a positive u32 or null".into(),
        ));
    }
    if profile.urls.is_empty() {
        return Err(EvalRunConfigError::Unsupported(
            "endpoint profile urls cannot be empty".to_owned(),
        ));
    }
    if profile.concurrency == Some(0) {
        return Err(EvalRunConfigError::InvalidNumber(
            "endpoint profile concurrency must be positive".into(),
        ));
    }
    if !profile.streaming && profile.endpoint_id != "chat" {
        return Err(EvalRunConfigError::Unsupported(
            "non-streaming agent capture requires the Chat JSON response contract".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The minimal valid document as a JSON value (YAML is a JSON superset;
    /// the DTO is format-agnostic serde).
    fn valid() -> Value {
        serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": { "kind": "instruction", "instruction": "Call echo twice, then submit." },
            "endpoint_profiles": {
                "echo": {
                    "urls": ["http://127.0.0.1:8000/v1"],
                    "model": "echo-model",
                    "streaming": true
                }
            },
            "agent": {
                "kind": "native",
                "preset": "echo",
                "limits": { "model_calls": 4 },
                "sampling": { "temperature": 0.7, "max_output_tokens": 128 }
            }
        })
    }

    fn parse(value: Value) -> Result<EvalRunConfig, serde_json::Error> {
        serde_json::from_value(value)
    }

    fn validated(value: Value) -> Result<(), EvalRunConfigError> {
        parse(value).expect("the document parses").validate()
    }

    #[test]
    fn openlab_runs_native_swe_toolloop_on_the_suite_scheduler() {
        let mut value = valid();
        value["dataset"] =
            serde_json::json!({"kind":"openlab", "overlay":"overlay", "tasks":["live-agent"]});
        value["agent"]["preset"] = "aiperf-shell-v1".into();
        value["sandbox"] = serde_json::json!({});
        let config = parse(value.clone()).unwrap();
        config.validate().unwrap();
        assert!(config.is_suite());
        let mut distinct = value.clone();
        distinct["dataset"]["tasks"] = serde_json::json!(["live-agent", "other-live-agent"]);
        validated(distinct).expect("distinct Open Lab IDs remain valid");
        for tasks in [
            serde_json::json!([]),
            serde_json::json!(["../escape"]),
            serde_json::json!(["live-agent", "live-agent"]),
        ] {
            let mut bad = value.clone();
            bad["dataset"]["tasks"] = tasks;
            assert!(validated(bad).is_err());
        }
        let mut bad = value.clone();
        bad["agent"]["preset"] = "aiperf-shell-editor-v1".into();
        assert!(
            validated(bad).is_err(),
            "editor is not an overlay general-shell capability"
        );
        let mut bad = value;
        bad.as_object_mut().unwrap().remove("sandbox");
        assert!(validated(bad).is_err());
    }

    #[test]
    fn chat_provider_extra_admission_remains_unchanged() {
        let mut value = valid();
        value["endpoint_profiles"]["echo"]["extra"] = serde_json::json!({"store":false,"input":"provider-extension","previous_response_id":"custom"});
        assert!(validated(value).is_ok());
    }

    #[test]
    fn provider_profiles_are_strict_and_reject_unsupported_envelopes() {
        for dialect in ["responses", "messages"] {
            let mut value = valid();
            value["endpoint_profiles"]["echo"]["type"] = dialect.into();
            if dialect == "responses" {
                value["agent"]["sampling"] =
                    serde_json::json!({"temperature":null,"max_output_tokens":null});
            }
            assert!(validated(value.clone()).is_ok());
            for extra in [
                serde_json::json!({"input":"bad"}),
                serde_json::json!({"store":true}),
                serde_json::json!({"messages":[]}),
            ] {
                let mut bad = value.clone();
                bad["endpoint_profiles"]["echo"]["extra"] = extra;
                assert!(validated(bad).is_err());
            }
            let mut bad = value.clone();
            bad["endpoint_profiles"]["echo"]["use_legacy_max_tokens"] = true.into();
            assert!(validated(bad).is_err());
            let mut bad = value.clone();
            bad["endpoint_profiles"]["echo"]["streaming"] = false.into();
            assert!(validated(bad).is_err());
            let mut bad = value.clone();
            bad["endpoint_profiles"]["echo"]["headers_env"] =
                serde_json::json!({"Authorization":"KEY"});
            assert!(validated(bad).is_err());
            let mut bad = value;
            bad["endpoint_profiles"]["echo"]["headers"] =
                serde_json::json!({"x-api-key":"inline-secret"});
            assert!(parse(bad).is_err());
        }
    }

    #[test]
    fn minimal_valid_document_parses_and_validates() {
        let config = parse(valid()).expect("the minimal document parses");
        config.validate().expect("the minimal document validates");
        let (id, profile) = config.endpoint_profile();
        assert_eq!(id, "echo");
        assert_eq!(
            profile.endpoint_id, "chat",
            "the type field defaults to chat"
        );
        assert!(profile.api_key_env.is_none());
    }

    /// Native eval client raw capture is three-stated: absent uses
    /// the supported-native default on; explicit `false` records an opt-out;
    /// `true` explicitly enables it, refusing to pretend it can capture the
    /// external agent's in-container model client.
    #[test]
    fn capture_raw_is_three_stated() {
        // Absent enables capture; serialization still records only authored fields.
        let config = parse(valid()).expect("the minimal document parses");
        assert!(config.capture_raw_enabled());
        assert_eq!(config.capture_raw_enabled(), RAW_CAPTURE_DEFAULT);
        assert!(config.capture.is_none());
        let mut empty = valid();
        empty["capture"] = serde_json::json!({});
        assert_eq!(
            parse(empty).unwrap().capture_raw_enabled(),
            RAW_CAPTURE_DEFAULT
        );

        // Explicit off: off, and recorded as an explicit user choice.
        let mut off = valid();
        off["capture"] = serde_json::json!({ "raw": false });
        let config = parse(off).expect("parses");
        config.validate().expect("validates");
        assert!(!config.capture_raw_enabled());
        let serialized = serde_json::to_value(config.capture.as_ref().unwrap()).unwrap();
        assert_eq!(
            serialized["raw"],
            serde_json::json!(false),
            "an explicit off is recorded (plan.json carries the capture section)"
        );

        // On.
        let mut on = valid();
        on["capture"] = serde_json::json!({ "raw": true });
        let config = parse(on).expect("parses");
        config.validate().expect("validates");
        assert!(config.capture_raw_enabled());
    }

    #[test]
    fn wrong_schema_tag_is_refused() {
        let mut value = valid();
        value["schema"] = Value::from("aiperf.eval/0");
        assert!(matches!(validated(value), Err(EvalRunConfigError::Schema)));
    }

    #[test]
    fn unsupported_sections_are_unknown_fields() {
        // `eligibility:` never silently narrows.
        let mut value = valid();
        value["eligibility"] = serde_json::json!({});
        assert!(
            parse(value).is_err(),
            "the eligibility section is an unknown field"
        );
        // `run:` schedules Harbor suites; an instruction run refuses it.
        let mut value = valid();
        value["run"] = serde_json::json!({});
        assert!(matches!(
            validated(value),
            Err(EvalRunConfigError::Unsupported(_))
        ));
        let mut value = valid();
        value["agent"]["unknown_field"] = Value::from(true);
        assert!(parse(value).is_err(), "nested unknown fields are refused");
    }

    #[test]
    fn other_dataset_kinds_and_presets_are_unknown_variants() {
        let mut value = valid();
        value["agent"]["kind"] = Value::from("remote");
        assert!(parse(value).is_err(), "agent.kind: remote is not a kind");
        // agent.kind: external parses but runs only in a Harbor
        // task sandbox.
        let mut value = valid();
        value["agent"]["kind"] = Value::from("external");
        let error = validated(value).expect_err("an instruction dataset refuses it");
        assert!(error.to_string().contains("Harbor task sandbox"), "{error}");
    }

    #[test]
    fn sampling_is_authored_possibly_null() {
        for field in ["temperature", "max_output_tokens"] {
            let mut value = valid();
            value["agent"]["sampling"]
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert!(parse(value).is_err(), "{field} must be authored");
        }
        for sampling in [
            serde_json::json!({"temperature": null, "max_output_tokens": null}),
            serde_json::json!({"temperature": 0.0, "max_output_tokens": null}),
            serde_json::json!({"temperature": null, "max_output_tokens": 128}),
        ] {
            let mut value = valid();
            value["agent"]["sampling"] = sampling.clone();
            let config = parse(value).expect("authored null decodes");
            config.validate().expect("authored null is server default");
            assert_eq!(
                serde_json::to_value(config.agent.sampling).unwrap(),
                sampling
            );
        }
    }

    /// The profile id names run-directory segments verbatim; hostile ids are
    /// refused at DTO validation, before any directory is created.
    #[test]
    fn profile_ids_must_be_single_safe_path_segments() {
        for bad in ["/tmp/x", "..", "../dotdot", "a/b", "a\\b", ".", ""] {
            let mut value = valid();
            let profiles = value["endpoint_profiles"].as_object_mut().unwrap();
            let echo = profiles.remove("echo").expect("the fixture names it");
            profiles.insert(bad.to_owned(), echo);
            assert!(
                matches!(validated(value), Err(EvalRunConfigError::Unsupported(_))),
                "profile id {bad:?} must be refused"
            );
        }
        for good in ["default", "a.b-c_d", "x", "..a", "a.."] {
            let mut value = valid();
            let profiles = value["endpoint_profiles"].as_object_mut().unwrap();
            let echo = profiles.remove("echo").expect("the fixture names it");
            profiles.insert(good.to_owned(), echo);
            validated(value)
                .unwrap_or_else(|error| panic!("profile id {good:?} must validate: {error}"));
        }
    }

    #[test]
    fn exactly_one_chat_profile_supports_streamed_or_json_responses() {
        let mut two = valid();
        two["endpoint_profiles"]["second"] = serde_json::json!({ "urls": ["http://127.0.0.1:8001/v1"], "model": "m", "streaming": true });
        assert!(matches!(
            validated(two),
            Err(EvalRunConfigError::Unsupported(_))
        ));

        let mut non_chat = valid();
        non_chat["endpoint_profiles"]["echo"]["type"] = Value::from("completions");
        assert!(matches!(
            validated(non_chat),
            Err(EvalRunConfigError::Unsupported(_))
        ));

        let mut non_streaming = valid();
        non_streaming["endpoint_profiles"]["echo"]["streaming"] = Value::from(false);
        validated(non_streaming).expect("ordinary Chat JSON is captured and consumed");

        let mut no_urls = valid();
        no_urls["endpoint_profiles"]["echo"]["urls"] = serde_json::json!([]);
        assert!(matches!(
            validated(no_urls),
            Err(EvalRunConfigError::Unsupported(_))
        ));

        let mut empty_instruction = valid();
        empty_instruction["dataset"]["instruction"] = Value::from("");
        assert!(matches!(
            validated(empty_instruction),
            Err(EvalRunConfigError::Unsupported(_))
        ));
    }

    #[test]
    fn numeric_limits_must_be_finite_and_positive() {
        let mut zero_calls = valid();
        zero_calls["agent"]["limits"]["model_calls"] = Value::from(0);
        assert!(matches!(
            validated(zero_calls),
            Err(EvalRunConfigError::Unsupported(_))
        ));

        let mut zero_tokens = valid();
        zero_tokens["agent"]["sampling"]["max_output_tokens"] = Value::from(0);
        assert!(matches!(
            validated(zero_tokens),
            Err(EvalRunConfigError::InvalidNumber(_))
        ));

        for wall in [serde_json::json!(0.0), serde_json::json!(-1.5)] {
            let mut value = valid();
            value["agent"]["limits"]["wall_time_seconds"] = wall;
            assert!(matches!(
                validated(value),
                Err(EvalRunConfigError::InvalidNumber(_))
            ));
        }
        let mut ok_wall = valid();
        ok_wall["agent"]["limits"]["wall_time_seconds"] = serde_json::json!(30.0);
        validated(ok_wall).expect("a positive wall limit validates");

        let mut zero_context = valid();
        zero_context["agent"]["limits"]["context_tokens"] = Value::from(0);
        assert!(matches!(
            validated(zero_context),
            Err(EvalRunConfigError::InvalidNumber(_))
        ));
    }

    /// A finite positive wall limit the runner cannot represent as a
    /// `Duration` must be refused *here*, not later: `--print-config`,
    /// `eval images` and `eval eligibility` all run this validator, and
    /// `eval run` refuses the same value in
    /// `crate::execution::task::timing::resolve_agent_allowance`
    /// (`Duration::try_from_secs_f64`). Before this check the preview
    /// printed `wall_time_seconds: 1e308` and exited 0 while the run exited
    /// 1 with "out of range".
    #[test]
    fn an_unrepresentable_wall_limit_is_refused_at_validation() {
        let mut huge = valid();
        huge["agent"]["limits"]["wall_time_seconds"] = serde_json::json!(1e308);
        let error = validated(huge).expect_err("1e308 s is not a representable duration");
        assert!(
            error
                .to_string()
                .contains("agent.limits.wall_time_seconds is out of range"),
            "{error}"
        );
        // Just inside the `u64::MAX`-seconds ceiling still validates, so the
        // check refuses nothing the runner accepts.
        let mut ok = valid();
        ok["agent"]["limits"]["wall_time_seconds"] = serde_json::json!(1e18);
        validated(ok).expect("1e18 s is representable");
    }

    #[test]
    fn non_finite_temperature_is_refused() {
        // JSON cannot express NaN/inf, so build the struct programmatically.
        let mut config = parse(valid()).expect("parses");
        config
            .agent
            .sampling
            .as_mut()
            .expect("sampling")
            .temperature = Some(f64::NAN);
        assert!(matches!(
            config.validate(),
            Err(EvalRunConfigError::InvalidNumber(_))
        ));
        config
            .agent
            .sampling
            .as_mut()
            .expect("sampling")
            .temperature = Some(f64::INFINITY);
        assert!(matches!(
            config.validate(),
            Err(EvalRunConfigError::InvalidNumber(_))
        ));
        config
            .agent
            .sampling
            .as_mut()
            .expect("sampling")
            .temperature = Some(-0.1);
        assert!(
            matches!(config.validate(), Err(EvalRunConfigError::InvalidNumber(_))),
            "a negative temperature 400s at a real server; refuse it at the boundary"
        );
        config
            .agent
            .sampling
            .as_mut()
            .expect("sampling")
            .temperature = Some(0.0);
        config
            .validate()
            .expect("greedy (0.0) is a valid temperature");
    }

    #[test]
    fn reserved_envelope_keys_are_refused_in_extras() {
        // The dataset formatter's merge gives extras replace semantics, but
        // the agent tail writes these keys itself — an authored extra would
        // duplicate them on the agent wire.
        for key in [
            "tools",
            "messages",
            "model",
            "stream",
            "stream_options",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
        ] {
            let mut value = valid();
            value["endpoint_profiles"]["echo"]["extra"] = serde_json::json!({ key: true });
            assert!(
                matches!(validated(value), Err(EvalRunConfigError::Unsupported(_))),
                "reserved extra key {key} must be refused"
            );
        }
        let mut value = valid();
        value["endpoint_profiles"]["echo"]["extra"] =
            serde_json::json!({ "custom_key": "custom_value" });
        validated(value).expect("a non-reserved extra validates");
    }

    #[test]
    fn credentials_stay_named_not_valued() {
        let mut value = valid();
        value["endpoint_profiles"]["echo"]["api_key_env"] = Value::from("MY_ENDPOINT_KEY");
        let config = parse(value).expect("parses");
        config.validate().expect("validates");
        assert_eq!(
            config.endpoint_profile().1.api_key_env.as_deref(),
            Some("MY_ENDPOINT_KEY")
        );
    }

    #[test]
    fn delegation_section_is_strict_and_positive() {
        let delegation = serde_json::json!({
            "max_depth": 1, "max_live": 1, "max_total": 2, "child_model_calls": 3
        });
        let mut value = valid();
        value["agent"]["delegation"] = delegation.clone();
        let config = parse(value).expect("parses");
        config
            .validate()
            .expect("a positive delegation section validates");
        assert_eq!(
            config
                .agent
                .delegation
                .as_ref()
                .map(|d| d.child_model_calls),
            Some(3)
        );
        // The suite plan document persists the validated config and reads it
        // back strictly on resume: the section must round-trip exactly, and
        // an absent section must stay absent (not `null`).
        let written = serde_json::to_value(&config).expect("serializes");
        assert_eq!(written["agent"]["delegation"], delegation);
        let reread: EvalRunConfig = serde_json::from_value(written).expect("reads back");
        assert_eq!(
            reread.agent.delegation.as_ref().map(|d| (
                d.max_depth,
                d.max_live,
                d.max_total,
                d.child_model_calls
            )),
            Some((1, 1, 2, 3))
        );
        let absent = serde_json::to_value(parse(valid()).expect("parses")).expect("serializes");
        assert!(
            absent["agent"].get("delegation").is_none(),
            "an absent delegation section is not serialized"
        );
        for field in ["max_depth", "max_live", "max_total", "child_model_calls"] {
            let mut value = valid();
            value["agent"]["delegation"] = delegation.clone();
            value["agent"]["delegation"][field] = Value::from(0);
            assert!(
                matches!(validated(value), Err(EvalRunConfigError::InvalidNumber(_))),
                "a zero delegation.{field} must be refused"
            );
        }
        let mut unknown = valid();
        unknown["agent"]["delegation"] = delegation;
        unknown["agent"]["delegation"]["child_tool_calls"] = Value::from(1);
        assert!(
            parse(unknown).is_err(),
            "unknown delegation keys are refused"
        );
    }
}

#[cfg(test)]
mod harbor_tests {
    use super::*;

    fn harbor() -> Value {
        serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {
                "kind": "harbor",
                "lock": "swe.lock.json",
                "repositories": { "https://example.invalid/tasks.git": "/srv/tasks" },
                "max_source_bytes": 1048576,
                "max_source_entries": 100,
                "tasks": ["gold"]
            },
            "endpoint_profiles": {
                "m": { "urls": ["http://127.0.0.1:8000/v1"], "model": "m", "streaming": true }
            },
            "agent": {
                "kind": "native",
                "preset": "aiperf-shell-v1",
                "limits": { "model_calls": 250 },
                "sampling": { "temperature": 0.7, "max_output_tokens": 4096 }
            },
            "sandbox": { "verifier_egress": "none" }
        })
    }

    fn validated(value: Value) -> Result<EvalRunConfig, EvalRunConfigError> {
        let config: EvalRunConfig = serde_json::from_value(value).expect("the document parses");
        config.validate().map(|()| config)
    }

    fn kubernetes() -> Value {
        let mut value = harbor();
        value["schema"] = EVAL_SCHEMA_V2_ID.into();
        value["sandbox"]["backend"] = "kubernetes".into();
        value["sandbox"]["kubernetes"] = serde_json::json!({
            "context":"explicit-cluster", "namespace":"user-eval", "prepared_images":"registry-images.json",
            "helper":{"image":{
                "schema":"aiperf.eval.registry-image/1", "repository":"registry.example/eval/helper",
                "manifest_digest":format!("sha256:{}", "a".repeat(64)),
                "config_digest":format!("sha256:{}", "b".repeat(64)),
                "platform":{"os":"linux","architecture":"amd64"}}, "binary_sha256":"c".repeat(64)}
        });
        value
    }

    #[test]
    fn kubernetes_pull_secret_references_are_explicit_unique_local_names() {
        assert!(
            validated(kubernetes())
                .unwrap()
                .sandbox
                .unwrap()
                .kubernetes
                .unwrap()
                .image_pull_secrets
                .is_empty()
        );
        let mut selected = kubernetes();
        selected["sandbox"]["kubernetes"]["image_pull_secrets"] =
            serde_json::json!(["nvcr-pull", "registry.example"]);
        let config = validated(selected).unwrap();
        assert_eq!(
            config
                .sandbox
                .unwrap()
                .kubernetes
                .unwrap()
                .image_pull_secrets,
            ["nvcr-pull", "registry.example"]
        );
        for length in [64, 253] {
            let mut long_name = kubernetes();
            long_name["sandbox"]["kubernetes"]["image_pull_secrets"] =
                serde_json::json!(["a".repeat(length)]);
            assert!(validated(long_name).is_ok());
        }
        for names in [
            serde_json::json!(["nvcr-pull", "nvcr-pull"]),
            serde_json::json!(["other/nvcr-pull"]),
            serde_json::json!([""]),
            serde_json::json!(["TOKEN=value"]),
            serde_json::json!(["UPPER"]),
            serde_json::json!(["a".repeat(254)]),
        ] {
            let mut invalid = kubernetes();
            invalid["sandbox"]["kubernetes"]["image_pull_secrets"] = names;
            assert!(validated(invalid).is_err());
        }
    }

    #[test]
    fn schema_boundary_preserves_current_policy_and_auto_docker_resolution() {
        let old = validated(harbor()).unwrap();
        assert_eq!(
            old.resolve_budgets(None).unwrap().policy,
            BudgetPolicy::CurrentV1
        );
        assert_eq!(
            old.resolve_budgets(None).unwrap().agent_provision_seconds,
            None
        );
        assert_eq!(old.sandbox.unwrap().backend, SandboxBackend::Auto);
        let mut new = harbor();
        new["schema"] = EVAL_SCHEMA_V2_ID.into();
        let new = validated(new).unwrap();
        assert_eq!(
            new.resolve_budgets(None).unwrap().policy,
            BudgetPolicy::ReadyV2
        );
        assert_eq!(
            new.resolve_budgets(None).unwrap().agent_provision_seconds,
            Some(600.0)
        );
        assert_eq!(new.sandbox.unwrap().backend, SandboxBackend::Auto);
        let mut old = harbor();
        old["run"] = serde_json::json!({"budgets":{}});
        assert!(validated(old).is_err());
        let mut old = kubernetes();
        old["schema"] = EVAL_SCHEMA_ID.into();
        assert!(validated(old).is_err());
    }

    #[test]
    fn compose_infrastructure_envelope_sums_stage_maxima_without_overriding_explicit_bounds() {
        use crate::model::wire::plan::{ComposeProjectPlan, ComposeServiceName};
        use crate::model::wire::task::topology::{
            ComposeMainSource, ComposeNetworkPolicy, HarborComposeTopology,
        };
        let topology = HarborComposeTopology {
            project: ComposeProjectPlan {
                definition_path: "environment/docker-compose.yaml".into(),
                services: std::collections::BTreeSet::from([ComposeServiceName::main()]),
                build_timeout: std::time::Duration::from_secs(900),
                startup_timeout: Some(std::time::Duration::from_secs(120)),
            },
            compose_file: Some(b"services: {}".to_vec()),
            extra_overlays: Vec::new(),
            main_source: ComposeMainSource::Build,
            storage_mb: None,
            environment_archive_digest:
                aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"archive"),
            writable_mount_targets: Vec::new(),
            network: ComposeNetworkPolicy::Public,
        };
        let config = validated(kubernetes()).unwrap();
        let effective = config
            .resolve_topology_budgets(None, Some(&topology))
            .unwrap();
        // Infrastructure envelope only: the inner runtime separately shares
        // the one 900s root start deadline across all task steps.
        assert_eq!(effective.agent_provision_seconds, Some(3180.0));
        assert_eq!(effective.sources[1], BudgetSource::ComposeStages);
        assert_eq!(effective.admission_wait_seconds, Some(600.0));
        let serialized = serde_json::to_value(&effective).unwrap();
        assert_eq!(serialized["sources"][1], "compose_stages");
        assert_eq!(serialized["agent_provision_seconds"], 3180.0);
        let mut value = kubernetes();
        value["run"] = serde_json::json!({"budgets":{"agent_provision_seconds":15.0}});
        let explicit = validated(value)
            .unwrap()
            .resolve_topology_budgets(None, Some(&topology))
            .unwrap();
        assert_eq!(explicit.agent_provision_seconds, Some(15.0));
        assert_eq!(explicit.sources[1], BudgetSource::Operator);
        let task_bound = config
            .resolve_topology_budgets(Some(45.0), Some(&topology))
            .unwrap();
        assert_eq!(task_bound.agent_provision_seconds, Some(45.0));
        assert_eq!(task_bound.sources[1], BudgetSource::TaskEnvironment);
    }

    #[test]
    fn ready_budgets_preserve_explicit_task_and_operator_allowances() {
        let mut value = kubernetes();
        value["run"] = serde_json::json!({"budgets":{"agent_provision_seconds":1800.0,"admission_wait_seconds":2400.0}});
        let config = validated(value).unwrap();
        let effective = config.resolve_budgets(Some(1200.0)).unwrap();
        assert_eq!(effective.admission_wait_seconds, Some(2400.0));
        assert_eq!(effective.agent_provision_seconds, Some(1800.0));
        assert_eq!(effective.verifier_provision_seconds, Some(1200.0));
        assert_eq!(
            effective.sources,
            [
                BudgetSource::Operator,
                BudgetSource::Operator,
                BudgetSource::TaskEnvironment
            ]
        );
        let serialized = serde_json::to_value(&effective).unwrap();
        let decoded: ResolvedBudgets = serde_json::from_value(serialized.clone()).unwrap();
        assert_eq!(decoded, effective);
        let mut unknown = serialized;
        unknown["hidden_aggregate_seconds"] = 30.into();
        assert!(serde_json::from_value::<ResolvedBudgets>(unknown).is_err());
        for bad in [0.0, -1.0, 1e-300, f64::NAN, f64::INFINITY, f64::MAX] {
            assert!(config.resolve_budgets(Some(bad)).is_err());
            let mut bad_config = config.clone();
            bad_config
                .run
                .as_mut()
                .unwrap()
                .budgets
                .as_mut()
                .unwrap()
                .agent_provision_seconds = Some(bad);
            assert!(bad_config.validate().is_err());
        }
        let mut value = kubernetes();
        value["run"] = serde_json::json!({"budgets":{"policy":"current_v1"}});
        assert!(validated(value).is_err());
    }

    #[test]
    fn image_publication_is_absent_unless_authored_and_then_fully_specified() {
        // Absent is the eager posture: nothing is published implicitly.
        let config = validated(kubernetes()).unwrap();
        assert!(
            config
                .sandbox
                .unwrap()
                .kubernetes
                .unwrap()
                .image_publication
                .is_none()
        );

        let mut value = kubernetes();
        value["sandbox"]["kubernetes"]["image_publication"] = serde_json::json!({
            "repository": "registry.example/team/images",
            "credentials": "docker-auths.json",
        });
        let publication = validated(value)
            .unwrap()
            .sandbox
            .unwrap()
            .kubernetes
            .unwrap()
            .image_publication
            .unwrap();
        assert_eq!(publication.repository, "registry.example/team/images");
        assert_eq!(publication.credentials, PathBuf::from("docker-auths.json"));
    }

    #[test]
    fn image_publication_refuses_a_scheme_tag_userinfo_or_absent_credential() {
        for repository in [
            "",
            " registry.example/team/images",
            "registry.example/team/images ",
            "https://registry.example/team/images",
            "registry.example/team/images:tag",
            "user@registry.example/team/images",
        ] {
            let mut value = kubernetes();
            value["sandbox"]["kubernetes"]["image_publication"] = serde_json::json!({
                "repository": repository,
                "credentials": "docker-auths.json",
            });
            assert!(validated(value).is_err(), "repository {repository:?}");
        }
        for credentials in ["", "."] {
            let mut value = kubernetes();
            value["sandbox"]["kubernetes"]["image_publication"] = serde_json::json!({
                "repository": "registry.example/team/images",
                "credentials": credentials,
            });
            let outcome = validated(value);
            if credentials.is_empty() {
                assert!(outcome.is_err(), "empty credentials");
            } else {
                assert!(outcome.is_ok(), "a relative path is accepted");
            }
        }
    }

    #[test]
    fn image_publication_accepts_a_registry_port_but_not_a_tag() {
        for repository in ["registry.example:5000/team/images", "localhost:5000/images"] {
            let mut value = kubernetes();
            value["sandbox"]["kubernetes"]["image_publication"] = serde_json::json!({
                "repository": repository,
                "credentials": "docker-auths.json",
            });
            assert!(validated(value).is_ok(), "repository {repository:?}");
        }
        // The tag is the last path segment's colon, not the host's port.
        for repository in ["registry.example/team/images:latest", "images:tag"] {
            let mut value = kubernetes();
            value["sandbox"]["kubernetes"]["image_publication"] = serde_json::json!({
                "repository": repository,
                "credentials": "docker-auths.json",
            });
            assert!(validated(value).is_err(), "repository {repository:?}");
        }
    }

    #[test]
    fn kubernetes_requires_explicit_context_namespace_and_registry_helper() {
        let config = validated(kubernetes()).unwrap();
        let kube = config.sandbox.unwrap().kubernetes.unwrap();
        kube.validate_context_names(["explicit-cluster"]).unwrap();
        assert!(kube.validate_context_names(["other-cluster"]).is_err());
        for field in ["context", "namespace", "prepared_images"] {
            let mut value = kubernetes();
            value["sandbox"]["kubernetes"][field] = "".into();
            assert!(validated(value).is_err(), "empty {field}");
        }
        for namespace in [
            "default",
            "dynamo-system",
            "kube-system",
            "kube-public",
            "kube-node-lease",
            "kube-reserved",
            "User",
            "user/eval",
            "-user",
            "user-",
            "user..eval",
        ] {
            let mut value = kubernetes();
            value["sandbox"]["kubernetes"]["namespace"] = namespace.into();
            assert!(validated(value).is_err(), "namespace {namespace}");
        }
        for field in ["manifest_digest", "config_digest"] {
            let mut value = kubernetes();
            value["sandbox"]["kubernetes"]["helper"]["image"][field] = "sha256:bad".into();
            assert!(validated(value).is_err());
        }
        let mut value = kubernetes();
        value["sandbox"]["kubernetes"]["helper"]["image"]["repository"] =
            format!("sha256:{}", "a".repeat(64)).into();
        assert!(validated(value).is_err());
        let mut value = kubernetes();
        value["sandbox"]["kubernetes"]["helper"]["binary_sha256"] = "bad".into();
        assert!(validated(value).is_err());
        let mut value = kubernetes();
        value["sandbox"]["kubernetes"]["current_context"] = true.into();
        assert!(serde_json::from_value::<EvalRunConfig>(value).is_err());
    }

    #[test]
    fn kubernetes_never_silently_selects_docker_or_external_capture() {
        for field in ["image", "image_ledger"] {
            let mut value = kubernetes();
            value["sandbox"][field] = "docker-local".into();
            assert!(validated(value).is_err());
        }
        let mut value = kubernetes();
        value["sandbox"]["backend"] = "auto".into();
        assert!(validated(value).is_err());
        let mut value = kubernetes();
        value["sandbox"]
            .as_object_mut()
            .unwrap()
            .remove("kubernetes");
        assert!(validated(value).is_err());
        // Installed providers run on Kubernetes with the endpoint's real
        // credential in the task's secret environment, exactly as Harbor
        // hands an installed agent its key (pinned Harbor
        // c3cc0d2ec06970486d80a574aa80d2a71289d762 `agents/installed/`).
        for provider in ["codex", "claude-code", "pi"] {
            let mut value = kubernetes();
            value["endpoint_profiles"]["m"]["api_key_env"] = "EVAL_MODEL_KEY".into();
            value["agent"] = serde_json::json!({"kind":"external","provider":provider});
            validated(value).unwrap();
        }
        // A command-only external agent has no Kubernetes mechanism: refuse
        // honestly rather than silently routing it to the native request plane.
        let mut value = kubernetes();
        value["agent"] = serde_json::json!({"kind":"external","command":["sleep", "1"]});
        let error = validated(value).unwrap_err().to_string();
        assert!(error.contains("requires agent.provider"));
        for verify in ["fresh", "in_place"] {
            let mut value = kubernetes();
            value["sandbox"]["verify"] = verify.into();
            validated(value).unwrap();
        }
    }

    #[test]
    fn a_harbor_document_validates_with_authored_verify_by_default() {
        let config = validated(harbor()).expect("validates");
        assert_eq!(config.dataset.kind(), DatasetKind::Harbor);
        let sandbox = config.sandbox.as_ref().expect("sandbox");
        assert_eq!(sandbox.verify, VerifyMode::Authored);
        assert_eq!(sandbox.verify.label(), "authored");
        assert_eq!(sandbox.verifier_egress.label(), "none");
        assert_eq!(
            config.agent.preset.expect("preset").id(),
            aiperf_core::model::agent::spec::AgentPresetId::AiperfShellV1
        );
    }

    #[test]
    fn harbor_visibility_defaults_private_and_is_strict() {
        for (marking, expected) in [
            (None, DatasetVisibility::Private),
            (Some("private"), DatasetVisibility::Private),
            (Some("public"), DatasetVisibility::Public),
        ] {
            let mut value = harbor();
            if let Some(marking) = marking {
                value["dataset"]["visibility"] = Value::from(marking);
            }
            let config = validated(value).expect("visibility document validates");
            assert!(
                matches!(config.dataset, DatasetConfig::Harbor { visibility, .. } if visibility == expected)
            );
            let serialized = serde_json::to_value(&config).unwrap();
            if expected == DatasetVisibility::Private {
                assert!(
                    serialized["dataset"].get("visibility").is_none(),
                    "old private plans keep their canonical serialization"
                );
            } else {
                assert_eq!(serialized["dataset"]["visibility"], "public");
            }
            let decoded: EvalRunConfig = serde_json::from_value(serialized).unwrap();
            assert!(
                matches!(decoded.dataset, DatasetConfig::Harbor { visibility, .. } if visibility == expected)
            );
        }
        for invalid in [
            serde_json::json!("Public"),
            serde_json::json!("unknown"),
            Value::Null,
            serde_json::json!(true),
        ] {
            let mut value = harbor();
            value["dataset"]["visibility"] = invalid;
            assert!(serde_json::from_value::<EvalRunConfig>(value).is_err());
        }
    }

    #[test]
    fn delegation_is_refused_with_the_swe_presets() {
        let mut value = harbor();
        value["agent"]["delegation"] = serde_json::json!({
            "max_depth": 1, "max_live": 1, "max_total": 1, "child_model_calls": 1
        });
        let error = validated(value).expect_err("refused");
        assert!(
            matches!(error, EvalRunConfigError::Unsupported(_))
                && error.to_string().contains("agent.delegation"),
            "{error}"
        );
    }

    #[test]
    fn verify_modes_and_offline_egress_parse() {
        let mut value = harbor();
        value["sandbox"] =
            serde_json::json!({ "verify": "in_place", "verifier_egress": "offline_prewarmed" });
        value["agent"]["preset"] = Value::from("aiperf-shell-editor-v1");
        let config = validated(value).expect("validates");
        let sandbox = config.sandbox.as_ref().unwrap();
        assert_eq!(sandbox.verify.label(), "in_place");
        assert_eq!(sandbox.verifier_egress.label(), "offline_prewarmed");
    }

    #[test]
    fn verifier_egress_defaults_to_the_tasks_authored_policy() {
        let mut value = harbor();
        value["sandbox"] = serde_json::json!({});
        let config = validated(value).expect("validates");
        let sandbox = config.sandbox.as_ref().unwrap();
        assert_eq!(sandbox.verifier_egress, VerifierEgress::Authored);
        assert_eq!(sandbox.verifier_egress.label(), "authored");
        assert_eq!(sandbox.verify, VerifyMode::Authored);
        let mut value = harbor();
        value["sandbox"]["verifier_egress"] = Value::from("authored");
        let config = validated(value).expect("validates");
        assert_eq!(
            config.sandbox.as_ref().unwrap().verifier_egress,
            VerifierEgress::Authored
        );
    }

    #[test]
    fn the_sandbox_is_strict() {
        let mut value = harbor();
        value["sandbox"]["image_ledgers"] = Value::from("x");
        assert!(serde_json::from_value::<EvalRunConfig>(value).is_err());
    }

    #[test]
    fn harbor_requires_a_sandbox_and_a_swe_preset() {
        let mut value = harbor();
        value.as_object_mut().unwrap().remove("sandbox");
        assert!(matches!(
            validated(value),
            Err(EvalRunConfigError::Unsupported(_))
        ));
        let mut value = harbor();
        value["agent"]["preset"] = Value::from("echo");
        assert!(matches!(
            validated(value),
            Err(EvalRunConfigError::Unsupported(_))
        ));
    }

    #[test]
    fn instruction_refuses_swe_presets_and_sandboxes() {
        let mut value = harbor();
        value["dataset"] = serde_json::json!({ "kind": "instruction", "instruction": "x" });
        assert!(matches!(
            validated(value),
            Err(EvalRunConfigError::Unsupported(_))
        ));
        let mut value = harbor();
        value["dataset"] = serde_json::json!({ "kind": "instruction", "instruction": "x" });
        value["agent"]["preset"] = Value::from("echo");
        assert!(
            matches!(validated(value), Err(EvalRunConfigError::Unsupported(_))),
            "an instruction run has no sandbox"
        );
    }

    #[test]
    fn selected_tasks_are_safe_path_components() {
        for tasks in [
            serde_json::json!([]),
            serde_json::json!(["../x"]),
            serde_json::json!(["a", "b/c"]),
            serde_json::json!(["a:b"]),
            serde_json::json!(["a\\b"]),
            serde_json::json!(["a\nb"]),
            serde_json::json!([" leading"]),
            serde_json::json!([".."]),
        ] {
            let mut value = harbor();
            value["dataset"]["tasks"] = tasks.clone();
            assert!(
                matches!(validated(value), Err(EvalRunConfigError::Unsupported(_))),
                "{tasks}"
            );
        }
    }

    #[test]
    fn harbor_repeated_selectors_are_not_openlab_duplicate_executions() {
        let mut value = harbor();
        value["dataset"]["tasks"] = serde_json::json!(["shared", "shared"]);
        let config = validated(value).expect("Harbor selectors are set-like name filters");
        assert!(matches!(config.dataset, DatasetConfig::Harbor { tasks, .. }
            if tasks == ["shared", "shared"]));
    }

    #[test]
    fn harbor_selections_may_repeat_an_authored_task_name() {
        // A V2 release may carry distinct members under one authored name;
        // execution identity is ordinal-qualified downstream.
        let mut value = harbor();
        value["dataset"]["tasks"] = serde_json::json!(["a", "a"]);
        assert!(validated(value).is_ok());
    }

    #[test]
    fn selected_task_names_preserve_harbor_punctuation_and_unicode() {
        for task in ["vue.$destroy", "任务", "a b", "a=b+@"] {
            let mut value = harbor();
            value["dataset"]["tasks"] = serde_json::json!([task]);
            assert!(validated(value).is_ok(), "{task:?}");
            assert!(!is_safe_path_segment(task), "profile alphabet stays strict");
        }
    }

    #[test]
    fn exact_selected_ordinals_are_optional_ordered_and_byte_absent_by_default() {
        let config = validated(harbor()).unwrap();
        assert!(
            serde_json::to_value(config).unwrap()["dataset"]
                .get("selected_ordinals")
                .is_none()
        );
        let mut value = harbor();
        value["dataset"]["selected_ordinals"] = serde_json::json!([1, 9]);
        let config = validated(value).unwrap();
        assert_eq!(config.task_count(), 2);
        assert_eq!(
            serde_json::to_value(config).unwrap()["dataset"]["selected_ordinals"],
            serde_json::json!([1, 9])
        );
        for ordinals in [
            serde_json::json!([]),
            serde_json::json!([1, 1]),
            serde_json::json!([9, 1]),
            serde_json::json!([-1]),
            serde_json::json!([4294967296_u64]),
        ] {
            let mut value = harbor();
            value["dataset"]["selected_ordinals"] = ordinals;
            assert!(
                serde_json::from_value::<EvalRunConfig>(value)
                    .map_or(true, |config| config.validate().is_err())
            );
        }
    }

    #[test]
    fn source_ceilings_and_command_timeouts_must_be_positive() {
        let mut value = harbor();
        value["dataset"]["max_source_bytes"] = Value::from(0);
        assert!(matches!(
            validated(value),
            Err(EvalRunConfigError::InvalidNumber(_))
        ));
        let mut value = harbor();
        value["agent"]["limits"]["command_timeout_seconds"] = serde_json::json!(0.0);
        assert!(matches!(
            validated(value),
            Err(EvalRunConfigError::InvalidNumber(_))
        ));
    }

    #[test]
    fn harbor_dataset_fields_are_strict() {
        let mut value = harbor();
        value["dataset"]["select"] = Value::from("eligible");
        assert!(
            serde_json::from_value::<EvalRunConfig>(value).is_err(),
            "select: eligible is not accepted yet (eval run does not consume eligibility)"
        );
        let mut value = harbor();
        value["dataset"]["instruction"] = Value::from("x");
        assert!(serde_json::from_value::<EvalRunConfig>(value).is_err());
    }

    #[test]
    fn suites_are_multi_task_multi_profile_or_run_sectioned() {
        let config = validated(harbor()).expect("validates");
        assert!(
            !config.is_suite(),
            "one task, one profile, no run: is single"
        );
        let mut value = harbor();
        value["dataset"]["tasks"] = serde_json::json!(["a", "b"]);
        assert!(validated(value).expect("validates").is_suite());
        let mut value = harbor();
        value["endpoint_profiles"]["n"] = serde_json::json!({ "urls": ["http://127.0.0.1:8001/v1"], "model": "n", "streaming": true });
        assert!(validated(value).expect("validates").is_suite());
        let mut value = harbor();
        value["run"] = serde_json::json!({});
        let config = validated(value).expect("validates");
        assert!(config.is_suite());
        let run = config.run_or_default();
        assert_eq!(run.repetitions, 1);
        assert_eq!(run.retry.max_trials, 3);
        assert_eq!(run.concurrency.trials, PoolSize::Auto);
        assert_eq!(run.concurrency.docker_ops, 8);
    }

    #[test]
    fn model_call_retries_have_a_finite_separate_attempt_bound() {
        let defaults = serde_json::to_value(RetryConfig::default()).unwrap();
        assert_eq!(defaults["model_call_max_attempts"], 3);
        let retry: RetryConfig = serde_json::from_value(serde_json::json!({
            "max_trials": 1, "model_call_max_attempts": 2
        }))
        .expect("finite physical retry bound decodes");
        assert_eq!(
            serde_json::to_value(retry).unwrap()["model_call_max_attempts"],
            2
        );
        for bad in [
            serde_json::json!(0),
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!(null),
            serde_json::json!("unbounded"),
        ] {
            assert!(
                serde_json::from_value::<RetryConfig>(serde_json::json!({
                    "max_trials": 1, "model_call_max_attempts": bad
                }))
                .is_err()
            );
        }
    }

    #[test]
    fn harbor_timeout_phase_overrides_replace_the_global_fallback() {
        // Harbor's phase-override selection at c3cc0d2.
        let multipliers = TimeoutMultipliers {
            general: Some(2.0),
            agent: Some(3.0),
            verifier: Some(0.5),
            agent_setup: Some(4.0),
            environment_build: Some(5.0),
        };
        let base = std::time::Duration::from_secs(10);
        for (phase, seconds) in [
            (None, 20),
            (multipliers.agent, 30),
            (multipliers.verifier, 5),
            (multipliers.agent_setup, 40),
            (multipliers.environment_build, 50),
        ] {
            assert_eq!(
                multipliers.scale(base, phase).unwrap(),
                std::time::Duration::from_secs(seconds)
            );
        }
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                TimeoutMultipliers {
                    general: Some(value),
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        assert!(
            TimeoutMultipliers {
                general: Some(f64::MAX),
                ..Default::default()
            }
            .scale(base, None)
            .is_err()
        );
        assert!(
            TimeoutMultipliers {
                general: Some(1e10),
                ..Default::default()
            }
            .scale(base, None)
            .is_ok()
        );
    }

    #[test]
    fn finite_nonpositive_harbor_multipliers_are_expired_not_absent() {
        // c3cc0d2's trial config has unconstrained floats;
        // phase overrides are selected on is-not-None.
        let base = std::time::Duration::from_secs(600);
        for factor in [0.0, -0.0, -1.0, -f64::MAX] {
            let multipliers = TimeoutMultipliers {
                general: Some(factor),
                ..Default::default()
            };
            multipliers.validate().unwrap();
            assert_eq!(
                multipliers.scale(base, None).unwrap(),
                std::time::Duration::ZERO
            );
            assert_eq!(
                multipliers.scale(base, Some(2.0)).unwrap(),
                std::time::Duration::from_secs(1200)
            );
            let positive = TimeoutMultipliers {
                general: Some(2.0),
                ..Default::default()
            };
            assert_eq!(
                positive.scale(base, Some(factor)).unwrap(),
                std::time::Duration::ZERO,
                "zero/negative phase override replaces the positive general value"
            );
            let mut document = harbor();
            document["run"] = serde_json::json!({"timeout_multipliers":{"general":factor}});
            validated(document).expect("finite signed multiplier is valid authoring");
            serde_json::to_value(multipliers).expect("authored factor stays finite in artifacts");
        }
        assert_eq!(
            TimeoutMultipliers {
                general: Some(1e-300),
                ..Default::default()
            }
            .scale(base, None)
            .unwrap(),
            std::time::Duration::ZERO,
            "sub-nanosecond positive budgets expire at available clock precision"
        );
    }

    #[test]
    fn the_run_section_parses_strictly_and_bounds_its_numbers() {
        let mut value = harbor();
        value["run"] = serde_json::json!({
            "repetitions": 4, "order": "interleaved", "seed": 20261002,
            "retry": { "max_trials": 3 },
            "concurrency": { "trials": 6, "verifiers": "auto", "docker_ops": 8 }
        });
        let config = validated(value).expect("validates");
        let run = config.run.as_ref().expect("run");
        assert_eq!(run.concurrency.trials, PoolSize::Fixed(6));
        assert_eq!(run.concurrency.verifiers, PoolSize::Auto);
        let mut value = harbor();
        value["run"] = serde_json::json!({ "repetitions": 0 });
        assert!(matches!(
            validated(value),
            Err(EvalRunConfigError::InvalidNumber(_))
        ));
        for concurrency in [
            serde_json::json!({ "trials": 0 }),
            serde_json::json!({ "verifiers": 0 }),
            serde_json::json!({ "docker_ops": 0 }),
        ] {
            let mut value = harbor();
            value["run"] = serde_json::json!({ "concurrency": concurrency });
            assert!(matches!(
                validated(value),
                Err(EvalRunConfigError::InvalidNumber(_))
            ));
        }
        let mut value = harbor();
        value["run"] = serde_json::json!({ "retry": { "max_trials": 0 } });
        assert!(matches!(
            validated(value),
            Err(EvalRunConfigError::InvalidNumber(_))
        ));
        for strict in [
            serde_json::json!({ "order": "serial" }),
            serde_json::json!({ "concurrency": { "trials": "many" } }),
            serde_json::json!({ "unknown": 1 }),
        ] {
            let mut value = harbor();
            value["run"] = strict.clone();
            assert!(
                serde_json::from_value::<EvalRunConfig>(value).is_err(),
                "{strict}"
            );
        }
    }

    #[test]
    fn harbor_task_selection_has_no_fixed_member_count_or_default_source_budget() {
        let mut value = harbor();
        let names: Vec<String> = (0..10_001).map(|i| format!("t{i}")).collect();
        value["dataset"]["tasks"] = serde_json::json!(names);
        value["dataset"]["selected_ordinals"] =
            serde_json::json!((0..10_001).collect::<Vec<u32>>());
        value["dataset"]
            .as_object_mut()
            .unwrap()
            .remove("max_source_bytes");
        value["dataset"]
            .as_object_mut()
            .unwrap()
            .remove("max_source_entries");
        let config = validated(value).expect("selection above 10,000 members");
        let DatasetConfig::Harbor {
            tasks,
            selected_ordinals,
            max_source_bytes,
            max_source_entries,
            ..
        } = config.dataset
        else {
            panic!("Harbor dataset");
        };
        assert_eq!(tasks.len(), 10_001);
        assert_eq!(selected_ordinals.unwrap().len(), 10_001);
        assert_eq!(max_source_bytes, u64::MAX);
        assert_eq!(max_source_entries, usize::MAX);

        let mut empty = harbor();
        empty["dataset"]["tasks"] = serde_json::json!([]);
        assert!(validated(empty).is_err());
    }

    #[test]
    fn harbor_lower_bound_only_counts_have_no_policy_ceiling() {
        // Harbor c3cc0d2 applies lower bounds only.
        let mut value = harbor();
        value["run"] = serde_json::json!({
            "repetitions": 65536,
            "retry": { "max_trials": 1001 },
            "concurrency": { "trials": 257, "verifiers": 1000, "docker_ops": 1000 }
        });
        let config = validated(value).expect("ordinary authored counts exceed old caps");
        assert_eq!(config.run.as_ref().unwrap().repetitions, 65536);
        assert_eq!(config.run.as_ref().unwrap().retry.max_trials, 1001);
        let mut large = harbor();
        large["run"] = serde_json::json!({ "repetitions": 1048577 });
        validated(large).expect("planning allocation is fallible, not a policy ceiling");
    }

    #[test]
    fn a_validated_document_round_trips_through_its_serialized_form() {
        let mut value = harbor();
        value["run"] = serde_json::json!({ "repetitions": 2, "seed": 7 });
        let config = validated(value).expect("validates");
        let bytes = serde_json::to_vec(&config).expect("serializes");
        let reparsed: EvalRunConfig = serde_json::from_slice(&bytes).expect("reparses strictly");
        reparsed.validate().expect("revalidates");
        assert_eq!(serde_json::to_vec(&reparsed).expect("serializes"), bytes);
    }
}

#[cfg(test)]
mod external_tests {
    use super::*;

    /// A valid `agent.kind: external` document over one Harbor member.
    fn external() -> Value {
        serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {
                "kind": "harbor",
                "lock": "tasks.lock.json",
                "repositories": { "https://example.invalid/tasks.git": "/srv/tasks" },
                "max_source_bytes": 1048576,
                "max_source_entries": 100,
                "tasks": ["inspect"]
            },
            "endpoint_profiles": {
                "keyless": { "urls": ["http://model.invalid:8000/v1"], "model": "m", "streaming": true }
            },
            "agent": {
                "kind": "external",
                "command": ["python3", "/environment/run.py"],
                "model_binding": "binding.toml",
                "limits": { "wall_time_seconds": 90.0 }
            },
            "sandbox": { "verifier_egress": "none" }
        })
    }

    fn validated(value: Value) -> Result<EvalRunConfig, EvalRunConfigError> {
        let config: EvalRunConfig = serde_json::from_value(value).expect("the document parses");
        config.validate().map(|()| config)
    }

    fn refusal(value: Value) -> String {
        validated(value)
            .expect_err("the document must be refused")
            .to_string()
    }

    #[test]
    fn provider_versions_are_optional_bounded_and_provider_only() {
        let mut value = external();
        value["agent"] = serde_json::json!({"kind": "external", "provider": "claude-code", "version": "2.1.0", "limits": {"wall_time_seconds": 90.0}});
        assert_eq!(
            validated(value.clone()).unwrap().agent.version.as_deref(),
            Some("2.1.0")
        );
        value["agent"]["version"] = "latest".into();
        assert!(validated(value.clone()).is_ok());
        for pin in ["", "2.1.0; id", "2.1.0\n", &"x".repeat(129)] {
            value["agent"]["version"] = pin.into();
            assert!(refusal(value.clone()).contains("agent.version"));
        }
        let mut command = external();
        command["agent"]["version"] = "2.1.0".into();
        assert!(refusal(command).contains("agent.version"));
    }

    /// Harbor parity: a Pi custom endpoint requires an API-key environment-variable
    /// reference, so a keyless pi run is refused at validation; a keyed pi
    /// profile is admitted on every wire dialect a profile can name (the
    /// provider build derives Pi's `api` style from the profile's type).
    #[test]
    fn pi_refuses_a_keyless_custom_endpoint() {
        let mut pi = external();
        pi["agent"] = serde_json::json!({"kind": "external", "provider": "pi"});
        let message = refusal(pi);
        assert!(
            message.contains("agent.provider: pi") && message.contains("API-key"),
            "{message}"
        );

        for (field, endpoint_type) in [
            ("api_key_env", "chat"),
            ("api_key_env", "responses"),
            ("api_key_env", "messages"),
        ] {
            let mut keyed = external();
            keyed["agent"] = serde_json::json!({"kind": "external", "provider": "pi"});
            keyed["endpoint_profiles"]["keyless"][field] = Value::from("PI_UNIT_KEY_VARIABLE");
            keyed["endpoint_profiles"]["keyless"]["type"] = Value::from(endpoint_type);
            validated(keyed).unwrap_or_else(|error| {
                panic!("pi with {field} on a {endpoint_type} profile admits: {error}")
            });
        }

        // A bearer token has no Pi custom-provider carrier (it would reach
        // the wire as `x-api-key`), so it does not satisfy the requirement.
        let mut bearer_only = external();
        bearer_only["agent"] = serde_json::json!({"kind": "external", "provider": "pi"});
        bearer_only["endpoint_profiles"]["keyless"]["bearer_token_env"] =
            Value::from("PI_UNIT_TOKEN_VARIABLE");
        let message = refusal(bearer_only);
        assert!(
            message.contains("agent.provider: pi") && message.contains("API-key"),
            "{message}"
        );
    }

    #[test]
    fn an_external_document_validates_into_its_view() {
        let config = validated(external()).expect("validates");
        let agent = config.agent.external().expect("the external view");
        assert_eq!(agent.command.unwrap(), ["python3", "/environment/run.py"]);
        assert_eq!(
            agent.model_binding,
            Some(std::path::Path::new("binding.toml"))
        );
        assert_eq!(agent.wall_time_seconds, Some(90.0));
        assert!(
            config.agent.native().is_err(),
            "an external agent has no native view"
        );
        // The wall limit is optional: the task's [agent].timeout_sec applies.
        let mut value = external();
        value["agent"]
            .as_object_mut()
            .unwrap()
            .remove("limits")
            .expect("the fixture sets limits");
        validated(value).expect("limits are optional for an external agent");
    }

    /// The new credential boundary: a keyed profile is refused at static
    /// validation, naming the profile and neither the variable nor a value.
    /// (The e2e canary proves the variable is never read.)
    #[test]
    fn profile_fields_the_external_agent_never_sees_are_refused() {
        for (field, value) in [
            ("extra", serde_json::json!({ "top_p": 0.9 })),
            ("concurrency", serde_json::json!(2)),
            ("use_legacy_max_tokens", serde_json::json!(true)),
        ] {
            let mut document = external();
            document["endpoint_profiles"]["keyless"][field] = value;
            let message = refusal(document);
            assert!(
                message.contains(&format!("refuses endpoint profile \"keyless\"'s {field}")),
                "{field}: {message}"
            );
        }
    }

    #[test]
    fn a_keyed_endpoint_profile_is_refused_for_an_external_agent() {
        let mut value = external();
        value["endpoint_profiles"]["keyless"]["api_key_env"] =
            Value::from("EXTERNAL_AGENT_UNIT_KEY_VARIABLE");
        let message = refusal(value);
        assert!(
            message.contains("refuses endpoint profile \"keyless\"")
                && message.contains("api_key_env")
                && message.contains("keyless endpoint"),
            "{message}"
        );
        assert!(
            !message.contains("EXTERNAL_AGENT_UNIT_KEY_VARIABLE"),
            "the refusal names the profile, never the variable: {message}"
        );
    }

    #[test]
    fn providers_refuse_unused_paths_and_extra_urls() {
        for (field, value) in [
            ("path", serde_json::json!("/custom")),
            (
                "urls",
                serde_json::json!(["http://keyless.invalid/v1", "http://other.invalid/v1"]),
            ),
        ] {
            let mut provider = external();
            provider["agent"] = serde_json::json!({"kind":"external", "provider":"codex", "limits":{"wall_time_seconds":90.0}});
            provider["endpoint_profiles"]["keyless"][field] = value;
            assert!(refusal(provider).contains(&format!("'s {field}:")));
        }
    }

    #[test]
    fn native_view_names_provider_only_fields_in_its_refusal() {
        for field in ["provider", "version"] {
            let mut value = serde_json::json!({"kind":"native"});
            value[field] = if field == "provider" {
                serde_json::json!("claude-code")
            } else {
                serde_json::json!("2.1.0")
            };
            let config: AgentConfig = serde_json::from_value(value).unwrap();
            assert!(
                config
                    .native()
                    .err()
                    .unwrap()
                    .to_string()
                    .contains(&format!("agent.{field}"))
            );
        }
    }

    /// Provider-bound bearer tokens use the CLI's credential carrier (Claude
    /// Code's `ANTHROPIC_AUTH_TOKEN` or Codex's ChatGPT `auth.json`), rather than
    /// the native Messages envelope. A chat profile may name `bearer_token_env`
    /// without `auth_type`; non-provider bearer profiles still require the native
    /// envelope.
    #[test]
    fn a_provider_bound_bearer_token_is_admitted_and_a_non_provider_bearer_refused() {
        let mut provider = external();
        provider["agent"] = serde_json::json!({
            "kind": "external",
            "provider": "claude-code",
            "limits": { "wall_time_seconds": 240.0 }
        });
        provider["endpoint_profiles"]["keyless"]["bearer_token_env"] =
            Value::from("ANTHROPIC_AUTH_TOKEN");
        let config = validated(provider).expect("a provider-bound bearer token admits");
        assert_eq!(
            config.endpoint_profile().1.bearer_token_env.as_deref(),
            Some("ANTHROPIC_AUTH_TOKEN")
        );

        // The safe-name check still applies to the provider bearer variable.
        let mut bad_name = external();
        bad_name["agent"] = serde_json::json!({
            "kind": "external",
            "provider": "codex",
            "limits": { "wall_time_seconds": 240.0 }
        });
        bad_name["endpoint_profiles"]["keyless"]["bearer_token_env"] = Value::from("NOT A NAME");
        assert!(
            refusal(bad_name)
                .contains("bearer_token_env requires a safe environment variable name"),
            "a provider bearer variable is still name-checked"
        );

        // A non-provider bearer on a chat profile is refused as before.
        let mut non_provider = external();
        non_provider["endpoint_profiles"]["keyless"]["bearer_token_env"] =
            Value::from("BEARER_TOKEN");
        let message = refusal(non_provider);
        assert!(
            message.contains("bearer auth requires a messages profile"),
            "{message}"
        );
    }

    #[test]
    fn a_provider_refuses_an_authored_command_and_a_model_binding() {
        // A provider builds the installed CLI's command: an authored command
        // is refused, not silently ignored.
        let mut with_command = external();
        with_command["agent"] = serde_json::json!({
            "kind": "external",
            "provider": "claude-code",
            "command": ["claude", "--print"],
            "limits": { "wall_time_seconds": 240.0 }
        });
        let message = refusal(with_command);
        assert!(
            message
                .contains("agent.provider builds the installed CLI's command; drop agent.command"),
            "{message}"
        );

        // A provider takes its endpoint from the profile: a model_binding is
        // refused, not silently dropped.
        let mut with_binding = external();
        with_binding["agent"] = serde_json::json!({
            "kind": "external",
            "provider": "claude-code",
            "model_binding": "binding.toml",
            "limits": { "wall_time_seconds": 240.0 }
        });
        let message = refusal(with_binding);
        assert!(
            message.contains(
                "agent.provider takes its endpoint from the profile, not agent.model_binding"
            ),
            "{message}"
        );
    }

    #[test]
    fn native_runner_fields_are_refused_for_an_external_agent() {
        for (field, value) in [
            ("preset", serde_json::json!("aiperf-shell-v1")),
            (
                "sampling",
                serde_json::json!({ "temperature": 0.0, "max_output_tokens": 16 }),
            ),
            (
                "delegation",
                serde_json::json!({ "max_depth": 1, "max_live": 1, "max_total": 1, "child_model_calls": 1 }),
            ),
        ] {
            let mut document = external();
            document["agent"][field] = value;
            let message = refusal(document);
            assert!(
                message.contains(&format!("agent.{field} configures the native runner")),
                "{field}: {message}"
            );
        }
        for field in [
            "model_calls",
            "command_timeout_seconds",
            "context_tokens",
            "max_parallel_tool_calls",
        ] {
            let mut document = external();
            document["agent"]["limits"][field] = Value::from(4);
            let message = refusal(document);
            assert!(
                message.contains(&format!(
                    "agent.limits.{field} configures the native runner"
                )),
                "{field}: {message}"
            );
        }
    }

    #[test]
    fn the_external_command_is_optional_and_bounded_when_authored() {
        let mut absent = external();
        absent["agent"].as_object_mut().unwrap().remove("command");
        assert!(
            validated(absent)
                .unwrap()
                .agent
                .external()
                .unwrap()
                .command
                .is_none()
        );
        for (case, command) in [
            ("empty", serde_json::json!([])),
            ("empty argument", serde_json::json!(["python3", ""])),
            ("NUL", serde_json::json!(["python3", "a\u{0}b"])),
            (
                "too many",
                Value::from(vec![Value::from("x"); MAX_EXTERNAL_COMMAND_ARGS + 1]),
            ),
            (
                "too large",
                serde_json::json!(["x".repeat(MAX_EXTERNAL_COMMAND_BYTES + 1)]),
            ),
            (
                // Under the raw bound, over it once each `'` encodes to 4 bytes.
                "quote-heavy",
                serde_json::json!(["'".repeat(MAX_EXTERNAL_COMMAND_BYTES / 2)]),
            ),
        ] {
            let mut document = external();
            document["agent"]["command"] = command;
            let message = refusal(document);
            assert!(message.contains("agent.command"), "{case}: {message}");
        }
        let mut bound = external();
        bound["agent"]["command"] = Value::from(vec![Value::from("x"); MAX_EXTERNAL_COMMAND_ARGS]);
        validated(bound).expect("the argument bound is inclusive");
    }

    #[test]
    fn command_only_has_no_endpoint_profile_or_binding() {
        let mut absent = external();
        absent["agent"]
            .as_object_mut()
            .unwrap()
            .remove("model_binding");
        assert!(refusal(absent.clone()).contains("takes no endpoint_profiles"));
        absent.as_object_mut().unwrap().remove("endpoint_profiles");
        absent["sandbox"]["verify"] = Value::from("in_place");
        assert!(
            validated(absent)
                .unwrap()
                .agent
                .external()
                .unwrap()
                .model_binding
                .is_none()
        );
        let mut empty = external();
        empty["agent"]["model_binding"] = Value::from("");
        assert!(refusal(empty).contains("agent.model_binding must name a file"));
    }

    #[test]
    fn an_external_agent_runs_one_member_against_one_profile() {
        let mut two_tasks = external();
        two_tasks["dataset"]["tasks"] = serde_json::json!(["a", "b"]);
        let mut two_profiles = external();
        two_profiles["endpoint_profiles"]["second"] = serde_json::json!({ "urls": ["http://model.invalid:8001/v1"], "model": "m", "streaming": true });
        let mut run = external();
        run["run"] = serde_json::json!({});
        for document in [two_tasks, two_profiles, run] {
            assert!(refusal(document).contains("one Harbor member against one endpoint profile"));
        }
    }

    #[test]
    fn external_agents_preserve_authored_and_explicit_verification_modes() {
        for (mode, expected) in [
            ("authored", VerifyMode::Authored),
            ("in_place", VerifyMode::InPlace),
            ("fresh", VerifyMode::Fresh),
        ] {
            let mut document = external();
            document["sandbox"]["verify"] = Value::from(mode);
            let config = validated(document).expect("external grading topology");
            assert_eq!(config.sandbox.unwrap().verify, expected);
        }
    }

    /// `capture.raw` on an external agent is refused, not silently ignored:
    /// the external agent's model client runs inside the task container,
    /// which the native client plane can never capture. (An explicit `false`
    /// is a user choice, not a capture request, and stays admissible.)
    #[test]
    fn the_external_agent_refuses_capture_raw() {
        let mut on = external();
        on["capture"] = serde_json::json!({ "raw": true });
        let message = refusal(on);
        assert!(
            message.contains("capture.raw") && message.contains("agent.kind: native"),
            "the refusal names the knob and its placement: {message}"
        );

        let mut off = external();
        off["capture"] = serde_json::json!({ "raw": false });
        validated(off).expect("raw: false is a valid external document");
    }

    #[test]
    fn a_non_positive_external_wall_limit_is_refused() {
        for wall in [0.0, -1.0] {
            let mut document = external();
            document["agent"]["limits"]["wall_time_seconds"] = Value::from(wall);
            assert!(matches!(
                validated(document),
                Err(EvalRunConfigError::InvalidNumber(_))
            ));
        }
    }

    /// The native view still requires its fields now that they are optional
    /// in the DTO, and a native section never serializes the external keys.
    #[test]
    fn a_native_agent_requires_its_fields_and_omits_the_external_keys() {
        let mut document = external();
        document["agent"] = serde_json::json!({
            "kind": "native",
            "preset": "aiperf-shell-v1",
            "limits": { "model_calls": 4 },
            "sampling": { "temperature": 0.0, "max_output_tokens": 16 }
        });
        let config = validated(document.clone()).expect("a native document validates");
        let written = serde_json::to_value(&config.agent).expect("serializes");
        assert!(written.get("command").is_none() && written.get("model_binding").is_none());
        for (field, needle) in [
            ("preset", "requires agent.preset"),
            ("sampling", "requires agent.sampling"),
        ] {
            let mut missing = document.clone();
            missing["agent"].as_object_mut().unwrap().remove(field);
            assert!(refusal(missing).contains(needle), "{field}");
        }
        let mut no_calls = document.clone();
        no_calls["agent"]["limits"]
            .as_object_mut()
            .unwrap()
            .remove("model_calls");
        let defaulted =
            validated(no_calls.clone()).expect("aiperf-shell presets use Harbor's default");
        assert_eq!(
            defaulted.agent.native().unwrap().model_calls,
            HARBOR_DEFAULT_MODEL_CALLS
        );
        for preset in ["aiperf-shell-v1", "aiperf-shell-editor-v1"] {
            no_calls["agent"]["preset"] = Value::from(preset);
            assert_eq!(
                validated(no_calls.clone())
                    .unwrap()
                    .agent
                    .native()
                    .unwrap()
                    .model_calls,
                1_000_000
            );
        }
        no_calls["dataset"] = serde_json::json!({ "kind": "instruction", "instruction": "echo" });
        no_calls.as_object_mut().unwrap().remove("sandbox");
        no_calls["agent"]["preset"] = Value::from("echo");
        assert!(refusal(no_calls).contains("requires agent.limits.model_calls"));
        let mut command = document;
        command["agent"]["command"] = serde_json::json!(["true"]);
        assert!(refusal(command).contains("configure agent.kind: external"));
    }

    #[test]
    fn local_and_git_are_strict_single_task_command_only_datasets() {
        for dataset in [
            serde_json::json!({ "kind": "local", "path": "./task" }),
            serde_json::json!({ "kind": "git", "repository": "./repo", "revision": "a".repeat(40), "path": "task" }),
        ] {
            let mut document = external();
            document["dataset"] = dataset;
            document
                .as_object_mut()
                .unwrap()
                .remove("endpoint_profiles");
            document["agent"]
                .as_object_mut()
                .unwrap()
                .remove("model_binding");
            document["sandbox"] = serde_json::json!({ "verify": "in_place", "backend": "docker", "workdir": "/work", "image": "alpine:3.20" });
            let config = validated(document.clone()).unwrap();
            assert!(!config.is_suite());
            assert!(config.endpoint_profiles.is_empty());
            document["run"] = serde_json::json!({});
            assert!(refusal(document).contains("runs one trial"));
        }
    }

    #[test]
    fn native_local_git_raw_capture_refuses_unproven_routes() {
        let mut native = external();
        native["agent"] = serde_json::json!({
            "kind": "native", "preset": "aiperf-shell-v1",
            "limits": { "model_calls": 4 },
            "sampling": { "temperature": 0.0, "max_output_tokens": 16 }
        });
        for dataset in [
            serde_json::json!({ "kind": "local", "path": "task" }),
            serde_json::json!({ "kind": "git", "repository": "repo", "revision": "a".repeat(40), "path": "task" }),
        ] {
            let mut document = native.clone();
            document["dataset"] = dataset;
            for capture in [None, Some(serde_json::json!({ "raw": false }))] {
                if let Some(capture) = capture {
                    document["capture"] = capture;
                } else {
                    document.as_object_mut().unwrap().remove("capture");
                }
                assert!(!validated(document.clone()).unwrap().capture_raw_enabled());
            }
            document["capture"] = serde_json::json!({ "raw": true });
            assert!(
                refusal(document.clone())
                    .contains("not yet supported for dataset.kind: local or git")
            );
            // A caller holding an unvalidated config still cannot enable the
            // request plane flags or trial.json's client_capture member.
            assert!(
                !serde_json::from_value::<EvalRunConfig>(document)
                    .unwrap()
                    .capture_raw_enabled()
            );
        }
        native["capture"] = serde_json::json!({ "raw": true });
        assert!(validated(native).unwrap().capture_raw_enabled());
    }

    #[test]
    fn local_image_provenance_refusals_are_typed_and_explicit() {
        let mut document = external();
        document["dataset"] = serde_json::json!({ "kind": "local", "path": "task" });
        document
            .as_object_mut()
            .unwrap()
            .remove("endpoint_profiles");
        document["agent"]
            .as_object_mut()
            .unwrap()
            .remove("model_binding");
        validated(document.clone()).unwrap();
        document["sandbox"]["image_ledger"] = Value::from("images.jsonl");
        assert!(matches!(
            validated(document),
            Err(EvalRunConfigError::LocalImageLedger)
        ));
    }

    #[test]
    fn local_git_paths_and_overrides_refuse_ambiguous_values() {
        let mut document = external();
        document["dataset"] = serde_json::json!({ "kind": "local", "path": "task" });
        document
            .as_object_mut()
            .unwrap()
            .remove("endpoint_profiles");
        document["agent"]
            .as_object_mut()
            .unwrap()
            .remove("model_binding");
        for (field, value) in [
            ("image", ""),
            ("image", "--help"),
            ("workdir", "relative"),
            ("workdir", "/work/../tests"),
        ] {
            let mut bad = document.clone();
            bad["sandbox"][field] = Value::from(value);
            assert!(refusal(bad).contains(&format!("sandbox.{field}")));
        }
        let mut bad = document.clone();
        bad["sandbox"]["backend"] = Value::from("local");
        assert!(serde_json::from_value::<EvalRunConfig>(bad).is_err());
        for (revision, path) in [
            ("main".to_owned(), "task"),
            ("g".repeat(40), "task"),
            ("a".repeat(39), "task"),
            ("a".repeat(41), "task"),
            ("a".repeat(63), "task"),
            ("a".repeat(65), "task"),
            ("a".repeat(40), "../task"),
        ] {
            let mut bad = document.clone();
            bad["dataset"] = serde_json::json!({ "kind": "git", "repository": "repo", "revision": revision, "path": path });
            assert!(validated(bad).is_err());
        }
        // Pinned Harbor accepts full SHA-1/SHA-256 hex IDs in either case;
        // acquisition preserves the authored ID and normalizes safe task paths.
        for revision in [
            "A".repeat(40),
            "aB".repeat(20),
            "a".repeat(64),
            "AB".repeat(32),
        ] {
            for path in ["task", "nested/../task"] {
                let mut accepted = document.clone();
                accepted["dataset"] = serde_json::json!({
                    "kind": "git", "repository": "repo", "revision": &revision, "path": path
                });
                let config = validated(accepted).expect("oracle-compatible immutable Git source");
                assert!(matches!(config.dataset,
                    DatasetConfig::Git { revision: actual, path: actual_path, .. }
                    if actual == revision && actual_path == path));
            }
        }
    }

    #[test]
    fn git_repository_urls_refuse_embedded_credentials() {
        let mut document = external();
        document["dataset"] = serde_json::json!({
            "kind": "git",
            "repository": "https://user:token@example.invalid/tasks.git",
            "revision": "a".repeat(40),
            "path": "task"
        });
        document
            .as_object_mut()
            .unwrap()
            .remove("endpoint_profiles");
        document["agent"]
            .as_object_mut()
            .unwrap()
            .remove("model_binding");
        assert!(refusal(document.clone()).contains("refuses URL credentials"));
        // URL userinfo is refused even when it names no secret (the
        // conventional ssh:// username): credentials never enter the eval
        // document. The password-only arm pins `|| url.password().is_some()`:
        // deleting it must fail this test. The SCP-style reference is not a
        // URL and stays admitted.
        for repository in [
            "https://user@example.invalid/tasks.git",
            "ssh://git@example.invalid/tasks.git",
            "https://:token@example.invalid/tasks.git",
        ] {
            let mut bad = document.clone();
            bad["dataset"]["repository"] = Value::from(repository);
            assert!(
                refusal(bad).contains("refuses URL credentials"),
                "{repository}"
            );
        }
        document["dataset"]["repository"] = Value::from("git@example.invalid:tasks/repo.git");
        validated(document).expect("the SCP-style reference carries no URL userinfo");
    }

    #[test]
    fn non_local_datasets_refuse_sandbox_image_workdir_and_backend_overrides() {
        for (field, value) in [
            ("image", Value::from("alpine:3.20")),
            ("workdir", Value::from("/work")),
            ("backend", Value::from("docker")),
        ] {
            let mut bad = external();
            bad["sandbox"][field] = value;
            assert!(
                refusal(bad).contains("apply only to dataset.kind: local or git"),
                "{field}"
            );
        }
    }

    /// The external section round-trips through serde (the plan document is
    /// re-read strictly).
    #[test]
    fn an_external_section_round_trips() {
        let config = validated(external()).expect("validates");
        let written = serde_json::to_value(&config).expect("serializes");
        let reread = validated(written).expect("the written document re-validates");
        let agent = reread.agent.external().expect("external view");
        assert_eq!(agent.command.unwrap(), ["python3", "/environment/run.py"]);
    }
}
