// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Strict native normalization for the executable Harbor task package contract.

mod resource;

use resource::resolve_size_mb;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Component, Path},
    time::Duration,
};

use serde::Deserialize;
use tempfile::TempDir;

use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::import::HarborImportError;
use crate::model::wire::mcp::{
    McpServerSpec, McpTransport, has_literal_header_credential, is_valid_mcp_header_name,
    validate_embedded_templates,
};
use crate::model::wire::package::{NativeGraphPackageDraft, NativeGraphPackagePlan};
use crate::model::wire::plan::{
    ArtifactSpec, BenchmarkExecutionPlan, BenchmarkStepPlan, ComposeProjectPlan,
    ComposeServiceName, ContainerResources, EnvBinding, EnvironmentPlan, HealthcheckPlan,
    ImageSource, MultiStepRewardStrategy, NetworkPolicy, PhasePlan, StepMinReward,
    VerifierCollectHook, VerifierEnvironmentDefinition, VerifierPlan,
    shared_workdir_conflicts_reserved_verifier_path,
};
use crate::model::wire::verifier::VerifierMode;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use super::{AcquiredSource, source_snapshot::ExecutableSourceView};
use crate::source::package::{NativeGraphSectionDto, resolve_native_graph_package};

/// Executable material retained from one strict Harbor task package.
#[derive(Clone, Debug, PartialEq)]
pub struct HarborTaskPackage {
    id: String,
    provenance: Option<HarborTaskProvenance>,
    instruction: String,
    environment: String,
    verifier: String,
    agent_command: Vec<String>,
    verifier_command: Vec<String>,
    verifier_mode: VerifierMode,
    declared_artifacts: Vec<String>,
    identity_digest: ArtifactDigest,
    source: AcquiredSource,
    is_standard_directory: bool,
    container_resources: Option<ContainerResources>,
    timeouts: Option<(Duration, Duration)>,
    execution_plan: BenchmarkExecutionPlan,
    native_graph: Option<NativeGraphPackagePlan>,
}

/// Descriptive Harbor manifest fields retained without changing executable identity.
#[derive(Clone, Debug, PartialEq)]
pub struct HarborTaskProvenance {
    /// Authored package version, when supplied.
    pub version: Option<String>,
    /// Human-readable task description.
    pub description: String,
    /// Authored package authors.
    pub authors: Vec<HarborTaskAuthor>,
    /// Authored search keywords.
    pub keywords: Vec<String>,
    /// Arbitrary typed TOML metadata retained from the bounded source snapshot.
    pub metadata: BTreeMap<String, toml::Value>,
    /// Root-environment requests carried as authored records (see
    /// [`HarborAdvisoryEnvironment`] for what is enforced).
    pub advisory_environment: HarborAdvisoryEnvironment,
}

/// Root `[environment]` requests carried as authored records.
///
/// A standard task that authors any of them is admitted for compatibility; schema 1.1
/// `native_graph` packages still refuse them. They do not change the executable identity.
/// `build_timeout` is enforced, not advisory: the bound task enforces it as the image
/// build (and prebuilt acquisition) deadline on the plain-Dockerfile path. Harbor bounds
/// the whole environment start — build, container open and upload — by it as one umbrella;
/// AIPerf bounds the open and upload phases separately, so
/// the authored value is not a whole-start umbrella here and stays recorded for the run's
/// environment labels. `storage_mb` and `startup_timeout` remain recorded, not enforced.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HarborAdvisoryEnvironment {
    /// Requested disk size in MiB from `storage_mb` or legacy `storage`; no quota is applied.
    pub storage_mb: Option<i64>,
    /// Requested environment-start deadline of a task without a Compose file. Enforced as
    /// the image build/prebuilt-acquisition deadline (Harbor's default when unauthored is
    /// [`HarborTaskPackage::DEFAULT_ENVIRONMENT_BUILD_TIMEOUT`]); not a whole-start
    /// umbrella, because container open and upload keep their own bounded budgets.
    pub build_timeout: Option<Duration>,
    /// Authored startup timeout of a task without a Compose file; not enforced.
    pub startup_timeout: Option<Duration>,
}

impl HarborAdvisoryEnvironment {
    /// Returns whether the task requested anything that AIPerf does not enforce.
    pub const fn has_unenforced_requests(&self) -> bool {
        self.storage_mb.is_some() || self.build_timeout.is_some() || self.startup_timeout.is_some()
    }
}

/// Authored Harbor package author.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborTaskAuthor {
    /// Name of the author.
    pub name: String,
    /// Optional contact address.
    pub email: Option<String>,
}

impl HarborTaskPackage {
    /// Harbor's default `[environment].build_timeout_sec`: the environment
    /// image build deadline when the task authors none. Every plain-Dockerfile
    /// build path binds the
    /// authored value or this default; a deadline-less build request falls back
    /// to it as the last-resort bound.
    pub const DEFAULT_ENVIRONMENT_BUILD_TIMEOUT: Duration = Duration::from_secs(600);

    /// Own the complete admitted environment tree as a deterministic startup payload.
    /// This reads captured bytes, never the source path or withheld verifier assets.
    pub fn environment_archive(&self) -> Result<Vec<u8>, HarborImportError> {
        if self
            .execution_plan
            .environment()
            .image_source()
            .reference()
            .is_some()
            && !self.source.contains_path("environment")
        {
            // A prebuilt-only task need not author an environment directory.
            // Preserve an empty startup payload, never borrow host contents.
            return tar::Builder::new(Vec::new()).into_inner().map_err(|_| {
                HarborImportError::InvalidPackage("encoding empty prebuilt environment tree".into())
            });
        }
        self.source.archive_subtree("environment")
    }

    /// Exact admitted root context identity, including a prebuilt-only absent tree.
    pub fn environment_context_digest(&self) -> Result<ArtifactDigest, HarborImportError> {
        let view = if self.source.contains_path("environment") {
            ExecutableSourceView::selected_roots(["environment"])?
        } else {
            ExecutableSourceView::EmptyTree
        };
        self.source.executable_source_digest(&view)
    }

    /// Archive an admitted independent verifier context without reading host paths.
    pub fn verifier_environment_archive(
        &self,
        definition: &VerifierEnvironmentDefinition,
    ) -> Result<Vec<u8>, HarborImportError> {
        if !self
            .execution_plan
            .steps()
            .iter()
            .any(|step| step.verifier().definition() == Some(definition))
        {
            return Err(HarborImportError::InvalidPackage(
                "verifier definition does not belong to this package".into(),
            ));
        }
        if self.source.contains_path(definition.source_root()) {
            self.source.archive_subtree(definition.source_root())
        } else {
            tar::Builder::new(Vec::new()).into_inner().map_err(|_| {
                HarborImportError::InvalidPackage("encoding empty prebuilt verifier tree".into())
            })
        }
    }

    /// Read a selected private Compose document from the admitted source snapshot.
    pub fn verifier_compose_document(
        &self,
        definition: &VerifierEnvironmentDefinition,
    ) -> Result<Option<&[u8]>, HarborImportError> {
        if !self
            .execution_plan
            .steps()
            .iter()
            .any(|step| step.verifier().definition() == Some(definition))
        {
            return Err(HarborImportError::InvalidPackage(
                "verifier definition does not belong to this package".into(),
            ));
        }
        definition
            .compose()
            .map(|plan| self.source.read(plan.definition_path()))
            .transpose()
    }

    /// Whether the retained source contains `environment/Dockerfile`, matching
    /// Harbor's existence test. Admitted Git links have already been materialized;
    /// no mutable host path or symlink is followed to derive this fact.
    pub fn has_environment_dockerfile(&self) -> bool {
        self.source.contains_path("environment/Dockerfile")
    }

    /// Whether Harbor uploads loose root-environment contents for a prebuilt
    /// image. Eligibility is derived only from the admitted source snapshot.
    pub fn needs_prebuilt_environment_install(&self) -> bool {
        self.execution_plan
            .environment()
            .image_source()
            .reference()
            .is_some()
            && !self.source.contains_path("environment/Dockerfile")
            && !self.source.contains_path("environment/docker-compose.yaml")
            && self.source.contains_descendant("environment")
    }

    /// Return the original captured Compose document, not a reconstructed field subset.
    pub fn compose_document(&self) -> Result<Option<&[u8]>, HarborImportError> {
        self.execution_plan
            .compose()
            .map(|plan| self.source.read(plan.definition_path()))
            .transpose()
    }

    /// Returns the authored task identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Returns descriptive manifest provenance for a standard Harbor task.
    pub fn provenance(&self) -> Option<&HarborTaskProvenance> {
        self.provenance.as_ref()
    }

    /// Returns the authored instruction presented to the agent.
    pub fn instruction(&self) -> &str {
        &self.instruction
    }

    /// Returns the immutable environment artifact identity.
    pub fn environment(&self) -> &str {
        &self.environment
    }

    /// Returns the immutable verifier artifact identity.
    pub fn verifier(&self) -> &str {
        &self.verifier
    }

    /// Returns the exact argv used to invoke the agent.
    pub fn agent_command(&self) -> &[String] {
        &self.agent_command
    }

    /// Returns the exact argv used to invoke the verifier.
    pub fn verifier_command(&self) -> &[String] {
        &self.verifier_command
    }

    /// Returns the task-authored verifier topology.
    pub const fn verifier_mode(&self) -> VerifierMode {
        self.verifier_mode
    }

    /// Returns normalized absolute artifact paths in authored order.
    pub fn declared_artifacts(&self) -> &[String] {
        &self.declared_artifacts
    }

    /// Returns the digest of the complete authored package bytes.
    pub fn source_digest(&self) -> ArtifactDigest {
        self.source.source_digest()
    }

    /// Borrows the complete retained source without reopening its original location.
    pub fn retained_source(&self) -> &AcquiredSource {
        &self.source
    }

    pub fn calculated_harbor_sha256(&self) -> Result<String, HarborImportError> {
        self.source.harbor_sha256()
    }

    /// Returns the immutable, exactly acquired package bytes.
    pub fn source_bytes(&self) -> &[u8] {
        self.source.primary_bytes()
    }

    /// Returns the canonical normalized package identity used by the task reference.
    pub fn identity_digest(&self) -> ArtifactDigest {
        self.identity_digest.clone()
    }

    /// Reports whether this package originated from a standard task directory.
    pub const fn is_standard_directory(&self) -> bool {
        self.is_standard_directory
    }

    /// Returns authored CPU and memory limits for a standard task container.
    pub const fn container_resources(&self) -> Option<ContainerResources> {
        self.container_resources
    }

    /// Returns authored agent and verifier execution timeouts, when configured.
    pub const fn timeouts(&self) -> Option<(Duration, Duration)> {
        self.timeouts
    }

    /// Returns the immutable execution plan compiled during import.
    pub fn execution_plan(&self) -> &BenchmarkExecutionPlan {
        &self.execution_plan
    }

    /// Returns the complete normalized standard-task program for live admission.
    ///
    /// Import already resolves Harbor's public-network defaults and each step's
    /// authored overlays against its selected environment. Re-projecting root
    /// networks here would overwrite those per-step choices. Runtime/provider
    /// overlays remain with their owning bindings, not the package identity.
    pub fn live_execution_plan(&self) -> Result<BenchmarkExecutionPlan, HarborImportError> {
        if !self.is_standard_directory || self.native_graph.is_some() {
            return Err(HarborImportError::InvalidPackage(
                "live execution requires an ordinary standard task".to_owned(),
            ));
        }
        Ok(self.execution_plan.clone())
    }

    /// Returns the resolved schema-1.1 NativeGraph plan when this task selects it.
    pub fn native_graph(&self) -> Option<&NativeGraphPackagePlan> {
        self.native_graph.as_ref()
    }

    pub fn materialize_source(&self) -> Result<MaterializedSource, EvalExecutionError> {
        let lease = tempfile::tempdir()
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        self.materialize_source_into(lease.path())?;
        Ok(MaterializedSource { lease })
    }

    pub fn materialize_source_into(&self, destination: &Path) -> Result<(), EvalExecutionError> {
        self.source
            .materialize_into(destination)
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))
    }
}

pub struct MaterializedSource {
    lease: TempDir,
}

impl MaterializedSource {
    pub fn root(&self) -> &Path {
        self.lease.path()
    }

    /// A materialization over an existing temporary directory (suite tests
    /// build synthetic bound tasks without a lock).
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_temp_dir(lease: TempDir) -> Self {
        Self { lease }
    }
}

pub(super) struct NormalizedPackageDraft {
    id: String,
    provenance: Option<HarborTaskProvenance>,
    instruction: String,
    environment: String,
    verifier: String,
    agent_command: Vec<String>,
    verifier_command: Vec<String>,
    verifier_mode: VerifierMode,
    declared_artifacts: Vec<String>,
    is_standard_directory: bool,
    container_resources: Option<ContainerResources>,
    timeouts: Option<(Duration, Duration)>,
    execution_plan: BenchmarkExecutionPlan,
    native_graph: Option<NativeGraphPackagePlan>,
}

impl NormalizedPackageDraft {
    pub(super) fn id(&self) -> &str {
        &self.id
    }

    pub(super) fn agent_command(&self) -> &[String] {
        &self.agent_command
    }

    pub(super) fn verifier_command(&self) -> &[String] {
        &self.verifier_command
    }

    pub(super) fn execution_plan(&self) -> &BenchmarkExecutionPlan {
        &self.execution_plan
    }

    pub(super) fn native_graph(&self) -> Option<&NativeGraphPackagePlan> {
        self.native_graph.as_ref()
    }

    pub(super) fn into_package(
        self,
        source: AcquiredSource,
        identity_digest: ArtifactDigest,
    ) -> HarborTaskPackage {
        HarborTaskPackage {
            id: self.id,
            provenance: self.provenance,
            instruction: self.instruction,
            environment: self.environment,
            verifier: self.verifier,
            agent_command: self.agent_command,
            verifier_command: self.verifier_command,
            verifier_mode: self.verifier_mode,
            declared_artifacts: self.declared_artifacts,
            identity_digest,
            source,
            is_standard_directory: self.is_standard_directory,
            container_resources: self.container_resources,
            timeouts: self.timeouts,
            execution_plan: self.execution_plan,
            native_graph: self.native_graph,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PackageTaskDto {
    id: String,
    instruction: String,
    environment: String,
    verifier: String,
    agent_command: Vec<String>,
    verifier_command: Vec<String>,
    declared_artifacts: Vec<String>,
}

pub(super) fn normalize(
    source: &AcquiredSource,
) -> Result<(NormalizedPackageDraft, ExecutableSourceView), HarborImportError> {
    let bytes = source.primary_bytes();
    let task = serde_json::from_slice::<PackageTaskDto>(bytes)
        .map_err(|error| HarborImportError::InvalidPackage(error.to_string()))?;
    if task.instruction.trim().is_empty() {
        return Err(HarborImportError::InvalidPackage(
            "instruction must not be empty".to_owned(),
        ));
    }
    validate_command("agent_command", &task.agent_command)?;
    validate_command("verifier_command", &task.verifier_command)?;
    let declared_artifacts = normalize_declared_artifacts(task.declared_artifacts)?;
    let environment = ArtifactDigest::parse(task.environment.clone())
        .map_err(|error| HarborImportError::InvalidPackage(error.to_string()))?;
    ArtifactDigest::parse(task.verifier.clone())
        .map_err(|error| HarborImportError::InvalidPackage(error.to_string()))?;
    let environment_plan = EnvironmentPlan {
        image_source: ImageSource::legacy_artifact(environment.clone()),
        resources: None,
        accelerators: Default::default(),
        mcp_servers: Vec::new(),
        skills_dir: None,
        workdir: None,
        user: None,
        env: BTreeMap::new(),
        network: NetworkPolicy::public(),
        healthcheck: None,
    };
    let agent = PhasePlan {
        user: None,
        env: BTreeMap::new(),
        network: NetworkPolicy::public(),
        timeout: None,
    };
    let verifier = VerifierPlan {
        phase: PhasePlan {
            user: None,
            env: BTreeMap::new(),
            network: NetworkPolicy::public(),
            timeout: None,
        },
        mode: VerifierMode::Separate,
        environment: environment_plan.clone(),
        storage_mb: None,
        definition: None,
    };
    let artifacts = declared_artifacts
        .iter()
        .cloned()
        .map(ArtifactSpec::exact_file)
        .collect::<Vec<_>>();
    let execution_plan = BenchmarkExecutionPlan {
        environment: environment_plan.clone(),
        agent: agent.clone(),
        verifier: verifier.clone(),
        artifacts: artifacts.clone(),
        compose: None,
        steps: vec![BenchmarkStepPlan::new(
            "default".to_owned(),
            task.instruction.clone(),
            "tests".to_owned(),
            agent,
            verifier,
            artifacts,
        )],
        has_explicit_steps: false,
        multi_step_reward_strategy: None,
    };
    let draft = NormalizedPackageDraft {
        id: task.id,
        provenance: None,
        instruction: task.instruction,
        environment: task.environment,
        verifier: task.verifier,
        agent_command: task.agent_command,
        verifier_command: task.verifier_command,
        verifier_mode: VerifierMode::Separate,
        declared_artifacts,
        is_standard_directory: false,
        container_resources: None,
        timeouts: None,
        execution_plan,
        native_graph: None,
    };
    let view = if source.is_tree() {
        ExecutableSourceView::WholeTree
    } else {
        ExecutableSourceView::PrimaryFile
    };
    Ok((draft, view))
}

#[derive(Debug, Deserialize)]
struct StandardTaskManifest {
    schema_version: Option<String>,
    task: Option<StandardTaskSection>,
    #[serde(default)]
    metadata: BTreeMap<String, toml::Value>,
    source: Option<String>,
    solution: Option<StandardSolutionSection>,
    agent: Option<StandardAgentSection>,
    verifier: Option<StandardVerifierSection>,
    #[serde(default)]
    artifacts: Vec<StandardArtifactDto>,
    environment: Option<StandardEnvironmentSection>,
    #[serde(default)]
    steps: Vec<StandardStepSection>,
    multi_step_reward_strategy: Option<String>,
    native_graph: Option<NativeGraphSectionDto>,
}

#[derive(Debug, Default, Deserialize)]
struct StandardTaskSection {
    name: String,
    version: Option<String>,
    #[serde(default)]
    description: String,
    #[serde(default)]
    authors: Vec<HarborTaskAuthor>,
    #[serde(default)]
    keywords: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct StandardSolutionSection {
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default, deserialize_with = "deserialize_timeout_seconds")]
    timeout_sec: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct StandardAgentSection {
    #[serde(default, deserialize_with = "deserialize_timeout_seconds")]
    timeout_sec: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_user")]
    user: Option<String>,
    network: Option<String>,
    network_mode: Option<String>,
    #[serde(default)]
    allowed_hosts: Vec<String>,
    // Harbor task AgentConfig has no env field and ignores this extension.
    #[serde(default, rename = "env")]
    _ignored_env: Option<serde::de::IgnoredAny>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct StandardVerifierSection {
    environment_mode: Option<String>,
    #[serde(default, deserialize_with = "deserialize_timeout_seconds")]
    timeout_sec: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_user")]
    user: Option<String>,
    network: Option<String>,
    network_mode: Option<String>,
    #[serde(default)]
    allowed_hosts: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default, deserialize_with = "deserialize_verifier_environment")]
    environment: Option<StandardEnvironmentSection>,
    collection_timeout_sec: Option<f64>,
    #[serde(default)]
    collect: Vec<StandardVerifierCollectSection>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct StandardEnvironmentSection {
    #[serde(default, deserialize_with = "deserialize_cpu_limit")]
    cpus: Option<aiperf_core::host_probe::cpu::CpuLimit>,
    memory_mb: Option<toml::Value>,
    storage_mb: Option<toml::Value>,
    storage: Option<toml::Value>,
    memory: Option<toml::Value>,
    allow_internet: Option<bool>,
    gpus: Option<i64>,
    gpu_types: Option<Vec<String>>,
    docker_image: Option<String>,
    os: Option<String>,
    tpu: Option<aiperf_core::model::agent::accelerator::TpuRequest>,
    #[serde(default)]
    mcp_servers: Vec<toml::Value>,
    skills_dir: Option<String>,
    workdir: Option<String>,
    network: Option<String>,
    network_mode: Option<String>,
    #[serde(default)]
    allowed_hosts: Option<Vec<String>>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    healthcheck: Option<StandardHealthcheckSection>,
    #[serde(default, deserialize_with = "deserialize_float_seconds")]
    build_timeout_sec: Option<f64>,
    startup_timeout_sec: Option<f64>,
}

fn deserialize_verifier_environment<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<StandardEnvironmentSection>, D::Error> {
    use serde::de::Error as _;
    let Some(mut value) = Option::<toml::Value>::deserialize(deserializer)? else {
        return Ok(None);
    };
    // Harbor c3cc0d2 EnvironmentConfig has no startup_timeout_sec field:
    // Pydantic ignores it, including values that are not numeric. Root startup
    // timeout remains a separate supported authoring extension.
    if let Some(table) = value.as_table_mut() {
        table.remove("startup_timeout_sec");
    }
    value.try_into().map(Some).map_err(D::Error::custom)
}

/// Authored `environment.mcp_servers` entry before validation
/// (harbor-upstream `c3cc0d2`).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StandardMcpServerSection {
    name: String,
    transport: Option<String>,
    url: Option<String>,
    command: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
}

/// Validates one authored MCP server entry with Harbor's `MCPServerConfig`
/// rules (harbor-upstream `c3cc0d2`): the
/// transport defaults to `sse`, `http` is an alias of `streamable-http`, HTTP
/// transports require a nonempty `url`, `stdio` requires a nonempty `command`
/// and forbids `headers`, and header values are `${VAR}` templates that never
/// hold a literal credential.
fn normalize_mcp_server(
    entry: &toml::Value,
    field: &str,
) -> Result<McpServerSpec, HarborImportError> {
    let invalid = |reason: String| HarborImportError::InvalidPackage(format!("{field}: {reason}"));
    let entry = entry
        .clone()
        .try_into::<StandardMcpServerSection>()
        .map_err(|error| invalid(error.to_string()))?;
    let transport = match entry.transport.as_deref() {
        None | Some("sse") => McpTransport::Sse,
        Some("stdio") => McpTransport::Stdio,
        Some("http" | "streamable-http") => McpTransport::StreamableHttp,
        Some(other) => {
            return Err(invalid(format!(
                "transport must be one of \"stdio\", \"sse\" or \"streamable-http\", not {other:?}"
            )));
        }
    };
    if matches!(transport, McpTransport::Sse | McpTransport::StreamableHttp)
        && entry.url.as_deref().is_none_or(str::is_empty)
    {
        return Err(invalid(format!(
            "'url' is required for transport '{}'",
            transport.as_str()
        )));
    }
    if transport == McpTransport::Stdio {
        if entry.command.as_deref().is_none_or(str::is_empty) {
            return Err(invalid(
                "'command' is required for transport 'stdio'".to_owned(),
            ));
        }
        if !entry.headers.is_empty() {
            return Err(invalid(
                "'headers' is only supported for HTTP MCP transports".to_owned(),
            ));
        }
    }
    for (name, value) in &entry.headers {
        if !is_valid_mcp_header_name(name) {
            return Err(invalid(format!("Invalid MCP HTTP header name: {name:?}")));
        }
        if value.contains(['\r', '\n']) {
            return Err(invalid(format!(
                "MCP HTTP header '{name}' must not contain newlines"
            )));
        }
        validate_embedded_templates(value)
            .map_err(|error| invalid(format!("MCP HTTP header '{name}': {error}")))?;
        if has_literal_header_credential(name, value) {
            return Err(invalid(format!(
                "MCP HTTP header '{name}' must reference credentials as ${{VAR}} without a \
                 default, such as 'Bearer ${{TOKEN}}'"
            )));
        }
    }
    Ok(McpServerSpec {
        name: entry.name,
        transport,
        url: entry.url,
        command: entry.command,
        args: entry.args,
        headers: entry.headers,
    })
}

/// Validates the authored list, keeping Harbor's `merge_mcp_servers` shape: a
/// duplicate name keeps the last entry at its first-seen position.
fn normalize_mcp_servers(
    entries: &[toml::Value],
    field: &str,
) -> Result<Vec<McpServerSpec>, HarborImportError> {
    let mut servers: Vec<McpServerSpec> = Vec::new();
    let mut position_by_name: BTreeMap<String, usize> = BTreeMap::new();
    for (index, entry) in entries.iter().enumerate() {
        let server = normalize_mcp_server(entry, &format!("{field}[{index}]"))?;
        match position_by_name.get(&server.name) {
            Some(&position) => servers[position] = server,
            None => {
                position_by_name.insert(server.name.clone(), servers.len());
                servers.push(server);
            }
        }
    }
    Ok(servers)
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum StandardArtifactDto {
    Path(String),
    Collected(StandardArtifactTable),
}

#[derive(Clone, Debug, Deserialize)]
struct StandardArtifactTable {
    source: String,
    destination: Option<String>,
    #[serde(default)]
    exclude: Vec<String>,
    service: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct StandardVerifierCollectSection {
    service: Option<String>,
    #[serde(deserialize_with = "deserialize_standard_command")]
    command: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_timeout_seconds")]
    timeout_sec: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_user")]
    user: Option<String>,
}

#[derive(Debug, Deserialize)]
struct StandardStepSection {
    name: String,
    min_reward: Option<toml::Value>,
    healthcheck: Option<StandardHealthcheckSection>,
    #[serde(default)]
    artifacts: Vec<StandardArtifactDto>,
    agent: Option<StandardAgentSection>,
    verifier: Option<StandardVerifierSection>,
}

#[derive(Clone, Debug, Deserialize)]
struct StandardHealthcheckSection {
    command: StandardHealthcheckCommand,
    start_period_sec: Option<f64>,
    start_interval_sec: Option<f64>,
    interval_sec: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_timeout_seconds")]
    timeout_sec: Option<f64>,
    retries: Option<u32>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum StandardHealthcheckCommand {
    Shell(String),
    Argv(Vec<String>),
}

fn deserialize_cpu_limit<'de, D>(
    deserializer: D,
) -> Result<Option<aiperf_core::host_probe::cpu::CpuLimit>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use aiperf_core::host_probe::cpu::CpuLimit;
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum AuthoredCpu {
        Limit(CpuLimit),
        Number(f64),
        Text(String),
        Boolean(bool),
    }
    let number = |value: f64| {
        if value == 0.0 {
            Ok(None)
        } else {
            CpuLimit::try_from(value)
                .map(Some)
                .map_err(serde::de::Error::custom)
        }
    };
    match Option::<AuthoredCpu>::deserialize(deserializer)? {
        None => Ok(None),
        Some(AuthoredCpu::Limit(value)) => Ok(Some(value)),
        Some(AuthoredCpu::Number(value)) => number(value),
        Some(AuthoredCpu::Boolean(value)) => number(f64::from(u8::from(value))),
        Some(AuthoredCpu::Text(value)) => {
            let value = value.trim();
            if let Ok(whole) = value.parse::<u64>() {
                if whole == 0 {
                    Ok(None)
                } else {
                    CpuLimit::try_from(whole)
                        .map(Some)
                        .map_err(serde::de::Error::custom)
                }
            } else {
                number(
                    value
                        .parse::<f64>()
                        .map_err(|_| serde::de::Error::custom("CPU limit must be numeric"))?,
                )
            }
        }
    }
}

fn deserialize_standard_command<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Command {
        Shell(String),
        Argv(Vec<String>),
    }
    Ok(match Command::deserialize(deserializer)? {
        // Harbor's Linux Docker provider passes authored command strings as a
        // single bash -c argument; shell operators must not become argv tokens.
        Command::Shell(command) => vec!["bash".to_owned(), "-c".to_owned(), command],
        Command::Argv(command) => command,
    })
}

/// Normalizes a standard task directory without executing its contents.
pub(super) fn normalize_standard_directory(
    source: &AcquiredSource,
    source_task_name: Option<&str>,
) -> Result<(NormalizedPackageDraft, ExecutableSourceView), HarborImportError> {
    let manifest_bytes = source.primary_bytes();
    let manifest_value = std::str::from_utf8(manifest_bytes)
        .map_err(|error| HarborImportError::InvalidPackage(error.to_string()))?
        .parse::<toml::Value>()
        .map_err(|error| HarborImportError::InvalidPackage(error.to_string()))?;
    let mut manifest = manifest_value
        .try_into::<StandardTaskManifest>()
        .map_err(|error| HarborImportError::InvalidPackage(error.to_string()))?;
    let task = match manifest.task.take() {
        Some(task) => task,
        None => StandardTaskSection {
            name: source_task_name
                .ok_or_else(|| {
                    HarborImportError::InvalidPackage(
                        "a task without [task] requires a named source directory".to_owned(),
                    )
                })?
                .to_owned(),
            ..StandardTaskSection::default()
        },
    };
    if task.name.trim().is_empty() {
        return Err(HarborImportError::InvalidPackage(
            "task.name must not be empty".to_owned(),
        ));
    }
    validate_manifest_semantics(&manifest, &task)?;

    let native_graph = match (manifest.schema_version.as_deref(), manifest.native_graph) {
        (Some("1.1"), Some(section)) => {
            if !manifest.steps.is_empty() {
                return Err(HarborImportError::InvalidPackage(
                    "native_graph packages must not declare steps".to_owned(),
                ));
            }
            refuse_unlabelled_native_graph_requests(
                source,
                manifest.environment.as_ref(),
                manifest
                    .verifier
                    .as_ref()
                    .and_then(|verifier| verifier.environment.as_ref()),
            )?;
            Some(resolve_native_graph_package(source, section)?)
        }
        (_, None) => None,
        (_, Some(_)) => {
            return Err(HarborImportError::InvalidPackage(
                "native_graph requires schema_version \"1.1\"".to_owned(),
            ));
        }
    };
    let mut environment_section = manifest.environment.unwrap_or_default();
    let verifier_build_environment = environment_section.clone();
    let compose = normalize_compose_project(source, &environment_section)?;
    if environment_section.docker_image.is_none() && compose.is_none() {
        read_required_source_file(source, "environment/Dockerfile")?;
    }
    let advisory_environment =
        advisory_environment(&environment_section, "environment", compose.is_some())?;
    environment_section.build_timeout_sec = None;
    environment_section.startup_timeout_sec = None;
    let image_source = normalize_image_source(source, &environment_section, "environment", None)?;
    let environment_digest = image_source.digest().clone();
    let environment =
        normalize_environment(environment_section, image_source.clone(), "environment")?;
    let root_agent =
        normalize_agent_phase(manifest.agent.unwrap_or_default(), &environment.network)?;
    let root_verifier_section = manifest.verifier.unwrap_or_default();
    let root_collect_hooks =
        normalize_collect_hooks(&root_verifier_section.collect, compose.as_ref())?;
    let root_collection_timeout = normalize_collection_timeout(
        "verifier.collection_timeout_sec",
        root_verifier_section.collection_timeout_sec,
        Duration::from_secs(120),
    )?;
    let root_verifier =
        normalize_verifier_plan(root_verifier_section.clone(), &environment, image_source)?;
    let root_artifacts = normalize_standard_artifacts(manifest.artifacts, compose.as_ref())?;
    let (steps, has_explicit_steps, multi_step_reward_strategy, verifier_bytes) = if manifest
        .steps
        .is_empty()
    {
        if manifest.multi_step_reward_strategy.is_some() {
            return Err(HarborImportError::InvalidPackage(
                "multi_step_reward_strategy requires explicit steps".to_owned(),
            ));
        }
        let instruction = read_required_source_file(source, "instruction.md")?;
        let root_verifier = resolve_verifier_definition(
            source,
            root_verifier,
            &root_verifier_section,
            None,
            &environment,
            &verifier_build_environment,
        )?;
        let verifier_bytes = if root_verifier.environment().image_source().bundles_tests() {
            bundled_verifier_declaration(&root_verifier)
        } else {
            read_required_source_bytes(source, "tests/test.sh")?
        };
        warn_artifact_collisions(&root_artifacts);
        validate_compose_step_policy(
            compose.as_ref(),
            &environment,
            &root_agent,
            &root_verifier,
            &root_artifacts,
            &root_collect_hooks,
            true,
        )?;
        (
            vec![
                BenchmarkStepPlan::new(
                    "default".to_owned(),
                    instruction,
                    "tests".to_owned(),
                    root_agent,
                    root_verifier,
                    root_artifacts,
                )
                .with_collection(root_collect_hooks, root_collection_timeout),
            ],
            false,
            None,
            vec![verifier_bytes],
        )
    } else {
        let strategy = normalize_multi_step_reward_strategy(manifest.multi_step_reward_strategy)?;
        let mut names = BTreeSet::new();
        let step_count = manifest.steps.len();
        let mut steps = Vec::with_capacity(step_count);
        let mut verifier_bytes = Vec::with_capacity(step_count);
        for (step_index, step) in manifest.steps.into_iter().enumerate() {
            if !names.insert(step.name.clone()) {
                return Err(HarborImportError::InvalidPackage(format!(
                    "step name is duplicated: {:?}",
                    step.name
                )));
            }
            let instruction_path = format!("steps/{}/instruction.md", step.name);
            let instruction = read_required_source_file(source, &instruction_path)?;
            let step_agent = overlay_agent_phase(&root_agent, step.agent.unwrap_or_default())?;
            let step_verifier_section = step.verifier.unwrap_or_default();
            let mut collect_hooks = root_collect_hooks.clone();
            collect_hooks.extend(normalize_collect_hooks(
                &step_verifier_section.collect,
                compose.as_ref(),
            )?);
            let collection_timeout = normalize_collection_timeout(
                "steps.verifier.collection_timeout_sec",
                step_verifier_section.collection_timeout_sec,
                root_collection_timeout,
            )?;
            let step_verifier = overlay_verifier_plan(
                &root_verifier,
                (root_verifier_section.network.is_some()
                    || root_verifier_section.network_mode.is_some())
                .then(|| root_verifier.phase().network()),
                step_verifier_section.clone(),
                &environment,
            )?;
            let step_verifier = resolve_verifier_definition(
                source,
                step_verifier,
                &root_verifier_section,
                Some((&step.name, &step_verifier_section)),
                &environment,
                &verifier_build_environment,
            )?;
            let mut artifacts = root_artifacts.clone();
            artifacts.extend(normalize_standard_artifacts(
                step.artifacts,
                compose.as_ref(),
            )?);
            warn_artifact_collisions(&artifacts);
            validate_compose_step_policy(
                compose.as_ref(),
                &environment,
                &step_agent,
                &step_verifier,
                &artifacts,
                &collect_hooks,
                step_index + 1 == step_count,
            )?;
            let step_name = step.name.clone();
            let min_reward = normalize_step_min_reward(&step_name, step.min_reward)?;
            let healthcheck = step
                .healthcheck
                .map(|healthcheck| {
                    normalize_healthcheck(&format!("steps[{step_name}].healthcheck"), healthcheck)
                })
                .transpose()?;
            // Pinned Harbor uploads a present steps/<name>/workdir/ tree into
            // the environment workdir before the step's setup and agent
            // phases (`_upload_step_workdir`).
            let workdir_overlay = source.contains_path(&format!("steps/{step_name}/workdir"));
            let step_test = format!("steps/{step_name}/tests/test.sh");
            let (verifier_test_root, bytes) =
                if step_verifier.environment().image_source().bundles_tests() {
                    (
                        step_verifier
                            .definition()
                            .map_or("tests", |definition| definition.source_root())
                            .to_owned(),
                        bundled_verifier_declaration(&step_verifier),
                    )
                } else if source.contains_file(&step_test) {
                    (
                        format!("steps/{step_name}/tests"),
                        read_required_source_bytes(source, &step_test)?,
                    )
                } else {
                    (
                        "tests".to_owned(),
                        read_required_source_bytes(source, "tests/test.sh")?,
                    )
                };
            verifier_bytes.push(bytes);
            steps.push(
                BenchmarkStepPlan::new(
                    step_name,
                    instruction,
                    verifier_test_root,
                    step_agent,
                    step_verifier,
                    artifacts,
                )
                .with_collection(collect_hooks, collection_timeout)
                .with_step_inputs(min_reward, healthcheck, workdir_overlay),
            );
        }
        (steps, true, Some(strategy), verifier_bytes)
    };
    let first_step = steps.first().ok_or_else(|| {
        HarborImportError::InvalidPackage("task must contain a logical step".to_owned())
    })?;
    let instruction = first_step.instruction().to_owned();
    let verifier_digest = ArtifactDigest::from_bytes(&verifier_bytes[0]);
    let verifier_mode = first_step.verifier().mode();
    let agent = first_step.agent().clone();
    let verifier = first_step.verifier().clone();
    let artifacts = first_step.artifacts().to_vec();
    let declared_artifacts = artifacts
        .iter()
        .map(|artifact| artifact.source().to_owned())
        .collect();
    let timeouts = timeout_pair(&agent, verifier.phase());
    let container_resources = environment.resources;
    let execution_plan = BenchmarkExecutionPlan {
        environment,
        agent,
        verifier: verifier.clone(),
        artifacts,
        compose,
        steps: steps.clone(),
        has_explicit_steps,
        multi_step_reward_strategy,
    };
    validate_shared_verifier_workdir(&execution_plan)?;
    let mut harness_roots = Vec::new();
    for step in &steps {
        if !step.verifier().environment().image_source().bundles_tests() {
            if harness_roots.is_empty() {
                harness_roots.push("tests".to_owned());
            }
            if has_explicit_steps {
                harness_roots.push(format!("steps/{}/tests", step.name()));
            }
        }
    }
    // Consumed authored workdir overlays join the executable identity exactly
    // like consumed harness trees.
    let workdir_roots = steps
        .iter()
        .filter(|step| step.has_workdir_overlay())
        .map(|step| format!("steps/{}/workdir", step.name()))
        .collect::<Vec<_>>();
    let view = ExecutableSourceView::selected_roots(
        (!source.contains_path("environment")
            && steps
                .iter()
                .all(|step| !source.contains_path(step.verifier_test_root())))
        .then_some("task.toml")
        .into_iter()
        .chain(source.contains_path("environment").then_some("environment"))
        .chain(
            steps
                .iter()
                .map(BenchmarkStepPlan::verifier_test_root)
                .filter(|path| source.contains_path(path)),
        )
        .chain(
            harness_roots
                .iter()
                .map(String::as_str)
                .filter(|root| source.contains_path(root)),
        )
        .chain(
            workdir_roots
                .iter()
                .map(String::as_str)
                .filter(|root| source.contains_path(root)),
        )
        .chain(steps.iter().filter_map(|step| {
            step.verifier()
                .definition()
                .map(VerifierEnvironmentDefinition::source_root)
                .filter(|root| source.contains_path(root))
        }))
        .chain(
            native_graph
                .as_ref()
                .into_iter()
                .flat_map(NativeGraphPackageDraft::executable_source_paths),
        ),
    )?;
    let native_graph = native_graph
        .map(|native_graph| {
            source
                .executable_source_digest(&view)
                .map(|digest| native_graph.into_plan(digest))
        })
        .transpose()?;
    let draft = NormalizedPackageDraft {
        id: task.name,
        provenance: Some(HarborTaskProvenance {
            version: task.version,
            description: task.description,
            authors: task.authors,
            keywords: task.keywords,
            metadata: manifest.metadata,
            advisory_environment,
        }),
        instruction,
        environment: environment_digest.as_str().to_owned(),
        verifier: verifier_digest.as_str().to_owned(),
        agent_command: vec!["aiperf-task-agent".to_owned()],
        verifier_command: vec!["/bin/sh".to_owned(), "tests/test.sh".to_owned()],
        verifier_mode,
        declared_artifacts,
        is_standard_directory: true,
        container_resources,
        timeouts,
        execution_plan,
        native_graph,
    };
    Ok((draft, view))
}

fn validate_manifest_semantics(
    manifest: &StandardTaskManifest,
    task: &StandardTaskSection,
) -> Result<(), HarborImportError> {
    if task.version.as_deref().is_some_and(str::is_empty) {
        return Err(HarborImportError::InvalidPackage(
            "task.version must not be empty".to_owned(),
        ));
    }
    if task
        .authors
        .iter()
        .any(|author| author.name.trim().is_empty())
    {
        return Err(HarborImportError::InvalidPackage(
            "task.authors.name must not be empty".to_owned(),
        ));
    }
    refuse_manifest_field(
        manifest.source.is_some(),
        "source",
        "external task source is not resolved",
    )?;
    if let Some(solution) = &manifest.solution {
        refuse_manifest_field(
            !solution.env.is_empty() || solution.timeout_sec.is_some(),
            "solution",
            "solution execution is not part of the native task plan",
        )?;
    }
    if let Some(environment) = &manifest.environment {
        validate_environment_semantics(environment, "environment")?;
    }
    if let Some(verifier_environment) = manifest
        .verifier
        .as_ref()
        .and_then(|verifier| verifier.environment.as_ref())
    {
        validate_environment_semantics(verifier_environment, "verifier.environment")?;
    }
    for step in &manifest.steps {
        validate_step_name(&step.name)?;
        if let Some(verifier_environment) = step
            .verifier
            .as_ref()
            .and_then(|verifier| verifier.environment.as_ref())
        {
            validate_environment_semantics(
                verifier_environment,
                &format!("steps[{}].verifier.environment", step.name),
            )?;
        }
    }
    Ok(())
}

fn validate_environment_semantics(
    environment: &StandardEnvironmentSection,
    section: &str,
) -> Result<(), HarborImportError> {
    advisory_storage_mb(environment, section)?;
    environment_network(environment, section)?;
    // `mcp_servers` and `skills_dir` are admitted in every environment
    // section and validated at normalization, exactly as Harbor's shared
    // `EnvironmentConfig` accepts them (harbor-upstream `c3cc0d2`); only the
    // root environment's
    // values register with the agent, matching Harbor's trial, which never
    // reads nested declarations.
    if environment
        .os
        .as_deref()
        .is_some_and(|os| !os.eq_ignore_ascii_case("linux"))
    {
        return Err(HarborImportError::UnsupportedManifestField {
            field: format!("{section}.os"),
            reason: "only Linux containers are supported",
        });
    }
    Ok(())
}

fn refuse_manifest_field(
    present: bool,
    field: &'static str,
    reason: &'static str,
) -> Result<(), HarborImportError> {
    if present {
        return Err(HarborImportError::UnsupportedManifestField {
            field: field.to_owned(),
            reason,
        });
    }
    Ok(())
}

fn normalize_compose_project(
    source: &AcquiredSource,
    environment: &StandardEnvironmentSection,
) -> Result<Option<ComposeProjectPlan>, HarborImportError> {
    normalize_compose_project_at(source, environment, "environment")
}

fn normalize_compose_project_at(
    source: &AcquiredSource,
    environment: &StandardEnvironmentSection,
    directory: &str,
) -> Result<Option<ComposeProjectPlan>, HarborImportError> {
    let definition_path = format!("{directory}/docker-compose.yaml");
    if let Some(path) = ["docker-compose.yml", "compose.yaml", "compose.yml"]
        .into_iter()
        .map(|name| format!("{directory}/{name}"))
        .find(|path| directory == "environment" && source.contains_path(path))
    {
        return Err(HarborImportError::InvalidPackage(format!(
            "unsupported Compose filename: {path:?}; expected {definition_path:?}"
        )));
    }
    if !source.contains_path(&definition_path) {
        return Ok(None);
    }

    let bytes = read_required_source_bytes(source, &definition_path)?;
    let mut project = ComposeProjectPlan {
        definition_path,
        services: BTreeSet::from([ComposeServiceName::main()]),
        build_timeout: normalize_timeout(
            "environment.build_timeout_sec",
            environment
                .build_timeout_sec
                .unwrap_or(HarborTaskPackage::DEFAULT_ENVIRONMENT_BUILD_TIMEOUT.as_secs_f64()),
        )?,
        startup_timeout: environment
            .startup_timeout_sec
            .map(|seconds| normalize_timeout("environment.startup_timeout_sec", seconds))
            .transpose()?,
    };
    project
        .include_overlay_services(&bytes)
        .map_err(HarborImportError::InvalidPackage)?;
    Ok(Some(project))
}

fn normalize_service_reference(
    service: Option<&str>,
    compose: Option<&ComposeProjectPlan>,
) -> Result<ComposeServiceName, HarborImportError> {
    let service = match service {
        Some(service) => {
            ComposeServiceName::parse(service).map_err(HarborImportError::InvalidPackage)?
        }
        None => ComposeServiceName::main(),
    };
    if service.as_str() != "main" {
        let Some(compose) = compose else {
            return Err(HarborImportError::InvalidPackage(format!(
                "non-main service {:?} requires environment/docker-compose.yaml",
                service.as_str()
            )));
        };
        if !compose.services().contains(&service) {
            return Err(HarborImportError::InvalidPackage(format!(
                "unknown Compose service: {:?}",
                service.as_str()
            )));
        }
    }
    Ok(service)
}

fn normalize_collect_hooks(
    hooks: &[StandardVerifierCollectSection],
    compose: Option<&ComposeProjectPlan>,
) -> Result<Vec<VerifierCollectHook>, HarborImportError> {
    hooks
        .iter()
        .map(|hook| {
            validate_command("verifier.collect.command", &hook.command)?;
            Ok(VerifierCollectHook {
                service: normalize_service_reference(hook.service.as_deref(), compose)?,
                command: hook.command.clone(),
                timeout: normalize_timeout(
                    "verifier.collect.timeout_sec",
                    hook.timeout_sec.unwrap_or(60.0),
                )?,
                user: hook.user.as_deref().map(normalize_user).transpose()?,
            })
        })
        .collect()
}

fn normalize_collection_timeout(
    field: &str,
    authored: Option<f64>,
    inherited: Duration,
) -> Result<Duration, HarborImportError> {
    authored
        .map(|seconds| normalize_timeout(field, seconds))
        .transpose()
        .map(|timeout| timeout.unwrap_or(inherited))
}

fn validate_compose_step_policy(
    compose: Option<&ComposeProjectPlan>,
    environment: &EnvironmentPlan,
    agent: &PhasePlan,
    verifier: &VerifierPlan,
    artifacts: &[ArtifactSpec],
    hooks: &[VerifierCollectHook],
    allows_non_main_evidence: bool,
) -> Result<(), HarborImportError> {
    let mut saw_non_main_hook = false;
    for hook in hooks {
        if hook.service().as_str() == "main" {
            if saw_non_main_hook {
                return Err(HarborImportError::InvalidPackage(
                    "main collection hooks must precede non-main collection hooks".to_owned(),
                ));
            }
        } else {
            saw_non_main_hook = true;
        }
    }

    let has_non_main_evidence = artifacts
        .iter()
        .any(|artifact| artifact.service() != "main")
        || hooks.iter().any(|hook| hook.service().as_str() != "main");
    if has_non_main_evidence && verifier.mode() != VerifierMode::Separate {
        return Err(HarborImportError::InvalidPackage(
            "non-main evidence requires verifier.environment_mode = \"separate\"".to_owned(),
        ));
    }
    if has_non_main_evidence && !allows_non_main_evidence {
        return Err(HarborImportError::InvalidPackage(
            "non-main evidence is allowed only on the final explicit step".to_owned(),
        ));
    }

    if compose.is_some() {
        let is_ordinary_public = [
            environment.network(),
            agent.network(),
            verifier.environment().network(),
            verifier.phase().network(),
        ]
        .into_iter()
        .all(NetworkPolicy::is_public);
        // Captured Compose keeps one static task network; only the separate verifier
        // is isolated from it. Runtime capture admission still owns the egress proof.
        let is_static_captured = environment
            .network()
            .allowed_hosts()
            .is_some_and(|hosts| !hosts.is_empty())
            && environment.network() == agent.network()
            && verifier.mode() == VerifierMode::Separate
            && verifier.environment().network().is_no_network()
            && verifier.phase().network().is_no_network();
        if !is_ordinary_public && !is_static_captured {
            return Err(HarborImportError::InvalidPackage(
                "Compose tasks require all-public networks or matching nonempty environment and agent allowlists with a separate no-network verifier environment and phase"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

fn validate_shared_verifier_workdir(
    execution_plan: &BenchmarkExecutionPlan,
) -> Result<(), HarborImportError> {
    if execution_plan.uses_shared_verifier()
        && let Some(workdir) = execution_plan.environment().workdir()
        && shared_workdir_conflicts_reserved_verifier_path(workdir)
            .map_err(HarborImportError::InvalidPackage)?
    {
        return Err(HarborImportError::InvalidPackage(format!(
            "shared verifier workdir occupies a reserved verifier path: {workdir:?}"
        )));
    }
    Ok(())
}

/// Keeps the requests admitted for standard tasks refused for `native_graph` packages, whose
/// evaluation output carries no label for them.
fn refuse_unlabelled_native_graph_requests(
    source: &AcquiredSource,
    environment: Option<&StandardEnvironmentSection>,
    verifier_environment: Option<&StandardEnvironmentSection>,
) -> Result<(), HarborImportError> {
    let has_compose = source.contains_path("environment/docker-compose.yaml");
    for (section, environment) in [
        ("environment", environment),
        ("verifier.environment", verifier_environment),
    ] {
        let Some(environment) = environment else {
            continue;
        };
        for (present, field) in [
            (environment.storage_mb.is_some(), "storage_mb"),
            (environment.storage.is_some(), "storage"),
            (environment.allow_internet.is_some(), "allow_internet"),
            (
                environment.build_timeout_sec.is_some() && !has_compose,
                "build_timeout_sec",
            ),
            (
                environment.startup_timeout_sec.is_some() && !has_compose,
                "startup_timeout_sec",
            ),
            // A native_graph package never runs an installed provider, so its
            // evaluation path has no consumer or label for agent
            // registrations (unlike Harbor, which accepts and ignores nested
            // declarations — a distinction that does not exist for AIPerf's
            // own schema-1.1 contract).
            (!environment.mcp_servers.is_empty(), "mcp_servers"),
            (environment.skills_dir.is_some(), "skills_dir"),
            // This schema-1.1-only path has no accelerator consumer. Ordinary
            // Harbor packages retain these requests for their selected backend.
            (environment.gpus.is_some_and(|count| count > 0), "gpus"),
            (
                environment
                    .gpu_types
                    .as_ref()
                    .is_some_and(|types| !types.is_empty()),
                "gpu_types",
            ),
            (environment.tpu.is_some(), "tpu"),
        ] {
            if present {
                return Err(HarborImportError::UnsupportedManifestField {
                    field: format!("{section}.{field}"),
                    reason: "native_graph packages do not label unenforced task requests",
                });
            }
        }
    }
    Ok(())
}

/// Validates a requested disk size in MiB; no quota is applied.
fn advisory_storage_mb(
    environment: &StandardEnvironmentSection,
    section: &str,
) -> Result<Option<i64>, HarborImportError> {
    resolve_size_mb(
        environment.storage_mb.as_ref(),
        environment.storage.as_ref(),
        section,
        "storage",
    )
}

fn advisory_environment(
    environment: &StandardEnvironmentSection,
    section: &str,
    has_compose: bool,
) -> Result<HarborAdvisoryEnvironment, HarborImportError> {
    let timeout = |field: &str, seconds: Option<f64>| {
        seconds
            .filter(|_| !has_compose)
            .map(|seconds| normalize_timeout(&format!("{section}.{field}"), seconds))
            .transpose()
    };
    Ok(HarborAdvisoryEnvironment {
        storage_mb: advisory_storage_mb(environment, section)?,
        build_timeout: timeout("build_timeout_sec", environment.build_timeout_sec)?,
        startup_timeout: timeout("startup_timeout_sec", environment.startup_timeout_sec)?,
    })
}

/// Resolves the authored network, mapping Harbor's legacy `allow_internet` flag onto it.
///
/// The flag applies at every EnvironmentConfig scope. Explicit Harbor `network_mode`
/// or `allowed_hosts` takes precedence; otherwise true maps to public and false to
/// no-network. The AIPerf `network` alias still rejects ambiguous flag combinations.
fn environment_network<'a>(
    environment: &'a StandardEnvironmentSection,
    section: &str,
) -> Result<Option<&'a str>, HarborImportError> {
    let authored = authored_network(
        environment.network.as_deref(),
        environment.network_mode.as_deref(),
    )?;
    match (authored, environment.allow_internet) {
        (Some(policy), _) if environment.network_mode.is_some() => Ok(Some(policy)),
        (_, _) if environment.network.is_none() && environment.allowed_hosts.is_some() => {
            Ok(authored.or(Some("public")))
        }
        (Some(_), Some(_)) => Err(HarborImportError::InvalidPackage(format!(
            "{section}.allow_internet conflicts with {section}.network"
        ))),
        (None, Some(true)) => Ok(Some("public")),
        (None, Some(false)) => Ok(Some("no-network")),
        (authored, None) => Ok(authored),
    }
}

fn normalize_image_source(
    source: &AcquiredSource,
    environment: &StandardEnvironmentSection,
    context: &str,
    fallback: Option<&ImageSource>,
) -> Result<ImageSource, HarborImportError> {
    if let Some(reference) = environment
        .docker_image
        .as_ref()
        .filter(|value| !value.is_empty())
    {
        return ImageSource::prebuilt(reference.clone()).map_err(HarborImportError::InvalidPackage);
    }
    if source.contains_file(&format!("{context}/Dockerfile"))
        || source.contains_file(&format!("{context}/docker-compose.yaml"))
    {
        let digest =
            source.executable_source_digest(&ExecutableSourceView::selected_roots([context])?)?;
        return Ok(ImageSource::task_dockerfile_at(digest, context.to_owned()));
    }
    if let Some(fallback) = fallback {
        return Ok(fallback.clone());
    }
    Err(HarborImportError::InvalidPackage(format!(
        "{context} requires Dockerfile or docker_image"
    )))
}

fn normalize_environment(
    environment: StandardEnvironmentSection,
    image_source: ImageSource,
    section: &str,
) -> Result<EnvironmentPlan, HarborImportError> {
    let memory_mb = resolve_size_mb(
        environment.memory_mb.as_ref(),
        environment.memory.as_ref(),
        section,
        "memory",
    )?
    .filter(|value| *value != 0)
    .map(|value| {
        u64::try_from(value).map_err(|_| {
            HarborImportError::InvalidPackage(format!("{section}.memory_mb must be nonnegative"))
        })
    })
    .transpose()?;
    // Each dimension is independently optional. Zero CPU means unlimited,
    // already decoded as no bound; positive quantities retain their precision.
    // Existing integer requests keep their original identity encoding.
    let resources = match (environment.cpus, memory_mb) {
        (None, None) => None,
        (cpus, memory_mb) => Some(ContainerResources { cpus, memory_mb }),
    };
    let mut tpu = environment.tpu.clone();
    if let Some(tpu) = &mut tpu {
        tpu.topology = tpu.normalized_topology().to_owned();
        if tpu.accelerator_type.is_empty() || tpu.chip_count().is_none() {
            return Err(HarborImportError::InvalidPackage(
                "environment.tpu requires a nonempty type and positive topology dimensions"
                    .to_owned(),
            ));
        }
    }
    let accelerators = aiperf_core::model::agent::accelerator::AcceleratorRequest {
        gpus: environment.gpus,
        gpu_types: environment.gpu_types.clone(),
        tpu,
    };
    let network = normalize_network(
        environment_network(&environment, section)?,
        environment.allowed_hosts.as_deref().unwrap_or(&[]),
        &NetworkPolicy::public(),
    )?;
    // Harbor validates every environment section's entries at parse and reads
    // only the root environment's registrations for the agent
    // (harbor-upstream `c3cc0d2`), so nested declarations
    // are validated here and otherwise unused.
    let mcp_servers =
        normalize_mcp_servers(&environment.mcp_servers, &format!("{section}.mcp_servers"))?;
    let is_root = section == "environment";
    let workdir = environment
        .workdir
        .map(|workdir| normalize_workdir(&workdir))
        .transpose()?;
    Ok(EnvironmentPlan {
        image_source,
        resources,
        accelerators,
        mcp_servers: if is_root { mcp_servers } else { Vec::new() },
        skills_dir: if is_root {
            environment.skills_dir
        } else {
            None
        },
        workdir,
        user: None,
        env: normalize_environment_bindings(environment.env)?,
        network,
        healthcheck: environment
            .healthcheck
            .map(|healthcheck| normalize_healthcheck("environment.healthcheck", healthcheck))
            .transpose()?,
    })
}

fn normalize_agent_phase(
    agent: StandardAgentSection,
    inherited_network: &NetworkPolicy,
) -> Result<PhasePlan, HarborImportError> {
    Ok(PhasePlan {
        user: agent.user.map(|user| normalize_user(&user)).transpose()?,
        env: BTreeMap::new(),
        network: normalize_network(
            authored_network(agent.network.as_deref(), agent.network_mode.as_deref())?,
            &agent.allowed_hosts,
            inherited_network,
        )?,
        timeout: agent
            .timeout_sec
            .map(|seconds| normalize_timeout("agent.timeout_sec", seconds))
            .transpose()?,
    })
}

/// Image precedence is level-by-level, independently of resource inheritance
/// (Harbor c3cc0d2).
fn resolve_verifier_definition(
    source: &AcquiredSource,
    mut verifier: VerifierPlan,
    root: &StandardVerifierSection,
    step: Option<(&str, &StandardVerifierSection)>,
    environment: &EnvironmentPlan,
    build_environment: &StandardEnvironmentSection,
) -> Result<VerifierPlan, HarborImportError> {
    if verifier.mode() != VerifierMode::Separate {
        return Ok(verifier);
    }
    // Resources inherit independently of image-directory selection. Harbor's
    // Docker trial start budget instead always comes from the root environment
    // (c3cc0d2), even when a verifier
    // environment declares its own accepted but unused build_timeout_sec.
    let resource_environment = step
        .and_then(|(_, section)| section.environment.as_ref())
        .or(root.environment.as_ref())
        .unwrap_or(build_environment);
    verifier.storage_mb = advisory_storage_mb(resource_environment, "verifier.environment")?;
    let candidates = step
        .map(|(name, section)| (section, format!("steps/{name}/tests")))
        .into_iter()
        .chain(std::iter::once((root, "tests".to_owned())));
    for (section, directory) in candidates {
        let image = section
            .environment
            .as_ref()
            .and_then(|environment| environment.docker_image.as_ref())
            .filter(|image| !image.is_empty());
        if image.is_none()
            && !source.contains_file(&format!("{directory}/Dockerfile"))
            && !source.contains_file(&format!("{directory}/docker-compose.yaml"))
        {
            continue;
        }
        let view = if source.contains_path(&directory) {
            ExecutableSourceView::selected_roots([directory.as_str()])?
        } else {
            // A step's prebuilt verifier can bundle its tests without carrying
            // any local step-tests directory. Bind absence, never invent a root.
            ExecutableSourceView::EmptyTree
        };
        let digest = source.executable_source_digest(&view)?;
        let compose = normalize_compose_project_at(source, build_environment, &directory)?;
        verifier.environment.image_source = match image {
            Some(reference) => ImageSource::prebuilt(reference.clone())
                .map_err(HarborImportError::InvalidPackage)?,
            None => ImageSource::task_dockerfile_at(digest.clone(), directory.clone()),
        }
        .with_bundled_tests();
        verifier.definition = Some(VerifierEnvironmentDefinition::new(
            directory, digest, compose,
        ));
        return Ok(verifier);
    }
    // The only fallback is the oracle's resolved root-environment rule. A failed
    // selected definition is an error above, never grounds to try the agent image.
    verifier.environment.image_source = environment.image_source().clone();
    verifier.definition = None;
    Ok(verifier)
}

/// Identity of the authored bundled-script declaration, not a hash of image bytes.
fn bundled_verifier_declaration(verifier: &VerifierPlan) -> Vec<u8> {
    let mut material = b"aiperf-bundled-verifier-declaration-v1".to_vec();
    let source = verifier.environment().image_source();
    crate::model::core::identity::append_identity_field(&mut material, "script", b"/tests/test.sh");
    if let Some(reference) = source.reference() {
        crate::model::core::identity::append_identity_field(
            &mut material,
            "authored-image",
            reference.as_bytes(),
        );
    }
    if let Some(definition) = verifier.definition() {
        crate::model::core::identity::append_identity_field(
            &mut material,
            "source-root",
            definition.source_root().as_bytes(),
        );
        crate::model::core::identity::append_identity_field(
            &mut material,
            "context-digest",
            definition.source_digest().as_str().as_bytes(),
        );
    }
    material
}

fn normalize_verifier_plan(
    verifier: StandardVerifierSection,
    environment: &EnvironmentPlan,
    image_source: ImageSource,
) -> Result<VerifierPlan, HarborImportError> {
    let mode = if verifier.environment_mode.is_none() && verifier.environment.is_some() {
        VerifierMode::Separate
    } else {
        normalize_verifier_mode(verifier.environment_mode.as_deref())?
    };
    // Image directory selection happens once, level-by-level, in
    // resolve_verifier_definition after effective resource inheritance.
    let selected = image_source;
    let verifier_environment = match verifier.environment.clone() {
        Some(verifier_environment) if mode == VerifierMode::Separate => normalize_environment(
            verifier_environment,
            selected.clone(),
            "verifier.environment",
        )?,
        Some(_) => {
            return Err(HarborImportError::InvalidPackage(
                "verifier.environment_mode='shared' conflicts with verifier.environment".to_owned(),
            ));
        }
        None => EnvironmentPlan {
            image_source: selected,
            ..environment.clone()
        },
    };
    Ok(VerifierPlan {
        phase: normalize_verifier_phase(verifier, verifier_environment.network())?,
        mode,
        environment: verifier_environment,
        storage_mb: None,
        definition: None,
    })
}

fn overlay_agent_phase(
    root: &PhasePlan,
    override_: StandardAgentSection,
) -> Result<PhasePlan, HarborImportError> {
    let env = root.env().clone();
    Ok(PhasePlan {
        user: override_
            .user
            .map(|user| normalize_user(&user))
            .transpose()?
            .or_else(|| root.user().map(str::to_owned)),
        env,
        network: normalize_network(
            authored_network(
                override_.network.as_deref(),
                override_.network_mode.as_deref(),
            )?,
            &override_.allowed_hosts,
            root.network(),
        )?,
        timeout: override_
            .timeout_sec
            .map(|seconds| normalize_timeout("steps.agent.timeout_sec", seconds))
            .transpose()?
            .or(root.timeout()),
    })
}

fn overlay_verifier_plan(
    root: &VerifierPlan,
    root_explicit_network: Option<&NetworkPolicy>,
    override_: StandardVerifierSection,
    environment: &EnvironmentPlan,
) -> Result<VerifierPlan, HarborImportError> {
    let mode = match override_.environment_mode.as_deref() {
        Some(value) => normalize_verifier_mode(Some(value))?,
        None if override_.environment.is_some() => VerifierMode::Separate,
        None => root.mode(),
    };
    let selected = root.environment().image_source().clone();
    let verifier_environment = match override_.environment {
        Some(verifier_environment) if mode == VerifierMode::Separate => normalize_environment(
            verifier_environment,
            selected.clone(),
            "steps.verifier.environment",
        )?,
        Some(_) => {
            return Err(HarborImportError::InvalidPackage(
                "steps.verifier.environment_mode='shared' conflicts with steps.verifier.environment"
                    .to_owned(),
            ));
        }
        None if mode == VerifierMode::Separate && root.mode() == VerifierMode::Separate => {
            EnvironmentPlan {
                image_source: selected.clone(),
                ..root.environment().clone()
            }
        }
        None if mode == VerifierMode::Separate => EnvironmentPlan {
            image_source: selected,
            ..environment.clone()
        },
        None => environment.clone(),
    };
    let mut env = root.phase().env().clone();
    env.extend(normalize_environment_bindings(override_.env)?);
    Ok(VerifierPlan {
        phase: PhasePlan {
            user: override_
                .user
                .map(|user| normalize_user(&user))
                .transpose()?
                .or_else(|| root.phase().user().map(str::to_owned)),
            env,
            network: normalize_network(
                authored_network(
                    override_.network.as_deref(),
                    override_.network_mode.as_deref(),
                )?,
                &override_.allowed_hosts,
                root_explicit_network.unwrap_or(verifier_environment.network()),
            )?,
            timeout: override_
                .timeout_sec
                .map(|seconds| normalize_timeout("steps.verifier.timeout_sec", seconds))
                .transpose()?
                .or(root.phase().timeout()),
        },
        mode,
        environment: verifier_environment,
        storage_mb: None,
        definition: None,
    })
}

fn normalize_verifier_mode(value: Option<&str>) -> Result<VerifierMode, HarborImportError> {
    match value {
        None | Some("shared") => Ok(VerifierMode::Shared),
        Some("separate") => Ok(VerifierMode::Separate),
        Some(value) => Err(HarborImportError::InvalidPackage(format!(
            "unsupported verifier environment_mode {value:?}"
        ))),
    }
}

fn timeout_pair(agent: &PhasePlan, verifier: &PhasePlan) -> Option<(Duration, Duration)> {
    agent.timeout().zip(verifier.timeout())
}

fn normalize_multi_step_reward_strategy(
    value: Option<String>,
) -> Result<MultiStepRewardStrategy, HarborImportError> {
    match value.as_deref() {
        None | Some("mean") => Ok(MultiStepRewardStrategy::Mean),
        Some("final") => Ok(MultiStepRewardStrategy::Final),
        Some(value) => Err(HarborImportError::InvalidPackage(format!(
            "unsupported multi_step_reward_strategy {value:?}"
        ))),
    }
}

fn validate_step_name(name: &str) -> Result<(), HarborImportError> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HarborImportError::InvalidPackage(format!(
            "step name must be a safe path component: {name:?}"
        )));
    }
    Ok(())
}

fn warn_artifact_collisions(artifacts: &[ArtifactSpec]) {
    let overlaps = |left: &Path, right: &Path| {
        left == Path::new(".")
            || right == Path::new(".")
            || left.starts_with(right)
            || right.starts_with(left)
    };
    for (index, artifact) in artifacts.iter().enumerate() {
        for (prior_index, prior) in artifacts[..index].iter().enumerate() {
            if overlaps(Path::new(prior.source()), Path::new(artifact.source()))
                || overlaps(&prior.host_target(), &artifact.host_target())
            {
                tracing::warn!(
                    first = prior_index,
                    later = index,
                    "artifact collection paths overlap; preserve authored order and the first host-path claimant"
                );
            }
        }
    }
}

fn normalize_verifier_phase(
    verifier: StandardVerifierSection,
    inherited_network: &NetworkPolicy,
) -> Result<PhasePlan, HarborImportError> {
    Ok(PhasePlan {
        user: verifier
            .user
            .map(|user| normalize_user(&user))
            .transpose()?,
        env: normalize_environment_bindings(verifier.env)?,
        network: normalize_network(
            authored_network(
                verifier.network.as_deref(),
                verifier.network_mode.as_deref(),
            )?,
            &verifier.allowed_hosts,
            inherited_network,
        )?,
        timeout: verifier
            .timeout_sec
            .map(|seconds| normalize_timeout("verifier.timeout_sec", seconds))
            .transpose()?
            .or(Some(Duration::from_secs(600))),
    })
}

fn authored_network<'a>(
    network: Option<&'a str>,
    harbor: Option<&'a str>,
) -> Result<Option<&'a str>, HarborImportError> {
    if network.is_some() && harbor.is_some() {
        return Err(HarborImportError::InvalidPackage(
            "network and network_mode cannot both be set".to_owned(),
        ));
    }
    Ok(harbor.or(network))
}

fn normalize_network(
    authored: Option<&str>,
    allowed_hosts: &[String],
    inherited: &NetworkPolicy,
) -> Result<NetworkPolicy, HarborImportError> {
    let Some(authored) = authored else {
        if allowed_hosts.is_empty() {
            return Ok(inherited.clone());
        }
        return Err(HarborImportError::InvalidPackage(
            "allowed_hosts requires network = \"allowlist\"".to_owned(),
        ));
    };
    match authored {
        "public" if allowed_hosts.is_empty() => Ok(NetworkPolicy::public()),
        "no-network" if allowed_hosts.is_empty() => Ok(NetworkPolicy::no_network()),
        "allowlist" => {
            NetworkPolicy::allowlist(allowed_hosts).map_err(HarborImportError::InvalidPackage)
        }
        "public" | "no-network" => Err(HarborImportError::InvalidPackage(
            "allowed_hosts requires network = \"allowlist\"".to_owned(),
        )),
        _ => Err(HarborImportError::InvalidPackage(format!(
            "unsupported network policy {authored:?}"
        ))),
    }
}

fn normalize_environment_bindings(
    bindings: BTreeMap<String, String>,
) -> Result<BTreeMap<String, EnvBinding>, HarborImportError> {
    bindings
        .into_iter()
        .map(|(name, value)| {
            if name.is_empty() || name.contains(['=', '\0']) {
                return Err(HarborImportError::InvalidPackage(
                    "task environment variable name is invalid".to_owned(),
                ));
            }
            let value = EnvBinding::parse(&value).map_err(HarborImportError::InvalidPackage)?;
            Ok((name, value))
        })
        .collect()
}

fn deserialize_timeout_seconds<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<f64>, D::Error> {
    use serde::de::Error as _;
    let value = deserialize_float_seconds(deserializer)?;
    if value.is_some_and(|value| !value.is_finite()) {
        return Err(D::Error::custom("timeout must be finite"));
    }
    Ok(value)
}

fn deserialize_float_seconds<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<f64>, D::Error> {
    use serde::de::Error as _;
    let value = match Option::<toml::Value>::deserialize(deserializer)? {
        None => return Ok(None),
        Some(toml::Value::Float(value)) => value,
        Some(toml::Value::Integer(value)) => value as f64,
        Some(toml::Value::Boolean(value)) => f64::from(u8::from(value)),
        Some(toml::Value::String(value)) => value
            .trim()
            .parse()
            .or_else(|error| {
                // Pydantic-core 2.41.5 shared.rs:60-70,101-108 retries using
                // the raw underscore-stripped string, without trimming it.
                if value.starts_with('_')
                    || value.ends_with('_')
                    || !value.contains('_')
                    || value.contains("__")
                {
                    Err(error)
                } else {
                    value.replace('_', "").parse()
                }
            })
            .map_err(|_| D::Error::custom("timeout must be numeric"))?,
        _ => return Err(D::Error::custom("timeout must be numeric")),
    };
    Ok(Some(value))
}

fn deserialize_user<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    use serde::de::Error as _;
    match Option::<toml::Value>::deserialize(deserializer)? {
        None => Ok(None),
        Some(toml::Value::String(value)) => Ok(Some(value)),
        Some(toml::Value::Integer(value)) => Ok(Some(value.to_string())),
        Some(toml::Value::Boolean(value)) => Ok(Some(u8::from(value).to_string())),
        Some(toml::Value::Float(value))
            if value.is_finite()
                && value.fract() == 0.0
                && value >= i64::MIN as f64
                && value < -(i64::MIN as f64) =>
        {
            Ok(Some((value as i64).to_string()))
        }
        _ => Err(D::Error::custom("user must be a string or integer UID")),
    }
}

fn normalize_user(user: &str) -> Result<String, HarborImportError> {
    crate::model::wire::plan::validate_user(user).map_err(HarborImportError::InvalidPackage)?;
    Ok(user.to_owned())
}

fn normalize_workdir(workdir: &str) -> Result<String, HarborImportError> {
    let parsed = Path::new(workdir);
    if !parsed.is_absolute()
        || parsed.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::CurDir | Component::Prefix(_)
            )
        })
    {
        return Err(HarborImportError::InvalidPackage(format!(
            "workdir must be an absolute isolated path: {workdir:?}"
        )));
    }
    Ok(format!(
        "/{}",
        parsed
            .components()
            .filter_map(|component| match component {
                Component::Normal(segment) => Some(segment.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/")
    ))
}

#[cfg(test)]
mod healthcheck_tests {
    use super::*;

    #[test]
    fn task_environment_keys_follow_exec_environment_not_shell_identifiers() {
        for name in ["MODE-ALT", "1MODE", "MODE.DOT", "mode space", "λ"] {
            let bindings = normalize_environment_bindings(BTreeMap::from([(
                name.to_owned(),
                "${HOST-NAME:-safe}".to_owned(),
            )]))
            .unwrap();
            assert_eq!(bindings[name].secret_reference(), Some("HOST-NAME"));
        }
        for name in ["", "MODE=OTHER", "MODE\0OTHER"] {
            assert!(
                normalize_environment_bindings(BTreeMap::from([(
                    name.to_owned(),
                    "value".to_owned()
                ),]))
                .is_err()
            );
        }
    }

    #[test]
    fn pinned_harbor_shell_string_and_zero_grace_normalize_without_rewriting_script() {
        // Harbor c3cc0d2ec06970486d80a574aa80d2a71289d762.
        let source =
            "command = 'test \"$READY\" = \"yes please\" && printf ok'\nstart_period_sec = 0.0\n";
        let dto: StandardHealthcheckSection = toml::from_str(source).unwrap();
        let plan = normalize_healthcheck("environment.healthcheck", dto).unwrap();
        assert_eq!(
            plan.command(),
            [
                "/bin/bash",
                "-c",
                "test \"$READY\" = \"yes please\" && printf ok"
            ]
        );
        assert_eq!(plan.start_period(), Some(Duration::ZERO));
        assert_eq!(plan.retries(), None);
    }

    #[test]
    fn argv_healthcheck_extension_stays_literal() {
        let dto: StandardHealthcheckSection =
            toml::from_str("command = ['probe', 'literal $VALUE']").unwrap();
        assert_eq!(
            normalize_healthcheck("environment.healthcheck", dto)
                .unwrap()
                .command(),
            ["probe", "literal $VALUE"]
        );
    }
}

fn normalize_healthcheck(
    section: &str,
    healthcheck: StandardHealthcheckSection,
) -> Result<HealthcheckPlan, HarborImportError> {
    // Pinned Harbor GKE executes a string through bash -c. The argv extension
    // remains literal; never split shell source on whitespace.
    let command = match healthcheck.command {
        StandardHealthcheckCommand::Shell(script) => {
            vec!["/bin/bash".to_owned(), "-c".to_owned(), script]
        }
        StandardHealthcheckCommand::Argv(argv) => argv,
    };
    validate_command(&format!("{section}.command"), &command)?;
    if healthcheck.retries == Some(0) {
        return Err(HarborImportError::InvalidPackage(format!(
            "{section}.retries must be positive"
        )));
    }
    Ok(HealthcheckPlan {
        command,
        start_period: healthcheck
            .start_period_sec
            .map(|seconds| {
                if seconds == 0.0 {
                    Ok(Duration::ZERO)
                } else {
                    normalize_timeout(&format!("{section}.start_period_sec"), seconds)
                }
            })
            .transpose()?,
        start_interval: normalize_optional_duration(
            &format!("{section}.start_interval_sec"),
            healthcheck.start_interval_sec,
        )?,
        interval: normalize_optional_duration(
            &format!("{section}.interval_sec"),
            healthcheck.interval_sec,
        )?,
        timeout: normalize_optional_duration(
            &format!("{section}.timeout_sec"),
            healthcheck.timeout_sec,
        )?,
        retries: healthcheck.retries,
    })
}

/// Parses an authored `[[steps]].min_reward` gate: a float gates the scalar
/// `reward` key and a table gates each declared key (pinned Harbor
/// `StepConfig.min_reward`).
fn normalize_step_min_reward(
    step_name: &str,
    min_reward: Option<toml::Value>,
) -> Result<Option<StepMinReward>, HarborImportError> {
    let field = format!("steps[{step_name}].min_reward");
    let Some(value) = min_reward else {
        return Ok(None);
    };
    let invalid = |reason: String| HarborImportError::InvalidPackage(reason);
    match value {
        toml::Value::Float(value) => StepMinReward::reward(value)
            .map(Some)
            .map_err(|_| invalid(format!("{field} must be a finite number"))),
        toml::Value::Integer(value) => StepMinReward::reward(value as f64)
            .map(Some)
            .map_err(|_| invalid(format!("{field} must be a finite number"))),
        toml::Value::Table(table) => {
            let mut thresholds = BTreeMap::new();
            for (key, value) in table {
                let threshold = match value {
                    toml::Value::Float(value) => value,
                    toml::Value::Integer(value) => value as f64,
                    _ => {
                        return Err(invalid(format!("{field}.{key} must be a finite number")));
                    }
                };
                if !threshold.is_finite() {
                    return Err(invalid(format!("{field}.{key} must be a finite number")));
                }
                thresholds.insert(key, threshold);
            }
            StepMinReward::metrics(thresholds)
                .map(Some)
                .map_err(|_| invalid(format!("{field} metric names must be nonblank")))
        }
        _ => Err(invalid(format!(
            "{field} must be a number or a table of metric thresholds"
        ))),
    }
}

fn normalize_optional_duration(
    field: &str,
    seconds: Option<f64>,
) -> Result<Option<Duration>, HarborImportError> {
    seconds
        .map(|seconds| normalize_timeout(field, seconds))
        .transpose()
}

fn normalize_standard_artifacts(
    artifacts: Vec<StandardArtifactDto>,
    compose: Option<&ComposeProjectPlan>,
) -> Result<Vec<ArtifactSpec>, HarborImportError> {
    artifacts
        .into_iter()
        .map(|artifact| match artifact {
            StandardArtifactDto::Path(source) => Ok(ArtifactSpec::collected(
                normalize_standard_artifact_source(&source, false)?,
                None,
                Vec::new(),
            )),
            StandardArtifactDto::Collected(artifact) => {
                let service = normalize_service_reference(artifact.service.as_deref(), compose)?;
                let source = normalize_standard_artifact_source(
                    &artifact.source,
                    service.as_str() != "main",
                )?;
                let destination = artifact
                    .destination
                    .filter(|destination| !destination.is_empty())
                    .map(|destination| normalize_artifact_destination(&destination))
                    .transpose()?;
                let exclude = normalize_artifact_exclusions(artifact.exclude)?;
                if artifact.service.is_none() {
                    Ok(ArtifactSpec::collected(source, destination, exclude))
                } else {
                    Ok(ArtifactSpec::collected_for_service(
                        source,
                        destination,
                        exclude,
                        service,
                    ))
                }
            }
        })
        .collect()
}

fn normalize_standard_artifact_source(
    path: &str,
    sidecar: bool,
) -> Result<String, HarborImportError> {
    if path.contains('\0')
        || Path::new(path)
            .components()
            .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(HarborImportError::InvalidPackage(
            "artifact source must not contain NUL or parent components".into(),
        ));
    }
    let bytes = path.as_bytes();
    let windows_absolute = bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'/' | b'\\');
    if sidecar && !path.starts_with('/') && !windows_absolute {
        return Err(HarborImportError::InvalidPackage(
            "sidecar artifact source must be absolute".into(),
        ));
    }
    Ok(path.to_owned())
}

fn normalize_artifact_exclusions(patterns: Vec<String>) -> Result<Vec<String>, HarborImportError> {
    if patterns.iter().any(|pattern| pattern.contains('\0')) {
        return Err(HarborImportError::InvalidPackage(
            "artifact exclusion contains NUL".into(),
        ));
    }
    Ok(patterns)
}

#[cfg(test)]
#[test]
fn artifact_exclusions_preserve_task_tar_grammar_order_and_duplicates() {
    let patterns: Vec<String> = [
        "./cache/",
        "[[:alpha:]]",
        "",
        "/absolute",
        "../parent",
        "a//b",
        "literal'\n*",
        "./cache/",
    ]
    .map(String::from)
    .into();
    assert_eq!(
        normalize_artifact_exclusions(patterns.clone()).unwrap(),
        patterns
    );
    let many: Vec<String> = (0..4100).map(|index| format!("pattern-{index}")).collect();
    assert_eq!(normalize_artifact_exclusions(many.clone()).unwrap(), many);
    assert!(normalize_artifact_exclusions(vec!["bad\0pattern".into()]).is_err());
}

fn normalize_timeout(field: &str, seconds: f64) -> Result<Duration, HarborImportError> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(HarborImportError::InvalidPackage(format!(
            "{field} must be finite and positive"
        )));
    }
    let duration = Duration::try_from_secs_f64(seconds).map_err(|error| {
        HarborImportError::InvalidPackage(format!("{field} is invalid: {error}"))
    })?;
    if duration.is_zero() {
        return Err(HarborImportError::InvalidPackage(format!(
            "{field} is below nanosecond precision"
        )));
    }
    Ok(duration)
}

fn read_required_source_file(
    source: &AcquiredSource,
    relative_path: &str,
) -> Result<String, HarborImportError> {
    String::from_utf8(read_required_source_bytes(source, relative_path)?)
        .map_err(|error| HarborImportError::InvalidPackage(format!("{relative_path}: {error}")))
}

fn read_required_source_bytes(
    source: &AcquiredSource,
    relative_path: &str,
) -> Result<Vec<u8>, HarborImportError> {
    Ok(source.read(relative_path)?.to_vec())
}

fn validate_command(field: &str, command: &[String]) -> Result<(), HarborImportError> {
    if command.is_empty() || command.iter().any(|part| part.trim().is_empty()) {
        return Err(HarborImportError::InvalidPackage(format!(
            "{field} must be a nonempty argv"
        )));
    }
    Ok(())
}

fn normalize_declared_artifacts(artifacts: Vec<String>) -> Result<Vec<String>, HarborImportError> {
    let mut normalized = Vec::with_capacity(artifacts.len());
    let mut paths = BTreeSet::new();
    for path in artifacts {
        let path = normalize_artifact_path(&path)?;
        if !paths.insert(path.clone()) {
            return Err(HarborImportError::InvalidPackage(format!(
                "declared artifact path is duplicated: {path:?}"
            )));
        }
        normalized.push(path);
    }
    Ok(normalized)
}

fn normalize_artifact_path(path: &str) -> Result<String, HarborImportError> {
    let parsed = Path::new(path);
    if !parsed.is_absolute() || parsed == Path::new("/") {
        return Err(invalid_artifact_path(path));
    }
    if parsed.components().any(|component| {
        matches!(
            component,
            Component::ParentDir | Component::CurDir | Component::Prefix(_)
        )
    }) {
        return Err(invalid_artifact_path(path));
    }
    Ok(format!(
        "/{}",
        parsed
            .components()
            .filter_map(|component| match component {
                Component::Normal(segment) => Some(segment.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/")
    ))
}

fn normalize_artifact_destination(path: &str) -> Result<String, HarborImportError> {
    let parsed = Path::new(path);
    let has_name = parsed
        .components()
        .any(|part| matches!(part, Component::Normal(_)));
    if path.contains(['\0', '\\'])
        || parsed.is_absolute()
        || !has_name
        || path.trim_end_matches('/') == "manifest.json"
        || parsed
            .components()
            .any(|part| matches!(part, Component::ParentDir | Component::Prefix(_)))
    {
        return Err(HarborImportError::InvalidPackage(format!(
            "artifact destination must be an isolated relative path: {path:?}"
        )));
    }
    Ok(path.to_owned())
}

fn invalid_artifact_path(path: &str) -> HarborImportError {
    HarborImportError::InvalidPackage(format!(
        "declared artifact path must be absolute and isolated: {path:?}"
    ))
}

#[cfg(test)]
mod verifier_mode_tests {
    use super::*;

    fn agent_environment() -> (ImageSource, EnvironmentPlan) {
        let image = ImageSource::prebuilt("agent:fixture".into()).unwrap();
        let environment = normalize_environment(
            toml::from_str("docker_image = 'agent:fixture'").unwrap(),
            image.clone(),
            "environment",
        )
        .unwrap();
        (image, environment)
    }

    #[test]
    fn verifier_environment_accepts_unused_build_float_and_ignores_startup_value() {
        // Harbor c3cc0d2: this is an unconstrained Pydantic float, not an
        // active duration. startup_timeout_sec is an ignored extra.
        let (image, environment) = agent_environment();
        for (build, expected) in [
            ("71", 71.0),
            ("'71.5'", 71.5),
            ("\" \\t71.5\\r\\n\"", 71.5),
            ("'Infinity'", f64::INFINITY),
            ("'1_0'", 10.0),
            ("'1_0.5'", 10.5),
            ("'1e1_0'", 1e10),
            ("'1_e10'", 1e10),
            ("'1_.0'", 1.0),
            ("'1._0'", 1.0),
            ("'+_1'", 1.0),
            ("'i_nf'", f64::INFINITY),
            ("'in_f'", f64::INFINITY),
            ("'n_an'", f64::NAN),
            ("true", 1.0),
            ("0", 0.0),
            ("-1", -1.0),
            ("inf", f64::INFINITY),
            ("'-inf'", f64::NEG_INFINITY),
            ("nan", f64::NAN),
        ] {
            for startup in ["19", "'not a duration'", "[1, 2]", "{ ignored = true }"] {
                let section = format!(
                    "[environment]\nbuild_timeout_sec = {build}\nstartup_timeout_sec = {startup}\n"
                );
                let verifier: StandardVerifierSection = toml::from_str(&section).unwrap();
                let authored = verifier.environment.as_ref().unwrap();
                let actual = authored.build_timeout_sec.unwrap();
                assert!(actual == expected || actual.is_nan() && expected.is_nan());
                assert!(authored.startup_timeout_sec.is_none());
                assert!(
                    normalize_verifier_plan(verifier.clone(), &environment, image.clone()).is_ok(),
                    "{section}"
                );
                let root = normalize_verifier_plan(
                    StandardVerifierSection::default(),
                    &environment,
                    image.clone(),
                )
                .unwrap();
                assert!(overlay_verifier_plan(&root, None, verifier, &environment).is_ok());
            }
        }
        for build in [
            "'not numeric'",
            "[]",
            "{ invalid = true }",
            "'1__0'",
            "'_10'",
            "'10_'",
            "' 1_0 '",
            "'١٢.٥'",
            "'１２.５'",
        ] {
            let section = format!("[environment]\nbuild_timeout_sec = {build}\n");
            assert!(toml::from_str::<StandardVerifierSection>(&section).is_err());
        }
        for (build, expected) in [("'1_0'", 10.0), ("'1_0.5'", 10.5), ("'1_e1'", 10.0)] {
            let section = format!("build_timeout_sec = {build}");
            let root: StandardEnvironmentSection = toml::from_str(&section).unwrap();
            let seconds = root.build_timeout_sec.unwrap();
            assert_eq!(seconds, expected);
            assert_eq!(
                normalize_timeout("environment.build_timeout_sec", seconds).unwrap(),
                Duration::from_secs_f64(expected)
            );
        }
        // Unlike the unused nested float, operative deadlines must still
        // satisfy the existing finite Duration contract after float coercion.
        for value in ["nan", "inf", "'-inf'", "'in_f'", "'n_an'"] {
            let root: StandardEnvironmentSection =
                toml::from_str(&format!("build_timeout_sec = {value}")).unwrap();
            assert!(
                normalize_timeout(
                    "environment.build_timeout_sec",
                    root.build_timeout_sec.unwrap()
                )
                .is_err()
            );
            assert!(
                toml::from_str::<StandardAgentSection>(&format!("timeout_sec = {value}")).is_err()
            );
        }
    }

    #[test]
    fn compose_startup_cap_preserves_absence_without_a_shorter_default() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("environment")).unwrap();
        std::fs::write(directory.path().join("task.toml"), "").unwrap();
        std::fs::write(
            directory.path().join("environment/docker-compose.yaml"),
            "services: {}\n",
        )
        .unwrap();
        let source =
            crate::source::import::acquire_source_tree(directory.path(), "task.toml").unwrap();
        for (build, expected) in [("", 600), ("build_timeout_sec = 1800\n", 1800)] {
            for cap in [None, Some(17), Some(1800)] {
                let startup = cap.map_or_else(String::new, |seconds| {
                    format!("startup_timeout_sec = {seconds}\n")
                });
                let environment: StandardEnvironmentSection =
                    toml::from_str(&format!("{build}{startup}")).unwrap();
                let project = normalize_compose_project(&source, &environment)
                    .unwrap()
                    .unwrap();
                assert_eq!(project.build_timeout(), Duration::from_secs(expected));
                assert_eq!(project.startup_timeout(), cap.map(Duration::from_secs));
            }
        }
    }

    #[test]
    fn root_verifier_environment_implies_separate_unless_mode_is_explicit() {
        // Harbor c3cc resolves the explicit
        // mode first, otherwise environment presence implies a separate verifier.
        let (image, environment) = agent_environment();
        for (section, expected) in [
            ("", VerifierMode::Shared),
            ("environment_mode = 'shared'", VerifierMode::Shared),
            ("environment_mode = 'separate'", VerifierMode::Separate),
            (
                "[environment]\ndocker_image = 'verifier:fixture'",
                VerifierMode::Separate,
            ),
        ] {
            let plan = normalize_verifier_plan(
                toml::from_str(section).unwrap(),
                &environment,
                image.clone(),
            )
            .unwrap();
            assert_eq!(plan.mode(), expected, "{section}");
        }
        let conflict =
            "environment_mode = 'shared'\n[environment]\ndocker_image = 'verifier:fixture'";
        assert!(
            normalize_verifier_plan(toml::from_str(conflict).unwrap(), &environment, image,)
                .is_err()
        );
    }

    #[test]
    fn step_verifier_environment_precedes_inheritance_but_not_explicit_shared() {
        // Oracle precedence is explicit step mode > step environment > resolved
        // task mode > shared; the environment definition inherits independently.
        let (image, environment) = agent_environment();
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("task.toml"), "").unwrap();
        let source =
            crate::source::import::acquire_source_tree(directory.path(), "task.toml").unwrap();
        for (root, step, expected_mode, expected_image) in [
            ("", "", VerifierMode::Shared, "agent:fixture"),
            (
                "",
                "[environment]\ndocker_image = 'step:fixture'",
                VerifierMode::Separate,
                "step:fixture",
            ),
            (
                "[environment]\ndocker_image = 'root:fixture'",
                "",
                VerifierMode::Separate,
                "root:fixture",
            ),
            (
                "[environment]\ndocker_image = 'root:fixture'",
                "environment_mode = 'shared'",
                VerifierMode::Shared,
                "agent:fixture",
            ),
            (
                "",
                "environment_mode = 'separate'",
                VerifierMode::Separate,
                "agent:fixture",
            ),
        ] {
            let root_section: StandardVerifierSection = toml::from_str(root).unwrap();
            let step_section: StandardVerifierSection = toml::from_str(step).unwrap();
            let root =
                normalize_verifier_plan(root_section.clone(), &environment, image.clone()).unwrap();
            let plan = overlay_verifier_plan(
                &root,
                (root_section.network.is_some() || root_section.network_mode.is_some())
                    .then(|| root.phase().network()),
                step_section.clone(),
                &environment,
            )
            .unwrap();
            let plan = resolve_verifier_definition(
                &source,
                plan,
                &root_section,
                Some(("phase", &step_section)),
                &environment,
                &StandardEnvironmentSection::default(),
            )
            .unwrap();
            assert_eq!(plan.mode(), expected_mode, "{step}");
            assert_eq!(
                plan.environment().image_source().reference(),
                Some(expected_image)
            );
        }
        let root = normalize_verifier_plan(
            StandardVerifierSection::default(),
            &environment,
            image.clone(),
        )
        .unwrap();
        let conflict = "environment_mode = 'shared'\n[environment]\ndocker_image = 'step:fixture'";
        assert!(
            overlay_verifier_plan(&root, None, toml::from_str(conflict).unwrap(), &environment)
                .is_err()
        );
    }
}
