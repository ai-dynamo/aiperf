// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`BoundHarborTask`]: one Harbor lock member bound for a native agent
//! trial.
//!
//! The binding splits the member's materialized package three ways:
//!
//! - [`TaskManifest`]: identities and resolved environment facts (lock and
//!   member digests, workdir, user, resources, deadlines). Safe to record.
//! - [`AgentTaskInputs`]: what the agent's side of the trial consumes — the
//!   instruction and the `environment/` image build context. Nothing else of
//!   the package reaches the agent container: the image is built from
//!   `environment/` alone and the container gets no host mount.
//! - [`PrivateTaskAssets`]: `tests/` and `solution/`. They have no accessor
//!   except through a [`VerifyStage`] key, which only the trial lifecycle's
//!   verify stage mints, so no agent-stage code path can name them.
//!
//! Ordinary public binding admits standard singleton packages. Preparation uses
//! [`OriginalHarborTask`] to select and prepare each original ordinal before
//! retaining a [`PreparedHarborProgram`], without admitting runtime execution.
//! Compose and authored/image-default workdirs use their selected owners. Authored host-variable
//! templates resolve only at execution preparation and use private phase
//! environments; publication never resolves them. Installed-provider model
//! credentials remain separate. Literal agent and verifier environment bindings
//! are carried to their phase's commands. The
//! task's authored, fully resolved agent- and verifier-phase network policies
//! are recorded as [`PhaseNetwork`]s (Harbor's default is `public`). A plan
//! is checked using the selected step's posture and original task baseline,
//! not an unrelated first step: `eval run` supports the `public` and
//! `no-network` phase networks only, with no network change inside one
//! container, and it neither widens nor silently narrows the authored
//! posture. A keyless external
//! agent ([`BoundHarborTask::bind_keyless_endpoint`]) additionally requires
//! the task's declared public agent network and receives the bound
//! `OPENAI_BASE_URL`; a native agent's model calls go through the trial's
//! request plane on the host.

use crate::execution::task_runtime::{TaskSourceInstall, TaskTopologyRequest};
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::mcp::McpServerSpec;
use crate::model::wire::plan::{ArtifactSpec, ComposeProjectPlan, ComposeServiceName};
use crate::model::wire::policy::PhaseNetwork;
use crate::model::wire::task::topology::{
    ComposeMainSource, ComposeNetworkPolicy, ComposeOverlay, HarborComposeTopology,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::capture::run_config::ExternalAgentProvider;
use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};

use crate::execution::task::ArtifactDigest;
use crate::execution::task::source_identity::TaskSourceIdentity;
use crate::execution::task_image::standard_task_roots;
use crate::model::wire::import::{HarborDatasetLockV1, HarborDatasetSelection};
use crate::model::wire::plan::BenchmarkExecutionPlan;
use crate::model::wire::plan::NetworkPolicy;
use crate::source::import::ImportedTask;
use crate::source::import::{HarborAdvisoryEnvironment, MaterializedSource};

/// Why a lock member could not be bound for a native trial.
#[derive(Debug, thiserror::Error)]
pub enum HarborTaskBindError {
    /// The selected ordinal is not a member of the lock.
    #[error("dataset member ordinal {0} is not in the lock")]
    UnknownMember(u32),
    /// The member's package is not runnable by the native trial lifecycle.
    #[error("dataset member {name:?} is not runnable natively: {reason}")]
    Unsupported {
        /// The member name.
        name: String,
        /// Why the package is refused.
        reason: String,
    },
    /// The member's package could not be materialized.
    #[error("dataset member {name:?} could not be materialized: {reason}")]
    Materialization {
        /// The member name.
        name: String,
        /// The materialization failure.
        reason: String,
    },
}

/// Identities and resolved environment facts of one bound member.
#[derive(Clone, Debug)]
pub struct TaskManifest {
    /// Logical lock member name, distinct from validated run-directory coordinates.
    pub name: String,
    /// The member's original registry ordinal.
    pub ordinal: u32,
    /// The locked dataset's Harbor name (e.g. `swebench-verified`).
    pub dataset_name: String,
    /// The executable lock's digest.
    pub lock_sha256: String,
    /// The selected subset's digest.
    pub selection_sha256: String,
    /// Harbor-compatible calculated task SHA-256 from the lock.
    pub harbor_sha256: String,
    /// Raw source-tree identity from the lock.
    pub source_digest: ArtifactDigest,
    /// Normalized package identity from the lock.
    pub normalized_package_digest: ArtifactDigest,
    /// Absolute working directory every command starts in.
    pub workdir: String,
    /// The container user agent commands run as, when the task declares one.
    pub user: Option<String>,
    /// The container user the verifier runs as, when the task declares one.
    pub verifier_user: Option<String>,
    /// Literal public environment bindings set on every agent command.
    pub environment: BTreeMap<String, String>,
    /// Literal public environment bindings set on the verifier command
    /// (`[verifier]` baseline, then phase overrides).
    pub verifier_environment: BTreeMap<String, String>,
    /// Whole-CPU and MiB memory bounds, when the task declares them.
    pub resources: Option<crate::model::wire::plan::ContainerResources>,
    /// The task's authored, fully resolved agent-phase network.
    pub agent_network: PhaseNetwork,
    /// The task's authored, fully resolved verifier-phase network.
    pub verifier_network: PhaseNetwork,
    /// The task's authored agent deadline (`[agent].timeout_sec`).
    pub agent_timeout: Option<Duration>,
    /// The task's authored verifier deadline (`[verifier].timeout_sec`).
    pub verifier_timeout: Option<Duration>,
}

#[derive(Clone, Debug)]
struct ProviderSetup {
    provider: ExternalAgentProvider,
    version: Option<String>,
    /// Pi's pinned MCP adapter joins the install when the task authors
    /// `environment.mcp_servers` (harbor-upstream `c3cc0d2`).
    mcp_adapter: bool,
}

/// What the agent's side of a trial consumes.
#[derive(Clone, Debug)]
pub struct AgentTaskInputs {
    /// The authored instruction, rendered into the preset's
    /// `<pr_description>`.
    pub instruction: String,
    environment_context: Option<PathBuf>,
    prebuilt_image: Option<String>,
    environment_upload: Option<PathBuf>,
    endpoint: AgentEndpoint,
    declared_artifacts: Vec<ArtifactSpec>,
    image_override: Option<String>,
    installed_command: Vec<String>,
    /// Authored root-environment MCP server registrations
    /// (`environment.mcp_servers`), validated at import; installed providers
    /// that register MCP servers consume them.
    mcp_servers: Vec<McpServerSpec>,
    /// Authored in-environment skills directory (`environment.skills_dir`),
    /// copied into the provider's skills configuration directory.
    skills_dir: Option<String>,
    /// Public environment additions from the external-agent provider (its
    /// base URL, model and fixed non-interactive variables), merged into the
    /// agent container's environment at trial provision.
    provider_environment: BTreeMap<String, String>,
    /// Installed runtime and requested pin, bound with its credential environment.
    provider_setup: Option<ProviderSetup>,
    /// Secret environment additions from the external-agent provider (its
    /// model credential), delivered through the Docker secret seam.
    provider_secret_environment: BTreeMap<EnvName, SecretValue>,
    /// The task's resolved MCP credential provenance (Harbor's
    /// `MCPHeaderEnv.secrets`): the exact
    /// values live masking and diagnostic scrubbing retain, kept separate
    /// from the delivery carriers so a public header value never becomes a
    /// redaction needle (Harbor excludes carrier names from
    /// name-based secrecy inference). Never an environment entry.
    provider_control_secrets: Vec<SecretValue>,
}

impl AgentTaskInputs {
    /// The `environment/` image build context. Only this directory is ever
    /// sent to the image build; tests and solution are siblings it cannot
    /// reach.
    pub fn environment_context(&self) -> Option<&Path> {
        self.environment_context.as_deref()
    }

    /// Task-authored prebuilt selector, independent of explicit sandbox overrides.
    pub fn prebuilt_image(&self) -> Option<&str> {
        self.prebuilt_image.as_deref()
    }

    /// Environment assets Harbor uploads for an image without a build definition.
    pub fn environment_upload(&self) -> Option<&Path> {
        self.environment_upload.as_deref()
    }

    /// Explicit image override, pinned before either container is created.
    pub fn image_override(&self) -> Option<&str> {
        self.image_override.as_deref()
    }

    /// The package's installed-agent argv (used when agent.command is absent).
    pub fn installed_command(&self) -> &[String] {
        &self.installed_command
    }

    /// Authored MCP server registrations for the agent, in authored order.
    pub fn mcp_servers(&self) -> &[McpServerSpec] {
        &self.mcp_servers
    }

    /// Authored in-environment skills directory, if any.
    pub fn skills_dir(&self) -> Option<&str> {
        self.skills_dir.as_deref()
    }

    /// How the agent reaches its model.
    pub fn endpoint(&self) -> &AgentEndpoint {
        &self.endpoint
    }

    /// Complete authored artifacts, with the main convention directory prepended
    /// only when not explicitly declared. External-agent collection is private,
    /// untrusted evidence; it does not authorize public report publication.
    pub fn declared_artifacts(&self) -> &[ArtifactSpec] {
        &self.declared_artifacts
    }

    /// The provider and authored version to install, plus whether Pi's MCP
    /// adapter joins the install; absent for native/custom commands.
    pub fn provider_setup(&self) -> Option<(ExternalAgentProvider, Option<&str>, bool)> {
        self.provider_setup
            .as_ref()
            .map(|setup| (setup.provider, setup.version.as_deref(), setup.mcp_adapter))
    }

    /// Public environment additions from the external-agent provider.
    pub fn provider_environment(&self) -> &BTreeMap<String, String> {
        &self.provider_environment
    }

    /// Secret environment additions from the external-agent provider.
    pub fn provider_secret_environment(&self) -> &BTreeMap<EnvName, SecretValue> {
        &self.provider_secret_environment
    }

    /// The task's resolved MCP credential provenance: the exact values live
    /// masking and diagnostic scrubbing must retain (the composed header
    /// values' sensitive spellings, never the public carrier values).
    pub fn provider_control_secrets(&self) -> &[SecretValue] {
        &self.provider_control_secrets
    }

    /// Binds the installed runtime/version, its public/secret environment and
    /// the resolved MCP credential provenance together before provisioning;
    /// native/custom agents leave these absent.
    pub fn set_provider_environment(
        &mut self,
        provider: ExternalAgentProvider,
        version: Option<String>,
        public: BTreeMap<String, String>,
        secret: BTreeMap<EnvName, SecretValue>,
        control_secrets: Vec<SecretValue>,
    ) {
        self.provider_setup = Some(ProviderSetup {
            provider,
            version,
            mcp_adapter: provider == ExternalAgentProvider::Pi && !self.mcp_servers.is_empty(),
        });
        self.provider_environment = public;
        self.provider_secret_environment = secret;
        self.provider_control_secrets = control_secrets;
    }
}

/// How the agent reaches its model. A native agent's model calls go through
/// the trial's request plane on the host, so its container receives no
/// endpoint. A keyless external agent's container receives only
/// `OPENAI_BASE_URL` (the keyless contract). Either way the
/// container runs on the task's authored agent-phase network
/// ([`TaskManifest::agent_network`]); a keyless binding requires it public.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum AgentEndpoint {
    /// A command-only external agent: no model endpoint is configured or injected.
    CommandOnly,
    /// The trial's request plane on the host; nothing in the container.
    #[default]
    RequestPlane,
    /// The bound keyless base URL.
    KeylessUrl {
        /// The validated keyless base URL the agent receives as
        /// `OPENAI_BASE_URL`.
        base_url: String,
    },
}

/// The environment variable a keyless external agent's endpoint arrives in.
pub const KEYLESS_BASE_URL_VARIABLE: &str = "OPENAI_BASE_URL";

/// Marks trusted verifier image preparation or the trial's verify/oracle phase.
/// Private inputs never become agent inputs; execution reads them only through
/// the owning lifecycle, while image preparation retains separate private custody.
#[derive(Debug)]
pub struct VerifyStage(());

impl VerifyStage {
    /// Enter trusted preparation or verification custody, never an agent tool scope.
    /// Cross-crate preparation and trial owners require this explicit marker.
    pub fn enter() -> Self {
        Self(())
    }
}

/// One private task directory (host path inside the bound task's private
/// materialization).
#[derive(Clone, Debug)]
pub struct PrivateTaskDir(PathBuf);

/// The verifier-only task material and optional independent image definition.
#[derive(Clone, Debug)]
pub struct PrivateTaskAssets {
    tests: Vec<PrivateTaskDir>,
    solution: Option<PrivateTaskDir>,
}

impl PrivateTaskAssets {
    /// Original root then selected-step tests, merged into `/tests` only at verify.
    pub fn tests(&self, _: &VerifyStage) -> impl Iterator<Item = &Path> {
        self.tests.iter().map(|directory| directory.0.as_path())
    }

    /// The reference solution directory, when the package carries one (the
    /// oracle stage's input).
    pub fn solution(&self, _: &VerifyStage) -> Option<&Path> {
        self.solution
            .as_ref()
            .map(|directory| directory.0.as_path())
    }
}

#[derive(Clone)]
struct ResolvedPhaseTimeouts {
    verifier: Option<Duration>,
    agent_setup: Option<Duration>,
    environment_build: Option<Duration>,
}

/// Independently authored separate-verifier environment. Private build inputs never reach the agent.
#[derive(Clone)]
pub struct BoundVerifierEnvironment {
    /// Selected immutable source declaration, with independent image precedence.
    pub source: crate::model::wire::plan::ImageSource,
    /// Real original selected context identity, including proven absence.
    pub source_digest: ArtifactDigest,
    /// Selected private definition; absent only for the explicit root fallback.
    pub definition: Option<crate::model::wire::plan::VerifierEnvironmentDefinition>,
    archive: Arc<[u8]>,
    compose_document: Option<Arc<[u8]>>,
    needs_prebuilt_environment_install: bool,
    /// Actual retained Dockerfile context; absent for prebuilt images.
    pub context: Option<PathBuf>,
    /// Resolved image-native directory, or authored absolute override.
    pub workdir: Option<String>,
    /// Independent resource policy, not the root task's caps.
    pub resources: Option<crate::model::wire::plan::ContainerResources>,
    /// Effective signed storage request; recorded, not an enforced disk quota.
    pub storage_mb: Option<i64>,
    /// Exact image prepared before planning; never re-resolve an authored tag during verify.
    pub image: Option<crate::execution::task::image::PreparedVerifierImage>,
    /// Explicit platform-manifest binding for a registry-backed verifier.
    pub registry_image: Option<crate::execution::task::image::PreparedRegistryImage>,
}

impl std::fmt::Debug for BoundVerifierEnvironment {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BoundVerifierEnvironment")
            .field("source", &self.source)
            .field("source_digest", &self.source_digest)
            .finish_non_exhaustive()
    }
}

impl BoundVerifierEnvironment {
    /// Bind one selected source. Captured payloads are attached only by package binding.
    pub fn new(
        source: crate::model::wire::plan::ImageSource,
        source_digest: ArtifactDigest,
        context: Option<PathBuf>,
        workdir: Option<String>,
        resources: Option<crate::model::wire::plan::ContainerResources>,
    ) -> Self {
        Self {
            source,
            source_digest,
            context,
            workdir,
            resources,
            storage_mb: None,
            definition: None,
            archive: Arc::from([]),
            compose_document: None,
            needs_prebuilt_environment_install: false,
            image: None,
            registry_image: None,
        }
    }

    /// Captured context, never a loose upload of a private bundled verifier tree.
    pub fn archive(&self, _: &VerifyStage) -> Arc<[u8]> {
        self.archive.clone()
    }

    /// Original selected Compose bytes, without runtime agent overlays.
    #[cfg(any(test, feature = "test-util"))]
    pub fn compose_document(&self, _: &VerifyStage) -> Option<&[u8]> {
        self.compose_document.as_deref()
    }

    /// Bind captured loose root-environment contents to this verifier's actual image.
    /// Eligibility is captured from the original root tree, never agent overlays or
    /// mere prebuilt selection. A bundled private context is never startup data.
    pub fn prebuilt_environment_install(
        &self,
        _: &VerifyStage,
        image: &str,
    ) -> Option<TaskSourceInstall> {
        (self.needs_prebuilt_environment_install
            && self.definition.is_none()
            && self.source.reference().is_some()
            && !self.source.bundles_tests())
        .then(|| TaskSourceInstall::new(image.to_owned(), self.archive.clone()))
    }
}

/// One original immutable import and materialization shared by selected step bindings.
/// This is private source custody, not public authored-program execution admission.
pub struct OriginalHarborTask {
    imported: Option<ImportedTask>,
    materialized: MaterializedSource,
    environment_archive: Arc<[u8]>,
    compose_document: Option<Arc<[u8]>>,
}

impl OriginalHarborTask {
    /// Materializes the original captured source once, without provider effects.
    pub fn materialize(imported: ImportedTask) -> Result<Arc<Self>, HarborTaskBindError> {
        let package = &imported.package;
        let name = imported.task.id.as_str();
        let materialization = |reason: String| HarborTaskBindError::Materialization {
            name: name.to_owned(),
            reason,
        };
        let source = package
            .materialize_source()
            .map_err(|error| materialization(error.to_string()))?;
        let environment_archive: Arc<[u8]> = Arc::from(
            package
                .environment_archive()
                .map_err(|error| materialization(error.to_string()))?,
        );
        let compose_document = package
            .compose_document()
            .map_err(|error| materialization(error.to_string()))?
            .map(Arc::from);
        Ok(Arc::new(Self {
            imported: Some(imported),
            materialized: source,
            environment_archive,
            compose_document,
        }))
    }

    /// Binds an ordinal in this original plan; does not admit a program or launch a step.
    pub fn bind_step(
        self: &Arc<Self>,
        identity: TaskSourceIdentity,
        step_ordinal: usize,
        workdir_override: Option<&str>,
    ) -> Result<BoundHarborTask, HarborTaskBindError> {
        let package = self.imported.as_ref().map(|imported| &imported.package);
        if !package.is_some_and(|package| {
            package.is_standard_directory() && package.native_graph().is_none()
        }) {
            return Err(HarborTaskBindError::Unsupported {
                name: identity.name.clone(),
                reason: "only an ordinary original task has authored step bindings".into(),
            });
        }
        BoundHarborTask::bind_selected_materialized(
            self.clone(),
            identity,
            step_ordinal,
            workdir_override,
        )
    }
}

/// Host-private original source and selected step, not runtime continuation authority.
pub struct OriginalHarborStep {
    source: Arc<OriginalHarborTask>,
    step_ordinal: usize,
    member: TaskSourceIdentity,
}

impl OriginalHarborStep {
    /// Selected original-plan ordinal, distinct from the dataset-member ordinal.
    pub fn ordinal(&self) -> usize {
        self.step_ordinal
    }

    /// Checks this captured selection without consulting a pathname or provider.
    pub fn is_bound_to(&self, task: &BoundHarborTask) -> bool {
        self.has_source_member(task) && self.step_ordinal == task.step_ordinal
    }

    /// Checks the immediately following binding in the same retained import and member.
    pub fn is_followed_by(&self, next: &BoundHarborTask) -> bool {
        self.source.imported.as_ref().is_some_and(|original| {
            self.member.matches_imported(original)
                && self.has_source_member(next)
                && self.step_ordinal.checked_add(1) == Some(next.step_ordinal)
        })
    }

    fn has_source_member(&self, task: &BoundHarborTask) -> bool {
        Arc::ptr_eq(&self.source, &task.source) && self.member.matches_manifest(&task.manifest)
    }
}

/// Dense host-private preparations from one original source/member/plan.
/// Constituents never contain another program or serialized runtime authority.
#[derive(Clone)]
pub struct PreparedHarborProgram {
    bindings: Vec<BoundHarborTask>,
}

impl PreparedHarborProgram {
    /// Actual prepared snapshots in original authored ordinal order.
    pub fn bindings(&self) -> &[BoundHarborTask] {
        &self.bindings
    }
}

/// One Harbor lock member bound for a native agent trial.
#[derive(Clone)]
pub struct BoundHarborTask {
    /// Identities and resolved environment facts.
    pub manifest: TaskManifest,
    /// The agent-side inputs.
    pub inputs: AgentTaskInputs,
    /// The verifier-only assets.
    pub private: PrivateTaskAssets,
    /// Agent image. An authored Separate verifier retains its own binding.
    pub image: crate::execution::task::image::TaskImage,
    /// Independent verifier environment when Harbor selects separate mode.
    pub verifier: Option<BoundVerifierEnvironment>,
    /// An unauthored workdir must be observed from the exact task image —
    /// either bound before planning ([`crate::execution::task::image::workdir::resolve`]) or,
    /// when [`Self::has_deferred_image_workdir`] holds, observed from the
    /// provisioned image at trial time
    /// ([`crate::execution::task::image::workdir::resolve_deferred`]).
    pub image_workdir_pending: bool,
    /// Additional immutable control ceilings of an Open Lab overlay task.
    pub openlab_controls: Option<super::openlab::OpenlabControls>,
    // The Open Lab descriptor's exact repository@digest agent-image identity.
    // Separate from local/Git overrides because it permits prebuilt resolution
    // and rejects unproven Docker ledger substitutions. Runtime-only.
    openlab_image_pin: Option<String>,
    /// Root-environment requests the task authored, carried so the run output
    /// can label them. Storage and startup stay recorded-only; the build
    /// timeout is additionally enforced as the image build/prebuilt deadline
    /// ([`crate::execution::task::image::build_task_image`]), not as Harbor's whole-start
    /// umbrella.
    pub advisory_environment: HarborAdvisoryEnvironment,
    // The complete immutable import stays host-private, never in child inputs.
    source: Arc<OriginalHarborTask>,
    step_ordinal: usize,
    prepared_program: Option<Arc<PreparedHarborProgram>>,
    force_build: bool,
    // The shortcut `--offline` posture: image acquisition for this task is
    // daemon-local only, and a miss fails with an offline-labeled refusal
    // instead of a network attempt. Runtime-only; never serialized.
    offline_images: bool,
    // The emulation the daemon runs a lazily built task image under, observed
    // at suite start and bound so the plan's per-task environment disclosure
    // records it (the eager pool's ledger row carries it for prepared images);
    // `None` until observed, and a native relation records nothing. Provision
    // re-observes the exact provisioned image independently. Runtime-only;
    // never serialized.
    plan_image_emulation: Option<crate::execution::task::image::ImageEmulation>,
    // The binding-time workdir override, retained so successor steps of an
    // authored program select the same workdir as step zero.
    workdir_override: Option<String>,
    // The selected step's authored `steps/<name>/workdir/` overlay inside the
    // private materialization, uploaded into the environment workdir before
    // the step's agent phase (pinned Harbor `_upload_step_workdir`).
    step_workdir: Option<PrivateTaskDir>,
    // Derived once from the admitted snapshot, never from the mutable host tree.
    has_environment_dockerfile: bool,
    needs_prebuilt_environment_install: bool,
    phase_timeouts: Option<ResolvedPhaseTimeouts>,
    has_prepared_environment: bool,
    agent_environment_bindings: BTreeMap<String, crate::model::wire::plan::EnvBinding>,
    verifier_environment_bindings: BTreeMap<String, crate::model::wire::plan::EnvBinding>,
    agent_environment_values: BTreeMap<EnvName, SecretValue>,
    verifier_environment_values: BTreeMap<EnvName, SecretValue>,
    agent_readiness_values: BTreeMap<EnvName, SecretValue>,
    verifier_readiness_values: BTreeMap<EnvName, SecretValue>,
    output_redactions: [Vec<SecretValue>; 2],
    topology: Option<TaskTopologyRequest>,
    compose_project: Option<ComposeProjectPlan>,
    agent_readiness: Option<crate::model::wire::plan::EnvironmentPlan>,
    verifier_readiness: Option<crate::model::wire::plan::EnvironmentPlan>,
}

impl std::fmt::Debug for BoundHarborTask {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BoundHarborTask")
            .field("manifest", &self.manifest)
            .finish_non_exhaustive()
    }
}

impl BoundHarborTask {
    /// The original ingress preparations, never rebound from an import at execution.
    pub fn prepared_program(&self) -> Option<&PreparedHarborProgram> {
        self.prepared_program.as_deref()
    }

    /// Expand an unsealed first binding before preparation or image effects.
    /// Only run-wide source selection is inherited; selected phase facts are rebound
    /// from the same original plan, not copied from the first verifier.
    pub fn into_program_bindings(self) -> Result<Vec<Self>, HarborTaskBindError> {
        if self.prepared_program.is_some() || self.step_ordinal != 0 {
            return Err(HarborTaskBindError::Unsupported {
                name: self.manifest.name.clone(),
                reason: "program preparation requires an unsealed first binding".into(),
            });
        }
        let Some(imported) = self.imported() else {
            return Ok(vec![self]);
        };
        let count = imported.package.execution_plan().steps().len();
        let identity = TaskSourceIdentity::from_manifest(&self.manifest);
        let overlays = self
            .topology
            .as_ref()
            .map_or_else(Vec::new, |request| request.topology.extra_overlays.clone());
        let mut bindings = Vec::with_capacity(count);
        for ordinal in 1..count {
            let mut next = self.source.bind_step(
                identity.clone(),
                ordinal,
                self.workdir_override.as_deref(),
            )?;
            next.configure_compose_options(self.force_build, overlays.clone())?;
            next.set_image_override(self.inputs.image_override.clone());
            next.openlab_image_pin = self.openlab_image_pin.clone();
            next.set_offline_images(self.offline_images);
            next.inputs.endpoint = self.inputs.endpoint.clone();
            bindings.push(next);
        }
        bindings.insert(0, self);
        Ok(bindings)
    }

    /// Retain the actual preparations after checking complete original-plan coverage.
    /// No environment lookup, image selection or source materialization occurs here.
    pub fn from_prepared_bindings(mut bindings: Vec<Self>) -> Result<Self, HarborTaskBindError> {
        let Some(first) = bindings.first() else {
            return Err(HarborTaskBindError::UnknownMember(0));
        };
        let name = first.manifest.name.clone();
        let failure = || HarborTaskBindError::Unsupported {
            name: name.clone(),
            reason: "prepared program does not match the original source/member/ordinal chain"
                .into(),
        };
        let expected = first.imported().map_or(1, |imported| {
            imported.package.execution_plan().steps().len()
        });
        let member = TaskSourceIdentity::from_manifest(&first.manifest);
        if expected != bindings.len()
            || first.step_ordinal != 0
            || first
                .imported()
                .is_some_and(|imported| !member.matches_imported(imported))
            || bindings.iter().enumerate().any(|(ordinal, binding)| {
                binding.prepared_program.is_some()
                    || (expected > 1 && !binding.has_prepared_environment)
                    || binding.step_ordinal != ordinal
                    || !Arc::ptr_eq(&first.source, &binding.source)
                    || !member.matches_manifest(&binding.manifest)
            })
        {
            return Err(failure());
        }
        if expected == 1 {
            return bindings.pop().ok_or_else(failure);
        }
        let mut task = first.clone();
        task.prepared_program = Some(Arc::new(PreparedHarborProgram { bindings }));
        Ok(task)
    }

    /// Borrows the original immutable import; synthetic test tasks have none.
    pub fn imported(&self) -> Option<&ImportedTask> {
        self.source.imported.as_ref()
    }

    /// The selected step's ordinal in the original plan (distinct from the
    /// dataset-member ordinal in the manifest).
    pub fn step_ordinal(&self) -> usize {
        self.step_ordinal
    }

    /// The selected step's authored `steps/<name>/workdir/` overlay, when the
    /// original plan declares one. Present only for explicit-step programs.
    pub fn step_workdir(&self) -> Option<&Path> {
        self.step_workdir
            .as_ref()
            .map(|directory| directory.0.as_path())
    }

    /// Retains this original source/member/ordinal without materializing or opening inputs.
    pub fn original_step(&self) -> OriginalHarborStep {
        OriginalHarborStep {
            source: self.source.clone(),
            step_ordinal: self.step_ordinal,
            member: TaskSourceIdentity::from_manifest(&self.manifest),
        }
    }

    /// Resolve explicit Harbor phase scaling before image preparation or task effects.
    pub fn bind_timeout_multipliers(
        &mut self,
        multipliers: Option<crate::capture::run_config::TimeoutMultipliers>,
    ) -> Result<(), HarborTaskBindError> {
        let Some(multipliers) = multipliers else {
            return Ok(());
        };
        let failure = |error: crate::capture::run_config::EvalRunConfigError| {
            HarborTaskBindError::Unsupported {
                name: self.manifest.name.clone(),
                reason: error.to_string(),
            }
        };
        multipliers.validate().map_err(failure)?;
        let resolve = |base, phase: Option<f64>| {
            crate::execution::task::timing::phase_timeout_override(base, phase, multipliers)
                .map_err(failure)
        };
        let authored_build = crate::execution::task::timing::authored_build_timeout(
            self.compose_project
                .as_ref()
                .map(|project| project.build_timeout),
            self.advisory_environment.build_timeout,
        );
        let resolved = ResolvedPhaseTimeouts {
            verifier: crate::execution::task::timing::verifier_timeout_override(
                self.manifest.verifier_timeout,
                Some(multipliers),
            )
            .map_err(failure)?,
            agent_setup: resolve(Duration::from_secs(360), multipliers.agent_setup)?,
            environment_build: crate::execution::task::timing::environment_build_timeout_override(
                Some(authored_build),
                Some(multipliers),
            )
            .map_err(failure)?,
        };
        if let Some(base) = self.manifest.agent_timeout {
            resolve(base, multipliers.agent)?;
        }
        if let Some(topology) = &mut self.topology {
            topology.topology.project.build_timeout =
                resolved.environment_build.unwrap_or(authored_build);
        }
        self.phase_timeouts = Some(resolved);
        Ok(())
    }

    /// Effective verifier budget, keeping the task-authored provenance unchanged.
    pub fn verifier_timeout(&self) -> Option<Duration> {
        self.phase_timeouts
            .as_ref()
            .and_then(|timeouts| timeouts.verifier)
            .or(self.manifest.verifier_timeout)
    }

    /// Explicitly scaled installed-provider setup budget.
    pub fn provider_setup_timeout(&self) -> Option<Duration> {
        self.phase_timeouts
            .as_ref()
            .and_then(|timeouts| timeouts.agent_setup)
    }

    /// Explicitly scaled environment build deadline consumed by the image owner.
    pub fn environment_build_timeout(&self) -> Option<Duration> {
        self.phase_timeouts
            .as_ref()
            .and_then(|timeouts| timeouts.environment_build)
    }

    /// Resolve authored task variables at execution preparation, never publication.
    /// Explicit env-file values override the caller's admitted host environment;
    /// model credential providers are deliberately not an input to this method.
    pub fn resolve_task_environment(
        &mut self,
        config: &crate::capture::run_config::EvalRunConfig,
        mut lookup: impl FnMut(&str) -> Option<String>,
    ) -> Result<(), HarborTaskBindError> {
        self.resolve_environment_overrides(&config.agent.env, &config.verifier.env, |name| {
            config
                .task_environment
                .get(name)
                .map(|value| value.exposed().to_owned())
                .or_else(|| lookup(name))
        })
    }

    /// Resolve phase overrides for model-free Oracle execution with the same rules.
    pub fn resolve_environment_overrides(
        &mut self,
        agent: &BTreeMap<String, String>,
        verifier: &BTreeMap<String, String>,
        lookup: impl FnMut(&str) -> Option<String>,
    ) -> Result<(), HarborTaskBindError> {
        let resolved = crate::execution::task::environment::resolve_bindings(
            crate::execution::task::environment::EnvironmentBindingViews {
                step_ordinal: self.step_ordinal,
                package_identity: self
                    .imported()
                    .map(|imported| imported.package.identity_digest()),
                agent: &self.agent_environment_bindings,
                verifier: &self.verifier_environment_bindings,
                agent_readiness: self.agent_readiness.as_ref().map(|plan| plan.env()),
                verifier_readiness: self.verifier_readiness.as_ref().map(|plan| plan.env()),
            },
            agent,
            verifier,
            lookup,
        )
        .map_err(|error| HarborTaskBindError::Unsupported {
            name: self.manifest.name.clone(),
            reason: error.to_string(),
        })?;
        self.install_task_environment(resolved)
    }

    /// Installs one retained resolution for this immutable package without reading inputs again.
    pub fn install_task_environment(
        &mut self,
        resolved: crate::execution::task::environment::ResolvedTaskEnvironment,
    ) -> Result<(), HarborTaskBindError> {
        let resolved = resolved
            .into_parts(
                self.step_ordinal,
                self.imported()
                    .map(|imported| imported.package.identity_digest()),
            )
            .map_err(|error| HarborTaskBindError::Unsupported {
                name: self.manifest.name.clone(),
                reason: error.to_string(),
            })?;
        self.agent_environment_values = resolved.agent_environment_values;
        self.verifier_environment_values = resolved.verifier_environment_values;
        self.agent_readiness_values = resolved.agent_readiness_values;
        self.verifier_readiness_values = resolved.verifier_readiness_values;
        self.output_redactions = resolved.output_redactions;
        self.has_prepared_environment = true;
        Ok(())
    }

    /// Private values requiring diagnostic protection in the selected phase.
    /// Verifier retains Agent provenance, never the reverse; same-name values
    /// remain distinct entries rather than a map overwrite.
    pub fn output_redactions(&self, is_verifier: bool) -> &[SecretValue] {
        &self.output_redactions[usize::from(is_verifier)]
    }

    /// Private agent-phase values, including resolved run-level overrides.
    pub fn agent_environment_values(&self) -> &BTreeMap<EnvName, SecretValue> {
        &self.agent_environment_values
    }

    /// Private verifier-phase values, independent of the agent's environment.
    pub fn verifier_environment_values(&self) -> &BTreeMap<EnvName, SecretValue> {
        &self.verifier_environment_values
    }

    /// Private environment baseline used by readiness, excluding phase overrides.
    pub fn readiness_environment_values(
        &self,
        is_verifier: bool,
    ) -> &BTreeMap<EnvName, SecretValue> {
        if is_verifier {
            &self.verifier_readiness_values
        } else {
            &self.agent_readiness_values
        }
    }

    /// Exact Open Lab descriptor-pinned agent image, independent of Harbor inputs.
    pub fn openlab_image_pin(&self) -> Option<&str> {
        self.openlab_image_pin.as_deref()
    }

    /// Binds the validated Open Lab descriptor image for later acquisition.
    pub fn set_openlab_image_pin(&mut self, image: String) {
        self.openlab_image_pin = Some(image);
    }

    /// Authored prebuilt source unless force-build selects a retained Dockerfile.
    /// Without that file Harbor keeps the prebuilt source even under force-build.
    pub fn authored_prebuilt_image(&self) -> Option<&str> {
        self.agent_readiness.as_ref().and_then(|environment| {
            crate::execution::task::selection::select_package_image(
                environment.image_source(),
                self.force_build,
                self.has_environment_dockerfile,
            )
            .reference()
        })
    }

    /// Captured loose environment contents for an actual root-image instance.
    /// Independent verifier definitions must select their own private material.
    pub fn root_prebuilt_environment_install(&self, image: &str) -> Option<TaskSourceInstall> {
        (self.needs_prebuilt_environment_install && self.topology.is_none()).then(|| {
            TaskSourceInstall::new(image.to_owned(), self.source.environment_archive.clone())
        })
    }

    /// Complete retained runtime topology; no mutable host paths or verifier assets.
    pub fn topology(&self) -> Option<&TaskTopologyRequest> {
        self.topology.as_ref()
    }

    /// Whether an unauthored workdir defers to trial-time observation of the
    /// exact provisioned image (Harbor's container-start rule observes `pwd`
    /// in the started environment, falling back to `/`) instead of forcing
    /// image preparation before
    /// planning. A Compose topology cannot defer: its images build inside the
    /// admitted task open, so its default must still be resolved before
    /// planning.
    pub fn has_deferred_image_workdir(&self) -> bool {
        self.image_workdir_pending && self.topology.is_none()
    }

    /// Bind already captured ordered overlays and Harbor's build-source decision.
    /// This never reads run-config paths, including in detached replay.
    pub fn configure_compose(
        &mut self,
        sandbox: &crate::execution::task::run_config::SandboxConfig,
        overlays: Vec<ComposeOverlay>,
    ) -> Result<(), HarborTaskBindError> {
        let unsupported = |reason: &str| HarborTaskBindError::Unsupported {
            name: self.manifest.name.clone(),
            reason: reason.to_owned(),
        };
        if sandbox.extra_docker_compose.len() != overlays.len() {
            return Err(unsupported(
                "captured Compose overlays do not match authored ordering",
            ));
        }
        self.configure_compose_options(sandbox.force_build, overlays)
    }

    fn configure_compose_options(
        &mut self,
        force_build: bool,
        overlays: Vec<ComposeOverlay>,
    ) -> Result<(), HarborTaskBindError> {
        let unsupported = |reason: &str| HarborTaskBindError::Unsupported {
            name: self.manifest.name.clone(),
            reason: reason.to_owned(),
        };
        if !overlays.is_empty()
            && self
                .imported()
                .as_ref()
                .is_some_and(|imported| imported.package.native_graph().is_some())
        {
            return Err(unsupported(
                "terminal task bindings do not support Compose overlays",
            ));
        }
        self.force_build = force_build;
        if let Some(environment) = self.agent_readiness.as_ref() {
            self.inputs.environment_context =
                crate::execution::task::selection::select_package_image(
                    environment.image_source(),
                    force_build,
                    self.has_environment_dockerfile,
                )
                .context_path()
                .map(|path| self.source.materialized.root().join(path));
        }
        if self.compose_project.is_none() && overlays.is_empty() {
            self.topology = None;
            return Ok(());
        }
        let mut project = self
            .compose_project
            .clone()
            .unwrap_or_else(|| ComposeProjectPlan {
                definition_path: "environment/docker-compose.yaml".into(),
                services: std::collections::BTreeSet::from([ComposeServiceName::main()]),
                build_timeout: self
                    .advisory_environment
                    .build_timeout
                    .unwrap_or(Duration::from_secs(600)),
                startup_timeout: self.advisory_environment.startup_timeout,
            });
        if let Some(timeout) = self.environment_build_timeout() {
            project.build_timeout = timeout;
        }
        for overlay in &overlays {
            project
                .include_overlay_services(&overlay.bytes)
                .map_err(|_| unsupported("captured Compose overlay has invalid structure"))?;
        }
        let main_source = self
            .authored_prebuilt_image()
            .map(|image| ComposeMainSource::PrebuiltAuthored(image.to_owned()))
            .unwrap_or(ComposeMainSource::Build);
        let storage_mb = self.advisory_environment.storage_mb;
        let topology = HarborComposeTopology {
            project,
            compose_file: self.source.compose_document.as_deref().map(<[u8]>::to_vec),
            extra_overlays: overlays,
            main_source,
            storage_mb,
            environment_archive_digest: ArtifactDigest::from_bytes(
                &self.source.environment_archive,
            ),
            writable_mount_targets: Vec::new(),
            network: match self.manifest.agent_network {
                PhaseNetwork::Public => ComposeNetworkPolicy::Public,
                PhaseNetwork::NoNetwork => ComposeNetworkPolicy::NoNetwork,
            },
        };
        topology
            .validate()
            .map_err(|_| unsupported("captured Compose topology is invalid"))?;
        self.topology = Some(TaskTopologyRequest {
            topology,
            environment_archive: self.source.environment_archive.clone(),
        });
        Ok(())
    }

    /// Baseline readiness context before agent-phase user/environment overlays.
    pub fn agent_readiness(&self) -> Option<&crate::model::wire::plan::EnvironmentPlan> {
        self.agent_readiness.as_ref()
    }

    /// Baseline readiness for a fresh verifier, not an in-place rerun.
    pub fn verifier_readiness(&self) -> Option<&crate::model::wire::plan::EnvironmentPlan> {
        self.verifier_readiness.as_ref()
    }

    /// Authored mode is represented by the resolved Separate environment, even for root fallback.
    pub fn verifier_mode(&self) -> crate::model::wire::verifier::VerifierMode {
        if self.verifier.is_some() {
            crate::model::wire::verifier::VerifierMode::Separate
        } else {
            crate::model::wire::verifier::VerifierMode::Shared
        }
    }

    /// Actual retained materialization boundary for contained image build inputs.
    pub(crate) fn image_preparation_source_root(&self) -> &Path {
        self.source.materialized.root()
    }

    /// Whether the resolved verifier definition uses Compose, without exposing private inputs.
    pub fn verifier_uses_compose(&self) -> bool {
        self.verifier_compose_project().is_some()
    }

    /// Selected verifier project, never the agent's extra overlays or force-build policy.
    pub(crate) fn verifier_compose_project(&self) -> Option<ComposeProjectPlan> {
        let verifier = self.verifier.as_ref()?;
        let mut project = match verifier.definition.as_ref() {
            Some(definition) => definition.compose(),
            None => self.compose_project.as_ref(),
        }?
        .clone();
        if let Some(timeout) = self.environment_build_timeout() {
            project.build_timeout = timeout;
        }
        Some(project)
    }

    /// Actual selected retained directory, including prebuilt Compose definitions.
    pub(crate) fn verifier_compose_context(&self) -> Option<PathBuf> {
        let verifier = self.verifier.as_ref()?;
        Some(
            self.source.materialized.root().join(
                verifier
                    .definition
                    .as_ref()
                    .map_or("environment", |definition| definition.source_root()),
            ),
        )
    }

    /// Captured original verifier Compose bytes for build-only preparation.
    pub(crate) fn verifier_compose_document(&self) -> Option<&[u8]> {
        self.verifier.as_ref()?.compose_document.as_deref()
    }

    /// Independent fresh-verifier topology from its selected immutable source.
    /// Dedicated tests contexts remain bundled build inputs, never loose startup uploads.
    pub fn verifier_topology(
        &self,
        _: &VerifyStage,
    ) -> Result<Option<TaskTopologyRequest>, EvalExecutionError> {
        let Some(project) = self.verifier_compose_project() else {
            return Ok(None);
        };
        let verifier = self
            .verifier
            .as_ref()
            .ok_or(EvalExecutionError::InvalidRecipe(
                "verifier Compose environment is missing",
            ))?;
        let topology = HarborComposeTopology {
            project,
            compose_file: verifier.compose_document.as_deref().map(<[u8]>::to_vec),
            extra_overlays: Vec::new(),
            main_source: match verifier.registry_image.as_ref() {
                Some(image) => ComposeMainSource::PrebuiltPrepared(image.identity.clone()),
                None => verifier
                    .source
                    .reference()
                    .map(|image| ComposeMainSource::PrebuiltAuthored(image.to_owned()))
                    .unwrap_or(ComposeMainSource::Build),
            },
            storage_mb: verifier.storage_mb,
            environment_archive_digest: ArtifactDigest::from_bytes(&verifier.archive),
            writable_mount_targets: Vec::new(),
            network: match self.manifest.verifier_network {
                PhaseNetwork::Public => ComposeNetworkPolicy::Public,
                PhaseNetwork::NoNetwork => ComposeNetworkPolicy::NoNetwork,
            },
        };
        topology.validate().map_err(|_| {
            EvalExecutionError::InvalidRecipe("captured verifier Compose topology is invalid")
        })?;
        Ok(Some(TaskTopologyRequest {
            topology,
            environment_archive: verifier.archive.clone(),
        }))
    }

    /// The already prepared immutable verifier reference; never resolves an authored selector.
    pub fn verifier_image_reference(&self) -> Option<String> {
        self.verifier.as_ref().and_then(|verifier| {
            verifier
                .image
                .as_ref()
                .map(|image| image.image_id.clone())
                .or_else(|| {
                    verifier
                        .registry_image
                        .as_ref()
                        .map(|image| image.identity.image_reference())
                })
        })
    }

    /// Marks a command-only external agent; it receives no model endpoint.
    pub fn bind_command_only(&mut self) {
        self.inputs.endpoint = AgentEndpoint::CommandOnly;
    }

    /// Overrides the image after the caller validated the sandbox configuration.
    pub fn set_image_override(&mut self, image: Option<String>) {
        self.inputs.image_override = image;
    }

    /// Sets the shortcut `--offline` posture: this task's image acquisition
    /// (per-trial build/pull and separate-verifier preparation) uses only
    /// daemon-local images, and a miss is an offline-labeled refusal, never a
    /// network attempt.
    pub fn set_offline_images(&mut self, offline: bool) {
        self.offline_images = offline;
    }

    /// Bind the emulation label observed for a lazily built task image at
    /// suite start (the plan's per-task environment disclosure reads it, as it
    /// reads a prepared image's ledger row); `None` records a native relation
    /// or no observation. Runtime-only; never serialized.
    pub fn set_plan_image_emulation(
        &mut self,
        emulation: Option<crate::execution::task::image::ImageEmulation>,
    ) {
        self.plan_image_emulation = emulation;
    }

    /// The suite-start emulation label bound for a lazily built image, when
    /// observed.
    pub fn plan_image_emulation(&self) -> Option<&crate::execution::task::image::ImageEmulation> {
        self.plan_image_emulation.as_ref()
    }

    /// Whether offline image acquisition is in force for this task.
    pub fn offline_images(&self) -> bool {
        self.offline_images
    }

    /// Binds a keyless model endpoint for an external agent: its container
    /// receives only `OPENAI_BASE_URL`. `admission` must be this member's
    /// own ([`crate::execution::task::binding::admit_task`] over the imported
    /// task this one was bound from): its declared environment and agent
    /// networks are public and it authors neither `OPENAI_BASE_URL` nor
    /// `OPENAI_API_KEY`, so the bound URL collides with nothing. The agent
    /// container runs the authored agent-phase network, which the admission
    /// proved public; a non-public one is refused here too.
    pub fn bind_keyless_endpoint(
        &mut self,
        admission: crate::execution::task::binding::KeylessAdmission,
        endpoint: &crate::model::wire::package::KeylessExternalDriverEndpoint,
    ) -> Result<(), HarborTaskBindError> {
        if admission.source_digest() != &self.manifest.source_digest {
            return Err(HarborTaskBindError::Unsupported {
                name: self.manifest.name.clone(),
                reason: "the keyless admission was granted to a different task".to_owned(),
            });
        }
        if self.manifest.agent_network != PhaseNetwork::Public {
            return Err(HarborTaskBindError::Unsupported {
                name: self.manifest.name.clone(),
                reason: "a keyless model endpoint needs the task's public agent network".to_owned(),
            });
        }
        self.inputs.endpoint = AgentEndpoint::KeylessUrl {
            base_url: endpoint.base_url().to_owned(),
        };
        Ok(())
    }

    /// Binds the member at `ordinal` of a re-acquired, verified lock.
    ///
    /// `imported` is the member's task as `HarborDatasetLockV1::reacquire`
    /// returned it (in lock order), so its digests already equal the lock's.
    pub fn bind(
        imported: &ImportedTask,
        lock: &HarborDatasetLockV1,
        selection: &HarborDatasetSelection,
        ordinal: u32,
    ) -> Result<Self, HarborTaskBindError> {
        Self::bind_imported(
            imported,
            TaskSourceIdentity::from_v1(lock, selection, ordinal)?,
        )
    }

    /// Binds one acquired V2 member; unacquired metadata is never executable.
    pub fn bind_v2(
        imported: &ImportedTask,
        lock: &crate::model::wire::dataset::DatasetLockV2,
        ordinal: u32,
    ) -> Result<Self, HarborTaskBindError> {
        Self::bind_imported(imported, TaskSourceIdentity::from_v2(lock, ordinal)?)
    }

    pub(crate) fn bind_imported(
        imported: &ImportedTask,
        identity: TaskSourceIdentity,
    ) -> Result<Self, HarborTaskBindError> {
        Self::bind_inner(imported, identity, None)
    }

    /// Binds one ordinary local or Git package to the same private-asset lifecycle.
    /// Authored working directories apply to native and external commands alike.
    pub fn bind_package(
        imported: &ImportedTask,
        name: &str,
        workdir_override: Option<&str>,
    ) -> Result<Self, HarborTaskBindError> {
        if !crate::model::wire::task::identity::is_safe_task_name(name) {
            return Err(HarborTaskBindError::Unsupported {
                name: name.to_owned(),
                reason: "task name must be one safe run-directory segment".to_owned(),
            });
        }
        Self::bind_inner(
            imported,
            TaskSourceIdentity::from_package(imported, name),
            workdir_override,
        )
    }

    /// Binds one ordinary local or Git package for the authored-step program
    /// lifecycle: an explicit `[[steps]]` plan binds its first step and admits
    /// successor binding through `Self::bind_program_step`. Single-step
    /// packages bind exactly as [`Self::bind_package`].
    pub fn bind_package_program(
        imported: &ImportedTask,
        name: &str,
        workdir_override: Option<&str>,
    ) -> Result<Self, HarborTaskBindError> {
        if !crate::model::wire::task::identity::is_safe_task_name(name) {
            return Err(HarborTaskBindError::Unsupported {
                name: name.to_owned(),
                reason: "task name must be one safe run-directory segment".to_owned(),
            });
        }
        let identity = TaskSourceIdentity::from_package(imported, name);
        let package = &imported.package;
        if !package.is_standard_directory() || package.native_graph().is_some() {
            return Err(HarborTaskBindError::Unsupported {
                name: name.to_owned(),
                reason: "only an ordinary standard task directory runs under a native agent".into(),
            });
        }
        admit_authored_program(imported, name)?;
        Self::bind_program_materialized(imported, identity, workdir_override)
    }

    /// Materializes a validated terminal package for image preparation and reference eligibility.
    /// This grants no model endpoint, Driver preparation, provider capability or launch authority.
    pub fn bind_terminal_preparation(
        imported: &ImportedTask,
        identity: TaskSourceIdentity,
        workdir_override: Option<&str>,
    ) -> Result<Self, HarborTaskBindError> {
        let name = identity.name.clone();
        let unsupported = |reason: String| HarborTaskBindError::Unsupported {
            name: name.to_owned(),
            reason,
        };
        crate::execution::task::binding::validate_terminal_package_shape(imported)
            .map_err(|error| unsupported(error.to_string()))?;
        if !identity.matches_imported(imported) {
            return Err(unsupported(
                "terminal member identity differs from original imported task".into(),
            ));
        }
        let mut bound = Self::bind_materialized(imported, identity, workdir_override)?;
        bound.bind_command_only();
        Ok(bound)
    }

    /// Materializes an admitted terminal task without releasing its prepared Driver.
    /// Execution still requires the distinct lifecycle terminal request, never native fallback.
    pub fn bind_terminal_package(
        trial: &crate::execution::contracts::resolved_trial::ResolvedTrial,
        prepared: &crate::execution::contracts::external_driver::PreparedExternalDriverCapability,
        factory: &crate::execution::task_runtime::EvalTaskFactory,
        identity: TaskSourceIdentity,
        workdir_override: Option<&str>,
    ) -> Result<Self, HarborTaskBindError> {
        let imported = trial.imported();
        let name = identity.name.clone();
        let unsupported = |reason: String| HarborTaskBindError::Unsupported {
            name: name.to_owned(),
            reason,
        };
        let admission =
            crate::execution::task::binding::admit_terminal_task(trial, prepared, factory)
                .map_err(|error| unsupported(error.to_string()))?;
        let endpoint = prepared
            .keyless_endpoint()
            .ok_or_else(|| unsupported("missing terminal endpoint".into()))?;
        let adapter = imported
            .package
            .native_graph()
            .and_then(|plan| plan.driver_adapter())
            .ok_or_else(|| unsupported("missing terminal Driver adapter".into()))?;
        let mut bound = Self::bind_terminal_preparation(imported, identity, workdir_override)?;
        bound.inputs.installed_command = adapter.container_argv();
        bound.bind_keyless_endpoint(admission, endpoint)?;
        bound.validate_terminal_binding(trial, prepared, factory)?;
        Ok(bound)
    }

    /// Rechecks original identity and effective task inputs before terminal execution.
    /// The trial owner separately checks its selected provider replacement layer.
    pub fn validate_terminal_binding(
        &self,
        trial: &crate::execution::contracts::resolved_trial::ResolvedTrial,
        prepared: &crate::execution::contracts::external_driver::PreparedExternalDriverCapability,
        factory: &crate::execution::task_runtime::EvalTaskFactory,
    ) -> Result<(), HarborTaskBindError> {
        let imported = trial.imported();
        let unsupported = |reason: String| HarborTaskBindError::Unsupported {
            name: self.manifest.name.clone(),
            reason,
        };
        let admission =
            crate::execution::task::binding::admit_terminal_task(trial, prepared, factory)
                .map_err(|error| unsupported(error.to_string()))?;
        let endpoint = prepared
            .keyless_endpoint()
            .ok_or_else(|| unsupported("missing terminal endpoint".into()))?;
        let adapter = imported
            .package
            .native_graph()
            .and_then(|plan| plan.driver_adapter())
            .ok_or_else(|| unsupported("missing terminal Driver adapter".into()))?;
        if self.imported() != Some(imported)
            || &self.manifest.source_digest != admission.source_digest()
            || self.manifest.normalized_package_digest != imported.report.normalized_digest
            || self.inputs.installed_command() != adapter.container_argv().as_slice()
            || !matches!(self.inputs.endpoint(), AgentEndpoint::KeylessUrl { base_url } if base_url.as_str() == endpoint.base_url())
        {
            return Err(unsupported(
                "terminal binding differs from its exact prepared task".into(),
            ));
        }
        if self.manifest.agent_network != PhaseNetwork::Public
            || self.verifier_mode() != crate::model::wire::verifier::VerifierMode::Separate
            || self.topology().is_some()
            || self.verifier_uses_compose()
            || self.inputs.provider_setup().is_some()
        {
            return Err(unsupported(
                "terminal binding has an unsupported effective execution profile".into(),
            ));
        }
        if self
            .manifest
            .environment
            .keys()
            .chain(self.agent_environment_values().keys())
            .chain(self.readiness_environment_values(false).keys())
            .any(|name| crate::execution::task::binding::is_keyless_model_environment(name))
        {
            return Err(unsupported(
                "keyless terminal binding conflicts with the effective task environment".into(),
            ));
        }
        Ok(())
    }

    fn bind_inner(
        imported: &ImportedTask,
        identity: TaskSourceIdentity,
        workdir_override: Option<&str>,
    ) -> Result<Self, HarborTaskBindError> {
        let name = identity.name.clone();
        let unsupported = |reason: &str| HarborTaskBindError::Unsupported {
            name: name.clone(),
            reason: reason.to_owned(),
        };
        let package = &imported.package;
        if !package.is_standard_directory() || package.native_graph().is_some() {
            return Err(unsupported(
                "only an ordinary standard task directory runs under a native agent",
            ));
        }
        Self::bind_materialized(imported, identity, workdir_override)
    }

    fn bind_materialized(
        imported: &ImportedTask,
        identity: TaskSourceIdentity,
        workdir_override: Option<&str>,
    ) -> Result<Self, HarborTaskBindError> {
        let plan = imported.package.execution_plan();
        if plan.is_multi_step() || plan.steps().len() != 1 {
            return Err(HarborTaskBindError::Unsupported {
                name: identity.name.clone(),
                reason: "multi-step tasks run through the authored-program binding".into(),
            });
        }
        Self::bind_program_materialized(imported, identity, workdir_override)
    }

    fn bind_program_materialized(
        imported: &ImportedTask,
        identity: TaskSourceIdentity,
        workdir_override: Option<&str>,
    ) -> Result<Self, HarborTaskBindError> {
        let source = OriginalHarborTask::materialize(imported.clone())?;
        Self::bind_selected_materialized(source, identity, 0, workdir_override)
    }

    fn bind_selected_materialized(
        source: Arc<OriginalHarborTask>,
        identity: TaskSourceIdentity,
        step_ordinal: usize,
        workdir_override: Option<&str>,
    ) -> Result<Self, HarborTaskBindError> {
        let name = identity.name.clone();
        let unsupported = |reason: &str| HarborTaskBindError::Unsupported {
            name: name.clone(),
            reason: reason.to_owned(),
        };
        let imported = source
            .imported
            .as_ref()
            .ok_or_else(|| unsupported("synthetic task has no original step plan"))?;
        if !identity.matches_imported(imported) {
            return Err(unsupported(
                "member identity differs from original imported task",
            ));
        }
        let package = &imported.package;
        let plan = package.execution_plan();
        let step = plan
            .steps()
            .get(step_ordinal)
            .ok_or_else(|| unsupported("step ordinal is outside the original plan"))?;
        let (agent_network, verifier_network) =
            selected_phase_networks(plan, step).map_err(unsupported)?;
        let environment = plan.environment();
        let selected_workdir = crate::execution::task::selection::select_workdir(
            workdir_override,
            environment.workdir(),
        );
        let image_workdir_pending = selected_workdir.is_image_default();
        let workdir = selected_workdir.value().unwrap_or("");
        let (agent_environment_bindings, verifier_environment_bindings) =
            crate::execution::task::environment::authored_environment_bindings(
                plan.environment(),
                step,
            );
        let verifier = step.verifier();

        // Only authored literals belong in the manifest. Host references remain
        // unresolved during publication and their resolved bytes stay private.
        let literals = |bindings: &BTreeMap<String, crate::model::wire::plan::EnvBinding>| {
            bindings
                .iter()
                .filter_map(|(name, binding)| {
                    binding
                        .literal()
                        .map(|value| (name.clone(), value.to_owned()))
                })
                .collect::<BTreeMap<_, _>>()
        };
        let public_environment = literals(&agent_environment_bindings);
        let verifier_environment = literals(&verifier_environment_bindings);
        if !step.collect_hooks().is_empty() {
            return Err(unsupported(
                "verifier.collect hooks are not executed by the canonical trial lifecycle yet",
            ));
        }
        let materialization = |reason: String| HarborTaskBindError::Materialization {
            name: name.to_owned(),
            reason,
        };
        let (source_root, environment_root) =
            standard_task_roots(package, source.materialized.root())
                .map_err(|error| materialization(error.to_string()))?;
        let prebuilt_image = environment.image_source.reference().map(str::to_owned);
        let environment_context = environment
            .image_source
            .context_path()
            .map(|path| source_root.join(path));
        let environment_upload = (prebuilt_image.is_some()
            && environment_root.is_dir()
            && !environment_root.join("Dockerfile").is_file()
            && !environment_root.join("docker-compose.yaml").is_file())
        .then_some(environment_root);
        let tests = source_root.join(step.verifier_test_root());
        if !tests.join("test.sh").is_file() && !verifier.environment().image_source.bundles_tests()
        {
            return Err(unsupported("the package has no tests/test.sh verifier"));
        }
        let private_root = if plan.is_multi_step() {
            source_root.join("steps").join(step.name())
        } else {
            source_root.to_path_buf()
        };
        let mut test_roots = Vec::new();
        for root in [source_root.join("tests"), private_root.join("tests")] {
            if root.is_dir()
                && !test_roots
                    .iter()
                    .any(|directory: &PrivateTaskDir| directory.0 == root)
            {
                test_roots.push(PrivateTaskDir(root));
            }
        }
        // Pinned Harbor uploads a present steps/<name>/workdir/ overlay before
        // the step's setup and agent phases (`_upload_step_workdir`); a
        // single-step task has no workdir overlay.
        let step_workdir = (plan.is_multi_step() && private_root.join("workdir").is_dir())
            .then(|| PrivateTaskDir(private_root.join("workdir")));
        let selected_solution = private_root.join("solution");
        let solution = if selected_solution.exists() {
            selected_solution
        } else {
            source_root.join("solution")
        };
        let solution = solution.is_dir().then_some(PrivateTaskDir(solution));
        let declared_artifacts =
            crate::execution::task::selection::effective_declared_artifacts(step.artifacts());
        let (agent_timeout, verifier_timeout) =
            (step.agent().timeout(), verifier.phase().timeout());
        let bound_verifier = if verifier.mode()
            == crate::model::wire::verifier::VerifierMode::Separate
        {
            let definition = verifier.definition().cloned();
            let metadata =
                crate::execution::task::selection::selected_verifier_metadata(package, verifier)
                    .map_err(|error| materialization(error.to_string()))?
                    .ok_or_else(|| materialization("missing Separate verifier metadata".into()))?;
            let source_digest = metadata.source_digest;
            let mut bound = BoundVerifierEnvironment::new(
                verifier.environment().image_source().clone(),
                source_digest,
                verifier
                    .environment()
                    .image_source()
                    .context_path()
                    .map(|path| source_root.join(path)),
                metadata.workdir,
                verifier.environment().resources(),
            );
            bound.archive = match &definition {
                Some(definition) => Arc::from(
                    package
                        .verifier_environment_archive(definition)
                        .map_err(|error| materialization(error.to_string()))?,
                ),
                None => source.environment_archive.clone(),
            };
            bound.compose_document = match &definition {
                Some(definition) => package
                    .verifier_compose_document(definition)
                    .map_err(|error| materialization(error.to_string()))?
                    .map(Arc::from),
                None => source.compose_document.clone(),
            };
            bound.needs_prebuilt_environment_install =
                definition.is_none() && package.needs_prebuilt_environment_install();
            bound.storage_mb = verifier.storage_mb();
            bound.definition = definition;
            Some(bound)
        } else {
            None
        };
        let mut task = Self {
            manifest: TaskManifest {
                name: name.clone(),
                ordinal: identity.ordinal,
                dataset_name: identity.dataset_name,
                lock_sha256: identity.lock_sha256,
                selection_sha256: identity.selection_sha256,
                harbor_sha256: identity.harbor_sha256,
                source_digest: identity.source_digest,
                normalized_package_digest: identity.normalized_package_digest,
                workdir: workdir.to_owned(),
                user: step.agent().user().map(str::to_owned),
                verifier_user: verifier.phase().user().map(str::to_owned),
                environment: public_environment,
                verifier_environment,
                resources: package.container_resources(),
                agent_network,
                verifier_network,
                agent_timeout,
                verifier_timeout,
            },
            inputs: AgentTaskInputs {
                instruction: step.instruction().to_owned(),
                environment_context,
                prebuilt_image,
                environment_upload,
                endpoint: AgentEndpoint::RequestPlane,
                declared_artifacts,
                image_override: None,
                installed_command: package.agent_command().to_vec(),
                mcp_servers: environment.mcp_servers().to_vec(),
                skills_dir: environment.skills_dir().map(str::to_owned),
                provider_environment: BTreeMap::new(),
                provider_setup: None,
                provider_secret_environment: BTreeMap::new(),
                provider_control_secrets: Vec::new(),
            },
            private: PrivateTaskAssets {
                tests: test_roots,
                solution,
            },
            image: crate::execution::task::image::TaskImage::Build,
            verifier: bound_verifier,
            image_workdir_pending,
            openlab_controls: None,
            openlab_image_pin: None,
            workdir_override: workdir_override.map(str::to_owned),
            step_workdir,
            source: source.clone(),
            step_ordinal,
            prepared_program: None,
            force_build: false,
            offline_images: false,
            plan_image_emulation: None,
            has_environment_dockerfile: package.has_environment_dockerfile(),
            needs_prebuilt_environment_install: package.needs_prebuilt_environment_install(),
            phase_timeouts: None,
            has_prepared_environment: false,
            agent_environment_bindings,
            verifier_environment_bindings,
            agent_environment_values: BTreeMap::new(),
            verifier_environment_values: BTreeMap::new(),
            agent_readiness_values: BTreeMap::new(),
            verifier_readiness_values: BTreeMap::new(),
            output_redactions: Default::default(),
            topology: None,
            compose_project: plan.compose().cloned(),
            agent_readiness: Some(environment.clone()),
            verifier_readiness: Some(verifier.environment().clone()),
            advisory_environment: package
                .provenance()
                .map_or_else(HarborAdvisoryEnvironment::default, |provenance| {
                    provenance.advisory_environment
                }),
        };
        task.configure_compose_options(false, Vec::new())?;
        Ok(task)
    }
}

/// Admits an authored-step program for the shared trial lifecycle:
/// single-step packages always pass; explicit-step programs refuse Compose
/// topologies and Separate-verifier intermediate steps, which remain
/// unqualified continuations.
fn admit_authored_program(imported: &ImportedTask, name: &str) -> Result<(), HarborTaskBindError> {
    let plan = imported.package.execution_plan();
    if !plan.is_multi_step() {
        return Ok(());
    }
    let unsupported = |reason: &str| HarborTaskBindError::Unsupported {
        name: name.to_owned(),
        reason: reason.to_owned(),
    };
    if plan.compose().is_some() {
        return Err(unsupported(
            "authored multi-step over a Compose topology is not admitted",
        ));
    }
    let steps = plan.steps();
    if let Some(step) = steps
        .iter()
        .find(|step| step.verifier().mode() != crate::model::wire::verifier::VerifierMode::Shared)
    {
        // Intermediate steps need live-state grading; a final Separate step
        // needs a pinned verifier image the program never prepares. Both are
        // refused before any step effect.
        return Err(unsupported(&format!(
            "step '{}' uses a Separate verifier; authored multi-step programs admit Shared verifiers only",
            step.name()
        )));
    }
    Ok(())
}

/// Why a plan's networks are refused: `eval run` supports the `public` and
/// `no-network` phase networks only, with no network change inside one
/// container. AIPerf has no mechanism that would enforce an allowlist or an
/// in-container phase transition, so neither is accepted.
const UNSUPPORTED_NETWORKS: &str = "eval run supports only the `public` and `no-network` phase \
                                    networks, with no network change inside one container; \
                                    `allowlist` networks and in-container phase network \
                                    transitions are not supported";

/// The task's authored agent- and verifier-phase networks. The resolved
/// phase policies already apply Harbor's inheritance: an omitted phase
/// network is its environment baseline's, whose default is `public`.
///
/// The plan must run on Harbor's public posture exactly as the flat route's
/// unmediated provider selection decides it for each step
/// ([`BenchmarkExecutionPlan::runs_step_on_harbor_public_posture`]), or have no
/// network in any phase. Either way no container changes network, so the
/// agent container runs its environment's network for the whole agent phase
/// and a fresh verifier container its verifier environment's.
pub fn authored_phase_networks(
    plan: &BenchmarkExecutionPlan,
) -> Result<(PhaseNetwork, PhaseNetwork), &'static str> {
    let step = plan.steps().first().ok_or(UNSUPPORTED_NETWORKS)?;
    selected_phase_networks(plan, step)
}

fn selected_phase_networks(
    plan: &BenchmarkExecutionPlan,
    step: &crate::model::wire::plan::BenchmarkStepPlan,
) -> Result<(PhaseNetwork, PhaseNetwork), &'static str> {
    let is_offline = [
        plan.environment().network(),
        step.agent().network(),
        step.verifier().environment().network(),
        step.verifier().phase().network(),
    ]
    .into_iter()
    .all(NetworkPolicy::is_no_network);
    if !plan.runs_step_on_harbor_public_posture(step) && !is_offline {
        return Err(UNSUPPORTED_NETWORKS);
    }
    let phase_network =
        |policy: &NetworkPolicy| PhaseNetwork::from_policy(policy).ok_or(UNSUPPORTED_NETWORKS);
    Ok((
        phase_network(step.agent().network())?,
        phase_network(step.verifier().phase().network())?,
    ))
}

#[cfg(any(test, feature = "test-util"))]
impl BoundHarborTask {
    /// Set artifact declarations on an already synthetic fault-matrix task.
    pub fn set_test_declared_artifacts(&mut self, artifacts: Vec<ArtifactSpec>) {
        self.inputs.declared_artifacts = artifacts;
    }

    /// A synthetic bound task over `root` (which holds `environment/`,
    /// `tests/` and optionally `solution/`), for the suite fault matrix and
    /// the oracle fixtures: no lock, no import. Test builds and the
    /// `test-support` feature only.
    pub fn synthetic(manifest: TaskManifest, instruction: &str, root: tempfile::TempDir) -> Self {
        let environment_context = Some(root.path().join("environment"));
        let tests = root.path().join("tests");
        Self {
            manifest,
            inputs: AgentTaskInputs {
                instruction: instruction.to_owned(),
                environment_context,
                prebuilt_image: None,
                environment_upload: None,
                endpoint: AgentEndpoint::RequestPlane,
                declared_artifacts: Vec::new(),
                image_override: None,
                installed_command: Vec::new(),
                mcp_servers: Vec::new(),
                skills_dir: None,
                provider_environment: BTreeMap::new(),
                provider_setup: None,
                provider_secret_environment: BTreeMap::new(),
                provider_control_secrets: Vec::new(),
            },
            private: PrivateTaskAssets {
                tests: vec![PrivateTaskDir(tests)],
                solution: root
                    .path()
                    .join("solution")
                    .is_dir()
                    .then(|| PrivateTaskDir(root.path().join("solution"))),
            },
            image: crate::execution::task::image::TaskImage::Build,
            verifier: None,
            image_workdir_pending: false,
            openlab_controls: None,
            openlab_image_pin: None,
            workdir_override: None,
            step_workdir: None,
            advisory_environment: HarborAdvisoryEnvironment::default(),
            force_build: false,
            offline_images: false,
            plan_image_emulation: None,
            has_environment_dockerfile: false,
            needs_prebuilt_environment_install: false,
            phase_timeouts: None,
            has_prepared_environment: false,
            agent_environment_bindings: BTreeMap::new(),
            verifier_environment_bindings: BTreeMap::new(),
            agent_environment_values: BTreeMap::new(),
            verifier_environment_values: BTreeMap::new(),
            agent_readiness_values: BTreeMap::new(),
            verifier_readiness_values: BTreeMap::new(),
            output_redactions: Default::default(),
            topology: None,
            compose_project: None,
            agent_readiness: None,
            verifier_readiness: None,
            source: Arc::new(OriginalHarborTask {
                imported: None,
                materialized: MaterializedSource::from_temp_dir(root),
                environment_archive: Arc::from([]),
                compose_document: None,
            }),
            step_ordinal: 0,
            prepared_program: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::task::binding::admit_task;
    use crate::model::wire::package::KeylessExternalDriverEndpoint;
    use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

    /// A minimal standard task whose `task.toml` is `sections`.
    fn imported_with_sections(sections: &str) -> ImportedTask {
        imported_with_files(sections, &[])
    }

    fn imported_with_files(sections: &str, files: &[(&str, &str)]) -> ImportedTask {
        let root = tempfile::tempdir().unwrap();
        let task = root.path().join("task");
        std::fs::create_dir_all(task.join("environment")).unwrap();
        std::fs::create_dir_all(task.join("tests")).unwrap();
        std::fs::write(
            task.join("task.toml"),
            format!("schema_version = \"1.0\"\n[task]\nname = \"fixture/networks\"\n{sections}"),
        )
        .unwrap();
        std::fs::write(task.join("instruction.md"), "Fix it.").unwrap();
        std::fs::write(task.join("environment/Dockerfile"), "FROM alpine:3.20\n").unwrap();
        std::fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        for (path, contents) in files {
            let destination = task.join(path);
            std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
            std::fs::write(destination, contents).unwrap();
        }
        HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(task.to_string_lossy().into_owned()).unwrap())
            .unwrap()
    }

    #[test]
    fn compose_binding_preserves_authored_signed_storage_mib_and_presence() {
        let mut digests = std::collections::BTreeSet::new();
        for storage in [
            None,
            Some(i64::MIN),
            Some(-1),
            Some(0),
            Some(64),
            Some(i64::MAX),
        ] {
            let storage_line = storage
                .map(|mb| format!("storage_mb = {mb}\n"))
                .unwrap_or_default();
            let imported = imported_with_files(
                &format!("[environment]\n{storage_line}"),
                &[(
                    "environment/docker-compose.yaml",
                    "services:\n  main:\n    build: .\n",
                )],
            );
            let mut task = BoundHarborTask::bind_package(&imported, "fixture", None).unwrap();
            assert_eq!(task.advisory_environment.storage_mb, storage);
            let topology = &task.topology().unwrap().topology;
            assert_eq!(topology.storage_mb, storage);
            topology.validate().unwrap();
            assert!(digests.insert(topology.custody_digest()), "{storage:?}");
            task.configure_compose_options(false, Vec::new()).unwrap();
            assert_eq!(task.topology().unwrap().topology.storage_mb, storage);
        }
    }

    #[test]
    fn independent_verifier_context_is_bound_only_under_private_assets() {
        let compose = "services:\n  checker:\n    image: alpine:3.20\n";
        let imported = imported_with_files(
            "[environment]\ndocker_image = 'agent:fixture'\n[verifier.environment]\ndocker_image = 'verifier:fixture'\n",
            &[
                ("tests/Dockerfile", "FROM private-checker\n"),
                ("tests/docker-compose.yaml", compose),
                ("tests/private-canary", "private-verifier-context-canary"),
                ("tests/test.sh", "PRIVATE_HOST_VERIFIER_SCRIPT_CANARY\n"),
            ],
        );
        let metadata =
            crate::execution::task::selection::separate_verifier_metadata(&imported.package)
                .unwrap()
                .unwrap();
        let task = BoundHarborTask::bind_package(&imported, "fixture", None).unwrap();
        assert_eq!(
            metadata.source_digest,
            task.verifier.as_ref().unwrap().source_digest
        );
        assert_eq!(metadata.workdir, task.verifier.as_ref().unwrap().workdir);
        let key = VerifyStage::enter();
        let private = task.verifier.as_ref().unwrap();
        let definition = private.definition.as_ref().unwrap();
        assert_eq!(definition.source_root(), "tests");
        assert_eq!(private.compose_document(&key), Some(compose.as_bytes()));
        assert!(task.verifier_uses_compose());
        assert!(task.topology().is_none());
        assert!(definition.bundled_tests());
        assert!(
            private
                .prebuilt_environment_install(&key, "sha256:own-image")
                .is_none()
        );
        let host_script = b"PRIVATE_HOST_VERIFIER_SCRIPT_CANARY";
        assert!(
            private
                .archive(&key)
                .windows(host_script.len())
                .any(|bytes| bytes == host_script)
        );
        assert!(
            private.context.is_none(),
            "prebuilt source invents no build context"
        );
        let retained = task
            .source
            .materialized
            .root()
            .join(definition.source_root());
        assert!(!retained.starts_with(task.source.materialized.root().join("environment")));
        assert_eq!(
            std::fs::read(retained.join("private-canary")).unwrap(),
            b"private-verifier-context-canary"
        );
        let canary = b"private-verifier-context-canary";
        assert!(
            private
                .archive(&key)
                .windows(canary.len())
                .any(|bytes| bytes == canary)
        );
        assert!(
            !task
                .source
                .environment_archive
                .windows(canary.len())
                .any(|bytes| bytes == canary)
        );
        assert_eq!(task.authored_prebuilt_image(), Some("agent:fixture"));
        assert_eq!(
            task.verifier_readiness()
                .unwrap()
                .image_source()
                .reference(),
            Some("verifier:fixture")
        );
        assert!(!format!("{task:?}{private:?}").contains("private-verifier-context-canary"));
    }

    #[test]
    fn resolved_root_verifier_fallback_does_not_invent_private_image_material() {
        let imported = imported_with_sections("[verifier]\nenvironment_mode = 'separate'\n");
        let metadata =
            crate::execution::task::selection::separate_verifier_metadata(&imported.package)
                .unwrap()
                .unwrap();
        let task = BoundHarborTask::bind_package(&imported, "fixture", None).unwrap();
        assert_eq!(
            metadata.source_digest,
            task.verifier.as_ref().unwrap().source_digest
        );
        assert_eq!(metadata.workdir, task.verifier.as_ref().unwrap().workdir);
        let verifier = task.verifier.as_ref().unwrap();
        assert!(verifier.definition.is_none());
        assert_eq!(
            verifier.source_digest,
            imported.package.environment_context_digest().unwrap()
        );
    }

    #[test]
    fn own_compose_preparation_and_topology_keep_selected_source_and_baseline() {
        let compose = "services:\n  checker:\n    image: checker:sidecar\n  main:\n    build: .\n";
        for (use_prebuilt, root_timeout, expected_timeout) in [
            (false, "", 600),
            (true, "", 600),
            (false, "build_timeout_sec = 83\n", 83),
            (true, "build_timeout_sec = 83\n", 83),
        ] {
            let image_line = if use_prebuilt {
                "docker_image = 'verifier:fixture'\n"
            } else {
                ""
            };
            let imported = imported_with_files(
                &format!(
                    "[environment]\ndocker_image = 'agent:fixture'\nstorage_mb = 128\n{root_timeout}[environment.env]\nBASE = 'agent'\n[verifier.environment]\n{image_line}storage_mb = -1\ncpus = 0.5\nmemory_mb = 64\nnetwork_mode = 'no-network'\nbuild_timeout_sec = 71\nstartup_timeout_sec = 19\n[verifier.environment.env]\nBASE = 'checker'\n"
                ),
                &[
                    ("tests/docker-compose.yaml", compose),
                    ("tests/private-data", "whole-selected-tests-tree"),
                ],
            );
            let mut task = BoundHarborTask::bind_package(&imported, "own-compose", None).unwrap();
            task.set_image_override(Some("agent:override".into()));
            task.configure_compose_options(
                true,
                vec![ComposeOverlay {
                    source: "agent-only".into(),
                    bytes: b"services:\n  agent-only:\n    image: agent-only\n".to_vec(),
                }],
            )
            .unwrap();
            task.resolve_environment_overrides(
                &BTreeMap::from([("BASE".into(), "agent-phase".into())]),
                &BTreeMap::from([("BASE".into(), "verifier-phase".into())]),
                |_| None,
            )
            .unwrap();
            let runtime = PrebuiltWitness::default();
            let prepared = crate::execution::task::image::prepare_verifier_image(
                &runtime,
                &task,
                "agent:override",
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                prepared.source_digest,
                task.verifier.as_ref().unwrap().source_digest
            );
            assert_eq!(
                prepared.workdir, "/checker",
                "selected workdir, not unqualified index default"
            );
            assert_eq!(
                prepared
                    .image_selection
                    .as_ref()
                    .unwrap()
                    .platform_argument(),
                "linux/arm64/v8"
            );
            assert!(
                prepared
                    .image_selection
                    .as_ref()
                    .unwrap()
                    .observed_platform()
                    .is_none()
            );
            assert_eq!(
                prepared.emulation,
                Some(crate::execution::task::image::ImageEmulation::Unrecorded)
            );
            assert!(
                !runtime
                    .calls
                    .borrow()
                    .iter()
                    .any(|call| call.starts_with("workdir:") || call.starts_with("inspect:"))
            );
            let requests = runtime.compose.borrow();
            assert_eq!(requests.len(), 1);
            let request = &requests[0];
            assert!(request.context.ends_with("tests"));
            assert_eq!(request.document, compose.as_bytes());
            assert_eq!(request.use_prebuilt, use_prebuilt);
            assert_eq!(
                request.reference.as_deref(),
                use_prebuilt.then_some("verifier:fixture")
            );
            assert_eq!(request.environment["BASE"], "checker");
            assert_eq!(request.timeout, Duration::from_secs(expected_timeout));
            let key = VerifyStage::enter();
            let own = task.verifier_topology(&key).unwrap().unwrap();
            assert_eq!(
                own.topology.project.build_timeout,
                Duration::from_secs(expected_timeout)
            );
            assert_eq!(own.topology.project.startup_timeout, None);
            assert!(own.topology.extra_overlays.is_empty());
            assert_eq!(
                own.topology.compose_file.as_deref(),
                Some(compose.as_bytes())
            );
            assert_eq!(own.topology.storage_mb, Some(-1));
            assert_eq!(own.topology.network, ComposeNetworkPolicy::NoNetwork);
            assert_eq!(
                own.topology.environment_archive_digest,
                ArtifactDigest::from_bytes(&own.environment_archive)
            );
            assert_ne!(own.environment_archive, task.source.environment_archive);
            assert!(
                own.environment_archive
                    .windows(25)
                    .any(|part| part == b"whole-selected-tests-tree")
            );
            assert!(
                task.verifier
                    .as_ref()
                    .unwrap()
                    .prebuilt_environment_install(&key, &prepared.image_id)
                    .is_none()
            );
            let call_count = runtime.calls.borrow().len();
            task.verifier.as_mut().unwrap().image = Some(prepared.clone());
            crate::execution::task::image::prepare_verifier_image(
                &runtime,
                &task,
                "different-agent",
            )
            .unwrap();
            assert_eq!(
                runtime.compose.borrow().len(),
                1,
                "prepared lookup never invokes helper"
            );
            assert!(
                runtime.calls.borrow()[call_count..]
                    .iter()
                    .all(|call| call.starts_with("selected:")),
                "prepared qualified reuse reobserves exact selection, never unqualified index metadata"
            );
        }
    }

    #[test]
    fn verifier_readiness_cap_preserves_authored_presence_under_build_scaling() {
        for cap in [None, Some(120)] {
            let startup = cap.map_or_else(String::new, |seconds| {
                format!("startup_timeout_sec = {seconds}\n")
            });
            let imported = imported_with_files(
                &format!(
                    "[environment]\ndocker_image = 'agent:fixture'\nbuild_timeout_sec = 600\n{startup}[verifier.environment]\ncpus = 0.5\n"
                ),
                &[(
                    "tests/docker-compose.yaml",
                    "services:\n  main:\n    build: .\n",
                )],
            );
            let mut task =
                BoundHarborTask::bind_package(&imported, "own-compose-timeout", None).unwrap();
            task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
                environment_build: Some(3.0),
                ..Default::default()
            }))
            .unwrap();
            let key = VerifyStage::enter();
            let own = task.verifier_topology(&key).unwrap().unwrap();
            assert_eq!(
                own.topology.project.build_timeout,
                Duration::from_secs(1800)
            );
            assert_eq!(
                own.topology.project.startup_timeout,
                cap.map(Duration::from_secs)
            );
        }
    }

    #[test]
    fn root_compose_fallback_keeps_verifier_config_not_agent_overlays() {
        let imported = imported_with_files(
            "[environment]\ndocker_image = 'root:original'\nstorage_mb = 128\n[verifier.environment]\nstorage_mb = 0\n",
            &[(
                "environment/docker-compose.yaml",
                "services:\n  main:\n    image: authored-main\n",
            )],
        );
        let mut task = BoundHarborTask::bind_package(&imported, "root-compose", None).unwrap();
        task.configure_compose_options(
            true,
            vec![ComposeOverlay {
                source: "agent-only".into(),
                bytes: b"services:\n  extra:\n    image: extra\n".to_vec(),
            }],
        )
        .unwrap();
        let key = VerifyStage::enter();
        let own = task.verifier_topology(&key).unwrap().unwrap();
        assert!(task.verifier.as_ref().unwrap().definition.is_none());
        assert_eq!(own.topology.storage_mb, Some(0));
        assert!(own.topology.extra_overlays.is_empty());
        assert_eq!(
            own.topology.main_source,
            ComposeMainSource::PrebuiltAuthored("root:original".into())
        );
        assert_eq!(own.environment_archive, task.source.environment_archive);
        assert!(
            task.verifier
                .as_ref()
                .unwrap()
                .prebuilt_environment_install(&key, "own-image")
                .is_none()
        );
    }

    #[test]
    fn independent_plain_verifier_does_not_borrow_agent_compose_topology() {
        for (sections, independent) in [
            (
                "[verifier.environment]\ndocker_image = 'verifier:fixture'\n",
                true,
            ),
            ("[verifier]\nenvironment_mode = 'separate'\n", false),
        ] {
            let imported = imported_with_files(
                sections,
                &[(
                    "environment/docker-compose.yaml",
                    "services:\n  companion:\n    image: alpine:3.20\n",
                )],
            );
            let task = BoundHarborTask::bind_package(&imported, "fixture", None).unwrap();
            assert!(task.topology().is_some());
            assert_eq!(task.verifier_uses_compose(), !independent);
        }
    }

    #[test]
    fn private_verifier_preparation_never_uses_agent_override_or_force_build() {
        let imported = imported_with_files(
            "[environment]\ndocker_image = 'agent:fixture'\n[verifier.environment]\ndocker_image = 'verifier:fixture'\n",
            &[("tests/Dockerfile", "FROM ignored-under-verifier-prebuilt\n")],
        );
        let mut task = BoundHarborTask::bind_package(&imported, "fixture", None).unwrap();
        task.set_image_override(Some("agent:override".into()));
        task.configure_compose_options(true, Vec::new()).unwrap();
        let runtime = PrebuiltWitness::default();
        let image = crate::execution::task::image::prepare_verifier_image(
            &runtime,
            &task,
            "agent:override",
        )
        .unwrap()
        .unwrap();
        assert_eq!(image.image_id, PrebuiltWitness::identity().image_id());
        assert_eq!(image.workdir, "/checker");
        let resolutions: Vec<_> = runtime
            .calls
            .borrow()
            .iter()
            .filter(|call| call.starts_with("resolve:"))
            .cloned()
            .collect();
        assert_eq!(resolutions, ["resolve:verifier:fixture"]);
        assert_eq!(
            task.verifier_mode(),
            crate::model::wire::verifier::VerifierMode::Separate
        );
        assert!(task.verifier.as_ref().unwrap().image.is_none());
        assert!(task.verifier.as_ref().unwrap().registry_image.is_none());
    }

    #[test]
    fn authored_separate_root_fallback_is_not_inferred_as_shared() {
        let imported = imported_with_sections("[verifier]\nenvironment_mode = 'separate'\n");
        let task = BoundHarborTask::bind_package(&imported, "fixture", None).unwrap();
        assert_eq!(
            task.verifier_mode(),
            crate::model::wire::verifier::VerifierMode::Separate
        );
        let verifier = task.verifier.as_ref().unwrap();
        assert!(verifier.definition.is_none());
        assert_eq!(
            verifier.source_digest,
            imported.package.environment_context_digest().unwrap()
        );
        assert_eq!(
            verifier.context.as_deref(),
            task.inputs.environment_context()
        );
    }

    #[test]
    fn root_verifier_startup_contents_are_independent_of_agent_extra_overlays() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("environment")).unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(root.path().join("task.toml"),
            "[environment]\ndocker_image = 'root:original'\n[verifier]\nenvironment_mode = 'separate'\n").unwrap();
        std::fs::write(
            root.path().join("environment/blob"),
            b"root-startup-payload",
        )
        .unwrap();
        std::fs::write(root.path().join("instruction.md"), "solve").unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
            .unwrap();
        let mut task = BoundHarborTask::bind_package(&imported, "root-startup", None).unwrap();
        let key = VerifyStage::enter();
        let own_image = "sha256:original-verifier";
        let verifier = task.verifier.as_ref().unwrap();
        assert!(verifier.definition.is_none());
        assert!(
            verifier
                .prebuilt_environment_install(&key, own_image)
                .is_some()
        );
        let captured = verifier.archive(&key);
        task.configure_compose_options(
            false,
            vec![ComposeOverlay {
                source: "compose-overlays/00000000.yaml".into(),
                bytes: b"services:\n  companion:\n    image: alpine:3.20\n".to_vec(),
            }],
        )
        .unwrap();
        assert!(task.topology().is_some());
        assert!(!task.verifier_uses_compose());
        assert!(task.root_prebuilt_environment_install(own_image).is_none());
        let verifier = task.verifier.as_ref().unwrap();
        assert!(
            verifier
                .prebuilt_environment_install(&key, own_image)
                .is_some()
        );
        std::fs::write(
            task.source
                .materialized
                .root()
                .join("environment/Dockerfile"),
            "FROM mutated:must-not-select\n",
        )
        .unwrap();
        assert!(
            verifier
                .prebuilt_environment_install(&key, own_image)
                .is_some()
        );
        assert_eq!(verifier.archive(&key), captured);
    }

    #[test]
    fn root_verifier_prebuilt_policy_ignores_agent_override_and_force_build() {
        for force_build in [false, true] {
            for override_image in [None, Some("agent:override".to_owned())] {
                let imported = imported_with_sections(
                    "[environment]\ndocker_image = 'root:original'\n[verifier]\nenvironment_mode = 'separate'\n",
                );
                let mut task =
                    BoundHarborTask::bind_package(&imported, "root-checker", None).unwrap();
                task.set_image_override(override_image);
                task.configure_compose_options(force_build, Vec::new())
                    .unwrap();
                let runtime = PrebuiltWitness::default();
                let image = crate::execution::task::image::prepare_verifier_image(
                    &runtime,
                    &task,
                    "agent:pinned-override",
                )
                .unwrap()
                .unwrap();
                assert_eq!(image.image_id, PrebuiltWitness::identity().image_id());
                assert_eq!(
                    image.source_digest,
                    imported.package.environment_context_digest().unwrap()
                );
                let resolutions: Vec<_> = runtime
                    .calls
                    .borrow()
                    .iter()
                    .filter(|call| call.starts_with("resolve:"))
                    .cloned()
                    .collect();
                assert_eq!(resolutions, ["resolve:root:original"]);
                assert!(!runtime.calls.borrow().iter().any(|call| call == "build"));
                assert!(task.verifier.as_ref().unwrap().definition.is_none());
            }
        }
    }

    #[test]
    fn root_verifier_build_does_not_reuse_an_agent_override() {
        let imported = imported_with_sections("[verifier]\nenvironment_mode = 'separate'\n");
        let mut task = BoundHarborTask::bind_package(&imported, "root-build", None).unwrap();
        task.set_image_override(Some("agent:override".into()));
        let runtime = PrebuiltWitness::default();
        let image = crate::execution::task::image::prepare_verifier_image(
            &runtime,
            &task,
            "agent:pinned-override",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            image.source_digest,
            imported.package.environment_context_digest().unwrap()
        );
        assert!(runtime.calls.borrow().iter().any(|call| call == "build"));
        assert!(
            !runtime
                .calls
                .borrow()
                .iter()
                .any(|call| call.contains("agent:override"))
        );
    }

    fn imported_prebuilt(has_dockerfile: bool) -> ImportedTask {
        let root = tempfile::tempdir().unwrap();
        // No environment directory at all in the prebuilt-only fixture: a Git
        // checkout cannot preserve an otherwise empty authored directory.
        std::fs::create_dir_all(root.path().join("tests")).unwrap();
        std::fs::write(
            root.path().join("task.toml"),
            "schema_version = '1.0'\n[task]\nname = 'prebuilt-fixture'\n[environment]\ndocker_image = 'registry.example/fixture:latest'\nbuild_timeout_sec = 41\n",
        )
        .unwrap();
        std::fs::write(root.path().join("instruction.md"), "Fix it.").unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        if has_dockerfile {
            std::fs::create_dir(root.path().join("environment")).unwrap();
            std::fs::write(
                root.path().join("environment/Dockerfile"),
                "FROM alpine:3.20\n",
            )
            .unwrap();
        }
        HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.path().to_string_lossy().into_owned()).unwrap())
            .unwrap()
    }

    struct ComposePreparationObservation {
        context: PathBuf,
        document: Vec<u8>,
        reference: Option<String>,
        use_prebuilt: bool,
        environment: BTreeMap<String, String>,
        timeout: Duration,
    }

    #[derive(Default)]
    struct PrebuiltWitness {
        calls: std::cell::RefCell<Vec<String>>,
        resolution_deadlines: std::cell::RefCell<Vec<Duration>>,
        build_deadlines: std::cell::RefCell<Vec<Option<Duration>>>,
        compose: std::cell::RefCell<Vec<ComposePreparationObservation>>,
        local_lookup: std::cell::RefCell<
            Option<
                Result<
                    Option<crate::execution::contracts::execution::DockerLocalImageIdentity>,
                    String,
                >,
            >,
        >,
    }

    impl PrebuiltWitness {
        fn identity() -> crate::execution::contracts::execution::DockerLocalImageIdentity {
            crate::execution::contracts::execution::DockerLocalImageIdentity::new(
                format!("sha256:{}", "a".repeat(64)),
                "linux".into(),
                "amd64".into(),
            )
        }
    }

    impl crate::execution::contracts::execution::DockerRuntime for PrebuiltWitness {
        fn prepare_compose_main_image(
            &self,
            request: &crate::execution::contracts::execution::DockerComposeImageRequest<'_>,
        ) -> Result<
            crate::execution::contracts::execution::ComposeImagePreparation,
            EvalExecutionError,
        > {
            self.calls.borrow_mut().push("compose".into());
            assert!(request.context.starts_with(request.source_root));
            assert!(request.allow_helper_pull);
            assert_eq!(request.build_network, "default");
            self.compose
                .borrow_mut()
                .push(ComposePreparationObservation {
                    context: request.context.to_owned(),
                    document: request.compose_document.to_vec(),
                    reference: request
                        .environment
                        .image_source()
                        .reference()
                        .map(str::to_owned),
                    use_prebuilt: request.use_prebuilt,
                    environment: request
                        .readiness_environment
                        .iter()
                        .map(|(name, value)| (name.clone(), value.exposed().to_owned()))
                        .collect(),
                    timeout: request.project.build_timeout(),
                });
            crate::execution::contracts::execution::DockerImageSelection::new(
                Self::identity().image_id().into(),
                "linux/arm64/v8".into(),
                "/checker".into(),
                None,
                None,
            ).map(|selection| crate::execution::contracts::execution::ComposeImagePreparation {
                selection,
                cache_observation: crate::execution::contracts::execution::ComposeCacheObservation::PhysicalExistenceFallbackUnproven,
            })
        }

        fn observe_selected_image(
            &self,
            image: &str,
            platform: &str,
            _: Duration,
        ) -> Result<crate::execution::contracts::execution::DockerImageSelection, EvalExecutionError>
        {
            self.calls
                .borrow_mut()
                .push(format!("selected:{image}:{platform}"));
            crate::execution::contracts::execution::DockerImageSelection::new(
                image.into(),
                platform.into(),
                "/checker".into(),
                None,
                None,
            )
        }

        fn capabilities(&self) -> crate::model::wire::plan::ProviderCapabilities {
            crate::model::wire::plan::ProviderCapabilities::none()
        }
        fn build_platform(
            &self,
        ) -> Result<(String, String), crate::model::wire::execution_error::EvalExecutionError>
        {
            self.calls.borrow_mut().push("platform".into());
            Ok(("linux".into(), "amd64".into()))
        }
        fn build_image_id(
            &self,
            request: &crate::execution::contracts::execution::DockerBuildRequest,
        ) -> Result<String, crate::model::wire::execution_error::EvalExecutionError> {
            self.calls.borrow_mut().push("build".into());
            self.build_deadlines.borrow_mut().push(request.deadline());
            Ok(Self::identity().image_id().to_owned())
        }
        fn lookup_local_image(
            &self,
            image: &str,
            _: Duration,
        ) -> Result<
            Option<crate::execution::contracts::execution::DockerLocalImageIdentity>,
            EvalExecutionError,
        > {
            self.calls.borrow_mut().push(format!("lookup:{image}"));
            self.local_lookup
                .borrow()
                .clone()
                .unwrap_or_else(|| Ok(Some(Self::identity())))
                .map_err(EvalExecutionError::ProcessFailure)
        }
        fn inspect_local_image(
            &self,
            image: &str,
            _: Duration,
        ) -> Result<
            crate::execution::contracts::execution::DockerLocalImageIdentity,
            crate::model::wire::execution_error::EvalExecutionError,
        > {
            self.calls.borrow_mut().push(format!("inspect:{image}"));
            Ok(Self::identity())
        }
        fn image_workdir_bounded(
            &self,
            image: &str,
            _: Duration,
        ) -> Result<String, crate::model::wire::execution_error::EvalExecutionError> {
            self.calls.borrow_mut().push(format!("workdir:{image}"));
            Ok(if self.compose.borrow().is_empty() {
                "/checker"
            } else {
                "/wrong-index-default"
            }
            .into())
        }
        fn resolve_prebuilt_image(
            &self,
            image: &str,
            deadline: Duration,
        ) -> Result<
            crate::execution::contracts::execution::DockerLocalImageIdentity,
            crate::model::wire::execution_error::EvalExecutionError,
        > {
            self.calls.borrow_mut().push(format!("resolve:{image}"));
            self.resolution_deadlines.borrow_mut().push(deadline);
            Ok(Self::identity())
        }
        fn build(
            &self,
            _: &crate::execution::contracts::execution::DockerBuildRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn create(
            &self,
            _: &crate::execution::contracts::execution::DockerCreateRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn start(
            &self,
            _: &crate::execution::contracts::execution::DockerStartRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn exec(
            &self,
            _: &crate::execution::contracts::execution::DockerExecRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy(
            &self,
            _: &crate::execution::contracts::execution::DockerCopyRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn remove(
            &self,
            _: &crate::execution::contracts::execution::DockerRemoveRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
    }

    #[test]
    fn loose_prebuilt_install_eligibility_and_bytes_come_only_from_retained_source() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(root.path().join("task.toml"), "schema_version = '1.0'\n[task]\nname = 'loose-prebuilt'\n[environment]\ndocker_image = 'fixture:latest'\n").unwrap();
        std::fs::write(
            root.path().join("instruction.md"),
            "Use the retained assets.",
        )
        .unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let source = HarborSource::local(root.path().to_string_lossy().into_owned()).unwrap();
        let importer = HarborImporter::new(&NativeSourceAcquirer);
        assert!(
            !importer
                .import(&source)
                .unwrap()
                .package
                .needs_prebuilt_environment_install()
        );
        std::fs::create_dir(root.path().join("environment")).unwrap();
        assert!(
            !importer
                .import(&source)
                .unwrap()
                .package
                .needs_prebuilt_environment_install()
        );
        std::fs::create_dir(root.path().join("environment/empty")).unwrap();
        assert!(
            importer
                .import(&source)
                .unwrap()
                .package
                .needs_prebuilt_environment_install()
        );
        std::fs::write(root.path().join("environment/blob"), b"\0original\xff").unwrap();
        let imported = importer.import(&source).unwrap();
        let captured = imported.package.environment_archive().unwrap();
        let task = BoundHarborTask::bind_package(&imported, "loose-prebuilt", None).unwrap();
        let image = format!("sha256:{}", "a".repeat(64));
        assert!(task.root_prebuilt_environment_install(&image).is_some());
        std::fs::write(
            task.source
                .materialized
                .root()
                .join("environment/Dockerfile"),
            "FROM host:must-not-select\n",
        )
        .unwrap();
        std::fs::write(
            task.source.materialized.root().join("environment/blob"),
            b"host replacement",
        )
        .unwrap();
        assert!(task.root_prebuilt_environment_install(&image).is_some());
        assert_eq!(&*task.source.environment_archive, captured.as_slice());
        std::fs::write(
            root.path().join("environment/Dockerfile"),
            "FROM alpine:3.20\n",
        )
        .unwrap();
        let with_dockerfile = importer.import(&source).unwrap();
        assert!(!with_dockerfile.package.needs_prebuilt_environment_install());
    }

    #[test]
    fn public_image_preparation_follows_harbor_prebuilt_force_build_selection() {
        // Harbor c3cc: force-build only selects
        // a build when the retained environment actually contains a Dockerfile.
        for (has_dockerfile, force_build, prebuilt) in [
            (false, false, true),
            (false, true, true),
            (true, false, true),
            (true, true, false),
        ] {
            let imported = imported_prebuilt(has_dockerfile);
            let source_digest = imported.package.source_digest();
            let selected = crate::execution::task::selection::selected_agent_image_source(
                &imported.package,
                force_build,
            )
            .unwrap();
            if prebuilt {
                assert_eq!(
                    &selected,
                    imported
                        .package
                        .execution_plan()
                        .environment()
                        .image_source()
                );
            } else {
                assert_eq!(
                    selected.kind(),
                    crate::model::wire::image::ImageSourceKind::TaskDockerfile
                );
                assert_eq!(
                    selected.digest(),
                    &imported.package.environment_context_digest().unwrap()
                );
                assert_eq!(selected.context_path(), Some("environment"));
            }

            assert_eq!(
                imported.package.has_environment_dockerfile(),
                has_dockerfile
            );
            if !has_dockerfile {
                assert_eq!(
                    imported.package.environment_archive().unwrap(),
                    vec![0; 1024]
                );
            }
            assert_eq!(imported.package.source_digest(), source_digest);
            let mut task =
                BoundHarborTask::bind_package(&imported, "prebuilt-fixture", None).unwrap();
            task.configure_compose_options(force_build, Vec::new())
                .unwrap();
            let witness = PrebuiltWitness::default();
            let image = crate::execution::task::image::build_task_image(
                &witness,
                &task,
                "prepared:fixture",
            )
            .unwrap();
            assert_eq!(image, PrebuiltWitness::identity().image_id());
            if prebuilt {
                // The platform decision probes the daemon before acquisition,
                // and the provisioned image is re-inspected for its observed
                // emulation label.
                assert_eq!(
                    &*witness.calls.borrow(),
                    &[
                        "platform".to_owned(),
                        "resolve:registry.example/fixture:latest".to_owned(),
                        format!("inspect:{}", PrebuiltWitness::identity().image_id()),
                    ]
                );
                assert_eq!(
                    &*witness.resolution_deadlines.borrow(),
                    &[Duration::from_secs(41)]
                );
            } else {
                assert!(witness.calls.borrow().iter().any(|call| call == "build"));
                assert!(witness.resolution_deadlines.borrow().is_empty());
            }
        }
    }

    #[test]
    fn prebuilt_preparation_preserves_scaled_deadline_zero_gate_and_override_priority() {
        let imported = imported_prebuilt(false);
        let mut task = BoundHarborTask::bind_package(&imported, "prebuilt-fixture", None).unwrap();
        task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
            environment_build: Some(2.0),
            ..Default::default()
        }))
        .unwrap();
        let witness = PrebuiltWitness::default();
        crate::execution::task::image::build_task_image(&witness, &task, "prepared:fixture")
            .unwrap();
        assert_eq!(
            &*witness.resolution_deadlines.borrow(),
            &[Duration::from_secs(82)]
        );

        task.inputs.image_override = Some("operator:override".into());
        let witness = PrebuiltWitness::default();
        crate::execution::task::image::build_task_image(&witness, &task, "prepared:fixture")
            .unwrap();
        // The decision probe precedes the as-is override resolution; the
        // resolved image is re-inspected for its observed emulation label.
        assert_eq!(
            &*witness.calls.borrow(),
            &[
                "platform".to_owned(),
                "inspect:operator:override".to_owned(),
                format!("inspect:{}", PrebuiltWitness::identity().image_id()),
            ]
        );
        assert!(witness.resolution_deadlines.borrow().is_empty());

        task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
            environment_build: Some(0.0),
            ..Default::default()
        }))
        .unwrap();
        let witness = PrebuiltWitness::default();
        assert!(
            matches!(crate::execution::task::image::build_task_image(&witness, &task, "prepared:fixture"), Err(crate::model::wire::execution_error::EvalExecutionError::Timeout { timeout, .. }) if timeout.is_zero())
        );
        assert!(witness.calls.borrow().is_empty());
    }

    #[test]
    fn openlab_pin_preparation_resolves_online_and_enforces_offline_lookup() {
        let imported = imported_prebuilt(false);
        let mut task = BoundHarborTask::bind_package(&imported, "openlab-pin", None).unwrap();
        let pin = format!("registry.example/openlab@sha256:{}", "b".repeat(64));
        task.set_openlab_image_pin(pin.clone());

        let online = PrebuiltWitness::default();
        crate::execution::task::image::build_task_image(&online, &task, "unused:build").unwrap();
        assert_eq!(
            &*online.calls.borrow(),
            &[
                "platform".to_owned(),
                format!("resolve:{pin}"),
                format!("inspect:{}", PrebuiltWitness::identity().image_id()),
            ]
        );
        assert_eq!(
            &*online.resolution_deadlines.borrow(),
            &[Duration::from_secs(41)]
        );

        task.set_offline_images(true);
        let local = PrebuiltWitness::default();
        crate::execution::task::image::build_task_image(&local, &task, "unused:build").unwrap();
        assert_eq!(
            &*local.calls.borrow(),
            &[
                "platform".to_owned(),
                format!("lookup:{pin}"),
                format!("inspect:{}", PrebuiltWitness::identity().image_id()),
            ]
        );
        assert!(local.resolution_deadlines.borrow().is_empty());

        let missing = PrebuiltWitness::default();
        *missing.local_lookup.borrow_mut() = Some(Ok(None));
        let error =
            crate::execution::task::image::build_task_image(&missing, &task, "unused:build")
                .unwrap_err();
        assert!(error.to_string().contains("offline mode never pulls"));
        assert!(error.to_string().contains("exact descriptor pin"));
        assert!(!error.to_string().contains("eval images"));
        assert_eq!(
            &*missing.calls.borrow(),
            &["platform".to_owned(), format!("lookup:{pin}")]
        );

        let failed = PrebuiltWitness::default();
        *failed.local_lookup.borrow_mut() = Some(Err("lookup failed".into()));
        let error = crate::execution::task::image::build_task_image(&failed, &task, "unused:build")
            .unwrap_err();
        assert!(error.to_string().contains("lookup failed"));
        assert!(!error.to_string().contains("offline mode never pulls"));
        assert_eq!(
            &*failed.calls.borrow(),
            &["platform".to_owned(), format!("lookup:{pin}")]
        );
    }

    #[test]
    fn openlab_inherited_verifier_uses_descriptor_pin_from_canonical_fixture() {
        let (_root, config) = crate::execution::task::openlab::tests::live_fixture();
        let mut bound = crate::execution::task::openlab::bind(&config, Path::new("/")).unwrap();
        let task = &mut bound.tasks[0];
        assert!(task.verifier.as_ref().unwrap().definition.is_none());
        let pin = task.openlab_image_pin().unwrap().to_owned();
        let runtime = PrebuiltWitness::default();
        crate::execution::task::image::build_task_image(&runtime, task, "unused:agent").unwrap();
        let verifier = crate::execution::task::image::prepare_verifier_image(&runtime, task, "")
            .unwrap()
            .unwrap();
        assert_eq!(verifier.image_id, PrebuiltWitness::identity().image_id());
        let resolution = format!("resolve:{pin}");
        let calls = runtime.calls.borrow();
        assert_eq!(
            calls
                .iter()
                .filter(|call| call.as_str() == resolution.as_str())
                .count(),
            2,
            "agent and inherited verifier both resolve the descriptor pin: {calls:?}"
        );
        assert!(!calls.iter().any(|call| call == "build"), "{calls:?}");
        assert_eq!(runtime.resolution_deadlines.borrow().len(), 2);

        task.set_offline_images(true);
        let offline = PrebuiltWitness::default();
        crate::execution::task::image::prepare_verifier_image(&offline, task, "")
            .unwrap()
            .unwrap();
        let calls = offline.calls.borrow();
        assert!(calls.iter().any(|call| call == &format!("lookup:{pin}")));
        assert!(!calls.iter().any(|call| call == &resolution));
    }

    #[test]
    fn openlab_independent_verifier_offline_misses_use_exact_pin_remedy() {
        for (environment, has_build_context) in [
            (
                "docker_image = 'registry.example/verifier:latest'\nnetwork_mode = 'no-network'\n",
                false,
            ),
            ("network_mode = 'no-network'\n", true),
        ] {
            let (root, config) = crate::execution::task::openlab::tests::live_fixture();
            let package_path = root.path().join("tasks/live-agent/task.toml");
            let mut package = std::fs::read_to_string(&package_path).unwrap();
            package.push_str(&format!("\n[verifier.environment]\n{environment}"));
            std::fs::write(&package_path, package).unwrap();
            if has_build_context {
                std::fs::write(
                    root.path().join("tasks/live-agent/tests/Dockerfile"),
                    "FROM alpine:3.20\n",
                )
                .unwrap();
            }
            let imported = HarborImporter::new(&NativeSourceAcquirer)
                .import(
                    &HarborSource::local(root.path().join("tasks/live-agent").to_string_lossy())
                        .unwrap(),
                )
                .unwrap();
            crate::execution::task::openlab::tests::edit_descriptor(root.path(), |value| {
                value["tasks"][1]["verifier"]["digest"] =
                    toml::Value::String(imported.package.verifier().to_owned());
            });
            let mut bound = crate::execution::task::openlab::bind(&config, Path::new("/")).unwrap();
            let task = &mut bound.tasks[0];
            assert!(task.verifier.as_ref().unwrap().definition.is_some());
            task.set_offline_images(true);
            let runtime = PrebuiltWitness::default();
            *runtime.local_lookup.borrow_mut() = Some(Ok(None));
            let error = crate::execution::task::image::prepare_verifier_image(&runtime, task, "")
                .unwrap_err();
            assert!(error.to_string().contains("exact descriptor pin"));
            assert!(!error.to_string().contains("eval images"));
            let calls = runtime.calls.borrow();
            assert!(calls.iter().any(|call| call.starts_with("lookup:")));
            if has_build_context {
                assert_eq!(calls.first(), Some(&"platform".to_owned()));
            }
        }
    }

    /// Harbor's `[environment].build_timeout_sec` (enforced as the trial's
    /// whole environment-start umbrella) is the image
    /// build budget on the plain-Dockerfile path: the authored value when
    /// present, the 600 s Harbor default when not, and a bound
    /// timeout-multiplier override above both. Base-image pre-pulls share the
    /// budget, so the build receives what remains of it.
    #[test]
    fn plain_dockerfile_build_enforces_authored_build_timeout_or_harbor_default() {
        // The fixture carries no Dockerfile base references, so preparation
        // consumes only instants of the budget; the slack absorbs that
        // elapsed time while still rejecting any fixed fallback value.
        const PREPARATION_SLACK: Duration = Duration::from_secs(60);
        for (sections, expected) in [
            ("[environment]\nbuild_timeout_sec = 900\n", 900),
            ("[environment]\n", 600),
        ] {
            let imported = imported_with_sections(sections);
            let task = BoundHarborTask::bind_package(&imported, "fixture", None).unwrap();
            assert_eq!(
                task.advisory_environment
                    .build_timeout
                    .map(|timeout| timeout.as_secs()),
                (expected == 900).then_some(900),
                "the authored value stays recorded for the run's environment label"
            );
            let witness = PrebuiltWitness::default();
            crate::execution::task::image::build_task_image(&witness, &task, "built:fixture")
                .unwrap();
            let budget = Duration::from_secs(expected);
            let deadlines = witness.build_deadlines.borrow();
            assert!(
                matches!(
                    deadlines.as_slice(),
                    [Some(remaining)]
                        if *remaining <= budget && *remaining > budget - PREPARATION_SLACK
                ),
                "the build gets what remains of the authored/default budget, never a fixed fallback: {:?}",
                deadlines
            );
        }
        // A bound environment_build multiplier scales the authored base.
        let imported = imported_with_sections("[environment]\nbuild_timeout_sec = 900\n");
        let mut task = BoundHarborTask::bind_package(&imported, "fixture", None).unwrap();
        task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
            environment_build: Some(2.0),
            ..Default::default()
        }))
        .unwrap();
        let witness = PrebuiltWitness::default();
        crate::execution::task::image::build_task_image(&witness, &task, "built:fixture").unwrap();
        let deadlines = witness.build_deadlines.borrow();
        assert!(
            matches!(
                deadlines.as_slice(),
                [Some(remaining)]
                    if *remaining <= Duration::from_secs(1800)
                        && *remaining > Duration::from_secs(1800) - PREPARATION_SLACK
            ),
            "the scaled budget is what remains for the build: {:?}",
            deadlines
        );
    }

    #[cfg(unix)]
    #[test]
    fn prebuilt_source_selection_ignores_later_host_dockerfile_symlinks() {
        let external = tempfile::tempdir().unwrap();
        let target = external.path().join("Dockerfile");
        std::fs::write(&target, "FROM external:must-not-select\n").unwrap();
        for has_dockerfile in [false, true] {
            let imported = imported_prebuilt(has_dockerfile);
            let mut task =
                BoundHarborTask::bind_package(&imported, "prebuilt-fixture", None).unwrap();
            std::fs::create_dir_all(task.source.materialized.root().join("environment")).unwrap();
            let path = task
                .source
                .materialized
                .root()
                .join("environment/Dockerfile");
            if has_dockerfile {
                std::fs::remove_file(&path).unwrap();
            }
            std::os::unix::fs::symlink(&target, &path).unwrap();
            task.configure_compose_options(true, Vec::new()).unwrap();
            assert_eq!(task.authored_prebuilt_image().is_some(), !has_dockerfile);
        }
    }

    fn plan_of(sections: &str) -> BenchmarkExecutionPlan {
        imported_with_sections(sections)
            .package
            .execution_plan()
            .clone()
    }

    #[test]
    fn binding_carries_authored_mcp_servers_and_skills_dir_to_the_agent_inputs() {
        let imported = imported_with_sections(
            "[environment]\nworkdir = '/testbed'\nskills_dir = '/skills'\n\
             mcp_servers = [{ name = 'docs', url = 'https://mcp.example/sse' }]\n",
        );
        let task = BoundHarborTask::bind_package(&imported, "fixture-networks", None).unwrap();
        assert_eq!(task.imported(), Some(&imported));
        assert_eq!(task.inputs.skills_dir(), Some("/skills"));
        let servers = task.inputs.mcp_servers();
        assert_eq!(servers.len(), 1);
        assert_eq!(servers[0].name, "docs");
        assert_eq!(servers[0].url.as_deref(), Some("https://mcp.example/sse"));
    }

    #[test]
    fn artifact_binding_preserves_structured_metadata_overlaps_and_convention_override() {
        for explicit in [false, true] {
            let mut sections = String::from(
                "[[artifacts]]\nsource = '/work/tree'\ndestination = 'shared'\nexclude = ['*.tmp', 'cache']\n[[artifacts]]\nsource = '/other/tree'\ndestination = 'shared/nested'\n[[artifacts]]\nsource = '/work/tree'\ndestination = 'shared'\n",
            );
            if explicit {
                sections
                    .push_str("[[artifacts]]\nsource = '/logs/artifacts'\nexclude = ['private']\n");
            }
            let imported = imported_with_sections(&sections);
            let digest = imported.package.source_digest();
            let task = BoundHarborTask::bind_imported(
                &imported,
                TaskSourceIdentity {
                    name: "artifact-fixture".into(),
                    ordinal: 0,
                    dataset_name: "fixture".into(),
                    lock_sha256: "1".repeat(64),
                    selection_sha256: "2".repeat(64),
                    harbor_sha256: "3".repeat(64),
                    source_digest: digest,
                    normalized_package_digest: imported.package.identity_digest(),
                },
            )
            .unwrap();
            let declared = task.inputs.declared_artifacts();
            let authored = imported.package.execution_plan().steps()[0].artifacts();
            assert_eq!(
                declared
                    .iter()
                    .filter(|artifact| artifact.source() == "/logs/artifacts")
                    .count(),
                1
            );
            if explicit {
                assert_eq!(declared, authored);
            } else {
                assert_eq!(declared[0].source(), "/logs/artifacts");
                assert!(!declared[0].is_exact_file());
                assert_eq!(&declared[1..], authored);
            }
            let tree = declared
                .iter()
                .find(|artifact| artifact.source() == "/work/tree")
                .unwrap();
            assert_eq!(tree.destination(), Some("shared"));
            assert_eq!(tree.exclude(), ["*.tmp", "cache"]);
            assert_eq!(tree.service(), "main");
        }
    }

    #[test]
    fn image_only_binding_has_no_build_context_or_synthetic_environment() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(
            root.path().join("task.toml"),
            "[environment]\ndocker_image = 'fixture:prebuilt'\nworkdir = '/app'\n",
        )
        .unwrap();
        std::fs::write(root.path().join("instruction.md"), "Solve.").unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
            .unwrap();
        let task = BoundHarborTask::bind_package(&imported, "member", None).unwrap();
        assert_eq!(task.inputs.prebuilt_image(), Some("fixture:prebuilt"));
        assert_eq!(task.inputs.environment_context(), None);
        assert_eq!(task.inputs.environment_upload(), None);
        assert!(!task.source.materialized.root().join("environment").exists());
    }

    #[test]
    fn package_binding_preserves_punctuation_and_unicode_task_names() {
        let imported = imported_with_sections("");
        for name in ["vue.$destroy", "任 务", "a=b+@"] {
            let task = BoundHarborTask::bind_package(&imported, name, None).unwrap();
            assert_eq!(task.manifest.name, name);
        }
        for name in ["", ".", "..", "../escape", "/absolute", "a\\b", "a\nb"] {
            assert!(BoundHarborTask::bind_package(&imported, name, None).is_err());
        }
    }

    #[test]
    fn unauthored_workdir_is_pending_instead_of_assuming_a_swe_directory() {
        let imported = imported_with_sections("");
        let task = BoundHarborTask::bind_package(&imported, "member", None).unwrap();
        assert!(task.manifest.workdir.is_empty());
        assert!(task.image_workdir_pending);
        let explicit = BoundHarborTask::bind_package(&imported, "member", Some("/custom")).unwrap();
        assert_eq!(explicit.manifest.workdir, "/custom");
        assert!(!explicit.image_workdir_pending);
    }

    #[test]
    fn unauthored_workdir_defers_to_attempt_time_observation() {
        let imported = imported_with_sections("");
        let task = BoundHarborTask::bind_package(&imported, "member", None).unwrap();
        assert!(task.has_deferred_image_workdir());
        let explicit = BoundHarborTask::bind_package(&imported, "member", Some("/custom")).unwrap();
        assert!(!explicit.has_deferred_image_workdir());
        let authored = BoundHarborTask::bind_package(
            &imported_with_sections("[environment]\nworkdir = '/app'\n"),
            "member",
            None,
        )
        .unwrap();
        assert!(!authored.has_deferred_image_workdir());
    }

    #[test]
    fn compose_topology_workdir_cannot_defer() {
        let imported = imported_with_files(
            "",
            &[(
                "environment/docker-compose.yaml",
                "services:\n  main:\n    build: .\n",
            )],
        );
        let task = BoundHarborTask::bind_package(&imported, "member", None).unwrap();
        assert!(task.topology().is_some());
        assert!(task.image_workdir_pending);
        assert!(!task.has_deferred_image_workdir());
        // The Compose build happens inside the admitted task open, so no
        // provisioned image exists to inspect beforehand.
        assert!(
            crate::execution::task::image::workdir::resolve_deferred(
                &task,
                None,
                "topology-source:fixture"
            )
            .is_err()
        );
    }

    #[test]
    fn v2_binding_uses_acquired_ordinals_not_full_membership_positions() {
        use crate::model::wire::dataset::{
            AcquiredDatasetMember, DatasetLockV2, DatasetProvenance, DatasetRelease,
            DatasetReleaseMember, DatasetTaskSource,
        };
        let imported = imported_with_sections("[environment]\nworkdir = '/workspace'\n");
        let release = DatasetRelease::new(
            "fixture".into(),
            "1".into(),
            DatasetProvenance::Hub {
                service: "https://example.invalid".into(),
            },
            ["unacquired", "selected"]
                .into_iter()
                .enumerate()
                .map(|(ordinal, name)| DatasetReleaseMember {
                    ordinal: ordinal as u32,
                    name: name.into(),
                    root_filter_name: None,
                    source: DatasetTaskSource::Git {
                        url: "https://example.invalid/tasks".into(),
                        commit: "a".repeat(40),
                        path: name.into(),
                    },
                })
                .collect(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let selection = release.select_ordinals(&[1], None).unwrap();
        let lock = DatasetLockV2::new(
            release,
            selection,
            vec![AcquiredDatasetMember {
                ordinal: 1,
                name: "selected".into(),
                harbor_sha256: "b".repeat(64),
                source_digest: imported.report.source_digest.clone(),
                normalized_package_digest: imported.report.normalized_digest.clone(),
            }],
        )
        .unwrap();
        let bound = BoundHarborTask::bind_v2(&imported, &lock, 1).unwrap();
        assert_eq!(bound.manifest.workdir, "/workspace");
        assert!(matches!(
            BoundHarborTask::bind_v2(&imported, &lock, 0),
            Err(HarborTaskBindError::UnknownMember(0))
        ));
    }

    #[test]
    fn task_healthcheck_is_retained_for_agent_and_fresh_verifier_readiness() {
        for sections in [
            "[environment.healthcheck]\ncommand = ['sh', '-c', 'private-healthcheck-canary']\n",
            "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment.healthcheck]\ncommand = ['sh', '-c', 'private-healthcheck-canary']\n",
        ] {
            let imported = imported_with_sections(sections);
            let digest = imported.package.source_digest();
            let task = BoundHarborTask::bind_imported(
                &imported,
                TaskSourceIdentity {
                    name: "healthcheck-fixture".to_owned(),
                    ordinal: 0,
                    dataset_name: "fixture".to_owned(),
                    lock_sha256: "1".repeat(64),
                    selection_sha256: "2".repeat(64),
                    harbor_sha256: "3".repeat(64),
                    source_digest: digest,
                    normalized_package_digest: imported.package.identity_digest(),
                },
            )
            .expect("authored readiness reaches the shared trial lifecycle");
            let check = if sections.starts_with("[environment") {
                task.agent_readiness()
            } else {
                task.verifier_readiness()
            }
            .and_then(|environment| environment.healthcheck())
            .unwrap();
            assert_eq!(check.command(), ["sh", "-c", "private-healthcheck-canary"]);
            assert!(!format!("{task:?}").contains("private-healthcheck-canary"));
        }
    }

    fn networks(sections: &str) -> Result<(PhaseNetwork, PhaseNetwork), &'static str> {
        authored_phase_networks(&plan_of(sections))
    }

    #[test]
    fn an_unauthored_task_runs_both_phases_on_harbors_public_default() {
        assert_eq!(
            networks(""),
            Ok((PhaseNetwork::Public, PhaseNetwork::Public))
        );
    }

    #[test]
    fn phase_networks_follow_the_authored_policy_and_its_inheritance() {
        // The environment baseline reaches both phases.
        assert_eq!(
            networks("[environment]\nnetwork_mode = \"no-network\"\n"),
            Ok((PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork))
        );
        // Harbor's deprecated flag means the same.
        assert_eq!(
            networks("[environment]\nallow_internet = false\n"),
            Ok((PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork))
        );
        // An explicit phase policy equal to its environment's is no
        // transition.
        assert_eq!(
            networks("[agent]\nnetwork_mode = \"public\"\n[verifier]\nnetwork_mode = \"public\"\n"),
            Ok((PhaseNetwork::Public, PhaseNetwork::Public))
        );
        // A separate verifier environment carries its own baseline: the
        // agent and verifier containers each run theirs.
        assert_eq!(
            networks(
                "[verifier]\nenvironment_mode = \"separate\"\n[verifier.environment]\n\
                 network_mode = \"no-network\"\n"
            ),
            Ok((PhaseNetwork::Public, PhaseNetwork::NoNetwork))
        );
    }

    #[test]
    fn plans_off_harbors_public_posture_are_refused_rather_than_widened_or_narrowed() {
        for sections in [
            // Allowlist phases: no enforcement on eval run.
            "[environment]\nnetwork_mode = \"allowlist\"\nallowed_hosts = [\"pypi.org\"]\n",
            "[agent]\nnetwork_mode = \"allowlist\"\nallowed_hosts = [\"pypi.org\"]\n",
            "[verifier]\nnetwork_mode = \"allowlist\"\nallowed_hosts = [\"pypi.org\"]\n",
            // A phase that changes its container's network: the agent phase
            // off its environment, or the verifier phase off its environment.
            "[agent]\nnetwork_mode = \"no-network\"\n",
            "[environment]\nnetwork_mode = \"no-network\"\n[agent]\nnetwork_mode = \"public\"\n",
            "[verifier]\nnetwork_mode = \"no-network\"\n",
            "[environment]\nnetwork_mode = \"no-network\"\n[verifier]\nnetwork_mode = \"public\"\n",
        ] {
            let plan = plan_of(sections);
            assert!(!plan.runs_on_harbor_public_posture(), "{sections}");
            assert_eq!(
                authored_phase_networks(&plan),
                Err(UNSUPPORTED_NETWORKS),
                "{sections}"
            );
        }
    }

    #[test]
    fn offline_plans_are_admitted_beside_the_shared_public_predicate() {
        assert!(plan_of("").runs_on_harbor_public_posture());
        let offline = plan_of("[environment]\nnetwork_mode = \"no-network\"\n");
        assert!(!offline.runs_on_harbor_public_posture());
        assert!(authored_phase_networks(&offline).is_ok());
    }

    #[test]
    fn phase_network_labels_are_harbors_policy_names() {
        assert_eq!(PhaseNetwork::Public.label(), "public");
        assert_eq!(PhaseNetwork::NoNetwork.label(), "no-network");
    }

    /// A standard task directory that admits a keyless binding (declared
    /// public environment and agent networks, no OpenAI environment).
    fn public_task() -> (tempfile::TempDir, ImportedTask) {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("environment")).unwrap();
        std::fs::create_dir_all(root.path().join("tests")).unwrap();
        for (path, content) in [
            (
                "task.toml",
                "schema_version = \"1.0\"\n[task]\nname = \"keyless-admission\"\n\
                 [environment]\nworkdir = \"/testbed\"\nnetwork = \"public\"\n\
                 [agent]\nnetwork = \"public\"\ntimeout_sec = 3.0\n[verifier]\ntimeout_sec = 3.0\n",
            ),
            ("instruction.md", "Solve the task."),
            ("environment/Dockerfile", "FROM scratch\n"),
            ("tests/test.sh", "exit 0\n"),
        ] {
            std::fs::write(root.path().join(path), content).unwrap();
        }
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
            .unwrap();
        (root, imported)
    }

    fn synthetic(source_digest: ArtifactDigest) -> BoundHarborTask {
        let root = tempfile::tempdir().unwrap();
        BoundHarborTask::synthetic(
            TaskManifest {
                name: "member".to_owned(),
                ordinal: 0,
                dataset_name: "dataset".to_owned(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: source_digest.clone(),
                normalized_package_digest: source_digest,
                workdir: "/testbed".to_owned(),
                user: None,
                verifier_user: None,
                environment: BTreeMap::new(),
                verifier_environment: BTreeMap::new(),
                resources: None,
                agent_network: PhaseNetwork::Public,
                verifier_network: PhaseNetwork::Public,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "Solve the task.",
            root,
        )
    }

    #[test]
    fn compose_build_multiplier_uses_authored_base_without_touching_unrelated_phases() {
        let mut task = synthetic(ArtifactDigest::from_bytes(b"compose-timeout"));
        assert!(task.imported().is_none());
        task.compose_project = Some(ComposeProjectPlan {
            definition_path: "environment/docker-compose.yaml".into(),
            services: std::collections::BTreeSet::from([ComposeServiceName::main()]),
            build_timeout: Duration::from_secs(1200),
            startup_timeout: Some(Duration::from_secs(120)),
        });
        Arc::get_mut(&mut task.source).unwrap().compose_document = Some(Arc::from(
            b"services:\n  main:\n    image: alpine:3.20\n".as_slice(),
        ));
        task.configure_compose_options(false, Vec::new()).unwrap();
        task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
            agent: Some(2.0),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(task.environment_build_timeout(), None);
        assert_eq!(task.provider_setup_timeout(), None);
        assert_eq!(
            task.topology().unwrap().topology.project.build_timeout,
            Duration::from_secs(1200)
        );
        task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
            environment_build: Some(2.0),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(
            task.environment_build_timeout(),
            Some(Duration::from_secs(2400))
        );
        assert_eq!(
            task.compose_project.as_ref().unwrap().build_timeout,
            Duration::from_secs(1200)
        );
        task.configure_compose_options(false, Vec::new()).unwrap();
        assert_eq!(
            task.topology().unwrap().topology.project.build_timeout,
            Duration::from_secs(2400)
        );
        task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
            general: Some(2.0),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(
            task.topology().unwrap().topology.project.build_timeout,
            Duration::from_secs(2400)
        );
    }

    #[test]
    fn phase_multipliers_resolve_budgets_without_changing_authored_provenance() {
        let mut task = synthetic(ArtifactDigest::from_bytes(b"timeout-fixture"));
        task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
            general: Some(2.0),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(task.verifier_timeout(), Some(Duration::from_secs(1200)));
        task.manifest.agent_timeout = Some(Duration::from_secs(10));
        task.manifest.verifier_timeout = Some(Duration::from_secs(20));
        task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
            general: Some(2.0),
            verifier: Some(3.0),
            agent_setup: Some(0.5),
            environment_build: Some(4.0),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(
            task.manifest.verifier_timeout,
            Some(Duration::from_secs(20))
        );
        assert_eq!(task.verifier_timeout(), Some(Duration::from_secs(60)));
        assert_eq!(
            task.provider_setup_timeout(),
            Some(Duration::from_secs(180))
        );
        assert_eq!(
            task.environment_build_timeout(),
            Some(Duration::from_secs(2400))
        );
    }

    #[test]
    fn nonpositive_phase_factors_retain_explicit_zero_allowances() {
        for factor in [0.0, -2.0] {
            let mut task = synthetic(ArtifactDigest::from_bytes(b"expired-phase-fixture"));
            task.bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
                general: Some(3.0),
                agent: Some(factor),
                verifier: Some(factor),
                agent_setup: Some(factor),
                environment_build: Some(factor),
            }))
            .unwrap();
            assert_eq!(task.manifest.agent_timeout, None);
            assert_eq!(task.verifier_timeout(), Some(Duration::ZERO));
            assert_eq!(task.provider_setup_timeout(), Some(Duration::ZERO));
            assert_eq!(task.environment_build_timeout(), Some(Duration::ZERO));
        }
    }

    #[test]
    fn task_variables_resolve_privately_with_phase_overrides_and_unset_defaults() {
        let imported = imported_with_sections(
            "[environment.env]\nMODE = '${MODE:-safe}'\nEMPTY = '${EMPTY:-fallback}'\n[agent.env]\nIGNORED = '${SHOULD_NOT_RESOLVE}'\n[verifier.env]\nMODE = '${VERIFY_MODE:-verify}'\n",
        );
        // Binding/publication needs no host variable values.
        let mut task = BoundHarborTask::bind_package(&imported, "env-task", None).unwrap();
        assert!(task.manifest.environment.is_empty());
        assert!(task.manifest.verifier_environment.is_empty());
        let mut config: crate::capture::run_config::EvalRunConfig =
            serde_json::from_value(serde_json::json!({
                "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"fixture"},
                "agent":{"kind":"native","preset":"echo","env":{"ONLY_AGENT":"${ADMITTED}"}},
                "verifier":{"env":{"ONLY_VERIFIER":"literal"}}
            }))
            .unwrap();
        config
            .task_environment
            .insert("ADMITTED".into(), SecretValue::new("private-task-canary"));
        let manifest = format!("{:?}", task.manifest);
        task.resolve_task_environment(&config, |name| {
            assert_ne!(name, "ADMITTED");
            assert_ne!(name, "SHOULD_NOT_RESOLVE");
            (name == "EMPTY").then(String::new)
        })
        .unwrap();
        assert!(!task.agent_environment_values().contains_key("IGNORED"));
        assert!(!task.verifier_environment_values().contains_key("IGNORED"));
        assert_eq!(task.agent_environment_values()["MODE"].exposed(), "safe");
        assert_eq!(task.agent_environment_values()["EMPTY"].exposed(), "");
        assert_eq!(
            task.agent_environment_values()["ONLY_AGENT"].exposed(),
            "private-task-canary"
        );
        assert_eq!(
            task.verifier_environment_values()["MODE"].exposed(),
            "verify"
        );
        assert_eq!(
            task.verifier_environment_values()["ONLY_VERIFIER"].exposed(),
            "literal"
        );
        assert!(
            !task
                .verifier_environment_values()
                .contains_key("ONLY_AGENT")
        );
        assert_eq!(format!("{:?}", task.manifest), manifest);
        assert!(!format!("{task:?}{config:?}").contains("private-task-canary"));
        assert!(
            !serde_json::to_string(&config)
                .unwrap()
                .contains("private-task-canary")
        );
        let previous = task.agent_environment_values()["MODE"].exposed().to_owned();
        config
            .verifier
            .env
            .insert("MISSING".into(), "${UNAVAILABLE}".into());
        assert!(task.resolve_task_environment(&config, |_| None).is_err());
        assert_eq!(task.agent_environment_values()["MODE"].exposed(), previous);
    }

    #[test]
    fn verification_pass_environment_skips_agent_only_private_bindings() {
        let imported = imported_with_sections(
            "[environment.env]\nBOOT = '${BOOT}'\n[verifier.env]\nAUTHORED = '${VERIFY_AUTHORED}'\n",
        );
        let mut task = BoundHarborTask::bind_package(&imported, "verify-env-task", None).unwrap();
        let mut config: crate::capture::run_config::EvalRunConfig =
            serde_json::from_value(serde_json::json!({
                "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"fixture"},
                "agent":{"kind":"native","preset":"echo","env":{"AGENT_ONLY":"${NEVER_READ}"}},
                "verifier":{"env":{"OVERRIDE":"${VERIFY_HOST}"}}
            }))
            .unwrap();
        config.task_environment.insert(
            "VERIFY_HOST".into(),
            SecretValue::new("private-verifier-canary"),
        );
        let mut full_reads = Vec::new();
        assert!(
            crate::execution::task::environment::prepare_task_environment(
                &imported,
                0,
                &config,
                |name| {
                    full_reads.push(name.to_owned());
                    (name != "NEVER_READ").then(|| "required-shared-value".into())
                }
            )
            .is_err()
        );
        assert!(full_reads.iter().any(|name| name == "NEVER_READ"));
        let mut reads = Vec::new();
        let resolved = crate::execution::task::environment::prepare_verifier_environment(
            &imported,
            0,
            &config,
            |name| {
                reads.push(name.to_owned());
                assert_ne!(name, "NEVER_READ");
                assert_ne!(name, "VERIFY_HOST");
                match name {
                    "BOOT" => Some("shared-startup".into()),
                    "VERIFY_AUTHORED" => Some("verifier-authored".into()),
                    _ => None,
                }
            },
        )
        .unwrap();
        assert!(resolved.has_opaque_inputs());
        task.install_task_environment(resolved).unwrap();
        assert!(task.agent_environment_values().is_empty());
        assert!(task.agent_readiness_values.is_empty());
        assert_eq!(
            task.verifier_environment_values()["BOOT"].exposed(),
            "shared-startup"
        );
        assert_eq!(
            task.verifier_readiness_values["BOOT"].exposed(),
            "shared-startup"
        );
        assert_eq!(
            task.verifier_environment_values()["AUTHORED"].exposed(),
            "verifier-authored"
        );
        assert_eq!(
            task.verifier_environment_values()["OVERRIDE"].exposed(),
            "private-verifier-canary"
        );
        assert_eq!(reads.iter().filter(|name| *name == "BOOT").count(), 2);
        assert!(!format!("{task:?}{config:?}").contains("private-verifier-canary"));
        let foreign = imported_with_sections("[environment.env]\nOTHER = 'literal'\n");
        let foreign = crate::execution::task::environment::prepare_verifier_environment(
            &foreign,
            0,
            &config,
            |_| None,
        )
        .unwrap();
        assert!(task.install_task_environment(foreign).is_err());
        assert_eq!(
            task.verifier_environment_values()["OVERRIDE"].exposed(),
            "private-verifier-canary"
        );
    }

    #[test]
    fn retained_task_environment_installs_once_with_private_scope() {
        let imported = imported_with_sections(
            "[environment.env]\nMODE = '${MODE:-safe}'\nEMPTY = '${EMPTY:-fallback}'\n[agent.env]\nIGNORED = '${SHOULD_NOT_RESOLVE}'\n[verifier.env]\nMODE = '${VERIFY_MODE:-verify}'\n",
        );
        // Binding/publication needs no host variable values.
        let mut task = BoundHarborTask::bind_package(&imported, "env-task", None).unwrap();
        assert!(task.manifest.environment.is_empty());
        assert!(task.manifest.verifier_environment.is_empty());
        let mut config: crate::capture::run_config::EvalRunConfig =
            serde_json::from_value(serde_json::json!({
                "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"fixture"},
                "agent":{"kind":"native","preset":"echo","env":{"ONLY_AGENT":"${ADMITTED}"}},
                "verifier":{"env":{"ONLY_VERIFIER":"literal"}}
            }))
            .unwrap();
        config
            .task_environment
            .insert("ADMITTED".into(), SecretValue::new("private-task-canary"));
        let manifest = format!("{:?}", task.manifest);
        let mut reads = Vec::new();
        let resolved = crate::execution::task::environment::prepare_task_environment(
            &imported,
            0,
            &config,
            |name| {
                reads.push(name.to_owned());
                assert_ne!(name, "ADMITTED");
                assert_ne!(name, "SHOULD_NOT_RESOLVE");
                (name == "EMPTY").then(String::new)
            },
        )
        .unwrap();
        assert!(resolved.has_opaque_inputs());
        let reads_before_install = reads.clone();
        task.install_task_environment(resolved).unwrap();
        assert_eq!(reads, reads_before_install);
        assert!(!task.agent_environment_values().contains_key("IGNORED"));
        assert!(!task.verifier_environment_values().contains_key("IGNORED"));
        assert_eq!(task.agent_environment_values()["MODE"].exposed(), "safe");
        assert_eq!(task.agent_environment_values()["EMPTY"].exposed(), "");
        assert_eq!(
            task.agent_environment_values()["ONLY_AGENT"].exposed(),
            "private-task-canary"
        );
        assert_eq!(
            task.verifier_environment_values()["MODE"].exposed(),
            "verify"
        );
        assert_eq!(
            task.verifier_environment_values()["ONLY_VERIFIER"].exposed(),
            "literal"
        );
        assert!(
            !task
                .verifier_environment_values()
                .contains_key("ONLY_AGENT")
        );
        assert_eq!(format!("{:?}", task.manifest), manifest);
        assert!(!format!("{task:?}{config:?}").contains("private-task-canary"));
        assert!(
            !serde_json::to_string(&config)
                .unwrap()
                .contains("private-task-canary")
        );
        let previous = task.agent_environment_values()["MODE"].exposed().to_owned();
        config
            .verifier
            .env
            .insert("MISSING".into(), "${UNAVAILABLE}".into());
        assert!(task.resolve_task_environment(&config, |_| None).is_err());
        assert_eq!(task.agent_environment_values()["MODE"].exposed(), previous);
        let foreign = imported_with_sections("[environment.env]\nDIFFERENT = 'package'\n");
        let resolved = crate::execution::task::environment::prepare_task_environment(
            &foreign,
            0,
            &config,
            |_| Some("other".into()),
        )
        .unwrap();
        let before = (
            task.agent_environment_values.clone(),
            task.verifier_environment_values.clone(),
            task.agent_readiness_values.clone(),
            task.verifier_readiness_values.clone(),
            task.output_redactions.clone(),
        );
        assert!(task.install_task_environment(resolved).is_err());
        assert_eq!(
            before,
            (
                task.agent_environment_values.clone(),
                task.verifier_environment_values.clone(),
                task.agent_readiness_values.clone(),
                task.verifier_readiness_values.clone(),
                task.output_redactions.clone()
            )
        );
    }

    #[test]
    fn retained_environment_preserves_four_role_reads_and_atomic_failures() {
        let imported = imported_with_sections(
            "[environment.env]\nMODE = '${MODE:-safe}'\nEMPTY = '${EMPTY:-fallback}'\n[agent.env]\nIGNORED = '${SHOULD_NOT_RESOLVE}'\n[verifier.env]\nMODE = '${VERIFY_MODE:-verify}'\n",
        );
        // Binding/publication needs no host variable values.
        let mut task = BoundHarborTask::bind_package(&imported, "env-task", None).unwrap();
        assert!(task.manifest.environment.is_empty());
        assert!(task.manifest.verifier_environment.is_empty());
        let config: crate::capture::run_config::EvalRunConfig =
            serde_json::from_value(serde_json::json!({
                "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"fixture"},
                "agent":{"kind":"native","preset":"echo","env":{"ONLY_AGENT":"${ADMITTED}"}},
                "verifier":{"env":{"ONLY_VERIFIER":"literal"}}
            }))
            .unwrap();

        let binding = BTreeMap::from([(
            "VALUE".to_owned(),
            crate::model::wire::plan::EnvBinding::parse("${ROLE}").unwrap(),
        )]);
        let empty = BTreeMap::new();
        let mut reads = 0;
        let resolved = crate::execution::task::environment::resolve_bindings(
            crate::execution::task::environment::EnvironmentBindingViews {
                package_identity: Some(imported.package.identity_digest()),
                step_ordinal: 0,
                agent: &binding,
                verifier: &binding,
                agent_readiness: Some(&binding),
                verifier_readiness: Some(&binding),
            },
            &empty,
            &empty,
            |_| {
                reads += 1;
                Some(format!("role-{reads}"))
            },
        )
        .unwrap();
        assert_eq!(reads, 4);
        assert!(resolved.has_opaque_inputs());
        task.install_task_environment(resolved).unwrap();
        assert_eq!(task.agent_environment_values["VALUE"].exposed(), "role-1");
        assert_eq!(
            task.verifier_environment_values["VALUE"].exposed(),
            "role-2"
        );
        assert_eq!(task.agent_readiness_values["VALUE"].exposed(), "role-3");
        assert_eq!(task.verifier_readiness_values["VALUE"].exposed(), "role-4");
        let before = (
            task.agent_environment_values.clone(),
            task.verifier_environment_values.clone(),
            task.agent_readiness_values.clone(),
            task.verifier_readiness_values.clone(),
            task.output_redactions.clone(),
        );
        for failed_role in 1..=4 {
            let mut reads = 0;
            let result = crate::execution::task::environment::resolve_bindings(
                crate::execution::task::environment::EnvironmentBindingViews {
                    package_identity: Some(imported.package.identity_digest()),
                    step_ordinal: 0,
                    agent: &binding,
                    verifier: &binding,
                    agent_readiness: Some(&binding),
                    verifier_readiness: Some(&binding),
                },
                &empty,
                &empty,
                |_| {
                    reads += 1;
                    (reads != failed_role).then(|| "replacement".into())
                },
            );
            assert!(result.is_err());
            assert_eq!(reads, failed_role);
            assert_eq!(
                before,
                (
                    task.agent_environment_values.clone(),
                    task.verifier_environment_values.clone(),
                    task.agent_readiness_values.clone(),
                    task.verifier_readiness_values.clone(),
                    task.output_redactions.clone()
                )
            );
        }
        // Empty host resolutions remain opaque even when no redaction entry exists.
        let no_bindings = BTreeMap::new();
        let resolve = |overrides: &BTreeMap<String, String>, host: Option<String>| {
            crate::execution::task::environment::resolve_bindings(
                crate::execution::task::environment::EnvironmentBindingViews {
                    package_identity: None,
                    step_ordinal: 0,
                    agent: &binding,
                    verifier: &no_bindings,
                    agent_readiness: None,
                    verifier_readiness: None,
                },
                overrides,
                &empty,
                |_| host.clone(),
            )
        };
        let snapshot = resolve(&empty, Some(String::new())).unwrap();
        assert!(snapshot.has_opaque_inputs());
        assert!(snapshot.into_parts(0, None).unwrap().output_redactions[0].is_empty());
        let overrides = BTreeMap::from([("VALUE".into(), String::new())]);
        assert!(resolve(&overrides, None).unwrap().has_opaque_inputs());
        let fallback = imported_with_sections("[environment.env]\nVALUE = '${ROLE:-authored}'\n");
        let mut authored_config = config;
        authored_config.agent.env.clear();
        authored_config.verifier.env.clear();
        assert!(
            !crate::execution::task::environment::prepare_task_environment(
                &fallback,
                0,
                &authored_config,
                |_| None
            )
            .unwrap()
            .has_opaque_inputs()
        );
    }

    fn endpoint() -> KeylessExternalDriverEndpoint {
        KeylessExternalDriverEndpoint::parse("http://keyless.invalid:8000/v1".to_owned()).unwrap()
    }

    /// The admission is pinned to the member it was granted for: the same
    /// source digest binds the endpoint; any other member's refuses and
    /// leaves the agent on the request plane.
    #[test]
    fn a_keyless_admission_binds_only_its_own_member() {
        let (_root, imported) = public_task();

        let mut own = synthetic(imported.package.source_digest());
        own.bind_keyless_endpoint(admit_task(&imported).unwrap(), &endpoint())
            .expect("the admitted member binds");
        assert_eq!(
            own.inputs.endpoint(),
            &AgentEndpoint::KeylessUrl {
                base_url: "http://keyless.invalid:8000/v1".to_owned()
            }
        );

        let mut other = synthetic(ArtifactDigest::from_bytes(b"another member"));
        let error = other
            .bind_keyless_endpoint(admit_task(&imported).unwrap(), &endpoint())
            .expect_err("another member's admission is refused");
        assert!(
            matches!(
                &error,
                HarborTaskBindError::Unsupported { reason, .. }
                    if reason == "the keyless admission was granted to a different task"
            ),
            "{error}"
        );
        assert_eq!(other.inputs.endpoint(), &AgentEndpoint::RequestPlane);

        // Defense in depth beside the admission: the agent container must
        // run a public network for the endpoint to be reachable at all.
        let mut offline = synthetic(imported.package.source_digest());
        offline.manifest.agent_network = PhaseNetwork::NoNetwork;
        let error = offline
            .bind_keyless_endpoint(admit_task(&imported).unwrap(), &endpoint())
            .expect_err("a non-public agent network is refused");
        assert!(
            error.to_string().contains("public agent network"),
            "{error}"
        );
        assert_eq!(offline.inputs.endpoint(), &AgentEndpoint::RequestPlane);
    }
    fn multi_step_task_root(
        temporary: &tempfile::TempDir,
        has_separate_verifiers: bool,
    ) -> std::path::PathBuf {
        let task_root = temporary.path().join("multi-step-task");
        std::fs::create_dir_all(task_root.join("environment")).unwrap();
        std::fs::create_dir_all(task_root.join("tests")).unwrap();
        std::fs::create_dir_all(task_root.join("steps/one")).unwrap();
        std::fs::create_dir_all(task_root.join("steps/two/tests")).unwrap();
        let verifier_one = if has_separate_verifiers {
            "[steps.verifier]\nenvironment_mode = 'separate'\ntimeout_sec = 5\nuser = 'first-grader'\n[steps.verifier.environment]\ndocker_image = 'first:checker'\nworkdir = '/first'\ncpus = 1\nstorage_mb = 11\n[steps.verifier.environment.env]\nREADY = 'first-ready'\n"
        } else {
            "[steps.verifier]\ntimeout_sec = 5\nuser = 'first-grader'\n"
        };
        let verifier_two = if has_separate_verifiers {
            "[steps.verifier]\nenvironment_mode = 'separate'\ntimeout_sec = 9\nuser = 'second-grader'\n[steps.verifier.environment]\ndocker_image = 'second:checker'\nworkdir = '/second'\ncpus = 2\nstorage_mb = 22\n[steps.verifier.environment.env]\nREADY = 'second-ready'\n"
        } else {
            "[steps.verifier]\ntimeout_sec = 9\nuser = 'second-grader'\n"
        };
        std::fs::write(
            task_root.join("task.toml"),
            format!(
                r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
artifacts = ["/work/result.txt"]

[task]
name = "example/multi-step-runtime"

[environment]
workdir = "/work"
[environment.env]
BASE = "root"
[agent]
user = "task-agent"
timeout_sec = 17
[[steps]]
name = "one"
artifacts = ["/work/one.txt"]
[steps.agent]
user = "step-agent"
timeout_sec = 3

{verifier_one}
[steps.verifier.env]
SELECTED = "first"
[[steps]]
name = "two"
artifacts = ["/work/two.txt"]

{verifier_two}
[steps.verifier.env]
SELECTED = "second""#,
            ),
        )
        .unwrap();
        std::fs::write(task_root.join("instruction.md"), "Top-level instruction.\n").unwrap();
        std::fs::write(task_root.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
        std::fs::write(task_root.join("tests/test.sh"), "exit 0\n").unwrap();
        std::fs::write(
            task_root.join("steps/one/instruction.md"),
            "First instruction.\n",
        )
        .unwrap();
        std::fs::write(
            task_root.join("steps/two/instruction.md"),
            "Second instruction.\n",
        )
        .unwrap();
        std::fs::write(task_root.join("steps/two/tests/test.sh"), "exit 0\n").unwrap();
        for (name, text) in [
            ("tests/helpers.sh", "root-helper"),
            ("solution/solve.sh", "root-solution-must-not-fallback"),
            ("steps/one/solution/solve.sh", "first-solution"),
            ("steps/two/tests/helpers.sh", "second-helper"),
        ] {
            let path = task_root.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        if has_separate_verifiers {
            std::fs::write(
                task_root.join("tests/Dockerfile"),
                "FROM first:private-checker\n",
            )
            .unwrap();
            std::fs::write(
                task_root.join("steps/two/tests/Dockerfile"),
                "FROM second:private-checker\n",
            )
            .unwrap();
        }
        task_root
    }

    fn prepared_multi_step_bindings() -> Vec<BoundHarborTask> {
        let temporary = tempfile::tempdir().unwrap();
        let root = multi_step_task_root(&temporary, true);
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.to_string_lossy()).unwrap())
            .unwrap();
        assert!(BoundHarborTask::bind_package(&imported, "prepared", None).is_err());
        assert!(BoundHarborTask::bind_package_program(&imported, "prepared", None).is_err());
        let source = OriginalHarborTask::materialize(imported.clone()).unwrap();
        let first = source
            .bind_step(
                TaskSourceIdentity::from_package(&imported, "prepared"),
                0,
                None,
            )
            .unwrap();
        let mut bindings = first.into_program_bindings().unwrap();
        let config = serde_json::from_value(serde_json::json!({
            "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"fixture"},
            "agent":{"kind":"native","preset":"echo","env":{"TOKEN":"${PRIVATE}"}}
        }))
        .unwrap();
        let mut reads = 0;
        for (ordinal, binding) in bindings.iter_mut().enumerate() {
            let prepared = crate::execution::task::environment::prepare_task_environment(
                &imported,
                ordinal,
                &config,
                |name| {
                    reads += 1;
                    assert_eq!(name, "PRIVATE");
                    Some(format!("private-{ordinal}"))
                },
            )
            .unwrap();
            binding.install_task_environment(prepared).unwrap();
            binding
                .bind_timeout_multipliers(Some(crate::capture::run_config::TimeoutMultipliers {
                    verifier: Some(2.0),
                    agent_setup: Some(3.0),
                    ..Default::default()
                }))
                .unwrap();
            binding.inputs.set_provider_environment(
                ExternalAgentProvider::Codex,
                Some(format!("pin-{ordinal}")),
                BTreeMap::from([("SELECTED_PROVIDER".into(), format!("provider-{ordinal}"))]),
                BTreeMap::from([(
                    "PROVIDER_TOKEN".into(),
                    SecretValue::new(format!("provider-secret-{ordinal}")),
                )]),
                vec![SecretValue::new(format!("control-{ordinal}"))],
            );
            binding.image = crate::execution::task::image::TaskImage::Prepared(
                crate::execution::task::image::PreparedImage {
                    image_id: format!("image-{ordinal}"),
                    entry_sha256: format!("entry-{ordinal}"),
                    uv_is_proven: false,
                    emulation: None,
                },
            );
            let verifier = binding.verifier.as_mut().unwrap();
            verifier.image = Some(crate::execution::task::image::PreparedVerifierImage {
                source_digest: verifier.source_digest.clone(),
                entry_sha256: format!("entry-{ordinal}"),
                uv_is_proven: false,
                image_id: format!("verifier-{ordinal}"),
                image_selection: None,
                compose_cache_observation: None,
                workdir: verifier.workdir.clone().unwrap(),
                emulation: None,
            });
        }
        assert_eq!(reads, 2);
        bindings
    }

    #[test]
    fn preparation_expansion_preserves_workdir_override_provenance() {
        let temporary = tempfile::tempdir().unwrap();
        let root = multi_step_task_root(&temporary, true);
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.to_string_lossy()).unwrap())
            .unwrap();
        let original = OriginalHarborTask::materialize(imported.clone()).unwrap();
        for workdir_override in [None, Some("/operator")] {
            let first = original
                .bind_step(
                    TaskSourceIdentity::from_package(&imported, "prepared"),
                    0,
                    workdir_override,
                )
                .unwrap();
            let bindings = first.into_program_bindings().unwrap();
            for (ordinal, binding) in bindings.iter().enumerate() {
                assert!(Arc::ptr_eq(&original, &binding.source));
                assert_eq!(binding.step_ordinal(), ordinal);
                assert_eq!(binding.workdir_override.as_deref(), workdir_override);
                assert_eq!(
                    binding.manifest.workdir,
                    workdir_override.unwrap_or("/work")
                );
            }
        }
    }

    #[test]
    fn prepared_program_retains_actual_selected_private_and_image_facts() {
        let bindings = prepared_multi_step_bindings();
        let original = bindings[0].original_step();
        let root = BoundHarborTask::from_prepared_bindings(bindings).unwrap();
        let prepared = root.prepared_program().unwrap();
        assert_eq!(prepared.bindings().len(), 2);
        for (ordinal, binding) in prepared.bindings().iter().enumerate() {
            assert!(binding.prepared_program().is_none());
            assert_eq!(binding.original_step().ordinal(), ordinal);
            assert_eq!(
                binding.agent_environment_values()["TOKEN"].exposed(),
                format!("private-{ordinal}")
            );
            assert!(
                binding
                    .output_redactions(false)
                    .iter()
                    .any(|value| value.exposed() == format!("private-{ordinal}"))
            );
            assert_eq!(
                binding.inputs.provider_environment()["SELECTED_PROVIDER"],
                format!("provider-{ordinal}")
            );
            assert_eq!(
                binding.inputs.provider_secret_environment()["PROVIDER_TOKEN"].exposed(),
                format!("provider-secret-{ordinal}")
            );
            assert_eq!(
                binding.inputs.provider_control_secrets()[0].exposed(),
                format!("control-{ordinal}")
            );
            assert!(
                matches!(&binding.image, crate::execution::task::image::TaskImage::Prepared(image) if image.image_id == format!("image-{ordinal}"))
            );
            let verifier = binding.verifier.as_ref().unwrap();
            assert_eq!(
                verifier.image.as_ref().unwrap().image_id,
                format!("verifier-{ordinal}")
            );
            let selected = if ordinal == 0 { "first" } else { "second" };
            assert_eq!(
                verifier.workdir.as_deref(),
                Some(format!("/{selected}").as_str())
            );
            assert_eq!(
                binding.readiness_environment_values(true)["READY"].exposed(),
                format!("{selected}-ready")
            );
            assert_eq!(
                binding.verifier_environment_values()["SELECTED"].exposed(),
                selected
            );
            assert_eq!(
                binding.verifier_timeout(),
                Some(Duration::from_secs(if ordinal == 0 { 10 } else { 18 }))
            );
            assert_eq!(
                binding.provider_setup_timeout(),
                Some(Duration::from_secs(1080))
            );
        }
        assert!(original.is_bound_to(&root));
        assert!(original.is_followed_by(&prepared.bindings()[1]));
        let copied = prepared.bindings()[1].clone();
        assert!(original.is_followed_by(&copied));
        assert_eq!(
            copied.inputs.provider_control_secrets()[0].exposed(),
            "control-1"
        );
    }

    #[test]
    fn singleton_binding_does_not_acquire_a_program_preparation_requirement() {
        let imported = imported_with_sections("");
        let task = BoundHarborTask::bind_package(&imported, "singleton", None).unwrap();
        let task = BoundHarborTask::from_prepared_bindings(vec![task]).unwrap();
        assert!(task.prepared_program().is_none());
        assert!(!task.has_prepared_environment);
    }

    #[test]
    fn prepared_program_rejects_incomplete_foreign_reordered_and_nested_bindings() {
        let bindings = prepared_multi_step_bindings();
        let foreign = prepared_multi_step_bindings();
        assert!(BoundHarborTask::from_prepared_bindings(Vec::new()).is_err());
        assert!(BoundHarborTask::from_prepared_bindings(vec![bindings[0].clone()]).is_err());
        assert!(
            BoundHarborTask::from_prepared_bindings(vec![bindings[1].clone(), bindings[0].clone()])
                .is_err()
        );
        assert!(
            BoundHarborTask::from_prepared_bindings(vec![bindings[0].clone(), foreign[1].clone()])
                .is_err()
        );
        let mut wrong_member = bindings[1].clone();
        wrong_member.manifest.ordinal += 1;
        assert!(
            BoundHarborTask::from_prepared_bindings(vec![bindings[0].clone(), wrong_member])
                .is_err()
        );
        let mut unresolved = bindings[1].clone();
        unresolved.has_prepared_environment = false;
        assert!(
            BoundHarborTask::from_prepared_bindings(vec![bindings[0].clone(), unresolved]).is_err()
        );
        let root = BoundHarborTask::from_prepared_bindings(bindings.clone()).unwrap();
        assert!(BoundHarborTask::from_prepared_bindings(vec![root, bindings[1].clone()]).is_err());
    }

    #[test]
    fn selected_steps_share_original_source_and_keep_private_inputs_scoped() {
        for (separate, has_empty_solution) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let temporary = tempfile::tempdir().unwrap();
            let root = multi_step_task_root(&temporary, separate);
            if has_empty_solution {
                std::fs::create_dir_all(root.join("steps/two/solution")).unwrap();
            }
            let imported = HarborImporter::new(&NativeSourceAcquirer)
                .import(&HarborSource::local(root.to_string_lossy()).unwrap())
                .unwrap();
            assert!(BoundHarborTask::bind_package(&imported, "selected-fixture", None).is_err());
            let mut identity = TaskSourceIdentity::from_package(&imported, "selected-fixture");
            identity.ordinal = 7;
            let original = OriginalHarborTask::materialize(imported.clone()).unwrap();
            let first = original.bind_step(identity.clone(), 0, None).unwrap();
            let mut second = original.bind_step(identity.clone(), 1, None).unwrap();
            assert!(Arc::ptr_eq(&first.source, &second.source));
            let selected = first.original_step();
            assert_eq!(selected.ordinal(), 0);
            assert!(selected.is_bound_to(&first));
            assert!(!selected.is_bound_to(&second));
            assert_eq!(second.original_step().ordinal(), 1);
            assert!(selected.is_followed_by(&second));
            assert!(!selected.is_followed_by(&first));
            assert!(!second.original_step().is_followed_by(&first));
            let rematerialized = OriginalHarborTask::materialize(imported.clone()).unwrap();
            let equivalent = rematerialized.bind_step(identity.clone(), 1, None).unwrap();
            assert!(!selected.is_followed_by(&equivalent));
            let mut different_member = identity.clone();
            different_member.ordinal = 8;
            let other = original.bind_step(different_member, 1, None).unwrap();
            assert!(!selected.is_followed_by(&other));
            let mut altered = original.bind_step(identity.clone(), 1, None).unwrap();
            altered.manifest.selection_sha256 = "changed-selection".into();
            assert!(!selected.is_followed_by(&altered));
            assert_eq!(first.imported(), Some(&imported));
            assert_eq!(second.imported(), Some(&imported));
            assert_eq!(second.manifest.ordinal, 7);
            for (bound, selected) in [(&first, "/work/one.txt"), (&second, "/work/two.txt")] {
                let sources: Vec<_> = bound
                    .inputs
                    .declared_artifacts
                    .iter()
                    .map(ArtifactSpec::source)
                    .collect();
                assert_eq!(sources, ["/logs/artifacts", "/work/result.txt", selected]);
            }
            for name in ["group/task", "../outside/λ"] {
                let mut logical = identity.clone();
                logical.name = name.into();
                let bound = original.bind_step(logical, 1, None).unwrap();
                assert_eq!(bound.manifest.name, name);
                assert_eq!(bound.manifest.ordinal, 7);
                assert!(Arc::ptr_eq(&bound.source, &original));
            }
            let mut foreign_source = identity.clone();
            foreign_source.source_digest = ArtifactDigest::from_bytes(b"foreign-source");
            assert!(original.bind_step(foreign_source, 1, None).is_err());
            assert_eq!(first.manifest.user.as_deref(), Some("step-agent"));
            assert_eq!(second.manifest.user.as_deref(), Some("task-agent"));
            assert_eq!(first.manifest.agent_timeout, Some(Duration::from_secs(3)));
            assert_eq!(second.manifest.agent_timeout, Some(Duration::from_secs(17)));
            assert_eq!(first.inputs.instruction, "First instruction.\n");
            assert_eq!(second.inputs.instruction, "Second instruction.\n");
            assert_eq!(second.manifest.workdir, "/work");
            assert_eq!(second.manifest.verifier_environment["SELECTED"], "second");
            assert_eq!(second.manifest.environment["BASE"], "root");
            assert_eq!(first.verifier.is_some(), separate);
            assert_eq!(second.verifier.is_some(), separate);
            assert_eq!(
                first.manifest.verifier_user.as_deref(),
                Some("first-grader")
            );
            assert_eq!(
                second.manifest.verifier_user.as_deref(),
                Some("second-grader")
            );
            assert_eq!(
                first.manifest.verifier_timeout,
                Some(Duration::from_secs(5))
            );
            assert_eq!(
                second.manifest.verifier_timeout,
                Some(Duration::from_secs(9))
            );
            let key = VerifyStage::enter();
            if separate {
                let first_verifier = first.verifier.as_ref().unwrap();
                let second_verifier = second.verifier.as_ref().unwrap();
                assert_ne!(first_verifier.source_digest, second_verifier.source_digest);
                assert_eq!(first_verifier.source.reference(), Some("first:checker"));
                assert_eq!(second_verifier.source.reference(), Some("second:checker"));
                assert_eq!(first_verifier.workdir.as_deref(), Some("/first"));
                assert_eq!(second_verifier.workdir.as_deref(), Some("/second"));
                assert_eq!(first_verifier.storage_mb, Some(11));
                assert_eq!(second_verifier.storage_mb, Some(22));
                assert_eq!(
                    first_verifier.resources.unwrap().cpus().unwrap().as_f64(),
                    1.0
                );
                assert_eq!(
                    second_verifier.resources.unwrap().cpus().unwrap().as_f64(),
                    2.0
                );
                assert_eq!(
                    first_verifier.definition.as_ref().unwrap().source_root(),
                    "steps/one/tests"
                );
                assert_eq!(
                    second_verifier.definition.as_ref().unwrap().source_root(),
                    "steps/two/tests"
                );
                assert_ne!(first_verifier.archive(&key), second_verifier.archive(&key));
                assert_eq!(
                    second
                        .verifier_readiness()
                        .unwrap()
                        .image_source()
                        .reference(),
                    Some("second:checker")
                );
            }
            assert_eq!(first.private.tests(&key).count(), 1);
            let roots: Vec<_> = second.private.tests(&key).collect();
            assert_eq!(roots.len(), 2);
            assert_eq!(
                std::fs::read_to_string(roots[0].join("helpers.sh")).unwrap(),
                "root-helper"
            );
            assert_eq!(
                std::fs::read_to_string(roots[1].join("helpers.sh")).unwrap(),
                "second-helper"
            );
            assert_eq!(
                std::fs::read_to_string(first.private.solution(&key).unwrap().join("solve.sh"))
                    .unwrap(),
                "first-solution"
            );
            if has_empty_solution {
                let selected = second.private.solution(&key).unwrap();
                assert_eq!(
                    selected,
                    original.materialized.root().join("steps/two/solution")
                );
                assert!(!selected.join("solve.sh").exists());
            } else {
                assert_eq!(
                    std::fs::read_to_string(
                        second.private.solution(&key).unwrap().join("solve.sh")
                    )
                    .unwrap(),
                    "root-solution-must-not-fallback"
                );
            }
            let config: crate::capture::run_config::EvalRunConfig = serde_json::from_value(serde_json::json!({
                "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"fixture"},
                "agent":{"kind":"native","preset":"echo"}
            })).unwrap();
            let prepared = crate::execution::task::environment::prepare_task_environment(
                &imported,
                0,
                &config,
                |_| None,
            )
            .unwrap();
            assert!(second.install_task_environment(prepared).is_err());
            let prepared = crate::execution::task::environment::prepare_task_environment(
                &imported,
                1,
                &config,
                |_| None,
            )
            .unwrap();
            second.install_task_environment(prepared).unwrap();
            assert_eq!(second.agent_environment_values()["BASE"].exposed(), "root");
            assert_eq!(
                second.verifier_environment_values()["SELECTED"].exposed(),
                "second"
            );
            assert_eq!(
                second.readiness_environment_values(false)["BASE"].exposed(),
                "root"
            );
            if separate {
                assert_eq!(
                    second.readiness_environment_values(true)["READY"].exposed(),
                    "second-ready"
                );
            }
            let prepared = crate::execution::task::environment::prepare_verifier_environment(
                &imported,
                1,
                &config,
                |_| None,
            )
            .unwrap();
            second.install_task_environment(prepared).unwrap();
            assert_eq!(
                second.verifier_environment_values()["SELECTED"].exposed(),
                "second"
            );
            let mut reads = 0;
            assert!(
                crate::execution::task::environment::prepare_task_environment(
                    &imported,
                    2,
                    &config,
                    |_| {
                        reads += 1;
                        None
                    }
                )
                .is_err()
            );
            assert_eq!(reads, 0);
            assert!(
                crate::execution::task::environment::prepare_verifier_environment(
                    &imported,
                    2,
                    &config,
                    |_| {
                        reads += 1;
                        None
                    }
                )
                .is_err()
            );
            assert_eq!(reads, 0);

            second
                .resolve_environment_overrides(&BTreeMap::new(), &BTreeMap::new(), |_| None)
                .unwrap();
            assert_eq!(
                second.verifier_environment_values()["SELECTED"].exposed(),
                "second"
            );
            assert!(original.bind_step(identity.clone(), 2, None).is_err());
            identity.normalized_package_digest = ArtifactDigest::from_bytes(b"foreign");
            assert!(original.bind_step(identity, 0, None).is_err());
            drop(other);
            drop(altered);
            drop(equivalent);
            drop(rematerialized);
            let retained = second.source.materialized.root().to_path_buf();
            drop(first);
            drop(original);
            drop(temporary);
            assert!(retained.is_dir());
            assert!(second.private.tests(&key).all(Path::is_dir));
            drop(second);
            assert!(retained.is_dir());
            drop(selected);
            assert!(!retained.exists());
        }
    }
    #[test]
    fn selected_harness_projection_binds_shared_and_helper_only_bytes() {
        let temporary = tempfile::tempdir().unwrap();
        let root = multi_step_task_root(&temporary, false);
        let import = || {
            HarborImporter::new(&NativeSourceAcquirer)
                .import(&HarborSource::local(root.to_string_lossy()).unwrap())
                .unwrap()
        };
        std::fs::create_dir_all(root.join("steps/one/tests")).unwrap();
        std::fs::write(root.join("steps/one/tests/test.sh"), "exit 0\n").unwrap();
        let original = import();
        std::fs::write(root.join("tests/helpers.sh"), "changed-root-helper").unwrap();
        let shared_changed = import();
        assert_ne!(
            original.package.identity_digest(),
            shared_changed.package.identity_digest()
        );
        std::fs::remove_file(root.join("steps/two/tests/test.sh")).unwrap();
        let root_entrypoint = import();
        std::fs::write(
            root.join("steps/two/tests/helpers.sh"),
            "changed-step-helper",
        )
        .unwrap();
        let helper_changed = import();
        assert_ne!(
            root_entrypoint.package.identity_digest(),
            helper_changed.package.identity_digest()
        );
        std::fs::write(root.join("unused.txt"), "unconsumed").unwrap();
        let unused_changed = import();
        assert_eq!(
            helper_changed.package.identity_digest(),
            unused_changed.package.identity_digest()
        );
        assert_ne!(
            helper_changed.package.source_digest(),
            unused_changed.package.source_digest()
        );
    }

    #[test]
    fn bundled_verifier_identity_ignores_unstaged_shared_harness() {
        let temporary = tempfile::tempdir().unwrap();
        let root = multi_step_task_root(&temporary, true);
        let import = || {
            HarborImporter::new(&NativeSourceAcquirer)
                .import(&HarborSource::local(root.to_string_lossy()).unwrap())
                .unwrap()
        };
        std::fs::create_dir_all(root.join("steps/one/tests")).unwrap();
        for (path, bytes) in [
            ("steps/one/tests/Dockerfile", "FROM first:private-checker\n"),
            ("steps/one/tests/test.sh", "exit 0\n"),
            ("steps/one/tests/helpers.sh", "first-image-helper"),
        ] {
            std::fs::write(root.join(path), bytes).unwrap();
        }
        let original = import();
        assert!(
            original
                .package
                .execution_plan()
                .steps()
                .iter()
                .all(|step| { step.verifier().environment().image_source().bundles_tests() })
        );
        std::fs::write(root.join("tests/helpers.sh"), "unused-bundled-root-helper").unwrap();
        std::fs::write(root.join("tests/test.sh"), "UNSTAGED_ROOT_SCRIPT").unwrap();
        let unstaged_changed = import();
        assert_eq!(
            original.package.identity_digest(),
            unstaged_changed.package.identity_digest()
        );
        assert_ne!(
            original.package.source_digest(),
            unstaged_changed.package.source_digest()
        );
        std::fs::write(
            root.join("steps/one/tests/helpers.sh"),
            "changed-image-context-helper",
        )
        .unwrap();
        let image_context_changed = import();
        assert_ne!(
            unstaged_changed.package.identity_digest(),
            image_context_changed.package.identity_digest()
        );
    }

    #[test]
    fn selected_verifier_network_inherits_its_selected_baseline_unless_explicit() {
        for (root_phase, step_phase, expected, binds) in [
            ("", "", PhaseNetwork::NoNetwork, true),
            ("network_mode = 'public'", "", PhaseNetwork::Public, false),
            (
                "network_mode = 'no-network'",
                "network_mode = 'public'",
                PhaseNetwork::Public,
                false,
            ),
            (
                "network_mode = 'public'",
                "network_mode = 'no-network'",
                PhaseNetwork::NoNetwork,
                true,
            ),
        ] {
            let sections = format!(
                "[environment]\nnetwork_mode = 'public'\n[verifier]\n{root_phase}\n[[steps]]\nname = 'first'\n[[steps]]\nname = 'second'\n[steps.verifier]\n{step_phase}\n[steps.verifier.environment]\nallow_internet = false\n"
            );
            let imported = imported_with_files(
                &sections,
                &[
                    ("steps/first/instruction.md", "first"),
                    ("steps/second/instruction.md", "second"),
                ],
            );
            let step = &imported.package.execution_plan().steps()[1];
            assert!(step.verifier().environment().network().is_no_network());
            assert_eq!(
                PhaseNetwork::from_policy(step.verifier().phase().network()),
                Some(expected)
            );
            let identity = TaskSourceIdentity::from_package(&imported, "network-fixture");
            let original = OriginalHarborTask::materialize(imported).unwrap();
            let bound = original.bind_step(identity, 1, None);
            if binds {
                let bound = bound.unwrap();
                assert_eq!(bound.manifest.agent_network, PhaseNetwork::Public);
                assert_eq!(bound.manifest.verifier_network, PhaseNetwork::NoNetwork);
            } else {
                assert!(
                    bound.is_err(),
                    "phase transition still requires its owning provider mechanism"
                );
            }
        }
    }

    #[test]
    fn selected_agent_network_checks_the_actual_step_not_the_first() {
        for (baseline, selected, binds) in [
            ("public", "network_mode = 'public'", true),
            ("public", "network_mode = 'no-network'", false),
            (
                "public",
                "network_mode = 'allowlist'\nallowed_hosts = ['example.com']",
                false,
            ),
            ("no-network", "network_mode = 'no-network'", true),
            ("no-network", "network_mode = 'public'", false),
        ] {
            let sections = format!(
                "[environment]\nnetwork_mode = '{baseline}'\n[[steps]]\nname = 'first'\n[[steps]]\nname = 'second'\n[steps.agent]\n{selected}\n"
            );
            let imported = imported_with_files(
                &sections,
                &[
                    ("steps/first/instruction.md", "first"),
                    ("steps/second/instruction.md", "second"),
                ],
            );
            let identity = TaskSourceIdentity::from_package(&imported, "agent-network-fixture");
            let original = OriginalHarborTask::materialize(imported).unwrap();
            assert!(original.bind_step(identity.clone(), 0, None).is_ok());
            assert_eq!(
                original.bind_step(identity, 1, None).is_ok(),
                binds,
                "{baseline}: {selected}"
            );
        }
    }

    #[test]
    fn selected_step_admission_keeps_native_graph_and_nonstandard_sources_out() {
        use crate::execution::contracts::external_driver::test_support::{
            TERMINAL_TASK, terminal_fixture,
        };
        let ordinary = imported_with_files("", &[]);
        let identity = TaskSourceIdentity::from_package(&ordinary, "ordinary");
        let original = OriginalHarborTask::materialize(ordinary).unwrap();
        assert!(original.bind_step(identity, 0, None).is_ok());

        let (native, _) = terminal_fixture(TERMINAL_TASK, b"selected-native-guard");
        assert!(native.package.is_standard_directory());
        assert!(native.package.native_graph().is_some());
        let identity = TaskSourceIdentity::from_package(&native, "native");
        let original = OriginalHarborTask::materialize(native).unwrap();
        assert!(matches!(
            original.bind_step(identity, 0, None),
            Err(HarborTaskBindError::Unsupported { reason, .. }) if reason.contains("ordinary original task")
        ));

        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("task.json");
        let authored = serde_json::json!({
            "id": "example/nonstandard",
            "instruction": "Independent file-source fixture",
            "environment": ArtifactDigest::from_bytes(b"file-environment").as_str(),
            "verifier": ArtifactDigest::from_bytes(b"file-verifier").as_str(),
            "agent_command": ["agent"],
            "verifier_command": ["verify"],
            "declared_artifacts": []
        });
        std::fs::write(&path, serde_json::to_vec(&authored).unwrap()).unwrap();
        let nonstandard = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(path.to_string_lossy()).unwrap())
            .unwrap();
        assert!(!nonstandard.package.is_standard_directory());
        assert!(BoundHarborTask::bind_package(&nonstandard, "file", None).is_err());
        // File-only imports cannot supply the original environment tree required by step views.
        assert!(OriginalHarborTask::materialize(nonstandard).is_err());
    }

    #[test]
    fn selected_collect_hooks_are_checked_without_rejecting_another_step() {
        for hook_ordinal in [0, 1] {
            let hook = "[[steps.verifier.collect]]\ncommand = 'true'\n";
            let sections = format!(
                "[[steps]]\nname = 'first'\n{}[[steps]]\nname = 'second'\n{}",
                if hook_ordinal == 0 { hook } else { "" },
                if hook_ordinal == 1 { hook } else { "" },
            );
            let imported = imported_with_files(
                &sections,
                &[
                    ("steps/first/instruction.md", "first"),
                    ("steps/second/instruction.md", "second"),
                ],
            );
            assert_eq!(
                imported.package.execution_plan().steps()[hook_ordinal]
                    .collect_hooks()
                    .len(),
                1
            );
            let identity = TaskSourceIdentity::from_package(&imported, "collect-fixture");
            let original = OriginalHarborTask::materialize(imported).unwrap();
            assert!(matches!(
                original.bind_step(identity.clone(), hook_ordinal, None),
                Err(HarborTaskBindError::Unsupported { reason, .. }) if reason.contains("verifier.collect hooks")
            ));
            assert!(original.bind_step(identity, 1 - hook_ordinal, None).is_ok());
        }
    }
}
