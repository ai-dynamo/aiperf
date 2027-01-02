// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Compose project request types: config/build/up/down/exec/copy/archive/stop and owned resources.

use super::*;

/// An opaque task-owned Docker Compose project identifier.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ComposeProjectId {
    pub(super) project: String,
    pub(super) run: String,
}

impl ComposeProjectId {
    /// Creates an opaque project identifier selected by the evaluation runtime,
    /// with its own independent OS-random run-ownership incarnation: two
    /// identifiers for one project value never select each other's resources.
    ///
    /// # Errors
    ///
    /// Refuses before any provider effect when the OS random source cannot mint
    /// the run-ownership incarnation.
    pub fn new(value: impl Into<String>) -> Result<Self, EvalExecutionError> {
        Ok(Self {
            project: value.into(),
            run: aiperf_core::rng::os_entropy::hex::<16>()
                .map_err(super::resource_entropy_refusal)?,
        })
    }

    /// Returns the project identifier for provider argument construction.
    pub fn as_str(&self) -> &str {
        &self.project
    }

    /// Returns the exact labels used to select resources owned by this run.
    pub fn ownership_labels(&self) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("aiperf.project".to_owned(), self.project.clone()),
            ("aiperf.run".to_owned(), self.run.clone()),
        ])
    }
}

/// Build-only preparation of a retained environment's effective Compose main.
/// No service execution, topology activation or container custody is requested.
/// Values remain private process material, never serialized or debug-formatted.
pub struct DockerComposeImageRequest<'a> {
    /// Retained selected environment context, preserving its source-tree parents.
    pub context: &'a Path,
    /// Full retained task materialization bounding local Compose file authority.
    pub source_root: &'a Path,
    /// Own normalized Compose definition and effective build allowance.
    pub project: &'a crate::model::wire::plan::ComposeProjectPlan,
    /// Exact retained authored Compose document, not a host-path reread.
    pub compose_document: &'a [u8],
    /// Own effective baseline, never the Agent or verifier-phase overlay.
    pub environment: &'a crate::model::wire::plan::EnvironmentPlan,
    /// Explicitly admitted/resolved own baseline values; no ambient lookup.
    pub readiness_environment: &'a BTreeMap<EnvName, SecretValue>,
    /// Preparation-owned project label, selected from the source identity.
    pub tag: &'a str,
    /// Existing sealed Dockerfile/force-build selection of the base template.
    pub use_prebuilt: bool,
    /// Explicit preparation authority to acquire the pinned public helper asset.
    /// Offline reuse never invokes preparation; offline direct callers pass false.
    pub allow_helper_pull: bool,
    /// Already-admitted image-build network, independent of runtime task egress.
    pub build_network: &'a str,
}

/// A read-only request for a fully resolved Compose configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerComposeConfigRequest {
    pub(super) project: ComposeProjectId,
    pub(super) project_directory: PathBuf,
    generated_definition: Vec<u8>,
    overlay_definition: PathBuf,
    pub(super) deadline: Option<Duration>,
}

impl DockerComposeConfigRequest {
    /// Creates a config request with interpolation and env-file loading disabled.
    pub fn new(
        project: ComposeProjectId,
        project_directory: impl Into<PathBuf>,
        generated_definition: Vec<u8>,
        overlay_definition: impl Into<PathBuf>,
    ) -> Self {
        Self {
            project,
            project_directory: project_directory.into(),
            generated_definition,
            overlay_definition: overlay_definition.into(),
            deadline: None,
        }
    }

    /// Returns the task-owned project identifier.
    pub fn project(&self) -> &ComposeProjectId {
        &self.project
    }

    /// Returns the owned, materialized project directory.
    pub fn project_directory(&self) -> &Path {
        &self.project_directory
    }

    /// Returns the generated runtime-owned base definition bytes.
    pub fn generated_definition(&self) -> &[u8] {
        &self.generated_definition
    }

    /// Returns the materialized authored overlay path.
    pub fn overlay_definition(&self) -> &Path {
        &self.overlay_definition
    }

    /// Bounds the host-side provider configuration operation.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Returns the host-side provider configuration deadline, if configured.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }

    /// Reports that Compose interpolation is prohibited for this request.
    pub const fn interpolation_disabled(&self) -> bool {
        true
    }

    /// Reports that Compose env-file resolution is prohibited for this request.
    pub const fn env_file_disabled(&self) -> bool {
        true
    }
}

macro_rules! compose_project_request {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct $name {
            project: ComposeProjectId,
            project_directory: PathBuf,
            labels: BTreeMap<String, String>,
            deadline: Option<Duration>,
            container_grace: Duration,
        }

        impl $name {
            /// Creates a request scoped to one task-owned Compose project.
            pub fn new(project: ComposeProjectId, project_directory: impl Into<PathBuf>) -> Self {
                let labels = project.ownership_labels();
                Self {
                    project,
                    project_directory: project_directory.into(),
                    labels,
                    deadline: None,
                    container_grace: Duration::from_secs(10),
                }
            }

            /// Returns the task-owned project identifier.
            pub fn project(&self) -> &ComposeProjectId {
                &self.project
            }

            /// Returns the owned, materialized project directory.
            pub fn project_directory(&self) -> &Path {
                &self.project_directory
            }

            /// Returns the exact AIPerf ownership labels for this operation.
            pub fn labels(&self) -> &BTreeMap<String, String> {
                &self.labels
            }

            /// Bounds the host-side provider operation.
            pub fn with_deadline(mut self, deadline: Duration) -> Self {
                self.deadline = Some(deadline);
                self
            }

            /// Returns the host-side provider operation deadline, if configured.
            pub const fn deadline(&self) -> Option<Duration> {
                self.deadline
            }
        }
    };
}

compose_project_request!(
    DockerComposeBuildRequest,
    "A Compose project build request."
);

impl DockerComposeUpRequest {
    /// Compose startup is detached so a task lease owns the project lifecycle.
    pub const fn detached(&self) -> bool {
        true
    }
    /// Startup waits for service readiness before exposing the lease.
    pub const fn wait_for_readiness(&self) -> bool {
        true
    }
}

impl DockerComposeDownRequest {
    /// Gives containers a bounded graceful-stop interval before forced cleanup.
    pub const fn container_grace(&self) -> Duration {
        self.container_grace
    }
    /// Forces task-owned containers down after a terminal benchmark failure.
    pub fn with_terminal_failure(mut self) -> Self {
        self.container_grace = Duration::ZERO;
        self
    }
    /// Requests removal of task-owned anonymous volumes.
    pub const fn removes_volumes(&self) -> bool {
        true
    }
    /// Requests removal only of orphans in this exact project.
    pub const fn removes_orphans(&self) -> bool {
        true
    }
}

compose_project_request!(
    DockerComposeUpRequest,
    "A detached Compose project startup request."
);

compose_project_request!(
    DockerComposeDownRequest,
    "A Compose project teardown request."
);

/// A redacted Compose service command request.
#[derive(Debug)]
pub struct DockerComposeExecRequest {
    pub(super) project: ComposeProjectId,
    pub(super) service: ComposeServiceName,
    pub(super) public_arguments: Vec<String>,
    pub(super) public_environment: BTreeMap<EnvName, String>,
    pub(super) secret_environment: BTreeMap<EnvName, SecretValue>,
    pub(super) phase: EvalExecutionPhase,
    pub(super) user: Option<String>,
    pub(super) workdir: Option<String>,
    pub(super) deadline: Option<Duration>,
    pub(super) labels: BTreeMap<String, String>,
}

/// Identifies one task-owned Compose service for a streaming adapter client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerComposeAdapterSpawnerRequest {
    pub(super) project: ComposeProjectId,
    pub(super) service: ComposeServiceName,
    pub(super) user: Option<String>,
    pub(super) workdir: Option<String>,
    pub(super) deadline: Duration,
}

impl DockerComposeAdapterSpawnerRequest {
    /// Binds a streaming adapter to one service in an already-owned project.
    pub fn new(project: ComposeProjectId, service: ComposeServiceName) -> Self {
        Self {
            project,
            service,
            user: None,
            workdir: None,
            deadline: Duration::from_secs(10),
        }
    }

    /// Borrows the exact Compose project identity.
    pub fn project(&self) -> &ComposeProjectId {
        &self.project
    }

    /// Borrows the task-owned service identity.
    pub fn service(&self) -> &ComposeServiceName {
        &self.service
    }

    /// Borrows the requested user, if any.
    pub fn user(&self) -> Option<&str> {
        self.user.as_deref()
    }

    /// Borrows the requested workdir, if any.
    pub fn workdir(&self) -> Option<&str> {
        self.workdir.as_deref()
    }

    /// Returns the bounded task-owned container lookup deadline.
    pub const fn deadline(&self) -> Duration {
        self.deadline
    }
}

impl DockerComposeExecRequest {
    /// Creates a service command with renderable and secret environments separated.
    pub fn new(
        project: ComposeProjectId,
        service: ComposeServiceName,
        arguments: impl IntoIterator<Item = impl Into<String>>,
        public_environment: BTreeMap<EnvName, String>,
        secret_environment: BTreeMap<EnvName, SecretValue>,
    ) -> Self {
        let labels = project.ownership_labels();
        Self {
            project,
            service,
            public_arguments: arguments.into_iter().map(Into::into).collect(),
            public_environment,
            secret_environment,
            phase: EvalExecutionPhase::Agent,
            user: None,
            workdir: None,
            deadline: None,
            labels,
        }
    }

    /// Returns the task-owned project identifier.
    pub fn project(&self) -> &ComposeProjectId {
        &self.project
    }
    /// Returns the target service.
    pub fn service(&self) -> &ComposeServiceName {
        &self.service
    }
    /// Returns command arguments safe for diagnostics.
    pub fn public_arguments(&self) -> &[String] {
        &self.public_arguments
    }
    /// Returns literal environment bindings.
    pub fn public_environment(&self) -> &BTreeMap<EnvName, String> {
        &self.public_environment
    }
    /// Returns secret variable names without their values.
    pub fn secret_names(&self) -> Vec<&str> {
        self.secret_environment.keys().map(String::as_str).collect()
    }
    /// Returns the command phase.
    pub const fn phase(&self) -> EvalExecutionPhase {
        self.phase
    }
    /// Returns the effective user, if any.
    pub fn user(&self) -> Option<&str> {
        self.user.as_deref()
    }
    /// Returns the effective workdir, if any.
    pub fn workdir(&self) -> Option<&str> {
        self.workdir.as_deref()
    }
    /// Returns the command deadline, if any.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }
    /// Returns the exact AIPerf ownership labels for this operation.
    pub fn labels(&self) -> &BTreeMap<String, String> {
        &self.labels
    }

    /// Adds phase execution policy to this service command.
    pub fn with_phase(
        mut self,
        phase: EvalExecutionPhase,
        user: Option<&str>,
        workdir: Option<&str>,
        deadline: Option<Duration>,
    ) -> Self {
        self.phase = phase;
        self.user = user.map(ToOwned::to_owned);
        self.workdir = workdir.map(ToOwned::to_owned);
        self.deadline = deadline;
        self
    }

    pub fn secret_environment(&self) -> &BTreeMap<EnvName, SecretValue> {
        &self.secret_environment
    }
}

/// A Compose service archive request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerComposeArchiveRequest {
    pub(super) project: ComposeProjectId,
    pub(super) service: ComposeServiceName,
    pub(super) source: String,
    pub(super) labels: BTreeMap<String, String>,
}

/// A controlled host-to-service transfer from an immutable task snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerComposeCopyRequest {
    pub(super) project: ComposeProjectId,
    pub(super) service: ComposeServiceName,
    pub(super) source: String,
    pub(super) destination: String,
    pub(super) labels: BTreeMap<String, String>,
    pub(super) deadline: Option<Duration>,
}

impl DockerComposeCopyRequest {
    /// Creates one exact service-local copy request.
    pub fn new(
        project: ComposeProjectId,
        service: ComposeServiceName,
        source: impl Into<String>,
        destination: impl Into<String>,
    ) -> Self {
        let labels = project.ownership_labels();
        Self {
            project,
            service,
            source: source.into(),
            destination: destination.into(),
            labels,
            deadline: None,
        }
    }
    /// Returns the project selection.
    pub fn project(&self) -> &ComposeProjectId {
        &self.project
    }
    /// Returns the target service.
    pub fn service(&self) -> &ComposeServiceName {
        &self.service
    }
    /// Returns the snapshot source path.
    pub fn source(&self) -> &str {
        &self.source
    }
    /// Returns the service-local destination path.
    pub fn destination(&self) -> &str {
        &self.destination
    }
    /// Returns exact ownership labels.
    pub fn labels(&self) -> &BTreeMap<String, String> {
        &self.labels
    }
    /// Bounds lookup and transfer as part of a phase deadline.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }
    /// Returns the optional transfer deadline.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }
}

impl DockerComposeArchiveRequest {
    /// Creates an archive request for one service path.
    pub fn new(
        project: ComposeProjectId,
        service: ComposeServiceName,
        source: impl Into<String>,
    ) -> Self {
        let labels = project.ownership_labels();
        Self {
            project,
            service,
            source: source.into(),
            labels,
        }
    }
    /// Returns the task-owned project identifier.
    pub fn project(&self) -> &ComposeProjectId {
        &self.project
    }
    /// Returns the target service.
    pub fn service(&self) -> &ComposeServiceName {
        &self.service
    }
    /// Returns the source path inside the target service.
    pub fn source(&self) -> &str {
        &self.source
    }
    /// Returns the exact AIPerf ownership labels for this operation.
    pub fn labels(&self) -> &BTreeMap<String, String> {
        &self.labels
    }
}

/// A request to stop one service in a task-owned Compose project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerComposeStopRequest {
    pub(super) project: ComposeProjectId,
    pub(super) service: ComposeServiceName,
    pub(super) labels: BTreeMap<String, String>,
    pub(super) deadline: Option<Duration>,
}

impl DockerComposeStopRequest {
    /// Creates a service stop request.
    pub fn new(project: ComposeProjectId, service: ComposeServiceName) -> Self {
        let labels = project.ownership_labels();
        Self {
            project,
            service,
            labels,
            deadline: None,
        }
    }
    /// Returns the task-owned project identifier.
    pub fn project(&self) -> &ComposeProjectId {
        &self.project
    }
    /// Returns the target service.
    pub fn service(&self) -> &ComposeServiceName {
        &self.service
    }
    /// Returns the exact AIPerf ownership labels for this operation.
    pub fn labels(&self) -> &BTreeMap<String, String> {
        &self.labels
    }

    /// Applies a bounded stop deadline.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Returns the stop deadline, if one was configured.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }
}

/// Exact resources discovered under one task-owned Compose project label set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnedComposeResources {
    containers: Vec<String>,
    networks: Vec<String>,
    volumes: Vec<String>,
}

impl OwnedComposeResources {
    /// Creates resources returned by an exact project-label discovery operation.
    pub fn new(containers: Vec<String>, networks: Vec<String>, volumes: Vec<String>) -> Self {
        Self {
            containers,
            networks,
            volumes,
        }
    }
    /// Returns exact owned container identifiers.
    pub fn containers(&self) -> &[String] {
        &self.containers
    }
    /// Returns exact owned network identifiers.
    pub fn networks(&self) -> &[String] {
        &self.networks
    }
    /// Returns exact owned volume names.
    pub fn volumes(&self) -> &[String] {
        &self.volumes
    }
}
