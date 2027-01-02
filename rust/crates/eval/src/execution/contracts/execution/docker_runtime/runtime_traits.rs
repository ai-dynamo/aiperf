// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The DockerRuntime and DockerComposeRuntime provider traits.

use crate::execution::contracts::adapter_supervision::{
    AdapterSpawner, NativeGraphAdapterAuthorization,
};
use crate::model::provider::ProviderProfile;

use super::*;

/// Daemon-side free space observed through an unprivileged helper container.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DockerImageStorage {
    /// Actual daemon data root, not the CLI host's filesystem.
    pub data_root: String,
    /// Daemon server version observed with the storage driver.
    pub server_version: String,
    /// Daemon storage driver.
    pub driver: String,
    /// Free bytes on the helper container's overlay backing filesystem.
    pub available_bytes: u64,
    /// Digest-pinned helper image used by the probe.
    pub probe_image: String,
    /// Whether the probe pulled the helper after local inspection could not
    /// verify it; this does not certify that it was absent from the daemon.
    pub helper_pulled: bool,
    /// Unknown layouts still measure the helper root; its relation to the image
    /// store is unverified and must be disclosed, never claimed as a quota.
    pub measurement_warning: Option<&'static str>,
}

impl DockerImageStorage {
    pub fn probe_platform_matches(
        daemon_os: &str,
        daemon_arch: &str,
        helper_os: &str,
        helper_arch: &str,
    ) -> bool {
        fn architecture(value: &str) -> &str {
            match value {
                "x86_64" | "amd64" => "amd64",
                "aarch64" | "arm64" => "arm64",
                // 32-bit uname forms against their OCI names.
                "armv7l" | "armv6l" | "arm" => "arm",
                "i386" | "i686" | "386" => "386",
                other => other,
            }
        }
        daemon_os == "linux"
            && helper_os == daemon_os
            && architecture(helper_arch) == architecture(daemon_arch)
    }

    pub fn measurement_warning(driver: &str) -> Option<&'static str> {
        (!matches!(
            driver,
            "overlay2" | "overlay" | "overlayfs" | "native" | "vfs"
        ))
        .then_some("WARN: helper-root free space observed; image-store layout unverified for this driver; no physical capacity or quota guarantee")
    }
}

/// Ownership evidence for one exact label on one container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContainerLabelProbe {
    /// No container with the exact name exists.
    Absent,
    /// The container exists; the label key's value when it carries one.
    Present(Option<String>),
}

/// Injectable Docker boundary used by benchmark execution.
pub trait DockerRuntime {
    /// Measures daemon storage; when `allow_helper_pull` is false, a missing probe
    /// helper must refuse without network access. Unsupported providers refuse.
    fn image_storage(
        &self,
        _: Duration,
        _: bool,
    ) -> Result<DockerImageStorage, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "daemon image storage probe",
        ))
    }

    /// Proves the daemon sees trial material staged under the material root,
    /// so a daemon that cannot (colima's default shares, a remote daemon)
    /// refuses before any image builds rather than after. Unsupported
    /// providers refuse.
    fn material_visibility(&self, _: Duration) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "trial material visibility probe",
        ))
    }

    /// Observed repository digests for a local base reference (not a build attestation).
    fn image_repo_digests(&self, _: &str, _: Duration) -> Result<Vec<String>, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker base image provenance",
        ))
    }

    /// Returns provider guarantees available to this Docker implementation.
    fn capabilities(&self) -> ProviderCapabilities;

    /// Borrows the installed namespace identity for a trial-owned task, if any.
    ///
    /// Ordinary phase policy changes do not move a task to a generic Docker bridge.
    fn task_network_lease(&self, _: &str) -> Option<String> {
        None
    }

    /// Reports whether the provider can transition one running environment between
    /// distinct phase network leases without widening connectivity.
    fn supports_phase_network_transitions(&self) -> bool {
        false
    }

    /// Returns the complete Compose provider contract when this runtime supports
    /// a task-owned Compose project.
    ///
    /// A runtime that advertises Compose capabilities but returns `None` is
    /// refused during preflight, before any build or container creation.
    fn compose_runtime(&self) -> Option<&dyn DockerComposeRuntime> {
        None
    }

    /// Resolves the provider profile that actually governs NativeGraph adapters.
    ///
    /// Returning a profile supplied by a caller instead of the selected runtime
    /// would let a task claim endpoint mediation it does not receive, so exact
    /// NativeGraph profiles fail closed unless the runtime provides this value.
    fn native_graph_provider_profile(
        &self,
        _: &NativeGraphPackagePlan,
    ) -> Result<ProviderProfile, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "model endpoint isolation",
        ))
    }

    /// Resolves plan-bound adapter isolation proof before environment provisioning.
    ///
    /// The default preserves providers whose profile does not depend on a task
    /// network plan. Providers with plan-sensitive isolation, such as Docker's
    /// no-egress proof, must override this method rather than overstating a
    /// package-only guarantee.
    fn native_graph_provider_profile_for_plan(
        &self,
        package: &NativeGraphPackagePlan,
        _: &BenchmarkExecutionPlan,
    ) -> Result<ProviderProfile, EvalExecutionError> {
        self.native_graph_provider_profile(package)
    }

    /// Confirms that an ordinary task name is absent before creation or after removal.
    fn ensure_harbor_task_absent(
        &self,
        _: &str,
        _: Option<Duration>,
    ) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Harbor task absence inspection",
        ))
    }

    /// Installs the verifier test tree at the task's reserved `/tests` root with
    /// archive-normalized ownership and modes. A plain `docker cp` preserves the
    /// host staging ownership and restrictive modes, which leaves the task's
    /// capability-dropped users unable to read the verifier inputs and terminal
    /// cleanup unable to remove them.
    ///
    /// Ownership and mode normalization is unix-specific, so real
    /// implementations are `#[cfg(unix)]`; like every other enforcement
    /// boundary on this trait, the method itself stays declared on all
    /// platforms so non-unix runtimes fail closed here rather than failing to
    /// compile at shared call sites.
    fn install_verifier_tests(
        &self,
        _: &str,
        _: &Path,
        _: Option<Duration>,
    ) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Harbor verifier test installation",
        ))
    }

    /// Resolves one canonical selected model host under a bounded host-only deadline.
    ///
    /// No task namespace or ambient HTTP proxy participates in this snapshot.
    fn resolve_harbor_model_host<'a>(
        &'a self,
        _: &'a str,
        _: Duration,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<std::net::IpAddr>, EvalExecutionError>> + 'a>> {
        Box::pin(async {
            Err(EvalExecutionError::UnsupportedEnforcement(
                "Harbor model host resolver",
            ))
        })
    }

    /// Resolves every logical model secret to its host-only environment name.
    ///
    /// Values never cross this boundary. The exact-profile authorization checks
    /// this map against the imported bindings and strips every returned name from
    /// each adapter launch environment.
    fn native_graph_model_secret_environment(
        &self,
        _: &NativeGraphPackagePlan,
    ) -> Result<BTreeMap<ModelSecretId, EnvName>, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "native graph model secret environment",
        ))
    }

    /// Returns a streaming adapter spawner bound to one labelled task container.
    fn adapter_spawner(
        &self,
        _: &DockerAdapterSpawnerRequest,
        _: &NativeGraphAdapterAuthorization,
    ) -> Result<Rc<dyn AdapterSpawner>, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "streaming Docker adapter spawn",
        ))
    }

    /// Returns a spawner bound only to one externally driven task container.
    fn external_driver_spawner(
        &self,
        _: &DockerAdapterSpawnerRequest,
    ) -> Result<ExternalDriverDockerSpawner, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "external Driver Docker adapter spawn",
        ))
    }

    /// Returns the Docker daemon's OS/architecture for an explicit local build.
    /// A host architecture guess or unknown daemon tuple cannot select a platform.
    fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker build platform inspection",
        ))
    }

    /// Builds and returns the image ID emitted by this build, independently of its mutable tag.
    /// A provider without a bounded, trustworthy build-result channel fails closed.
    fn build_image_id(&self, _: &DockerBuildRequest) -> Result<String, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker build image ID",
        ))
    }

    /// Attaches a registry reference to an image the daemon already holds.
    ///
    /// Publication is the only caller, and only for a task image that arrived
    /// under its own upstream or override name. A runtime that cannot tag
    /// leaves this default, so publication refuses rather than pushing a
    /// reference that does not exist locally.
    fn tag_image(&self, _: &DockerTagRequest) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image tag",
        ))
    }

    /// Pushes a locally built image to its registry reference.
    ///
    /// Publication is the only caller. A runtime that cannot push leaves this
    /// default, so publication refuses rather than silently reporting success.
    fn push_image(&self, _: &DockerPushRequest) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image push",
        ))
    }

    /// Inspects the local image ID and OS/architecture behind a trial-owned tag.
    /// Providers without bounded, redacted inspection fail closed.
    fn inspect_local_image(
        &self,
        _: &str,
        _: Duration,
    ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "local Docker image identity inspection",
        ))
    }

    /// Observe one real local selector with its exact Docker platform argument
    /// through an owned stopped container; no start, exec, pull or healthcheck.
    /// Older APIs may leave selected manifest/platform unknown, not inferred.
    fn observe_selected_image(
        &self,
        _: &str,
        _: &str,
        _: Duration,
    ) -> Result<DockerImageSelection, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker selected image observation",
        ))
    }

    /// Save an actually observed opaque local image handle through this provider's
    /// ordinary daemon venue into a caller-private binary sink. This performs no
    /// pull/build, platform inference or configuration-selection qualification.
    fn save_local_image_archive(
        &self,
        _: &str,
        _: &mut dyn std::io::Write,
        _: Duration,
    ) -> Result<crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity, EvalExecutionError>
    {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image archive save",
        ))
    }

    /// Load an independently owned, already-authenticated regular archive file
    /// positioned at zero under this provider's actual new import custody.
    /// The output sink retains private import observations. Command success is
    /// not configuration/platform equivalence or admission; the consumer must
    /// independently inspect imported data before use.
    fn load_local_image_archive(
        &self,
        _: std::fs::File,
        _: &mut dyn std::io::Write,
        _: Duration,
    ) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image archive load",
        ))
    }

    /// Observe the actual daemon's reported maximum API version, not its image
    /// platform or proof that an optional selected-manifest API was negotiated.
    fn image_archive_daemon_api_version(&self, _: Duration) -> Result<String, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image archive API observation",
        ))
    }

    /// Observe all actual container image incarnations in the original provider's
    /// exact Compose project, including exited instances. This creates no service,
    /// readiness or cleanup authority and performs no image acquisition.
    fn observe_compose_image_instances(
        &self,
        _: &str,
        _: Duration,
    ) -> Result<
        Vec<
            crate::execution::contracts::compose_images::inventory::ComposeImageInstanceObservation,
        >,
        EvalExecutionError,
    > {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "original Compose image instance observation",
        ))
    }

    /// Resolves an authored prebuilt reference to local immutable image facts.
    /// `deadline` covers inspection, a missing-image pull, and reinspection as one
    /// operation. Pull-capable providers retain registry authentication in their
    /// existing provider command custody, never in task metadata or diagnostics.
    /// The default supports already-local images only and grants no pull authority.
    fn resolve_prebuilt_image(
        &self,
        image: &str,
        deadline: Duration,
    ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
        if deadline.is_zero() {
            return Err(EvalExecutionError::Timeout {
                phase: super::EvalExecutionPhase::CollectionHook,
                timeout: deadline,
            });
        }
        self.inspect_local_image(image, deadline)
    }

    /// Prepares the effective main image through actual Compose config/build,
    /// then observes its own raw platform selection in a stopped private probe.
    /// No Compose service, task, dependency or healthcheck is started.
    fn prepare_compose_main_image(
        &self,
        _: &DockerComposeImageRequest<'_>,
    ) -> Result<ComposeImagePreparation, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker Compose main image preparation",
        ))
    }

    /// Looks up a local image, returning absence only when the daemon confirms it.
    /// Transport, authorization and malformed-response failures are not cache misses.
    fn lookup_local_image(
        &self,
        _: &str,
        _: Duration,
    ) -> Result<Option<DockerLocalImageIdentity>, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "local Docker image lookup",
        ))
    }

    /// Pulls an authored image selector under a bounded provider deadline.
    /// Callers must inspect and retain the resulting immutable image identity.
    fn pull_image_bounded(&self, _: &str, _: Duration) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image pull",
        ))
    }

    /// Pulls an authored image selector for an explicit `os/architecture`
    /// platform under a bounded provider deadline — the same variant a
    /// platform-explicit build of the reference would pull. The default
    /// grants no pull authority; callers treat a refusal as "no pre-pull
    /// visibility" and let the build perform any needed pull itself.
    fn pull_image_bounded_for_platform(
        &self,
        _: &str,
        _: &str,
        _: Duration,
    ) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "platform-explicit Docker image pull",
        ))
    }

    /// Inspects an immutable image's WORKDIR through a bounded, redacted call.
    /// An unset WORKDIR resolves to `/`; unavailable inspection fails closed.
    fn image_workdir_bounded(&self, _: &str, _: Duration) -> Result<String, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image WORKDIR inspection",
        ))
    }

    /// Inspects a started container's actual `.Image`, never `.Config.Image`.
    fn inspect_started_image(&self, _: &str, _: Duration) -> Result<String, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "started Docker container image inspection",
        ))
    }

    /// Inspects a local image's ID and size
    /// (task image preparation, `aiperf eval images`). Providers without
    /// bounded inspection fail closed.
    fn inspect_image_facts(
        &self,
        _: &str,
        _: Duration,
    ) -> Result<DockerImageFacts, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker image facts inspection",
        ))
    }

    /// Builds the requested immutable task environment.
    fn build(&self, request: &DockerBuildRequest) -> Result<(), EvalExecutionError>;

    /// Creates the requested container.
    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError>;

    /// Compensates a bounded create whose client completion is uncertain.
    ///
    /// A provider must override this only when it can retry the exact creation
    /// target until it is confirmed absent within `cleanup_deadline`.
    fn compensate_create_timeout(
        &self,
        request: &DockerCreateRequest,
        _: Duration,
    ) -> Result<(), EvalExecutionError> {
        let target = request
            .creation_target()
            .unwrap_or("unknown Docker create target");
        Err(EvalExecutionError::ContainerTeardown {
            container: target.to_owned(),
            reason: "Docker provider cannot compensate an uncertain create".to_owned(),
        })
    }

    /// Starts a created container.
    fn start(&self, request: &DockerStartRequest) -> Result<(), EvalExecutionError>;

    /// Reads one label value from one exact container for ownership proof.
    ///
    /// The agent environment factory's failed-open compensation removes an
    /// incumbent only when this probe proves same-run ownership. Providers
    /// without an inspect path refuse by default, which the compensation
    /// treats as uncertainty: the incumbent is left to the label sweep.
    fn container_label_probe(
        &self,
        _: &str,
        _: &str,
        _: Duration,
    ) -> Result<ContainerLabelProbe, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "container label ownership probe",
        ))
    }

    /// Executes one redacted phase command.
    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError>;

    /// Executes a verifier command and preserves its task exit status, without masking provider failures.
    fn exec_verifier(&self, _: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "status-preserving Docker verifier execution",
        ))
    }

    /// Executes one command while preserving its bounded task-process outcome.
    ///
    /// This is deliberately separate from [`Self::exec`]: ordinary planned phases treat a nonzero
    /// status as an execution failure, whereas the guarded Open Lab capability presents it as a
    /// factual model observation.
    fn exec_captured(&self, _: &DockerExecRequest) -> Result<DockerExecOutput, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "captured Docker command execution",
        ))
    }

    /// Asynchronously executes a guarded command in the selected task container.
    /// A dropped future transfers exact-container remote cleanup to `cleanup`; the
    /// trial lease must await that fence before artifact collection or verification.
    /// Injectable synchronous fakes retain the fallback; live providers override it.
    fn exec_captured_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
    ) -> Pin<Box<dyn Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a>> {
        Box::pin(async move { self.exec_captured(request) })
    }

    /// Executes a live shell command with a recorded in-container process group.
    /// Only the per-command deadline can recover; an enclosing Agent deadline remains terminal.
    /// Providers must return a timeout observation only after proving remote termination.
    fn exec_live_command_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        is_command_deadline: bool,
        cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
    ) -> Pin<Box<dyn Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a>> {
        let _ = is_command_deadline;
        self.exec_captured_async(request, cleanup)
    }

    /// Starts one continuously drained command. Providers must explicitly implement
    /// this capability; falling back to hard-kill timeout execution is prohibited.
    fn start_command_session_async<'a>(
        &'a self,
        _request: &'a DockerExecRequest,
        _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
    ) -> DockerCommandSessionStartFuture<'a> {
        Box::pin(async {
            Err(EvalExecutionError::UnsupportedEnforcement(
                "continuing Docker command sessions",
            ))
        })
    }

    /// Executes a verifier with bounded diagnostics and an inspected task status.
    /// Generic captured commands never opt a provider into verifier reward authority.
    fn exec_verifier_captured(
        &self,
        _: &DockerExecRequest,
    ) -> Result<DockerExecOutput, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "status-preserving captured Docker verifier execution",
        ))
    }

    /// Executes a verifier exactly like [`Self::exec_verifier`] while retaining
    /// bounded, redacted output for the trial record. Retention never fails or
    /// alters the outcome; a provider without it returns the plain status.
    fn exec_verifier_retained(
        &self,
        request: &DockerExecRequest,
    ) -> Result<RetainedVerifierExec, EvalExecutionError> {
        self.exec_verifier(request)
            .map(|status| RetainedVerifierExec::new(status, None))
    }

    /// Transfers files through the Docker provider boundary.
    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError>;

    /// Returns the created container's absolute configured working directory.
    ///
    /// Providers must return `/` when the image and container leave the working
    /// directory unset.
    fn container_workdir(&self, _: &str) -> Result<String, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "container workdir inspection",
        ))
    }

    /// Inspects the configured workdir within an enclosing phase deadline.
    fn container_workdir_bounded(
        &self,
        container: &str,
        _: Duration,
    ) -> Result<String, EvalExecutionError> {
        self.container_workdir(container)
    }

    /// Opens one declared container path as a streaming Docker archive.
    fn copy_archive(&self, _: &str, _: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
        Err(EvalExecutionError::ArtifactCollection(
            "Docker provider cannot collect artifact archives".to_owned(),
        ))
    }

    /// Opens one declared container path while enforcing its collection deadline.
    fn copy_archive_bounded(
        &self,
        container: &str,
        source: &str,
        _: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        self.copy_archive(container, source)
    }

    /// Opens the verifier reward path while enforcing its read deadline.
    ///
    /// Distinct from ordinary artifact collection: the reward read is the
    /// terminal evidence read after the verifier exec, and providers with a
    /// mediated capture plane bind it to the exact retained task generation
    /// rather than re-proving live capture-plane health. Defaults
    /// to the ordinary bounded archive read.
    fn copy_reward_archive_bounded(
        &self,
        container: &str,
        source: &str,
        deadline: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        self.copy_archive_bounded(container, source, deadline)
    }

    /// Removes a container, image, or related lease.
    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError>;
}

/// Required Docker Compose operations for a task-owned benchmark project.
///
/// Every project lifecycle operation is required, so a runtime must provide all
/// of them before it can advertise Compose support. Only the optional streaming
/// adapter spawner carries a fail-closed default.
pub trait DockerComposeRuntime: DockerRuntime {
    /// Returns the normalized JSON for the supplied read-only Compose request.
    fn compose_config(
        &self,
        request: &DockerComposeConfigRequest,
    ) -> Result<Vec<u8>, EvalExecutionError>;

    /// Builds the project images.
    fn compose_build(&self, request: &DockerComposeBuildRequest) -> Result<(), EvalExecutionError>;

    /// Starts the project services.
    fn compose_up(&self, request: &DockerComposeUpRequest) -> Result<(), EvalExecutionError>;

    /// Executes a redacted command in one project service.
    fn compose_exec(&self, request: &DockerComposeExecRequest) -> Result<(), EvalExecutionError>;

    /// Executes a verifier in one service and preserves its task exit status.
    fn compose_exec_verifier(
        &self,
        _: &DockerComposeExecRequest,
    ) -> Result<i32, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "status-preserving Compose verifier execution",
        ))
    }

    /// Returns a streaming adapter spawner for one verified Compose service.
    fn compose_adapter_spawner(
        &self,
        _: &DockerComposeAdapterSpawnerRequest,
        _: &NativeGraphAdapterAuthorization,
    ) -> Result<Rc<dyn AdapterSpawner>, EvalExecutionError> {
        Err(EvalExecutionError::UnsupportedEnforcement(
            "streaming Docker Compose adapter spawn",
        ))
    }

    /// Opens a service path as a streaming archive.
    fn compose_copy_archive(
        &self,
        request: &DockerComposeArchiveRequest,
    ) -> Result<Box<dyn Read>, EvalExecutionError>;

    /// Opens one service path while enforcing its collection deadline.
    fn compose_copy_archive_bounded(
        &self,
        request: &DockerComposeArchiveRequest,
        phase: EvalExecutionPhase,
        deadline: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError>;

    /// Copies an explicitly selected immutable snapshot path into one service.
    fn compose_copy_into(
        &self,
        request: &DockerComposeCopyRequest,
    ) -> Result<(), EvalExecutionError>;

    /// Stops one service.
    fn compose_stop_service(
        &self,
        request: &DockerComposeStopRequest,
    ) -> Result<(), EvalExecutionError>;

    /// Stops one service while enforcing a collection deadline.
    fn compose_stop_service_bounded(
        &self,
        request: &DockerComposeStopRequest,
    ) -> Result<(), EvalExecutionError>;

    /// Tears down the project and owned resources.
    fn compose_down(&self, request: &DockerComposeDownRequest) -> Result<(), EvalExecutionError>;

    /// Discovers resources matching the exact task-owned project labels.
    fn compose_owned_resources(
        &self,
        project: &ComposeProjectId,
        phase: EvalExecutionPhase,
        deadline: Duration,
    ) -> Result<OwnedComposeResources, EvalExecutionError>;

    /// Inventories only image tags stamped with this exact trial's build label.
    fn compose_owned_image_tags(
        &self,
        project: &ComposeProjectId,
        trial_label: &str,
        deadline: Duration,
    ) -> Result<Vec<String>, EvalExecutionError>;
}

/// Preflights Docker enforcement before the executor can build an image.
pub fn preflight_docker(
    runtime: &dyn DockerRuntime,
    plan: &BenchmarkExecutionPlan,
) -> Result<(), EvalExecutionError> {
    plan.validate_for(runtime.capabilities())?;
    if plan.compose().is_some() && runtime.compose_runtime().is_none() {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "Docker Compose runtime",
        ));
    }
    Ok(())
}
