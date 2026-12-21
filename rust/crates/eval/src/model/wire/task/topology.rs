// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Portable Harbor Compose source documents and multi-service topology for the
//! privileged DinD Kubernetes task profile and build-only image preparation.
//!
//! Authored compose documents and the captured environment source tree remain
//! byte-exact: nothing here parses services into a reduced field subset,
//! re-pins unprepared authored images, or fabricates absent documents. An explicitly
//! prepared registry main has a final generated identity override. These values are
//! runtime-only: they never serialize into Pod metadata or command frames;
//! custody binds the canonical topology digest.
//!
//! Pinned Harbor oracle: `c3cc0d2ec06970486d80a574aa80d2a71289d762`
//! (`_GKEDinDCompose`, the generated Docker overlays, and the
//! shared `docker-compose-*.yaml` templates reproduced verbatim below).

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Duration,
};

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use sha2::{Digest, Sha256};

use crate::model::wire::image::{RegistryImageIdentity, is_sha256_hex};
use crate::model::wire::plan::ComposeProjectPlan;

/// Version marker bound into the topology custody digest.
pub const TASK_TOPOLOGY_SCHEMA: &str = "aiperf.eval.task-topology/1";

/// Pinned orchestration paths inside the DinD pod (`_COMPOSE_DIR` /
/// `_ENVIRONMENT_DIR`).
pub const DIND_COMPOSE_DIRECTORY: &str = "/harbor/compose";
/// Pinned environment directory inside the DinD pod.
pub const DIND_ENVIRONMENT_DIRECTORY: &str = "/harbor/environment";
/// Generated overlay file names (pinned Harbor).
pub const RESOURCES_COMPOSE_NAME: &str = "docker-compose-resources.json";
/// Generated environment overlay file name (pinned Harbor).
pub const ENV_COMPOSE_NAME: &str = "docker-compose-environment.json";
/// Generated build overlay file name (pinned Harbor).
pub const BUILD_COMPOSE_NAME: &str = "docker-compose-build.yaml";
/// Generated prebuilt overlay file name (pinned Harbor).
pub const PREBUILT_COMPOSE_NAME: &str = "docker-compose-prebuilt.yaml";
/// Prepared-only final main-image authority, applied after all authored overlays.
pub const PREPARED_COMPOSE_NAME: &str = "docker-compose-prepared.yaml";
/// Generated no-network overlay file name (pinned Harbor).
pub const NO_NETWORK_COMPOSE_NAME: &str = "docker-compose-no-network.yaml";
/// Extra authored overlays install under this zero-based name prefix.
pub const EXTRA_COMPOSE_PREFIX: &str = "docker-compose-extra-";
/// Native helper mount overlay (no pinned Harbor counterpart): mounts the
/// read-only helper directory into every authored service so the inner
/// command-authority helper exists before context resolution. Applied last so
/// no authored overlay can shadow the helper mount.
pub const HELPER_COMPOSE_NAME: &str = "docker-compose-helper.json";
/// The generated/agent-facing compose service (`harbor.constants.MAIN_SERVICE_NAME`).
pub const MAIN_SERVICE_NAME: &str = "main";

/// Pinned `docker-compose-build.yaml` verbatim.
pub const BUILD_COMPOSE_TEMPLATE: &str = "services:\n  main:\n    build:\n      context: ${CONTEXT_DIR}\n    pull_policy: build\n    command: [ \"sh\", \"-c\", \"sleep infinity\" ]\n";
/// Pinned `docker-compose-prebuilt.yaml` verbatim.
pub const PREBUILT_COMPOSE_TEMPLATE: &str = "services:\n  main:\n    image: ${PREBUILT_IMAGE_NAME}\n    command: [ \"sh\", \"-c\", \"sleep infinity\" ]\n";
/// Pinned `docker-compose-no-network.yaml` verbatim (main-only network cut).
pub const NO_NETWORK_COMPOSE_TEMPLATE: &str = "services:\n  main:\n    network_mode: none\n";

/// Pinned daemon/exec readiness probe interval (`_DOCKER_DAEMON_TIMEOUT_SEC`
/// and `_MAIN_CONTAINER_TIMEOUT_SEC` poll at two seconds).
pub const DAEMON_PROBE_INTERVAL: Duration = Duration::from_secs(2);
/// Pinned daemon readiness bound (60s).
pub const DAEMON_PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// How the DinD main service obtains its image, matching pinned Harbor's
/// `_use_prebuilt = not force_build and bool(docker_image)` resolution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComposeMainSource {
    /// `docker compose build` from the staged environment context tree.
    Build,
    /// Authored prebuilt image reference, applied verbatim and labelled
    /// unpinned in evidence; never re-pinned, re-tagged or silently built.
    PrebuiltAuthored(String),
    /// Prepared digest-pinned registry identity (detached/published runs).
    PrebuiltPrepared(RegistryImageIdentity),
}

/// One extra authored Compose overlay in authored order (Harbor run-level
/// `extra_docker_compose`; separate verification clears them per pinned
/// Harbor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposeOverlay {
    /// Captured source label (for example `compose-overlays/00000000.yaml`);
    /// provenance only, never re-read from a host path.
    pub source: String,
    /// Exact authored document bytes, bounded by the acquired-source limits.
    pub bytes: Vec<u8>,
}

/// Authored environment network posture for the DinD profile. An `allowlist`
/// policy has no DinD representation and is refused at binding, exactly as
/// pinned Harbor's GKE compose advertises no allowlist capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposeNetworkPolicy {
    /// Harbor's default `public` posture.
    Public,
    /// Harbor's `no-network`: appends the pinned main-only
    /// `network_mode: none` overlay; never a pod-level or NetworkPolicy claim.
    NoNetwork,
}

impl ComposeNetworkPolicy {
    /// The provider-neutral network lease this posture admits: `none` only
    /// when the pinned main-only `network_mode: none` overlay is staged and
    /// ordered to enforce it. A pod admitted under any other lease would run
    /// without the requested isolation, so the provider matches exactly and
    /// fails closed on a mismatch.
    pub const fn network_lease(self) -> &'static str {
        match self {
            Self::Public => "unrestricted",
            Self::NoNetwork => "none",
        }
    }
}

/// Portable authored Harbor Compose multi-service topology. Retains exact
/// authored bytes and decisions; the environment source-tree payload rides the
/// runtime topology request and is bound here by digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarborComposeTopology {
    /// Validated project plan: definition path, normalized service set
    /// (generated `main` plus authored services) and authored build/start
    /// deadlines. Produced by the import/binding owner.
    pub project: ComposeProjectPlan,
    /// Exact authored `environment/docker-compose.yaml` bytes. Absent when the
    /// task ships no compose definition and run-level extra overlays alone
    /// enable compose mode (pinned local-Docker semantics; the pinned GKE
    /// always-`-f` behaviour is not reproduced).
    pub compose_file: Option<Vec<u8>>,
    /// Extra authored overlays in authored order.
    pub extra_overlays: Vec<ComposeOverlay>,
    /// Main-service image provenance, resolved at binding.
    pub main_source: ComposeMainSource,
    /// Authored signed MiB request (Harbor `storage_mb`), including zero and
    /// negative values. Kubernetes receives the exact `{mb}Mi` quantity and
    /// owns resource admission; requests/emptyDir are not an enforced disk quota.
    pub storage_mb: Option<i64>,
    /// Immutable digest of the captured environment source-tree archive
    /// staged at startup; the bytes ride the runtime topology request.
    pub environment_archive_digest: ArtifactDigest,
    /// Authored writable mount-target directories created inside `main` after
    /// startup (pinned `_mount_targets(writable_only=True)` semantics).
    pub writable_mount_targets: Vec<String>,
    /// Authored environment network posture.
    pub network: ComposeNetworkPolicy,
}

impl HarborComposeTopology {
    /// Validates retained topology shape without re-parsing authored compose
    /// documents (structural validation happened at import; pinned Harbor
    /// defers field semantics to `docker compose`).
    pub fn validate(&self) -> Result<(), TaskTopologyError> {
        if self.project.services().is_empty()
            || !self
                .project
                .services()
                .iter()
                .any(|service| service.as_str() == MAIN_SERVICE_NAME)
        {
            return Err(TaskTopologyError::Invalid(
                "compose topology requires the generated main service",
            ));
        }
        if self.compose_file.is_none() && self.extra_overlays.is_empty() {
            return Err(TaskTopologyError::Invalid(
                "compose topology requires an authored compose document or extra overlays",
            ));
        }
        // Authored documents stay byte-exact: an empty compose document or
        // overlay remains an authored explicit position; only provenance
        // labels and mount targets are shape-checked.
        if self
            .extra_overlays
            .iter()
            .any(|overlay| overlay.source.is_empty())
            || self
                .writable_mount_targets
                .iter()
                .any(|target| !target.starts_with('/'))
            || matches!(&self.main_source, ComposeMainSource::PrebuiltAuthored(image) if image.is_empty())
        {
            return Err(TaskTopologyError::Invalid(
                "compose topology retains empty or non-absolute authored values",
            ));
        }
        Ok(())
    }

    /// Canonical custody digest over the schema marker, retained documents and
    /// parameters. Length-prefixed so field boundaries cannot be confused.
    pub fn custody_digest(&self) -> String {
        let mut hasher = Sha256::new();
        let mut field = |bytes: &[u8]| {
            hasher.update((bytes.len() as u64).to_be_bytes());
            hasher.update(bytes);
        };
        field(TASK_TOPOLOGY_SCHEMA.as_bytes());
        field(self.project.definition_path().as_bytes());
        for service in self.project.services() {
            field(service.as_str().as_bytes());
        }
        field(&(self.project.build_timeout().as_nanos() as u64).to_be_bytes());
        match self.project.startup_timeout() {
            Some(timeout) => field(&(timeout.as_nanos() as u64).to_be_bytes()),
            None => field(&[]),
        }
        match &self.compose_file {
            Some(bytes) => field(bytes),
            None => field(&[]),
        }
        for overlay in &self.extra_overlays {
            field(overlay.source.as_bytes());
            field(&overlay.bytes);
        }
        match &self.main_source {
            ComposeMainSource::Build => field(b"build"),
            ComposeMainSource::PrebuiltAuthored(image) => {
                field(b"prebuilt-authored");
                field(image.as_bytes());
            }
            ComposeMainSource::PrebuiltPrepared(identity) => {
                field(b"prebuilt-prepared");
                field(identity.image_reference().as_bytes());
                field(identity.config_digest.as_bytes());
                field(identity.platform.os.as_bytes());
                field(identity.platform.architecture.as_bytes());
                match &identity.platform.variant {
                    Some(variant) => {
                        field(b"variant-present");
                        field(variant.as_bytes());
                    }
                    None => field(b"variant-absent"),
                }
            }
        }
        match self.storage_mb {
            Some(mb) => {
                field(b"storage-mb");
                field(&mb.to_be_bytes());
            }
            None => field(b"storage-absent"),
        }
        field(self.environment_archive_digest.as_str().as_bytes());
        for target in &self.writable_mount_targets {
            field(target.as_bytes());
        }
        field(match self.network {
            ComposeNetworkPolicy::Public => b"public",
            ComposeNetworkPolicy::NoNetwork => b"no-network",
        });
        format!("{:x}", hasher.finalize())
    }
}

/// Exact inner-service identity and image-config material observed through the
/// outer-helper probe. The provider pins these values at activation; they are
/// observed daemon evidence, never predicted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceActivation {
    /// Compose service name (`main` for the task workload).
    pub service: String,
    /// Nested daemon container ID: the exact exec target generation.
    pub container_id: String,
    /// Container `Config.Image` reference as recorded by the daemon.
    pub image: String,
    /// Opaque daemon-local image ID (top-level `Image`), `sha256:`-prefixed.
    /// Classic stores expose a config digest; containerd stores can expose a
    /// manifest or index digest. This field alone proves neither digest domain.
    pub image_id: String,
    /// Container `Config.User` (empty when the image declares none).
    pub user: String,
    /// Container `Config.Env` entries (`KEY=VALUE`), image then authored.
    pub environment: Vec<String>,
    /// Container `Config.WorkingDir` (empty when the image declares none).
    pub working_directory: String,
    /// `State.StartedAt` timestamp as reported by the daemon.
    pub started_at: String,
    /// `State.RestartCount` at observation.
    pub restart_count: u64,
    /// Observed bind mounts of this exact container generation (`docker
    /// inspect` `Mounts`, bind entries only, in daemon order). Volume/tmpfs
    /// entries carry no authored outer-namespace origin and none is guessed.
    pub mounts: Vec<ServiceMount>,
}

/// One observed bind mount of the selected service container generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceMount {
    /// Absolute normalized bind source in the outer container's mount namespace.
    pub source: PathBuf,
    /// Absolute normalized destination inside the service container.
    pub destination: PathBuf,
    /// The daemon's reported `RW` flag for this exact mount.
    pub is_writable: bool,
}

impl ServiceMount {
    /// Absolute normalized paths only; anything else is not exact evidence.
    pub fn is_valid(&self) -> bool {
        [&self.source, &self.destination].iter().all(|path| {
            path.is_absolute()
                && path.components().all(|part| {
                    matches!(
                        part,
                        std::path::Component::RootDir | std::path::Component::Normal(_)
                    )
                })
        })
    }
}

/// Parse the observed bind mounts of a full `docker inspect` document.
/// `Mounts` must be a present array of well-formed entries; a missing key or
/// a malformed entry is evidence failure, never a silently empty observation.
/// Only bind entries alias outer-namespace paths, so only they are retained.
/// The daemon reports canonicalized absolute `Source`/`Destination` values, so
/// the normalized-path check never refuses a valid authored bind — a
/// non-normalized entry is corrupt evidence, and there is no count ceiling:
/// the bounded transport read already caps the decoded document.
pub fn parse_service_bind_mounts(
    document: &serde_json::Value,
) -> Result<Vec<ServiceMount>, TaskTopologyError> {
    let invalid =
        || TaskTopologyError::Invalid("service inspect output lacks exact Mounts evidence");
    let entries = document
        .get("Mounts")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(invalid)?;
    let mut mounts = Vec::new();
    for entry in entries {
        let text = |key: &str| entry.get(key).and_then(serde_json::Value::as_str);
        let kind = text("Type").ok_or_else(invalid)?;
        let source = Path::new(text("Source").ok_or_else(invalid)?);
        let destination = Path::new(text("Destination").ok_or_else(invalid)?);
        let is_writable = entry
            .get("RW")
            .and_then(serde_json::Value::as_bool)
            .ok_or_else(invalid)?;
        if kind != "bind" {
            continue;
        }
        let mount = ServiceMount {
            source: source.to_path_buf(),
            destination: destination.to_path_buf(),
            is_writable,
        };
        if !mount.is_valid() {
            return Err(invalid());
        }
        mounts.push(mount);
    }
    Ok(mounts)
}

impl ServiceActivation {
    /// Validates exact observed daemon evidence shape; the provider re-checks
    /// this at activation regardless of how the value was constructed.
    pub fn validate(&self) -> Result<(), TaskTopologyError> {
        if self.service.is_empty()
            || !is_sha256_hex(&self.container_id)
            || self.image.is_empty()
            || !is_sha256_hex(self.image_id.strip_prefix("sha256:").unwrap_or_default())
            || self.started_at.is_empty()
            || self.user.len() > 4096
            || self.environment.len() > 4096
            || self
                .environment
                .iter()
                .any(|entry| !entry.contains('=') || entry.contains('\0'))
            || (!self.working_directory.is_empty() && !self.working_directory.starts_with('/'))
            || self.mounts.iter().any(|mount| !mount.is_valid())
        {
            return Err(TaskTopologyError::Invalid(
                "observed service activation is not exact daemon evidence",
            ));
        }
        Ok(())
    }
}

/// Parse and validate the observed main-service inspect document emitted by
/// the startup plan's observation step (`docker inspect --format '{{json .}}'`
/// for the service's current container). The observed container must be
/// running.
pub fn parse_service_activation(
    service: &str,
    inspect_stdout: &[u8],
) -> Result<ServiceActivation, TaskTopologyError> {
    let document: serde_json::Value = serde_json::from_slice(inspect_stdout)
        .map_err(|_| TaskTopologyError::Invalid("service inspect output is not JSON"))?;
    let text = |path: &[&str]| {
        let mut value = &document;
        for key in path {
            value = value.get(*key)?;
        }
        value.as_str().map(str::to_owned)
    };
    if document
        .get("State")
        .and_then(|state| state.get("Running"))
        .and_then(serde_json::Value::as_bool)
        != Some(true)
        || text(&["State", "Status"]).as_deref() != Some("running")
    {
        return Err(TaskTopologyError::Invalid(
            "observed service container is not running",
        ));
    }
    // Config.Env entries must all be `KEY=VALUE` strings; malformed values are
    // evidence errors, never silently dropped.
    let environment = match document.get("Config").and_then(|config| config.get("Env")) {
        None => Vec::new(),
        Some(serde_json::Value::Array(entries)) => entries
            .iter()
            .map(|entry| {
                entry
                    .as_str()
                    .map(str::to_owned)
                    .ok_or(TaskTopologyError::Invalid(
                        "service inspect Config.Env contains a non-string entry",
                    ))
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => {
            return Err(TaskTopologyError::Invalid(
                "service inspect Config.Env is not an array",
            ));
        }
    };
    // `RestartCount` is a top-level container field in the daemon's inspect
    // document, not under `State`.
    let restart_count = document
        .get("RestartCount")
        .and_then(serde_json::Value::as_u64)
        .ok_or(TaskTopologyError::Invalid(
            "service inspect output lacks RestartCount",
        ))?;
    let mounts = parse_service_bind_mounts(&document)?;
    let activation = ServiceActivation {
        service: service.to_owned(),
        container_id: text(&["Id"]).ok_or(TaskTopologyError::Invalid(
            "service inspect output lacks a container Id",
        ))?,
        image: text(&["Config", "Image"]).ok_or(TaskTopologyError::Invalid(
            "service inspect output lacks Config.Image",
        ))?,
        image_id: text(&["Image"]).ok_or(TaskTopologyError::Invalid(
            "service inspect output lacks a daemon image ID",
        ))?,
        user: text(&["Config", "User"]).unwrap_or_default(),
        environment,
        working_directory: text(&["Config", "WorkingDir"]).unwrap_or_default(),
        started_at: text(&["State", "StartedAt"]).ok_or(TaskTopologyError::Invalid(
            "service inspect output lacks State.StartedAt",
        ))?,
        restart_count,
        mounts,
    };
    activation.validate()?;
    Ok(activation)
}

/// One typed startup step, executed in order by the shared factory runner over
/// the outer (bootstrap) task runtime with the injected clock. Commands are
/// literal framed argv (never shell-joined around authored material); installs
/// use the shared framed archive/member transfer authority.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskStartupStep {
    /// Install the captured environment source-tree archive into the project
    /// directory; the payload is supplied by the runtime topology request.
    InstallEnvironment {
        /// Absolute destination directory (pinned `/harbor/environment`).
        destination: String,
    },
    /// Install one exact file via the framed member transfer authority.
    InstallFile {
        /// Absolute destination path.
        destination: String,
        /// Exact file bytes.
        bytes: Vec<u8>,
        /// Applied file mode.
        mode: u32,
    },
    /// Begin the shared up/readiness window within the whole-start deadline.
    /// This runtime-only marker consumes no time and can only tighten the bound.
    BeginReadiness {
        /// Authored startup cap; absence retains the whole root deadline.
        timeout: Option<Duration>,
    },
    /// Run one literal-argv command under an explicit deadline.
    Run {
        /// Literal argv; the compose process environment rides alongside.
        argv: Vec<String>,
        /// Public process environment for the invocation.
        environment: BTreeMap<String, String>,
        /// Explicit deadline for the command.
        timeout: Duration,
    },
    /// Poll one literal-argv readiness probe until exit zero within the
    /// budget; a bound expiry is provisioning evidence, never a task verdict.
    Poll {
        /// Literal probe argv.
        argv: Vec<String>,
        /// Public process environment for the probe.
        environment: BTreeMap<String, String>,
        /// Poll interval (pinned two seconds).
        interval: Duration,
        /// Overall probe bound, charged to the provision allowance.
        timeout: Duration,
    },
    /// Observe the exact inner-service identity. The profile-owned command
    /// resolves the service's current container and writes its full
    /// `docker inspect` JSON to `output_path`; the runner framed-exports that
    /// exact file (declared digest/length, never truncated diagnostics) and
    /// parses it into [`ServiceActivation`] evidence.
    ObserveService {
        /// Observed compose service name.
        service: String,
        /// Profile-owned fixed observation argv.
        argv: Vec<String>,
        /// Fixed outer-container path receiving the inspect document.
        output_path: String,
        /// Public process environment for the observation.
        environment: BTreeMap<String, String>,
        /// Explicit deadline for the observation.
        timeout: Duration,
    },
}

/// Typed startup plan for one admitted topology profile, executed by the
/// shared factory runner before service activation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskStartupPlan {
    /// Ordered bootstrap steps.
    pub steps: Vec<TaskStartupStep>,
}

impl TaskStartupPlan {
    /// Total bounded duration of the plan's timed steps (Run/Poll/
    /// ObserveService), or `None` on overflow. Install steps carry no time
    /// budget of their own; the shared context/install allowance owns them.
    pub fn checked_timeout_sum(&self) -> Option<Duration> {
        self.steps.iter().try_fold(Duration::ZERO, |total, step| {
            let timeout = match step {
                TaskStartupStep::Run { timeout, .. }
                | TaskStartupStep::Poll { timeout, .. }
                | TaskStartupStep::ObserveService { timeout, .. } => *timeout,
                TaskStartupStep::InstallEnvironment { .. }
                | TaskStartupStep::InstallFile { .. }
                | TaskStartupStep::BeginReadiness { .. } => Duration::ZERO,
            };
            total.checked_add(timeout)
        })
    }
}

/// One compose document staged into the compose directory (generated and
/// authored overlays; the task's own `docker-compose.yaml` installs with the
/// environment source-tree archive).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposeDocument {
    /// File name within the compose directory.
    pub target: String,
    /// Exact document bytes (generated or authored verbatim).
    pub bytes: Vec<u8>,
}

/// Render ordered Harbor source documents without runtime mounts or activation.
/// The authored document remains byte-exact between the base template and the
/// explicit own-environment overlay; extra overlays preserve authored order.
/// An explicitly prepared registry main adds a final generated pin without
/// modifying those stored bytes or re-resolving its original authored selector.
pub fn render_compose_source_documents(
    source: &ComposeMainSource,
    authored: Option<&[u8]>,
    extra: &[ComposeOverlay],
    environment: &BTreeMap<String, String>,
    cpus: Option<f64>,
    memory_mb: Option<u64>,
) -> Vec<ComposeDocument> {
    let (name, template) = match source {
        ComposeMainSource::Build => (BUILD_COMPOSE_NAME, BUILD_COMPOSE_TEMPLATE),
        ComposeMainSource::PrebuiltAuthored(_) | ComposeMainSource::PrebuiltPrepared(_) => {
            (PREBUILT_COMPOSE_NAME, PREBUILT_COMPOSE_TEMPLATE)
        }
    };
    let mut documents = vec![
        ComposeDocument {
            target: RESOURCES_COMPOSE_NAME.into(),
            bytes: render_resources_overlay(cpus, memory_mb),
        },
        ComposeDocument {
            target: name.into(),
            bytes: template.as_bytes().to_vec(),
        },
    ];
    if let Some(bytes) = authored {
        documents.push(ComposeDocument {
            target: "docker-compose.yaml".into(),
            bytes: bytes.to_vec(),
        });
    }
    for (index, overlay) in extra.iter().enumerate() {
        documents.push(ComposeDocument {
            target: format!("{EXTRA_COMPOSE_PREFIX}{index}.yaml"),
            bytes: overlay.bytes.clone(),
        });
    }
    documents.push(ComposeDocument {
        target: ENV_COMPOSE_NAME.into(),
        bytes: render_env_overlay(environment),
    });
    if let ComposeMainSource::PrebuiltPrepared(identity) = source {
        // JSON string quoting is also valid YAML quoting, including for an
        // invalid caller-supplied identity; no value becomes YAML structure.
        let image = serde_json::Value::String(identity.image_reference()).to_string();
        let platform = serde_json::Value::String(format!(
            "{}/{}{}",
            identity.platform.os,
            identity.platform.architecture,
            identity
                .platform
                .variant
                .as_ref()
                .map(|variant| format!("/{variant}"))
                .unwrap_or_default(),
        ))
        .to_string();
        documents.push(ComposeDocument {
            target: PREPARED_COMPOSE_NAME.into(),
            bytes: format!(
                "services:\n  main:\n    image: {image}\n    platform: {platform}\n    build: !reset null\n    pull_policy: missing\n"
            ).into_bytes(),
        });
        // A fresh inner daemon has no proven local copy. `missing` permits
        // acquisition of this exact registry digest, not the original tag;
        // clearing build prevents authored build/policy from replacing it.
    }
    documents
}

/// Build the privileged DinD Compose startup plan from the retained topology,
/// the admitted deterministic project name, the resolved public startup
/// environment and the mechanism-rendered helper mount overlay (applied last
/// so no authored overlay can shadow it).
///
/// Overlay order matches pinned Harbor: resources override, build/prebuilt
/// template, the task's own compose document (only when present), extra
/// overlays in authored order, the environment override, the prepared-main
/// override (only for explicit registry preparation), the no-network overlay
/// (only when authored), then the native helper mount overlay.
pub fn build_dind_startup_plan(
    topology: &HarborComposeTopology,
    project_name: &str,
    startup_environment: &BTreeMap<String, String>,
    helper_mount: ComposeDocument,
    main_image_name: &str,
    cpus: Option<f64>,
    memory_mb: Option<u64>,
) -> Result<TaskStartupPlan, TaskTopologyError> {
    topology.validate()?;
    if project_name.is_empty() || helper_mount.target != HELPER_COMPOSE_NAME {
        return Err(TaskTopologyError::Invalid(
            "compose startup requires the admitted project name and helper overlay",
        ));
    }
    let compose_path = |name: &str| format!("{DIND_COMPOSE_DIRECTORY}/{name}");
    // Pinned interpolation environment: infra values overlay the authored
    // startup environment (`merge_compose_env`: base < user < infra).
    let mut compose_environment = startup_environment.clone();
    compose_environment.insert("MAIN_IMAGE_NAME".into(), main_image_name.to_owned());
    compose_environment.insert("CONTEXT_DIR".into(), DIND_ENVIRONMENT_DIRECTORY.into());
    match &topology.main_source {
        ComposeMainSource::Build => {}
        ComposeMainSource::PrebuiltAuthored(image) => {
            compose_environment.insert("PREBUILT_IMAGE_NAME".into(), image.clone());
        }
        ComposeMainSource::PrebuiltPrepared(identity) => {
            compose_environment.insert("PREBUILT_IMAGE_NAME".into(), identity.image_reference());
        }
    }
    if let Some(cpus) = cpus {
        compose_environment.insert("CPUS".into(), format!("{cpus}"));
    }
    if let Some(memory_mb) = memory_mb {
        compose_environment.insert("MEMORY".into(), format!("{memory_mb}M"));
    }
    let documents = render_compose_source_documents(
        &topology.main_source,
        topology.compose_file.as_deref(),
        &topology.extra_overlays,
        startup_environment,
        cpus,
        memory_mb,
    );
    let mut flags: Vec<_> = documents
        .iter()
        .map(|document| {
            if document.target == "docker-compose.yaml" {
                format!("{DIND_ENVIRONMENT_DIRECTORY}/docker-compose.yaml")
            } else {
                compose_path(&document.target)
            }
        })
        .collect();
    if topology.network == ComposeNetworkPolicy::NoNetwork {
        flags.push(compose_path(NO_NETWORK_COMPOSE_NAME));
    }
    // The native helper mount overlay applies last (see HELPER_COMPOSE_NAME).
    flags.push(compose_path(HELPER_COMPOSE_NAME));
    let compose_argv = |subcommand: &[&str]| {
        let mut argv: Vec<String> = vec![
            "docker".into(),
            "compose".into(),
            "-p".into(),
            project_name.to_owned(),
            "--project-directory".into(),
            DIND_ENVIRONMENT_DIRECTORY.into(),
        ];
        for path in &flags {
            argv.push("-f".into());
            argv.push(path.clone());
        }
        argv.extend(subcommand.iter().map(|argument| (*argument).to_owned()));
        argv
    };
    let install = |destination: String, bytes: Vec<u8>| TaskStartupStep::InstallFile {
        destination,
        bytes,
        mode: 0o644,
    };
    let mut steps = vec![TaskStartupStep::Poll {
        argv: vec!["docker".into(), "info".into()],
        environment: BTreeMap::new(),
        interval: DAEMON_PROBE_INTERVAL,
        timeout: DAEMON_PROBE_TIMEOUT,
    }];
    for document in documents {
        // The retained source archive already owns the authored document.
        if document.target != "docker-compose.yaml" {
            steps.push(install(compose_path(&document.target), document.bytes));
        }
    }
    if topology.network == ComposeNetworkPolicy::NoNetwork {
        steps.push(install(
            compose_path(NO_NETWORK_COMPOSE_NAME),
            NO_NETWORK_COMPOSE_TEMPLATE.as_bytes().to_vec(),
        ));
    }
    steps.push(install(
        compose_path(HELPER_COMPOSE_NAME),
        helper_mount.bytes,
    ));
    steps.push(TaskStartupStep::InstallEnvironment {
        destination: DIND_ENVIRONMENT_DIRECTORY.into(),
    });
    steps.push(TaskStartupStep::Run {
        argv: compose_argv(&["build"]),
        environment: compose_environment.clone(),
        timeout: topology.project.build_timeout(),
    });
    steps.push(TaskStartupStep::BeginReadiness {
        timeout: topology.project.startup_timeout(),
    });
    steps.push(TaskStartupStep::Run {
        // Actual Compose owns all enabled-service health/dependency readiness.
        argv: compose_argv(&["up", "-d", "--wait"]),
        environment: compose_environment.clone(),
        // The runner also retains the readiness window across later probes.
        timeout: topology
            .project
            .startup_timeout()
            .unwrap_or(topology.project.build_timeout()),
    });
    steps.push(TaskStartupStep::Poll {
        argv: compose_argv(&["exec", "-T", MAIN_SERVICE_NAME, "true"]),
        environment: compose_environment.clone(),
        interval: DAEMON_PROBE_INTERVAL,
        timeout: topology.project.build_timeout(),
    });
    steps.push(TaskStartupStep::ObserveService {
        service: MAIN_SERVICE_NAME.into(),
        argv: vec![
            "sh".into(),
            "-c".into(),
            // Profile-owned fixed probe: resolve the current container for the
            // service, then write its full inspect document in one command.
            format!(
                "set -e; id=$(docker compose -p {} --project-directory {} ps -q -- {}) && docker inspect --format '{{{{json .}}}}' \"$id\" > {}",
                shell_word(project_name),
                DIND_ENVIRONMENT_DIRECTORY,
                MAIN_SERVICE_NAME,
                OBSERVATION_OUTPUT_PATH,
            ),
        ],
        output_path: OBSERVATION_OUTPUT_PATH.into(),
        environment: compose_environment,
        timeout: topology.project.build_timeout(),
    });
    Ok(TaskStartupPlan { steps })
}

/// Fixed outer-container path receiving the observed service inspect document.
pub const OBSERVATION_OUTPUT_PATH: &str = "/tmp/aiperf-dind-service-activation.json";

/// Minimal shell word quoting for the profile-owned observation probe. The
/// admitted project name is already a bounded DNS label; quoting is a
/// deterministic guard, never applied to authored material.
fn shell_word(value: &str) -> String {
    if value
        .bytes()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        value.to_owned()
    } else {
        format!("'{value}'")
    }
}

/// Render the generated resources overlay (pinned
/// `write_resources_compose_file` under the GKE AUTO request mode:
/// reservations only, no limits block; the outer pod cgroup is the real
/// ceiling).
pub fn render_resources_overlay(cpus: Option<f64>, memory_mb: Option<u64>) -> Vec<u8> {
    let mut reservations = serde_json::Map::new();
    if let Some(cpus) = cpus {
        reservations.insert("cpus".into(), format!("{cpus}").into());
    }
    if let Some(memory_mb) = memory_mb {
        reservations.insert("memory".into(), format!("{memory_mb}M").into());
    }
    let main = if reservations.is_empty() {
        serde_json::Map::new()
    } else {
        serde_json::Map::from_iter([(
            "deploy".into(),
            serde_json::json!({ "resources": { "reservations": reservations } }),
        )])
    };
    serde_json::to_string_pretty(&serde_json::json!({ "services": { "main": main } }))
        .unwrap_or_else(|_| "{}".into())
        .into_bytes()
}

/// Render the generated startup-environment override (pinned
/// `write_env_compose_file`: task env injected into the main service).
pub fn render_env_overlay(environment: &BTreeMap<String, String>) -> Vec<u8> {
    serde_json::to_string_pretty(&serde_json::json!({
        "services": { "main": { "environment": environment } }
    }))
    .unwrap_or_else(|_| "{}".into())
    .into_bytes()
}

/// Invalid portable topology authoring or observation. Diagnostics never echo
/// untrusted document bytes.
#[derive(Debug)]
pub enum TaskTopologyError {
    /// The retained topology or observed evidence is malformed.
    Invalid(&'static str),
}

impl std::fmt::Display for TaskTopologyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(reason) => write!(formatter, "invalid compose topology: {reason}"),
        }
    }
}

impl std::error::Error for TaskTopologyError {}

#[cfg(test)]
mod tests;
