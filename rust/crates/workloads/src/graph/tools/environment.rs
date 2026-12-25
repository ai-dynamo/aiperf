// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure environment-recipe resolution and capability descriptions.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display};

use serde::{Deserialize, Serialize};

use aiperf_core::model::graph::driver::{ReplayTaskIdentity, TraceEnvironmentSpec};

use super::workspace::WorkspaceSpec;

/// Failure while resolving or preparing one replay environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceEnvironmentError(String);

impl TraceEnvironmentError {
    /// Construct a contextual environment boundary failure.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for TraceEnvironmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for TraceEnvironmentError {}

/// Pure resolver for transportable trace environment specifications.
pub trait TraceEnvironmentResolver: Send + Sync {
    /// Resolve a task identity before placement provisions any worker resources.
    fn resolve(
        &self,
        task: &ReplayTaskIdentity,
    ) -> Result<TraceEnvironmentSpec, TraceEnvironmentError>;
}

/// Stock recipe family selected from a recorded task identity.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub enum EnvironmentRecipe {
    /// A staged PinchBench workspace mounted at `/workspace`.
    #[serde(rename = "pinchbench")]
    PinchBench,
    /// A SWE-Bench task rooted at `/testbed`, image-native unless a local replay stages it.
    #[serde(rename = "swebench")]
    SweBench,
    /// A digest-pinned, no-network Open Lab task workspace.
    #[serde(rename = "openlab")]
    OpenLab,
    /// An eval run trial's restored task environment.
    #[serde(rename = "eval_run")]
    EvalRun,
    /// An imported shell session's environment: the recording names no task
    /// environment of its own, so the executed image is operator-supplied or
    /// the local backend, and is reported honestly either way.
    #[serde(rename = "imported")]
    Imported,
}

/// Container network policy carried by one resolved environment.
///
/// `Disabled` is the long-standing recorded-replay guard (`--network none`).
/// `Public` is the restored truth for a task whose authored agent phase ran
/// with routable networking; it is set only by explicit restored-environment
/// constructors and is always recorded in the run's topology facts.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RestoredNetwork {
    /// No container network (`--network none`).
    #[default]
    Disabled,
    /// Routable container networking, restored from the task's authored
    /// agent-phase policy.
    Public,
}

/// Fractional-capable CPU and MiB memory bounds restored from a task's authored limits.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RestoredResources {
    /// Fractional-capable CPU bound, when authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpus: Option<aiperf_core::host_probe::cpu::CpuLimit>,
    /// Memory bound in MiB, when authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_mb: Option<u64>,
}

/// The non-image fields of a restored task environment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnvironmentRestoration {
    /// Container user agent commands run as, when the task declares one.
    pub user: Option<String>,
    /// Literal public environment bindings set on every agent command.
    pub environment: std::collections::BTreeMap<String, String>,
    /// Fractional-capable CPU and MiB memory bounds, when the task declares them.
    pub resources: Option<RestoredResources>,
    /// The task's authored, fully resolved agent-phase network.
    pub network: RestoredNetwork,
}

/// Concrete execution backend selected while resolving a trace recipe.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolExecutionBackend {
    /// Execute in a host-local persistent shell.
    Local,
    /// Execute in an isolated Docker container.
    Docker,
}

/// Default container stop and removal deadline, matching
/// `dataset.graph.container_stop_timeout_seconds`.
pub const DEFAULT_CONTAINER_STOP_TIMEOUT_NS: u64 = 5_000_000_000;
/// Default session-shell shutdown grace, matching
/// `dataset.graph.session_close_grace_seconds`.
pub const DEFAULT_SESSION_CLOSE_GRACE_NS: u64 = 1_000_000_000;
/// Floor applied to the configured grace when reaping the killed session shell.
///
/// Reaping is a local `waitpid` on a process already receiving `SIGKILL`, so the
/// configured grace needs no headroom for a daemon roundtrip. It still needs
/// enough for the scheduler to run the exiting child on a loaded host: below
/// this a completed command would fail on its own teardown.
pub const MIN_SESSION_CLOSE_GRACE_NS: u64 = 100_000_000;

/// Clock-bounded container lifecycle deadlines carried with one resolved recipe.
///
/// These are resolved once from user configuration and transported with the
/// environment, so a worker-local sandbox never reads a process-global timeout
/// while a trace is running.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ContainerLifecycleBounds {
    /// Deadline for stopping and force-removing one trace-owned container.
    pub stop_timeout_ns: u64,
    /// Deadline for reaping the killed session shell when its exec channel closes.
    pub session_close_grace_ns: u64,
}

impl Default for ContainerLifecycleBounds {
    fn default() -> Self {
        Self {
            stop_timeout_ns: DEFAULT_CONTAINER_STOP_TIMEOUT_NS,
            session_close_grace_ns: DEFAULT_SESSION_CLOSE_GRACE_NS,
        }
    }
}

impl ContainerLifecycleBounds {
    /// Convert already-validated configuration seconds, failing closed on any
    /// non-finite, non-positive, or unrepresentable value.
    pub fn from_seconds(
        stop_timeout_seconds: f64,
        session_close_grace_seconds: f64,
    ) -> Result<Self, TraceEnvironmentError> {
        Ok(Self {
            stop_timeout_ns: seconds_to_ns(
                "dataset.graph.container_stop_timeout_seconds",
                stop_timeout_seconds,
            )?,
            session_close_grace_ns: seconds_to_ns(
                "dataset.graph.session_close_grace_seconds",
                session_close_grace_seconds,
            )?,
        })
    }

    /// Deadline for reaping the killed session shell, never below
    /// [`MIN_SESSION_CLOSE_GRACE_NS`].
    #[must_use]
    pub fn exec_reap_timeout_ns(&self) -> u64 {
        self.session_close_grace_ns.max(MIN_SESSION_CLOSE_GRACE_NS)
    }

    /// Outer fence bounding the whole removal trial.
    ///
    /// Removal may spend one stop budget terminating the container and one more
    /// reaping the CLI child, so the fence is derived from the configured stop
    /// bound instead of a constant. That keeps `fence > stop_timeout_ns` true
    /// for every configurable value rather than only for the shipped default.
    #[must_use]
    pub fn removal_fence_ns(&self) -> i64 {
        i64::try_from(self.stop_timeout_ns.saturating_mul(2)).unwrap_or(i64::MAX)
    }
}

/// Optional per-command deadline resolved from `dataset.graph.command_timeout_seconds`.
///
/// Absent means the user did not configure a deadline, so each environment
/// recipe keeps its own default bound; the configured value is deliberately not
/// a floor or a cap, because it ranks directly below an authored
/// `ToolNode.timeout_ns` and above nothing else. Like [`ContainerLifecycleBounds`]
/// this is resolved once and transported with the recipe, so a worker-local
/// sandbox never reads a process-global timeout while a trace is running.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct CommandTimeoutOverride(Option<u64>);

impl CommandTimeoutOverride {
    /// No configured override; every recipe keeps its own default deadline.
    pub const NONE: Self = Self(None);

    /// Convert an optional already-range-checked configuration value, failing
    /// closed on any non-finite, non-positive, or unrepresentable value.
    pub fn from_seconds(seconds: Option<f64>) -> Result<Self, TraceEnvironmentError> {
        seconds
            .map(|seconds| seconds_to_ns("dataset.graph.command_timeout_seconds", seconds))
            .transpose()
            .map(Self)
    }

    /// Resolve the effective deadline for one recipe's default bound.
    #[must_use]
    pub fn resolve(self, recipe_default_ns: u64) -> u64 {
        self.0.unwrap_or(recipe_default_ns)
    }
}

/// Largest deadline the injected [`Clock`](aiperf_core::clock::Clock) accepts.
///
/// Every value converted here is eventually awaited as `Clock::sleep`'s `i64`
/// nanoseconds, so that type — not `u64` — is what bounds the configurable
/// range.
const MAX_CLOCK_DEADLINE_NS: f64 = i64::MAX as f64;

fn seconds_to_ns(field: &str, value: f64) -> Result<u64, TraceEnvironmentError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(TraceEnvironmentError::new(format!(
            "{field} must be a positive finite number of seconds"
        )));
    }
    let nanoseconds = value * 1e9;
    if nanoseconds >= MAX_CLOCK_DEADLINE_NS {
        return Err(TraceEnvironmentError::new(format!(
            "{field} exceeds the representable container deadline range"
        )));
    }
    let nanoseconds = nanoseconds.round() as u64;
    if nanoseconds == 0 {
        return Err(TraceEnvironmentError::new(format!(
            "{field} rounds to zero nanoseconds"
        )));
    }
    Ok(nanoseconds)
}

/// Fully resolved recipe used only while composing worker-local resources.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ResolvedTraceEnvironment {
    /// Recipe family.
    pub kind: EnvironmentRecipe,
    /// Fully resolved execution backend; workers never infer this from image text.
    pub backend: ToolExecutionBackend,
    /// Fully selected container image.
    pub image: String,
    /// Docker platform selected before sandbox creation when the recipe requires it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,
    /// Staged or image-native workspace policy.
    pub workspace: WorkspaceSpec,
    /// Container stop and session-close deadlines resolved from configuration.
    #[serde(default)]
    pub lifecycle: ContainerLifecycleBounds,
    /// Container user agent commands run as, when the task declares one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// Literal public environment bindings set on every agent command.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub environment: BTreeMap<String, String>,
    /// Fractional-capable CPU and MiB memory bounds, when the task declares them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resources: Option<RestoredResources>,
    /// Container network policy; disabled unless a restored environment
    /// declares the task's authored public agent phase.
    #[serde(default)]
    pub network: RestoredNetwork,
}

impl ResolvedTraceEnvironment {
    /// Encode this resolved tool-owned recipe for graph-program transport.
    pub fn to_spec(&self) -> Result<TraceEnvironmentSpec, TraceEnvironmentError> {
        let value = serde_json::to_value(self)
            .map_err(|error| TraceEnvironmentError::new(error.to_string()))?;
        let serde_json::Value::Object(mut fields) = value else {
            return Err(TraceEnvironmentError::new(
                "resolved trace environment did not serialize as an object",
            ));
        };
        let kind = fields
            .remove("kind")
            .and_then(|kind| kind.as_str().map(str::to_owned))
            .ok_or_else(|| {
                TraceEnvironmentError::new(
                    "resolved trace environment serialized without a recipe kind",
                )
            })?;
        Ok(TraceEnvironmentSpec {
            kind,
            data: fields.into_iter().collect(),
        })
    }

    /// Decode an already-selected graph transport recipe without consulting metadata.
    ///
    /// Deserialization is not trust: the spec round-trips through Config v2 and
    /// program metadata, so the container invariants are re-validated here —
    /// a digest-pinned image, sanitized user/environment bindings, and public
    /// networking only for an eval run's restored environment (the sealed
    /// task manifest is the only authority for routable tool containers).
    pub fn from_spec(spec: &TraceEnvironmentSpec) -> Result<Self, TraceEnvironmentError> {
        let mut fields = serde_json::Map::from_iter(spec.data.clone());
        fields.insert("kind".into(), serde_json::Value::String(spec.kind.clone()));
        let decoded: Self =
            serde_json::from_value(serde_json::Value::Object(fields)).map_err(|error| {
                TraceEnvironmentError::new(format!(
                    "invalid resolved trace environment {:?}: {error}",
                    spec.kind
                ))
            })?;
        if decoded.backend == ToolExecutionBackend::Docker
            && matches!(
                decoded.kind,
                EnvironmentRecipe::EvalRun | EnvironmentRecipe::OpenLab
            )
        {
            validate_container_facts(&decoded.image, &decoded.user, &decoded.environment)?;
        }
        if decoded.network == RestoredNetwork::Public && decoded.kind != EnvironmentRecipe::EvalRun
        {
            return Err(TraceEnvironmentError::new(
                "routable tool-container networking is restored only from a sealed eval task manifest",
            ));
        }
        Ok(decoded)
    }

    /// Builds the only Open Lab v1 environment admitted to the native tool path.
    ///
    /// The caller must have established the platform facts without provisioning a
    /// workspace or contacting the model. A mismatch is refused rather than
    /// silently accepting emulation under a native task identity.
    pub fn guarded_openlab_docker(
        image: impl Into<String>,
        requested_platform: &str,
        resolved_image_platform: &str,
        execution_platform: &str,
        workspace: WorkspaceSpec,
        lifecycle: ContainerLifecycleBounds,
    ) -> Result<Self, TraceEnvironmentError> {
        let image = image.into();
        if !is_sha256_pinned_image(&image) {
            return Err(TraceEnvironmentError::new(
                "Open Lab guarded Docker image must be pinned by a sha256 digest",
            ));
        }
        let requested_platform = validate_platform(requested_platform)?;
        let resolved_image_platform = validate_platform(resolved_image_platform)?;
        let execution_platform = validate_platform(execution_platform)?;
        if requested_platform != resolved_image_platform || requested_platform != execution_platform
        {
            return Err(TraceEnvironmentError::new(
                "Open Lab guarded Docker requested, resolved image, and execution platforms must match",
            ));
        }
        if !workspace.mount_workspace {
            return Err(TraceEnvironmentError::new(
                "Open Lab guarded Docker requires a staged workspace mount",
            ));
        }
        Ok(Self {
            kind: EnvironmentRecipe::OpenLab,
            backend: ToolExecutionBackend::Docker,
            image,
            platform: Some(requested_platform),
            workspace,
            lifecycle,
            user: None,
            environment: BTreeMap::new(),
            resources: None,
            network: RestoredNetwork::Disabled,
        })
    }

    /// Builds an eval run trial's restored environment: the trial's
    /// persisted image identity plus the task package's authored workdir,
    /// user, environment, resource bounds, network, and workspace policy.
    ///
    /// Platform facts are recorded as topology evidence (requested, resolved,
    /// emulation) rather than assumed; a missing native variant fails in the
    /// daemon's preflight, never silently under emulation.
    pub fn eval_restored_docker(
        image: impl Into<String>,
        workspace: WorkspaceSpec,
        lifecycle: ContainerLifecycleBounds,
        restoration: EnvironmentRestoration,
    ) -> Result<Self, TraceEnvironmentError> {
        let image = image.into();
        validate_container_facts(&image, &restoration.user, &restoration.environment)?;
        Ok(Self {
            kind: EnvironmentRecipe::EvalRun,
            backend: ToolExecutionBackend::Docker,
            image,
            platform: None,
            workspace,
            lifecycle,
            user: restoration.user,
            environment: restoration.environment,
            resources: restoration.resources,
            network: restoration.network,
        })
    }
}

/// The container invariants every Docker environment must satisfy, whoever
/// constructed it: a digest-pinned image, a sanitized container user, and
/// literal KEY=VALUE environment bindings.
fn validate_container_facts(
    image: &str,
    user: &Option<String>,
    environment: &BTreeMap<String, String>,
) -> Result<(), TraceEnvironmentError> {
    if !is_sha256_pinned_image(image) {
        return Err(TraceEnvironmentError::new(
            "eval replay tool image must be pinned by a sha256 digest",
        ));
    }
    if let Some(user) = user {
        let trimmed = user.trim();
        if trimmed.is_empty()
            || trimmed
                .bytes()
                .any(|byte| byte == b'=' || byte.is_ascii_control())
        {
            return Err(TraceEnvironmentError::new(
                "restored container user must be nonempty without control or `=` bytes",
            ));
        }
    }
    for (key, value) in environment {
        if key.is_empty()
            || key
                .bytes()
                .any(|byte| !(byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-')))
            || value.bytes().any(|byte| byte.is_ascii_control())
        {
            return Err(TraceEnvironmentError::new(
                "restored environment bindings must be literal KEY=VALUE without control bytes",
            ));
        }
    }
    Ok(())
}

/// A digest-pinned image: `repo@sha256:<hex>` or a bare `sha256:<hex>`
/// configuration digest (locally built task images).
fn is_sha256_pinned_image(image: &str) -> bool {
    let digest = if let Some((repository, digest)) = image.rsplit_once("@sha256:") {
        if repository.trim().is_empty() {
            return false;
        }
        digest
    } else if let Some(digest) = image.strip_prefix("sha256:") {
        digest
    } else {
        return false;
    };
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_platform(platform: &str) -> Result<String, TraceEnvironmentError> {
    let platform = platform.trim();
    if platform.is_empty()
        || platform.contains(char::is_whitespace)
        || platform.split('/').any(str::is_empty)
        || platform.split('/').count() != 2
    {
        return Err(TraceEnvironmentError::new(
            "Open Lab guarded Docker platform must use nonempty os/architecture form",
        ));
    }
    Ok(platform.to_owned())
}

/// Capability requirements checked before a sandbox is created.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolSandboxCapabilities {
    /// The backend retains filesystem state across commands.
    pub has_persistent_workspace: bool,
    /// The backend can materialize uploaded fixture files.
    pub has_workspace_materialization: bool,
    /// The backend can enforce a disabled network.
    pub has_network_disabled: bool,
    /// The backend can kill timed-out commands and their descendants.
    pub has_timeout_recycle: bool,
}

impl ToolSandboxCapabilities {
    /// Refuse a backend that cannot enforce this recipe's required isolation.
    pub fn validate(self, recipe: &ResolvedTraceEnvironment) -> Result<(), TraceEnvironmentError> {
        if !self.has_persistent_workspace || !self.has_timeout_recycle {
            return Err(TraceEnvironmentError::new(
                "tool sandbox cannot provide persistent workspace and timeout recycle",
            ));
        }
        if recipe.backend == ToolExecutionBackend::Docker && !self.has_network_disabled {
            return Err(TraceEnvironmentError::new(
                "Docker tool sandbox cannot enforce disabled network",
            ));
        }
        if recipe.workspace.mount_workspace && !self.has_workspace_materialization {
            return Err(TraceEnvironmentError::new(
                "tool sandbox cannot materialize the staged Pinch workspace",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_openlab_docker_refuses_unpinned_images_and_platform_mismatch() {
        let workspace = WorkspaceSpec {
            files: Vec::new(),
            workdir: "/workspace".into(),
            interpreter: vec!["bash".into(), "-lc".into()],
            mount_workspace: true,
            command_timeout_ns: 30_000_000_000,
        };
        let image = "registry.example/openlab/task@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let environment = ResolvedTraceEnvironment::guarded_openlab_docker(
            image,
            "linux/amd64",
            "linux/amd64",
            "linux/amd64",
            workspace.clone(),
            ContainerLifecycleBounds::default(),
        )
        .expect("digest-pinned native Docker environment is admitted");
        assert_eq!(environment.kind, EnvironmentRecipe::OpenLab);
        assert_eq!(environment.backend, ToolExecutionBackend::Docker);
        assert_eq!(environment.platform.as_deref(), Some("linux/amd64"));

        let unpinned = ResolvedTraceEnvironment::guarded_openlab_docker(
            "registry.example/openlab/task:latest",
            "linux/amd64",
            "linux/amd64",
            "linux/amd64",
            workspace.clone(),
            ContainerLifecycleBounds::default(),
        )
        .expect_err("tag-only image must not select an Open Lab task environment");
        assert_eq!(
            unpinned.to_string(),
            "Open Lab guarded Docker image must be pinned by a sha256 digest"
        );

        let mismatched_platform = ResolvedTraceEnvironment::guarded_openlab_docker(
            image,
            "linux/amd64",
            "linux/arm64",
            "linux/amd64",
            workspace,
            ContainerLifecycleBounds::default(),
        )
        .expect_err("platform substitution must fail before sandbox creation");
        assert_eq!(
            mismatched_platform.to_string(),
            "Open Lab guarded Docker requested, resolved image, and execution platforms must match"
        );
    }

    #[test]
    fn eval_restored_docker_carries_the_restored_fields() {
        let image = "registry.example/eval/task@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let restoration = EnvironmentRestoration {
            user: Some("agent".into()),
            environment: BTreeMap::from([("RUST_BACKTRACE".to_owned(), "1".to_owned())]),
            resources: Some(RestoredResources {
                cpus: Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(2_u64).unwrap()),
                memory_mb: Some(1024),
            }),
            network: RestoredNetwork::Public,
        };
        let environment = ResolvedTraceEnvironment::eval_restored_docker(
            image,
            WorkspaceSpec::image_native(
                "/testbed",
                vec!["bash".into(), "-lc".into()],
                60_000_000_000,
            ),
            ContainerLifecycleBounds::default(),
            restoration.clone(),
        )
        .expect("a digest-pinned restored environment is admitted");
        assert_eq!(environment.kind, EnvironmentRecipe::EvalRun);
        assert_eq!(environment.user.as_deref(), Some("agent"));
        assert_eq!(environment.environment.len(), 1);
        assert_eq!(
            environment
                .resources
                .and_then(|r| r.cpus)
                .and_then(aiperf_core::host_probe::cpu::CpuLimit::whole_cpus),
            Some(2)
        );
        assert_eq!(environment.network, RestoredNetwork::Public);
        // The resolved recipe survives the graph transport round-trip intact.
        let decoded = ResolvedTraceEnvironment::from_spec(&environment.to_spec().expect("spec"))
            .expect("restored environment round-trips");
        assert_eq!(decoded, environment);

        let unpinned = ResolvedTraceEnvironment::eval_restored_docker(
            "registry.example/eval/task:latest",
            WorkspaceSpec::image_native("/testbed", vec!["bash".into(), "-lc".into()], 1),
            ContainerLifecycleBounds::default(),
            EnvironmentRestoration::default(),
        )
        .expect_err("restored replay images stay digest-pinned");
        assert_eq!(
            unpinned.to_string(),
            "eval replay tool image must be pinned by a sha256 digest"
        );

        let bad_env = ResolvedTraceEnvironment::eval_restored_docker(
            image,
            WorkspaceSpec::image_native("/testbed", vec!["bash".into(), "-lc".into()], 1),
            ContainerLifecycleBounds::default(),
            EnvironmentRestoration {
                environment: BTreeMap::from([("BAD KEY".to_owned(), "x".to_owned())]),
                ..EnvironmentRestoration::default()
            },
        )
        .expect_err("restored environment bindings stay literal and safe");
        assert!(bad_env.to_string().contains("literal KEY=VALUE"));
    }

    #[test]
    fn the_shipped_lifecycle_bounds_are_pinned() {
        // This catches a silent default tightening: these are the published
        // `dataset.graph` defaults, and the fence is derived from the stop bound
        // rather than carried as its own constant.
        let bounds = ContainerLifecycleBounds::default();
        assert_eq!(bounds.stop_timeout_ns, 5_000_000_000);
        assert_eq!(bounds.session_close_grace_ns, 1_000_000_000);
        assert_eq!(bounds.exec_reap_timeout_ns(), 1_000_000_000);
        assert_eq!(bounds.removal_fence_ns(), 10_000_000_000);
    }

    #[test]
    fn the_exec_reap_floor_lifts_a_pathologically_small_grace() {
        // This catches a configured grace so small that reaping the killed
        // session shell fails a command that had already completed.
        let bounds = ContainerLifecycleBounds::from_seconds(5.0, 0.000_1)
            .expect("positive finite seconds convert to container deadlines");
        assert_eq!(bounds.session_close_grace_ns, 100_000);
        assert_eq!(bounds.exec_reap_timeout_ns(), MIN_SESSION_CLOSE_GRACE_NS);
    }

    #[test]
    fn a_configured_grace_above_the_floor_is_used_verbatim() {
        let bounds = ContainerLifecycleBounds::from_seconds(5.0, 30.0)
            .expect("positive finite seconds convert to container deadlines");
        assert_eq!(bounds.exec_reap_timeout_ns(), 30_000_000_000);
    }

    #[test]
    fn a_sub_nanosecond_deadline_is_rejected_rather_than_floored() {
        // This catches silently promoting a nonsense deadline to 1ns, which
        // reads back as a configured value nobody asked for.
        let error = CommandTimeoutOverride::from_seconds(Some(1e-12))
            .expect_err("a sub-nanosecond deadline is not a usable bound");
        assert_eq!(
            error.to_string(),
            "dataset.graph.command_timeout_seconds rounds to zero nanoseconds"
        );
    }

    #[test]
    fn a_deadline_beyond_the_clock_range_is_rejected() {
        let error = ContainerLifecycleBounds::from_seconds(1e12, 1.0)
            .expect_err("a deadline past the Clock's i64 nanoseconds is unusable");
        assert_eq!(
            error.to_string(),
            "dataset.graph.container_stop_timeout_seconds exceeds the representable \
             container deadline range"
        );
    }
}
