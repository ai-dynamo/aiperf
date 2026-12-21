// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The Docker [`TaskMechanism`]: exact container lifecycle beneath the shared
//! task runtime.
//!
//! This adapter is deliberately effect-only. Admission is pure local
//! validation with no daemon calls (the task context resolves after readiness
//! from the exact container's materialized config), creation preserves the
//! image ENTRYPOINT with the pinned Harbor keepalive argument, commands reach
//! the task through the static framed helper over `docker exec -i`, and
//! deletion addresses the exact container generation.
//! Pending-open custody, command slots, framing, settlement and evidence all
//! live in the shared runtime (`aiperf-eval-execution::task_runtime`); this
//! module never reimplements them. Image build/commit, Compose projects and
//! the NativeGraph/profile paths stay in their existing concrete owners.

use std::{
    cell::RefCell,
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Stdio,
    rc::{Rc, Weak},
};

use crate::docker::runtime::{
    classify_invisible_bind_source, material_root_override, trial_tempdir_in,
};
#[cfg(unix)]
use crate::execution::Deadline;
use crate::execution::contracts::execution::RUN_LABEL;
#[cfg(unix)]
use crate::execution::task_custody::recording::TaskResourceCustodyRecovery;
use crate::execution::task_runtime::{
    HelperTransport, LocalBoxFuture, OrphanSweepBounds, OrphanSweeper, PreparedTaskOpen,
    TaskAdmissionRequest, TaskContextRequest, TaskHomePolicy, TaskMechanism, TaskMechanismSource,
    TaskPreparationRetirement, TaskUserResolution,
};
use crate::model::wire::task::runtime::{
    DeletionObservation, HelperExit, HelperMode, OwnedTaskIdentity, TargetObservation,
    TaskPathProtections, TaskRuntimeError,
};
#[cfg(unix)]
use crate::model::wire::task::runtime::{TaskCustodyPrefix, TaskRole, TrialExecutionContext};
use aiperf_core::clock::Clock;
use aiperf_core::clock::timeout;
use aiperf_workloads::agent::api::environment::{EnvLabel, ResolvedEnvironmentSpec};
use tokio::io::AsyncReadExt;

use crate::docker::MAX_DOCKER_COMMAND_OUTPUT_BYTES;
use crate::docker::command_timeout::{
    AUTHORITY_EXECUTABLE, append_authority_mounts, append_workspace_bind,
    command_authority_available, validate_authority_inspect, validate_authority_staging,
};
use crate::docker::networks::{
    PUBLIC_NETWORK_ENSURE_BOUND, PUBLIC_NETWORK_LEASE, ensure_public_network_with,
};
use crate::docker::process::spawn_host_command_retried_async;
use crate::docker::{AUTHORITY_SOURCE_DIRECTORY, AUTHORITY_TARGET, EvalExecutionError};

mod connection;
use connection::{DockerConnectionSelection, QualifiedDockerConnection};
#[cfg(unix)]
pub mod ownership;

#[cfg(test)]
#[path = "task_mechanism/policy_tests.rs"]
mod tests;

#[cfg(all(unix, any(test, feature = "test-util")))]
#[doc(hidden)]
pub mod probe;

/// Backend identity reported in every Docker task identity.
pub const DOCKER_TASK_BACKEND: &str = "docker-cli";

/// Exact task-ownership label stamped at create and re-verified on every
/// inspect and delete, so a recycled name can never be silently adopted.
pub(crate) const TASK_LABEL: &str = "aiperf.eval.task";

/// The daemon's default `PATH` for a Linux container (Moby
/// `oci.DefaultPathEnv`): the first entry of the daemon-composed environment,
/// before the actual container `HOSTNAME`, the image's materialized
/// `Config.Env`, and the authored overlays that may override it.
const DEFAULT_ENV_PATH: &str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";

/// The trusted helper's exec identity: the container's root user and group,
/// independent of the image's configured USER. The helper's Harness
/// operations (staging ownership, fchown) require it. Authored per-command
/// identities still travel in framed Start requests, and the image's
/// ENTRYPOINT process keeps its configured user.
const HELPER_USER: &str = "0:0";

/// The composed container name stays well inside daemon path limits.
const MAX_CONTAINER_NAME_LEN: usize = 200;
/// The task id is a name component; keep the composed name bounded.
const MAX_TASK_ID_LEN: usize = 128;
/// Bound on a daemon diagnostic stream the adapter reads (never secret-bearing:
/// create/start/rm/inspect argv carry no authored values or credentials).
const MAX_DIAGNOSTIC_BYTES: usize = 64 * 1024;

/// Own a CLI child through normal exit or cancellation of its caller's future.
/// Dropping the child alone sends a kill but does not await its final status.
struct CliChild {
    child: Option<tokio::process::Child>,
}

impl CliChild {
    fn finish(mut self) {
        // The joined wait has already reaped the process; disarm cancellation.
        drop(self.child.take());
    }
}

impl Drop for CliChild {
    fn drop(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        if let Err(error) = child.start_kill() {
            tracing::warn!(%error, "failed to kill cancelled Docker CLI client");
        }
        // Waiting here is impossible during drop. When a runtime is current, keep
        // only the child handle in a task so the killed CLI is awaited; outside
        // one (a LocalSet torn down after `block_on`), `kill_on_drop` plus
        // Tokio's orphan reaper settle it without a panic.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                if let Err(error) = child.wait().await {
                    tracing::warn!(%error, "failed to reap cancelled Docker CLI client");
                }
            });
        }
    }
}

/// Thread-safe composition source; each worker builds its own local mechanism.
///
/// The source captures no cancellation source and no run label: cancellation
/// rides the shared runtime's deadlines (dropping an adapter future kills only
/// the local CLI client), and the run label arrives per task on
/// [`TaskAdmissionRequest::label`], stamped as the sweep backstop at create.
#[derive(Clone)]
pub struct DockerTaskMechanismSource {
    selection: std::sync::Arc<DockerConnectionSelection>,
}

impl std::fmt::Debug for DockerTaskMechanismSource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DockerTaskMechanismSource")
            .finish_non_exhaustive()
    }
}

impl Default for DockerTaskMechanismSource {
    fn default() -> Self {
        Self::new()
    }
}

impl DockerTaskMechanismSource {
    /// Retain the original private CLI selection without contacting a daemon.
    pub fn new() -> Self {
        Self {
            selection: std::sync::Arc::new(DockerConnectionSelection::capture()),
        }
    }
}

impl TaskMechanismSource for DockerTaskMechanismSource {
    fn ordinary_runtime_facts(
        &self,
    ) -> Result<crate::model::wire::task::runtime::TaskMechanismFacts, TaskRuntimeError> {
        use crate::model::wire::task::runtime::{
            TaskBackendClass, TaskMechanismBackend, TaskMechanismFacts, TaskStartupDisclosure,
        };
        if !command_authority_available() {
            return Err(TaskRuntimeError::Admission);
        }
        Ok(TaskMechanismFacts {
            backend: TaskMechanismBackend::Container(TaskBackendClass::Docker),
            helper_protocol_version: crate::model::wire::task::protocol::VERSION,
            supports_agent_protocol: false,
            startup: Some(TaskStartupDisclosure::docker()),
        })
    }

    /// The host CLI's containers are real external custody: a superseded
    /// generation is deleted by exact ID rather than released over
    /// unaccounted resources, so each trial root binds per-(generation, role)
    /// custody journals.
    fn binds_trial_custody_directory(&self) -> bool {
        true
    }

    /// The journal, not a source-owned ledger, is how a resumed run learns
    /// which executions still hold external custody: unmatched starts stay
    /// quarantined until a sweep proves release.
    fn reconstructs_journal_custody(&self) -> bool {
        true
    }

    fn image_runtime(
        &self,
        clock: &Rc<dyn Clock>,
        cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
        run_label: Option<&EnvLabel>,
    ) -> Option<Rc<dyn crate::execution::contracts::execution::DockerRuntime>> {
        Some(Rc::new(
            crate::docker::DockerCliRuntime::agent_environment_runtime(clock.clone())
                .with_cancellation(cancellation)
                .with_run_label(run_label.map(|label| label.as_str().to_owned())),
        ))
    }

    #[cfg(unix)]
    fn reconcile_verifier_custody<'a>(
        &'a self,
        directory: &'a std::fs::File,
        execution: &'a TrialExecutionContext,
        clock: &'a Rc<dyn Clock>,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCustodyPrefix, TaskRuntimeError>> {
        Box::pin(async move {
            let mut recovery = TaskResourceCustodyRecovery::open_existing(
                directory,
                execution,
                TaskRole::Verifier,
            )?;
            let scope = recovery.recovery_scope()?;
            let mechanism =
                DockerTaskMechanism::with_selection(clock.clone(), self.selection.clone())?;
            let backend = mechanism.qualify_cleanup(&scope, deadline).await?;
            recovery
                .reconcile(&backend, clock, deadline)
                .await
                .map(|readback| readback.prefix)
        })
    }

    fn open_orphan_sweeper(
        &self,
        _clock: &Rc<dyn Clock>,
        bounds: OrphanSweepBounds,
    ) -> Option<Rc<dyn OrphanSweeper>> {
        Some(Rc::new(DockerLabelSweeper { bounds }))
    }

    fn build(
        &self,
        _worker_id: &str,
        clock: &Rc<dyn Clock>,
    ) -> Result<Rc<dyn TaskMechanism>, TaskRuntimeError> {
        Ok(Rc::new(DockerTaskMechanism::with_selection(
            clock.clone(),
            self.selection.clone(),
        )?))
    }
}

/// The Docker run-label orphan backstop over the host CLI.
///
/// It runs the same two passes as the agent environment factory's sweep, on a
/// blocking thread with its own bounds, so it takes no injected worker clock.
/// The bounds are the caller's policy, not a provider default: a suite
/// coordinator resuming a run and an independent worker have different listing
/// costs.
struct DockerLabelSweeper {
    bounds: OrphanSweepBounds,
}

impl OrphanSweeper for DockerLabelSweeper {
    fn bounds(&self) -> OrphanSweepBounds {
        self.bounds
    }

    fn sweep<'a>(
        &'a self,
        label: &'a EnvLabel,
    ) -> LocalBoxFuture<'a, Result<u64, TaskRuntimeError>> {
        Box::pin(async move {
            match crate::docker::sweep_run_label(
                label.as_str(),
                self.bounds.listing,
                self.bounds.removal,
            )
            .await
            {
                Ok(removed) => Ok(removed as u64),
                Err(error) => {
                    // The trait carries uncertainty without a payload, so the
                    // cause is reported here or it is lost.
                    tracing::warn!(%error, label = label.as_str(), "Docker run-label sweep failed");
                    Err(TaskRuntimeError::Uncertain)
                }
            }
        })
    }
}

/// The worker-local Docker task mechanism.
///
/// Async-native: every daemon operation is a bounded `tokio` child with
/// `kill_on_drop`, so the shared runtime's deadlines and custody decide
/// cancellation; this provider never runs a second cleanup lifecycle.
pub struct DockerTaskMechanism {
    /// Descriptive admission label only, never qualified daemon provenance.
    site: String,
    selection: std::sync::Arc<DockerConnectionSelection>,
    connection: tokio::sync::OnceCell<QualifiedDockerConnection>,
    /// The Docker CLI binary; tests inject a fixture path.
    cli: String,
    clock: Rc<dyn Clock>,
    /// Lightweight never-reused IDs; bound or unresolved work keeps a strong pin.
    prepared: RefCell<BTreeMap<String, DockerTaskPreparation>>,
}

struct DockerTaskPreparation {
    preparation: Weak<PreparedDockerTask>,
    unresolved: Option<Rc<PreparedDockerTask>>,
}

/// The exact container's materialized config, read post-ready from the pinned
/// generation: the daemon has already applied the image's authored config.
struct ResolvedContainerConfig {
    /// The exact container startup cwd, before any phase overlay.
    working_directory: String,
    /// The configured user (numeric or named), empty when unset.
    user: String,
    /// The container's configured hostname (the daemon's default short ID).
    hostname: String,
    /// The materialized `Config.Env`, parsed into name/value pairs.
    environment: BTreeMap<String, String>,
}

/// Provider-owned immutable preparation plus the generation it pins at create.
struct PreparedDockerTask {
    identity: OwnedTaskIdentity,
    #[cfg(unix)]
    execution: Option<crate::model::wire::task::runtime::TrialExecutionContext>,
    qualified_site: std::cell::OnceCell<String>,
    material: std::cell::OnceCell<PreparedMaterial>,
    #[cfg(unix)]
    ownership: std::cell::OnceCell<ownership::OriginalDockerRunOwnership>,
    image_platform: Option<String>,
    label: String,
    network_lease: String,
    workdir: String,
    cpus: Option<aiperf_core::host_probe::cpu::CpuLimit>,
    memory_bytes: Option<u64>,
    gpus: u64,
    workspace: Option<(PathBuf, String)>,
    /// The exact container ID, pinned by the first successful observation.
    generation: RefCell<Option<String>>,
    /// The observed start generation (`State.StartedAt`, `RestartCount`),
    /// pinned by the first ready observation. A moved start generation under
    /// the unchanged container ID and image is a followed restart (Harbor
    /// by-name exec parity); authority-resolved recreates separately re-pin
    /// the container generation and record any resolved image move.
    incarnation: RefCell<Option<(String, u64)>>,
    /// The observed bind-mount set, pinned by the first observation; a
    /// recreate must present exactly the same mounts (mounts are fixed at
    /// create, so a changed set means different content).
    mounts: RefCell<Option<Vec<crate::model::wire::task::topology::ServiceMount>>>,
    /// Resolved immutable image ID observed with the original container generation.
    resolved_image_id: RefCell<Option<String>>,
    /// Immutable command defaults, bound to this container generation and image.
    command_base: RefCell<Option<TaskContextRequest>>,
    /// Environment-owned authority staging when the task declared no
    /// workspace; held until the container's deletion is observed absent.
    staging: RefCell<Option<tempfile::TempDir>>,
    /// Set while the `docker create` client call is in flight and left set only
    /// if that call is dropped mid-flight. Killing the client does not prove the
    /// daemon abandoned the request, so while set an absent inspect of the
    /// unpinned name is not evidence of release.
    is_create_unsettled: std::cell::Cell<bool>,
}

struct PreparedMaterial {
    #[cfg(unix)]
    root: PathBuf,
    arguments: Vec<String>,
}

impl PreparedDockerTask {
    fn current_identity(&self) -> OwnedTaskIdentity {
        let mut identity = self.identity.clone();
        if let Some(site) = self.qualified_site.get() {
            identity.site.clone_from(site);
        }
        identity
    }
}

impl DockerTaskMechanism {
    /// Creates the worker-local provider after the command-authority preflight:
    /// a degraded build (empty static helper bytes) refuses here and again at
    /// every admission, so construction and per-task admission cannot disagree.
    pub fn new(clock: Rc<dyn Clock>) -> Result<Self, TaskRuntimeError> {
        Self::with_selection(
            clock,
            std::sync::Arc::new(DockerConnectionSelection::capture()),
        )
    }

    fn with_selection(
        clock: Rc<dyn Clock>,
        selection: std::sync::Arc<DockerConnectionSelection>,
    ) -> Result<Self, TaskRuntimeError> {
        if !command_authority_available() {
            return Err(TaskRuntimeError::Admission);
        }
        Ok(Self {
            site: docker_site(),
            selection,
            connection: tokio::sync::OnceCell::new(),
            cli: "docker".to_owned(),
            clock,
            prepared: RefCell::new(BTreeMap::new()),
        })
    }

    /// Test-support hook: a Unix fixture CLI path replaces the `docker` binary.
    /// Available only to tests and the `test-util` fixture export; production
    /// builds keep the real CLI.
    #[cfg(all(unix, any(test, feature = "test-util")))]
    pub fn with_cli_for_test(cli: &str, clock: Rc<dyn Clock>) -> Result<Self, TaskRuntimeError> {
        let mut mechanism = Self::new(clock)?;
        mechanism.cli = cli.to_owned();
        Ok(mechanism)
    }

    /// The validated preparation for an identity, refusing foreign or
    /// unpinned replacements rather than adopting them.
    /// The task's preparation, keyed by task_id without the current
    /// generation pin: only used to delete a superseded predecessor by ID,
    /// where the ownership label is the authority.
    fn predecessor_preparation(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<Rc<PreparedDockerTask>, TaskRuntimeError> {
        let prepared = self
            .prepared
            .borrow()
            .get(&target.task_id)
            .and_then(|entry| entry.preparation.upgrade())
            .ok_or(TaskRuntimeError::Identity)?;
        if prepared.qualified_site.get().is_none() {
            return Err(TaskRuntimeError::Admission);
        }
        let expected = prepared.current_identity();
        if target.backend != expected.backend
            || target.site != expected.site
            || target.resource != expected.resource
            || target.container != expected.container
            || target.image != expected.image
        {
            return Err(TaskRuntimeError::Identity);
        }
        Ok(prepared)
    }

    fn admitted_preparation(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<Rc<PreparedDockerTask>, TaskRuntimeError> {
        let prepared = self
            .prepared
            .borrow()
            .get(&target.task_id)
            .and_then(|entry| entry.preparation.upgrade())
            .ok_or(TaskRuntimeError::Identity)?;
        let expected = prepared.current_identity();
        if target.backend != expected.backend
            || target.site != expected.site
            || target.resource != expected.resource
            || target.container != expected.container
            || target.image != expected.image
            || (!target.generation.is_empty()
                && prepared
                    .generation
                    .borrow()
                    .as_ref()
                    .is_some_and(|pinned| pinned != &target.generation))
        {
            return Err(TaskRuntimeError::Identity);
        }
        Ok(prepared)
    }

    fn preparation(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<Rc<PreparedDockerTask>, TaskRuntimeError> {
        let prepared = self.admitted_preparation(target)?;
        if prepared.qualified_site.get().is_none() {
            return Err(TaskRuntimeError::Admission);
        }
        Ok(prepared)
    }

    fn retain_preparation(
        &self,
        prepared: &Rc<PreparedDockerTask>,
    ) -> Result<(), TaskRuntimeError> {
        let mut entries = self.prepared.borrow_mut();
        let entry = entries
            .get_mut(&prepared.identity.task_id)
            .ok_or(TaskRuntimeError::Identity)?;
        if !std::ptr::eq(entry.preparation.as_ptr(), Rc::as_ptr(prepared)) {
            return Err(TaskRuntimeError::Identity);
        }
        entry.unresolved = Some(prepared.clone());
        Ok(())
    }

    fn prepare_material(
        prepared: &PreparedDockerTask,
    ) -> Result<&PreparedMaterial, TaskRuntimeError> {
        if let Some(material) = prepared.material.get() {
            return Ok(material);
        }
        let (workspace, target) = match &prepared.workspace {
            Some((host, target)) => (host.clone(), Some(target.clone())),
            None => {
                // Without a task workspace the authority stages into an
                // environment-owned directory under the material root, held
                // until this container's proven deletion.
                let staging = trial_tempdir_in(material_root_override().as_deref(), "aiperf-task-")
                    .map_err(|_| TaskRuntimeError::Admission)?;
                let path = staging.path().to_path_buf();
                *prepared.staging.borrow_mut() = Some(staging);
                (path, None)
            }
        };
        let workspace = validate_authority_staging(&workspace, target.as_deref())
            .map_err(|_| TaskRuntimeError::Admission)?;
        let mut arguments = Vec::new();
        if let Some(target) = &target {
            append_workspace_bind(&mut arguments, &workspace, target)
                .map_err(|_| TaskRuntimeError::Admission)?;
        }
        // The writable workspace alias is bound BEFORE the authority's
        // readonly mount and mask, so the mask shadows it.
        append_authority_mounts(&mut arguments, &workspace, target.as_deref())
            .map_err(|_| TaskRuntimeError::Admission)?;
        prepared
            .material
            .set(PreparedMaterial {
                #[cfg(unix)]
                root: workspace,
                arguments,
            })
            .map_err(|_| TaskRuntimeError::Identity)?;
        prepared.material.get().ok_or(TaskRuntimeError::Identity)
    }

    async fn run_cli(
        &self,
        arguments: &[&str],
        max_stdout: usize,
    ) -> Result<CliOutcome, TaskRuntimeError> {
        self.run_cli_command(self.qualified_cli().await?, arguments, max_stdout)
            .await
    }

    /// One bounded async CLI kernel for original-selection probes and effects.
    /// Diagnostics are capped and caller cancellation kills this local client.
    /// Transient host spawn refusals (EAGAIN, ENOMEM, ETXTBSY) are retried on
    /// the injected clock before the client is reported as a transport failure.
    async fn run_cli_command(
        &self,
        mut command: tokio::process::Command,
        arguments: &[&str],
        max_stdout: usize,
    ) -> Result<CliOutcome, TaskRuntimeError> {
        command
            .args(arguments)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child = CliChild {
            child: Some(
                spawn_host_command_retried_async(&mut command, &self.clock)
                    .await
                    .map_err(|_| TaskRuntimeError::Transport)?,
            ),
        };
        let process = child.child.as_mut().ok_or(TaskRuntimeError::Transport)?;
        let mut stdout = process.stdout.take().ok_or(TaskRuntimeError::Transport)?;
        let mut stderr = process.stderr.take().ok_or(TaskRuntimeError::Transport)?;
        let (status, output, diagnostic) = tokio::join!(
            process.wait(),
            drain_bounded(&mut stdout, max_stdout),
            drain_bounded(&mut stderr, MAX_DIAGNOSTIC_BYTES),
        );
        child.finish();
        let (stdout, is_stdout_truncated) = output.map_err(|_| TaskRuntimeError::Transport)?;
        Ok(CliOutcome {
            status: status.map_err(|_| TaskRuntimeError::Transport)?,
            stdout,
            is_stdout_truncated,
            stderr: diagnostic.map_err(|_| TaskRuntimeError::Transport)?.0,
        })
    }

    /// Provision the provider-owned public bridge only under create custody.
    /// The owner supplies the inspect/create/adopt policy; the mechanism supplies
    /// async process IO. Every ensure re-qualifies the bridge with a fresh
    /// inspect — there is no memo, so a bridge replaced under the same name
    /// (for example recreated internal) fails closed instead of passing on
    /// stale state. Dropping the clock-bounded future kills its CLI client.
    async fn ensure_public_network(&self) -> Result<(), TaskRuntimeError> {
        let ensure = ensure_public_network_with(|arguments| async move {
            let outcome = self
                .run_cli(arguments, MAX_DIAGNOSTIC_BYTES)
                .await
                .map_err(|_| EvalExecutionError::ProcessSpawn("Docker public network".into()))?;
            if outcome.status.success() {
                Ok(outcome.stdout)
            } else {
                // Never retain daemon diagnostics in task metadata or errors.
                Err(EvalExecutionError::ProcessFailure(
                    "Docker public network".into(),
                ))
            }
        });
        timeout(
            &self.clock,
            PUBLIC_NETWORK_ENSURE_BOUND.as_nanos() as i64,
            ensure,
        )
        .await
        .map_err(|_| TaskRuntimeError::Deadline)?
        .map_err(|error| match error {
            EvalExecutionError::UnsupportedEnforcement(_) => TaskRuntimeError::Admission,
            _ => TaskRuntimeError::Transport,
        })
    }

    /// Inspects one container by exact name or ID through the daemon's own
    /// bounded JSON record. Absence is `Ok(None)`; any other failure refuses.
    async fn inspect_container(
        &self,
        name_or_id: &str,
    ) -> Result<Option<InspectedContainer>, TaskRuntimeError> {
        let outcome = self
            .run_cli(
                &["container", "inspect", "--format", "{{json .}}", name_or_id],
                MAX_DOCKER_COMMAND_OUTPUT_BYTES,
            )
            .await?;
        if !outcome.status.success() {
            if reports_absent_container(&outcome.stdout, &outcome.stderr, name_or_id) {
                return Ok(None);
            }
            return Err(TaskRuntimeError::Transport);
        }
        parse_inspected_container(&outcome.stdout).map(Some)
    }

    /// Inspects and proves the prepared task's exact container: name,
    /// ownership label, authority mount/mask admission and image identity,
    /// pinning the generation on first observation. A same-generation restart
    /// (unchanged ID and image, moved start generation) is followed and
    /// surfaced as transition evidence. An authority-resolved replacement is
    /// followed as a recreate, including any resolved image move; unproven
    /// identity or create-time mount changes fail closed.
    fn prove_container(
        &self,
        prepared: &PreparedDockerTask,
        record: InspectedContainer,
        previous_generation_retired: bool,
        previous_generation_absent: bool,
    ) -> Result<TargetObservation, TaskRuntimeError> {
        if record.name != format!("/{}", prepared.identity.resource)
            || record.task_label.as_deref() != Some(prepared.identity.task_id.as_str())
        {
            return Err(TaskRuntimeError::Identity);
        }
        // Recreate-following (Harbor by-name parity): the ownership authority
        // is the never-reused name plus the task label (checked above); a
        // changed container ID under that authority is a recreate and is
        // followed with the transition recorded for custody. A tag move
        // changes the resolved digest: it is followed but recorded, never
        // silent.
        let recreate = if prepared
            .generation
            .borrow()
            .as_ref()
            .is_some_and(|pinned| *pinned != record.id)
        {
            // A recreate must keep the exact create-time reference (a tag
            // move moves only the digest, recorded below) and the exact
            // bind-mount set (mounts are fixed at create, so a changed set
            // means different content). Failing closed here keeps the pins.
            if record.config_image != prepared.identity.image {
                return Err(TaskRuntimeError::Identity);
            }
            let pinned_mounts = prepared.mounts.borrow();
            if pinned_mounts
                .as_ref()
                .is_some_and(|pinned| *pinned != record.mounts)
            {
                return Err(TaskRuntimeError::Identity);
            }
            let previous = prepared.incarnation.borrow().clone();
            let mut previous_identity = prepared.current_identity();
            previous_identity.generation = prepared.generation.borrow().clone().unwrap_or_default();
            let transition = crate::model::wire::task::runtime::RecreateTransition {
                previous_identity,
                previous_image_id: prepared
                    .resolved_image_id
                    .borrow()
                    .clone()
                    .unwrap_or_default(),
                observed_image_id: record.image.clone(),
                previous_generation_retired,
                previous_generation_absent,
                previous_started_at: previous.clone().map(|pin| pin.0).unwrap_or_default(),
                observed_started_at: record.started_at.clone(),
                previous_restart_count: previous.map(|pin| pin.1).unwrap_or(0),
                observed_restart_count: record.restart_count,
            };
            *prepared.generation.borrow_mut() = Some(record.id.clone());
            Some(transition)
        } else {
            None
        };
        {
            let mut pinned = prepared.generation.borrow_mut();
            if pinned.is_none() {
                *pinned = Some(record.id.clone());
            }
        }
        {
            let mut pinned = prepared.mounts.borrow_mut();
            if pinned.is_none() {
                *pinned = Some(record.mounts.clone());
            }
        }
        verify_image_identity(&prepared.identity.image, &record)?;
        if !crate::model::wire::image::is_sha256_digest(&record.image) {
            return Err(TaskRuntimeError::Identity);
        }
        {
            let mut pinned = prepared.resolved_image_id.borrow_mut();
            if pinned
                .as_ref()
                .is_some_and(|pinned| pinned != &record.image)
            {
                // The resolved digest may only move across a recreate.
                if recreate.is_none() {
                    return Err(TaskRuntimeError::Identity);
                }
            }
            if pinned.is_none() || recreate.is_some() {
                *pinned = Some(record.image.clone());
            }
        }
        let mut identity = prepared.current_identity();
        identity.generation = record.id.clone();
        if !record.running {
            // A workload that is not running is observed, never repaired: a
            // stop (or the down window of a restart) is not an identity
            // change, and the shared runtime fails commands against it
            // naturally instead of losing the sandbox. The start-generation
            // pin advances on a ready observation below — and must also
            // advance on a stopped recreate, or the later start of the new
            // container would misread as a restart of the old one.
            if recreate.is_some() {
                *prepared.incarnation.borrow_mut() =
                    Some((record.started_at.clone(), record.restart_count));
            }
            return Ok(TargetObservation {
                identity,
                is_admitted: true,
                is_ready: false,
                context: None,
                restart: None,
                recreate,
            });
        }
        validate_authority_inspect(&record.raw, &prepared.identity.resource)
            .map_err(|_| TaskRuntimeError::Identity)?;
        // Restart-following (Harbor by-name exec parity): the exec target
        // pins the container ID, which a restart keeps; a moved start
        // generation under the unchanged ID/image is followed and surfaced
        // separately from the authority-resolved recreate above. Unproven
        // identity or changed create-time mounts are rejected.
        let restart = {
            let observed = (record.started_at.clone(), record.restart_count);
            let mut pinned = prepared.incarnation.borrow_mut();
            match pinned.as_ref() {
                // A recreate re-pins the start generation to the new
                // container; it is recorded as a recreate, never a restart.
                _ if recreate.is_some() => {
                    *pinned = Some(observed);
                    None
                }
                Some(pin) if *pin != observed => {
                    let transition = crate::model::wire::task::runtime::RestartTransition {
                        previous_started_at: pin.0.clone(),
                        observed_started_at: observed.0.clone(),
                        previous_restart_count: pin.1,
                        observed_restart_count: observed.1,
                    };
                    *pinned = Some(observed);
                    Some(transition)
                }
                Some(_) => None,
                None => {
                    *pinned = Some(observed);
                    None
                }
            }
        };
        Ok(TargetObservation {
            identity,
            is_admitted: true,
            is_ready: true,
            // Shared admission composes retained window inputs over post-ready
            // command defaults, then resolves numeric identity through the helper.
            context: None,
            restart,
            recreate,
        })
    }

    async fn observe(
        &self,
        prepared: &PreparedDockerTask,
    ) -> Result<TargetObservation, TaskRuntimeError> {
        let record = self
            .inspect_container(&prepared.identity.resource)
            .await?
            .ok_or(TaskRuntimeError::Identity)?;
        // The generation comparison lives in prove_container; a changed
        // container ID re-proves the old generation retired first.
        let (previous_generation_retired, previous_generation_absent) = if prepared
            .generation
            .borrow()
            .as_ref()
            .is_some_and(|pinned| *pinned != record.id)
        {
            let old_id = prepared.generation.borrow().clone().unwrap_or_default();
            match self.inspect_container(&old_id).await? {
                None => (true, true),
                Some(old) => (!old.running, false),
            }
        } else {
            (false, false)
        };
        self.prove_container(
            prepared,
            record,
            previous_generation_retired,
            previous_generation_absent,
        )
    }

    async fn materialized_context(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<TaskContextRequest, TaskRuntimeError> {
        let prepared = self.preparation(target)?;
        // Answer only for the generation the factory proved ready: a
        // recycled name or an unpinned identity is never adopted.
        if target.generation.is_empty()
            || prepared.generation.borrow().as_deref() != Some(target.generation.as_str())
        {
            return Err(TaskRuntimeError::Identity);
        }
        let outcome = self
            .run_cli(
                &[
                    "container",
                    "inspect",
                    "--format",
                    "{{json .Config}}",
                    &target.generation,
                ],
                MAX_DOCKER_COMMAND_OUTPUT_BYTES,
            )
            .await?;
        if !outcome.status.success() {
            // The proven generation no longer answers: an identity
            // failure, never a clean absence. Any other refusal is
            // transport; custody owns the compensation either way.
            if reports_absent_container(&outcome.stdout, &outcome.stderr, &target.generation) {
                return Err(TaskRuntimeError::Identity);
            }
            return Err(TaskRuntimeError::Transport);
        }
        let config = parse_container_config(&outcome.stdout)?;
        let mut environment = BTreeMap::from([
            ("PATH".to_owned(), DEFAULT_ENV_PATH.to_owned()),
            ("HOSTNAME".to_owned(), config.hostname.clone()),
        ]);
        // Later layers override earlier ones, exactly the daemon's
        // ReplaceOrAppendEnvValues order: `Config.Env`, then authored.
        environment.extend(config.environment);
        Ok(TaskContextRequest {
            user: if config.user.is_empty() {
                TaskUserResolution::BackendDefault
            } else {
                TaskUserResolution::Lookup(config.user)
            },
            cwd: config.working_directory,
            environment,
            home_policy: TaskHomePolicy::ResolvedUserDefault,
        })
    }
}

impl TaskMechanism for DockerTaskMechanism {
    /// The Docker backend stamps `identity.backend = DOCKER_TASK_BACKEND` and
    /// pins an exact container generation, so captured traffic can be keyed to
    /// that generation.
    fn admits_keyed_capture(&self) -> bool {
        true
    }

    /// Pure admission: validates the resolved spec and registers the
    /// never-reused task identity with no daemon calls. The task context
    /// resolves post-ready from the exact container's materialized config
    /// (`command_context_base`), so a stalled or slow daemon never blocks the
    /// worker's sibling command IO, stop, or clock progress at admission.
    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        if !command_authority_available() {
            return Err(TaskRuntimeError::Admission);
        }
        let spec = request.spec;
        if !admissible_spec(spec)
            || request.task_id.len() > MAX_TASK_ID_LEN
            || !is_name_token(request.task_id)
            || self.prepared.borrow().contains_key(request.task_id)
        {
            return Err(TaskRuntimeError::Admission);
        }
        // Harbor Docker supports NVIDIA GPU count requests, but not TPU slices.
        if spec.accelerators.tpu.is_some() {
            return Err(TaskRuntimeError::Unsupported);
        }
        if spec.accelerators.gpu_count() > 0
            && spec
                .accelerators
                .gpu_types
                .as_ref()
                .is_some_and(|types| !types.is_empty())
        {
            tracing::warn!("Docker cannot select a GPU type; ignoring gpu_types as Harbor does");
        }
        let resource = format!("aiperf-task-{}-{}", request.label.as_str(), request.task_id);
        if resource.len() > MAX_CONTAINER_NAME_LEN {
            return Err(TaskRuntimeError::Admission);
        }
        if let Some((host, target)) = &spec.workspace {
            let mut probe = Vec::new();
            append_workspace_bind(&mut probe, host, target)
                .map_err(|_| TaskRuntimeError::Admission)?;
            let root = validate_authority_staging(host, Some(target))
                .map_err(|_| TaskRuntimeError::Admission)?;
            // A pre-existing source is a reserved-name collision; creation
            // stages the bytes atomically and fails closed on any change.
            if std::fs::symlink_metadata(root.join(AUTHORITY_SOURCE_DIRECTORY)).is_ok() {
                return Err(TaskRuntimeError::Admission);
            }
        }
        let identity = OwnedTaskIdentity {
            task_id: request.task_id.to_owned(),
            backend: DOCKER_TASK_BACKEND.to_owned(),
            site: self.site.clone(),
            resource: resource.clone(),
            generation: String::new(),
            container_generation: None,
            container: resource,
            image: spec.image.clone(),
        };
        let preparation = Rc::new(PreparedDockerTask {
            identity: identity.clone(),
            #[cfg(unix)]
            execution: request.execution.cloned(),
            qualified_site: std::cell::OnceCell::new(),
            material: std::cell::OnceCell::new(),
            #[cfg(unix)]
            ownership: std::cell::OnceCell::new(),
            image_platform: spec.image_platform.clone(),
            label: request.label.as_str().to_owned(),
            network_lease: match spec.network_lease.as_str() {
                "unrestricted" => PUBLIC_NETWORK_LEASE.to_owned(),
                // Docker-specific captured namespaces and explicit no-network
                // retain their exact semantics; never substitute default bridge.
                lease => lease.to_owned(),
            },
            workdir: spec.workdir.clone(),
            cpus: spec.cpus,
            memory_bytes: spec.memory_bytes,
            gpus: spec.accelerators.gpu_count(),
            workspace: spec.workspace.clone(),
            generation: RefCell::new(None),
            incarnation: RefCell::new(None),
            mounts: RefCell::new(None),
            resolved_image_id: RefCell::new(None),
            command_base: RefCell::new(None),
            staging: RefCell::new(None),
            is_create_unsettled: std::cell::Cell::new(false),
        });
        self.prepared.borrow_mut().insert(
            request.task_id.to_owned(),
            DockerTaskPreparation {
                preparation: Rc::downgrade(&preparation),
                unresolved: None,
            },
        );
        Ok(PreparedTaskOpen {
            source_install: None,
            topology: None,
            identity,
            role: request.role,
            // Only the factory retains selected inputs and credential provenance.
            inputs: Default::default(),
            provider: preparation,
        })
    }

    fn qualify_preparation<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
        scope: Option<&'a crate::execution::task_custody::recording::TaskResourceAdmissionScope>,
    ) -> LocalBoxFuture<'a, Result<PreparedTaskOpen, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self
                .prepared
                .borrow()
                .get(&open.identity.task_id)
                .and_then(|entry| entry.preparation.upgrade())
                .ok_or(TaskRuntimeError::Identity)?;
            let original = open
                .provider
                .as_ref()
                .downcast_ref::<PreparedDockerTask>()
                .ok_or(TaskRuntimeError::Identity)?;
            if !std::ptr::eq(original, prepared.as_ref())
                || (open.identity != prepared.identity
                    && open.identity != prepared.current_identity())
            {
                return Err(TaskRuntimeError::Identity);
            }
            let connection = self.qualified_connection().await?;
            if let Some(site) = prepared.qualified_site.get() {
                if site != &connection.site {
                    return Err(TaskRuntimeError::Identity);
                }
            } else {
                prepared
                    .qualified_site
                    .set(connection.site.clone())
                    .map_err(|_| TaskRuntimeError::Identity)?;
            }
            if let Some(scope) = scope {
                #[cfg(unix)]
                {
                    if prepared.execution.as_ref() != Some(scope.execution())
                        || open.role != scope.role()
                    {
                        return Err(TaskRuntimeError::Identity);
                    }
                    if let Some(ownership) = prepared.ownership.get() {
                        ownership.validate_admission_scope(scope)?;
                    } else {
                        scope.revalidate()?;
                        ownership::validate_unstaged_material_scope(scope, &prepared)?;
                        let material = Self::prepare_material(&prepared)?;
                        let ownership = ownership::OriginalDockerRunOwnership::bind_new(
                            scope, &prepared, open.role, material,
                        )?;
                        prepared
                            .ownership
                            .set(ownership)
                            .map_err(|_| TaskRuntimeError::Identity)?;
                    }
                    // A later admission/intent append can fail before create is
                    // invoked. Only original terminal accounting may retire this
                    // genuine scope-bound preparation, even without an effect.
                    self.retain_preparation(&prepared)?;
                }
                #[cfg(not(unix))]
                {
                    let _ = scope;
                    return Err(TaskRuntimeError::Unsupported);
                }
            }
            let mut qualified = open.clone();
            qualified.identity = prepared.current_identity();
            Ok(qualified)
        })
    }

    fn retire_preparation(
        &self,
        retirement: TaskPreparationRetirement,
    ) -> Result<(), TaskRuntimeError> {
        let original = retirement
            .provider()
            .as_ref()
            .downcast_ref::<PreparedDockerTask>()
            .ok_or(TaskRuntimeError::Identity)?;
        let mut entries = self.prepared.borrow_mut();
        let entry = entries
            .get_mut(&retirement.identity().task_id)
            .ok_or(TaskRuntimeError::Identity)?;
        let prepared = entry
            .preparation
            .upgrade()
            .ok_or(TaskRuntimeError::Identity)?;
        if !std::ptr::eq(original, prepared.as_ref()) {
            return Err(TaskRuntimeError::Identity);
        }
        // The original terminal owner already completed actual cleanup and
        // accounting. Keep only the ID tombstone, never a descriptor-bearing pin.
        entry.unresolved = None;
        entry.preparation = Weak::new();
        Ok(())
    }

    /// Creates and starts the exact container under the factory's pending-open
    /// custody, then proves the running resource from the daemon's record.
    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self.preparation(&open.identity)?;
            self.retain_preparation(&prepared)?;
            if prepared.generation.borrow().is_some() {
                return Err(TaskRuntimeError::Identity);
            }
            if prepared.network_lease == PUBLIC_NETWORK_LEASE {
                self.ensure_public_network().await?;
            }
            let material = Self::prepare_material(&prepared)?;
            let mut arguments = vec![
                "create".to_owned(),
                "--init".to_owned(),
                "--name".to_owned(),
                prepared.identity.resource.clone(),
                "--network".to_owned(),
                prepared.network_lease.clone(),
                "--label".to_owned(),
                format!("{RUN_LABEL}={}", prepared.label),
                "--label".to_owned(),
                format!("{TASK_LABEL}={}", prepared.identity.task_id),
                "--pull".to_owned(),
                "never".to_owned(),
                "--no-healthcheck".to_owned(),
                // Every command lands in the workdir; setting it at create has
                // the runtime create it when the image lacks it.
                "--workdir".to_owned(),
                prepared.workdir.clone(),
            ];
            if let Some(platform) = &prepared.image_platform {
                arguments.extend(["--platform".to_owned(), platform.clone()]);
            }
            if let Some(cpus) = prepared.cpus {
                arguments.extend(["--cpus".to_owned(), cpus.to_string()]);
            }
            if let Some(memory_bytes) = prepared.memory_bytes {
                arguments.extend(["--memory".to_owned(), memory_bytes.to_string()]);
            }
            if prepared.gpus > 0 {
                arguments.extend(["--gpus".to_owned(), prepared.gpus.to_string()]);
            }
            arguments.extend(material.arguments.iter().cloned());
            // ENTRYPOINT parity: the keepalive replaces only the image's CMD.
            arguments.push(prepared.identity.image.clone());
            arguments.extend(["sleep".to_owned(), "infinity".to_owned()]);

            let references = arguments.iter().map(String::as_str).collect::<Vec<_>>();
            // Armed for exactly the client call; a drop mid-call (the open
            // deadline) leaves it set, any return disarms it whatever the result.
            prepared.is_create_unsettled.set(true);
            let created = self.run_cli(&references, MAX_DIAGNOSTIC_BYTES).await;
            prepared.is_create_unsettled.set(false);
            let created = created?;
            if !created.status.success() {
                let classified =
                    classify_invisible_bind_source(EvalExecutionError::ProcessFailure(
                        String::from_utf8_lossy(&created.stderr).into_owned(),
                    ));
                tracing::debug!(error = %classified, "task container creation refused");
                // A bind source the daemon cannot see is a refused admission;
                // custody owns the compensation, this provider never re-creates.
                return Err(match classified {
                    EvalExecutionError::Materialization(_) => TaskRuntimeError::Admission,
                    _ => TaskRuntimeError::Transport,
                });
            }
            let started = self
                .run_cli(
                    &["start", &prepared.identity.resource],
                    MAX_DIAGNOSTIC_BYTES,
                )
                .await?;
            if !started.status.success() {
                tracing::debug!("task container start refused");
                return Err(TaskRuntimeError::Transport);
            }
            let observation = self.observe(&prepared).await?;
            if !observation.is_ready {
                // The keepalive died between start and the first observation;
                // Docker tasks do not transition to running later, so the open
                // fails instead of occupying the readiness wait.
                return Err(TaskRuntimeError::Transport);
            }
            Ok(observation)
        })
    }

    /// Observes the exact resource: the never-reused name, ownership label,
    /// pinned generation, image identity and authority admission.
    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self.preparation(target)?;
            let record = self
                .inspect_container(&target.resource)
                .await?
                .ok_or(TaskRuntimeError::Identity)?;
            // A changed container ID under the unchanged name+ownership
            // authority is a recreate. Prove the old generation retired (gone
            // or stopped) before the transition may kill its lineage; a
            // still-running old container is followed but never releases
            // lineage fences.
            let (previous_generation_retired, previous_generation_absent) = if prepared
                .generation
                .borrow()
                .as_ref()
                .is_some_and(|pinned| *pinned != record.id)
            {
                let old_id = prepared.generation.borrow().clone().unwrap_or_default();
                match self.inspect_container(&old_id).await? {
                    None => (true, true),
                    Some(old) => (!old.running, false),
                }
            } else {
                (false, false)
            };
            self.prove_container(
                &prepared,
                record,
                previous_generation_retired,
                previous_generation_absent,
            )
        })
    }

    fn command_context_base<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        Box::pin(async move {
            let prepared = self.preparation(target)?;
            if target.generation.is_empty()
                || prepared.generation.borrow().as_deref() != Some(target.generation.as_str())
            {
                return Err(TaskRuntimeError::Identity);
            }
            if let Some(context) = prepared.command_base.borrow().as_ref() {
                return Ok(context.clone());
            }
            let image_id = prepared
                .resolved_image_id
                .borrow()
                .clone()
                .ok_or(TaskRuntimeError::Identity)?;
            let mut context = self.materialized_context(target).await?;
            let image = self
                .run_cli(
                    &[
                        "image",
                        "inspect",
                        "--format",
                        "{{json .Config}}",
                        &image_id,
                    ],
                    MAX_DOCKER_COMMAND_OUTPUT_BYTES,
                )
                .await?;
            if !image.status.success() {
                return Err(TaskRuntimeError::Transport);
            }
            // Create does not override image USER/Env, but it does install the
            // first authored workdir. Defaults for later windows must recover
            // the original image cwd rather than inherit that first selection.
            context.cwd = parse_container_config(&image.stdout)?.working_directory;
            *prepared.command_base.borrow_mut() = Some(context.clone());
            Ok(context)
        })
    }

    fn baseline_context<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        Box::pin(self.materialized_context(target))
    }

    /// The exact reserved paths bound at create: the read-only authority
    /// subtree, and — only when the task declared a workspace — the masked
    /// source alias beneath that workspace target (a read-only/noexec tmpfs
    /// mount covering the whole alias subtree). A workspace-less task's
    /// environment-owned staging directory is never mounted wholesale, so no
    /// task path reserves it. The declared workspace bind itself is the one
    /// task-owned writable mount. Derived from the retained preparation only;
    /// no daemon reads.
    fn path_protections(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError> {
        let prepared = self.admitted_preparation(target)?;
        let (protected_subtrees, task_owned_mounts) = match &prepared.workspace {
            Some((_, workspace_target)) => (
                vec![
                    PathBuf::from(AUTHORITY_TARGET),
                    Path::new(workspace_target).join(AUTHORITY_SOURCE_DIRECTORY),
                ],
                vec![PathBuf::from(workspace_target)],
            ),
            None => (vec![PathBuf::from(AUTHORITY_TARGET)], Vec::new()),
        };
        Ok(TaskPathProtections {
            protected_subtrees,
            protected_leaves: Vec::new(),
            command_authority: Some(PathBuf::from(AUTHORITY_EXECUTABLE)),
            task_owned_mounts,
        })
    }

    /// Attaches a fixed framed helper mode at the exact container generation,
    /// with raw duplex framed bytes on the helper's stdout, content-free
    /// diagnostics on its stderr, an explicit exec status, and abort-on-drop
    /// local custody. No remote kill rides observer lifetimes. `CommandV2`
    /// forces the trusted helper's explicit root identity (`--user 0:0`),
    /// independent of the image's configured USER; `CurrentIdentityV2`
    /// deliberately omits `--user` so the helper observes the kernel identity
    /// of the daemon's cached default exec user.
    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        Box::pin(async move {
            // The mode fixes both the helper argv identity and its exec user;
            // the exact argv token has one shared owner (HelperMode::argv).
            let mode_argument = mode.argv();
            if target.generation.is_empty() {
                return Err(TaskRuntimeError::Identity);
            }
            self.preparation(target)?;
            // The exec addresses the exact pinned generation, never the name:
            // a replaced container has a new ID, so this stream cannot attach
            // to a replacement. The shared runtime proves identity at command
            // admission and again before terminal publication, and a failed
            // stream is never reused, so no per-attach inspect pair rides
            // every command.
            let mut command = self.qualified_cli().await?;
            command.arg("exec").arg("-i");
            if mode == HelperMode::CommandV2 {
                command.arg("--user").arg(HELPER_USER);
            }
            command
                .arg(&target.generation)
                .arg(AUTHORITY_EXECUTABLE)
                .arg(mode_argument)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            let mut child = spawn_host_command_retried_async(&mut command, &self.clock)
                .await
                .map_err(|_| TaskRuntimeError::Transport)?;
            let input = child.stdin.take().ok_or(TaskRuntimeError::Transport)?;
            let output = child.stdout.take().ok_or(TaskRuntimeError::Transport)?;
            let stderr = child.stderr.take().ok_or(TaskRuntimeError::Transport)?;
            let (sender, receiver) = tokio::sync::oneshot::channel();
            let supervisor = tokio::task::spawn_local(async move {
                let result = child
                    .wait()
                    .await
                    .map(|status| HelperExit {
                        is_success: status.success(),
                    })
                    .map_err(|_| TaskRuntimeError::Transport);
                let _ = sender.send(result);
            });
            let custody = Box::new(HelperExecCustody { supervisor });
            Ok(HelperTransport {
                input: Box::new(input),
                output: Box::new(output),
                stderr: Box::new(stderr),
                completion: Box::pin(async move {
                    receiver.await.map_err(|_| TaskRuntimeError::Transport)?
                }),
                custody,
            })
        })
    }

    /// Deletes by the exact container generation after proving ownership;
    /// absence is established by a post-removal exact query, never by the
    /// removal acknowledgement alone.
    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        Box::pin(async move {
            // A superseded predecessor (an earlier generation of the recreate
            // lineage) is deleted by ID under the ownership label; the current
            // pin does not authorize it because the pin has moved past it.
            let is_current = target.generation.is_empty()
                || self
                    .prepared
                    .borrow()
                    .get(&target.task_id)
                    .and_then(|entry| entry.preparation.upgrade())
                    .is_some_and(|prepared| {
                        prepared.generation.borrow().as_deref() == Some(target.generation.as_str())
                    });
            if !is_current {
                self.predecessor_preparation(target)?;
                let Some(record) = self.inspect_container(&target.generation).await? else {
                    return Ok(DeletionObservation { is_absent: true });
                };
                if record.task_label.as_deref() != Some(target.task_id.as_str())
                    || record.id != target.generation
                {
                    // A foreign occupant is never removed.
                    return Err(TaskRuntimeError::Identity);
                }
                let removed = self
                    .run_cli(
                        &["rm", "--force", "--volumes", &target.generation],
                        MAX_DIAGNOSTIC_BYTES,
                    )
                    .await?;
                if !removed.status.success()
                    && !outcome_reports_absent(&removed, &target.generation)
                {
                    return Err(TaskRuntimeError::Transport);
                }
                return Ok(DeletionObservation {
                    is_absent: self.inspect_container(&target.generation).await?.is_none(),
                });
            }
            let prepared = self.preparation(target)?;
            // A target whose generation was never pinned resolves through the
            // never-reused ownership-labelled name (the pending-create close
            // path); nothing is removed without the ownership proof.
            let generation = if target.generation.is_empty() {
                match self.inspect_container(&target.resource).await? {
                    None => {
                        // A create cancelled mid-call may still take effect in the
                        // daemon, so one absent inspect proves nothing: keep the
                        // staging and report unresolved custody instead of release.
                        if prepared.is_create_unsettled.get() {
                            return Err(TaskRuntimeError::Uncertain);
                        }
                        *prepared.staging.borrow_mut() = None;
                        return Ok(DeletionObservation { is_absent: true });
                    }
                    Some(record) => {
                        if record.name != format!("/{}", target.resource)
                            || record.task_label.as_deref() != Some(target.task_id.as_str())
                        {
                            return Err(TaskRuntimeError::Identity);
                        }
                        // The abandoned create materialized: it is settled, and
                        // exact-ID removal plus a second inspect decide release.
                        prepared.is_create_unsettled.set(false);
                        record.id
                    }
                }
            } else {
                target.generation.clone()
            };
            if prepared
                .generation
                .borrow()
                .as_ref()
                .is_some_and(|pinned| pinned != &generation)
            {
                // A superseded predecessor is deleted by ID under the
                // ownership label; it never holds the re-created name.
                if prepared.generation.borrow().is_none() {
                    return Err(TaskRuntimeError::Identity);
                }
                let Some(record) = self.inspect_container(&generation).await? else {
                    return Ok(DeletionObservation { is_absent: true });
                };
                if record.task_label.as_deref() != Some(target.task_id.as_str()) {
                    return Err(TaskRuntimeError::Identity);
                }
                let removed = self
                    .run_cli(
                        &["rm", "--force", "--volumes", &generation],
                        MAX_DIAGNOSTIC_BYTES,
                    )
                    .await?;
                if !removed.status.success() && !outcome_reports_absent(&removed, &generation) {
                    return Err(TaskRuntimeError::Transport);
                }
                return Ok(DeletionObservation {
                    is_absent: self.inspect_container(&generation).await?.is_none(),
                });
            }
            if let Some(record) = self.inspect_container(&generation).await? {
                if record.name != format!("/{}", target.resource)
                    || record.task_label.as_deref() != Some(target.task_id.as_str())
                    || record.id != generation
                {
                    // A foreign occupant is never removed.
                    return Err(TaskRuntimeError::Identity);
                }
                let removed = self
                    .run_cli(
                        &["rm", "--force", "--volumes", &generation],
                        MAX_DIAGNOSTIC_BYTES,
                    )
                    .await?;
                if !removed.status.success() && !outcome_reports_absent(&removed, &generation) {
                    tracing::debug!("task container removal refused");
                }
            }
            let is_absent = self.inspect_container(&generation).await?.is_none();
            if is_absent {
                *prepared.staging.borrow_mut() = None;
            }
            Ok(DeletionObservation { is_absent })
        })
    }
}

/// Owns the exec client's supervisor. Dropping aborts the supervisor, which
/// drops the `kill_on_drop` local client; the remote helper's cleanup belongs
/// to the guard-owned task deletion, never to an observer's lifetime.
struct HelperExecCustody {
    supervisor: tokio::task::JoinHandle<()>,
}

impl Drop for HelperExecCustody {
    fn drop(&mut self) {
        self.supervisor.abort();
    }
}

/// One bounded CLI outcome; never interpreted beyond the caller's own checks.
struct CliOutcome {
    status: std::process::ExitStatus,
    stdout: Vec<u8>,
    /// EOF was drained, but this retained prefix omits received stdout bytes.
    is_stdout_truncated: bool,
    stderr: Vec<u8>,
}

async fn drain_bounded(
    source: &mut (impl tokio::io::AsyncRead + Unpin),
    cap: usize,
) -> std::io::Result<(Vec<u8>, bool)> {
    let mut retained = Vec::new();
    let mut is_truncated = false;
    let mut buffer = [0u8; 8192];
    loop {
        let count = source.read(&mut buffer).await?;
        if count == 0 {
            return Ok((retained, is_truncated));
        }
        let room = cap.saturating_sub(retained.len());
        retained.extend_from_slice(&buffer[..count.min(room)]);
        is_truncated |= count > room;
    }
}

/// The parsed fields of one bounded `{{json .}}` container record.
struct InspectedContainer {
    /// The bounded raw record, re-admitted by the authority inspection.
    raw: Vec<u8>,
    id: String,
    /// The daemon-prefixed name (`/<name>`).
    name: String,
    running: bool,
    /// `State.StartedAt` timestamp as reported by the daemon.
    started_at: String,
    /// Top-level `RestartCount`.
    restart_count: u64,
    /// Observed bind mounts (`Mounts`, bind entries only); fixed at create.
    mounts: Vec<crate::model::wire::task::topology::ServiceMount>,
    /// The container's resolved image ID (`.Image`).
    image: String,
    /// The exact reference the create requested (`.Config.Image`).
    config_image: String,
    task_label: Option<String>,
    #[cfg(unix)]
    run_label: Option<String>,
}

fn parse_inspected_container(raw: &[u8]) -> Result<InspectedContainer, TaskRuntimeError> {
    if raw.len() >= MAX_DOCKER_COMMAND_OUTPUT_BYTES {
        return Err(TaskRuntimeError::Transport);
    }
    let value: serde_json::Value =
        serde_json::from_slice(raw).map_err(|_| TaskRuntimeError::Transport)?;
    let text = |value: &serde_json::Value, key: &str| {
        value
            .get(key)
            .and_then(serde_json::Value::as_str)
            .ok_or(TaskRuntimeError::Transport)
            .map(str::to_owned)
    };
    let config = value.get("Config").ok_or(TaskRuntimeError::Transport)?;
    let task_label = config
        .get("Labels")
        .and_then(serde_json::Value::as_object)
        .and_then(|labels| labels.get(TASK_LABEL))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    Ok(InspectedContainer {
        raw: raw.to_vec(),
        id: text(&value, "Id")?,
        name: text(&value, "Name")?,
        running: value
            .get("State")
            .and_then(|state| state.get("Running"))
            .and_then(serde_json::Value::as_bool)
            == Some(true),
        started_at: value
            .get("State")
            .and_then(|state| state.get("StartedAt"))
            .and_then(serde_json::Value::as_str)
            .ok_or(TaskRuntimeError::Transport)
            .map(str::to_owned)?,
        restart_count: value
            .get("RestartCount")
            .and_then(serde_json::Value::as_u64)
            .ok_or(TaskRuntimeError::Transport)?,
        image: text(&value, "Image")?,
        config_image: text(config, "Image")?,
        mounts: crate::model::wire::task::topology::parse_service_bind_mounts(&value)
            .map_err(|_| TaskRuntimeError::Transport)?,
        task_label,
        #[cfg(unix)]
        run_label: config
            .get("Labels")
            .and_then(serde_json::Value::as_object)
            .and_then(|labels| labels.get(RUN_LABEL))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
    })
}

/// The admitted image identity binds the created container: a canonical image
/// ID must equal the container's resolved `.Image`; any other exact reference
/// must round-trip through `.Config.Image`.
fn verify_image_identity(
    admitted: &str,
    record: &InspectedContainer,
) -> Result<(), TaskRuntimeError> {
    if crate::model::wire::image::is_sha256_digest(admitted) {
        if record.image != admitted {
            return Err(TaskRuntimeError::Identity);
        }
    } else if record.config_image != admitted {
        return Err(TaskRuntimeError::Identity);
    }
    Ok(())
}

/// The daemon's exact absence diagnostics for one container, mirroring the
/// existing absent-resource forms; anything else is not absence evidence.
fn reports_absent_container(stdout: &[u8], stderr: &[u8], target: &str) -> bool {
    if target.is_empty() {
        return false;
    }
    // Stdout carries only the CLI's empty-document marker, which depends on
    // the invocation: empty without a template on older clients, `[]` for a
    // plain inspect, and a bare newline when `--format` renders zero documents
    // (Docker 29.x `container inspect --format '{{json .}}' <absent>`). Only
    // the exact target-bound stderr is absence evidence.
    if !(stdout.is_empty() || stdout == b"[]\n" || stdout == b"\n") {
        return false;
    }
    let Ok(diagnostic) = std::str::from_utf8(stderr) else {
        return false;
    };
    let diagnostic = diagnostic.strip_suffix('\n').unwrap_or(diagnostic);
    diagnostic == format!("Error response from daemon: No such container: {target}")
        || diagnostic == format!("Error response from daemon: No such object: {target}")
}

fn outcome_reports_absent(outcome: &CliOutcome, generation: &str) -> bool {
    reports_absent_container(&outcome.stdout, &outcome.stderr, generation)
}

/// Admission-time spec validation, exactly the checks the environment
/// factory's open path applies (an option-leading or whitespace-carrying image
/// would be parsed as create flags, not as the image).
fn admissible_spec(spec: &ResolvedEnvironmentSpec) -> bool {
    if spec.image.is_empty()
        || spec.image.starts_with('-')
        || spec
            .image
            .bytes()
            .any(|byte| byte.is_ascii_control() || byte.is_ascii_whitespace())
        || !Path::new(&spec.workdir).is_absolute()
        || spec.network_lease.is_empty()
        || matches!(spec.memory_bytes, Some(0))
    {
        return false;
    }
    // The authored user travels in framed Start requests; control bytes would
    // fail the request's own validation later, so refuse them at admission.
    spec.user
        .as_deref()
        .is_none_or(|user| !user.is_empty() && !user.bytes().any(|byte| byte.is_ascii_control()))
}

fn is_name_token(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
}

/// The exact container's materialized config record: configured user,
/// hostname and environment. The daemon materialized the image's authored
/// config into the container at create, so this read needs no image lookup.
fn parse_container_config(raw: &[u8]) -> Result<ResolvedContainerConfig, TaskRuntimeError> {
    if raw.len() >= MAX_DOCKER_COMMAND_OUTPUT_BYTES {
        return Err(TaskRuntimeError::Transport);
    }
    let value: serde_json::Value =
        serde_json::from_slice(raw).map_err(|_| TaskRuntimeError::Transport)?;
    let user = match value.get("User") {
        None | Some(serde_json::Value::Null) => "",
        Some(serde_json::Value::String(user)) => user,
        _ => return Err(TaskRuntimeError::Transport),
    };
    if user.bytes().any(|byte| byte.is_ascii_control()) {
        return Err(TaskRuntimeError::Transport);
    }
    let hostname = match value.get("Hostname") {
        None | Some(serde_json::Value::Null) => "",
        Some(serde_json::Value::String(hostname)) => hostname,
        _ => return Err(TaskRuntimeError::Transport),
    };
    if hostname.bytes().any(|byte| byte.is_ascii_control()) {
        return Err(TaskRuntimeError::Transport);
    }
    let mut environment = BTreeMap::new();
    match value.get("Env") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::Array(entries)) => {
            for entry in entries {
                let entry = entry.as_str().ok_or(TaskRuntimeError::Transport)?;
                let (name, item) = entry.split_once('=').ok_or(TaskRuntimeError::Transport)?;
                if name.is_empty() {
                    return Err(TaskRuntimeError::Transport);
                }
                // Later duplicate entries win, as the engine applies them.
                environment.insert(name.to_owned(), item.to_owned());
            }
        }
        _ => return Err(TaskRuntimeError::Transport),
    }
    let working_directory = match value.get("WorkingDir") {
        None | Some(serde_json::Value::Null) => "/",
        Some(serde_json::Value::String(cwd)) if cwd.is_empty() => "/",
        Some(serde_json::Value::String(cwd)) if cwd.starts_with('/') && !cwd.contains('\0') => cwd,
        _ => return Err(TaskRuntimeError::Transport),
    };
    Ok(ResolvedContainerConfig {
        working_directory: working_directory.to_owned(),
        user: user.to_owned(),
        hostname: hostname.to_owned(),
        environment,
    })
}

/// A bounded, credential-free summary of the daemon endpoint. `DOCKER_HOST`
/// userinfo, paths and queries can carry credentials, so only the scheme and
/// host:port survive; an unparseable value reports `custom`, never its text.
fn docker_site() -> String {
    let Some(host) = std::env::var_os("DOCKER_HOST") else {
        return "local".to_owned();
    };
    let Ok(text) = host.into_string() else {
        return "custom".to_owned();
    };
    redact_docker_host(&text)
}

fn redact_docker_host(text: &str) -> String {
    match url::Url::parse(text) {
        Ok(parsed) => match parsed.host_str() {
            Some(host) => match parsed.port() {
                Some(port) => format!("{}://{host}:{port}", parsed.scheme()),
                None => format!("{}://{host}", parsed.scheme()),
            },
            None => parsed.scheme().to_owned(),
        },
        Err(_) => "custom".to_owned(),
    }
}
