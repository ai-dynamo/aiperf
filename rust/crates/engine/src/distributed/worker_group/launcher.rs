// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How a distributed run's worker groups are started.
//!
//! The velo transport is uniform across deployments; only *how the worker group processes
//! come to exist* differs, so that is the one seam here:
//!
//! - [`LocalLauncher`] (default, dev/test) spawns `aiperf --worker-group`
//!   subprocesses on the same host. Each child learns only its `worker_group_id`, the
//!   `worker_group_count`, and the controller's bootstrap coordinate — all via env — and
//!   fetches its full execute envelope over velo (no stdin pipe).
//! - [`K8sLauncher`] does **not** spawn: the operator/JobSet already created the
//!   worker group pods. It only reports how many worker groups to expect; the pods find the
//!   controller from the same env the operator injects.
//!
//! A worker group that never comes up is caught by [`WorkerGroupHandle::wait_failure`] (a local
//! child exit) or, for k8s where there is no child to watch, by the controller's
//! registration timeout.

use std::collections::BTreeMap;
#[cfg(unix)]
use std::io::Write;
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::sync::Mutex;

#[cfg(not(unix))]
use anyhow::bail;
use anyhow::{Context, Result, ensure};
use tokio::io::AsyncReadExt;
use tokio::process::Child;

pub(crate) use crate::kernel::worker_group_launcher::DISTRIBUTED_LAUNCHER_ENV;
use aiperf_core::model::distributed::{
    RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, RESOLVED_TOKENIZER_REPOSITORY_ENV,
    RESOLVED_TOKENIZERS_ENV, WORKER_GROUP_COUNT_ENV, WORKER_GROUP_ID_ENV,
    WORKER_GROUP_PHASE_DRAW_BASES_ENV, WORKER_GROUP_PHASE_ORDINAL_BASES_ENV,
};
use aiperf_core::protocol::controller::join::DISTRIBUTED_TRUST_ENV;

#[cfg(unix)]
use crate::distributed::run_bootstrap::LocalBootstrapProvisioner;
#[cfg(unix)]
use crate::distributed::run_bootstrap::{WORKER_BOOTSTRAP_FD, WORKER_BOOTSTRAP_FD_ENV};
use crate::distributed::worker_group::{
    DISTRIBUTED_ARTIFACT_ADDR_ENV, DISTRIBUTED_CONTROLLER_ADDR_ENV,
};

/// Everything a launcher needs to start (or expect) a run's worker groups. The controller
/// builds this after it has bound its velo transport and published its bootstrap
/// coordinate.
pub struct WorkerGroupLaunchContext {
    /// Number of worker groups the run is partitioned across.
    pub worker_group_count: u32,
    /// The controller's bootstrap coordinate worker groups fetch its `PeerInfo` from
    /// (`file:PATH` locally, `tcp://HOST:PORT` in k8s), injected as
    /// [`DISTRIBUTED_CONTROLLER_ADDR_ENV`].
    pub controller_coordinate: String,
    /// Each phase's global dispatch-ordinal base, injected as
    /// [`WORKER_GROUP_PHASE_ORDINAL_BASES_ENV`] so a worker group's issuer stamps
    /// single-worker-group-equivalent absolute slots.
    pub phase_ordinal_bases: BTreeMap<String, u64>,
    /// Run-global sampler draw bases, injected independently of record ordinals.
    pub phase_draw_bases: BTreeMap<String, u64>,
    /// The controller's artifact upload `host:port`, injected as
    /// [`DISTRIBUTED_ARTIFACT_ADDR_ENV`] so a local-launched worker group POSTs its per-record
    /// artifact files there. `None` when HTTP artifact shipping is off or on the
    /// same-host path, which concatenates local writes instead of shipping.
    pub artifact_authority: Option<String>,
    /// Controller-resolved tokenizer paths (`name → local_directory`). Controller
    /// launches always provide `Some`, possibly empty for worker-local policies.
    /// The local launcher injects these paths for direct loading; cross-host
    /// launchers use authenticated readiness bundles instead. Role-free test
    /// contexts leave this `None`.
    pub resolved_tokenizers: Option<BTreeMap<String, String>>,
    /// The controller's oracle `name_or_path` decision for each name in
    /// `resolved_tokenizers`: `Some(repository)` when it resolved the Hub
    /// online, `None` when it resolved offline and the directory loads under
    /// its own path. The local launcher injects it beside the directories so a
    /// same-host worker group follows the controller's decision rather than
    /// re-deriving it from its own offline environment; cross-host worker
    /// groups receive it in the tokenizer-ready signal.
    pub resolved_tokenizer_name_or_path: BTreeMap<String, Option<String>>,
    /// Canonical resolved repositories for prepared-artifact identity. This
    /// remains populated for offline controllers, unlike `name_or_path`, so a
    /// worker binds the same repository as the publisher without inventing one
    /// from the authored alias.
    pub resolved_tokenizer_repositories: BTreeMap<String, String>,
    /// One-shot Unix partition bootstrap. Cross-host launchers receive `None`.
    #[cfg(unix)]
    pub(crate) local_bootstrap: Option<LocalBootstrapProvisioner>,
}

/// One authoritative startup transition, shared by the controller and every worker-group
/// watcher.
///
/// Publishing START and classifying a clean worker-group exit are the same decision: a
/// clean exit is a startup failure while the run has not started and a finished group
/// afterwards. Holding both in one mutex-guarded state makes that a single transition —
/// publication and the classification flip cannot interleave with a watcher's read — and a
/// failure recorded before the transition refuses to publish START at all, so survivors of
/// a failed startup are never released.
#[derive(Default)]
pub struct StartupGate {
    state: Mutex<StartupGateState>,
}

#[derive(Default)]
struct StartupGateState {
    started: bool,
    failure: Option<String>,
}

impl StartupGate {
    fn lock(&self) -> std::sync::MutexGuard<'_, StartupGateState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Classify a clean exit observed now.
    ///
    /// `Some(diagnostic)` while startup is open — recording it so the controller's own
    /// transition refuses to publish START — and `None` once START has been published.
    /// `diagnostic` runs under the lock, so it must be pure and must not await.
    pub fn fail_if_startup_open(&self, diagnostic: impl FnOnce() -> String) -> Option<String> {
        let mut state = self.lock();
        if state.started {
            return None;
        }
        let message = diagnostic();
        state.failure.get_or_insert_with(|| message.clone());
        Some(message)
    }

    /// Record a startup failure for the publication check without changing this exit's own
    /// classification.
    ///
    /// A non-zero exit or an un-waitable child is a failure whichever way it is classified,
    /// but it must also stop START from being published to the survivors of the failed
    /// startup. A no-op once START is published, where the collection loop owns the failure.
    pub fn record_startup_failure(&self, diagnostic: &str) {
        let mut state = self.lock();
        if state.started {
            return;
        }
        state.failure.get_or_insert_with(|| diagnostic.to_owned());
    }

    /// Publish START and close the startup transition as one step.
    ///
    /// `publish` returns `None` when the gate could not be completed; the transition then
    /// stays open and the caller reports the error. A previously recorded startup failure
    /// is returned as `Err` without publishing.
    pub fn publish_start<T>(
        &self,
        publish: impl FnOnce() -> Option<T>,
    ) -> Result<Option<T>, String> {
        let mut state = self.lock();
        if let Some(failure) = state.failure.as_ref() {
            return Err(failure.clone());
        }
        let published = publish();
        if published.is_some() {
            state.started = true;
        }
        Ok(published)
    }
}

/// A started worker group the controller watches for hard failure. For a local subprocess
/// this wraps the child; for a k8s pod there is nothing to wait on (pod liveness
/// is the operator's concern; the controller uses a registration timeout).
pub struct WorkerGroupHandle {
    child: Option<Child>,
    worker_group_id: u32,
}

impl WorkerGroupHandle {
    #[cfg(all(feature = "test-util", unix))]
    pub(crate) fn from_local_child(child: Child, worker_group_id: u32) -> Self {
        Self {
            child: Some(child),
            worker_group_id,
        }
    }

    /// Whether this handle owns a child process whose exit the controller can
    /// observe. A launcher that runs the group elsewhere (a Kubernetes pod, a
    /// SLURM rank) has none, so `wait_failure` can never report on it and the
    /// controller must detect that group's failure from the transport instead.
    pub fn observes_process_exit(&self) -> bool {
        self.child.is_some()
    }

    /// Immutable group identity assigned by the launcher.
    pub fn worker_group_id(&self) -> u32 {
        self.worker_group_id
    }

    /// Await this worker group's failure, returning a diagnostic if it exits before the run
    /// started, exits non-zero, or cannot be waited on. For a k8s worker group (no child)
    /// this never resolves.
    ///
    /// `startup` is the controller's authoritative startup transition. A clean exit is only
    /// harmless after START has been published: during startup a group that exits — even
    /// with status 0 — can never satisfy a barrier or take part in the run, so parking here
    /// would turn a fast, diagnosable failure into a full registration-timeout wait. Once
    /// START is published, a clean exit is a group that finished its work and shipped its
    /// partition, and the controller keeps waiting on the transport instead.
    ///
    /// The classification is the same mutex-guarded transition that publishes START, so a
    /// watcher can never observe "not started" for an exit that happened after publication,
    /// and a pre-START diagnosis prevents START from being published at all. Every failure
    /// arm records into the gate — not only the clean exit — so a non-zero exit or an
    /// un-waitable child during startup also refuses the publication.
    pub async fn wait_failure(&mut self, startup: &StartupGate) -> String {
        match self.child.as_mut() {
            Some(child) => match child.wait().await {
                Ok(status) if status.success() => {
                    // Read the retained stdout before taking the gate: the lock is held only
                    // for the classification, never across an await.
                    let terminal = terminal_stdout(child).await;
                    let diagnostic = || {
                        let detail = format!(
                            "worker group {} exited cleanly before the run started ({status})",
                            self.worker_group_id
                        );
                        if terminal.is_empty() {
                            detail
                        } else {
                            format!("{detail}; terminal: {terminal}")
                        }
                    };
                    match startup.fail_if_startup_open(diagnostic) {
                        // START is published: this group finished its work; park so the
                        // controller's select! keeps waiting on the transport instead.
                        None => std::future::pending().await,
                        Some(failure) => failure,
                    }
                }
                Ok(status) => {
                    let terminal = terminal_stdout(child).await;
                    let detail =
                        format!("worker group {} exited with {status}", self.worker_group_id);
                    let detail = if terminal.is_empty() {
                        detail
                    } else {
                        format!("{detail}; terminal: {terminal}")
                    };
                    // A non-zero exit is a failure either way, but it must also refuse
                    // START publication so the survivors are not released.
                    startup.record_startup_failure(&detail);
                    detail
                }
                Err(error) => {
                    let detail = format!(
                        "worker group {} could not be waited on: {error}",
                        self.worker_group_id
                    );
                    startup.record_startup_failure(&detail);
                    detail
                }
            },
            None => std::future::pending().await,
        }
    }

    /// Request termination of this specific group and observe its terminal state.
    /// A remote launcher has no per-group termination authority yet; lack of a
    /// local child is not evidence that its remote process stopped.
    pub async fn request_termination(&mut self, worker_group_id: u32) -> Result<TerminationState> {
        ensure!(
            self.worker_group_id == worker_group_id,
            "worker group termination identity mismatch: expected {}, got {worker_group_id}",
            self.worker_group_id
        );
        let Some(child) = self.child.as_mut() else {
            anyhow::bail!(
                "worker group {worker_group_id} termination Unsupported: remote launcher has no per-group termination authority"
            );
        };
        // The owning watcher alone calls this method; kill() waits for the
        // child, and an already-exited child has already been reaped by try_wait.
        if child
            .try_wait()
            .context("checking local worker group exit status")?
            .is_none()
        {
            child
                .kill()
                .await
                .context("stopping and reaping local worker group")?;
        }
        Ok(TerminationState::ObservedTerminal)
    }

    /// Stop and reap a locally owned child during ordinary watcher cleanup.
    /// True once this handle's own local child has exited and been reaped.
    /// Remote handles own no child and never observe an exit here.
    pub fn has_observed_exit(&mut self) -> bool {
        self.child
            .as_mut()
            .is_some_and(|child| matches!(child.try_wait(), Ok(Some(_))))
    }

    pub async fn stop_and_reap(&mut self) -> Result<()> {
        if self.child.is_none() {
            return Ok(());
        }
        self.request_termination(self.worker_group_id).await?;
        Ok(())
    }
}

/// Read the bounded head of a local child's retained stdout for a failure diagnostic.
///
/// The launcher pipes stdout and inherits stderr, so this is the only channel that can
/// name the child's own terminal failure at the controller. Bounded to the first 64 KiB so
/// a chatty child cannot inflate the controller's error path.
async fn terminal_stdout(child: &mut Child) -> String {
    let mut terminal = String::new();
    if let Some(stdout) = child.stdout.take() {
        let mut stdout = stdout.take(64 * 1024);
        let _ = stdout.read_to_string(&mut terminal).await;
    }
    terminal.trim().to_owned()
}

/// A termination request is not sufficient to release the cancellation barrier.
/// Only a confirmed terminal observation satisfies it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminationState {
    /// The launcher accepted the request but has not observed termination.
    Requested,
    /// The launcher observed that the exact worker group stopped.
    ObservedTerminal,
}

/// Stop and reap every local child that started before a later launch failure.
///
/// Launch is synchronous because it establishes bootstrap state before the
/// controller starts its async lifecycle. `start_kill` makes each child exit,
/// then `try_wait` reaps it before this function returns, preserving the same
/// ownership guarantee as cancellation cleanup.
#[cfg(unix)]
fn stop_and_reap_launched_worker_groups(handles: &mut [WorkerGroupHandle]) -> Result<()> {
    let mut failures = Vec::new();
    for handle in handles.iter_mut() {
        let Some(child) = handle.child.as_mut() else {
            continue;
        };
        match child.try_wait() {
            Ok(Some(_)) => {}
            Ok(None) => {
                if let Err(error) = child.start_kill() {
                    failures.push(format!(
                        "could not stop worker group {} after launch failure: {error}",
                        handle.worker_group_id
                    ));
                }
            }
            Err(error) => failures.push(format!(
                "could not check worker group {} after launch failure: {error}",
                handle.worker_group_id
            )),
        }
    }

    for handle in handles.iter_mut() {
        let Some(child) = handle.child.as_mut() else {
            continue;
        };
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(1)),
                Err(error) => {
                    failures.push(format!(
                        "could not reap worker group {} after launch failure: {error}",
                        handle.worker_group_id
                    ));
                    break;
                }
            }
        }
    }

    ensure!(failures.is_empty(), "{}", failures.join("; "));
    Ok(())
}

/// Starts (or expects) a run's worker groups; the transport is always velo.
pub trait WorkerGroupLauncher {
    /// Start the worker groups and return handles the controller watches for hard failure.
    fn launch(&self, ctx: WorkerGroupLaunchContext) -> Result<Vec<WorkerGroupHandle>>;
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static TEST_WORKER_ARGUMENTS: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
}

/// Run a boundary proof with the current test executable's worker-role arguments.
/// Bootstrap delivery and child custody still use the actual local launcher.
#[cfg(any(test, feature = "test-util"))]
pub fn with_worker_group_test_arguments<T>(
    arguments: Vec<String>,
    operation: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<Vec<String>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_WORKER_ARGUMENTS.with(|current| *current.borrow_mut() = self.0.take());
        }
    }
    let previous = TEST_WORKER_ARGUMENTS.with(|current| current.replace(Some(arguments)));
    let _restore = Restore(previous);
    operation()
}

/// Spawns `aiperf --worker-group` subprocesses on this host.
pub struct LocalLauncher;

impl LocalLauncher {
    /// Build (but do not spawn) the `Command` for one worker group — its own function so
    /// the env wiring is unit-testable without spawning a process.
    pub fn worker_group_command(
        &self,
        ctx: &WorkerGroupLaunchContext,
        worker_group_id: u32,
    ) -> tokio::process::Command {
        use std::process::Stdio;
        // `current_exe` can fail; a failure surfaces at launch, so build eagerly.
        let exe = std::env::current_exe().unwrap_or_else(|_| "aiperf runner".into());
        let mut command = tokio::process::Command::new(exe);
        #[cfg(any(test, feature = "test-util"))]
        if let Some(arguments) = TEST_WORKER_ARGUMENTS.with(|current| current.borrow().clone()) {
            command.args(arguments);
        } else {
            command.arg("--worker-group");
        }
        #[cfg(not(any(test, feature = "test-util")))]
        command.arg("--worker-group");
        command
            .env(WORKER_GROUP_ID_ENV, worker_group_id.to_string())
            .env(WORKER_GROUP_COUNT_ENV, ctx.worker_group_count.to_string())
            .env(DISTRIBUTED_CONTROLLER_ADDR_ENV, &ctx.controller_coordinate)
            // Local children receive the completed partition's private material
            // only on FD3. Never inherit stale public policy or a controller key.
            .env_remove(crate::distributed::run_bootstrap::PRIVATE_BOOTSTRAP_ENV)
            .env_remove(crate::distributed::run_bootstrap::PRIVATE_BOOTSTRAP_FILE_ENV)
            .env_remove(crate::distributed::run_bootstrap::CONTROLLER_PRIVATE_BOOTSTRAP_FILE_ENV)
            .env_remove(crate::distributed::run_bootstrap::RUN_ID_ENV)
            .env_remove(DISTRIBUTED_TRUST_ENV)
            .env_remove("AIPERF_RUN_TOKEN")
            .env_remove(crate::distributed::run_bootstrap::WORKER_BOOTSTRAP_FD_ENV)
            // A worker group fetches its spec over velo and ships records over velo; keep
            // stderr is inherited for diagnostics. The worker's one terminal
            // envelope is retained so a non-zero child exit identifies its
            // actual failure at the controller rather than only its status.
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            // On any controller abort the runtime drops the watcher tasks owning
            // these children; kill_on_drop then SIGKILLs each worker group so a failed run
            // never leaves worker groups generating load.
            .kill_on_drop(true);
        // kill_on_drop only fires on the controller's graceful Drop. A SIGKILLed
        // or OOM-killed controller skips Drop entirely, so also arm a kernel-backed
        // parent-death signal: the worker group is SIGKILLed the moment the controller dies.
        aiperf_core::fsio::process::set_parent_death_signal(command.as_std_mut());
        if let Ok(bases) = serde_json::to_string(&ctx.phase_ordinal_bases) {
            command.env(WORKER_GROUP_PHASE_ORDINAL_BASES_ENV, bases);
        }
        if let Ok(bases) = serde_json::to_string(&ctx.phase_draw_bases) {
            command.env(WORKER_GROUP_PHASE_DRAW_BASES_ENV, bases);
        }
        if let Some(authority) = &ctx.artifact_authority {
            command.env(DISTRIBUTED_ARTIFACT_ADDR_ENV, authority);
        }
        if let Some(ref tokenizers) = ctx.resolved_tokenizers
            && let Ok(json) = serde_json::to_string(tokenizers)
        {
            command.env(RESOLVED_TOKENIZERS_ENV, json);
            if !ctx.resolved_tokenizer_name_or_path.is_empty()
                && let Ok(json) = serde_json::to_string(&ctx.resolved_tokenizer_name_or_path)
            {
                command.env(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, json);
            }
            if !ctx.resolved_tokenizer_repositories.is_empty()
                && let Ok(json) = serde_json::to_string(&ctx.resolved_tokenizer_repositories)
            {
                command.env(RESOLVED_TOKENIZER_REPOSITORY_ENV, json);
            }
        }
        command
    }
}

#[cfg(unix)]
fn inherit_bootstrap_fd(command: &mut tokio::process::Command, source_fd: i32) {
    // SAFETY: this hook runs after fork and before exec and invokes only async-signal-safe
    // descriptor operations. The parent retains ownership and closes its copy after spawn.
    unsafe {
        command.pre_exec(move || {
            if source_fd == WORKER_BOOTSTRAP_FD {
                if libc::fcntl(WORKER_BOOTSTRAP_FD, libc::F_SETFD, 0) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            } else {
                if libc::dup2(source_fd, WORKER_BOOTSTRAP_FD) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                libc::close(source_fd);
            }
            Ok(())
        });
    }
    command.env(WORKER_BOOTSTRAP_FD_ENV, WORKER_BOOTSTRAP_FD.to_string());
}

impl WorkerGroupLauncher for LocalLauncher {
    fn launch(&self, ctx: WorkerGroupLaunchContext) -> Result<Vec<WorkerGroupHandle>> {
        #[cfg(not(unix))]
        {
            let _ = ctx;
            bail!("local distributed security delivery requires unix inherited descriptors");
        }
        #[cfg(unix)]
        {
            let mut ctx = ctx;
            let mut local_bootstrap = ctx
                .local_bootstrap
                .take()
                .context("local launcher has no private bootstrap provisioner")?;
            let mut handles = Vec::with_capacity(ctx.worker_group_count as usize);
            let launch = (|| {
                for worker_group_id in 0..ctx.worker_group_count {
                    let material = local_bootstrap.take(worker_group_id)?;
                    let (child_read, mut parent_write) = UnixStream::pair()
                        .context("creating worker group private bootstrap pipe")?;
                    parent_write
                        .set_write_timeout(Some(std::time::Duration::from_secs(300)))
                        .context("bounding worker bootstrap delivery")?;
                    let mut command = self.worker_group_command(&ctx, worker_group_id);
                    inherit_bootstrap_fd(&mut command, child_read.as_raw_fd());
                    let child = command
                        .spawn()
                        .with_context(|| format!("spawning worker group {worker_group_id}"))?;
                    handles.push(WorkerGroupHandle {
                        child: Some(child),
                        worker_group_id,
                    });
                    drop(child_read);
                    parent_write.write_all(&material).with_context(|| {
                        format!("delivering private bootstrap to worker group {worker_group_id}")
                    })?;
                    drop(parent_write);
                }
                Ok(())
            })();
            if let Err(error) = launch {
                return match stop_and_reap_launched_worker_groups(&mut handles) {
                    Ok(()) => Err(error),
                    Err(cleanup_error) => Err(error.context(format!(
                        "also failed to stop and reap previously launched worker groups: {cleanup_error:#}"
                    ))),
                };
            }
            Ok(handles)
        }
    }
}

/// Expects worker groups that a Kubernetes JobSet/operator already created. Spawns nothing;
/// the pods discover the controller from the operator-injected env.
pub struct K8sLauncher;

impl WorkerGroupLauncher for K8sLauncher {
    fn launch(&self, ctx: WorkerGroupLaunchContext) -> Result<Vec<WorkerGroupHandle>> {
        #[cfg(unix)]
        ensure!(
            ctx.local_bootstrap.is_none(),
            "k8s launcher received local private bootstrap"
        );
        tracing::info!(
            worker_group_count = ctx.worker_group_count,
            "distributed k8s launcher: expecting worker group pods to register (no local spawn)"
        );
        Ok((0..ctx.worker_group_count)
            .map(|worker_group_id| WorkerGroupHandle {
                child: None,
                worker_group_id,
            })
            .collect())
    }
}

/// Expects worker groups that `srun` already launched as sibling tasks of this allocation.
///
/// Like [`K8sLauncher`], it spawns nothing: under SLURM every task of the run is
/// launched by `srun` at once, so the rank-0 (controller) task only reports how many
/// worker group tasks to expect. Each worker group task discovers the controller from the
/// allocation-derived coordinate (rank-0 node host + velo port), injected into its
/// environment by the `aiperf slurm run` rank dispatch — not by an operator. Worker group
/// liveness is SLURM's concern (a failed task fails the step); the controller uses
/// its registration/collect timeout as the backstop, exactly as for k8s.
pub struct SlurmLauncher;

impl WorkerGroupLauncher for SlurmLauncher {
    fn launch(&self, ctx: WorkerGroupLaunchContext) -> Result<Vec<WorkerGroupHandle>> {
        #[cfg(unix)]
        ensure!(
            ctx.local_bootstrap.is_none(),
            "slurm launcher received local private bootstrap"
        );
        tracing::info!(
            worker_group_count = ctx.worker_group_count,
            "distributed slurm launcher: expecting srun-launched worker group tasks to register (no local spawn)"
        );
        Ok((0..ctx.worker_group_count)
            .map(|worker_group_id| WorkerGroupHandle {
                child: None,
                worker_group_id,
            })
            .collect())
    }
}

/// Select the launcher from [`DISTRIBUTED_LAUNCHER_ENV`] (`local` default, `k8s`, `slurm`).
pub fn select_launcher() -> Box<dyn WorkerGroupLauncher> {
    match std::env::var(DISTRIBUTED_LAUNCHER_ENV).as_deref() {
        Ok("k8s") => Box::new(K8sLauncher),
        Ok("slurm") => Box::new(SlurmLauncher),
        _ => Box::new(LocalLauncher),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn local_child_receives_secret_only_on_inherited_pipe() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let output = directory.path().join("role-material.bin");
        let secret = b"opaque-role-material";
        let (child_read, mut parent_write) = UnixStream::pair().expect("security pipe");
        let mut command = tokio::process::Command::new("/bin/sh");
        command
            .arg("-c")
            .arg("cat <&3 >\"$1\"")
            .arg("aiperf-security-test")
            .arg(&output);
        inherit_bootstrap_fd(&mut command, child_read.as_raw_fd());

        let env_values = command
            .as_std()
            .get_envs()
            .filter_map(|(_, value)| value.and_then(std::ffi::OsStr::to_str))
            .collect::<Vec<_>>();
        assert_eq!(
            env_values
                .iter()
                .find(|value| **value == WORKER_BOOTSTRAP_FD.to_string()),
            Some(&"3")
        );
        assert!(!env_values.iter().any(|value| value.as_bytes() == secret));
        assert!(
            !command
                .as_std()
                .get_args()
                .any(|value| value.as_encoded_bytes() == secret)
        );

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let status = runtime.block_on(async move {
            let mut child = command.spawn().expect("spawn child");
            drop(child_read);
            parent_write.write_all(secret).expect("write material");
            drop(parent_write);
            child.wait().await.expect("wait child")
        });
        assert!(status.success());
        assert_eq!(std::fs::read(output).expect("read material"), secret);
    }

    fn context() -> WorkerGroupLaunchContext {
        let mut bases = BTreeMap::new();
        bases.insert("profiling".to_owned(), 0);
        WorkerGroupLaunchContext {
            worker_group_count: 2,
            controller_coordinate: "file:/tmp/controller-peer.rmp".to_owned(),
            phase_ordinal_bases: bases,
            phase_draw_bases: BTreeMap::new(),
            artifact_authority: Some("controller.local:9600".to_owned()),
            resolved_tokenizers: None,
            resolved_tokenizer_name_or_path: BTreeMap::new(),
            resolved_tokenizer_repositories: BTreeMap::new(),
            #[cfg(unix)]
            local_bootstrap: None,
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancellation_stops_and_reaps_local_worker_group() {
        let child = tokio::process::Command::new("/bin/sh")
            .args(["-c", "exec sleep 60"])
            .kill_on_drop(true)
            .spawn()
            .expect("start local worker group fixture");
        let pid = child.id().expect("local worker group pid");
        let mut handle = WorkerGroupHandle {
            child: Some(child),
            worker_group_id: 0,
        };

        assert_eq!(
            handle
                .request_termination(0)
                .await
                .expect("local termination observation"),
            TerminationState::ObservedTerminal
        );

        assert!(
            !std::path::Path::new(&format!("/proc/{pid}")).exists(),
            "reaped worker group process must not remain alive"
        );
    }

    #[cfg(unix)]
    #[test]
    fn failed_launch_reaps_previously_started_worker_groups() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let _runtime = runtime.enter();
        let child = tokio::process::Command::new("/bin/sh")
            .args(["-c", "exec sleep 60"])
            .kill_on_drop(true)
            .spawn()
            .expect("start local worker group fixture");
        let pid = child.id().expect("local worker group pid");
        let mut handles = vec![WorkerGroupHandle {
            child: Some(child),
            worker_group_id: 0,
        }];

        stop_and_reap_launched_worker_groups(&mut handles)
            .expect("failed launch cleanup reaps already-started worker groups");

        assert!(
            !std::path::Path::new(&format!("/proc/{pid}")).exists(),
            "reaped worker group process must not remain alive"
        );
    }

    /// Drive `future` to completion without a wall-clock timeout: yield to the runtime
    /// until it resolves or a bounded poll budget is exhausted. Keeps this module free of
    /// real-time waits, which the unit-test timing gate rejects.
    #[cfg(unix)]
    async fn poll_to_completion<F: std::future::Future>(
        future: F,
        budget: usize,
    ) -> Option<F::Output> {
        let mut future = std::pin::pin!(future);
        for _ in 0..budget {
            if let std::task::Poll::Ready(output) = futures::poll!(future.as_mut()) {
                return Some(output);
            }
            tokio::task::yield_now().await;
        }
        None
    }

    /// A startup failure recorded before the transition refuses to publish START, so the
    /// survivors of a failed startup are never released.
    #[test]
    fn recorded_startup_failure_refuses_to_publish_start() {
        let gate = StartupGate::default();
        assert_eq!(
            gate.fail_if_startup_open(|| "worker group 1 exited cleanly".to_owned()),
            Some("worker group 1 exited cleanly".to_owned())
        );

        let published = std::cell::Cell::new(false);
        let error = gate
            .publish_start(|| {
                published.set(true);
                Some(())
            })
            .expect_err("a recorded failure must refuse publication");
        assert_eq!(error, "worker group 1 exited cleanly");
        assert!(!published.get(), "START must not be published");
    }

    /// A non-zero exit during startup also refuses START publication, so the survivors of a
    /// failed startup are never released — the clean-exit arm is not the only one that
    /// records.
    #[cfg(unix)]
    #[tokio::test]
    async fn non_zero_exit_refuses_to_publish_start() {
        let child = tokio::process::Command::new("/bin/sh")
            .args(["-c", "exit 3"])
            .kill_on_drop(true)
            .spawn()
            .expect("start failing worker group fixture");
        let mut handle = WorkerGroupHandle {
            child: Some(child),
            worker_group_id: 4,
        };
        let startup = StartupGate::default();

        let failure = poll_to_completion(handle.wait_failure(&startup), 500_000)
            .await
            .expect("a non-zero exit is reported");
        assert!(failure.contains("worker group 4 exited"), "{failure}");

        let published = std::cell::Cell::new(false);
        let error = startup
            .publish_start(|| {
                published.set(true);
                Some(())
            })
            .expect_err("a recorded startup failure must refuse publication");
        assert!(error.contains("worker group 4 exited"), "{error}");
        assert!(!published.get(), "START must not be published");
    }

    /// After START is published the same clean exit classifies as a finished group.
    #[test]
    fn published_start_classifies_clean_exits_as_finished() {
        let gate = StartupGate::default();
        gate.publish_start(|| Some(()))
            .expect("START publishes with no recorded failure");
        assert!(
            gate.fail_if_startup_open(|| "unused".to_owned()).is_none(),
            "a published START classifies clean exits as finished groups"
        );
    }

    /// Publication and pre-start classification are one transition, so they can never both
    /// happen: either a clean exit is classified pre-start and START is refused, or START
    /// is published and the exit is classified as a finished group. Raced across threads
    /// because the controller and its watchers run on a multithreaded runtime.
    #[test]
    fn publication_and_pre_start_classification_never_both_happen() {
        for _ in 0..500 {
            let gate = std::sync::Arc::new(StartupGate::default());
            let publisher = {
                let gate = std::sync::Arc::clone(&gate);
                std::thread::spawn(move || gate.publish_start(|| Some(())).is_ok())
            };
            let classifier = {
                let gate = std::sync::Arc::clone(&gate);
                std::thread::spawn(move || {
                    gate.fail_if_startup_open(|| "worker group exited cleanly".to_owned())
                })
            };
            let published = publisher.join().expect("publisher thread");
            let classified = classifier.join().expect("classifier thread");
            assert_ne!(
                published,
                classified.is_some(),
                "START publication and a pre-start classification must never both happen"
            );
        }
    }

    /// A worker group that exits cleanly before the registration/preflight barrier
    /// completes has failed to come up: parking here would turn a fast, diagnosable
    /// failure into a full registration-timeout wait.
    #[cfg(unix)]
    #[tokio::test]
    async fn clean_exit_before_the_run_starts_is_a_failure() {
        let child = tokio::process::Command::new("/bin/sh")
            .args(["-c", "exit 0"])
            .kill_on_drop(true)
            .spawn()
            .expect("start clean-exiting worker group fixture");
        let mut handle = WorkerGroupHandle {
            child: Some(child),
            worker_group_id: 2,
        };
        let startup = StartupGate::default();

        let failure = poll_to_completion(handle.wait_failure(&startup), 500_000)
            .await
            .expect("a clean pre-start exit must be reported, not parked");

        assert!(
            failure.contains("worker group 2 exited"),
            "diagnostic must name the group: {failure}"
        );
        assert!(
            failure.contains("before the run started"),
            "diagnostic must say the exit preceded the run: {failure}"
        );
    }

    /// Once the barriers have completed, a clean exit is a group that finished its
    /// work and shipped its partition; the controller keeps waiting on the transport.
    #[cfg(unix)]
    #[tokio::test]
    async fn clean_exit_after_the_run_started_is_not_a_failure() {
        let child = tokio::process::Command::new("/bin/sh")
            .args(["-c", "exit 0"])
            .kill_on_drop(true)
            .spawn()
            .expect("start clean-exiting worker group fixture");
        let mut handle = WorkerGroupHandle {
            child: Some(child),
            worker_group_id: 2,
        };
        let startup = StartupGate::default();
        startup
            .publish_start(|| Some(()))
            .expect("START publishes with no recorded failure");

        assert!(
            poll_to_completion(handle.wait_failure(&startup), 50_000)
                .await
                .is_none(),
            "a clean post-start exit must park rather than report a failure"
        );
    }

    #[cfg(not(unix))]
    #[test]
    fn local_launcher_refuses_without_unix_private_descriptor_delivery() {
        let error = LocalLauncher
            .launch(context())
            .err()
            .expect("non-Unix local delivery must refuse before spawning");
        assert_eq!(
            error.to_string(),
            "local distributed security delivery requires unix inherited descriptors"
        );
    }

    #[test]
    fn local_launcher_strips_stale_private_and_public_bootstrap_overrides() {
        let command = LocalLauncher.worker_group_command(&context(), 0);
        let removed = command
            .as_std()
            .get_envs()
            .filter_map(|(name, value)| value.is_none().then_some(name))
            .collect::<std::collections::BTreeSet<_>>();
        for name in [
            crate::distributed::run_bootstrap::PRIVATE_BOOTSTRAP_ENV,
            crate::distributed::run_bootstrap::PRIVATE_BOOTSTRAP_FILE_ENV,
            crate::distributed::run_bootstrap::CONTROLLER_PRIVATE_BOOTSTRAP_FILE_ENV,
            crate::distributed::run_bootstrap::RUN_ID_ENV,
            DISTRIBUTED_TRUST_ENV,
            "AIPERF_RUN_TOKEN",
            crate::distributed::run_bootstrap::WORKER_BOOTSTRAP_FD_ENV,
        ] {
            assert!(
                removed.contains(std::ffi::OsStr::new(name)),
                "{name} must not leak or override FD material"
            );
        }
    }

    #[test]
    fn local_launcher_sets_worker_group_env() {
        let cmd = LocalLauncher.worker_group_command(&context(), 1);
        let envs: std::collections::HashMap<String, String> = cmd
            .as_std()
            .get_envs()
            .filter_map(|(key, value)| {
                Some((key.to_str()?.to_owned(), value?.to_str()?.to_owned()))
            })
            .collect();
        assert_eq!(envs.get(WORKER_GROUP_ID_ENV).map(String::as_str), Some("1"));
        assert_eq!(
            envs.get(WORKER_GROUP_COUNT_ENV).map(String::as_str),
            Some("2")
        );
        assert_eq!(
            envs.get(DISTRIBUTED_CONTROLLER_ADDR_ENV)
                .map(String::as_str),
            Some("file:/tmp/controller-peer.rmp")
        );
        assert!(envs.contains_key(WORKER_GROUP_PHASE_ORDINAL_BASES_ENV));
        assert_eq!(
            envs.get(DISTRIBUTED_ARTIFACT_ADDR_ENV).map(String::as_str),
            Some("controller.local:9600")
        );
        assert!(!envs.contains_key("AIPERF_DISTRIBUTED_SHIP_ADDR"));
    }

    #[test]
    fn resolved_tokenizers_injected_when_present() {
        let mut ctx = context();
        let mut map = BTreeMap::new();
        map.insert(
            "openai-community/gpt2".to_owned(),
            "/cache/gpt2-tokenizer".to_owned(),
        );
        ctx.resolved_tokenizers = Some(map);
        ctx.resolved_tokenizer_name_or_path.insert(
            "openai-community/gpt2".to_owned(),
            Some("openai-community/gpt2".to_owned()),
        );
        ctx.resolved_tokenizer_name_or_path
            .insert("offline-snapshot".to_owned(), None);
        ctx.resolved_tokenizer_repositories
            .insert("offline-snapshot".to_owned(), "org/offline".to_owned());
        let cmd = LocalLauncher.worker_group_command(&ctx, 1);
        let envs: std::collections::HashMap<String, String> = cmd
            .as_std()
            .get_envs()
            .filter_map(|(key, value)| {
                Some((key.to_str()?.to_owned(), value?.to_str()?.to_owned()))
            })
            .collect();
        assert_eq!(
            envs.get(RESOLVED_TOKENIZERS_ENV).map(String::as_str),
            Some(r#"{"openai-community/gpt2":"/cache/gpt2-tokenizer"}"#),
        );
        assert_eq!(
            envs.get(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV)
                .map(String::as_str),
            Some(r#"{"offline-snapshot":null,"openai-community/gpt2":"openai-community/gpt2"}"#),
        );
        assert_eq!(
            envs.get(RESOLVED_TOKENIZER_REPOSITORY_ENV)
                .map(String::as_str),
            Some(r#"{"offline-snapshot":"org/offline"}"#),
        );
    }

    #[test]
    fn resolved_tokenizers_absent_when_none() {
        let ctx = context();
        let cmd = LocalLauncher.worker_group_command(&ctx, 1);
        let envs: std::collections::HashMap<String, String> = cmd
            .as_std()
            .get_envs()
            .filter_map(|(key, value)| {
                Some((key.to_str()?.to_owned(), value?.to_str()?.to_owned()))
            })
            .collect();
        assert!(!envs.contains_key(RESOLVED_TOKENIZERS_ENV));
        assert!(!envs.contains_key(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV));
    }

    #[test]
    fn k8s_launcher_spawns_nothing_but_expects_all_worker_groups() {
        let handles = K8sLauncher.launch(context()).expect("k8s launch");
        assert_eq!(handles.len(), 2);
        assert!(handles.iter().all(|handle| handle.child.is_none()));
    }

    #[tokio::test]
    async fn remote_termination_is_explicitly_unsupported_and_identity_fenced() {
        for mut handle in K8sLauncher.launch(context()).expect("k8s launch") {
            let id = handle.worker_group_id();
            assert!(
                format!(
                    "{:#}",
                    handle
                        .request_termination(id + 1)
                        .await
                        .expect_err("identity mismatch")
                )
                .contains("identity mismatch")
            );
            assert!(
                format!(
                    "{:#}",
                    handle
                        .request_termination(id)
                        .await
                        .expect_err("unsupported")
                )
                .contains("Unsupported")
            );
        }
        for mut handle in SlurmLauncher.launch(context()).expect("slurm launch") {
            let id = handle.worker_group_id();
            assert!(
                format!(
                    "{:#}",
                    handle
                        .request_termination(id)
                        .await
                        .expect_err("unsupported")
                )
                .contains("Unsupported")
            );
        }
    }

    #[test]
    fn slurm_launcher_spawns_nothing_but_expects_all_worker_groups() {
        let handles = SlurmLauncher.launch(context()).expect("slurm launch");
        assert_eq!(handles.len(), 2);
        assert!(handles.iter().all(|handle| handle.child.is_none()));
    }
}
