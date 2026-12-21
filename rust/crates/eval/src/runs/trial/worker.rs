// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local task composition shared by single trials and suite workers.

use std::{cell::Cell, rc::Rc, sync::Arc, time::Duration};

use crate::execution::contracts::execution::DockerRuntime;
use crate::execution::{
    Deadline,
    task_runtime::{EvalTaskFactory, OrphanSweepBounds, OrphanSweeper, TaskMechanismSource},
};
use aiperf_core::clock::Clock;
use aiperf_workloads::agent::api::environment::{EnvLabel, EnvironmentReaper};
use anyhow::{Result, anyhow};

use crate::runs::trial::TrialServices;

const ENVIRONMENT_CLOSE_TIMEOUT: Duration = Duration::from_secs(60);
const REAPER_CAPACITY: usize = 4;

/// A thread-safe recipe, not a task runtime or another execution pipeline.
///
/// There is no default provider: the composition root names its source. The
/// host Docker CLI is injected as a `Task` over its `TaskMechanismSource`.
#[derive(Clone)]
pub enum LocalProvider {
    /// An injected provider whose mechanisms are constructed on each worker.
    Task(Arc<dyn TaskMechanismSource>),
    /// Scripted image operations and a framed fake mechanism under the real runtime.
    #[cfg(any(test, feature = "fake-container-runtime"))]
    Fake(Arc<crate::runs::trial::fake::FakeContainerState>),
}

impl LocalProvider {
    /// The injected task mechanism source, when this provider has one. The
    /// in-memory fault-matrix provider owns no source, so callers that run or
    /// recover source-owned custody skip it rather than approximate it.
    pub fn task_source(&self) -> Option<&Arc<dyn TaskMechanismSource>> {
        match self {
            Self::Task(source) => Some(source),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            Self::Fake(_) => None,
        }
    }

    /// Resolves ordinary-profile identity facts without worker or image effects.
    pub fn ordinary_runtime_facts(
        &self,
    ) -> Result<
        crate::model::wire::task::runtime::TaskMechanismFacts,
        crate::model::wire::task::runtime::TaskRuntimeError,
    > {
        match self {
            Self::Task(source) => source.ordinary_runtime_facts(),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            Self::Fake(state) => Ok(crate::model::wire::task::runtime::TaskMechanismFacts {
                backend: crate::model::wire::task::runtime::TaskMechanismBackend::Scripted,
                helper_protocol_version: crate::model::wire::task::protocol::VERSION,
                supports_agent_protocol: state.supports_agent_protocol(),
                startup: None,
            }),
        }
    }

    /// The Docker image runtime this provider builds and observes lazily
    /// built task images through, when it has one; a task-mechanism provider
    /// prepares no Docker images. Construction only — the runtime's first
    /// daemon contact is the caller's probe, and no run label is stamped, so
    /// the probe's helper containers are not attributed to any run.
    pub fn image_runtime(&self, clock: &Rc<dyn Clock>) -> Option<Rc<dyn DockerRuntime>> {
        match self {
            Self::Task(source) => source.image_runtime(clock, None, None),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            Self::Fake(state) => Some(Rc::new(state.runtime())),
        }
    }

    /// Whether this provider journals per-(generation, role) custody below the
    /// trial root, so superseded generations are deleted by exact ID.
    pub fn binds_trial_custody_directory(&self) -> bool {
        match self {
            Self::Task(source) => source.binds_trial_custody_directory(),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            Self::Fake(_) => false,
        }
    }

    /// Open this provider's independently owned run-label orphan backstop.
    ///
    /// An independent worker sweeps only its own label, so both passes use the
    /// worker policy rather than the coordinator's wider resume bound.
    pub fn open_orphan_sweeper(&self, clock: &Rc<dyn Clock>) -> Option<Rc<dyn OrphanSweeper>> {
        match self {
            Self::Task(source) => source.open_orphan_sweeper(clock, OrphanSweepBounds::WORKER),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            Self::Fake(_) => None,
        }
    }

    /// The Docker source carried through the injected `Task` route.
    ///
    /// Composition proofs use this so they exercise the injected path without
    /// naming the concrete provider crate, which non-leaf packages must not
    /// depend on. Construction contacts no daemon.
    #[cfg(any(test, feature = "test-util"))]
    pub fn docker_task_source() -> Self {
        Self::Task(std::sync::Arc::new(
            crate::docker::task_mechanism::DockerTaskMechanismSource::new(),
        ))
    }

    /// Reconcile one retained verifier custody journal through a newly qualified provider owner.
    /// This cleanup-only path never reconstructs a task runtime or admits a new task.
    pub async fn reconcile_verifier_custody(
        &self,
        directory: &std::fs::File,
        execution: &crate::model::wire::task::runtime::TrialExecutionContext,
        clock: &Rc<dyn Clock>,
        deadline: &Deadline,
    ) -> Result<
        (
            crate::model::wire::task::runtime::TaskMechanismBackend,
            crate::model::wire::task::runtime::TaskCustodyPrefix,
        ),
        crate::model::wire::task::runtime::TaskRuntimeError,
    > {
        // The cleanup-only provider owner lives in `eval-docker`'s `ownership`
        // module, which is `#[cfg(unix)]`. On other hosts there is no
        // qualified-cleanup path, so the recovery is refused rather than
        // approximated from journal identities.
        #[cfg(not(unix))]
        {
            let _ = (directory, execution, clock, deadline);
            Err(crate::model::wire::task::runtime::TaskRuntimeError::Unsupported)
        }
        #[cfg(unix)]
        {
            let facts = self.ordinary_runtime_facts()?;
            let prefix = match self {
                Self::Task(source) => {
                    source
                        .reconcile_verifier_custody(directory, execution, clock, deadline)
                        .await?
                }
                #[cfg(any(test, feature = "fake-container-runtime"))]
                Self::Fake(_) => {
                    return Err(crate::model::wire::task::runtime::TaskRuntimeError::Unsupported);
                }
            };
            Ok((facts.backend, prefix))
        }
    }
}

/// One shared factory and the existing sole guard/reaper close owner.
pub struct HarborWorker {
    label: EnvLabel,
    reaper: Rc<EnvironmentReaper>,
    factory: EvalTaskFactory,
    image_runtime: Option<Rc<dyn DockerRuntime>>,
    orphan_sweeper: Option<Rc<dyn OrphanSweeper>>,
    sweep_failed: Cell<bool>,
}

impl HarborWorker {
    /// Mint an independent run label and compose this worker's task mechanism.
    ///
    /// The label is the Docker orphan-sweep key, so two live owners must never
    /// share one, and a guessable or reused label would let one run's teardown
    /// reap another's containers. Every open therefore draws 128 fresh bits from
    /// the OS CSPRNG (`eval-<32 lowercase hex>`) and refuses to open when the
    /// OS entropy source is unavailable.
    pub fn open_on(
        provider: &LocalProvider,
        clock: &Rc<dyn Clock>,
        cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    ) -> Result<Self> {
        let entropy = aiperf_core::rng::os_entropy::hex::<16>()
            .map_err(|error| anyhow!("OS entropy is unavailable for the run label: {error}"))?;
        let label = EnvLabel::new(format!("eval-{entropy}"))
            .map_err(|error| anyhow!("minting the run label: {error}"))?;
        let mut worker = Self::open_with_context(provider, clock, cancellation, label, "w0")?;
        worker.orphan_sweeper = provider.open_orphan_sweeper(clock);
        Ok(worker)
    }

    /// Compose the same worker under a suite-owned label and worker identity.
    pub fn open_with_context(
        provider: &LocalProvider,
        clock: &Rc<dyn Clock>,
        cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
        label: EnvLabel,
        worker_id: &str,
    ) -> Result<Self> {
        let reaper = EnvironmentReaper::new(
            clock.clone(),
            REAPER_CAPACITY,
            u64::try_from(ENVIRONMENT_CLOSE_TIMEOUT.as_nanos()).unwrap_or(u64::MAX),
        );
        let (mechanism, image_runtime): (_, Option<Rc<dyn DockerRuntime>>) = match provider {
            LocalProvider::Task(source) => (
                source.build(worker_id, clock)?,
                source.image_runtime(clock, cancellation, Some(&label)),
            ),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            LocalProvider::Fake(state) => (
                state.task_mechanism(worker_id, clock.clone()),
                Some(Rc::new(state.runtime())),
            ),
        };
        Ok(Self {
            label,
            reaper,
            factory: EvalTaskFactory::new(mechanism),
            image_runtime,
            orphan_sweeper: None,
            sweep_failed: Cell::new(false),
        })
    }

    /// Borrow the worker's shared trial services; callers add their own budgets/pools.
    pub fn services<'a>(&'a self, clock: &'a Rc<dyn Clock>) -> TrialServices<'a> {
        TrialServices {
            verifier_terminal: None,
            native_task_prompt: false,
            provider_environment_override: None,
            persistence_secrets: None,
            image_runtime: self.image_runtime.clone(),
            compose_image_payloads: None,
            factory: &self.factory,
            execution: None,
            custody_directory: None,
            reaper: &self.reaper,
            clock,
            allowance_clock: clock,
            label: &self.label,
            docker_ops: None,
            verifiers: None,
            budgets: None,
        }
    }

    /// Drain exact guards, then sweep only an independently owned Docker run label.
    /// Suite labels are shared and their sweep belongs to the suite coordinator.
    pub async fn close(&self) {
        let drain_started = std::time::Instant::now();
        tracing::debug!(label = %self.label.as_str(), "draining the worker's environments");
        self.reaper.drain().await;
        tracing::debug!(
            label = %self.label.as_str(),
            leaked = self.reaper.leaked_environments(),
            elapsed = ?drain_started.elapsed(),
            "worker environments drained"
        );
        if let Some(sweeper) = &self.orphan_sweeper
            && let Err(error) = sweeper.sweep(&self.label).await
        {
            self.sweep_failed.set(true);
            tracing::warn!(%error, "Docker run orphan sweep failed");
        }
    }

    /// Content-free run-level cleanup uncertainty, independent of exact guard results.
    pub fn cleanup_errors(&self) -> Vec<String> {
        if self.sweep_failed.get() {
            vec!["Docker run orphan sweep failed; resource absence is unproven".into()]
        } else {
            Vec::new()
        }
    }

    /// Environments reclaimed by the existing reaper backstop.
    pub fn leaked_environments(&self) -> u64 {
        self.reaper.leaked_environments()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use aiperf_test_support::isolation::ran_in_child;

    #[tokio::test(flavor = "current_thread")]
    async fn independent_workers_draw_distinct_os_entropy_orphan_sweep_labels() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = crate::runs::trial::frozen_clock::FrozenClock::new();
                let provider = LocalProvider::Fake(
                    crate::runs::trial::fake::FakeContainerState::new(Default::default()),
                );
                let labels: std::collections::BTreeSet<String> = (0..4)
                    .map(|_| {
                        HarborWorker::open_on(&provider, &clock, None)
                            .unwrap()
                            .label
                            .to_string()
                    })
                    .collect();
                assert_eq!(labels.len(), 4, "one process, four generations");
                for label in &labels {
                    let entropy = label.strip_prefix("eval-").expect("eval- prefix");
                    assert_eq!(entropy.len(), 32, "{label}");
                    assert!(
                        entropy
                            .bytes()
                            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
                        "{label}"
                    );
                    EnvLabel::new(label.clone()).expect("a Docker-safe label");
                }
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn only_independent_docker_workers_own_the_orphan_sweep() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = crate::runs::trial::frozen_clock::FrozenClock::new();
                // The Docker source carried through the injected `Task` route
                // installs the independently owned backstop.
                let docker = LocalProvider::docker_task_source();
                let direct = HarborWorker::open_on(&docker, &clock, None).unwrap();
                assert!(direct.orphan_sweeper.is_some());
                let shared = HarborWorker::open_with_context(
                    &docker,
                    &clock,
                    None,
                    EnvLabel::new("shared-suite").unwrap(),
                    "w0",
                )
                .unwrap();
                assert!(shared.orphan_sweeper.is_none());
                let fake = HarborWorker::open_on(
                    &LocalProvider::Fake(crate::runs::trial::fake::FakeContainerState::new(
                        Default::default(),
                    )),
                    &clock,
                    None,
                )
                .unwrap();
                assert!(fake.orphan_sweeper.is_none());
                assert!(direct.cleanup_errors().is_empty());
                direct.sweep_failed.set(true);
                assert_eq!(
                    direct.cleanup_errors(),
                    ["Docker run orphan sweep failed; resource absence is unproven"]
                );
                assert_eq!(
                    direct.leaked_environments(),
                    0,
                    "sweep failure is not a fabricated environment count"
                );
            })
            .await;
    }

    #[test]
    fn ordinary_runtime_facts_are_effect_free_and_do_not_infer_task_backends() {
        use crate::model::wire::task::runtime::{
            TaskBackendClass, TaskMechanismBackend, TaskRuntimeError, TaskStartupDisclosure,
        };
        #[derive(Debug)]
        struct GuardedSource;
        impl TaskMechanismSource for GuardedSource {
            fn build(
                &self,
                _worker_id: &str,
                _clock: &Rc<dyn Clock>,
            ) -> Result<Rc<dyn crate::execution::task_runtime::TaskMechanism>, TaskRuntimeError>
            {
                panic!("facts must not build a worker");
            }
        }
        let unknown = LocalProvider::Task(Arc::new(GuardedSource));
        assert_eq!(
            unknown.ordinary_runtime_facts(),
            Err(TaskRuntimeError::Unsupported)
        );
        // The injected Docker source's effect-free facts name its backend.
        let docker = LocalProvider::docker_task_source()
            .ordinary_runtime_facts()
            .unwrap();
        assert_eq!(
            docker.backend,
            TaskMechanismBackend::Container(TaskBackendClass::Docker)
        );
        assert_eq!(docker.startup, Some(TaskStartupDisclosure::docker()));
        assert_eq!(
            docker.helper_protocol_version,
            crate::model::wire::task::protocol::VERSION
        );
        assert!(!docker.supports_agent_protocol);
        let state = crate::runs::trial::fake::FakeContainerState::new(Default::default());
        let provider = LocalProvider::Fake(state.clone());
        let absent = provider.ordinary_runtime_facts().unwrap();
        assert_eq!(absent.backend, TaskMechanismBackend::Scripted);
        assert_eq!(absent.startup, None);
        assert!(!absent.supports_agent_protocol);
        state.set_agent_protocol_transcript(vec!["driver".into()], Vec::new());
        let ready = provider.ordinary_runtime_facts().unwrap();
        assert_eq!(ready.backend, TaskMechanismBackend::Scripted);
        assert_eq!(ready.startup, None);
        assert!(ready.supports_agent_protocol);
        let mechanism = state.task_mechanism(
            "facts",
            crate::runs::trial::frozen_clock::FrozenClock::new(),
        );
        assert_eq!(
            ready.supports_agent_protocol,
            mechanism.supports_agent_protocol()
        );
        assert_eq!(state.agent_protocol_observations(), (0, 0, Vec::new()));
    }

    /// An independently owned worker sweeps only its own label, so it must ask
    /// for the worker policy rather than the coordinator's wider resume bound.
    #[test]
    fn the_independent_worker_requests_the_worker_bounds() {
        use crate::execution::task_runtime::TaskMechanism;
        use crate::model::wire::task::runtime::TaskRuntimeError;
        use std::sync::Mutex;

        #[derive(Debug, Default)]
        struct RecordingSource {
            requested: Mutex<Option<OrphanSweepBounds>>,
        }

        impl TaskMechanismSource for RecordingSource {
            fn open_orphan_sweeper(
                &self,
                _clock: &Rc<dyn Clock>,
                bounds: OrphanSweepBounds,
            ) -> Option<Rc<dyn OrphanSweeper>> {
                *self.requested.lock().unwrap() = Some(bounds);
                None
            }

            fn build(
                &self,
                _worker_id: &str,
                _clock: &Rc<dyn Clock>,
            ) -> Result<Rc<dyn TaskMechanism>, TaskRuntimeError> {
                Err(TaskRuntimeError::Unsupported)
            }
        }

        let source = std::sync::Arc::new(RecordingSource::default());
        let clock: Rc<dyn Clock> = crate::runs::trial::frozen_clock::FrozenClock::new();
        let provider = LocalProvider::Task(source.clone());
        assert!(provider.open_orphan_sweeper(&clock).is_none());
        assert_eq!(
            *source.requested.lock().unwrap(),
            Some(OrphanSweepBounds::WORKER)
        );
    }

    /// Leaked-container reconciliation proof: the independent worker's
    /// `close()` must EXECUTE the injected source's sweep, not merely install
    /// it. These tests compose through `LocalProvider::Task` over the real
    /// Docker source and a scripted `docker` CLI on `PATH`, so a removed sweep
    /// call, a dropped label, or a swallowed failure each fails them.
    #[cfg(unix)]
    mod leaked_container_reconciliation {
        use super::*;
        use crate::docker::task_mechanism::DockerTaskMechanismSource;
        use crate::execution::contracts::execution::RUN_LABEL;
        use crate::execution::task_runtime::LocalBoxFuture;
        use crate::model::wire::task::runtime::TaskRuntimeError;
        use std::{path::PathBuf, sync::Mutex};

        /// A scripted `docker` over a state directory: `containers` and
        /// `networks` hold `<id> <run-label-value>` lines, listings answer only
        /// the exact label filter, removals delete the named line, and every
        /// invocation is appended to `log`. `fail_list` makes every listing
        /// exit nonzero, as an unreachable daemon would.
        const SCRIPTED_DOCKER: &str = r#"#!/bin/sh
state="$AIPERF_TEST_SHIM_STATE"
printf '%s\n' "$*" >> "$state/log"
for last; do :; done
list() {
  if [ -e "$state/fail_list" ]; then
    echo "daemon unavailable" >&2
    exit 1
  fi
  while read -r id value; do
    if [ "label=$AIPERF_TEST_SHIM_RUN_LABEL=$value" = "$last" ]; then
      printf '%s\n' "$id"
    fi
  done < "$state/$1"
}
remove() {
  grep -v "^$last " "$state/$1" > "$state/$1.next"
  mv "$state/$1.next" "$state/$1"
}
case "$1 $2" in
  "container ls") list containers ;;
  "network ls") list networks ;;
  "rm --force") remove containers ;;
  "network rm") remove networks ;;
esac
exit 0
"#;

        type SweepRecord = (String, OrphanSweepBounds, Result<u64, TaskRuntimeError>);

        /// The real Docker source behind the injected route, recording the
        /// policy each sweeper was opened with and every executed sweep.
        #[derive(Debug)]
        struct RecordingDockerSource {
            inner: DockerTaskMechanismSource,
            requested: Mutex<Vec<OrphanSweepBounds>>,
            sweeps: Arc<Mutex<Vec<SweepRecord>>>,
        }

        impl RecordingDockerSource {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    inner: DockerTaskMechanismSource::new(),
                    requested: Mutex::new(Vec::new()),
                    sweeps: Arc::new(Mutex::new(Vec::new())),
                })
            }
        }

        struct RecordingSweeper {
            inner: Rc<dyn OrphanSweeper>,
            sweeps: Arc<Mutex<Vec<SweepRecord>>>,
        }

        impl OrphanSweeper for RecordingSweeper {
            fn bounds(&self) -> OrphanSweepBounds {
                self.inner.bounds()
            }

            fn sweep<'a>(
                &'a self,
                label: &'a EnvLabel,
            ) -> LocalBoxFuture<'a, Result<u64, TaskRuntimeError>> {
                Box::pin(async move {
                    let result = self.inner.sweep(label).await;
                    self.sweeps.lock().unwrap().push((
                        label.as_str().to_owned(),
                        self.inner.bounds(),
                        result,
                    ));
                    result
                })
            }
        }

        impl TaskMechanismSource for RecordingDockerSource {
            fn ordinary_runtime_facts(
                &self,
            ) -> Result<crate::model::wire::task::runtime::TaskMechanismFacts, TaskRuntimeError>
            {
                self.inner.ordinary_runtime_facts()
            }

            fn open_orphan_sweeper(
                &self,
                clock: &Rc<dyn Clock>,
                bounds: OrphanSweepBounds,
            ) -> Option<Rc<dyn OrphanSweeper>> {
                self.requested.lock().unwrap().push(bounds);
                let inner = self.inner.open_orphan_sweeper(clock, bounds)?;
                Some(Rc::new(RecordingSweeper {
                    inner,
                    sweeps: self.sweeps.clone(),
                }))
            }

            fn build(
                &self,
                worker_id: &str,
                clock: &Rc<dyn Clock>,
            ) -> Result<Rc<dyn crate::execution::task_runtime::TaskMechanism>, TaskRuntimeError>
            {
                self.inner.build(worker_id, clock)
            }
        }

        /// The scripted CLI's root: `bin/docker` and an initially empty state
        /// directory. Returns the root, the child `PATH`, and the state path.
        fn scripted_docker(fail_listing: bool) -> (tempfile::TempDir, String, PathBuf) {
            use std::os::unix::fs::PermissionsExt;
            let root = tempfile::tempdir().expect("scripted docker root");
            let bin = root.path().join("bin");
            let state = root.path().join("state");
            std::fs::create_dir(&bin).unwrap();
            std::fs::create_dir(&state).unwrap();
            let docker = bin.join("docker");
            std::fs::write(&docker, SCRIPTED_DOCKER).unwrap();
            std::fs::set_permissions(&docker, std::fs::Permissions::from_mode(0o755)).unwrap();
            for file in ["containers", "networks", "log"] {
                std::fs::write(state.join(file), "").unwrap();
            }
            if fail_listing {
                std::fs::write(state.join("fail_list"), "").unwrap();
            }
            // The script itself needs grep and mv, so the inherited PATH stays.
            let inherited = std::env::var("PATH").unwrap_or_default();
            let path = format!("{}:{inherited}", bin.display());
            (root, path, state)
        }

        fn read_state(state: &std::path::Path, file: &str) -> String {
            std::fs::read_to_string(state.join(file)).unwrap()
        }

        /// A leaked container and network under the independent worker's label
        /// are removed by `close()` through the injected source's sweeper, with
        /// the worker bounds; a foreign label and a shared-suite label are left
        /// alone, and a shared worker never sweeps at all.
        #[tokio::test(flavor = "current_thread")]
        async fn close_executes_the_injected_sweep_and_removes_the_leak() {
            let (_root, path, state) = scripted_docker(false);
            if ran_in_child(
                concat!(
                    module_path!(),
                    "::",
                    stringify!(close_executes_the_injected_sweep_and_removes_the_leak)
                ),
                &[
                    ("PATH", Some(path.as_str())),
                    ("AIPERF_TEST_SHIM_STATE", state.to_str()),
                    ("AIPERF_TEST_SHIM_RUN_LABEL", Some(RUN_LABEL)),
                ],
            ) {
                return;
            }
            let state = PathBuf::from(std::env::var("AIPERF_TEST_SHIM_STATE").unwrap());
            tokio::task::LocalSet::new()
                .run_until(async {
                    let clock: Rc<dyn Clock> = crate::runs::trial::frozen_clock::FrozenClock::new();
                    let source = RecordingDockerSource::new();
                    let provider = LocalProvider::Task(source.clone());
                    let worker = HarborWorker::open_on(&provider, &clock, None).unwrap();
                    let label = worker.label.as_str().to_owned();
                    let shared = HarborWorker::open_with_context(
                        &provider,
                        &clock,
                        None,
                        EnvLabel::new("shared-suite").unwrap(),
                        "w0",
                    )
                    .unwrap();
                    let leaked_container = "a".repeat(64);
                    let leaked_network = "b".repeat(64);
                    std::fs::write(
                        state.join("containers"),
                        format!(
                            "{leaked_container} {label}\nforeign-container eval-someone-else\n\
                             shared-container shared-suite\n"
                        ),
                    )
                    .unwrap();
                    std::fs::write(
                        state.join("networks"),
                        format!("{leaked_network} {label}\n"),
                    )
                    .unwrap();

                    // A shared-suite worker leaves sweeping to its coordinator.
                    shared.close().await;
                    assert!(source.sweeps.lock().unwrap().is_empty());
                    assert!(read_state(&state, "containers").contains("shared-container"));
                    assert!(!read_state(&state, "log").contains("container ls"));

                    worker.close().await;
                    let sweeps = source.sweeps.lock().unwrap().clone();
                    let expected: Vec<SweepRecord> =
                        vec![(label.clone(), OrphanSweepBounds::WORKER, Ok(2))];
                    assert_eq!(
                        sweeps,
                        expected,
                        "exactly one executed sweep over the worker label, one container \
                         and one network removed, under the worker bounds"
                    );
                    assert_eq!(OrphanSweepBounds::WORKER.listing, Duration::from_secs(60));
                    assert_eq!(OrphanSweepBounds::WORKER.removal, Duration::from_secs(60));
                    assert_eq!(
                        *source.requested.lock().unwrap(),
                        [OrphanSweepBounds::WORKER],
                        "only the independent worker opened a sweeper"
                    );
                    assert_eq!(
                        read_state(&state, "containers"),
                        "foreign-container eval-someone-else\nshared-container shared-suite\n"
                    );
                    assert_eq!(read_state(&state, "networks"), "");
                    let log = read_state(&state, "log");
                    assert!(
                        log.contains(&format!(
                            "container ls --all --quiet --no-trunc --filter label={RUN_LABEL}={label}\n"
                        )),
                        "{log}"
                    );
                    assert!(
                        log.contains(&format!("rm --force --volumes {leaked_container}\n")),
                        "{log}"
                    );
                    assert!(
                        log.contains(&format!("network rm {leaked_network}\n")),
                        "{log}"
                    );
                    assert!(!log.contains("foreign-container"), "{log}");
                    assert!(!log.contains("shared-container"), "{log}");
                    assert!(worker.cleanup_errors().is_empty());
                    assert_eq!(worker.leaked_environments(), 0);
                })
                .await;
        }

        /// A failing sweep is reported through `cleanup_errors()` by the
        /// production close path (nothing sets the flag by hand), and a failed
        /// listing proves nothing was removed.
        #[tokio::test(flavor = "current_thread")]
        async fn a_failed_sweep_surfaces_through_cleanup_errors() {
            let (_root, path, state) = scripted_docker(true);
            if ran_in_child(
                concat!(
                    module_path!(),
                    "::",
                    stringify!(a_failed_sweep_surfaces_through_cleanup_errors)
                ),
                &[
                    ("PATH", Some(path.as_str())),
                    ("AIPERF_TEST_SHIM_STATE", state.to_str()),
                    ("AIPERF_TEST_SHIM_RUN_LABEL", Some(RUN_LABEL)),
                ],
            ) {
                return;
            }
            let state = PathBuf::from(std::env::var("AIPERF_TEST_SHIM_STATE").unwrap());
            tokio::task::LocalSet::new()
                .run_until(async {
                    let clock: Rc<dyn Clock> = crate::runs::trial::frozen_clock::FrozenClock::new();
                    let source = RecordingDockerSource::new();
                    let worker =
                        HarborWorker::open_on(&LocalProvider::Task(source.clone()), &clock, None)
                            .unwrap();
                    let label = worker.label.as_str().to_owned();
                    std::fs::write(
                        state.join("containers"),
                        format!("leaked-container {label}\n"),
                    )
                    .unwrap();
                    assert!(
                        worker.cleanup_errors().is_empty(),
                        "no uncertainty is reported before the sweep runs"
                    );

                    worker.close().await;
                    let expected: Vec<SweepRecord> = vec![(
                        label,
                        OrphanSweepBounds::WORKER,
                        Err(TaskRuntimeError::Uncertain),
                    )];
                    assert_eq!(source.sweeps.lock().unwrap().clone(), expected);
                    assert_eq!(
                        worker.cleanup_errors(),
                        ["Docker run orphan sweep failed; resource absence is unproven"]
                    );
                    assert!(
                        read_state(&state, "containers").contains("leaked-container"),
                        "a failed listing removed nothing"
                    );
                    let log = read_state(&state, "log");
                    assert!(log.contains("container ls "), "{log}");
                    assert!(!log.contains("rm "), "{log}");
                    assert_eq!(
                        worker.leaked_environments(),
                        0,
                        "sweep failure is not a fabricated environment count"
                    );
                })
                .await;
        }

        /// A valid ID followed by a malformed line refuses the complete listing
        /// before even the valid resource reaches forceful removal.
        #[tokio::test(flavor = "current_thread")]
        async fn malformed_sweep_listing_refuses_before_any_removal() {
            let (_root, path, state) = scripted_docker(false);
            if ran_in_child(
                concat!(
                    module_path!(),
                    "::",
                    stringify!(malformed_sweep_listing_refuses_before_any_removal)
                ),
                &[
                    ("PATH", Some(path.as_str())),
                    ("AIPERF_TEST_SHIM_STATE", state.to_str()),
                    ("AIPERF_TEST_SHIM_RUN_LABEL", Some(RUN_LABEL)),
                ],
            ) {
                return;
            }
            let state = PathBuf::from(std::env::var("AIPERF_TEST_SHIM_STATE").unwrap());
            tokio::task::LocalSet::new()
                .run_until(async {
                    let clock: Rc<dyn Clock> = crate::runs::trial::frozen_clock::FrozenClock::new();
                    let source = RecordingDockerSource::new();
                    let worker =
                        HarborWorker::open_on(&LocalProvider::Task(source.clone()), &clock, None)
                            .unwrap();
                    let label = worker.label.as_str().to_owned();
                    let valid = "a".repeat(64);
                    std::fs::write(
                        state.join("containers"),
                        format!("{valid} {label}\ntruncated-id {label}\n"),
                    )
                    .unwrap();

                    worker.close().await;

                    let expected: Vec<SweepRecord> = vec![(
                        label,
                        OrphanSweepBounds::WORKER,
                        Err(TaskRuntimeError::Uncertain),
                    )];
                    assert_eq!(source.sweeps.lock().unwrap().clone(), expected);
                    let containers = read_state(&state, "containers");
                    assert!(containers.contains(&valid), "{containers}");
                    assert!(containers.contains("truncated-id"), "{containers}");
                    let log = read_state(&state, "log");
                    assert!(log.contains("container ls "), "{log}");
                    assert!(!log.contains("rm --force"), "{log}");
                    assert!(!log.contains("network rm"), "{log}");
                    assert_eq!(
                        worker.cleanup_errors(),
                        ["Docker run orphan sweep failed; resource absence is unproven"]
                    );
                })
                .await;
        }
    }
}
