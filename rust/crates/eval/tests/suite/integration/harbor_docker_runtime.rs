// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Structured Docker and Compose command contracts for Harbor execution,
//! including secret redaction in exec requests.
#![allow(clippy::await_holding_lock, clippy::type_complexity)]

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Read},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use crate::execution::contracts::adapter_supervision::{
    AdapterExit, AdapterLifecycleDeadlines, AdapterProcess, AdapterSpawnTransaction,
    AdapterSpawner, AdapterSupervisionError, CancelReason, NativeGraphAdapterAuthorization,
};
use crate::execution::contracts::capture_evidence::ExternalTerminalReceipt;
use crate::execution::contracts::external_driver::{
    ExternalDriverError, ExternalDriverSession, NativeGraphExternalDriverFactory,
    PreparedExternalDriver, PreparedExternalDriverCapability,
};
use crate::execution::contracts::preflight_docker;
use crate::execution::contracts::resolved_trial::{
    EvalRunId, NativeGraphSuiteManifest, ResolvedTrial, ResourceLeaseRequest, SuiteEntrySpec,
};
use crate::execution::contracts::{
    ComposeProjectId, DockerAdapterLease, DockerAdapterProcess, DockerBuildRequest,
    DockerComposeArchiveRequest, DockerComposeBuildRequest, DockerComposeConfigRequest,
    DockerComposeCopyRequest, DockerComposeDownRequest, DockerComposeExecRequest,
    DockerComposeRuntime, DockerComposeStopRequest, DockerComposeUpRequest, DockerCopyRequest,
    DockerCreateRequest, DockerExecRequest, DockerRemoveRequest, DockerRuntime, DockerStartRequest,
    ExternalDriverDockerSpawner, ExternalDriverSpawnExecutor, HarborSandboxRecipe,
    OwnedComposeResources, SecretProvider,
};
use crate::model::core::identity::{
    AgentVariantRef, ModelIdentity, PolicyIdentity, RuntimeIdentity,
};
use crate::model::core::{TrialDefinition, TrialLimits};
use crate::model::provider::{ModelEndpointIsolationProof, ProviderCapability, ProviderProfile};
use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};
use crate::model::wire::package::{ModelSecretId, NativeGraphPackagePlan};
use crate::model::wire::plan::ComposeServiceName;
use crate::model::wire::plan::ProviderCapabilities;
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use aiperf_core::clock::SimClock;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::docker::DockerProcessSandbox;
use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};
use async_trait::async_trait;
use std::rc::Rc;

static DOCKER_RUNTIME_TEST_LOCK: Mutex<()> = Mutex::new(());

// Model the explicit image-binding and verifier-installation seams without
// bypassing each fixture's existing build/copy failures, events, or deadlines.
macro_rules! mock_image_and_verifier_seams {
    () => {
        fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
            Ok(("linux".to_owned(), "amd64".to_owned()))
        }

        fn build_image_id(
            &self,
            request: &DockerBuildRequest,
        ) -> Result<String, EvalExecutionError> {
            self.build(request)?;
            Ok(format!("sha256:{}", "a".repeat(64)))
        }

        fn inspect_local_image(
            &self,
            _: &str,
            _: Duration,
        ) -> Result<crate::execution::contracts::DockerLocalImageIdentity, EvalExecutionError> {
            Ok(crate::execution::contracts::DockerLocalImageIdentity::new(
                format!("sha256:{}", "a".repeat(64)),
                "linux".to_owned(),
                "amd64".to_owned(),
            ))
        }

        fn inspect_started_image(
            &self,
            _: &str,
            _: Duration,
        ) -> Result<String, EvalExecutionError> {
            Ok(format!("sha256:{}", "a".repeat(64)))
        }

        #[cfg(unix)]
        fn install_verifier_tests(
            &self,
            container: &str,
            source: &Path,
            deadline: Option<Duration>,
        ) -> Result<(), EvalExecutionError> {
            let request = DockerCopyRequest::new([
                "cp".to_owned(),
                source.join(".").to_string_lossy().into_owned(),
                format!("{container}:/tests"),
            ]);
            let request = match deadline {
                Some(deadline) => request.with_deadline(deadline),
                None => request,
            };
            self.copy(&request)
        }
    };
}

fn assert_fatal_cleanup_causes(error: EvalExecutionError, primary: &str, cleanup: &str) {
    let cleanup = EvalExecutionError::PostTrialCleanupUncertain {
        source: Box::new(EvalExecutionError::ProcessFailure(cleanup.to_owned())),
    };
    assert_eq!(
        error,
        EvalExecutionError::CleanupFailure {
            primary: Box::new(cleanup.clone()),
            cleanup: Box::new(EvalExecutionError::CleanupFailure {
                primary: Box::new(EvalExecutionError::ProcessFailure(primary.to_owned())),
                cleanup: Box::new(cleanup),
            }),
        }
    );
}

fn error_tree_any(error: &EvalExecutionError, predicate: fn(&EvalExecutionError) -> bool) -> bool {
    predicate(error)
        || match error {
            EvalExecutionError::CleanupFailure { primary, cleanup } => {
                error_tree_any(primary, predicate) || error_tree_any(cleanup, predicate)
            }
            EvalExecutionError::PostTrialCleanupUncertain { source } => {
                error_tree_any(source, predicate)
            }
            _ => false,
        }
}

struct LeaseFenceClient {
    events: Rc<RefCell<Vec<String>>>,
}

struct RecordingAdapterSpawnTransaction {
    process: Option<Box<dyn AdapterProcess>>,
}

#[async_trait(?Send)]
impl AdapterSpawnTransaction for RecordingAdapterSpawnTransaction {
    async fn await_process(&mut self) -> Result<Box<dyn AdapterProcess>, AdapterSupervisionError> {
        self.process
            .take()
            .ok_or(AdapterSupervisionError::AlreadyReaped)
    }

    async fn abort(&mut self, deadline: Duration) -> Result<(), AdapterSupervisionError> {
        let Some(mut process) = self.process.take() else {
            return Ok(());
        };
        process.cancel(CancelReason::HostShutdown, deadline).await?;
        process.reap(deadline).await?;
        Ok(())
    }

    fn fence(&mut self) {
        if let Some(process) = self.process.as_deref_mut() {
            process.fence();
        }
    }
}
struct RecordingExternalDriverSpawnExecutor {
    events: Rc<RefCell<Vec<String>>>,
    requests: Rc<
        RefCell<
            Vec<(
                String,
                Vec<String>,
                BTreeMap<String, String>,
                AdapterLifecycleDeadlines,
            )>,
        >,
    >,
}

impl ExternalDriverSpawnExecutor for RecordingExternalDriverSpawnExecutor {
    fn begin_spawn(
        &self,
        request: crate::execution::contracts::adapter_supervision::AuthorizedExternalDriverSpawn,
    ) -> Result<Box<dyn AdapterSpawnTransaction>, AdapterSupervisionError> {
        self.events.borrow_mut().push("adapter-spawn".to_owned());
        self.requests.borrow_mut().push((
            request.container().to_owned(),
            request.argv().to_vec(),
            request.environment().clone(),
            request.deadlines(),
        ));
        Ok(Box::new(RecordingAdapterSpawnTransaction {
            process: Some(Box::new(LeaseFenceClient {
                events: self.events.clone(),
            })),
        }))
    }
}
#[async_trait(?Send)]
impl AdapterProcess for LeaseFenceClient {
    async fn write_frame(&mut self, _: &[u8], _: Duration) -> Result<(), AdapterSupervisionError> {
        Ok(())
    }

    async fn read_stdout_frame(
        &mut self,
        _: usize,
        _: Duration,
    ) -> Result<Vec<u8>, AdapterSupervisionError> {
        Err(AdapterSupervisionError::EndOfStream)
    }

    async fn drain_stderr(&mut self, _: usize) -> Result<Vec<u8>, AdapterSupervisionError> {
        Ok(Vec::new())
    }

    async fn cancel(
        &mut self,
        _: CancelReason,
        _: Duration,
    ) -> Result<(), AdapterSupervisionError> {
        self.events.borrow_mut().push("client-cancel".to_owned());
        Ok(())
    }

    async fn reap(&mut self, _: Duration) -> Result<AdapterExit, AdapterSupervisionError> {
        self.events.borrow_mut().push("client-reap".to_owned());
        Ok(AdapterExit::Reaped)
    }

    fn fence(&mut self) {
        self.events.borrow_mut().push("client-fence".to_owned());
    }
}

/// Strict JSONL child that is sufficient to prove Docker can start a selected rollout.
/// It deliberately never receives reset or action authority in this start-only test.
struct ComposeLeaseFake {
    project: ComposeProjectId,
    container: String,
    events: Rc<RefCell<Vec<String>>>,
}

#[async_trait(?Send)]
impl DockerAdapterLease for ComposeLeaseFake {
    async fn terminate(&self, _: Duration) -> Result<(), AdapterSupervisionError> {
        self.events.borrow_mut().push(format!(
            "terminate:{}:{}",
            self.project.as_str(),
            self.container
        ));
        Ok(())
    }

    fn fence(&self) {
        self.events.borrow_mut().push(format!(
            "fence:{}:{}",
            self.project.as_str(),
            self.container
        ));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn compose_lease_fences_its_exact_remote_container_before_client_reap() {
    let project = ComposeProjectId::new("aiperf-task-lease").unwrap();
    let container = "aiperf-task-lease-main-1".to_owned();
    let events = Rc::new(RefCell::new(Vec::new()));
    let lease = Rc::new(ComposeLeaseFake {
        project: project.clone(),
        container: container.clone(),
        events: events.clone(),
    });
    let mut process = DockerAdapterProcess::new(
        Box::new(LeaseFenceClient {
            events: events.clone(),
        }),
        lease,
    );

    process.fence();
    assert_eq!(
        events.borrow().as_slice(),
        [
            "client-fence",
            &format!("fence:{}:{container}", project.as_str()),
        ]
    );

    process
        .cancel(CancelReason::HostShutdown, Duration::from_secs(1))
        .await
        .expect("fixture remote termination succeeds");
    assert_eq!(
        events.borrow().as_slice(),
        [
            "client-fence",
            &format!("fence:{}:{container}", project.as_str()),
            "client-cancel",
            &format!("terminate:{}:{container}", project.as_str()),
        ]
    );
    let exit = process
        .reap(Duration::from_secs(1))
        .await
        .expect("remote lease was terminated before client reaping");
    assert_eq!(exit, AdapterExit::Reaped);
    assert_eq!(
        events.borrow().as_slice(),
        [
            "client-fence",
            &format!("fence:{}:{container}", project.as_str()),
            "client-cancel",
            &format!("terminate:{}:{container}", project.as_str()),
            "client-reap",
        ]
    );
}

#[derive(Default)]
struct RecordingRuntime {
    build_calls: Cell<usize>,
    events: RefCell<Vec<String>>,
}

#[derive(Default)]
struct LegacyRuntime {
    events: Rc<RefCell<Vec<String>>>,
    images: RefCell<Vec<String>>,
    creates: RefCell<Vec<Vec<String>>>,
    adapter_spawner_labels: RefCell<Vec<BTreeMap<String, String>>>,
    external_driver_spawner_calls: Cell<usize>,
    native_graph_secret_provider_calls: Cell<usize>,
    native_graph_profile: Option<ProviderProfile>,
    image_workdir: Option<String>,
    adapter_spawner: Option<Rc<dyn AdapterSpawner>>,
    external_driver_spawn_executor: Option<Rc<dyn ExternalDriverSpawnExecutor>>,
}

impl DockerRuntime for LegacyRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        let capabilities = ProviderCapabilities::none()
            .with_phase_timeouts()
            .with_docker()
            .with_image_source()
            .with_separate_verifier()
            .with_public_network();
        let capabilities = if self.native_graph_profile.is_some() {
            capabilities.with_model_endpoint_isolation()
        } else {
            capabilities
        };
        if self.image_workdir.is_some() {
            capabilities.with_workdir()
        } else {
            capabilities
        }
    }

    fn native_graph_provider_profile(
        &self,
        _: &NativeGraphPackagePlan,
    ) -> Result<ProviderProfile, EvalExecutionError> {
        self.native_graph_profile
            .clone()
            .ok_or(EvalExecutionError::UnsupportedEnforcement(
                "model endpoint isolation",
            ))
    }

    fn native_graph_model_secret_environment(
        &self,
        _: &NativeGraphPackagePlan,
    ) -> Result<BTreeMap<ModelSecretId, EnvName>, EvalExecutionError> {
        self.native_graph_secret_provider_calls
            .set(self.native_graph_secret_provider_calls.get() + 1);
        if self.native_graph_profile.is_some() {
            Ok(BTreeMap::new())
        } else {
            Err(EvalExecutionError::UnsupportedEnforcement(
                "native graph model secret environment",
            ))
        }
    }

    fn adapter_spawner(
        &self,
        request: &crate::execution::contracts::DockerAdapterSpawnerRequest,
        _: &NativeGraphAdapterAuthorization,
    ) -> Result<Rc<dyn AdapterSpawner>, EvalExecutionError> {
        self.adapter_spawner_labels
            .borrow_mut()
            .push(request.project().ownership_labels());
        self.adapter_spawner
            .clone()
            .ok_or(EvalExecutionError::UnsupportedEnforcement(
                "streaming Docker adapter spawn",
            ))
    }

    fn external_driver_spawner(
        &self,
        request: &crate::execution::contracts::DockerAdapterSpawnerRequest,
    ) -> Result<ExternalDriverDockerSpawner, EvalExecutionError> {
        self.external_driver_spawner_calls
            .set(self.external_driver_spawner_calls.get() + 1);
        self.events
            .borrow_mut()
            .push("external-driver-spawner".to_owned());
        self.external_driver_spawn_executor
            .clone()
            .map(|executor| ExternalDriverDockerSpawner::new(request, executor))
            .ok_or(EvalExecutionError::UnsupportedEnforcement(
                "external Driver Docker adapter spawn",
            ))
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("build".to_owned());
        Ok(())
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.creates
            .borrow_mut()
            .push(request.public_arguments().to_vec());
        self.images.borrow_mut().push(
            request
                .public_arguments()
                .iter()
                .rev()
                .nth(2)
                .expect("container image")
                .clone(),
        );
        self.events.borrow_mut().push("create".to_owned());
        Ok(())
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("start".to_owned());
        Ok(())
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push(request.phase().to_string());
        Ok(())
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        if request
            .public_arguments()
            .last()
            .is_some_and(|destination| destination.ends_with("reward.txt"))
        {
            fs::write(request.public_arguments().last().unwrap(), "1\n")
                .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        }
        Ok(())
    }

    fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
        if source.ends_with("reward.json") {
            return Err(EvalExecutionError::ArtifactNotFound(
                "reward.json".to_owned(),
            ));
        }
        Ok(Box::new(io::Cursor::new(test_tar_archive(
            "reward.txt",
            b"1\n",
        ))))
    }

    fn container_workdir(&self, _: &str) -> Result<String, EvalExecutionError> {
        self.image_workdir
            .clone()
            .ok_or(EvalExecutionError::UnsupportedEnforcement(
                "container workdir inspection",
            ))
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("remove".to_owned());
        Ok(())
    }
}

impl DockerRuntime for RecordingRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        self.events.borrow_mut().push("preflight".to_owned());
        ProviderCapabilities::none()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.build_calls.set(self.build_calls.get() + 1);
        self.events.borrow_mut().push("build".to_owned());
        Ok(())
    }

    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("create".to_owned());
        Ok(())
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("start".to_owned());
        Ok(())
    }

    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("exec".to_owned());
        Ok(())
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("copy".to_owned());
        Ok(())
    }

    fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
        if source.ends_with("reward.json") {
            return Err(EvalExecutionError::ArtifactNotFound(
                "reward.json".to_owned(),
            ));
        }
        Ok(Box::new(io::Cursor::new(test_tar_archive(
            "reward.txt",
            b"1\n",
        ))))
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("remove".to_owned());
        Ok(())
    }
}

#[derive(Default)]
struct ComposePreflightRuntime {
    config_calls: Cell<usize>,
    config_deadline: Cell<Duration>,
    build_calls: Cell<usize>,
    up_calls: Cell<usize>,
}

impl DockerRuntime for ComposePreflightRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
            .with_phase_timeouts()
            .with_docker()
            .with_image_source()
            .with_public_network()
            .with_compose_project()
            .with_compose_config()
            .with_service_exec()
            .with_service_archive()
            .with_service_stop()
    }

    fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
        if source.ends_with("reward.json") {
            return Err(EvalExecutionError::ArtifactNotFound(
                "reward.json".to_owned(),
            ));
        }
        Ok(Box::new(io::Cursor::new(test_tar_archive(
            "reward.txt",
            b"1\n",
        ))))
    }

    fn compose_runtime(&self) -> Option<&dyn DockerComposeRuntime> {
        Some(self)
    }
    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.build_calls.set(self.build_calls.get() + 1);
        Ok(())
    }
    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
}

impl DockerComposeRuntime for ComposePreflightRuntime {
    fn compose_config(
        &self,
        request: &DockerComposeConfigRequest,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        assert!(request.interpolation_disabled());
        assert!(request.env_file_disabled());
        let deadline = request
            .deadline()
            .filter(|deadline| !deadline.is_zero())
            .expect("Compose config request must be deadline-bounded");
        self.config_deadline.set(deadline);
        self.config_calls.set(self.config_calls.get() + 1);
        Ok(b"{}".to_vec())
    }
    fn compose_build(&self, _: &DockerComposeBuildRequest) -> Result<(), EvalExecutionError> {
        self.build_calls.set(self.build_calls.get() + 1);
        Ok(())
    }
    fn compose_up(&self, _: &DockerComposeUpRequest) -> Result<(), EvalExecutionError> {
        self.up_calls.set(self.up_calls.get() + 1);
        Ok(())
    }
    fn compose_exec(&self, _: &DockerComposeExecRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn compose_exec_verifier(
        &self,
        request: &DockerComposeExecRequest,
    ) -> Result<i32, EvalExecutionError> {
        self.compose_exec(request).map(|()| 0)
    }

    fn compose_copy_archive(
        &self,
        _: &DockerComposeArchiveRequest,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        Err(EvalExecutionError::ArtifactCollection(
            "unexpected archive".to_owned(),
        ))
    }
    fn compose_copy_archive_bounded(
        &self,
        _: &DockerComposeArchiveRequest,
        _: crate::model::wire::execution_error::EvalExecutionPhase,
        _: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        Err(EvalExecutionError::ArtifactCollection(
            "unexpected bounded archive".to_owned(),
        ))
    }
    fn compose_copy_into(&self, _: &DockerComposeCopyRequest) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::ArtifactCollection(
            "unexpected Compose copy".to_owned(),
        ))
    }
    fn compose_stop_service(&self, _: &DockerComposeStopRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn compose_stop_service_bounded(
        &self,
        _: &DockerComposeStopRequest,
    ) -> Result<(), EvalExecutionError> {
        Err(EvalExecutionError::ArtifactCollection(
            "unexpected bounded stop".to_owned(),
        ))
    }
    fn compose_down(&self, _: &DockerComposeDownRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn compose_owned_resources(
        &self,
        _: &ComposeProjectId,
        _: EvalExecutionPhase,
        _: Duration,
    ) -> Result<OwnedComposeResources, EvalExecutionError> {
        Ok(OwnedComposeResources::default())
    }
    fn compose_owned_image_tags(
        &self,
        _: &ComposeProjectId,
        _: &str,
        _: Duration,
    ) -> Result<Vec<String>, EvalExecutionError> {
        Err(EvalExecutionError::ArtifactCollection(
            "unexpected Compose image inventory before lifecycle".to_owned(),
        ))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ComposeSessionFailure {
    Healthcheck,
    Hook,
    Archive,
    ArchiveTimeout,
    Stop,
    VerifierTimeout,
    VerifierCreateTimeoutLate,
    VerifierCreateFailure,
}

struct ComposeSessionRecordingRuntime {
    events: RefCell<Vec<String>>,
    creates: RefCell<Vec<RecordedCreate>>,
    artifact_transfer_sources: RefCell<Vec<String>>,
    generated_main: RefCell<Option<serde_json::Value>>,
    phase_calls: RefCell<Vec<(String, Option<String>, Option<String>, Vec<String>)>>,
    docker_phase_calls: RefCell<Vec<(String, Option<String>, Option<String>, Vec<String>)>>,
    failure: Option<ComposeSessionFailure>,
    agent_calls: Cell<usize>,
    removal_deadlines: RefCell<Vec<Option<Duration>>>,
    compose_down_deadlines: RefCell<Vec<Option<Duration>>>,
    advance_verifier_create_to: Option<(Rc<SimClock>, i64)>,
    advance_verifier_workdir_to: Option<(Rc<SimClock>, i64)>,
    late_verifier_present: Cell<bool>,
    late_verifier_remove_calls: Cell<usize>,
    late_verifier_create_resolved: Cell<bool>,
    late_verifier_create_clock: Option<Rc<SimClock>>,
    create_timeout_compensation_calls: Cell<usize>,
    missing_main_workdir: Option<String>,
    main_workdir_created: Cell<bool>,
}

impl ComposeSessionRecordingRuntime {
    fn new(failure: Option<ComposeSessionFailure>) -> Self {
        Self {
            events: RefCell::new(Vec::new()),
            creates: RefCell::new(Vec::new()),
            artifact_transfer_sources: RefCell::new(Vec::new()),
            generated_main: RefCell::new(None),
            phase_calls: RefCell::new(Vec::new()),
            docker_phase_calls: RefCell::new(Vec::new()),
            failure,
            agent_calls: Cell::new(0),
            removal_deadlines: RefCell::new(Vec::new()),
            compose_down_deadlines: RefCell::new(Vec::new()),
            advance_verifier_create_to: None,
            advance_verifier_workdir_to: None,
            late_verifier_present: Cell::new(false),
            late_verifier_remove_calls: Cell::new(0),
            late_verifier_create_resolved: Cell::new(false),
            late_verifier_create_clock: None,
            create_timeout_compensation_calls: Cell::new(0),
            missing_main_workdir: None,
            main_workdir_created: Cell::new(false),
        }
    }

    fn advance_after_verifier_create(mut self, clock: Rc<SimClock>, time_ns: i64) -> Self {
        self.advance_verifier_create_to = Some((clock, time_ns));
        self
    }

    fn advance_after_verifier_workdir(mut self, clock: Rc<SimClock>, time_ns: i64) -> Self {
        self.advance_verifier_workdir_to = Some((clock, time_ns));
        self
    }

    fn complete_late_verifier_create_after_absent(mut self, clock: Rc<SimClock>) -> Self {
        self.late_verifier_create_clock = Some(clock);
        self
    }
}

impl DockerRuntime for ComposeSessionRecordingRuntime {
    mock_image_and_verifier_seams!();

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
        // This lifecycle fixture has no synthetic sidecar image incarnations.
        Ok(Vec::new())
    }

    fn image_archive_daemon_api_version(&self, _: Duration) -> Result<String, EvalExecutionError> {
        Ok("1.48".to_owned())
    }

    fn lookup_local_image(
        &self,
        reference: &str,
        deadline: Duration,
    ) -> Result<Option<crate::execution::contracts::DockerLocalImageIdentity>, EvalExecutionError>
    {
        self.inspect_local_image(reference, deadline).map(Some)
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
            .with_docker()
            .with_image_source()
            .with_public_network()
            .with_users()
            .with_workdir()
            .with_healthchecks()
            .with_phase_timeouts()
            .with_separate_verifier()
            .with_compose_project()
            .with_compose_config()
            .with_service_exec()
            .with_service_archive()
            .with_service_stop()
    }

    fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
        if source.ends_with("reward.json") {
            return Err(EvalExecutionError::ArtifactNotFound(
                "reward.json".to_owned(),
            ));
        }
        Ok(Box::new(io::Cursor::new(test_tar_archive(
            "reward.txt",
            b"1\n",
        ))))
    }

    fn compose_runtime(&self) -> Option<&dyn DockerComposeRuntime> {
        Some(self)
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("docker-build".to_owned());
        Ok(())
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        let arguments = request.public_arguments();
        let container = argument_after(arguments, "--name").to_owned();
        if container.contains("-verifier-")
            && self.failure == Some(ComposeSessionFailure::VerifierCreateTimeoutLate)
        {
            self.events
                .borrow_mut()
                .push(format!("create-timeout:{container}"));
            return Err(EvalExecutionError::Timeout {
                phase: crate::model::wire::execution_error::EvalExecutionPhase::Verifier,
                timeout: request.deadline().unwrap_or(Duration::from_secs(1)),
            });
        }
        if container.contains("-verifier-")
            && self.failure == Some(ComposeSessionFailure::VerifierCreateFailure)
        {
            return Err(EvalExecutionError::ProcessFailure(
                "deterministic verifier create failure".to_owned(),
            ));
        }
        if container.contains("-verifier-")
            && let Some((clock, time_ns)) = &self.advance_verifier_create_to
        {
            clock.advance_to(*time_ns);
        }
        let workspace = workspace_bind_source(arguments);
        self.events.borrow_mut().push(format!("create:{container}"));
        self.creates.borrow_mut().push(RecordedCreate {
            container,
            workspace,
            arguments: arguments.to_vec(),
        });
        Ok(())
    }

    fn compensate_create_timeout(
        &self,
        request: &DockerCreateRequest,
        cleanup_deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        self.create_timeout_compensation_calls
            .set(self.create_timeout_compensation_calls.get() + 1);
        assert_eq!(cleanup_deadline, Duration::from_secs(10));
        assert!(matches!(
            request.creation_phase(),
            Some(crate::model::wire::execution_error::EvalExecutionPhase::Verifier)
        ));
        let target = request
            .creation_target()
            .expect("bounded verifier create target");
        let removal = DockerRemoveRequest::new(["rm", "--force", "--volumes", target]);
        self.remove(&removal)?;
        self.remove(&removal)
    }

    fn start(&self, request: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events
            .borrow_mut()
            .push(format!("start:{}", request.container()));
        Ok(())
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        self.docker_phase_calls.borrow_mut().push((
            request.phase().to_string(),
            request.user().map(ToOwned::to_owned),
            request.workdir().map(ToOwned::to_owned),
            request.public_arguments().to_vec(),
        ));
        if request.phase() == crate::model::wire::execution_error::EvalExecutionPhase::Healthcheck
            && self.failure == Some(ComposeSessionFailure::Healthcheck)
            && request.public_arguments() == ["ready".to_owned()]
        {
            return Err(EvalExecutionError::ProcessFailure(
                "healthcheck failed".to_owned(),
            ));
        }
        if request.phase() == crate::model::wire::execution_error::EvalExecutionPhase::Verifier
            && self.failure == Some(ComposeSessionFailure::VerifierTimeout)
        {
            self.events.borrow_mut().push("verifier-timeout".to_owned());
            return Err(EvalExecutionError::Timeout {
                phase: crate::model::wire::execution_error::EvalExecutionPhase::Verifier,
                timeout: request.deadline().unwrap_or(Duration::from_secs(1)),
            });
        }
        self.events
            .borrow_mut()
            .push(format!("docker-exec:{}", request.phase()));
        Ok(())
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        let source = &request.public_arguments()[1];
        let destination = &request.public_arguments()[2];
        if source.ends_with("/reward.json") {
            return Err(EvalExecutionError::ProcessFailure(
                "reward json absent".to_owned(),
            ));
        }
        if source.ends_with("/reward.txt") {
            fs::write(destination, "1\n")
                .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
            return Ok(());
        }
        if !source.contains(':') && destination.contains(':') && !destination.ends_with(":/tests") {
            self.artifact_transfer_sources
                .borrow_mut()
                .push(source.to_owned());
        }
        self.events.borrow_mut().push("docker-copy".to_owned());
        Ok(())
    }

    fn container_workdir(&self, container: &str) -> Result<String, EvalExecutionError> {
        if container.contains("-verifier-")
            && let Some((clock, time_ns)) = &self.advance_verifier_workdir_to
        {
            clock.advance_to(*time_ns);
        }
        Ok("/work".to_owned())
    }

    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.removal_deadlines.borrow_mut().push(request.deadline());
        self.events.borrow_mut().push(format!(
            "remove:{}",
            request.public_arguments().last().unwrap_or(&String::new())
        ));
        if self.failure == Some(ComposeSessionFailure::VerifierTimeout)
            && request
                .public_arguments()
                .last()
                .is_some_and(|container| container.contains("-verifier-"))
        {
            return Err(EvalExecutionError::ProcessFailure(
                "verifier removal failed".to_owned(),
            ));
        }
        if self.failure == Some(ComposeSessionFailure::VerifierCreateTimeoutLate)
            && request
                .public_arguments()
                .last()
                .is_some_and(|container| container.contains("-verifier-"))
        {
            self.late_verifier_remove_calls
                .set(self.late_verifier_remove_calls.get() + 1);
            if self.late_verifier_create_resolved.get() {
                return Ok(());
            }
            if !self.late_verifier_present.replace(true) {
                if let Some(clock) = &self.late_verifier_create_clock {
                    clock.advance_to(clock.now_ns() + 1);
                }
                self.events.borrow_mut().push("remove-absent".to_owned());
                return Ok(());
            }
            self.late_verifier_present.set(false);
            self.late_verifier_create_resolved.set(true);
            self.events.borrow_mut().push("remove-late".to_owned());
        }
        Ok(())
    }
}

impl DockerComposeRuntime for ComposeSessionRecordingRuntime {
    fn compose_config(
        &self,
        request: &DockerComposeConfigRequest,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        self.events.borrow_mut().push("compose-config".to_owned());
        assert!(request.interpolation_disabled());
        assert!(request.env_file_disabled());
        let mut generated =
            serde_yaml::from_slice::<serde_yaml::Value>(request.generated_definition())
                .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        let generated_json = serde_json::to_value(&generated)
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        *self.generated_main.borrow_mut() = generated_json
            .get("services")
            .and_then(serde_json::Value::as_object)
            .and_then(|services| services.get("main"))
            .cloned();
        let overlay = fs::read(request.overlay_definition())
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        let overlay = serde_yaml::from_slice::<serde_yaml::Value>(&overlay)
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        merge_compose_yaml(&mut generated, overlay);
        let mut canonical = serde_json::to_value(generated)
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        let services = canonical
            .get_mut("services")
            .and_then(serde_json::Value::as_object_mut)
            .ok_or(EvalExecutionError::Materialization(
                "generated Compose services are missing".to_owned(),
            ))?;
        for service in services.values_mut() {
            let service = service
                .as_object_mut()
                .ok_or(EvalExecutionError::Materialization(
                    "canonical Compose service is not an object".to_owned(),
                ))?;
            let networks = service
                .get("networks")
                .and_then(serde_json::Value::as_array)
                .map(|networks| {
                    networks
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(|name| (name.to_owned(), serde_json::Value::Null))
                        .collect()
                })
                .unwrap_or_else(|| {
                    serde_json::Map::from_iter([(String::from("default"), serde_json::Value::Null)])
                });
            service.insert("networks".to_owned(), serde_json::Value::Object(networks));
        }
        serde_json::to_vec(&canonical)
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))
    }

    fn compose_build(&self, _: &DockerComposeBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("compose-build".to_owned());
        Ok(())
    }

    fn compose_up(&self, _: &DockerComposeUpRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("compose-up".to_owned());
        Ok(())
    }

    fn compose_exec(&self, request: &DockerComposeExecRequest) -> Result<(), EvalExecutionError> {
        if let Some(target) = &self.missing_main_workdir {
            if request.workdir() == Some(target.as_str()) && !self.main_workdir_created.get() {
                return Err(EvalExecutionError::ProcessFailure(
                    "fixture cwd absent".into(),
                ));
            }
            let args = request.public_arguments();
            if args
                .get(2)
                .is_some_and(|program| program.starts_with("mkdir -p -- \"$1\""))
            {
                assert_eq!(request.service().as_str(), "main");
                assert_eq!(request.user(), Some("root"));
                assert_eq!(request.workdir(), Some("/"));
                assert_eq!(
                    request.phase(),
                    crate::model::wire::execution_error::EvalExecutionPhase::Agent
                );
                assert_eq!(request.deadline(), Some(Duration::from_secs(2)));
                assert!(request.public_environment().is_empty());
                assert!(request.secret_names().is_empty());
                assert_eq!(&args[4..], [target.as_str(), "bench"]);
                self.main_workdir_created.set(true);
            } else if args == ["agent"] {
                assert!(self.main_workdir_created.get());
                assert_eq!(request.user(), Some("bench"));
                assert_eq!(request.workdir(), Some(target.as_str()));
            }
        }
        self.phase_calls.borrow_mut().push((
            request.phase().to_string(),
            request.user().map(ToOwned::to_owned),
            request.workdir().map(ToOwned::to_owned),
            request.public_arguments().to_vec(),
        ));
        if request.phase() == crate::model::wire::execution_error::EvalExecutionPhase::Healthcheck
            && self.failure == Some(ComposeSessionFailure::Healthcheck)
            && request.public_arguments() == ["ready".to_owned()]
        {
            return Err(EvalExecutionError::ProcessFailure(
                "healthcheck failed".to_owned(),
            ));
        }
        match request.phase() {
            crate::model::wire::execution_error::EvalExecutionPhase::Agent => {
                let call = self.agent_calls.get() + 1;
                self.agent_calls.set(call);
                self.events.borrow_mut().push(format!("agent:{call}"));
            }
            crate::model::wire::execution_error::EvalExecutionPhase::CollectionHook => {
                self.events
                    .borrow_mut()
                    .push(format!("hook:{}", request.service().as_str()));
                if self.failure == Some(ComposeSessionFailure::Hook) {
                    return Err(EvalExecutionError::ProcessFailure("hook failed".to_owned()));
                }
            }
            crate::model::wire::execution_error::EvalExecutionPhase::Verifier => {
                self.events.borrow_mut().push("shared-verifier".to_owned());
            }
            phase => self
                .events
                .borrow_mut()
                .push(format!("compose-exec:{phase}")),
        }
        Ok(())
    }

    fn compose_exec_verifier(
        &self,
        request: &DockerComposeExecRequest,
    ) -> Result<i32, EvalExecutionError> {
        self.compose_exec(request).map(|()| 0)
    }

    fn compose_copy_archive(
        &self,
        request: &DockerComposeArchiveRequest,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        self.compose_copy_archive_bounded(
            request,
            crate::model::wire::execution_error::EvalExecutionPhase::CollectionHook,
            Duration::from_secs(1),
        )
    }

    fn compose_copy_archive_bounded(
        &self,
        request: &DockerComposeArchiveRequest,
        _: crate::model::wire::execution_error::EvalExecutionPhase,
        _: Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        self.events
            .borrow_mut()
            .push(format!("archive:{}", request.service().as_str()));
        if self.failure == Some(ComposeSessionFailure::Archive) {
            return Err(EvalExecutionError::ProcessFailure(
                "archive failed".to_owned(),
            ));
        }
        if self.failure == Some(ComposeSessionFailure::ArchiveTimeout) {
            return Err(EvalExecutionError::Timeout {
                phase: crate::model::wire::execution_error::EvalExecutionPhase::CollectionHook,
                timeout: Duration::from_secs(1),
            });
        }
        if request.source() == "/logs/verifier/reward.json" {
            return Err(EvalExecutionError::ArtifactNotFound(
                request.source().to_owned(),
            ));
        }
        if request.source() == "/logs/verifier/reward.txt" {
            return Ok(Box::new(io::Cursor::new(test_tar_archive(
                "reward.txt",
                b"1\n",
            ))));
        }
        let path = if request.source().starts_with("/work/") {
            "result.txt"
        } else {
            "result.txt/payload"
        };
        Ok(Box::new(io::Cursor::new(test_tar_archive(
            path,
            b"compose snapshot",
        ))))
    }

    fn compose_copy_into(&self, _: &DockerComposeCopyRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("compose-copy".to_owned());
        Ok(())
    }

    fn compose_stop_service(
        &self,
        request: &DockerComposeStopRequest,
    ) -> Result<(), EvalExecutionError> {
        self.compose_stop_service_bounded(request)
    }

    fn compose_stop_service_bounded(
        &self,
        request: &DockerComposeStopRequest,
    ) -> Result<(), EvalExecutionError> {
        self.events
            .borrow_mut()
            .push(format!("stop:{}", request.service().as_str()));
        if self.failure == Some(ComposeSessionFailure::Stop) {
            return Err(EvalExecutionError::ProcessFailure("stop failed".to_owned()));
        }
        Ok(())
    }

    fn compose_down(&self, request: &DockerComposeDownRequest) -> Result<(), EvalExecutionError> {
        self.compose_down_deadlines
            .borrow_mut()
            .push(request.deadline());
        self.events.borrow_mut().push("compose-down".to_owned());
        Ok(())
    }

    fn compose_owned_resources(
        &self,
        _: &ComposeProjectId,
        _: EvalExecutionPhase,
        _: Duration,
    ) -> Result<OwnedComposeResources, EvalExecutionError> {
        Ok(OwnedComposeResources::default())
    }
    fn compose_owned_image_tags(
        &self,
        project: &ComposeProjectId,
        trial_label: &str,
        deadline: Duration,
    ) -> Result<Vec<String>, EvalExecutionError> {
        assert!(
            !deadline.is_zero(),
            "image inventory must be deadline-bounded"
        );
        assert!(
            trial_label.starts_with("aiperf-eval:"),
            "image inventory must target the generated trial"
        );
        self.events.borrow_mut().push(format!(
            "image-inventory:{}:{trial_label}",
            project.as_str()
        ));
        Ok(Vec::new())
    }
}

fn merge_compose_yaml(base: &mut serde_yaml::Value, overlay: serde_yaml::Value) {
    let (Some(base), Some(overlay)) = (base.as_mapping_mut(), overlay.as_mapping()) else {
        return;
    };
    for (key, value) in overlay {
        match (base.get_mut(key), value) {
            (Some(base_value), serde_yaml::Value::Mapping(overlay_mapping)) => {
                merge_compose_yaml(
                    base_value,
                    serde_yaml::Value::Mapping(overlay_mapping.clone()),
                );
            }
            _ => {
                base.insert(key.clone(), value.clone());
            }
        }
    }
}

#[test]
fn compose_verifier_prepares_executable_as_root_then_launches_as_authored_user() {
    for mode in ["shared", "separate"] {
        let temporary = tempfile::tempdir().unwrap();
        let task_root = standard_task_root(
            &temporary,
            &format!(
                "[environment]\nworkdir = \"/work\"\nnetwork = \"public\"\n[agent]\ntimeout_sec = 10\n[verifier]\nenvironment_mode = \"{mode}\"\nuser = \"bench\"\ntimeout_sec = 10\n"
            ),
        );
        fs::write(
            task_root.join("environment/docker-compose.yaml"),
            "services:\n  api:\n    image: api:fixture\n",
        )
        .unwrap();
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
            .unwrap();
        let runtime = ComposeSessionRecordingRuntime::new(None);
        let result = DockerProcessSandbox::new()
            .execute_with_runtime(
                &runtime,
                &compose_recipe(),
                &imported.package,
                imported.package.execution_plan(),
                &["agent".to_owned()],
                &FixedSecret,
            )
            .unwrap();
        assert_eq!(result.reward.metrics["reward"], 1.0);
        let calls = if mode == "shared" {
            runtime.phase_calls.borrow()
        } else {
            runtime.docker_phase_calls.borrow()
        };
        let permissions = calls
            .iter()
            .position(|(phase, user, _, command)| {
                phase == "verifier"
                    && user.as_deref() == Some("root")
                    && command == &["chmod", "+x", "/tests/test.sh"].map(str::to_owned)
            })
            .expect("root executable preparation");
        let launch = calls
            .iter()
            .position(|(phase, user, workdir, command)| {
                phase == "verifier"
                    && user.as_deref() == Some("bench")
                    && workdir.as_deref() == Some("/work")
                    && command.len() == 4
                    && command[0] == "/bin/sh"
                    && command[1] == "-c"
                    && command[2].contains("exec bash -c")
                    && command[3] == "/tests/test.sh"
            })
            .expect("authored-user bash-gated verifier launch");
        assert!(permissions < launch);
        assert!(
            runtime
                .phase_calls
                .borrow()
                .iter()
                .any(|(phase, _, _, command)| {
                    phase == "agent" && command == &["agent".to_owned()]
                })
        );
    }
}

#[test]
fn compose_multi_step_session_keeps_one_project_and_fresh_verifiers() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_multi_step_task_root(&temporary, false);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = ComposeSessionRecordingRuntime::new(None);

    let result = DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect("Compose multi-step execution");

    assert_eq!(result.steps.len(), 2);
    assert_eq!(runtime.agent_calls.get(), 2);
    let events = runtime.events.borrow();
    assert_eq!(
        events
            .iter()
            .filter(|event| *event == "compose-build")
            .count(),
        1
    );
    assert_eq!(
        events.iter().filter(|event| *event == "compose-up").count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| *event == "compose-down")
            .count(),
        1
    );
    let first_verifier = events
        .iter()
        .position(|event| event.starts_with("create:") && event.contains("verifier-one"))
        .expect("first verifier create");
    let second_agent = events
        .iter()
        .position(|event| event == "agent:2")
        .expect("second agent");
    let project_down = events
        .iter()
        .position(|event| event == "compose-down")
        .expect("project teardown");
    assert!(first_verifier < second_agent);
    assert!(
        second_agent < project_down,
        "the project remains live for the next step"
    );
    let image_inventory = events
        .iter()
        .position(|event| event.starts_with("image-inventory:"))
        .expect("trial image inventory");
    let main_image_removal = events
        .iter()
        .position(|event| event.starts_with("remove:aiperf-eval:"))
        .expect("trial main image removal");
    let main_image = events[main_image_removal]
        .strip_prefix("remove:")
        .expect("image removal event");
    assert!(project_down < image_inventory && image_inventory < main_image_removal);
    assert!(events[image_inventory].ends_with(&format!(":{main_image}")));
    assert!(!events.iter().any(|event| event == "remove:api:fixture"));
    let snapshots = runtime.artifact_transfer_sources.borrow();
    assert_eq!(snapshots.len(), 2);
    assert_ne!(snapshots[0], snapshots[1]);
}

#[test]
fn compose_terminal_sidecar_evidence_tears_down_before_separate_verifier() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_terminal_evidence_task_root(&temporary, false, false);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = ComposeSessionRecordingRuntime::new(None);

    DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect("terminal Compose evidence execution");

    let events = runtime.events.borrow();
    let down = events
        .iter()
        .position(|event| event == "compose-down")
        .expect("sidecar project teardown");
    let verifier = events
        .iter()
        .position(|event| event.starts_with("create:") && event.contains("verifier-"))
        .expect("separate verifier create");
    assert!(
        down < verifier,
        "sidecar evidence must be terminal before verifier creation"
    );
}

#[test]
fn compose_terminal_sidecar_teardown_uses_the_separate_verifier_deadline() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_terminal_evidence_task_root(&temporary, false, true);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = ComposeSessionRecordingRuntime::new(None);

    DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect("terminal Compose evidence execution");

    let deadlines = runtime.compose_down_deadlines.borrow();
    assert!(
        deadlines
            .first()
            .and_then(|deadline| *deadline)
            .is_some_and(|deadline| deadline <= Duration::from_secs(1)),
        "sidecar teardown must consume the verifier deadline: {deadlines:?}"
    );
}

#[test]
fn compose_recipe_workdir_override_prepares_nonroot_agent_after_readiness_without_mutating_plan() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(
        &temporary,
        r#"[environment]
workdir = "/task"

[environment.healthcheck]
command = ["ready"]

[agent]
user = "bench"

[verifier]
user = "bench"
environment_mode = "separate"
"#,
    );
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: api:fixture\n",
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = ComposeSessionRecordingRuntime::new(None);
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/override".to_owned()),
    )
    .unwrap();

    DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect("Compose execution with runtime workdir override");

    assert_eq!(
        imported.package.execution_plan().environment().workdir(),
        Some("/task"),
        "runtime overrides must not mutate normalized package identity"
    );
    let generated = runtime
        .generated_main
        .borrow()
        .clone()
        .expect("generated main definition");
    assert_eq!(
        generated
            .get("working_dir")
            .and_then(serde_json::Value::as_str),
        Some("/override")
    );
    assert_eq!(
        generated
            .get("volumes")
            .and_then(serde_json::Value::as_array)
            .and_then(|mounts| mounts.first())
            .and_then(serde_json::Value::as_object)
            .and_then(|mount| mount.get("target"))
            .and_then(serde_json::Value::as_str),
        Some("/override")
    );
    let calls = runtime.phase_calls.borrow();
    assert!(calls.iter().any(|(phase, user, workdir, command)| {
        phase == "healthcheck"
            && user.is_none()
            && workdir.as_deref() == Some("/override")
            && command.as_slice() == ["ready".to_owned()]
    }));
    assert!(calls.iter().any(|(phase, user, workdir, command)| {
        phase == "agent"
            && user.as_deref() == Some("root")
            && workdir.as_deref() == Some("/")
            && command
                .first()
                .is_some_and(|argument| argument == "/bin/sh")
    }));
    assert!(calls.iter().any(|(phase, user, workdir, command)| {
        phase == "agent"
            && user.as_deref() == Some("bench")
            && workdir.as_deref() == Some("/override")
            && command.as_slice() == ["agent".to_owned()]
    }));
    let preparation = calls
        .iter()
        .position(|(phase, user, workdir, command)| {
            phase == "agent"
                && user.as_deref() == Some("root")
                && workdir.as_deref() == Some("/")
                && command
                    .first()
                    .is_some_and(|argument| argument == "/bin/sh")
        })
        .expect("root workdir preparation");
    let healthcheck = calls
        .iter()
        .position(|(phase, user, workdir, command)| {
            phase == "healthcheck"
                && user.is_none()
                && workdir.as_deref() == Some("/override")
                && command.as_slice() == ["ready".to_owned()]
        })
        .expect("healthcheck execution");
    let agent = calls
        .iter()
        .position(|(phase, user, workdir, command)| {
            phase == "agent"
                && user.as_deref() == Some("bench")
                && workdir.as_deref() == Some("/override")
                && command.as_slice() == ["agent".to_owned()]
        })
        .expect("agent execution");
    assert!(
        healthcheck < preparation && preparation < agent,
        "baseline readiness must precede non-root Agent preparation and execution"
    );
    let docker_calls = runtime.docker_phase_calls.borrow();
    let verifier_preparation = docker_calls
        .iter()
        .enumerate()
        .find_map(|(index, (phase, user, workdir, command))| {
            (phase == "verifier"
                && user.as_deref() == Some("root")
                && workdir.as_deref() == Some("/")
                && command
                    .first()
                    .is_some_and(|argument| argument == "/bin/sh"))
            .then_some(index)
        })
        .expect("separate verifier root workdir preparation");
    let verifier_healthcheck = docker_calls
        .iter()
        .position(|(phase, user, workdir, command)| {
            phase == "healthcheck"
                && user.is_none()
                && workdir.as_deref() == Some("/override")
                && command.as_slice() == ["ready".to_owned()]
        })
        .expect("separate verifier inherited healthcheck");
    assert!(
        verifier_preparation < verifier_healthcheck,
        "a separate Compose verifier must prepare its non-root workdir before its inherited healthcheck"
    );
}

#[test]
fn compose_workdir_preparation_passes_metacharacters_as_literal_operands() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(
        &temporary,
        r#"[agent]
user = "bench"
timeout_sec = 2

[verifier]
environment_mode = "separate"
"#,
    );
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: api:fixture\n",
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let mut runtime = ComposeSessionRecordingRuntime::new(None);
    let workdir = "/workspace; touch /escape";
    runtime.missing_main_workdir = Some(workdir.to_owned());
    let impossible = DockerComposeExecRequest::new(
        ComposeProjectId::new("fixture").unwrap(),
        ComposeServiceName::main(),
        vec![
            "/bin/sh",
            "-ec",
            "mkdir -p -- \"$1\"",
            "--",
            workdir,
            "bench",
        ],
        Default::default(),
        Default::default(),
    )
    .with_phase(
        crate::model::wire::execution_error::EvalExecutionPhase::Agent,
        Some("root"),
        Some(workdir),
        Some(Duration::from_secs(2)),
    );
    assert!(matches!(
        runtime.compose_exec(&impossible),
        Err(EvalExecutionError::ProcessFailure(_))
    ));
    assert!(!runtime.main_workdir_created.get());
    assert!(runtime.phase_calls.borrow().is_empty());
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some(workdir.to_owned()),
    )
    .unwrap();

    DockerProcessSandbox::with_clock(Rc::new(SimClock::new()))
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect("Compose execution with a literal metacharacter workdir");

    assert!(runtime.main_workdir_created.get());
    assert!(
        runtime
            .events
            .borrow()
            .iter()
            .any(|event| event == "compose-down")
    );
    let calls = runtime.phase_calls.borrow();
    let preparations = calls
        .iter()
        .filter(|(phase, user, workdir, _)| {
            phase == "agent" && user.as_deref() == Some("root") && workdir.as_deref() == Some("/")
        })
        .map(|(_, _, _, command)| command.clone())
        .collect::<Vec<_>>();
    assert_eq!(
        preparations,
        vec![vec![
            "/bin/sh".to_owned(),
            "-ec".to_owned(),
            "mkdir -p -- \"$1\"\nchown -- \"$2\" \"$1\"\nexec su -s /bin/sh -c 'test -w \"$0\"' -- \"$2\" \"$1\""
                .to_owned(),
            "--".to_owned(),
            workdir.to_owned(),
            "bench".to_owned(),
        ]],
        "the workdir must remain an argv operand rather than root shell source"
    );
}

#[test]
fn compose_healthcheck_failure_prevents_nonroot_agent_preparation_and_execution() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(
        &temporary,
        r#"[environment]
workdir = "/task"

[environment.healthcheck]
command = ["ready"]
retries = 1

[agent]
user = "bench"
"#,
    );
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: api:fixture\n",
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = ComposeSessionRecordingRuntime::new(Some(ComposeSessionFailure::Healthcheck));

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("unhealthy Compose project must not run the agent");

    assert!(matches!(error, EvalExecutionError::Unhealthy(_)));
    let calls = runtime.phase_calls.borrow();
    assert!(!calls.iter().any(|(phase, _, _, _)| phase == "agent"));
    assert!(calls.iter().any(|(phase, user, workdir, command)| {
        phase == "healthcheck"
            && user.is_none()
            && workdir.as_deref() == Some("/work")
            && command.as_slice() == ["ready".to_owned()]
    }));
    assert!(!calls.iter().any(|(phase, _, _, command)| {
        phase == "agent" && command.as_slice() == ["agent".to_owned()]
    }));
    assert!(
        runtime
            .events
            .borrow()
            .iter()
            .any(|event| event == "compose-down")
    );
}

#[test]
fn compose_separate_verifier_healthcheck_failure_prevents_verifier_command_and_cleans_up() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(
        &temporary,
        r#"[environment]
workdir = "/task"

[agent]
user = "bench"

[verifier]
user = "bench"
environment_mode = "separate"

[verifier.environment]
workdir = "/task"

[verifier.environment.healthcheck]
command = ["ready"]
retries = 1
"#,
    );
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: api:fixture\n",
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    assert!(
        imported
            .package
            .execution_plan()
            .verifier()
            .environment()
            .healthcheck()
            .is_some(),
        "test task must give the separate verifier its own healthcheck"
    );
    let runtime = ComposeSessionRecordingRuntime::new(Some(ComposeSessionFailure::Healthcheck));

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("unhealthy separate Compose verifier must stop before its command");

    assert!(matches!(error, EvalExecutionError::Unhealthy(_)));
    let docker_calls = runtime.docker_phase_calls.borrow();
    assert!(docker_calls.iter().any(|(phase, user, workdir, command)| {
        phase == "verifier"
            && user.as_deref() == Some("root")
            && workdir.as_deref() == Some("/")
            && command
                .first()
                .is_some_and(|argument| argument == "/bin/sh")
    }));
    assert!(docker_calls.iter().any(|(phase, user, workdir, command)| {
        phase == "healthcheck"
            && user.is_none()
            && workdir.as_deref() == Some("/work")
            && command.as_slice() == ["ready".to_owned()]
    }));
    assert!(!docker_calls.iter().any(|(phase, _, _, command)| {
        phase == "verifier"
            && command
                .first()
                .is_some_and(|argument| argument == "/bin/sh")
            && command
                .last()
                .is_some_and(|argument| argument == "/tests/test.sh")
    }));
    let events = runtime.events.borrow();
    assert!(events.iter().any(|event| event.contains("verifier-")));
    assert!(events.iter().any(|event| event == "compose-down"));
}

#[test]
fn compose_evidence_failures_never_create_a_verifier_and_always_teardown() {
    for (failure, expected) in [
        (ComposeSessionFailure::Hook, "hook:api"),
        (ComposeSessionFailure::Archive, "archive:api"),
        (ComposeSessionFailure::Stop, "stop:main"),
    ] {
        let temporary = tempfile::tempdir().unwrap();
        let task_root = compose_terminal_evidence_task_root(&temporary, true, false);
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
            .unwrap();
        let runtime = ComposeSessionRecordingRuntime::new(Some(failure));

        let error = DockerProcessSandbox::new()
            .execute_with_runtime(
                &runtime,
                &compose_recipe(),
                &imported.package,
                imported.package.execution_plan(),
                &["agent".to_owned()],
                &FixedSecret,
            )
            .expect_err("collection failure must stop before verifier provisioning");

        assert!(matches!(
            error,
            EvalExecutionError::CollectionHook { .. } | EvalExecutionError::ArtifactCollection(_)
        ));
        let events = runtime.events.borrow();
        assert!(events.iter().any(|event| event == expected));
        assert!(events.iter().any(|event| event == "compose-down"));
        assert!(events.iter().all(|event| !event.starts_with("create:")));
    }
}

#[test]
fn compose_archive_process_failure_is_an_artifact_collection_error_with_context() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_terminal_evidence_task_root(&temporary, false, false);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = ComposeSessionRecordingRuntime::new(Some(ComposeSessionFailure::Archive));

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("a missing Compose archive must prevent verifier provisioning");

    assert!(matches!(
        error,
        EvalExecutionError::ArtifactCollection(ref reason)
            if reason.contains("api")
                && reason.contains("/var/lib/api/result.txt")
                && reason.contains("archive failed")
    ));
    let events = runtime.events.borrow();
    assert!(events.iter().any(|event| event == "archive:api"));
    assert!(events.iter().any(|event| event == "compose-down"));
    assert!(events.iter().all(|event| !event.starts_with("create:")));
}

#[test]
fn compose_archive_timeout_keeps_the_collection_hook_phase() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_terminal_evidence_task_root(&temporary, false, false);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = ComposeSessionRecordingRuntime::new(Some(ComposeSessionFailure::ArchiveTimeout));

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("a Compose archive timeout must prevent verifier provisioning");

    assert!(matches!(
        error,
        EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::CollectionHook,
            timeout,
        } if timeout == Duration::from_secs(1)
    ));
}

#[test]
fn compose_verifier_timeout_removes_verifier_before_project_teardown() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_main_evidence_timeout_task_root(&temporary);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = ComposeSessionRecordingRuntime::new(Some(ComposeSessionFailure::VerifierTimeout));

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("verifier timeout");

    assert!(matches!(&error, EvalExecutionError::CleanupFailure { .. }));
    assert!(error.classified_trial_cause().is_none());
    assert!(error_tree_any(&error, |cause| matches!(
        cause,
        EvalExecutionError::Timeout { phase: EvalExecutionPhase::Verifier, timeout }
            if !timeout.is_zero() && *timeout <= Duration::from_secs(1)
    )));
    assert!(error_tree_any(&error, |cause| matches!(
        cause,
        EvalExecutionError::PostTrialCleanupUncertain { source }
            if matches!(source.as_ref(), EvalExecutionError::ProcessFailure(reason)
                if reason == "Docker cleanup failed")
    )));
    assert!(error_tree_any(&error, |cause| matches!(
        cause,
        EvalExecutionError::PostTrialCleanupUncertain { source }
            if matches!(source.as_ref(), EvalExecutionError::ContainerTeardown { container, reason }
                if !container.is_empty()
                    && reason == "trial containers are not confirmed absent; retaining owned images")
    )));
    let events = runtime.events.borrow();
    let remove = events
        .iter()
        .position(|event| event.starts_with("remove:") && event.contains("verifier-"))
        .expect("verifier removal");
    let down = events
        .iter()
        .position(|event| event == "compose-down")
        .expect("project teardown");
    assert!(remove < down);
}

#[test]
fn compose_late_verifier_create_is_compensated_before_project_teardown() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_main_evidence_timeout_task_root(&temporary);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime =
        ComposeSessionRecordingRuntime::new(Some(ComposeSessionFailure::VerifierCreateTimeoutLate))
            .complete_late_verifier_create_after_absent(clock.clone());

    let error = DockerProcessSandbox::with_clock(clock.clone())
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("a verifier create timeout must remain a verifier failure");

    assert!(matches!(
        error,
        EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::Verifier,
            ..
        }
    ));
    assert_eq!(runtime.late_verifier_remove_calls.get(), 3);
    assert_eq!(clock.now_ns(), 1);
    assert!(
        !runtime.late_verifier_present.get(),
        "the late verifier create must be removed before evaluation returns"
    );
    let events = runtime.events.borrow();
    let remove = events
        .iter()
        .position(|event| event == "remove-late")
        .expect("late verifier removal");
    let down = events
        .iter()
        .position(|event| event == "compose-down")
        .expect("project teardown");
    assert!(remove < down);
}

#[test]
fn compose_deterministic_verifier_create_failure_does_not_compensate() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_main_evidence_timeout_task_root(&temporary);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime =
        ComposeSessionRecordingRuntime::new(Some(ComposeSessionFailure::VerifierCreateFailure));

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("deterministic verifier creation failure");

    assert!(matches!(
        error,
        EvalExecutionError::ProcessFailure(ref reason)
            if reason == "deterministic verifier create failure"
    ));
    assert_eq!(runtime.create_timeout_compensation_calls.get(), 0);
}

#[test]
fn compose_verifier_deadline_exhausted_during_isolation_skips_later_setup_and_reward() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_main_evidence_timeout_task_root(&temporary);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime = ComposeSessionRecordingRuntime::new(None)
        .advance_after_verifier_create(clock.clone(), Duration::from_secs(1).as_nanos() as i64);

    let error = DockerProcessSandbox::with_clock(clock)
        .execute_with_runtime(
            &runtime,
            &compose_recipe(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("an exhausted verifier deadline must stop before verifier startup");

    assert!(matches!(
        error,
        EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::Verifier,
            ..
        }
    ));
    let events = runtime.events.borrow();
    assert!(
        events
            .iter()
            .any(|event| event.starts_with("create:") && event.contains("verifier"))
    );
    assert!(
        events
            .iter()
            .all(|event| !event.starts_with("start:") || !event.contains("verifier"))
    );
    assert!(events.iter().all(|event| event != "docker-copy"));
}

#[test]
fn compose_verifier_deadline_exhausted_by_workdir_inspection_skips_transfer_and_test() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = compose_main_evidence_timeout_task_root(&temporary);
    fs::write(
        task_root.join("task.toml"),
        format!(
            "{}\n[verifier.environment.healthcheck]\ncommand = [\"ready\"]\nstart_period_sec = 1\nretries = 1\n",
            fs::read_to_string(task_root.join("task.toml")).unwrap()
        ),
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime = ComposeSessionRecordingRuntime::new(None)
        .advance_after_verifier_workdir(clock.clone(), Duration::from_secs(1).as_nanos() as i64);

    let error = DockerProcessSandbox::with_clock(clock)
        .execute_with_runtime(
            &runtime,
            &HarborSandboxRecipe::for_standard_task(
                "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                None,
            )
            .unwrap(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("workdir inspection must consume the verifier envelope");

    assert!(matches!(
        error,
        EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::Verifier,
            ..
        }
    ));
    let events = runtime.events.borrow();
    assert!(
        events
            .iter()
            .any(|event| event.starts_with("start:") && event.contains("verifier"))
    );
    assert!(
        events.iter().all(|event| event != "docker-copy"),
        "unexpected transfer after inspection deadline: {events:?}"
    );
    assert!(
        runtime
            .docker_phase_calls
            .borrow()
            .iter()
            .all(|(phase, _, _, _)| phase != "verifier")
    );
    assert!(
        runtime
            .docker_phase_calls
            .borrow()
            .iter()
            .all(|(phase, _, _, _)| phase != "healthcheck")
    );
    assert!(
        runtime
            .removal_deadlines
            .borrow()
            .iter()
            .all(Option::is_some)
    );
}

#[test]
fn compose_preflight_runs_only_read_only_configuration_before_lifecycle() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(
        &temporary,
        r#"
[environment]
build_timeout_sec = 3
startup_timeout_sec = 2
"#,
    );
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: api:fixture\n",
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = ComposePreflightRuntime::default();
    let result = DockerProcessSandbox::with_clock(Rc::new(SimClock::new())).execute_with_runtime(
        &runtime,
        &HarborSandboxRecipe::new(
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "/work",
        )
        .unwrap(),
        &imported.package,
        imported.package.execution_plan(),
        &["true".to_owned()],
        &FixedSecret,
    );
    assert!(result.is_err(), "{result:?}");
    assert_eq!(runtime.config_calls.get(), 1);
    assert_eq!(runtime.config_deadline.get(), Duration::from_secs(3));
    assert_eq!(runtime.build_calls.get(), 0);
    assert_eq!(runtime.up_calls.get(), 0);
}

#[test]
fn planned_lifecycle_preflights_before_build_and_health_before_agent() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(
        &temporary,
        r#"
[environment]
workdir = "/task"
user = "bench"
network = "no-network"

[environment.env]
BASE = "baseline"

[environment.healthcheck]
command = ["true"]
start_period_sec = 0.05
start_interval_sec = 0.1
interval_sec = 0.2
timeout_sec = 0.3
retries = 1

[agent]
user = "agent"
network = "public"

[agent.env]
PHASE = "agent"

[verifier]
user = "verifier"
network = "no-network"

[verifier.env]
PHASE = "verifier"
"#,
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/ignored-by-plan",
    )
    .unwrap();
    let runtime = LifecycleRuntime::default();

    DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["true".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    assert_eq!(
        runtime.events.borrow().clone(),
        vec![
            "preflight",
            "build:none",
            "create:none",
            "start",
            "healthcheck:root:/task:none:BASE=baseline",
            "prepare:root:/:none",
            "agent:agent:/task:aiperf-eval-public:BASE=baseline",
            "prepare-verifier-files",
            "copy-tests",
            "prepare:root:/:none",
            "verifier:root:<image-workdir>:none:",
            "verifier:verifier:/task:none:BASE=baseline,PHASE=verifier",
            "archive-reward",
            "archive-reward",
            "clear-verifier-files",
            "remove",
            "remove",
        ]
    );
}

#[test]
fn cli_recipe_workdir_overrides_the_manifest_without_mutating_the_plan() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "[environment]\nworkdir = \"/manifest-work\"\n");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/cli-work".to_owned()),
    )
    .unwrap();
    let runtime = LifecycleRuntime::default();

    DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["true".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    assert_eq!(
        imported.package.execution_plan().environment().workdir(),
        Some("/manifest-work")
    );
    assert!(
        runtime
            .events
            .into_inner()
            .iter()
            .any(|event| event == "agent:root:/cli-work:aiperf-eval-public:"),
        "the explicit CLI workdir must be applied only at runtime"
    );
}

#[test]
fn shared_cli_workdir_is_rejected_before_implicit_step_build() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/tests".to_owned()),
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("a CLI workdir cannot occupy shared verifier paths");

    assert!(matches!(
        error,
        EvalExecutionError::InvalidWorkspace(reason)
            if reason.contains("shared verifier workdir")
    ));
    assert_eq!(runtime.build_calls.get(), 0);
    assert!(runtime.creates.borrow().is_empty());
}

#[test]
fn shared_cli_workdir_is_rejected_before_mixed_plan_build() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, false);
    fs::write(
        task_root.join("task.toml"),
        r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
[task]
name = "example/mixed-workdir"
[[steps]]
name = "one"
[[steps]]
name = "two"
[steps.verifier]
environment_mode = "separate"
"#,
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/logs/verifier/nested".to_owned()),
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    let error = DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("one shared step reserves the persistent agent workdir");

    assert!(matches!(
        error,
        EvalExecutionError::InvalidWorkspace(reason)
            if reason.contains("shared verifier workdir")
    ));
    assert_eq!(runtime.build_calls.get(), 0);
    assert!(runtime.creates.borrow().is_empty());
}

#[test]
fn shared_image_workdir_is_rejected_after_implicit_step_start() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
    )
    .unwrap();
    let runtime = StepRecordingRuntime::with_image_workdir("/logs/verifier");

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("the image workdir cannot occupy shared verifier paths");

    assert!(matches!(
        error,
        EvalExecutionError::InvalidWorkspace(reason)
            if reason.contains("shared verifier workdir")
    ));
    assert_eq!(runtime.build_calls.get(), 1);
    assert_eq!(runtime.creates.borrow().len(), 1);
    assert_eq!(runtime.starts.get(), 1);
    assert_eq!(runtime.removals.get(), 2);
    let events = runtime.events.borrow().clone();
    assert!(
        events
            .iter()
            .any(|event| event.starts_with("inspect-workdir:"))
    );
    assert!(events.iter().all(|event| {
        !event.starts_with("agent:")
            && !event.starts_with("reset-tests:")
            && !event.starts_with("copy-tests:")
            && !event.starts_with("verifier:")
    }));
}

#[test]
fn shared_image_workdir_is_rejected_after_explicit_multi_step_start() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, false);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
    )
    .unwrap();
    let runtime = StepRecordingRuntime::with_image_workdir("/tests/nested");

    let error = DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("the image workdir cannot occupy shared verifier paths");

    assert!(matches!(
        error,
        EvalExecutionError::InvalidWorkspace(reason)
            if reason.contains("shared verifier workdir")
    ));
    assert_eq!(runtime.build_calls.get(), 1);
    assert_eq!(runtime.creates.borrow().len(), 1);
    assert_eq!(runtime.starts.get(), 1);
    assert_eq!(runtime.removals.get(), 2);
    let events = runtime.events.borrow().clone();
    assert!(
        events
            .iter()
            .any(|event| event.starts_with("inspect-workdir:"))
    );
    assert!(events.iter().all(|event| {
        !event.starts_with("agent:")
            && !event.starts_with("reset-tests:")
            && !event.starts_with("copy-tests:")
            && !event.starts_with("verifier:")
    }));
}

#[test]
fn each_execution_uses_distinct_image_and_container_names() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = LifecycleRuntime::default();

    for _ in 0..2 {
        DockerProcessSandbox::new()
            .execute_with_runtime(
                &runtime,
                &recipe,
                &imported.package,
                imported.package.execution_plan(),
                &["true".to_owned()],
                &FixedSecret,
            )
            .unwrap();
    }

    let names = runtime.names.into_inner();
    assert_eq!(names.len(), 4);
    assert_ne!(names[0], names[2]);
    assert_ne!(names[1], names[3]);
    assert!(names[0].starts_with("aiperf-eval:"));
    assert!(names[1].starts_with("aiperf-eval-"));
}

#[test]
fn unhealthy_readiness_retries_then_prevents_agent_and_cleans_up() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(
        &temporary,
        r#"
[environment]
network = "no-network"

[environment.healthcheck]
command = ["false"]
start_period_sec = 0.05
start_interval_sec = 0.1
interval_sec = 0.2
timeout_sec = 0.3
retries = 3
"#,
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = UnhealthyRuntime::default();
    let clock = Rc::new(SimClock::new());

    let error = DockerProcessSandbox::with_clock(clock.clone())
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent-must-not-run".to_owned()],
            &FixedSecret,
        )
        .expect_err("exhausted readiness must stop the lifecycle");

    assert!(matches!(error, EvalExecutionError::Unhealthy(_)));
    assert_eq!(
        runtime.events.borrow().clone(),
        vec![
            "preflight",
            "build",
            "create",
            "start",
            "health:1:300",
            "health:2:300",
            "health:3:300",
            "health:4:300",
            "remove",
            "remove",
        ]
    );
    assert_eq!(clock.now_ns(), 500_000_000);
}

#[derive(Default)]
struct UnhealthyRuntime {
    events: RefCell<Vec<String>>,
}

impl DockerRuntime for UnhealthyRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        self.events.borrow_mut().push("preflight".to_owned());
        ProviderCapabilities::none()
            .with_phase_timeouts()
            .with_docker()
            .with_image_source()
            .with_healthchecks()
            .with_no_network()
            .with_public_network()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("build".to_owned());
        Ok(())
    }

    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("create".to_owned());
        Ok(())
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("start".to_owned());
        Ok(())
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        assert_eq!(request.phase().to_string(), "healthcheck");
        let count = self
            .events
            .borrow()
            .iter()
            .filter(|event| event.starts_with("health:"))
            .count()
            + 1;
        self.events.borrow_mut().push(format!(
            "health:{count}:{}",
            request.deadline().expect("health deadline").as_millis()
        ));
        Err(EvalExecutionError::ProcessFailure("not ready".to_owned()))
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("unhealthy environment must not copy verifier files")
    }

    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        let expected = if request.owned_image_trial().is_some() {
            ["image", "rm", "--no-prune"]
        } else {
            ["rm", "--force", "--volumes"]
        };
        assert_eq!(&request.public_arguments()[..3], expected);
        self.events.borrow_mut().push("remove".to_owned());
        Ok(())
    }
}

#[test]
fn agent_terminal_errors_prevent_verifier_and_remove_the_container() {
    for error in [
        EvalExecutionError::ProcessFailure("agent failed".to_owned()),
        EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::Agent,
            timeout: std::time::Duration::from_secs(1),
        },
        EvalExecutionError::TerminalUncertainty {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::Agent,
            container: "task-container".to_owned(),
            reason: "docker client lost".to_owned(),
        },
    ] {
        let temporary = tempfile::tempdir().unwrap();
        let task_root = standard_task_root(&temporary, "");
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
            .unwrap();
        let recipe = HarborSandboxRecipe::new(
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "/work",
        )
        .unwrap();
        let runtime = AgentTerminalRuntime::new(error.clone());

        assert_eq!(
            DockerProcessSandbox::new()
                .execute_with_runtime(
                    &runtime,
                    &recipe,
                    &imported.package,
                    imported.package.execution_plan(),
                    &["agent-must-fail".to_owned()],
                    &FixedSecret,
                )
                .expect_err("a terminal agent error must stop the lifecycle"),
            error
        );
        assert_eq!(
            runtime.events.borrow().clone(),
            vec![
                "preflight",
                "build",
                "create",
                "start",
                "agent",
                "remove",
                "remove"
            ]
        );
    }
}

#[test]
fn artifact_collection_failure_prevents_separate_verifier_setup() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_with_artifacts(
        &temporary,
        "[\"/work/missing-result.txt\"]",
        "[verifier]\nenvironment_mode = \"separate\"\n",
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = ArtifactFailureRuntime::default();

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("artifact collection must terminate before verifier setup");

    assert!(matches!(error, EvalExecutionError::ArtifactCollection(_)));
    assert_eq!(
        runtime.events.borrow().clone(),
        vec![
            "build", "create", "start", "agent", "collect", "remove", "remove"
        ]
    );
}

#[derive(Default)]
struct ArtifactFailureRuntime {
    events: RefCell<Vec<String>>,
}

impl DockerRuntime for ArtifactFailureRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
            .with_phase_timeouts()
            .with_docker()
            .with_image_source()
            .with_separate_verifier()
            .with_no_network()
            .with_public_network()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("build".to_owned());
        Ok(())
    }

    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("create".to_owned());
        Ok(())
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("start".to_owned());
        Ok(())
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        assert_eq!(request.phase().to_string(), "agent");
        self.events.borrow_mut().push("agent".to_owned());
        Ok(())
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("artifact failure must prevent verifier files and reward copies")
    }

    fn copy_archive(&self, _: &str, _: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
        panic!("ordinary Docker artifact collection must use the bounded archive path")
    }

    fn copy_archive_bounded(
        &self,
        _: &str,
        _: &str,
        deadline: std::time::Duration,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        assert!(!deadline.is_zero());
        self.events.borrow_mut().push("collect".to_owned());
        Err(EvalExecutionError::ArtifactCollection(
            "declared source is absent".to_owned(),
        ))
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("remove".to_owned());
        Ok(())
    }
}

struct AgentTerminalRuntime {
    events: RefCell<Vec<String>>,
    error: EvalExecutionError,
}

impl AgentTerminalRuntime {
    fn new(error: EvalExecutionError) -> Self {
        Self {
            events: RefCell::new(Vec::new()),
            error,
        }
    }
}

impl DockerRuntime for AgentTerminalRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        self.events.borrow_mut().push("preflight".to_owned());
        ProviderCapabilities::none()
            .with_phase_timeouts()
            .with_docker()
            .with_image_source()
            .with_no_network()
            .with_public_network()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("build".to_owned());
        Ok(())
    }

    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("create".to_owned());
        Ok(())
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("start".to_owned());
        Ok(())
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        assert_eq!(request.phase().to_string(), "agent");
        self.events.borrow_mut().push("agent".to_owned());
        Err(self.error.clone())
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("terminal agent errors must not copy verifier files")
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("remove".to_owned());
        Ok(())
    }
}

#[test]
fn separate_verifier_failure_removes_both_container_leases() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "[verifier]\nenvironment_mode = \"separate\"\n");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = VerifierFailureRuntime::default();

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("a failed verifier must be terminal");

    assert!(matches!(error, EvalExecutionError::ProcessFailure(_)));
    assert_eq!(
        runtime.events.borrow().clone(),
        vec![
            "preflight",
            "build",
            "create",
            "start",
            "agent",
            "create",
            "start",
            "prepare-verifier-files",
            "copy-tests",
            "verifier",
            "remove",
            "remove",
            "remove",
        ]
    );
}

#[test]
fn separate_verifier_start_failure_removes_registered_verifier_lease() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "[verifier]\nenvironment_mode = \"separate\"\n");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = SeparateStartFailureRuntime::default();

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("failed verifier start must be terminal");
    assert_fatal_cleanup_causes(error, "verifier start failed", "verifier removal failed");
    assert_eq!(
        runtime.events.borrow().clone(),
        vec![
            "build", "create", "start", "agent", "create", "start", "remove", "remove"
        ]
    );
}

#[derive(Default)]
struct SeparateStartFailureRuntime {
    events: RefCell<Vec<String>>,
    starts: Cell<u8>,
    removals: Cell<u8>,
}

impl DockerRuntime for SeparateStartFailureRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
            .with_phase_timeouts()
            .with_docker()
            .with_image_source()
            .with_separate_verifier()
            .with_no_network()
            .with_public_network()
    }
    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("build".to_owned());
        Ok(())
    }
    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("create".to_owned());
        Ok(())
    }
    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("start".to_owned());
        self.starts.set(self.starts.get() + 1);
        if self.starts.get() == 2 {
            Err(EvalExecutionError::ProcessFailure(
                "verifier start failed".to_owned(),
            ))
        } else {
            Ok(())
        }
    }
    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        assert_eq!(request.phase().to_string(), "agent");
        self.events.borrow_mut().push("agent".to_owned());
        Ok(())
    }
    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("verifier start failure must precede file copy")
    }
    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("remove".to_owned());
        self.removals.set(self.removals.get() + 1);
        if self.removals.get() == 1 {
            Err(EvalExecutionError::ProcessFailure(
                "verifier removal failed".to_owned(),
            ))
        } else {
            Ok(())
        }
    }
}

#[test]
fn separate_verifier_health_failure_prevents_verifier_files_and_cleans_leases() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(
        &temporary,
        "[verifier]\nenvironment_mode = \"separate\"\nuser = \"bench\"\n[verifier.environment]\nworkdir = \"/verify-work\"\n[verifier.environment.healthcheck]\ncommand = [\"false\"]\ntimeout_sec = 1\nretries = 1\n",
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = SeparateHealthFailureRuntime::default();

    assert!(matches!(
        DockerProcessSandbox::new()
            .execute_with_runtime(
                &runtime,
                &recipe,
                &imported.package,
                imported.package.execution_plan(),
                &["agent".to_owned()],
                &FixedSecret
            )
            .expect_err("unhealthy separate verifier must stop before verifier files"),
        EvalExecutionError::Unhealthy(_)
    ));
    assert_eq!(
        runtime.events.borrow().clone(),
        vec![
            "build",
            "create",
            "start",
            "agent",
            "create",
            "start",
            "prepare:verifier",
            "healthcheck",
            "remove",
            "remove",
            "remove"
        ]
    );
}

#[derive(Default)]
struct SeparateHealthFailureRuntime {
    events: RefCell<Vec<String>>,
}
impl DockerRuntime for SeparateHealthFailureRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
            .with_phase_timeouts()
            .with_docker()
            .with_image_source()
            .with_separate_verifier()
            .with_healthchecks()
            .with_users()
            .with_workdir()
            .with_no_network()
            .with_public_network()
    }
    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("build".to_owned());
        Ok(())
    }
    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("create".to_owned());
        Ok(())
    }
    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("start".to_owned());
        Ok(())
    }
    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        if request
            .public_arguments()
            .iter()
            .any(|argument| argument.contains("mkdir -p"))
            && request
                .public_arguments()
                .first()
                .is_some_and(|argument| argument == "/bin/sh")
        {
            assert_eq!(request.phase().to_string(), "verifier");
            assert_eq!(request.user(), Some("root"), "{request:?}");
            assert_eq!(request.workdir(), Some("/"));
            assert_eq!(&request.public_arguments()[4..], ["/verify-work", "bench"]);
            self.events.borrow_mut().push("prepare:verifier".to_owned());
            return Ok(());
        }
        let phase = request.phase().to_string();
        self.events.borrow_mut().push(phase.clone());
        if phase == "healthcheck" {
            Err(EvalExecutionError::ProcessFailure("not ready".to_owned()))
        } else {
            Ok(())
        }
    }
    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("unhealthy verifier must not receive verifier files")
    }
    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("remove".to_owned());
        Ok(())
    }
}

#[derive(Default)]
struct VerifierFailureRuntime {
    events: RefCell<Vec<String>>,
}

impl DockerRuntime for VerifierFailureRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        self.events.borrow_mut().push("preflight".to_owned());
        ProviderCapabilities::none()
            .with_phase_timeouts()
            .with_docker()
            .with_image_source()
            .with_separate_verifier()
            .with_no_network()
            .with_public_network()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("build".to_owned());
        Ok(())
    }

    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("create".to_owned());
        Ok(())
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("start".to_owned());
        Ok(())
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        if request
            .public_arguments()
            .iter()
            .any(|argument| argument.contains("rm -rf /tests /logs/verifier"))
        {
            assert_eq!(request.user(), Some("root"));
            self.events
                .borrow_mut()
                .push("prepare-verifier-files".to_owned());
            return Ok(());
        }
        match request.phase().to_string().as_str() {
            "agent" => {
                self.events.borrow_mut().push("agent".to_owned());
                Ok(())
            }
            "verifier" => {
                self.events.borrow_mut().push("verifier".to_owned());
                Err(EvalExecutionError::ProcessFailure(
                    "verifier failed".to_owned(),
                ))
            }
            phase => panic!("unexpected {phase} phase"),
        }
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        assert!(request.public_arguments()[1].contains("/tests"));
        self.events.borrow_mut().push("copy-tests".to_owned());
        Ok(())
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("remove".to_owned());
        Ok(())
    }
}

#[derive(Default)]
struct LifecycleRuntime {
    events: RefCell<Vec<String>>,
    names: RefCell<Vec<String>>,
}

impl DockerRuntime for LifecycleRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        self.events.borrow_mut().push("preflight".to_owned());
        ProviderCapabilities::none()
            .with_phase_timeouts()
            .with_docker()
            .with_image_source()
            .with_users()
            .with_phase_env()
            .with_workdir()
            .with_healthchecks()
            .with_no_network()
            .with_public_network()
    }

    fn supports_phase_network_transitions(&self) -> bool {
        true
    }

    fn build(&self, request: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        assert!(request.public_arguments().windows(2).any(|arguments| {
            arguments[0] == "--network" && Some(arguments[1].as_str()) == request.network_lease()
        }));
        self.events.borrow_mut().push(format!(
            "build:{}",
            request.network_lease().expect("build network")
        ));
        self.names.borrow_mut().push(
            request
                .public_arguments()
                .windows(2)
                .find(|arguments| arguments[0] == "--tag")
                .expect("image tag")[1]
                .clone(),
        );
        Ok(())
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push(format!(
            "create:{}",
            request.network_lease().expect("container network")
        ));
        self.names.borrow_mut().push(
            request
                .public_arguments()
                .windows(2)
                .find(|arguments| arguments[0] == "--name")
                .expect("container name")[1]
                .clone(),
        );
        Ok(())
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("start".to_owned());
        Ok(())
    }

    fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
        if source.ends_with("reward.json") {
            self.events.borrow_mut().push("archive-reward".to_owned());
            return Err(EvalExecutionError::ArtifactNotFound(
                "reward.json".to_owned(),
            ));
        }
        self.events.borrow_mut().push("archive-reward".to_owned());
        Ok(Box::new(io::Cursor::new(test_tar_archive(
            "reward.txt",
            b"1\n",
        ))))
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        if request
            .public_arguments()
            .iter()
            .any(|argument| argument.contains("rm -rf /tests /logs/verifier"))
        {
            assert_eq!(request.user(), Some("root"));
            if request.public_arguments().iter().any(|argument| {
                argument.contains("mkdir -p /logs/verifier")
                    && argument.contains("chmod 0777 /logs/verifier")
            }) {
                self.events
                    .borrow_mut()
                    .push("prepare-verifier-files".to_owned());
            } else {
                self.events
                    .borrow_mut()
                    .push("clear-verifier-files".to_owned());
            }
            return Ok(());
        }
        if request
            .public_arguments()
            .iter()
            .any(|argument| argument.contains("mkdir -p"))
        {
            self.events.borrow_mut().push(format!(
                "prepare:root:{}:{}",
                request.workdir().unwrap_or("<image-workdir>"),
                request.network_lease(),
            ));
            return Ok(());
        }
        let environment = request
            .public_environment()
            .iter()
            .map(|(name, value)| format!("{name}={value}"))
            .collect::<Vec<_>>()
            .join(",");
        self.events.borrow_mut().push(format!(
            "{}:{}:{}:{}:{}",
            request.phase(),
            request.user().unwrap_or("root"),
            request.workdir().unwrap_or("<image-workdir>"),
            request.network_lease(),
            environment,
        ));
        Ok(())
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        assert_eq!(
            request.public_arguments().first().map(String::as_str),
            Some("cp")
        );
        let event = if request
            .public_arguments()
            .iter()
            .any(|argument| argument.contains("/tests"))
        {
            "copy-tests"
        } else {
            "copy-reward"
        };
        self.events.borrow_mut().push(event.to_owned());
        if let Some(destination) = request.public_arguments().last()
            && destination.ends_with("reward.txt")
        {
            fs::write(destination, "1\n").unwrap();
        }
        Ok(())
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("remove".to_owned());
        Ok(())
    }
}

#[test]
fn unsupported_plan_is_rejected_before_a_docker_build_is_possible() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "[environment]\ncpus = 1\nmemory_mb = 512\n");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = RecordingRuntime::default();

    assert_eq!(
        preflight_docker(&runtime, imported.package.execution_plan()),
        Err(EvalExecutionError::UnsupportedEnforcement("docker"))
    );
    assert_eq!(runtime.build_calls.get(), 0);
}

#[test]
fn json_package_runs_in_the_recipe_image_without_a_docker_build() {
    let temporary = tempfile::tempdir().unwrap();
    let package_path = temporary.path().join("task.json");
    fs::write(
        &package_path,
        br#"{"id":"json-task","instruction":"Fix it","environment":"blake3:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","verifier":"blake3:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","agent_command":["agent"],"verifier_command":["verify"],"declared_artifacts":[]}"#,
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(package_path.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
        "/work",
    )
    .unwrap();
    let runtime = LegacyRuntime::default();

    let result = DockerProcessSandbox::new().execute_with_runtime(
        &runtime,
        &recipe,
        &imported.package,
        imported.package.execution_plan(),
        &["agent".to_owned()],
        &FixedSecret,
    );

    assert!(result.is_ok(), "JSON package Docker execution: {result:?}");
    assert_eq!(
        runtime.images.into_inner(),
        vec![
            "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc".to_owned(),
            "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc".to_owned(),
        ]
    );
    let events = runtime.events.borrow().clone();
    assert!(!events.contains(&"build".to_owned()));
    assert!(events.iter().filter(|event| *event == "agent").count() == 1);
    assert!(events.iter().filter(|event| *event == "verifier").count() >= 2);
}

struct FixedSecret;

impl SecretProvider for FixedSecret {
    fn resolve(&self, _: &EnvName) -> Result<SecretValue, EvalExecutionError> {
        Ok(SecretValue::new("unrenderable-secret".to_owned()))
    }
}

#[test]
fn docker_exec_request_redacts_secret_environment_values() {
    let request = DockerExecRequest::new(
        "task-container",
        ["/bin/sh", "-c", "true"],
        BTreeMap::from([("VISIBLE".to_owned(), "value".to_owned())]),
        BTreeMap::from([("TOKEN".to_owned(), SecretValue::new("unrenderable-secret"))]),
    );

    let rendering = format!("{request:?}");
    assert!(rendering.contains("VISIBLE"));
    assert!(rendering.contains("TOKEN"));
    assert!(!rendering.contains("unrenderable-secret"));
    assert_eq!(
        format!("{}", FixedSecret.resolve(&"TOKEN".to_owned()).unwrap()),
        "[REDACTED]"
    );
}

#[test]
fn multi_step_session_keeps_one_agent_and_injects_only_the_current_instruction() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, false);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    let result = DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    assert_eq!(runtime.build_calls.get(), 1);
    assert_eq!(runtime.creates.borrow().len(), 1);
    assert_eq!(runtime.starts.get(), 1);
    assert!(
        runtime.creates.borrow()[0]
            .arguments
            .iter()
            .any(|argument| argument == "--init"),
        "the long-lived task container must reap orphaned descendants"
    );
    // Each step prepares script permissions before executing its verifier.
    assert_eq!(runtime.verifier_execs.get(), 4);
    assert_eq!(result.steps.len(), 2);
    assert_eq!(
        runtime.agent_environments.into_inner(),
        vec![
            BTreeMap::from([(
                "AIPERF_EVAL_INSTRUCTION".to_owned(),
                "First instruction.\n".to_owned(),
            )]),
            BTreeMap::from([(
                "AIPERF_EVAL_INSTRUCTION".to_owned(),
                "Second instruction.\n".to_owned(),
            )]),
        ]
    );
    assert!(
        runtime.creates.into_inner()[0]
            .arguments
            .iter()
            .all(|argument| !argument.contains("AIPERF_EVAL_INSTRUCTION")),
        "an instruction captured at container creation would become stale"
    );
}

#[test]
fn single_step_shared_success_cleans_reserved_paths_and_preserves_reward() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    let result = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    assert_eq!(result.reward.metrics["reward"], 1.0);
    assert_eq!(runtime.reset_calls.get(), 2);
    let events = runtime.events.borrow();
    let verifier = events
        .iter()
        .position(|event| event == "verifier:1")
        .unwrap();
    let cleanup = events
        .iter()
        .rposition(|event| event.starts_with("reset-tests:"))
        .unwrap();
    let remove = events
        .iter()
        .position(|event| event.starts_with("remove:"))
        .unwrap();
    assert!(verifier < cleanup);
    assert!(cleanup < remove);
}

#[test]
fn e10_single_step_shared_failure_combines_cleanup_failure() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = StepRecordingRuntime::failing_shared_verifier_cleanup();

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("shared cleanup failure must join the verifier failure");

    assert_fatal_cleanup_causes(error, "verifier 1 failed", "reset 2 failed");
    assert_eq!(runtime.reset_calls.get(), 2);
}

#[test]
fn e10_single_step_separate_has_no_post_verifier_shared_cleanup() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(&temporary, "[verifier]\nenvironment_mode = \"separate\"\n");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    assert_eq!(runtime.reset_calls.get(), 1);
    assert_eq!(runtime.creates.borrow().len(), 2);
    assert_eq!(runtime.removals.get(), 3);
    assert_ne!(
        runtime.creates.borrow()[0].workspace,
        runtime.creates.borrow()[1].workspace,
        "separate verification must use a fresh workspace"
    );
}

#[test]
fn shared_verifier_resets_tests_before_each_selected_tree_copy() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, false);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    let events = runtime.events.borrow().clone();
    let reset_indices = events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| event.starts_with("reset-tests:").then_some(index))
        .collect::<Vec<_>>();
    let copy_indices = events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| event.starts_with("copy-tests:").then_some(index))
        .collect::<Vec<_>>();
    assert_eq!(reset_indices.len(), 4);
    assert_eq!(copy_indices.len(), 2);
    assert!(reset_indices[0] < copy_indices[0]);
    assert!(reset_indices[1] > copy_indices[0]);
    assert!(reset_indices[2] < copy_indices[1]);
    assert!(reset_indices[3] > copy_indices[1]);
    let second_agent = events.iter().position(|event| event == "agent:2").unwrap();
    assert!(reset_indices[1] < second_agent);
    assert!(events[copy_indices[0]].contains("/tests/."));
    assert!(events[copy_indices[1]].contains("/steps/two/tests/."));
    assert_eq!(
        runtime.reset_users.into_inner(),
        vec![
            Some("root".to_owned()),
            Some("root".to_owned()),
            Some("root".to_owned()),
            Some("root".to_owned()),
        ]
    );
}

#[test]
fn shared_verifier_failure_reports_its_cleanup_error() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, false);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = StepRecordingRuntime::failing_shared_verifier_cleanup();

    let error = DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("the verifier failure must stop before the second agent");

    assert_fatal_cleanup_causes(error, "verifier 1 failed", "reset 2 failed");
    assert_eq!(runtime.agent_execs.get(), 1);
    assert_eq!(runtime.reset_calls.get(), 2);
}

#[test]
fn separate_verifiers_use_fresh_staging_and_artifact_snapshots() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, true);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    let result = DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    assert_eq!(
        result.steps[0].artifacts,
        vec![(
            "result.txt".to_owned(),
            ArtifactDigest::from_bytes(b"first snapshot"),
        )]
    );
    assert_eq!(
        result.steps[1].artifacts,
        vec![(
            "result.txt".to_owned(),
            ArtifactDigest::from_bytes(b"second snapshot"),
        )]
    );
    let creates = runtime.creates.into_inner();
    assert_eq!(creates.len(), 3);
    assert!(creates[0].workspace.is_some());
    assert_eq!(creates[1].workspace, None);
    assert_eq!(creates[2].workspace, None);
    assert!(creates[1].container.contains("verifier-one"));
    assert!(creates[2].container.contains("verifier-two"));
    let transfers = runtime.artifact_transfers.into_inner();
    assert_eq!(transfers.len(), 2);
    assert_ne!(transfers[0].0, transfers[1].0);
    assert!(transfers[0].1.contains("verifier-one:/work"));
    assert!(transfers[1].1.contains("verifier-two:/work"));
}

#[test]
fn single_step_separate_verifier_stages_artifacts_at_implicit_image_workdir() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_with_artifacts(
        &temporary,
        "[\"/work/result.txt\"]",
        "[verifier]\nenvironment_mode = \"separate\"\n",
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    let result = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    assert_eq!(result.artifacts.len(), 1);
    let creates = runtime.creates.into_inner();
    assert_eq!(creates.len(), 2);
    assert_eq!(creates[0].workspace, None);
    assert_eq!(creates[1].workspace, None);
    assert_eq!(runtime.inspected_workdirs.borrow().len(), 1);
    let transfers = runtime.artifact_transfers.into_inner();
    assert_eq!(transfers.len(), 1);
    assert_eq!(
        transfers[0].1,
        format!("{}:/image-workdir", creates[1].container)
    );
    // Root script-permission preparation does not override the image workdir.
    assert_eq!(runtime.verifier_workdirs.into_inner(), vec![None, None]);
}

#[test]
fn single_step_separate_verifier_uses_one_absolute_deadline_for_setup_and_reward() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_with_artifacts(
        &temporary,
        "[\"/work/result.txt\"]",
        "[agent]\ntimeout_sec = 20\n\n[verifier]\nenvironment_mode = \"separate\"\ntimeout_sec = 20\n",
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/work".to_owned()),
    )
    .unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime = StepRecordingRuntime::recording_deadlines(clock.clone());

    DockerProcessSandbox::with_clock(clock)
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    let events = runtime.deadline_events.into_inner();
    // Script-permission preparation consumes this same absolute verifier budget.
    let verifier_operations = &events[..8];
    assert_eq!(
        verifier_operations
            .iter()
            .map(|(event, _)| event.as_str())
            .collect::<Vec<_>>(),
        vec![
            "create",
            "start",
            "exec:verifier",
            "copy",
            "exec:verifier",
            "copy",
            "exec:verifier",
            "exec:verifier",
        ]
    );
    assert!(
        verifier_operations
            .windows(2)
            .all(|operations| operations[0].1 > operations[1].1),
        "verifier deadlines must consume one absolute phase budget: {events:?}"
    );
    assert!(events[8..].iter().all(|(event, deadline)| {
        event == "remove" && !deadline.is_zero() && *deadline <= Duration::from_secs(10)
    }));
}

#[test]
fn single_step_verifier_created_at_its_deadline_is_removed() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_with_artifacts(
        &temporary,
        "[\"/work/result.txt\"]",
        "[agent]\ntimeout_sec = 1\n\n[verifier]\nenvironment_mode = \"separate\"\ntimeout_sec = 1\n",
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/work".to_owned()),
    )
    .unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime = StepRecordingRuntime::default()
        .timeout_after_verifier_create(clock.clone(), Duration::from_secs(1));

    let error = DockerProcessSandbox::with_clock(clock)
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("the exhausted verifier deadline must stop startup");

    assert!(matches!(
        error,
        EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::Verifier,
            ..
        }
    ));
    let verifier = runtime
        .creates
        .borrow()
        .iter()
        .find(|create| create.container.contains("-verifier"))
        .expect("verifier create side effect")
        .container
        .clone();
    assert!(runtime.removal_arguments.borrow().iter().any(|arguments| {
        arguments
            .last()
            .is_some_and(|container| container == &verifier)
    }));
}

#[test]
fn single_step_separate_verifier_copies_artifacts_to_explicit_workdir_without_mounting_it() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_with_artifacts(
        &temporary,
        "[\"/work/result.txt\"]",
        "[verifier]\nenvironment_mode = \"separate\"\n",
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/work".to_owned()),
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    let creates = runtime.creates.into_inner();
    assert_eq!(creates.len(), 2);
    assert!(creates[0].workspace.is_some());
    assert_eq!(creates[1].workspace, None);
    assert!(runtime.inspected_workdirs.borrow().is_empty());
    let transfers = runtime.artifact_transfers.into_inner();
    assert_eq!(transfers.len(), 1);
    assert_eq!(transfers[0].1, format!("{}:/work", creates[1].container));
    assert_eq!(
        runtime.verifier_workdirs.into_inner(),
        vec![None, Some("/work".to_owned())]
    );
}

#[test]
fn single_step_separate_verifier_rejects_reserved_workdir_before_provisioning() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_with_artifacts(
        &temporary,
        "[\"/work/result.txt\"]",
        "[verifier]\nenvironment_mode = \"separate\"\n",
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/tests".to_owned()),
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("artifact staging cannot occupy the verifier test namespace");

    assert!(matches!(
        error,
        EvalExecutionError::InvalidWorkspace(reason)
            if reason.contains("reserved verifier path")
    ));
    assert_eq!(runtime.creates.borrow().len(), 1);
    assert_eq!(runtime.starts.get(), 1);
    assert!(runtime.events.borrow().iter().all(|event| {
        !event.starts_with("inspect-workdir:")
            && !event.starts_with("copy-artifacts:")
            && !event.starts_with("reset-tests:")
            && !event.starts_with("copy-tests:")
            && !event.starts_with("verifier:")
    }));
}

#[test]
fn separate_verifier_stages_artifacts_without_overriding_image_workdir() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, true);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    let result = DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .unwrap();

    assert_eq!(result.steps.len(), 2);
    let creates = runtime.creates.into_inner();
    assert_eq!(creates.len(), 3);
    assert_eq!(creates[0].workspace, None);
    assert_eq!(creates[1].workspace, None);
    assert_eq!(creates[2].workspace, None);
    assert_eq!(runtime.inspected_workdirs.borrow().len(), 2);
    let transfers = runtime.artifact_transfers.into_inner();
    assert_eq!(transfers.len(), 2);
    assert_ne!(transfers[0].0, transfers[1].0);
    assert!(transfers[0].1.ends_with(":/image-workdir"));
    assert!(transfers[1].1.ends_with(":/image-workdir"));
    assert_eq!(
        runtime.verifier_workdirs.into_inner(),
        vec![None, None, None, None]
    );
}

#[test]
fn separate_verifier_rejects_reserved_image_workdir_before_artifact_transfer() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, true);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
    )
    .unwrap();
    let runtime = StepRecordingRuntime::with_image_workdir("/tests");

    let error = DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("the image workdir would stage an artifact below /tests");

    assert!(matches!(
        error,
        EvalExecutionError::InvalidWorkspace(reason)
            if reason.contains("reserved verifier path")
    ));
    assert_eq!(runtime.creates.borrow().len(), 2);
    assert_eq!(runtime.starts.get(), 2);
    let events = runtime.events.borrow().clone();
    assert!(
        events
            .iter()
            .any(|event| event.starts_with("inspect-workdir:"))
    );
    assert!(events.iter().all(|event| {
        !event.starts_with("copy-artifacts:")
            && !event.starts_with("reset-tests:")
            && !event.starts_with("copy-tests:")
            && !event.starts_with("verifier:")
    }));
}

#[test]
fn separate_verifier_rejects_reserved_cli_workdir_before_verifier_provisioning() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, true);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/logs/verifier".to_owned()),
    )
    .unwrap();
    let runtime = StepRecordingRuntime::default();

    let error = DockerProcessSandbox::new()
        .execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("the CLI workdir would stage an artifact below evaluator reward paths");

    assert!(matches!(
        error,
        EvalExecutionError::InvalidWorkspace(reason)
            if reason.contains("reserved verifier path")
    ));
    assert_eq!(runtime.creates.borrow().len(), 1);
    assert_eq!(runtime.starts.get(), 1);
    assert!(runtime.events.borrow().iter().all(|event| {
        !event.starts_with("inspect-workdir:")
            && !event.starts_with("copy-artifacts:")
            && !event.starts_with("reset-tests:")
            && !event.starts_with("copy-tests:")
            && !event.starts_with("verifier:")
    }));
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn separate_verifier_transfer_preserves_colliding_image_workdir_contents() {
    let _docker_lock = docker_runtime_test_lock();
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, true);
    fs::write(
        task_root.join("task.toml"),
        r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
artifacts = ["/aiperf-eval-artifacts/result.txt"]

[task]
name = "example/multi-step-colliding-image-workdir"

[[steps]]
name = "one"
[steps.verifier]
environment_mode = "separate"

[[steps]]
name = "two"
[steps.verifier]
environment_mode = "separate"
"#,
    )
    .unwrap();
    fs::write(
        task_root.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN mkdir -p /logs/verifier /aiperf-eval-artifacts && printf image-sentinel > /aiperf-eval-artifacts/image.txt\nWORKDIR /aiperf-eval-artifacts\n",
    )
    .unwrap();
    let verifier = "test \"$(cat image.txt)\" = image-sentinel\ntest \"$(cat result.txt)\" = agent-artifact\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n";
    fs::write(task_root.join("tests/test.sh"), verifier).unwrap();
    fs::write(task_root.join("steps/two/tests/test.sh"), verifier).unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
    )
    .unwrap();

    let result = DockerProcessSandbox::new()
        .execute_multi_step(
            &recipe,
            &imported.package,
            &[
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "printf agent-artifact > result.txt".to_owned(),
            ],
        )
        .unwrap();

    assert_eq!(result.steps.len(), 2);
    assert!(
        result
            .steps
            .iter()
            .all(|step| step.reward.metrics.get("reward") == Some(&1.0))
    );
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn separate_verifier_anonymous_volumes_are_removed_after_success() {
    let _docker_lock = docker_runtime_test_lock();
    let before = docker_resource_names();
    let temporary = tempfile::tempdir().unwrap();
    let result = run_multi_step_volume_task(&temporary, false).unwrap();

    assert_eq!(result.steps.len(), 2);
    assert_eq!(docker_resource_names(), before);
}

#[test]
#[ignore = "requires a Docker daemon and pulls alpine:3.20"]
fn separate_verifier_anonymous_volumes_are_removed_after_timeout() {
    let _docker_lock = docker_runtime_test_lock();
    let before = docker_resource_names();
    let temporary = tempfile::tempdir().unwrap();
    let error = run_multi_step_volume_task(&temporary, true)
        .expect_err("the first separate verifier must time out");

    assert!(matches!(
        error,
        EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::Verifier,
            ..
        }
    ));
    assert_eq!(docker_resource_names(), before);
}

#[test]
fn multi_step_failures_stop_successors_and_cleanup_every_acquired_lease() {
    for (failure, expected_counts, expected_error, fail_first_removal) in [
        (
            StepFailure::Agent(2),
            (2, 1, 2, 2),
            EvalExecutionError::ProcessFailure("agent 2 failed".to_owned()),
            false,
        ),
        (
            StepFailure::Collection(2),
            (2, 2, 2, 2),
            EvalExecutionError::ArtifactCollection("collection 2 failed".to_owned()),
            false,
        ),
        (
            StepFailure::Verifier(1),
            (1, 1, 1, 2),
            EvalExecutionError::ProcessFailure("verifier 1 failed".to_owned()),
            false,
        ),
        (
            // Two verifier-phase execs per step: permissions, then the script.
            // Fail the second authored verifier, not the first script's exec.
            StepFailure::Verifier(4),
            (2, 2, 4, 3),
            EvalExecutionError::ProcessFailure("verifier 4 failed".to_owned()),
            true,
        ),
    ] {
        let temporary = tempfile::tempdir().unwrap();
        let task_root = multi_step_task_root(&temporary, true);
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
            .unwrap();
        let recipe = HarborSandboxRecipe::new(
            "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "/work",
        )
        .unwrap();
        let runtime = StepRecordingRuntime::failing(failure, fail_first_removal);

        let error = DockerProcessSandbox::new()
            .execute_multi_step_with_runtime(
                &runtime,
                &recipe,
                &imported.package,
                imported.package.execution_plan(),
                &["agent".to_owned()],
                &FixedSecret,
            )
            .expect_err("the injected phase failure must be terminal");

        if fail_first_removal {
            assert_fatal_cleanup_causes(error, "verifier 4 failed", "first removal failed");
        } else {
            assert_eq!(error, expected_error);
        }
        assert_eq!(runtime.agent_execs.get(), expected_counts.0);
        assert_eq!(runtime.collection_calls.get(), expected_counts.1);
        assert_eq!(runtime.verifier_execs.get(), expected_counts.2);
        assert_eq!(runtime.creates.borrow().len(), expected_counts.3);
        let removals = runtime.removal_arguments.borrow();
        assert_eq!(
            runtime.removals.get(),
            expected_counts.3 + usize::from(!fail_first_removal)
        );
        assert!(removals[..expected_counts.3].iter().all(|arguments| {
            arguments.len() == 4
                && arguments[0] == "rm"
                && arguments[1] == "--force"
                && arguments[2] == "--volumes"
        }));
        if !fail_first_removal {
            assert_eq!(
                &removals[expected_counts.3][..3],
                ["image", "rm", "--no-prune"]
            );
            assert!(removals[expected_counts.3][3].starts_with("aiperf-eval:"));
        }
    }
}

#[derive(Clone, Copy)]
enum StepFailure {
    Agent(usize),
    Collection(usize),
    Verifier(usize),
}

struct RecordedCreate {
    container: String,
    workspace: Option<String>,
    arguments: Vec<String>,
}

#[test]
fn single_step_agent_workdir_preparation_exhausts_its_deadline_before_agent_execution() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = standard_task_root(
        &temporary,
        r#"
[agent]
user = "bench"
timeout_sec = 1

[verifier]
timeout_sec = 1
"#,
    );
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();
    let clock = Rc::new(SimClock::new());
    let runtime = StepRecordingRuntime::default().advance_after_agent_workdir_prepare(
        clock.clone(),
        Duration::from_secs(1).as_nanos() as i64,
    );

    let error = DockerProcessSandbox::with_clock(clock)
        .execute_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent-must-not-run".to_owned()],
            &FixedSecret,
        )
        .expect_err("exhausted workdir preparation must stop the agent phase");

    assert!(matches!(
        error,
        EvalExecutionError::Timeout {
            phase: crate::model::wire::execution_error::EvalExecutionPhase::Agent,
            ..
        }
    ));
    assert_eq!(runtime.agent_execs.get(), 0);
    assert!(
        runtime
            .events
            .borrow()
            .iter()
            .any(|event| event.starts_with("prepare-agent-workdir:"))
    );
}

#[derive(Default)]
struct StepRecordingRuntime {
    build_calls: Cell<usize>,
    starts: Cell<usize>,
    agent_execs: Cell<usize>,
    collection_calls: Cell<usize>,
    verifier_execs: Cell<usize>,
    reset_calls: Cell<usize>,
    removals: Cell<usize>,
    events: RefCell<Vec<String>>,
    creates: RefCell<Vec<RecordedCreate>>,
    agent_environments: RefCell<Vec<BTreeMap<String, String>>>,
    reset_users: RefCell<Vec<Option<String>>>,
    inspected_workdirs: RefCell<Vec<String>>,
    artifact_transfers: RefCell<Vec<(String, String)>>,
    verifier_workdirs: RefCell<Vec<Option<String>>>,
    removal_arguments: RefCell<Vec<Vec<String>>>,
    failure: Option<StepFailure>,
    fail_reset_call: Option<usize>,
    fail_first_removal: bool,
    image_workdir: Option<String>,
    observe_source_snapshot: bool,
    observed_source_roots: RefCell<Vec<PathBuf>>,
    deadline_events: RefCell<Vec<(String, Duration)>>,
    deadline_clock: Option<Rc<SimClock>>,
    advance_agent_workdir_prepare_to: Option<(Rc<SimClock>, i64)>,
    verifier_create_timeout: Option<(Rc<SimClock>, Duration)>,
    native_graph_profile: Option<ProviderProfile>,
}

impl StepRecordingRuntime {
    fn with_image_workdir(workdir: &str) -> Self {
        Self {
            image_workdir: Some(workdir.to_owned()),
            ..Self::default()
        }
    }

    fn failing(failure: StepFailure, fail_first_removal: bool) -> Self {
        Self {
            failure: Some(failure),
            fail_first_removal,
            ..Self::default()
        }
    }

    fn failing_shared_verifier_cleanup() -> Self {
        Self {
            failure: Some(StepFailure::Verifier(1)),
            fail_reset_call: Some(2),
            ..Self::default()
        }
    }

    fn observing_source_snapshot(failure: Option<StepFailure>) -> Self {
        Self {
            failure,
            observe_source_snapshot: true,
            ..Self::default()
        }
    }

    fn recording_deadlines(clock: Rc<SimClock>) -> Self {
        Self {
            deadline_clock: Some(clock),
            ..Self::default()
        }
    }

    fn advance_after_agent_workdir_prepare(mut self, clock: Rc<SimClock>, time_ns: i64) -> Self {
        self.advance_agent_workdir_prepare_to = Some((clock, time_ns));
        self
    }

    fn timeout_after_verifier_create(mut self, clock: Rc<SimClock>, timeout: Duration) -> Self {
        self.verifier_create_timeout = Some((clock, timeout));
        self
    }
    fn record_deadline(&self, event: &str, deadline: Option<Duration>) {
        let Some(deadline) = deadline else {
            return;
        };
        self.deadline_events
            .borrow_mut()
            .push((event.to_owned(), deadline));
        if let Some(clock) = &self.deadline_clock {
            clock.advance_to(clock.now_ns() + 1_000_000_000);
        }
    }
}

impl DockerRuntime for StepRecordingRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        self.events.borrow_mut().push("preflight".to_owned());
        let capabilities = ProviderCapabilities::none()
            .with_docker()
            .with_image_source()
            .with_separate_verifier()
            .with_no_network()
            .with_public_network()
            .with_users()
            .with_workdir()
            .with_phase_timeouts();
        if self.native_graph_profile.is_some() {
            capabilities.with_model_endpoint_isolation()
        } else {
            capabilities
        }
    }

    fn native_graph_provider_profile(
        &self,
        _: &NativeGraphPackagePlan,
    ) -> Result<ProviderProfile, EvalExecutionError> {
        self.native_graph_profile
            .clone()
            .ok_or(EvalExecutionError::UnsupportedEnforcement(
                "model endpoint isolation",
            ))
    }

    fn native_graph_model_secret_environment(
        &self,
        _: &NativeGraphPackagePlan,
    ) -> Result<BTreeMap<ModelSecretId, EnvName>, EvalExecutionError> {
        if self.native_graph_profile.is_some() {
            Ok(BTreeMap::new())
        } else {
            Err(EvalExecutionError::UnsupportedEnforcement(
                "native graph model secret environment",
            ))
        }
    }

    fn build(&self, request: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.build_calls.set(self.build_calls.get() + 1);
        self.events.borrow_mut().push("build".to_owned());
        if self.observe_source_snapshot {
            let context = Path::new(request.public_arguments().last().ok_or_else(|| {
                EvalExecutionError::Materialization("Docker build context is absent".to_owned())
            })?);
            assert_eq!(
                fs::read(context.join("Dockerfile")).unwrap(),
                b"FROM scratch\n"
            );
            assert_eq!(
                fs::read(context.join("context.txt")).unwrap(),
                b"original context\n"
            );
            assert!(context.join("empty").is_dir());
            #[cfg(unix)]
            assert_eq!(
                fs::metadata(context.join("helper.sh"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o755
            );
            self.observed_source_roots
                .borrow_mut()
                .push(context.parent().unwrap().to_path_buf());
        }
        Ok(())
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.record_deadline("create", request.deadline());
        let arguments = request.public_arguments();
        let container = argument_after(arguments, "--name").to_owned();
        let workspace = workspace_bind_source(arguments);
        self.events.borrow_mut().push(format!("create:{container}"));
        self.creates.borrow_mut().push(RecordedCreate {
            container: container.clone(),
            workspace,
            arguments: arguments.to_vec(),
        });
        if container.contains("-verifier")
            && let Some((clock, timeout)) = &self.verifier_create_timeout
        {
            clock.advance_to(timeout.as_nanos() as i64);
            return Err(EvalExecutionError::Timeout {
                phase: crate::model::wire::execution_error::EvalExecutionPhase::Verifier,
                timeout: *timeout,
            });
        }
        Ok(())
    }

    fn compensate_create_timeout(
        &self,
        request: &DockerCreateRequest,
        cleanup_deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        let target = request
            .creation_target()
            .expect("bounded verifier create target");
        self.remove(
            &DockerRemoveRequest::new(["rm", "--force", "--volumes", target])
                .with_deadline(cleanup_deadline),
        )
    }

    fn start(&self, request: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.record_deadline("start", request.deadline());
        self.starts.set(self.starts.get() + 1);
        self.events
            .borrow_mut()
            .push(format!("start:{}", request.container()));
        Ok(())
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        if request.phase() == crate::model::wire::execution_error::EvalExecutionPhase::Verifier {
            self.record_deadline("exec:verifier", request.deadline());
        }
        if request
            .public_arguments()
            .iter()
            .any(|argument| argument.contains("rm -rf /tests"))
        {
            let call = self.reset_calls.get() + 1;
            self.reset_calls.set(call);
            self.reset_users
                .borrow_mut()
                .push(request.user().map(str::to_owned));
            self.events
                .borrow_mut()
                .push(format!("reset-tests:{}", request.container()));
            if self.fail_reset_call == Some(call) {
                return Err(EvalExecutionError::ProcessFailure(format!(
                    "reset {call} failed"
                )));
            }
            return Ok(());
        }
        if request.phase() == crate::model::wire::execution_error::EvalExecutionPhase::Agent
            && request.public_arguments().first().map(String::as_str) == Some("/bin/sh")
        {
            if let Some((clock, time_ns)) = &self.advance_agent_workdir_prepare_to {
                clock.advance_to(*time_ns);
            }
            self.events
                .borrow_mut()
                .push(format!("prepare-agent-workdir:{}", request.container()));
            return Ok(());
        }
        if request.public_arguments().first().map(String::as_str) == Some("mkdir") {
            assert_eq!(request.user(), Some("root"));
            assert_eq!(request.workdir(), None);
            self.events
                .borrow_mut()
                .push(format!("prepare-artifacts:{}", request.container()));
            return Ok(());
        }
        match request.phase().to_string().as_str() {
            "agent" => {
                let call = self.agent_execs.get() + 1;
                self.agent_execs.set(call);
                self.agent_environments
                    .borrow_mut()
                    .push(request.public_environment().clone());
                self.events.borrow_mut().push(format!("agent:{call}"));
                if matches!(self.failure, Some(StepFailure::Agent(failed)) if failed == call) {
                    return Err(EvalExecutionError::ProcessFailure(format!(
                        "agent {call} failed"
                    )));
                }
                Ok(())
            }
            "verifier" => {
                let call = self.verifier_execs.get() + 1;
                self.verifier_execs.set(call);
                self.verifier_workdirs
                    .borrow_mut()
                    .push(request.workdir().map(str::to_owned));
                self.events.borrow_mut().push(format!("verifier:{call}"));
                if matches!(self.failure, Some(StepFailure::Verifier(failed)) if failed == call) {
                    return Err(EvalExecutionError::ProcessFailure(format!(
                        "verifier {call} failed"
                    )));
                }
                Ok(())
            }
            phase => panic!("unexpected {phase} phase"),
        }
    }

    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        self.exec(request).map(|()| 0)
    }

    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        self.record_deadline("copy", request.deadline());
        let arguments = request.public_arguments();
        let source = &arguments[1];
        let destination = &arguments[2];
        if destination.ends_with(":/tests") {
            if self.observe_source_snapshot {
                let tree = Path::new(source.trim_end_matches("/."));
                let expected = if source.contains("steps/two/tests") {
                    b"original step helper\n".as_slice()
                } else {
                    b"original root helper\n".as_slice()
                };
                assert_eq!(fs::read(tree.join("helper.sh")).unwrap(), expected);
                assert!(tree.join("empty").is_dir());
                #[cfg(unix)]
                assert_eq!(
                    fs::metadata(tree.join("helper.sh"))
                        .unwrap()
                        .permissions()
                        .mode()
                        & 0o777,
                    0o755
                );
                let source_root = if source.contains("steps/two/tests") {
                    tree.parent().unwrap().parent().unwrap().parent().unwrap()
                } else {
                    tree.parent().unwrap()
                };
                self.observed_source_roots
                    .borrow_mut()
                    .push(source_root.to_path_buf());
            }
            self.events
                .borrow_mut()
                .push(format!("copy-tests:{source}"));
            return Ok(());
        }
        if source.ends_with("/reward.json") {
            return Err(EvalExecutionError::ArtifactNotFound(
                "reward.json".to_owned(),
            ));
        }
        if source.ends_with("/reward.txt") {
            fs::write(destination, format!("{}\n", self.verifier_execs.get())).unwrap();
            return Ok(());
        }
        if !source.contains(':') && destination.contains(':') {
            self.artifact_transfers
                .borrow_mut()
                .push((source.to_owned(), destination.to_owned()));
            self.events
                .borrow_mut()
                .push(format!("copy-artifacts:{destination}"));
            return Ok(());
        }
        panic!("unexpected Docker copy: {arguments:?}")
    }

    fn container_workdir(&self, container: &str) -> Result<String, EvalExecutionError> {
        self.inspected_workdirs
            .borrow_mut()
            .push(container.to_owned());
        self.events
            .borrow_mut()
            .push(format!("inspect-workdir:{container}"));
        Ok(self
            .image_workdir
            .clone()
            .unwrap_or_else(|| "/image-workdir".to_owned()))
    }

    fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
        if source.ends_with("reward.json") {
            return Err(EvalExecutionError::ArtifactNotFound(
                "reward.json".to_owned(),
            ));
        }
        if source.ends_with("reward.txt") {
            return Ok(Box::new(io::Cursor::new(test_tar_archive(
                "reward.txt",
                b"1\n",
            ))));
        }
        let call = self.collection_calls.get() + 1;
        self.collection_calls.set(call);
        self.events.borrow_mut().push(format!("collect:{call}"));
        if matches!(self.failure, Some(StepFailure::Collection(failed)) if failed == call) {
            return Err(EvalExecutionError::ArtifactCollection(format!(
                "collection {call} failed"
            )));
        }
        let contents = if call == 1 {
            b"first snapshot".as_slice()
        } else {
            b"second snapshot".as_slice()
        };
        Ok(Box::new(io::Cursor::new(test_tar_archive(
            "result.txt",
            contents,
        ))))
    }

    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.record_deadline("remove", request.deadline());
        let call = self.removals.get() + 1;
        self.removals.set(call);
        self.removal_arguments
            .borrow_mut()
            .push(request.public_arguments().to_vec());
        self.events.borrow_mut().push(format!(
            "remove:{}",
            request.public_arguments().last().unwrap()
        ));
        if self.fail_first_removal && call == 1 {
            Err(EvalExecutionError::ProcessFailure(
                "first removal failed".to_owned(),
            ))
        } else {
            Ok(())
        }
    }
}

#[test]
fn docker_execution_uses_one_imported_source_materialization_and_releases_it() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = multi_step_task_root(&temporary, true);
    fs::create_dir(task_root.join("environment/empty")).unwrap();
    fs::write(
        task_root.join("environment/context.txt"),
        "original context\n",
    )
    .unwrap();
    fs::write(task_root.join("environment/helper.sh"), "#!/bin/sh\n").unwrap();
    fs::create_dir(task_root.join("tests/empty")).unwrap();
    fs::write(task_root.join("tests/helper.sh"), "original root helper\n").unwrap();
    fs::create_dir(task_root.join("steps/two/tests/empty")).unwrap();
    fs::write(
        task_root.join("steps/two/tests/helper.sh"),
        "original step helper\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        for helper in [
            "environment/helper.sh",
            "tests/helper.sh",
            "steps/two/tests/helper.sh",
        ] {
            fs::set_permissions(task_root.join(helper), fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    fs::remove_dir_all(&task_root).unwrap();
    let recipe = HarborSandboxRecipe::new(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "/work",
    )
    .unwrap();

    for failure in [None, Some(StepFailure::Agent(1))] {
        let runtime = StepRecordingRuntime::observing_source_snapshot(failure);
        let result = DockerProcessSandbox::new().execute_multi_step_with_runtime(
            &runtime,
            &recipe,
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        );
        if failure.is_some() {
            assert!(matches!(result, Err(EvalExecutionError::ProcessFailure(_))));
        } else {
            assert_eq!(result.unwrap().steps.len(), 2);
        }
        let observed = runtime.observed_source_roots.into_inner();
        assert!(!observed.is_empty());
        assert!(observed.iter().all(|root| root == &observed[0]));
        assert!(!observed[0].exists());
    }
}

/// The host source of the writable workspace bind in a `docker create` argv.
///
/// The provider binds the workspace as a fail-closed `--mount type=bind`;
/// the readonly command-authority mount is not a workspace. A
/// `--volume host:target` bind is also recognized, so a switch to
/// `--volume` remains visible to every "mounts no workspace" check.
fn workspace_bind_source(arguments: &[String]) -> Option<String> {
    arguments
        .windows(2)
        .find_map(|pair| match pair[0].as_str() {
            "--volume" | "-v" => Some(
                pair[1]
                    .split_once(':')
                    .map_or_else(|| pair[1].clone(), |(host, _)| host.to_owned()),
            ),
            "--mount"
                if !pair[1]
                    .split(',')
                    .any(|field| field == "readonly" || field == "ro") =>
            {
                let fields = pair[1].split(',').collect::<Vec<_>>();
                fields.contains(&"type=bind").then(|| {
                    fields
                        .iter()
                        .find_map(|field| field.strip_prefix("source="))
                        .expect("a bind mount names its source")
                        .to_owned()
                })
            }
            _ => None,
        })
}

/// The workspace parser behind every `RecordedCreate::workspace` assertion
/// must see a writable workspace bind in either syntax and must not mistake
/// the readonly authority mount for one; otherwise "the verifier mounts no
/// workspace" would hold vacuously.
#[test]
fn workspace_bind_source_detects_writable_binds_and_ignores_readonly_authority() {
    let argv = |values: &[&str]| {
        values
            .iter()
            .map(|value| (*value).to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        workspace_bind_source(&argv(&[
            "create",
            "--mount",
            "type=bind,source=/tmp/.tmpA/work/.aiperf-command-authority-source,target=/aiperf-command-authority,readonly",
            "--mount",
            "type=bind,source=/tmp/.tmpA/work,target=/work",
        ])),
        Some("/tmp/.tmpA/work".to_owned())
    );
    assert_eq!(
        workspace_bind_source(&argv(&["create", "--volume", "/tmp/.tmpB/work:/work"])),
        Some("/tmp/.tmpB/work".to_owned())
    );
    assert_eq!(
        workspace_bind_source(&argv(&[
            "create",
            "--mount",
            "type=bind,source=/tmp/.tmpC/work/.aiperf-command-authority-source,target=/aiperf-command-authority,readonly",
            "--tmpfs",
            "/work/.aiperf-command-authority-source:ro,nosuid,nodev,noexec,size=4096",
        ])),
        None
    );
    assert_eq!(
        workspace_bind_source(&argv(&["create", "--network", "none"])),
        None
    );
}

fn argument_after<'a>(arguments: &'a [String], flag: &str) -> &'a str {
    arguments
        .windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].as_str())
        .unwrap_or("")
}

fn test_tar_archive(path: &str, contents: &[u8]) -> Vec<u8> {
    let mut header = [0_u8; 512];
    header[..path.len()].copy_from_slice(path.as_bytes());
    header[100..108].copy_from_slice(b"0000644\0");
    header[108..116].copy_from_slice(b"0000000\0");
    header[116..124].copy_from_slice(b"0000000\0");
    let size = format!("{:011o}\0", contents.len());
    header[124..136].copy_from_slice(size.as_bytes());
    header[136..148].copy_from_slice(b"00000000000\0");
    header[148..156].fill(b' ');
    header[156] = b'0';
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    let checksum = header.iter().map(|byte| u32::from(*byte)).sum::<u32>();
    header[148..156].copy_from_slice(format!("{checksum:06o}\0 ").as_bytes());
    let mut archive = header.to_vec();
    archive.extend_from_slice(contents);
    archive.resize(archive.len().next_multiple_of(512) + 1024, 0);
    archive
}

fn docker_runtime_test_lock() -> MutexGuard<'static, ()> {
    DOCKER_RUNTIME_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn docker_resource_names() -> (BTreeSet<String>, BTreeSet<String>) {
    let containers = Command::new("docker")
        .args(["container", "ls", "--all", "--format", "{{.Names}}"])
        .output()
        .expect("inspect Docker containers");
    assert!(
        containers.status.success(),
        "docker container listing failed: {}",
        String::from_utf8_lossy(&containers.stderr)
    );
    let volumes = Command::new("docker")
        .args(["volume", "ls", "--quiet"])
        .output()
        .expect("inspect Docker volumes");
    assert!(
        volumes.status.success(),
        "docker volume listing failed: {}",
        String::from_utf8_lossy(&volumes.stderr)
    );
    (
        String::from_utf8(containers.stdout)
            .unwrap()
            .lines()
            .filter(|name| name.starts_with("aiperf-eval-"))
            .map(str::to_owned)
            .collect(),
        String::from_utf8(volumes.stdout)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect(),
    )
}

fn multi_step_volume_task_root(
    temporary: &tempfile::TempDir,
    has_verifier_timeout: bool,
) -> std::path::PathBuf {
    let task_root = multi_step_task_root(temporary, true);
    let agent_timeout = if has_verifier_timeout {
        "[steps.agent]\ntimeout_sec = 5\n"
    } else {
        ""
    };
    let verifier_timeout = if has_verifier_timeout {
        "timeout_sec = 1\n"
    } else {
        ""
    };
    fs::write(
        task_root.join("task.toml"),
        format!(
            r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
artifacts = ["/aiperf-eval-artifacts/result.txt"]

[task]
name = "example/multi-step-volume-workdir"

[[steps]]
name = "one"
{agent_timeout}
[steps.verifier]
environment_mode = "separate"
{verifier_timeout}
[[steps]]
name = "two"
{agent_timeout}
[steps.verifier]
environment_mode = "separate"
{verifier_timeout}"#,
        ),
    )
    .unwrap();
    fs::write(
        task_root.join("environment/Dockerfile"),
        "FROM alpine:3.20\nRUN mkdir -p /logs/verifier /aiperf-eval-artifacts && printf image-sentinel > /aiperf-eval-artifacts/image.txt\nWORKDIR /aiperf-eval-artifacts\nVOLUME /aiperf-eval-artifacts\n",
    )
    .unwrap();
    let verifier = if has_verifier_timeout {
        "sleep 2\n"
    } else {
        "test \"$(cat image.txt)\" = image-sentinel\ntest \"$(cat result.txt)\" = agent-artifact\nprintf '{\"reward\":1.0}' > /logs/verifier/reward.json\n"
    };
    fs::write(task_root.join("tests/test.sh"), verifier).unwrap();
    fs::write(task_root.join("steps/two/tests/test.sh"), verifier).unwrap();
    task_root
}

fn run_multi_step_volume_task(
    temporary: &tempfile::TempDir,
    has_verifier_timeout: bool,
) -> Result<crate::execution::MultiStepExecutionResult, EvalExecutionError> {
    let task_root = multi_step_volume_task_root(temporary, has_verifier_timeout);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let recipe = HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
    )
    .unwrap();
    DockerProcessSandbox::new().execute_multi_step(
        &recipe,
        &imported.package,
        &[
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            "printf agent-artifact > result.txt".to_owned(),
        ],
    )
}

fn multi_step_task_root(
    temporary: &tempfile::TempDir,
    has_separate_verifiers: bool,
) -> std::path::PathBuf {
    let task_root = temporary.path().join("multi-step-task");
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::create_dir_all(task_root.join("steps/one")).unwrap();
    fs::create_dir_all(task_root.join("steps/two/tests")).unwrap();
    let verifier = if has_separate_verifiers {
        "\n[steps.verifier]\nenvironment_mode = \"separate\"\n"
    } else {
        ""
    };
    fs::write(
        task_root.join("task.toml"),
        format!(
            r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
artifacts = ["/work/result.txt"]

[task]
name = "example/multi-step-runtime"

[[steps]]
name = "one"
{verifier}
[[steps]]
name = "two"
{verifier}"#,
        ),
    )
    .unwrap();
    fs::write(task_root.join("instruction.md"), "Top-level instruction.\n").unwrap();
    fs::write(task_root.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    fs::write(task_root.join("tests/test.sh"), "exit 0\n").unwrap();
    fs::write(
        task_root.join("steps/one/instruction.md"),
        "First instruction.\n",
    )
    .unwrap();
    fs::write(
        task_root.join("steps/two/instruction.md"),
        "Second instruction.\n",
    )
    .unwrap();
    fs::write(task_root.join("steps/two/tests/test.sh"), "exit 0\n").unwrap();
    task_root
}

fn standard_task_root(temporary: &tempfile::TempDir, manifest_suffix: &str) -> std::path::PathBuf {
    let task_root = temporary.path().join("task");
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::write(
        task_root.join("task.toml"),
        format!("schema_version = \"1.0\"\n\n[task]\nname = \"example/task\"\n\n{manifest_suffix}"),
    )
    .unwrap();
    fs::write(task_root.join("instruction.md"), "Do work.\n").unwrap();
    fs::write(task_root.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    fs::write(task_root.join("tests/test.sh"), "exit 0\n").unwrap();
    task_root
}

fn native_graph_task_root(temporary: &tempfile::TempDir) -> std::path::PathBuf {
    let task_root = temporary.path().join("native-graph-task");
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::create_dir_all(task_root.join("tools")).unwrap();
    fs::write(task_root.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    fs::write(task_root.join("instruction.md"), "Do work.\n").unwrap();
    fs::write(task_root.join("tests/test.sh"), "exit 0\n").unwrap();
    fs::write(
        task_root.join("task.toml"),
        r#"schema_version = "1.1"

[task]
name = "example/native-graph-docker-authority"

[native_graph]
profile = "native_graph"
program = "agent_graph.json"
model_bindings = "models.toml"
adapter_manifest = "adapters.toml"
"#,
    )
    .unwrap();
    fs::write(
        task_root.join("agent_graph.json"),
        r#"{
  "schema_version": "1.0",
  "trace_id": "authority",
  "stage_bound": 1,
  "channels": { "output": { "type": "text", "reducer": "overwrite" } },
  "nodes": [{ "id": "model", "kind": "model", "binding": "primary", "output": "output" }],
  "edges": [{ "source": "START", "target": "model" }, { "source": "model", "target": "END" }],
  "terminal_outputs": ["output"]
}"#,
    )
    .unwrap();
    fs::write(
        task_root.join("models.toml"),
        r#"[[model_bindings]]
id = "primary"
endpoint_profile_id = "provider-default"
endpoint_factory_id = "chat"
transport_factory_id = "http"
model = "example-model"
urls = ["https://provider.example/v1"]
streaming = true
request_timeout_ms = 30000
capture = "metadata"

[model_bindings.tokenizer]
type = "local"
name = "builtin"
revision = "main"
apply_chat_template = true

[model_bindings.generation]
"#,
    )
    .unwrap();
    fs::write(
        task_root.join("adapters.toml"),
        r#"[[adapters]]
id = "tool-adapter"
role = "tool"
argv = ["tools/adapter.sh"]
executable = "tools/adapter.sh"
"#,
    )
    .unwrap();
    fs::write(task_root.join("tools/adapter.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    task_root
}

fn external_driver_task_root(
    temporary: &tempfile::TempDir,
    manifest_suffix: &str,
) -> std::path::PathBuf {
    let task_root = temporary.path().join("external-driver-task");
    fs::create_dir_all(task_root.join("environment")).unwrap();
    fs::create_dir_all(task_root.join("tests")).unwrap();
    fs::create_dir_all(task_root.join("tools")).unwrap();
    fs::write(task_root.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    fs::write(task_root.join("instruction.md"), "Do external work.\n").unwrap();
    fs::write(task_root.join("tests/test.sh"), "exit 0\n").unwrap();
    fs::write(
        task_root.join("task.toml"),
        format!(
            r#"schema_version = "1.1"
artifacts = ["/work/result.txt"]

[task]
name = "example/external-driver-docker-authority"

[native_graph]
profile = "externally_driven"
adapter_manifest = "adapters.toml"
driver = "driver-adapter"
external_driver_factory_id = "fixture"

{verifier_config}{manifest_suffix}"#,
            verifier_config = if manifest_suffix.contains("[verifier]") {
                ""
            } else {
                "[verifier]\nenvironment_mode = \"separate\"\n\n"
            },
        ),
    )
    .unwrap();
    fs::write(
        task_root.join("adapters.toml"),
        r#"[[adapters]]
id = "driver-adapter"
role = "driver"
argv = ["tools/driver.sh"]
executable = "tools/driver.sh"
"#,
    )
    .unwrap();
    fs::write(task_root.join("tools/driver.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    task_root
}

fn external_driver_compose_task_root(
    temporary: &tempfile::TempDir,
    manifest_suffix: &str,
) -> PathBuf {
    let task_root = external_driver_task_root(temporary, manifest_suffix);
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  helper:\n    image: helper:fixture\n",
    )
    .unwrap();
    task_root
}

fn external_driver_allowlist_compose_task_root(temporary: &tempfile::TempDir) -> PathBuf {
    external_driver_compose_task_root(
        temporary,
        r#"[environment]
network = "allowlist"
allowed_hosts = ["service.example"]

[agent]
network = "allowlist"
allowed_hosts = ["service.example"]

[verifier]
environment_mode = "separate"
network = "no-network"

[verifier.environment]
network = "no-network"
"#,
    )
}

fn resolve_docker_driver_trial(imported: crate::source::import::ImportedTask) -> ResolvedTrial {
    resolve_docker_driver_trial_for_run(imported, b"external-driver-docker-run")
}

fn resolve_docker_driver_trial_for_run(
    imported: crate::source::import::ImportedTask,
    run: &[u8],
) -> ResolvedTrial {
    resolve_docker_driver_trial_for_run_with_budget(imported, run, 30.0)
}

fn resolve_docker_driver_trial_for_run_with_budget(
    imported: crate::source::import::ImportedTask,
    run: &[u8],
    execution_seconds: f64,
) -> ResolvedTrial {
    let trial = TrialDefinition::new(
        imported.task.clone(),
        AgentVariantRef::new("external-driver").unwrap(),
        ModelIdentity::new("compatibility", "opaque-driver").unwrap(),
        7,
        PolicyIdentity::new(ArtifactDigest::from_bytes(b"external-policy")),
        TrialLimits::new(execution_seconds, 30.0).unwrap(),
        ArtifactDigest::from_bytes(b"external-environment"),
        ArtifactDigest::from_bytes(b"external-verifier"),
        RuntimeIdentity::new("external-compatibility").unwrap(),
    )
    .unwrap();
    NativeGraphSuiteManifest::new(vec![
        SuiteEntrySpec::from_imported(
            imported,
            trial,
            NonZeroUsize::new(1).unwrap(),
            ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap()
    .resolve(EvalRunId::new(ArtifactDigest::from_bytes(run)))
    .unwrap()
    .trials()
    .first()
    .unwrap()
    .clone()
}

fn external_driver_deadlines() -> AdapterLifecycleDeadlines {
    AdapterLifecycleDeadlines::new(
        Duration::from_secs(1),
        Duration::from_secs(1),
        Duration::from_secs(1),
        Duration::from_secs(1),
        Duration::from_secs(1),
        Duration::from_secs(1),
        Duration::from_secs(1),
    )
    .unwrap()
}

struct PreparedDriverFixture;

#[async_trait(?Send)]
impl PreparedExternalDriver for PreparedDriverFixture {
    async fn run(
        &mut self,
        session: &mut dyn ExternalDriverSession,
    ) -> Result<ExternalTerminalReceipt, ExternalDriverError> {
        session.request_terminal().await
    }
}

struct RecordingExternalDriverFactory {
    prepare_calls: Arc<AtomicUsize>,
}

impl NativeGraphExternalDriverFactory for RecordingExternalDriverFactory {
    fn id(&self) -> &str {
        "fixture"
    }

    fn prepare_driver(
        &self,
        _: &NativeGraphPackagePlan,
        _: &ResolvedTrial,
    ) -> Result<Box<dyn PreparedExternalDriver>, ExternalDriverError> {
        self.prepare_calls.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(PreparedDriverFixture))
    }
}

fn prepare_external_driver(
    imported: &crate::source::import::ImportedTask,
    trial: &ResolvedTrial,
) -> PreparedExternalDriverCapability {
    RecordingExternalDriverFactory {
        prepare_calls: Arc::new(AtomicUsize::new(0)),
    }
    .prepare(&imported.package, trial)
    .unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn external_driver_authorization_is_prepared_before_build_and_spawns_only_declared_secret_free_argv()
 {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = external_driver_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());
    let events = Rc::new(RefCell::new(Vec::new()));
    let requests = Rc::new(RefCell::new(Vec::new()));
    let runtime = LegacyRuntime {
        events: Rc::clone(&events),
        external_driver_spawn_executor: Some(Rc::new(RecordingExternalDriverSpawnExecutor {
            events: Rc::clone(&events),
            requests: Rc::clone(&requests),
        })),
        ..LegacyRuntime::default()
    };
    let prepare_calls = Arc::new(AtomicUsize::new(0));
    let factory = RecordingExternalDriverFactory {
        prepare_calls: Arc::clone(&prepare_calls),
    };
    let prepared = factory
        .prepare(&imported.package, &trial)
        .expect("factory preparation seals the exact package, adapter, and trial");
    assert_eq!(prepare_calls.load(Ordering::Relaxed), 1);

    let launch = DockerProcessSandbox::new()
        .prepare_external_driver_spawn_with_runtime(
            &runtime,
            &imported.package,
            &trial,
            imported.package.execution_plan(),
            Some(prepared),
            "external-driver-task-container",
            ComposeProjectId::new("aiperf-external-driver").unwrap(),
            external_driver_deadlines(),
        )
        .expect("the exact external Driver launch is authorized before provisioning");

    assert_eq!(runtime.native_graph_secret_provider_calls.get(), 0);
    runtime
        .build(&DockerBuildRequest::new(["build"]))
        .expect("fixture build succeeds");
    let started = launch
        .start(external_driver_deadlines())
        .expect("authorized spawn begins once");
    assert_eq!(
        requests.borrow().as_slice(),
        &[(
            "external-driver-task-container".to_owned(),
            vec!["/tools/driver.sh".to_owned()],
            BTreeMap::new(),
            external_driver_deadlines(),
        )]
    );
    assert_eq!(
        events.borrow().as_slice(),
        ["external-driver-spawner", "build", "adapter-spawn",]
    );
    tokio::task::LocalSet::new()
        .run_until(async move {
            drop(started);
            tokio::task::yield_now().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_started_external_driver_confirms_cancel_and_reap_once() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = external_driver_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());
    let events = Rc::new(RefCell::new(Vec::new()));
    let runtime = LegacyRuntime {
        events: Rc::clone(&events),
        external_driver_spawn_executor: Some(Rc::new(RecordingExternalDriverSpawnExecutor {
            events: Rc::clone(&events),
            requests: Rc::new(RefCell::new(Vec::new())),
        })),
        ..LegacyRuntime::default()
    };
    let launch = DockerProcessSandbox::new()
        .prepare_external_driver_spawn_with_runtime(
            &runtime,
            &imported.package,
            &trial,
            imported.package.execution_plan(),
            Some(prepare_external_driver(&imported, &trial)),
            "external-driver-task-container",
            ComposeProjectId::new("aiperf-external-driver").unwrap(),
            external_driver_deadlines(),
        )
        .unwrap();

    let cleanup_events = Rc::clone(&events);
    tokio::task::LocalSet::new()
        .run_until(async move {
            let started = launch.start(external_driver_deadlines()).unwrap();
            drop(started);
            for _ in 0..1_024 {
                if cleanup_events
                    .borrow()
                    .iter()
                    .any(|event| event == "client-reap")
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await;

    assert_eq!(
        events.borrow().as_slice(),
        [
            "external-driver-spawner",
            "adapter-spawn",
            "client-cancel",
            "client-reap"
        ]
    );
}

#[test]
fn external_driver_missing_spawner_refuses_before_docker_create() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = external_driver_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());
    let runtime = LegacyRuntime::default();
    let prepared = prepare_external_driver(&imported, &trial);

    let error = DockerProcessSandbox::new()
        .prepare_external_driver_spawn_with_runtime(
            &runtime,
            &imported.package,
            &trial,
            imported.package.execution_plan(),
            Some(prepared),
            "external-driver-task-container",
            ComposeProjectId::new("aiperf-external-driver").unwrap(),
            external_driver_deadlines(),
        )
        .expect_err("a runtime without the distinct external spawner must fail closed");

    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("external Driver Docker adapter spawn")
    ));
    assert!(runtime.creates.borrow().is_empty());
    assert_eq!(runtime.native_graph_secret_provider_calls.get(), 0);
}

#[test]
fn external_driver_shared_verifier_refuses_before_spawner_or_docker_create() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root =
        external_driver_task_root(&temporary, "[verifier]\nenvironment_mode = \"shared\"\n");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());
    let runtime = LegacyRuntime {
        external_driver_spawn_executor: Some(Rc::new(RecordingExternalDriverSpawnExecutor {
            events: Rc::new(RefCell::new(Vec::new())),
            requests: Rc::new(RefCell::new(Vec::new())),
        })),
        ..LegacyRuntime::default()
    };

    let error = DockerProcessSandbox::new()
        .prepare_external_driver_spawn_with_runtime(
            &runtime,
            &imported.package,
            &trial,
            imported.package.execution_plan(),
            Some(prepare_external_driver(&imported, &trial)),
            "external-driver-task-container",
            ComposeProjectId::new("aiperf-external-driver").unwrap(),
            external_driver_deadlines(),
        )
        .expect_err("a shared verifier cannot be isolated from the external Driver container");

    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("external Driver shared verifier isolation")
    ));
    assert_eq!(runtime.external_driver_spawner_calls.get(), 0);
    assert!(runtime.creates.borrow().is_empty());
}

struct ComposeCapabilityRuntime {
    compose: ComposeSessionRecordingRuntime,
}

impl ComposeCapabilityRuntime {
    fn new() -> Self {
        Self {
            compose: ComposeSessionRecordingRuntime::new(None),
        }
    }
}

impl DockerRuntime for ComposeCapabilityRuntime {
    mock_image_and_verifier_seams!();

    fn capabilities(&self) -> ProviderCapabilities {
        self.compose
            .capabilities()
            .with_no_network()
            .with_allowlist_egress()
    }

    fn compose_runtime(&self) -> Option<&dyn DockerComposeRuntime> {
        Some(&self.compose)
    }

    fn external_driver_spawner(
        &self,
        _: &crate::execution::contracts::DockerAdapterSpawnerRequest,
    ) -> Result<ExternalDriverDockerSpawner, EvalExecutionError> {
        self.compose
            .events
            .borrow_mut()
            .push("external-driver-spawner".to_owned());
        Err(EvalExecutionError::UnsupportedEnforcement(
            "unexpected external Driver spawn",
        ))
    }

    fn build(&self, request: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.compose.build(request)
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.compose.create(request)
    }

    fn start(&self, request: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.compose.start(request)
    }

    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        self.compose.exec(request)
    }

    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        self.compose.copy(request)
    }

    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.compose.remove(request)
    }
}

#[test]
fn external_driver_compose_is_refused_before_spawn() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = external_driver_allowlist_compose_task_root(&temporary);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());
    let runtime = ComposeCapabilityRuntime::new();
    let plan = imported.package.execution_plan();
    preflight_docker(&runtime, plan)
        .expect("static Compose and allowlist capabilities are present");

    let error = DockerProcessSandbox::new()
        .prepare_external_driver_spawn_with_runtime(
            &runtime,
            &imported.package,
            &trial,
            plan,
            Some(prepare_external_driver(&imported, &trial)),
            "external-driver-task-container",
            ComposeProjectId::new("aiperf-external-driver").unwrap(),
            external_driver_deadlines(),
        )
        .expect_err("a Compose plan is refused before any spawn admission");

    assert_eq!(
        error,
        EvalExecutionError::UnsupportedEnforcement("external Driver Compose execution")
    );
    assert!(runtime.compose.events.borrow().is_empty());
    assert!(runtime.compose.creates.borrow().is_empty());
}

#[test]
fn external_driver_compose_producer_refuses_unsafe_static_network_policies() {
    for (name, from, to, expected) in [
        (
            "empty allowlist",
            "allowed_hosts = [\"service.example\"]",
            "allowed_hosts = []",
            "allowed_hosts must not be empty",
        ),
        (
            "wrong task policy",
            "[environment]\nnetwork = \"allowlist\"\nallowed_hosts = [\"service.example\"]",
            "[environment]\nnetwork = \"no-network\"",
            "Compose tasks require",
        ),
        (
            "mismatched agent allowlist",
            "[agent]\nnetwork = \"allowlist\"\nallowed_hosts = [\"service.example\"]",
            "[agent]\nnetwork = \"allowlist\"\nallowed_hosts = [\"other.example\"]",
            "Compose tasks require",
        ),
        (
            "shared verifier",
            "[verifier]\nenvironment_mode = \"separate\"\nnetwork = \"no-network\"\n\n[verifier.environment]\nnetwork = \"no-network\"",
            "[verifier]\nenvironment_mode = \"shared\"\nnetwork = \"no-network\"",
            "Compose tasks require",
        ),
        (
            "verifier phase public",
            "[verifier]\nenvironment_mode = \"separate\"\nnetwork = \"no-network\"",
            "[verifier]\nenvironment_mode = \"separate\"\nnetwork = \"public\"",
            "Compose tasks require",
        ),
        (
            "verifier environment public",
            "[verifier.environment]\nnetwork = \"no-network\"",
            "[verifier.environment]\nnetwork = \"public\"",
            "Compose tasks require",
        ),
    ] {
        let temporary = tempfile::tempdir().unwrap();
        let task_root = external_driver_allowlist_compose_task_root(&temporary);
        let manifest_path = task_root.join("task.toml");
        let manifest = fs::read_to_string(&manifest_path).unwrap();
        assert!(
            manifest.contains(from),
            "missing mutation anchor for {name}"
        );
        fs::write(&manifest_path, manifest.replacen(from, to, 1)).unwrap();

        let error = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
            .expect_err("unsafe static policy must fail at the producer before runtime admission");
        assert!(error.to_string().contains(expected), "case {name}: {error}");
    }
}

#[test]
fn external_driver_compose_plan_refuses_before_docker_create() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = external_driver_task_root(&temporary, "");
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  helper:\n    image: helper:fixture\n",
    )
    .unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());
    let runtime = LegacyRuntime {
        external_driver_spawn_executor: Some(Rc::new(RecordingExternalDriverSpawnExecutor {
            events: Rc::new(RefCell::new(Vec::new())),
            requests: Rc::new(RefCell::new(Vec::new())),
        })),
        ..LegacyRuntime::default()
    };
    let prepared = prepare_external_driver(&imported, &trial);

    let error = DockerProcessSandbox::new()
        .prepare_external_driver_spawn_with_runtime(
            &runtime,
            &imported.package,
            &trial,
            imported.package.execution_plan(),
            Some(prepared),
            "external-driver-task-container",
            ComposeProjectId::new("aiperf-external-driver").unwrap(),
            external_driver_deadlines(),
        )
        .expect_err("external compatibility does not authorize Compose");

    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("external Driver Compose execution")
    ));
    assert!(runtime.creates.borrow().is_empty());
    assert_eq!(runtime.external_driver_spawner_calls.get(), 0);
}

#[test]
fn external_driver_preflight_refuses_substituted_one_step_compose_and_verifier_plans() {
    let base_temporary = tempfile::tempdir().unwrap();
    let base_root = external_driver_task_root(&base_temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(base_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());

    let one_step_temporary = tempfile::tempdir().unwrap();
    let one_step_root = external_driver_task_root(
        &one_step_temporary,
        "[environment]\nnetwork = \"no-network\"\n\n[agent]\nnetwork = \"no-network\"\n",
    );
    let one_step = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(one_step_root.to_string_lossy()).unwrap())
        .unwrap();

    let compose_temporary = tempfile::tempdir().unwrap();
    let compose_root = external_driver_task_root(&compose_temporary, "");
    fs::write(
        compose_root.join("environment/docker-compose.yaml"),
        "services:\n  helper:\n    image: helper:fixture\n",
    )
    .unwrap();
    let compose = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(compose_root.to_string_lossy()).unwrap())
        .unwrap();

    let verifier_temporary = tempfile::tempdir().unwrap();
    let verifier_root = external_driver_task_root(
        &verifier_temporary,
        "[verifier]\nenvironment_mode = \"shared\"\n",
    );
    let verifier = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(verifier_root.to_string_lossy()).unwrap())
        .unwrap();

    let runtime = LegacyRuntime {
        external_driver_spawn_executor: Some(Rc::new(RecordingExternalDriverSpawnExecutor {
            events: Rc::new(RefCell::new(Vec::new())),
            requests: Rc::new(RefCell::new(Vec::new())),
        })),
        ..LegacyRuntime::default()
    };
    for (name, substituted) in [
        ("one-step", one_step),
        ("Compose", compose),
        ("verifier", verifier),
    ] {
        let error = DockerProcessSandbox::new()
            .prepare_external_driver_spawn_with_runtime(
                &runtime,
                &imported.package,
                &trial,
                substituted.package.execution_plan(),
                Some(prepare_external_driver(&imported, &trial)),
                "external-driver-task-container",
                ComposeProjectId::new("aiperf-external-driver").unwrap(),
                external_driver_deadlines(),
            )
            .expect_err("an independently supplied execution plan must not be authorized");
        assert!(
            matches!(
                error,
                EvalExecutionError::InvalidRecipe("external Driver execution plan")
                    | EvalExecutionError::UnsupportedEnforcement(
                        "external Driver Compose execution"
                    )
                    | EvalExecutionError::UnsupportedEnforcement(
                        "external Driver shared verifier isolation"
                    )
            ),
            "case {name}: {error:?}"
        );
    }

    assert!(runtime.creates.borrow().is_empty());
    assert_eq!(runtime.external_driver_spawner_calls.get(), 0);
}

#[test]
fn external_driver_multi_step_plan_refuses_before_docker_create() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = external_driver_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());
    let multi_step_temporary = tempfile::tempdir().unwrap();
    let multi_step_root = multi_step_task_root(&multi_step_temporary, true);
    let multi_step_imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(multi_step_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = LegacyRuntime {
        external_driver_spawn_executor: Some(Rc::new(RecordingExternalDriverSpawnExecutor {
            events: Rc::new(RefCell::new(Vec::new())),
            requests: Rc::new(RefCell::new(Vec::new())),
        })),
        ..LegacyRuntime::default()
    };
    let prepared = prepare_external_driver(&imported, &trial);

    let error = DockerProcessSandbox::new()
        .prepare_external_driver_spawn_with_runtime(
            &runtime,
            &imported.package,
            &trial,
            multi_step_imported.package.execution_plan(),
            Some(prepared),
            "external-driver-task-container",
            ComposeProjectId::new("aiperf-external-driver").unwrap(),
            external_driver_deadlines(),
        )
        .expect_err("external compatibility does not authorize explicit steps");

    assert!(matches!(error, EvalExecutionError::UnsupportedMultiStep));
    assert!(runtime.creates.borrow().is_empty());
    assert_eq!(runtime.external_driver_spawner_calls.get(), 0);
}

#[test]
fn external_driver_missing_prepared_driver_refuses_before_docker_create() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = external_driver_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());
    let runtime = LegacyRuntime {
        external_driver_spawn_executor: Some(Rc::new(RecordingExternalDriverSpawnExecutor {
            events: Rc::new(RefCell::new(Vec::new())),
            requests: Rc::new(RefCell::new(Vec::new())),
        })),
        ..LegacyRuntime::default()
    };

    let error = DockerProcessSandbox::new()
        .prepare_external_driver_spawn_with_runtime(
            &runtime,
            &imported.package,
            &trial,
            imported.package.execution_plan(),
            None,
            "external-driver-task-container",
            ComposeProjectId::new("aiperf-external-driver").unwrap(),
            external_driver_deadlines(),
        )
        .expect_err("external compatibility requires completed driver preparation");

    assert!(matches!(
        error,
        EvalExecutionError::InvalidRecipe("prepared external Driver")
    ));
    assert!(runtime.creates.borrow().is_empty());
    assert_eq!(runtime.external_driver_spawner_calls.get(), 0);
}

#[test]
fn external_driver_mismatched_resolved_trial_refuses_before_docker_create() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = external_driver_task_root(&temporary, "");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let trial = resolve_docker_driver_trial(imported.clone());
    let foreign_trial =
        resolve_docker_driver_trial_for_run(imported.clone(), b"substituted-resolved-trial");
    let runtime = LegacyRuntime {
        external_driver_spawn_executor: Some(Rc::new(RecordingExternalDriverSpawnExecutor {
            events: Rc::new(RefCell::new(Vec::new())),
            requests: Rc::new(RefCell::new(Vec::new())),
        })),
        ..LegacyRuntime::default()
    };
    let prepared = prepare_external_driver(&imported, &trial);
    assert_eq!(prepared.validate_for(&imported.package, &trial), Ok(()));
    assert_eq!(
        prepared.validate_for(&imported.package, &foreign_trial),
        Err(crate::execution::contracts::external_driver::ExternalDriverError::PreparationRejected)
    );

    let error = DockerProcessSandbox::new()
        .prepare_external_driver_spawn_with_runtime(
            &runtime,
            &imported.package,
            &foreign_trial,
            imported.package.execution_plan(),
            Some(prepared),
            "external-driver-task-container",
            ComposeProjectId::new("aiperf-external-driver").unwrap(),
            external_driver_deadlines(),
        )
        .expect_err("a prepared driver cannot substitute another resolved external trial");

    assert!(matches!(
        error,
        EvalExecutionError::InvalidRecipe("prepared external Driver capability")
    ));
    assert!(runtime.creates.borrow().is_empty());
    assert_eq!(runtime.external_driver_spawner_calls.get(), 0);
}
#[test]
fn native_graph_docker_execution_requires_runtime_authorization_before_build() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = native_graph_task_root(&temporary);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = LegacyRuntime::default();

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &HarborSandboxRecipe::for_standard_task(
                "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                None,
            )
            .unwrap(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("native exact profile must be authorized before Docker build");

    assert!(
        matches!(
            error,
            EvalExecutionError::UnsupportedEnforcement("model endpoint isolation")
        ),
        "unexpected preflight result: {error:?}"
    );
    assert!(runtime.events.borrow().is_empty());
}

#[test]
fn native_graph_docker_execution_accepts_the_runtime_resolved_no_egress_proof() {
    let temporary = tempfile::tempdir().unwrap();
    let task_root = native_graph_task_root(&temporary);
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).unwrap())
        .unwrap();
    let runtime = LegacyRuntime {
        native_graph_profile: Some(
            ProviderProfile::new(
                "runtime-no-egress",
                vec![ProviderCapability::ModelEndpointIsolation],
            )
            .unwrap()
            .with_model_endpoint_isolation(ModelEndpointIsolationProof::NoAdapterEgress)
            .unwrap(),
        ),
        ..LegacyRuntime::default()
    };

    let error = DockerProcessSandbox::new()
        .execute_with_runtime(
            &runtime,
            &HarborSandboxRecipe::for_standard_task(
                "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                None,
            )
            .unwrap(),
            &imported.package,
            imported.package.execution_plan(),
            &["agent".to_owned()],
            &FixedSecret,
        )
        .expect_err("fixture reaches the later Docker workdir boundary");
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("container workdir inspection")
    ));
    assert!(runtime.events.borrow().contains(&"build".to_owned()));
}

fn standard_task_with_artifacts(
    temporary: &tempfile::TempDir,
    artifacts: &str,
    manifest_suffix: &str,
) -> std::path::PathBuf {
    let task_root = standard_task_root(temporary, "");
    fs::write(
        task_root.join("task.toml"),
        format!(
            "schema_version = \"1.0\"\nartifacts = {artifacts}\n\n[task]\nname = \"example/artifacts\"\n{manifest_suffix}"
        ),
    )
    .unwrap();
    task_root
}

fn compose_recipe() -> HarborSandboxRecipe {
    HarborSandboxRecipe::for_standard_task(
        "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        Some("/work".to_owned()),
    )
    .unwrap()
}

fn compose_multi_step_task_root(
    temporary: &tempfile::TempDir,
    terminal_sidecar_evidence: bool,
) -> PathBuf {
    let task_root = multi_step_task_root(temporary, true);
    let artifact = if terminal_sidecar_evidence {
        "{ source = \"/var/lib/api/result.txt\", destination = \"result.txt\", service = \"api\" }"
    } else {
        "\"/work/result.txt\""
    };
    fs::write(
        task_root.join("task.toml"),
        format!(
            r#"schema_version = "1.0"
multi_step_reward_strategy = "mean"
artifacts = [{artifact}]

[task]
name = "example/compose-multi-step"

[[steps]]
name = "one"
[steps.verifier]
environment_mode = "separate"

[[steps]]
name = "two"
[steps.verifier]
environment_mode = "separate""#,
        ),
    )
    .unwrap();
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: api:fixture\n",
    )
    .unwrap();
    task_root
}

fn compose_terminal_evidence_task_root(
    temporary: &tempfile::TempDir,
    has_hook: bool,
    has_verifier_timeout: bool,
) -> PathBuf {
    let task_root = standard_task_root(temporary, "");
    let hook = if has_hook {
        "\n[[verifier.collect]]\nservice = \"api\"\ncommand = [\"flush-api\"]\n"
    } else {
        ""
    };
    let verifier_timeout = if has_verifier_timeout {
        "timeout_sec = 1\n[agent]\ntimeout_sec = 1\n"
    } else {
        ""
    };
    fs::write(
        task_root.join("task.toml"),
        format!(
            r#"schema_version = "1.0"
artifacts = [{{ source = "/var/lib/api/result.txt", destination = "result.txt", service = "api" }}]

[task]
name = "example/compose-terminal-evidence"

[verifier]
environment_mode = "separate"
{verifier_timeout}{hook}"#,
        ),
    )
    .unwrap();
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: api:fixture\n",
    )
    .unwrap();
    task_root
}

fn compose_main_evidence_timeout_task_root(temporary: &tempfile::TempDir) -> PathBuf {
    let task_root = standard_task_root(temporary, "");
    fs::write(
        task_root.join("task.toml"),
        r#"schema_version = "1.0"
artifacts = ["/work/result.txt"]

[task]
name = "example/compose-main-timeout"

[agent]
timeout_sec = 1

[verifier]
environment_mode = "separate"
timeout_sec = 1
"#,
    )
    .unwrap();
    fs::write(
        task_root.join("environment/docker-compose.yaml"),
        "services:\n  api:\n    image: api:fixture\n",
    )
    .unwrap();
    task_root
}
