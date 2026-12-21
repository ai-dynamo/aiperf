// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! External Driver spawn contracts: authorization, sessions, supervision, and cleanup.

use crate::execution::contracts::adapter_supervision::{
    AdapterExit, AdapterSpawnRequest, AdapterSpawnTransaction, AdapterSupervisionError,
    AuthorizedExternalDriverSpawn, ExternallyDrivenAdapterAuthorization, StrictSupervisedAdapter,
    SupervisedAdapter, redacted_adapter_stderr_tail,
};
use crate::execution::contracts::external_driver::{
    PreparedExternalDriver, PreparedExternalDriverCapability,
};
use crate::execution::contracts::resolved_trial::ResolvedTrial;

use super::*;

/// Provider-specific process start invoked only after external authorization succeeds.
pub trait ExternalDriverSpawnExecutor {
    /// Starts the one already-authorized external Driver request.
    fn begin_spawn(
        &self,
        request: AuthorizedExternalDriverSpawn,
    ) -> Result<Box<dyn AdapterSpawnTransaction>, AdapterSupervisionError>;
}

/// Typed Docker spawn seam that always enforces the sealed external authorization.
pub struct ExternalDriverDockerSpawner {
    pub(super) container: String,
    executor: Rc<dyn ExternalDriverSpawnExecutor>,
}

impl ExternalDriverDockerSpawner {
    /// Binds a provider executor to the exact labelled task container.
    pub fn new(
        request: &DockerAdapterSpawnerRequest,
        executor: Rc<dyn ExternalDriverSpawnExecutor>,
    ) -> Self {
        Self {
            container: request.container().to_owned(),
            executor,
        }
    }

    fn begin_spawn(
        self,
        authorization: &ExternallyDrivenAdapterAuthorization,
        request: AdapterSpawnRequest,
    ) -> Result<Box<dyn AdapterSpawnTransaction>, AdapterSupervisionError> {
        let request = authorization.authorize_spawn_request(&self.container, request)?;
        self.executor.begin_spawn(request)
    }
}

/// One pre-provisioned external Driver operation with no model or result authority.
pub struct ExternalDriverDockerSpawnOperation {
    prepared_driver: Box<dyn PreparedExternalDriver>,
    authorization: ExternallyDrivenAdapterAuthorization,
    spawner: ExternalDriverDockerSpawner,
}

impl std::fmt::Debug for ExternalDriverDockerSpawnOperation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExternalDriverDockerSpawnOperation")
            .field("has_prepared_driver", &true)
            .field("authorization", &self.authorization)
            .finish_non_exhaustive()
    }
}

impl ExternalDriverDockerSpawnOperation {
    /// Starts the authorized Driver while retaining its exact prepared capability.
    pub fn start(
        self,
        deadlines: crate::execution::contracts::adapter_supervision::AdapterLifecycleDeadlines,
    ) -> Result<StartedExternalDriverDockerSpawn, AdapterSupervisionError> {
        let request = self.authorization.spawn_request_with_deadlines(deadlines)?;
        let transaction = self.spawner.begin_spawn(&self.authorization, request)?;
        Ok(StartedExternalDriverDockerSpawn {
            prepared_driver: Some(self.prepared_driver),
            authorization: self.authorization,
            transaction: Some(transaction),
            adapter: None,
            deadlines,
        })
    }
}

/// Typed, runtime-internal facts about one external Driver session trial.
///
/// Every field is a static enum/boolean the runtime itself observed; no
/// task-influenced bytes are recorded. Used only to name the phase at which an
/// external Driver session stopped making progress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriverSessionTrace {
    /// The exec client was spawned and its process handle obtained.
    pub exec_spawned: bool,
    /// The exec client's stdout reported end-of-stream (the remote exited or
    /// detached its pipe) rather than a deadline.
    pub stdout_eof_observed: bool,
    /// The exec client's process reached a terminal exit status.
    pub exit_status_observed: bool,
    /// The hello frame was written to the child's stdin and flushed.
    pub hello_written: bool,
    /// The exec client's natural exit status code, when the host observed one
    /// after closing stdin (126/127 = exec refused, other nonzero = started
    /// then died). Absent when no natural exit was observed.
    pub exec_exit_status: Option<i32>,
}

impl DriverSessionTrace {
    /// A static, runtime-internal name for the progress facts, for trial
    /// diagnostics. Never task-influenced bytes.
    pub fn as_str(self) -> &'static str {
        match (
            self.exec_spawned,
            self.stdout_eof_observed,
            self.exit_status_observed,
            self.hello_written,
        ) {
            (false, _, _, _) => "exec-never-spawned",
            (true, false, false, false) => "exec-attached-no-eof-no-exit-no-hello",
            (true, false, false, true) => "exec-attached-no-eof-no-exit-hello-flushed",
            (true, true, false, _) => "exec-attached-eof-no-exit",
            (true, _, true, _) => "exec-attached-exit-observed",
        }
    }
}

/// Started external Driver state retaining preparation and launch ownership together.
pub struct StartedExternalDriverDockerSpawn {
    prepared_driver: Option<Box<dyn PreparedExternalDriver>>,
    authorization: ExternallyDrivenAdapterAuthorization,
    transaction: Option<Box<dyn AdapterSpawnTransaction>>,
    adapter: Option<StrictSupervisedAdapter>,
    deadlines: crate::execution::contracts::adapter_supervision::AdapterLifecycleDeadlines,
}

impl std::fmt::Debug for StartedExternalDriverDockerSpawn {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = formatter.debug_struct("StartedExternalDriverDockerSpawn");
        debug
            .field(
                "prepared_driver",
                &self
                    .prepared_driver
                    .as_deref()
                    .map(std::any::type_name_of_val),
            )
            .field("authorization", &self.authorization)
            .field("has_transaction", &self.transaction.is_some());
        debug.field("has_adapter", &self.adapter.is_some());
        debug.finish_non_exhaustive()
    }
}

impl StartedExternalDriverDockerSpawn {
    fn take_cleanup(&mut self) -> Option<ExternalDriverCleanup> {
        ExternalDriverCleanup::new(
            self.adapter
                .take()
                .map(|adapter| Box::new(adapter) as Box<dyn SupervisedAdapter>),
            self.transaction.take(),
            self.deadlines.reap(),
        )
    }
}

struct ExternalDriverCleanup {
    adapter: Option<Box<dyn SupervisedAdapter>>,
    transaction: Option<Box<dyn AdapterSpawnTransaction>>,
    startup_abort_deadline: Duration,
}

impl ExternalDriverCleanup {
    fn new(
        adapter: Option<Box<dyn SupervisedAdapter>>,
        transaction: Option<Box<dyn AdapterSpawnTransaction>>,
        startup_abort_deadline: Duration,
    ) -> Option<Self> {
        if adapter.is_none() && transaction.is_none() {
            return None;
        }
        Some(Self {
            adapter,
            transaction,
            startup_abort_deadline,
        })
    }

    async fn run(mut self) -> Result<AdapterExit, AdapterSupervisionError> {
        if let Some(mut adapter) = self.adapter.take() {
            let outcome = adapter.cancel_and_reap(CancelReason::HostShutdown).await;
            return match outcome {
                Ok(exit) => Ok(exit),
                Err(error) => {
                    // The bounded, already-captured stderr tail names the
                    // cause a redacted category cannot (e.g. a driver that
                    // hung or faulted inside its task container).
                    let tail = redacted_adapter_stderr_tail(adapter.as_mut(), 4096).await;
                    Err(match tail {
                        Some(tail) => AdapterSupervisionError::Process(format!(
                            "{error}; driver stderr (redacted): {tail}"
                        )),
                        None => error,
                    })
                }
            };
        }
        let mut transaction = self
            .transaction
            .take()
            .ok_or(AdapterSupervisionError::AlreadyReaped)?;
        let result = transaction.abort(self.startup_abort_deadline).await;
        if result.is_err() {
            transaction.fence();
        }
        result.map(|()| AdapterExit::Reaped)
    }

    fn spawn(self) -> tokio::sync::oneshot::Receiver<Result<AdapterExit, AdapterSupervisionError>> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        tokio::task::spawn_local(async move {
            let _ = sender.send(self.run().await);
        });
        receiver
    }

    fn schedule(self) {
        drop(self.spawn());
    }
}

impl Drop for ExternalDriverCleanup {
    fn drop(&mut self) {
        if let Some(transaction) = self.transaction.as_deref_mut() {
            transaction.fence();
        }
    }
}

impl Drop for StartedExternalDriverDockerSpawn {
    fn drop(&mut self) {
        if let Some(cleanup) = self.take_cleanup() {
            cleanup.schedule();
        }
    }
}

// All parameters are required; a builder struct would add more complexity than it removes.
#[allow(clippy::too_many_arguments)]
pub fn prepare_external_driver_spawn(
    runtime: &dyn DockerRuntime,
    package: &HarborTaskPackage,
    trial: &ResolvedTrial,
    plan: &BenchmarkExecutionPlan,
    prepared_driver: Option<PreparedExternalDriverCapability>,
    container: &str,
    project: ComposeProjectId,
    driver_environment: BTreeMap<String, String>,
    deadlines: crate::execution::contracts::adapter_supervision::AdapterLifecycleDeadlines,
) -> Result<ExternalDriverDockerSpawnOperation, EvalExecutionError> {
    if plan.is_multi_step() || package.execution_plan().is_multi_step() {
        return Err(EvalExecutionError::UnsupportedMultiStep);
    }
    if plan.compose().is_some() || package.execution_plan().compose().is_some() {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "external Driver Compose execution",
        ));
    }
    if plan.verifier().mode() != crate::model::wire::verifier::VerifierMode::Separate
        || package.execution_plan().verifier().mode()
            != crate::model::wire::verifier::VerifierMode::Separate
    {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "external Driver shared verifier isolation",
        ));
    }
    let prepared_driver = prepared_driver.ok_or(EvalExecutionError::InvalidRecipe(
        "prepared external Driver",
    ))?;
    if !package.is_standard_directory()
        || package.execution_plan() != plan
        || trial.package().execution_plan() != plan
    {
        return Err(EvalExecutionError::InvalidRecipe(
            "external Driver execution plan",
        ));
    }
    preflight_docker(runtime, plan)?;
    let prepared_driver = prepared_driver
        .into_driver_for(package, trial)
        .map_err(|_| EvalExecutionError::InvalidRecipe("prepared external Driver capability"))?;
    let authorization = ExternallyDrivenAdapterAuthorization::resolve_with_environment(
        package,
        trial,
        container,
        driver_environment,
        deadlines,
    )?;
    let spawner_request = DockerAdapterSpawnerRequest::new(container, project)?;
    let spawner = runtime.external_driver_spawner(&spawner_request)?;
    Ok(ExternalDriverDockerSpawnOperation {
        prepared_driver,
        authorization,
        spawner,
    })
}
