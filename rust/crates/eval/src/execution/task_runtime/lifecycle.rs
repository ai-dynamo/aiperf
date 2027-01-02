// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Guard/reaper composition and cancellation-shielded task opens.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Duration,
};

#[cfg(test)]
use crate::model::wire::task::runtime::TaskCommandContext;
use crate::model::wire::task::runtime::{
    OwnedTaskIdentity, TargetObservation, TaskRuntimeError, validate_resource_observation,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::timeout;
use aiperf_workloads::agent::api::{
    environment::{
        AgentEnvironment, AgentEnvironmentGuard, EnvironmentError, EnvironmentMetadata,
        EnvironmentOpenContext,
    },
    tool::ToolDispatcher,
};
use async_trait::async_trait;
use tokio::sync::{Notify, oneshot};

use super::{
    LocalBoxFuture, PreparedTaskOpen, TaskAdmissionRequest, TaskMechanism,
    TaskPreparationRetirement, TaskRuntime, TaskWindowOwner, command::TaskLife,
};
#[cfg(all(test, unix))]
use super::{TaskContextRequest, TaskHomePolicy, TaskUserResolution};
use crate::execution::{Deadline, task_custody::recording::TaskResourceCustodyRecorder};

/// Explicit open policy; neither policy silently reinterprets the other's clock.
#[derive(Clone)]
pub enum OpenTaskBudget {
    /// Existing cumulative open allowance, already running before open.
    CurrentV1(Deadline),
    /// Placement wait followed by an independently started provisioning allowance.
    ReadyV2 {
        /// Started after the suite's own capacity reservation, at first create.
        admission_wait: Deadline,
        /// Starts at observed admission (PodScheduled), not API create acknowledgement.
        provision_timeout: Duration,
    },
}
impl OpenTaskBudget {
    fn initial(&self) -> (Deadline, TaskRuntimeError) {
        match self {
            Self::CurrentV1(deadline) => (deadline.clone(), TaskRuntimeError::Deadline),
            Self::ReadyV2 { admission_wait, .. } => {
                (admission_wait.clone(), TaskRuntimeError::AdmissionExhausted)
            }
        }
    }
}

struct OpenDelivery {
    opened: Option<OpenedTask>,
    pending: Option<aiperf_workloads::agent::api::environment::PendingWork>,
}
impl OpenDelivery {
    fn accept(mut self) -> Result<OpenedTask, TaskRuntimeError> {
        self.pending.take();
        self.opened.take().ok_or(TaskRuntimeError::Uncertain)
    }
}
impl Drop for OpenDelivery {
    fn drop(&mut self) {
        if let Some(abandoned) = self.opened.take() {
            let pending = self.pending.take();
            tokio::task::spawn_local(async move {
                let _ = abandoned.guard.close().await;
                drop(pending);
            });
        }
    }
}

struct OpenProgress {
    is_ready_v2: bool,
    stage: RefCell<(Deadline, TaskRuntimeError)>,
    epoch: Cell<u64>,
    changed: Notify,
}
impl OpenProgress {
    fn new(budget: &OpenTaskBudget) -> Self {
        Self {
            is_ready_v2: matches!(budget, OpenTaskBudget::ReadyV2 { .. }),
            stage: RefCell::new(budget.initial()),
            epoch: Cell::new(0),
            changed: Notify::new(),
        }
    }
    fn provision(&self, deadline: Deadline) {
        *self.stage.borrow_mut() = (deadline, TaskRuntimeError::ProvisionExpired);
        self.epoch.set(self.epoch.get().saturating_add(1));
        self.changed.notify_waiters();
    }
    fn observe_admission(
        &self,
        budget: &OpenTaskBudget,
        clock: &Rc<dyn Clock>,
        observed: &TargetObservation,
    ) {
        if self.epoch.get() != 0 || !observed.is_admitted {
            return;
        }
        let OpenTaskBudget::ReadyV2 {
            admission_wait,
            provision_timeout,
        } = budget
        else {
            return;
        };
        if admission_wait.remaining().is_ok() {
            self.provision(Deadline::from_timeout(clock.clone(), *provision_timeout));
        }
    }
    fn provision_deadline(&self) -> Result<Deadline, TaskRuntimeError> {
        let (deadline, expiry) = self.stage.borrow().clone();
        if self.epoch.get() == 0 || expiry != TaskRuntimeError::ProvisionExpired {
            return Err(TaskRuntimeError::Uncertain);
        }
        Ok(deadline)
    }
    async fn receive(
        &self,
        clock: &Rc<dyn Clock>,
        mut receiver: oneshot::Receiver<Result<OpenDelivery, TaskRuntimeError>>,
    ) -> Result<OpenedTask, TaskRuntimeError> {
        loop {
            let changed = self.changed.notified();
            let epoch = self.epoch.get();
            let (deadline, _) = self.stage.borrow().clone();
            let remaining = match deadline.remaining() {
                Ok(remaining) => remaining,
                Err(_) => return self.after_expiry(clock, receiver).await,
            };
            tokio::select! {
                biased;
                result = &mut receiver => return result.map_err(|_| TaskRuntimeError::Uncertain)?.and_then(OpenDelivery::accept),
                _ = changed => {},
                _ = clock.clone().sleep(nanos(remaining)) => {
                    if epoch == self.epoch.get() { return self.after_expiry(clock, receiver).await; }
                },
            }
        }
    }

    async fn after_expiry(
        &self,
        clock: &Rc<dyn Clock>,
        receiver: oneshot::Receiver<Result<OpenDelivery, TaskRuntimeError>>,
    ) -> Result<OpenedTask, TaskRuntimeError> {
        if !self.is_ready_v2 {
            // Preserve observation timing, not a false cleanup claim.
            return Err(TaskRuntimeError::Uncertain);
        }
        // The shielded owner reports an error only after exact guard cleanup.
        // This independent allowance matches the worker/reaper close bound.
        let result = timeout(clock, 60_000_000_000, receiver)
            .await
            .map_err(|_| TaskRuntimeError::Uncertain)?;
        result
            .map_err(|_| TaskRuntimeError::Uncertain)?
            .and_then(OpenDelivery::accept)
    }
}

/// The concrete eval factory; deliberately does not inherit the profile factory.
#[derive(Clone)]
pub struct EvalTaskFactory {
    mechanism: Rc<dyn TaskMechanism>,
    resource_custody: Option<TaskResourceCustodyRecorder>,
}

/// A task handle plus its single existing close owner.
pub struct OpenedTask {
    /// The only owner allowed to close; dropped guards go to the worker reaper.
    pub guard: AgentEnvironmentGuard,
    /// Worker-local operations, invalidated when close begins.
    pub task: Rc<TaskRuntime>,
    /// Private-constructor exact-generation admission evidence.
    pub admission: TaskAdmissionEvidence,
    /// Sole lifecycle capability for fresh execution windows on this resource.
    pub windows: TaskWindowOwner,
}

/// Exact-generation successful readiness evidence, minted only by the factory.
pub struct TaskAdmissionEvidence {
    identity: OwnedTaskIdentity,
}
impl TaskAdmissionEvidence {
    /// The resource generation whose readiness the factory validated.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        &self.identity
    }
}

impl EvalTaskFactory {
    /// Compose one mechanism with the existing guard/reaper lifecycle.
    pub fn new(mechanism: Rc<dyn TaskMechanism>) -> Self {
        Self {
            mechanism,
            resource_custody: None,
        }
    }

    /// Record one original execution's effects without changing its selected mechanism.
    pub fn with_resource_custody(mut self, recorder: TaskResourceCustodyRecorder) -> Self {
        self.resource_custody = Some(recorder);
        self
    }

    /// Prepare without effects; the mechanism admits backend-specific secret policy.
    pub fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        if request.task_id.is_empty()
            || request
                .execution
                .is_some_and(|execution| !execution.is_valid())
        {
            return Err(TaskRuntimeError::Admission);
        }
        if let Some(recorder) = &self.resource_custody {
            recorder.validate_scope(request.execution, request.role)?;
        }
        if let Some(source) = request.source_install {
            if request.topology.is_some() {
                return Err(TaskRuntimeError::Admission);
            }
            source.validate_for(&request.spec.image)?;
        }
        let expected_id = request.task_id.to_owned();
        let expected_role = request.role;
        let inputs = super::TaskWindowInputs {
            user: request.spec.user.clone(),
            cwd: if request.topology.is_some() && request.spec.workdir.is_empty() {
                None
            } else {
                Some(request.spec.workdir.clone())
            },
            environment: request.spec.environment.clone(),
            agent_secret_environment: request.spec.secret_environment.clone(),
            control_redactions: request.spec.secret_environment.values().cloned().collect(),
        };
        inputs.validate(&expected_id)?;
        let topology = request.topology.cloned();
        let source_install = request.source_install.cloned();
        if let Some(topology) = &topology {
            topology.validate()?;
        }
        let mut prepared = self.mechanism.admit(request)?;
        prepared.topology = topology;
        prepared.source_install = source_install;
        prepared.inputs = inputs;
        if prepared.identity.task_id != expected_id || prepared.role != expected_role {
            return Err(TaskRuntimeError::Admission);
        }
        if prepared.topology.is_some() && self.mechanism.startup_plan(&prepared)?.is_none() {
            return Err(TaskRuntimeError::UnsupportedTopology);
        }
        Ok(prepared)
    }

    /// Register custody before create. Caller expiry never abandons an ambiguous
    /// create; the supervisor retains its guard and pending-open registration.
    /// Must run on the worker's LocalSet, just like EnvironmentReaper.
    pub fn open_task<'a>(
        &'a self,
        prepared: &'a PreparedTaskOpen,
        cx: EnvironmentOpenContext<'a>,
        budget: OpenTaskBudget,
    ) -> LocalBoxFuture<'a, Result<OpenedTask, TaskRuntimeError>> {
        let (initial, expiry) = budget.initial();
        if initial.remaining().is_err() {
            return Box::pin(async move { Err(expiry) });
        }
        let pending = cx.reaper.register_pending_work();
        let mechanism = self.mechanism.clone();
        let mut prepared = prepared.clone();
        let recording = self
            .resource_custody
            .clone()
            .map(|recorder| ResourceRecording {
                recorder,
                ordinal: Rc::new(Cell::new(None)),
            });
        let clock = cx.clock.clone();
        let caller_clock = clock.clone();
        let reaper = cx.reaper.clone();
        let label = cx.label.clone();
        let progress = Rc::new(OpenProgress::new(&budget));
        let caller_progress = progress.clone();
        let (mut sender, receiver) = oneshot::channel();
        tokio::task::spawn_local(async move {
            let identity = Rc::new(RefCell::new(prepared.identity.clone()));
            let provider = Rc::new(RefCell::new(prepared.provider.clone()));
            let needs_cleanup = Rc::new(Cell::new(false));
            let mut life = TaskLife::new();
            life.custody_is_faulted = recording
                .as_ref()
                .map(|recording| recording.recorder.fault_flag());
            let life = Rc::new(life);
            let context = EnvironmentOpenContext {
                reaper: &reaper,
                clock: &clock,
                label: &label,
                agent_deadline: None,
            };
            let guard = AgentEnvironmentGuard::new(
                Box::new(TaskEnvironment {
                    mechanism: mechanism.clone(),
                    identity: identity.clone(),
                    provider: provider.clone(),
                    needs_cleanup: needs_cleanup.clone(),
                    recording: recording.clone(),
                    life: life.clone(),
                    clock: clock.clone(),
                    metadata: EnvironmentMetadata {
                        backend_identity: prepared.identity.backend.clone(),
                    },
                }),
                &context,
            );
            let observer = OpenObservation {
                identity: &identity,
                recording: recording.as_ref(),
                progress: &progress,
                budget: &budget,
                clock: &clock,
            };
            let result = async {
                let (deadline, expiry) = budget.initial();
                let scope = recording
                    .as_ref()
                    .map(|recording| recording.recorder.admission_scope())
                    .transpose()?;
                let remaining = deadline.remaining().map_err(|_| expiry)?;
                let qualified = tokio::select! {
                    biased;
                    _ = sender.closed() => return Err(TaskRuntimeError::Closed),
                    result = timeout(&clock, nanos(remaining), mechanism.qualify_preparation(&prepared, scope.as_ref())) => {
                        result.map_err(|_| expiry)??
                    }
                };
                let mut expected = prepared.identity.clone();
                expected.site = qualified.identity.site.clone();
                if qualified.role != prepared.role || qualified.identity != expected {
                    return Err(TaskRuntimeError::Identity);
                }
                // Only the provider binding/site may change. The original factory
                // still owns source, topology, window inputs and credential scope.
                prepared.identity = qualified.identity;
                prepared.provider = qualified.provider;
                *provider.borrow_mut() = prepared.provider.clone();
                *identity.borrow_mut() = prepared.identity.clone();
                if let Some(recording) = &recording {
                    recording.recorder.register_admission(
                        &prepared.identity,
                        prepared.topology.is_some(),
                    )?;
                }
                // Create may have taken effect before its response: retain its
                // owner until it settles, even after the observer disappears.
                let created = create_observed(
                    &mechanism,
                    &prepared,
                    &clock,
                    &budget,
                    &needs_cleanup,
                    &mut sender,
                    recording.as_ref(),
                )
                .await?;
                validate_resource_observation(&prepared.identity, &created.identity)?;
                observer.retain(&created)?;
                let stages = async {
                    let (observed, provision, expiry) = match &budget {
                        OpenTaskBudget::CurrentV1(deadline) => {
                            (created, deadline.clone(), TaskRuntimeError::Deadline)
                        }
                        OpenTaskBudget::ReadyV2 { admission_wait, .. } => {
                            let admitted = wait_for(
                                &mechanism,
                                created,
                                &clock,
                                admission_wait,
                                false,
                                &observer,
                            )
                            .await
                            .map_err(|error| {
                                map_expiry(error, TaskRuntimeError::AdmissionExhausted)
                            })?;
                            let provision = progress.provision_deadline()?;
                            (admitted, provision, TaskRuntimeError::ProvisionExpired)
                        }
                    };
                    let mut ready =
                        wait_for(&mechanism, observed, &clock, &provision, true, &observer)
                            .await
                            .map_err(|error| map_expiry(error, expiry))?;
                    provision.remaining().map_err(|_| expiry)?;
                    if let Some(recording) = &recording {
                        recording.check()?;
                    }
                    // The DinD bootstrap view keeps its own outer identity;
                    // the task runtime shares the guard's cell so a followed
                    // recreate keeps close/cleanup on the live generation.
                    let runtime_identity = if prepared.topology.is_some() {
                        Rc::new(RefCell::new(ready.identity.clone()))
                    } else {
                        identity.clone()
                    };
                    let mut runtime = TaskRuntime::new(
                        mechanism.clone(),
                        prepared.clone(),
                        ready.clone(),
                        None,
                        clock.clone(),
                        reaper.clone(),
                        life.clone(),
                        recording.clone(),
                        runtime_identity,
                    );
                    let (inputs, base) = if prepared.topology.is_some() {
                        (
                            super::TaskWindowInputs::default(),
                            super::command::admission::ContextBase::Startup,
                        )
                    } else {
                        (
                            prepared.inputs.clone(),
                            super::command::admission::ContextBase::Command,
                        )
                    };
                    runtime
                        .admit_window_inputs(inputs, base, &provision)
                        .await
                        .map_err(|error| map_expiry(error, expiry))?;
                    if let Some(source) = &prepared.source_install {
                        source.validate_for(&ready.identity.image)?;
                        provision.remaining().map_err(|_| expiry)?;
                        let context = runtime.command_context()?.clone();
                        // Install only after the actual instance's effective context
                        // is resolved, before readiness is exposed to any caller.
                        runtime
                            .install_source_archive_contents(
                                source.archive.clone(),
                                &context.cwd,
                                &context,
                                &provision,
                            )
                            .await
                            .map_err(|error| map_expiry(error, expiry))?;
                    }
                    let mut bootstrap = None;
                    if let Some(source) = &prepared.topology {
                        // Harbor's root build budget bounds the entire inner
                        // start, independently of the outer infrastructure envelope.
                        let start = Deadline::from_timeout(
                            clock.clone(),
                            source
                                .topology
                                .project
                                .build_timeout()
                                .min(provision.remaining().map_err(|_| expiry)?),
                        );
                        let plan = mechanism
                            .startup_plan(&prepared)?
                            .ok_or(TaskRuntimeError::UnsupportedTopology)?;
                        let outer = ready.identity.clone();
                        let startup = Rc::new(runtime);
                        let (observed, provision) =
                            super::startup::run(&startup, source, plan, &clock, &start).await?;
                        let remaining = provision.remaining().map_err(|_| expiry)?;
                        if let Some(recording) = &recording {
                            recording.check()?;
                        }
                        let activated = timeout(
                            &clock,
                            nanos(remaining),
                            mechanism.activate_service(&prepared, &outer, &observed),
                        )
                        .await
                        .map_err(|_| expiry)??;
                        if !activated.is_ready
                            || !activated.is_admitted
                            || activated.identity.task_id != outer.task_id
                            || activated.identity.backend != outer.backend
                            || activated.identity.site != outer.site
                            || activated.identity.resource != outer.resource
                            || activated.identity.generation != outer.generation
                            || activated.identity.container_generation.is_none()
                            || activated.identity.image.is_empty()
                        {
                            return Err(TaskRuntimeError::Identity);
                        }
                        ready = activated;
                        *identity.borrow_mut() = ready.identity.clone();
                        if let Some(recording) = &recording {
                            recording
                                .recorder
                                .activated(recording.ordinal()?, &ready.identity)?;
                        }
                        if let Some(recording) = &recording {
                            recording.check()?;
                        }
                        runtime = TaskRuntime::new(
                            mechanism.clone(),
                            prepared.clone(),
                            ready.clone(),
                            None,
                            clock.clone(),
                            reaper.clone(),
                            life.clone(),
                            recording.clone(),
                            identity.clone(),
                        );
                        runtime
                            .admit_window_inputs(
                                prepared.inputs.clone(),
                                super::command::admission::ContextBase::Command,
                                &provision,
                            )
                            .await
                            .map_err(|error| map_expiry(error, expiry))?;
                        provision.remaining().map_err(|_| expiry)?;
                        bootstrap = Some(startup);
                    }
                    runtime.command_context()?;
                    provision.remaining().map_err(|_| expiry)?;
                    if let Some(recording) = &recording {
                        recording.check()?;
                    }
                    let admission = TaskAdmissionEvidence {
                        identity: ready.identity.clone(),
                    };
                    let runtime = Rc::new(runtime);
                    if let Some(bootstrap) = bootstrap {
                        runtime.retain_bootstrap(bootstrap);
                    }
                    Ok((runtime, admission))
                };
                tokio::select! {
                    biased;
                    _ = sender.closed() => Err(TaskRuntimeError::Closed),
                    result = stages => result,
                }
            }
            .await;
            match result {
                Ok((task, admission)) => {
                    let delivery = OpenDelivery {
                        opened: Some(OpenedTask {
                            guard,
                            windows: TaskWindowOwner::new(task.clone()),
                            task,
                            admission,
                        }),
                        pending: Some(pending.clone()),
                    };
                    // The delivery envelope shields both failed-send and
                    // delivered-but-unconsumed cancellation windows.
                    let _ = sender.send(Ok(delivery));
                }
                Err(error) => {
                    let cause = match guard.close().await {
                        Err(_) => TaskRuntimeError::Uncertain,
                        Ok(())
                            if error.is_uncertain()
                                && needs_cleanup.get()
                                && recording
                                    .as_ref()
                                    .is_none_or(|recording| !recording.recorder.is_faulted()) =>
                        {
                            TaskRuntimeError::Transport
                        }
                        Ok(()) => error,
                    };
                    let _ = sender.send(Err(cause));
                }
            }
            drop(pending);
        });
        Box::pin(async move { caller_progress.receive(&caller_clock, receiver).await })
    }

    /// Inspect provider-qualified protocol support before task or driver effects.
    pub fn supports_agent_protocol(&self) -> bool {
        self.mechanism.supports_agent_protocol()
    }
}

async fn create_observed(
    mechanism: &Rc<dyn TaskMechanism>,
    prepared: &PreparedTaskOpen,
    clock: &Rc<dyn Clock>,
    budget: &OpenTaskBudget,
    needs_cleanup: &Cell<bool>,
    sender: &mut oneshot::Sender<Result<OpenDelivery, TaskRuntimeError>>,
    recording: Option<&ResourceRecording>,
) -> Result<TargetObservation, TaskRuntimeError> {
    let (deadline, mut expiry) = budget.initial();
    let mut retry_wait = Duration::from_millis(25);
    // Each confirmed throttle can cost three durable provider records. Bound
    // amplification independently of operator-selected admission durations.
    let mut throttled_creates = 0;
    loop {
        if sender.is_closed() {
            return Err(TaskRuntimeError::Closed);
        }
        deadline.remaining().map_err(|_| expiry)?;
        if let Some(recording) = recording {
            let ordinal = recording
                .recorder
                .begin_create(&prepared.identity, prepared.topology.is_some())?;
            recording.ordinal.set(Some(ordinal));
            // The sync itself consumes the original allowance; no provider call
            // follows a closed observer or an expired post-intent check.
            let admission = if sender.is_closed() {
                Err(TaskRuntimeError::Closed)
            } else {
                deadline.remaining().map(|_| ()).map_err(|_| expiry)
            };
            if let Err(error) = admission {
                recording
                    .recorder
                    .create_not_started(ordinal, &prepared.identity.task_id)?;
                return Err(error);
            }
        }
        needs_cleanup.set(true);
        let remaining = deadline.remaining().map_err(|_| expiry)?;
        let result = tokio::select! {
            biased;
            result = mechanism.create(prepared) => result,
            () = clock.clone().sleep(nanos(remaining)) => {
                // The provider call was cancelled before it reported an outcome, so
                // the create is ambiguous, not proof of exhausted placement
                // capacity: guard cleanup must still prove the environment absent.
                tracing::warn!(
                    task_id = %prepared.identity.task_id,
                    expiry = ?expiry,
                    "task create deadline expired; cancelling provider create"
                );
                Err(TaskRuntimeError::Uncertain)
            },
        };
        match result {
            Err(TaskRuntimeError::PermanentCreateRejection) => {
                needs_cleanup.set(false);
                if let Some(recording) = recording {
                    recording
                        .recorder
                        .create_refused(recording.ordinal()?, &prepared.identity.task_id)?;
                }
                return Err(TaskRuntimeError::PermanentCreateRejection);
            }
            Err(
                error @ (TaskRuntimeError::DefiniteCreateRejection
                | TaskRuntimeError::CreateThrottled),
            ) => {
                // Both variants require definite rejection AND exact absence.
                // Throttle exhaustion is infrastructure failure, never a trial
                // exclusion; capacity exhaustion retains its admission policy.
                needs_cleanup.set(false);
                if let Some(recording) = recording {
                    recording
                        .recorder
                        .create_refused(recording.ordinal()?, &prepared.identity.task_id)?;
                }
                if error == TaskRuntimeError::CreateThrottled {
                    throttled_creates += 1;
                    if throttled_creates >= 32 {
                        return Err(error);
                    }
                }
                expiry = if error == TaskRuntimeError::CreateThrottled {
                    TaskRuntimeError::CreateThrottled
                } else {
                    budget.initial().1
                };
                if matches!(budget, OpenTaskBudget::CurrentV1(_))
                    && error == TaskRuntimeError::DefiniteCreateRejection
                {
                    return Err(error);
                }
                let remaining = deadline.remaining().map_err(|_| expiry)?;
                tokio::select! {
                    biased;
                    _ = sender.closed() => return Err(TaskRuntimeError::Closed),
                    _ = clock.clone().sleep(nanos(remaining.min(retry_wait))) => {},
                }
                retry_wait = retry_wait.saturating_mul(2).min(Duration::from_secs(1));
            }
            result => return result,
        }
    }
}

fn map_expiry(error: TaskRuntimeError, expiry: TaskRuntimeError) -> TaskRuntimeError {
    if error == TaskRuntimeError::Deadline {
        expiry
    } else {
        error
    }
}

async fn wait_for(
    mechanism: &Rc<dyn TaskMechanism>,
    mut observed: TargetObservation,
    clock: &Rc<dyn Clock>,
    deadline: &Deadline,
    needs_ready: bool,
    observer: &OpenObservation<'_>,
) -> Result<TargetObservation, TaskRuntimeError> {
    let mut retry_wait = Duration::from_millis(100);
    loop {
        // Admission was timed before its journal sync; a later sync must not
        // restart provisioning or turn that on-time milestone into exclusion.
        if !needs_ready && observed.is_admitted && observer.was_admitted_in_budget() {
            return Ok(observed);
        }
        deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        if observed.is_ready && !observed.is_admitted {
            return Err(TaskRuntimeError::Admission);
        }
        if (needs_ready && observed.is_ready) || (!needs_ready && observed.is_admitted) {
            return Ok(observed);
        }
        let remaining = deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        clock.clone().sleep(nanos(remaining.min(retry_wait))).await;
        retry_wait = retry_wait.saturating_mul(2).min(Duration::from_secs(1));
        let remaining = deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        let next = match timeout(
            clock,
            nanos(remaining),
            mechanism.inspect(&observed.identity),
        )
        .await
        .map_err(|_| TaskRuntimeError::Deadline)?
        {
            Ok(next) => next,
            Err(error) if error == TaskRuntimeError::Transport || error.is_uncertain() => continue,
            Err(error) => return Err(error),
        };
        validate_resource_observation(&observed.identity, &next.identity)?;
        observer.retain(&next)?;
        observed = next;
    }
}

#[derive(Clone)]
pub(super) struct ResourceRecording {
    recorder: TaskResourceCustodyRecorder,
    ordinal: Rc<Cell<Option<u64>>>,
}

impl ResourceRecording {
    fn ordinal(&self) -> Result<u64, TaskRuntimeError> {
        self.ordinal.get().ok_or(TaskRuntimeError::Uncertain)
    }

    /// Commit one followed recreate transition as custody evidence.
    pub(super) fn recreated(
        &self,
        transition: &crate::model::wire::task::runtime::RecreateTransition,
        identity: &OwnedTaskIdentity,
        observed_at_ns: i64,
    ) -> Result<(), TaskRuntimeError> {
        self.recorder
            .recreated(self.ordinal()?, transition, identity, observed_at_ns)
    }

    /// Commit one followed same-generation restart transition as custody evidence.
    pub(super) fn restarted(
        &self,
        identity: &OwnedTaskIdentity,
        transition: &crate::model::wire::task::runtime::RestartTransition,
        observed_at_ns: i64,
    ) -> Result<(), TaskRuntimeError> {
        self.recorder
            .restarted(self.ordinal()?, identity, transition, observed_at_ns)
    }

    fn check(&self) -> Result<(), TaskRuntimeError> {
        if self.recorder.is_faulted() {
            Err(TaskRuntimeError::Uncertain)
        } else {
            Ok(())
        }
    }
}

struct OpenObservation<'a> {
    identity: &'a RefCell<OwnedTaskIdentity>,
    recording: Option<&'a ResourceRecording>,
    progress: &'a OpenProgress,
    budget: &'a OpenTaskBudget,
    clock: &'a Rc<dyn Clock>,
}

impl OpenObservation<'_> {
    fn retain(&self, observed: &TargetObservation) -> Result<(), TaskRuntimeError> {
        // Capture the actual admission milestone before journal sync consumes time.
        self.progress
            .observe_admission(self.budget, self.clock, observed);
        *self.identity.borrow_mut() = observed.identity.clone();
        if let Some(recording) = self.recording {
            recording
                .recorder
                .observed(recording.ordinal()?, &observed.identity)?;
        }
        Ok(())
    }

    fn was_admitted_in_budget(&self) -> bool {
        self.progress.is_ready_v2 && self.progress.epoch.get() != 0
    }
}

struct TaskEnvironment {
    mechanism: Rc<dyn TaskMechanism>,
    identity: Rc<RefCell<OwnedTaskIdentity>>,
    provider: Rc<RefCell<Rc<dyn std::any::Any>>>,
    needs_cleanup: Rc<Cell<bool>>,
    life: Rc<TaskLife>,
    clock: Rc<dyn Clock>,
    metadata: EnvironmentMetadata,
    recording: Option<ResourceRecording>,
}

impl TaskEnvironment {
    fn retire_preparation(&self, identity: &OwnedTaskIdentity) -> Result<(), EnvironmentError> {
        let accounted_prefix = self
            .recording
            .as_ref()
            .map(|recording| {
                recording
                    .recorder
                    .terminal_preparation_prefix(identity, recording.ordinal.get())
            })
            .transpose()
            .map_err(|_| {
                EnvironmentError::Close("task resource custody recording failed".into())
            })?;
        let provider = self.provider.borrow().clone();
        self.mechanism
            .retire_preparation(TaskPreparationRetirement {
                identity: identity.clone(),
                provider,
                _accounted_prefix: accounted_prefix,
            })
            .map_err(|_| {
                EnvironmentError::Close("task preparation memory retirement failed".into())
            })
    }
}

#[async_trait(?Send)]
impl AgentEnvironment for TaskEnvironment {
    fn tool_dispatcher(&self) -> Option<Rc<dyn ToolDispatcher>> {
        None
    }
    fn metadata(&self) -> &EnvironmentMetadata {
        &self.metadata
    }
    async fn close(self: Box<Self>) -> Result<(), EnvironmentError> {
        self.life.is_closed.set(true);
        self.life.changed.notify_waiters();
        let private_cleanup =
            super::command::transfer::retire_registered_private_roots(&self.life).await;
        let identity = self.identity.borrow().clone();
        if !self.needs_cleanup.get() {
            private_cleanup.map_err(|_| {
                EnvironmentError::Close("original private-root cleanup unresolved".into())
            })?;
            // Only this terminal owner proves that qualification or a refused
            // create will not be followed by another trial on this preparation.
            // A memory pin refusal cannot invent a physical cleanup failure or
            // replace the original no-effect admission/recording error.
            if self.retire_preparation(&identity).is_err() {
                tracing::debug!("terminal no-effect preparation memory retirement refused");
            }
            return Ok(());
        }
        // Custody retains every predecessor generation until its deletion is
        // proven: release them by ID (never name-resolved) before the current
        // generation's release may close the entry. The predecessor list is
        // read before the delete intent is appended; a faulted journal fences
        // the accounting at the release step (as before) and never abandons
        // remaining live cleanup.
        let predecessors = match &self.recording {
            Some(recording) => match recording.recorder.snapshot() {
                Ok(snapshot) => {
                    let mut generations =
                        snapshot.history.unresolved_generations(&identity.task_id);
                    generations.retain(|generation| generation != &identity);
                    generations
                }
                Err(_) => Vec::new(),
            },
            None => Vec::new(),
        };
        // Journal failure fences new work, not this original live cleanup owner.
        let delete_record: Result<Option<u64>, TaskRuntimeError> = self
            .recording
            .as_ref()
            .map(|recording| {
                let ordinal = recording.ordinal()?;
                recording.recorder.delete_requested(ordinal, &identity)?;
                Ok(ordinal)
            })
            .transpose();
        let mut recording_fault = false;
        for predecessor in &predecessors {
            let mut retry_wait = Duration::from_millis(100);
            loop {
                match self.mechanism.delete(predecessor).await {
                    Ok(deleted) if deleted.is_absent => break,
                    Ok(_) => {}
                    Err(error) if error == TaskRuntimeError::Transport || error.is_uncertain() => {}
                    Err(error) => {
                        return Err(EnvironmentError::Close(format!(
                            "task resource deletion refused: {error}"
                        )));
                    }
                }
                self.clock.clone().sleep(nanos(retry_wait)).await;
                retry_wait = retry_wait.saturating_mul(2).min(Duration::from_secs(1));
            }
            // A release-record fault is surfaced at the end, never abandoning
            // the remaining live cleanup (the current generation included).
            if let Ok(Some(ordinal)) = &delete_record
                && let Some(recording) = &self.recording
            {
                recording_fault |= recording.recorder.released(*ordinal, predecessor).is_err();
            }
        }
        // The mechanism retains its exact create intent through ambiguity.
        // A true observation requires resolved custody and retained release
        // evidence, never merely a 404 for an unresolved or previously live Pod.
        let mut retry_wait = Duration::from_millis(100);
        loop {
            match self.mechanism.delete(&identity).await {
                Ok(deleted) if deleted.is_absent => break,
                Ok(_) => {}
                Err(error) if error == TaskRuntimeError::Transport || error.is_uncertain() => {}
                Err(error) => {
                    return Err(EnvironmentError::Close(format!(
                        "task resource deletion refused: {error}"
                    )));
                }
            }
            // Re-observe after transient failures, including resourceVersion
            // conflicts. The existing reaper bounds this complete future.
            self.clock.clone().sleep(nanos(retry_wait)).await;
            retry_wait = retry_wait.saturating_mul(2).min(Duration::from_secs(1));
        }
        // The provider's release prerequisite is independent of command terminal,
        // transfer and quiescence authority; none is reconstructed from deletion.
        let result = match (&self.recording, delete_record) {
            (None, Ok(None)) => Ok(()),
            (Some(recording), Ok(Some(ordinal))) => recording
                .recorder
                .released(ordinal, &identity)
                .map_err(|_| {
                    EnvironmentError::Close("task resource custody recording failed".into())
                }),
            _ => Err(EnvironmentError::Close(
                "task resource custody recording failed".into(),
            )),
        };
        if private_cleanup.is_err() {
            return Err(EnvironmentError::Close(
                "original private-root cleanup unresolved".into(),
            ));
        }
        if recording_fault {
            return Err(EnvironmentError::Close(
                "task resource custody recording failed".into(),
            ));
        }
        result?;
        self.retire_preparation(&identity)
    }
}

pub(super) fn nanos(duration: Duration) -> i64 {
    duration.as_nanos().min(i64::MAX as u128) as i64
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
#[path = "lifecycle/recording_tests.rs"]
mod recording_tests;

#[cfg(test)]
mod custody_tests {
    use super::*;
    use crate::execution::task_runtime::{HelperTransport, test_support::FakeMechanism};
    use crate::model::wire::task::runtime::{DeletionObservation, HelperMode};

    struct RefusingMechanism {
        fake: FakeMechanism,
        error: TaskRuntimeError,
        is_delete_proven: bool,
        creates: Cell<usize>,
        deletes: Cell<usize>,
    }
    impl TaskMechanism for RefusingMechanism {
        fn admit(
            &self,
            request: TaskAdmissionRequest<'_>,
        ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
            self.fake.admit(request)
        }
        fn path_protections(
            &self,
            target: &OwnedTaskIdentity,
        ) -> Result<crate::model::wire::task::runtime::TaskPathProtections, TaskRuntimeError>
        {
            self.fake.path_protections(target)
        }
        fn create<'a>(
            &'a self,
            _: &'a PreparedTaskOpen,
        ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
            self.creates.set(self.creates.get() + 1);
            Box::pin(async move { Err(self.error) })
        }
        fn inspect<'a>(
            &'a self,
            target: &'a OwnedTaskIdentity,
        ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
            self.fake.inspect(target)
        }
        fn open_helper_stream<'a>(
            &'a self,
            target: &'a OwnedTaskIdentity,
            mode: HelperMode,
        ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
            self.fake.open_helper_stream(target, mode)
        }
        fn delete<'a>(
            &'a self,
            _: &'a OwnedTaskIdentity,
        ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
            self.deletes.set(self.deletes.get() + 1);
            Box::pin(async move {
                if self.is_delete_proven {
                    Ok(DeletionObservation { is_absent: true })
                } else {
                    Err(TaskRuntimeError::Uncertain)
                }
            })
        }
    }

    fn loose_source_archive() -> std::sync::Arc<[u8]> {
        let mut builder = tar::Builder::new(Vec::new());
        for (path, kind, mode, bytes) in [
            (".", tar::EntryType::Directory, 0o755, &b""[..]),
            ("empty", tar::EntryType::Directory, 0o700, &b""[..]),
            ("run", tar::EntryType::Regular, 0o755, &b"#!/bin/sh\n"[..]),
            ("blob", tar::EntryType::Regular, 0o640, &b"\0binary\xff"[..]),
            (".hidden", tar::EntryType::Regular, 0o600, &b"hidden"[..]),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(kind);
            header.set_mode(mode);
            header.set_size(bytes.len() as u64);
            header.set_cksum();
            builder.append_data(&mut header, path, bytes).unwrap();
        }
        std::sync::Arc::from(builder.into_inner().unwrap())
    }

    pub(super) fn loose_spec() -> aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec
    {
        aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec {
            image_platform: None,
            accelerators: Default::default(),
            image: "fake-image".into(),
            workdir: "/work".into(),
            environment: Default::default(),
            secret_environment: Default::default(),
            network_lease: "none".into(),
            user: Some("0".into()),
            cpus: None,
            memory_bytes: None,
            workspace: None,
        }
    }

    #[tokio::test]
    async fn ordinary_source_contents_are_installed_before_open_returns_for_each_root_instance() {
        tokio::task::LocalSet::new()
            .run_until(async {
                for cwd in ["/work", "/"] {
                    for role in [
                        crate::model::wire::task::runtime::TaskRole::Agent,
                        crate::model::wire::task::runtime::TaskRole::Verifier,
                    ] {
                        let fake = Rc::new(FakeMechanism::new());
                        fake.set_context(TaskCommandContext {
                            cwd: cwd.into(),
                            environment: Default::default(),
                            uid: 0,
                            gid: 0,
                            groups: vec![],
                        });
                        let factory = EvalTaskFactory::new(fake.clone());
                        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
                        let reaper =
                            aiperf_workloads::agent::api::environment::EnvironmentReaper::new(
                                clock.clone(),
                                4,
                                1_000_000_000,
                            );
                        let label = aiperf_workloads::agent::api::environment::EnvLabel::new(
                            "loose-source",
                        )
                        .unwrap();
                        let spec = loose_spec();
                        let source = super::super::TaskSourceInstall::new(
                            spec.image.clone(),
                            loose_source_archive(),
                        );
                        let prepared = factory
                            .admit(TaskAdmissionRequest {
                                source_install: Some(&source),
                                topology: None,
                                spec: &spec,
                                label: &label,
                                task_id: "loose-source",
                                execution: None,
                                role,
                            })
                            .unwrap();
                        assert!(fake.installs().is_empty());
                        let opened = factory
                            .open_task(
                                &prepared,
                                EnvironmentOpenContext {
                                    reaper: &reaper,
                                    clock: &clock,
                                    label: &label,
                                    agent_deadline: None,
                                },
                                OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                                    clock.clone(),
                                    Duration::from_secs(5),
                                )),
                            )
                            .await
                            .unwrap();
                        let installs = fake.installs();
                        assert_eq!(installs.len(), 1);
                        let (request, payload) = &installs[0];
                        assert_eq!(request.root, cwd);
                        assert_eq!(payload, b"#!/bin/sh\n\0binary\xffhidden");
                        assert!(
                            request
                                .members
                                .iter()
                                .any(|member| member.path == "run" && member.mode == 0o755)
                        );
                        assert!(
                            request
                                .members
                                .iter()
                                .any(|member| member.path == "empty" && member.mode == 0o700)
                        );
                        assert!(
                            request
                                .members
                                .iter()
                                .any(|member| member.path == ".hidden" && member.mode == 0o600)
                        );
                        assert!(
                            request
                                .members
                                .iter()
                                .all(|member| !member.path.starts_with('/') && member.path != ".")
                        );
                        opened.guard.close().await.unwrap();
                        reaper.drain().await;
                        assert_eq!(fake.deletes(), 1);
                    }
                }
            })
            .await;
    }

    #[tokio::test]
    async fn ordinary_source_failure_closes_the_created_instance_and_zero_expiry_does_not_create() {
        tokio::task::LocalSet::new()
            .run_until(async {
                for expired in [false, true] {
                    let fake = Rc::new(FakeMechanism::new());
                    let factory = EvalTaskFactory::new(fake.clone());
                    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
                    let reaper = aiperf_workloads::agent::api::environment::EnvironmentReaper::new(
                        clock.clone(),
                        4,
                        1_000_000_000,
                    );
                    let label = aiperf_workloads::agent::api::environment::EnvLabel::new(
                        "loose-source-failure",
                    )
                    .unwrap();
                    let spec = loose_spec();
                    let archive = if expired {
                        loose_source_archive()
                    } else {
                        std::sync::Arc::from(b"not a tar archive".to_vec())
                    };
                    let source = super::super::TaskSourceInstall::new(spec.image.clone(), archive);
                    let prepared = factory
                        .admit(TaskAdmissionRequest {
                            source_install: Some(&source),
                            topology: None,
                            spec: &spec,
                            label: &label,
                            task_id: "loose-source-failure",
                            execution: None,
                            role: crate::model::wire::task::runtime::TaskRole::Agent,
                        })
                        .unwrap();
                    let result = factory
                        .open_task(
                            &prepared,
                            EnvironmentOpenContext {
                                reaper: &reaper,
                                clock: &clock,
                                label: &label,
                                agent_deadline: None,
                            },
                            OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                                clock.clone(),
                                if expired {
                                    Duration::ZERO
                                } else {
                                    Duration::from_secs(5)
                                },
                            )),
                        )
                        .await;
                    assert!(result.is_err());
                    reaper.drain().await;
                    assert!(fake.installs().is_empty());
                    assert_eq!(fake.creates(), usize::from(!expired));
                    assert_eq!(fake.deletes(), usize::from(!expired));
                }
            })
            .await;
    }

    #[test]
    fn source_material_for_another_image_is_rejected_before_provider_effects() {
        let fake = Rc::new(FakeMechanism::new());
        let factory = EvalTaskFactory::new(fake.clone());
        let spec = loose_spec();
        let source =
            super::super::TaskSourceInstall::new("another-image".into(), loose_source_archive());
        let label =
            aiperf_workloads::agent::api::environment::EnvLabel::new("wrong-source-image").unwrap();
        assert!(matches!(
            factory.admit(TaskAdmissionRequest {
                source_install: Some(&source),
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "wrong-image",
                execution: None,
                role: crate::model::wire::task::runtime::TaskRole::Agent,
            }),
            Err(TaskRuntimeError::Identity)
        ));
        assert_eq!(fake.creates(), 0);
        assert!(fake.installs().is_empty());
    }

    #[test]
    fn expired_ready_observer_waits_for_cleanup_result_not_a_synthetic_exclusion() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::pump::drive_sim_body(sim.clone(), async {
            let clock: Rc<dyn Clock> = sim.clone();
            let progress = OpenProgress::new(&OpenTaskBudget::ReadyV2 {
                admission_wait: Deadline::from_timeout(clock.clone(), Duration::ZERO),
                provision_timeout: Duration::from_secs(1),
            });
            let (sender, receiver) = oneshot::channel();
            let released = Rc::new(Cell::new(false));
            let observed = released.clone();
            let owner_clock = clock.clone();
            tokio::task::spawn_local(async move {
                owner_clock.sleep(1_000_000).await;
                observed.set(true);
                let _ = sender.send(Err(TaskRuntimeError::AdmissionExhausted));
            });
            assert!(matches!(
                progress.receive(&clock, receiver).await,
                Err(TaskRuntimeError::AdmissionExhausted)
            ));
            assert!(released.get());
            assert!(progress.stage.borrow().0.remaining().is_err());
            assert_eq!(sim.now_ns(), 1_000_000);
        });
    }

    #[test]
    fn factory_exposes_clean_admission_failure_only_after_release() {
        for (cause, is_delete_proven, expected) in [
            (
                TaskRuntimeError::AdmissionExhausted,
                false,
                TaskRuntimeError::Uncertain,
            ),
            (
                TaskRuntimeError::AdmissionExhausted,
                true,
                TaskRuntimeError::AdmissionExhausted,
            ),
            (
                TaskRuntimeError::Uncertain,
                true,
                TaskRuntimeError::Transport,
            ),
            (
                TaskRuntimeError::PermanentCreateRejection,
                false,
                TaskRuntimeError::PermanentCreateRejection,
            ),
            (
                TaskRuntimeError::CreateThrottled,
                false,
                TaskRuntimeError::CreateThrottled,
            ),
        ] {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            aiperf_core::clock::pump::drive_sim_body(sim.clone(), async {
                let mechanism: Rc<dyn TaskMechanism> = Rc::new(RefusingMechanism {
                    fake: FakeMechanism::new(),
                    error: cause,
                    is_delete_proven,
                    creates: Cell::new(0),
                    deletes: Cell::new(0),
                });
                let factory = EvalTaskFactory::new(mechanism);
                let clock: Rc<dyn Clock> = sim.clone();
                let reaper = aiperf_workloads::agent::api::environment::EnvironmentReaper::new(
                    clock.clone(),
                    4,
                    1_000_000_000,
                );
                let spec = aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec {
                    image_platform: None,
                    accelerators: Default::default(),
                    image: "fake-image".into(),
                    workdir: "/work".into(),
                    environment: Default::default(),
                    secret_environment: Default::default(),
                    network_lease: "none".into(),
                    user: Some("0".into()),
                    cpus: None,
                    memory_bytes: None,
                    workspace: None,
                };
                let label =
                    aiperf_workloads::agent::api::environment::EnvLabel::new("open-proof").unwrap();
                let prepared = factory
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &spec,
                        label: &label,
                        task_id: "physical-task",
                        execution: None,
                        role: crate::model::wire::task::runtime::TaskRole::Agent,
                    })
                    .unwrap();
                let result = factory
                    .open_task(
                        &prepared,
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        OpenTaskBudget::ReadyV2 {
                            admission_wait: Deadline::from_timeout(
                                clock.clone(),
                                Duration::from_secs(1),
                            ),
                            provision_timeout: Duration::from_secs(1),
                        },
                    )
                    .await;
                assert!(matches!(result, Err(error) if error == expected));
                reaper.drain().await;
                let expected_ns = if (cause == TaskRuntimeError::AdmissionExhausted
                    && !is_delete_proven)
                    || cause == TaskRuntimeError::CreateThrottled
                {
                    1_000_000_000
                } else {
                    0
                };
                assert_eq!(
                    sim.now_ns(),
                    expected_ns,
                    "{cause:?} delete_proven={is_delete_proven}"
                );
            });
        }
    }

    #[test]
    fn throttling_retries_with_bounded_backoff_without_capacity_exclusion() {
        for (is_ready_v2, allowance, expected_creates, expected_ns) in [
            (false, Duration::from_millis(90), 3, 90_000_000),
            (true, Duration::from_millis(90), 3, 90_000_000),
            (false, Duration::from_secs(600), 32, 26_575_000_000),
            (true, Duration::from_secs(600), 32, 26_575_000_000),
        ] {
            let mechanism = Rc::new(RefusingMechanism {
                fake: FakeMechanism::new(),
                error: TaskRuntimeError::CreateThrottled,
                is_delete_proven: false,
                creates: Cell::new(0),
                deletes: Cell::new(0),
            });
            let port: Rc<dyn TaskMechanism> = mechanism.clone();
            let spec = aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec {
                image_platform: None,
                accelerators: Default::default(),
                image: "fake-image".into(),
                workdir: "/work".into(),
                environment: Default::default(),
                secret_environment: Default::default(),
                network_lease: "none".into(),
                user: Some("0".into()),
                cpus: None,
                memory_bytes: None,
                workspace: None,
            };
            let label =
                aiperf_workloads::agent::api::environment::EnvLabel::new("throttle").unwrap();
            let prepared = port
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "physical-task",
                    execution: None,
                    role: crate::model::wire::task::runtime::TaskRole::Verifier,
                })
                .unwrap();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let deadline = Deadline::from_timeout(clock.clone(), allowance);
            let budget = if is_ready_v2 {
                OpenTaskBudget::ReadyV2 {
                    admission_wait: deadline,
                    provision_timeout: Duration::from_secs(1),
                }
            } else {
                OpenTaskBudget::CurrentV1(deadline)
            };
            let needs_cleanup = Cell::new(false);
            let (mut sender, _receiver) = oneshot::channel();
            let result = aiperf_core::clock::pump::drive_sim_body(
                sim.clone(),
                create_observed(
                    &port,
                    &prepared,
                    &clock,
                    &budget,
                    &needs_cleanup,
                    &mut sender,
                    None,
                ),
            );
            assert_eq!(result, Err(TaskRuntimeError::CreateThrottled));
            assert_eq!(sim.now_ns(), expected_ns);
            assert_eq!(mechanism.creates.get(), expected_creates);
            assert_eq!(mechanism.deletes.get(), 0);
            assert!(!needs_cleanup.get());
        }
    }

    #[tokio::test]
    async fn abandoned_definite_rejection_stops_retry_backoff_without_create_or_cleanup() {
        let mechanism = Rc::new(RefusingMechanism {
            fake: FakeMechanism::new(),
            error: TaskRuntimeError::DefiniteCreateRejection,
            is_delete_proven: false,
            creates: Cell::new(0),
            deletes: Cell::new(0),
        });
        let port: Rc<dyn TaskMechanism> = mechanism.clone();
        let spec = aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec {
            image_platform: None,
            accelerators: Default::default(),
            image: "fake-image".into(),
            workdir: "/work".into(),
            environment: Default::default(),
            secret_environment: Default::default(),
            network_lease: "none".into(),
            user: Some("0".into()),
            cpus: None,
            memory_bytes: None,
            workspace: None,
        };
        let label =
            aiperf_workloads::agent::api::environment::EnvLabel::new("retry-abandon").unwrap();
        let prepared = port
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &label,
                task_id: "physical-task",
                execution: None,
                role: crate::model::wire::task::runtime::TaskRole::Agent,
            })
            .unwrap();
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let budget = OpenTaskBudget::ReadyV2 {
            admission_wait: Deadline::from_timeout(clock.clone(), Duration::from_secs(600)),
            provision_timeout: Duration::from_secs(600),
        };
        let needs_cleanup = Cell::new(false);
        let (mut sender, receiver) = oneshot::channel();
        let create = create_observed(
            &port,
            &prepared,
            &clock,
            &budget,
            &needs_cleanup,
            &mut sender,
            None,
        );
        tokio::pin!(create);
        assert!(
            std::future::poll_fn(|cx| std::task::Poll::Ready(
                std::future::Future::poll(create.as_mut(), cx).is_pending()
            ))
            .await
        );
        assert_eq!(mechanism.creates.get(), 1);
        drop(receiver);
        assert_eq!(create.await, Err(TaskRuntimeError::Closed));
        assert_eq!(mechanism.creates.get(), 1);
        assert_eq!(mechanism.deletes.get(), 0);
        assert!(!needs_cleanup.get());
        assert_eq!(clock.now_ns(), 0);
    }

    #[test]
    fn permanent_refusal_is_not_retried_and_ambiguity_cannot_release_custody() {
        for error in [
            TaskRuntimeError::PermanentCreateRejection,
            TaskRuntimeError::Transport,
        ] {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            aiperf_core::clock::pump::drive_sim_body(sim.clone(), async {
                let mechanism = Rc::new(RefusingMechanism {
                    fake: FakeMechanism::new(),
                    error,
                    is_delete_proven: false,
                    creates: Cell::new(0),
                    deletes: Cell::new(0),
                });
                let port: Rc<dyn TaskMechanism> = mechanism.clone();
                let spec = aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec {
                    image_platform: None,
                    accelerators: Default::default(),
                    image: "fake-image".into(),
                    workdir: "/work".into(),
                    environment: Default::default(),
                    secret_environment: Default::default(),
                    network_lease: "none".into(),
                    user: Some("0".into()),
                    cpus: None,
                    memory_bytes: None,
                    workspace: None,
                };
                let label =
                    aiperf_workloads::agent::api::environment::EnvLabel::new("custody-test")
                        .unwrap();
                let prepared = port
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &spec,
                        label: &label,
                        task_id: "physical-task",
                        execution: None,
                        role: crate::model::wire::task::runtime::TaskRole::Agent,
                    })
                    .unwrap();
                let clock: Rc<dyn Clock> = sim.clone();
                let budget = OpenTaskBudget::ReadyV2 {
                    admission_wait: Deadline::from_timeout(clock.clone(), Duration::from_secs(1)),
                    provision_timeout: Duration::from_secs(1),
                };
                let needs_cleanup = Rc::new(Cell::new(false));
                let (mut sender, _receiver) = oneshot::channel();
                assert_eq!(
                    create_observed(
                        &port,
                        &prepared,
                        &clock,
                        &budget,
                        &needs_cleanup,
                        &mut sender,
                        None,
                    )
                    .await,
                    Err(error)
                );
                assert_eq!(mechanism.creates.get(), 1);
                let must_retain = error == TaskRuntimeError::Transport;
                assert_eq!(needs_cleanup.get(), must_retain);
                let environment = Box::new(TaskEnvironment {
                    mechanism: port,
                    provider: Rc::new(RefCell::new(prepared.provider.clone())),
                    identity: Rc::new(RefCell::new(prepared.identity)),
                    needs_cleanup,
                    recording: None,
                    life: Rc::new(TaskLife::new()),
                    clock: clock.clone(),
                    metadata: EnvironmentMetadata {
                        backend_identity: "fake".into(),
                    },
                });
                // Production guard closes are bounded by the reaper. This test
                // invokes the environment directly, so supply the same outer bound.
                let result = timeout(&clock, 150_000_000, environment.close()).await;
                if must_retain {
                    assert!(result.is_err());
                    assert_eq!(mechanism.deletes.get(), 2);
                    assert_eq!(sim.now_ns(), 150_000_000);
                } else {
                    assert!(matches!(result, Ok(Ok(()))));
                    assert_eq!(mechanism.deletes.get(), 0);
                    assert_eq!(sim.now_ns(), 0);
                }
            });
        }
    }
}
