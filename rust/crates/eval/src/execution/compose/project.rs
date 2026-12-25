// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! State-bounded lifecycle management for a task-owned Compose project.

use std::{collections::BTreeSet, io::Read, rc::Rc, time::Duration};

use aiperf_core::clock::Clock;

use super::super::task_environment::{
    ServiceArchiveRequest, ServiceExecRequest, TaskEnvironmentLease,
};
use super::super::{
    ComposeProjectId, DockerComposeArchiveRequest, DockerComposeBuildRequest,
    DockerComposeCopyRequest, DockerComposeDownRequest, DockerComposeExecRequest,
    DockerComposeRuntime, DockerComposeStopRequest, DockerComposeUpRequest, DockerRemoveRequest,
    EvalExecutionError, EvalExecutionPhase, OwnedComposeResources,
};
use crate::model::wire::plan::{ComposeProjectPlan, ComposeServiceName};

/// One bounded terminal host cleanup stage, independent of the phase deadline.
/// Image release after a separate verifier receives its own window.
pub const TERMINAL_COMPOSE_CLEANUP_DEADLINE: Duration = Duration::from_secs(10);

/// One host deadline shared by terminal cleanup provider operations.
struct CleanupDeadline {
    clock: Rc<dyn Clock>,
    deadline_ns: i64,
}

impl CleanupDeadline {
    fn new(clock: Rc<dyn Clock>, timeout: Duration) -> Self {
        let timeout_ns = timeout.as_nanos().min(i64::MAX as u128) as i64;
        let deadline_ns = clock.now_ns().saturating_add(timeout_ns);
        Self { clock, deadline_ns }
    }
    fn remaining(&self) -> Result<Duration, EvalExecutionError> {
        let remaining_ns = self.deadline_ns.saturating_sub(self.clock.now_ns());
        if remaining_ns <= 0 {
            return Err(EvalExecutionError::ContainerTeardown {
                container: "Compose project".to_owned(),
                reason: "terminal cleanup deadline elapsed".to_owned(),
            });
        }
        Ok(Duration::from_nanos(remaining_ns as u64))
    }
}

/// The monotonic lifecycle state of a Compose task environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ComposeLeaseState {
    Reserved,
    Built,
    Started,
    MainStopped,
    Down,
}

/// A registered task-owned Compose project lease.
pub struct ComposeProjectLease<'a> {
    runtime: &'a dyn DockerComposeRuntime,
    clock: Rc<dyn Clock>,
    project: ComposeProjectId,
    project_directory: String,
    services: BTreeSet<ComposeServiceName>,
    main: ComposeServiceName,
    main_image: String,
    start_deadline: crate::execution::Deadline,
    startup_timeout: Option<std::time::Duration>,
    state: ComposeLeaseState,
    recorded: OwnedComposeResources,
    terminal_cleanup_deadline: Option<Duration>,
    images_cleaned: bool,
    containers_confirmed_absent: bool,
    pending_verifier_containers: BTreeSet<String>,
}

impl<'a> ComposeProjectLease<'a> {
    pub fn reserve_with_clock(
        runtime: &'a dyn DockerComposeRuntime,
        clock: Rc<dyn Clock>,
        plan: &ComposeProjectPlan,
        source_digest: &str,
        project_directory: impl Into<String>,
        main_image: impl Into<String>,
        start_deadline: crate::execution::Deadline,
    ) -> Result<Self, EvalExecutionError> {
        let prefix: String = source_digest
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .take(12)
            .collect();
        if prefix.is_empty() {
            return Err(EvalExecutionError::InvalidRecipe("source digest"));
        }
        // `compose down` and label discovery act on this name, so its
        // uniqueness is an independent OS-random incarnation; the source
        // digest prefix only annotates it for operators.
        let incarnation = aiperf_core::rng::os_entropy::hex::<16>()
            .map_err(crate::execution::contracts::execution::resource_entropy_refusal)?;
        let project = ComposeProjectId::new(format!("aiperf-{prefix}-{incarnation}"))?;
        Ok(Self {
            runtime,
            clock,
            project,
            project_directory: project_directory.into(),
            services: plan.services().clone(),
            main: ComposeServiceName::main(),
            main_image: main_image.into(),
            start_deadline,
            startup_timeout: plan.startup_timeout(),
            state: ComposeLeaseState::Reserved,
            recorded: OwnedComposeResources::default(),
            terminal_cleanup_deadline: None,
            images_cleaned: false,
            containers_confirmed_absent: false,
            pending_verifier_containers: BTreeSet::new(),
        })
    }

    pub fn project(&self) -> &ComposeProjectId {
        &self.project
    }

    /// Existing whole-start deadline, tightened by an explicit readiness cap.
    pub fn start_deadline(&self) -> &crate::execution::Deadline {
        &self.start_deadline
    }

    pub(crate) fn register_verifier_container(&mut self, name: &str) {
        self.pending_verifier_containers.insert(name.to_owned());
    }

    pub(crate) fn confirm_verifier_container_absent(&mut self, name: &str) {
        self.pending_verifier_containers.remove(name);
    }

    pub fn cleanup_images(&mut self, timeout: Duration) -> Result<(), EvalExecutionError> {
        let deadline = CleanupDeadline::new(self.clock.clone(), timeout);
        self.cleanup_images_with_deadline(&deadline)
    }

    pub fn start(&mut self) -> Result<(), EvalExecutionError> {
        if self.state != ComposeLeaseState::Reserved {
            return Err(EvalExecutionError::InvalidRecipe("Compose lease state"));
        }
        let result = (|| {
            let build =
                DockerComposeBuildRequest::new(self.project.clone(), &self.project_directory)
                    .with_deadline(self.start_deadline.remaining()?);
            self.runtime.compose_build(&build)?;
            self.state = ComposeLeaseState::Built;
            // Up, discovery and the caller's subsequent readiness share the
            // original root deadline, optionally tightened by the native cap.
            let remaining = self.start_deadline.remaining()?;
            if let Some(cap) = self.startup_timeout {
                self.start_deadline = crate::execution::Deadline::from_phase_timeout(
                    self.clock.clone(),
                    super::super::EvalExecutionPhase::Healthcheck,
                    cap.min(remaining),
                );
            }
            let up = DockerComposeUpRequest::new(self.project.clone(), &self.project_directory)
                .with_deadline(self.start_deadline.remaining()?);
            self.runtime.compose_up(&up)?;
            self.recorded = self.runtime.compose_owned_resources(
                &self.project,
                EvalExecutionPhase::Healthcheck,
                self.start_deadline.remaining()?,
            )?;
            self.start_deadline.remaining()?;
            self.state = ComposeLeaseState::Started;
            Ok(())
        })();
        result.or_else(|error| self.finish_start_failure(error))
    }

    fn finish_start_failure(
        &mut self,
        phase_error: EvalExecutionError,
    ) -> Result<(), EvalExecutionError> {
        Err(self.cleanup_after_preparation_failure(phase_error))
    }

    pub fn cleanup_after_preparation_failure(
        &mut self,
        phase_error: EvalExecutionError,
    ) -> EvalExecutionError {
        let cleanup_timeout = *self
            .terminal_cleanup_deadline
            .get_or_insert(TERMINAL_COMPOSE_CLEANUP_DEADLINE);
        let cleanup_deadline = CleanupDeadline::new(self.clock.clone(), cleanup_timeout);
        self.record_after_failure(&cleanup_deadline);
        let teardown = self.teardown_with_cleanup_deadline(&cleanup_deadline, true);
        let image_cleanup = self.cleanup_images_with_deadline(&cleanup_deadline);
        let cleanup = match (teardown, image_cleanup) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
            (Err(teardown), Err(images)) => Err(EvalExecutionError::ContainerTeardown {
                container: self.project.as_str().to_owned(),
                reason: format!("project cleanup: {teardown}; image cleanup: {images}"),
            }),
        };
        match cleanup {
            Ok(()) => phase_error,
            Err(cleanup_error) => EvalExecutionError::ContainerTeardown {
                container: self.project.as_str().to_owned(),
                reason: format!("{phase_error}; cleanup: {cleanup_error}"),
            },
        }
    }

    fn record_after_failure(&mut self, cleanup_deadline: &CleanupDeadline) {
        if let Ok(deadline) = cleanup_deadline.remaining()
            && let Ok(resources) = self.runtime.compose_owned_resources(
                &self.project,
                EvalExecutionPhase::Cleanup,
                deadline,
            )
        {
            self.recorded = resources;
        }
    }

    fn ensure_started(&self) -> Result<(), EvalExecutionError> {
        match self.state {
            ComposeLeaseState::Started | ComposeLeaseState::MainStopped => Ok(()),
            _ => Err(EvalExecutionError::InvalidRecipe("Compose lease state")),
        }
    }

    fn force_recorded_resources(
        &self,
        deadline: &CleanupDeadline,
    ) -> Result<(), EvalExecutionError> {
        let mut first_error = None;
        for container in self.recorded.containers() {
            let removal = self.runtime.remove(
                &DockerRemoveRequest::new(["rm", "--force", "--volumes", container])
                    .with_deadline(deadline.remaining()?),
            );
            first_error = first_error.or(removal.err());
        }
        for network in self.recorded.networks() {
            let removal = self.runtime.remove(
                &DockerRemoveRequest::new(["network", "rm", network])
                    .with_deadline(deadline.remaining()?),
            );
            first_error = first_error.or(removal.err());
        }
        for volume in self.recorded.volumes() {
            let removal = self.runtime.remove(
                &DockerRemoveRequest::new(["volume", "rm", "--force", volume])
                    .with_deadline(deadline.remaining()?),
            );
            first_error = first_error.or(removal.err());
        }
        first_error.map_or(Ok(()), Err)
    }

    fn teardown_with_terminal_failure(
        &mut self,
        deadline: Duration,
        is_terminal_failure: bool,
    ) -> Result<(), EvalExecutionError> {
        if self.state == ComposeLeaseState::Down {
            return Ok(());
        }
        let cleanup_deadline = CleanupDeadline::new(self.clock.clone(), deadline);
        self.teardown_with_cleanup_deadline(&cleanup_deadline, is_terminal_failure)
    }

    fn teardown_with_cleanup_deadline(
        &mut self,
        cleanup_deadline: &CleanupDeadline,
        is_terminal_failure: bool,
    ) -> Result<(), EvalExecutionError> {
        if self.state == ComposeLeaseState::Down {
            return Ok(());
        }
        let request = DockerComposeDownRequest::new(self.project.clone(), &self.project_directory)
            .with_deadline(cleanup_deadline.remaining()?);
        let request = if is_terminal_failure {
            request.with_terminal_failure()
        } else {
            request
        };
        let down = self.runtime.compose_down(&request);
        // Teardown and its discovery run under the `Cleanup` phase, so a
        // timeout here is a fatal cleanup invariant, never a classified
        // attempt outcome (see `EvalExecutionError::has_fatal_invariant`).
        let remaining_after_down = self.runtime.compose_owned_resources(
            &self.project,
            EvalExecutionPhase::Cleanup,
            cleanup_deadline.remaining()?,
        );
        if let Ok(resources) = &remaining_after_down {
            self.recorded = resources.clone();
        }
        let needs_force = matches!(&remaining_after_down, Ok(resources) if resources != &OwnedComposeResources::default());
        let forced = if needs_force {
            self.force_recorded_resources(cleanup_deadline)
        } else {
            Ok(())
        };
        let remaining = if needs_force {
            self.runtime.compose_owned_resources(
                &self.project,
                EvalExecutionPhase::Cleanup,
                cleanup_deadline.remaining()?,
            )
        } else {
            remaining_after_down
        };
        if let Ok(resources) = &remaining {
            self.containers_confirmed_absent = resources.containers().is_empty();
        }
        let result = match (down, forced, remaining) {
            (Err(down), Err(forced), Err(discovery)) => {
                Err(EvalExecutionError::ContainerTeardown {
                    container: self.project.as_str().to_owned(),
                    reason: format!(
                        "Compose down: {down}; forced removal: {forced}; discovery: {discovery}"
                    ),
                })
            }
            (Err(down), Err(forced), _) => Err(EvalExecutionError::ContainerTeardown {
                container: self.project.as_str().to_owned(),
                reason: format!("Compose down: {down}; forced removal: {forced}"),
            }),
            (Err(down), _, Err(discovery)) => Err(EvalExecutionError::ContainerTeardown {
                container: self.project.as_str().to_owned(),
                reason: format!("Compose down: {down}; discovery: {discovery}"),
            }),
            (Err(error), _, _) => Err(error),
            (Ok(_), Err(forced), Err(discovery)) => Err(EvalExecutionError::ContainerTeardown {
                container: self.project.as_str().to_owned(),
                reason: format!("forced removal: {forced}; discovery: {discovery}"),
            }),
            (Ok(_), Err(error), _) => Err(error),
            (Ok(_), Ok(_), Ok(resources)) if resources == OwnedComposeResources::default() => {
                Ok(())
            }
            (Ok(_), Ok(_), Ok(_)) => Err(EvalExecutionError::ContainerTeardown {
                container: self.project.as_str().to_owned(),
                reason: "Compose resources remain after teardown".to_owned(),
            }),
            (Ok(_), Ok(_), Err(error)) => Err(error),
        };
        if result.is_ok() {
            self.state = ComposeLeaseState::Down;
        }
        result
    }

    fn cleanup_images_with_deadline(
        &mut self,
        cleanup_deadline: &CleanupDeadline,
    ) -> Result<(), EvalExecutionError> {
        if self.images_cleaned {
            return Ok(());
        }
        if !self.containers_confirmed_absent || !self.pending_verifier_containers.is_empty() {
            return Err(EvalExecutionError::ContainerTeardown {
                container: self.project.as_str().to_owned(),
                reason: "trial containers are not confirmed absent; retaining owned images"
                    .to_owned(),
            });
        }
        let tags = self.runtime.compose_owned_image_tags(
            &self.project,
            &self.main_image,
            cleanup_deadline.remaining()?,
        )?;
        let mut owned = BTreeSet::from([self.main_image.clone()]);
        let sidecar_prefix = format!("{}-", self.project.as_str());
        owned.extend(
            tags.into_iter()
                .filter(|tag| tag.starts_with(&sidecar_prefix)),
        );
        let mut first_error = None;
        for tag in owned {
            let removal = cleanup_deadline.remaining().and_then(|remaining| {
                self.runtime.remove(
                    &DockerRemoveRequest::owned_image_tag(&tag, &self.main_image)
                        .with_deadline(remaining),
                )
            });
            first_error = first_error.or(removal.err());
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        self.images_cleaned = true;
        Ok(())
    }
}

impl TaskEnvironmentLease for ComposeProjectLease<'_> {
    fn main_service(&self) -> &ComposeServiceName {
        &self.main
    }
    fn exec(&mut self, request: ServiceExecRequest<'_>) -> Result<(), EvalExecutionError> {
        self.ensure_started()?;
        if !self.services.contains(request.service) {
            return Err(EvalExecutionError::InvalidRecipe("Compose service"));
        }
        self.runtime.compose_exec(
            &DockerComposeExecRequest::new(
                self.project.clone(),
                request.service.clone(),
                request.arguments.iter().cloned(),
                request.public_environment,
                request.secret_environment,
            )
            .with_phase(
                request.phase,
                request.user,
                request.workdir,
                request.deadline,
            ),
        )
    }
    fn exec_verifier(
        &mut self,
        request: ServiceExecRequest<'_>,
    ) -> Result<i32, EvalExecutionError> {
        self.ensure_started()?;
        if !self.services.contains(request.service) {
            return Err(EvalExecutionError::InvalidRecipe("Compose service"));
        }
        self.runtime.compose_exec_verifier(
            &DockerComposeExecRequest::new(
                self.project.clone(),
                request.service.clone(),
                request.arguments.iter().cloned(),
                request.public_environment,
                request.secret_environment,
            )
            .with_phase(
                request.phase,
                request.user,
                request.workdir,
                request.deadline,
            ),
        )
    }
    fn archive(
        &mut self,
        request: ServiceArchiveRequest<'_>,
    ) -> Result<Box<dyn Read>, EvalExecutionError> {
        self.ensure_started()?;
        if !self.services.contains(request.service) {
            return Err(EvalExecutionError::InvalidRecipe("Compose service"));
        }
        self.runtime.compose_copy_archive_bounded(
            &DockerComposeArchiveRequest::new(
                self.project.clone(),
                request.service.clone(),
                request.source,
            ),
            request.phase,
            request.deadline,
        )
    }
    fn copy_into(
        &mut self,
        service: &ComposeServiceName,
        source: &str,
        destination: &str,
    ) -> Result<(), EvalExecutionError> {
        self.ensure_started()?;
        if !self.services.contains(service) {
            return Err(EvalExecutionError::InvalidRecipe("Compose service"));
        }
        self.runtime
            .compose_copy_into(&DockerComposeCopyRequest::new(
                self.project.clone(),
                service.clone(),
                source,
                destination,
            ))
    }
    fn copy_into_bounded(
        &mut self,
        service: &ComposeServiceName,
        source: &str,
        destination: &str,
        deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        self.ensure_started()?;
        if !self.services.contains(service) {
            return Err(EvalExecutionError::InvalidRecipe("Compose service"));
        }
        self.runtime.compose_copy_into(
            &DockerComposeCopyRequest::new(
                self.project.clone(),
                service.clone(),
                source,
                destination,
            )
            .with_deadline(deadline),
        )
    }
    fn stop_main(&mut self, deadline: Duration) -> Result<(), EvalExecutionError> {
        self.ensure_started()?;
        self.runtime.compose_stop_service_bounded(
            &DockerComposeStopRequest::new(self.project.clone(), self.main.clone())
                .with_deadline(deadline),
        )?;
        self.state = ComposeLeaseState::MainStopped;
        Ok(())
    }
    fn main_image_id(&self) -> Result<&str, EvalExecutionError> {
        Ok(&self.main_image)
    }
    fn register_verifier_container(&mut self, name: &str) {
        ComposeProjectLease::register_verifier_container(self, name);
    }
    fn confirm_verifier_container_absent(&mut self, name: &str) {
        ComposeProjectLease::confirm_verifier_container_absent(self, name);
    }
    fn teardown(&mut self) -> Result<(), EvalExecutionError> {
        match self.terminal_cleanup_deadline {
            Some(deadline) => self.teardown_with_terminal_failure(deadline, true),
            None => self.teardown_with_terminal_failure(Duration::from_secs(60), false),
        }
    }

    fn teardown_after_terminal_failure(
        &mut self,
        deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        let deadline = *self.terminal_cleanup_deadline.get_or_insert(deadline);
        self.teardown_with_terminal_failure(deadline, true)
    }
}

impl Drop for ComposeProjectLease<'_> {
    fn drop(&mut self) {
        if self.state != ComposeLeaseState::Down {
            let _ = self.teardown();
        }
        let _ = self.cleanup_images(TERMINAL_COMPOSE_CLEANUP_DEADLINE);
    }
}
