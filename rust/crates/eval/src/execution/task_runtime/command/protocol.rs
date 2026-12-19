// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! One consuming external Driver command bound to shared task authority.

use super::*;
use crate::execution::contracts::adapter_supervision::{
    AdapterLifecycleDeadlines, AuthorizedExternalDriverSpawn,
};
use crate::execution::contracts::external_driver::{
    PreparedExternalDriver, PreparedExternalDriverCapability, external_driver_lifecycle_deadlines,
    external_driver_timeout,
};
use crate::execution::contracts::resolved_trial::ResolvedTrial;
use crate::model::wire::execution_error::EvalExecutionPhase;
use crate::model::wire::package::KeylessExternalDriverEndpoint;

/// One prepared Driver bound to an activated task; opening consumes its sole launch authority.
pub struct PreparedExternalDriverCommand {
    identity: OwnedTaskIdentity,
    trial: ResolvedTrial,
    task: Rc<TaskRuntime>,
    command: TaskCommand,
    driver: Box<dyn PreparedExternalDriver>,
    authorization: AuthorizedExternalDriverSpawn,
    deadline: Deadline,
    deadlines: AdapterLifecycleDeadlines,
    keyless_endpoint: Option<KeylessExternalDriverEndpoint>,
}
struct PendingProtocolStart {
    session: Option<TaskCommandSession>,
}
impl Drop for PendingProtocolStart {
    fn drop(&mut self) {
        if let Some(session) = &self.session
            && session.record.slot.get() != Slot::NotStarted
            && session.record.terminal.get().is_none()
            && session.record.stop_cause.get().is_none()
        {
            session
                .record
                .stop_cause
                .set(Some(SettlementCause::Cancelled));
            session.record.stop_changed.notify_one();
        }
    }
}

impl PreparedExternalDriverCommand {
    /// Exact immutable trial retained from the consumed sealed preparation.
    pub fn trial(&self) -> &ResolvedTrial {
        &self.trial
    }

    /// The resource generation whose readiness the factory validated.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        &self.identity
    }

    /// The original Driver deadline, started before the opener is handed off.
    pub fn deadline(&self) -> &Deadline {
        &self.deadline
    }

    /// The unchanged seven validated supervision bounds.
    pub fn deadlines(&self) -> AdapterLifecycleDeadlines {
        self.deadlines
    }

    /// Retains the selected endpoint for the lifecycle's separate keyless admission.
    pub fn keyless_endpoint(&self) -> Option<&KeylessExternalDriverEndpoint> {
        self.keyless_endpoint.as_ref()
    }

    /// Starts the fixed command once through the original runtime supervisor.
    pub async fn open(
        mut self,
        admission: &Deadline,
    ) -> Result<(Box<dyn PreparedExternalDriver>, TaskCommandSession), TaskRuntimeError> {
        self.task.ensure_open()?;
        if self.task.identity() != self.identity
            || self.authorization.container() != self.identity.container.as_str()
        {
            return Err(TaskRuntimeError::Admission);
        }
        let remaining = self
            .deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::NotStartedDeadline)?;
        let admission = if admission
            .remaining()
            .map_err(|_| TaskRuntimeError::NotStartedDeadline)?
            < remaining
        {
            admission.clone()
        } else {
            self.deadline.clone()
        };
        self.command.lifetime = Some(remaining);
        let previous = self
            .task
            .active_session()
            .map(|session| session.command_id().to_owned());
        // Registration is synchronous and appends, so the newest retained
        // record is this start's when it was admitted and the older one when it
        // was refused: the id comparison distinguishes those two cases. A
        // refused Busy request must never stop the previously retained command.
        let starting = self.task.start_agent_protocol_with_deadline(
            self.command,
            Some(self.deadline.clock_deadline()),
            &admission,
        );
        let recovery = self
            .task
            .active_session()
            .filter(|session| Some(session.command_id()) != previous.as_deref());
        let mut recovery = PendingProtocolStart { session: recovery };
        let session = match starting.await {
            Ok(session) => {
                recovery.session.take();
                session
            }
            Err(primary) => {
                if let Some(original) = recovery.session.as_mut() {
                    if original.record.slot.get() == Slot::NotStarted {
                        recovery.session.take();
                        return Err(primary);
                    }
                    let settlement = original.settle(self.deadlines.reap()).await;
                    if original.record.slot.get() == Slot::NotStarted {
                        recovery.session.take();
                        return Err(primary);
                    }
                    let evidence = settlement.map_err(|_| TaskRuntimeError::Uncertain)?;
                    if evidence.identity() != &self.identity
                        || evidence.command_id() != original.command_id()
                    {
                        return Err(TaskRuntimeError::Uncertain);
                    }
                }
                return Err(primary);
            }
        };
        Ok((self.driver, session))
    }
}

impl TaskRuntime {
    /// Consumes disposition only after the original active protocol slot observes clean input/output.
    /// Ordinary commands, stale generations and sticky transfer failures cannot substitute.
    pub async fn validate_agent_protocol_settlement(
        &self,
        settlement: CommandSettlementEvidence,
    ) -> Result<CommandSettlementEvidence, TaskRuntimeError> {
        self.ensure_open()?;
        if self.state.resource.role != TaskRole::Agent
            || self.state.phase.get() != Phase::AgentActive
        {
            return Err(TaskRuntimeError::Phase);
        }
        // The settled command is identified by the evidence itself: with a
        // concurrent pool the newest retained record need not be the one that
        // settled.
        let mut session = self
            .active_sessions()
            .into_iter()
            .find(|session| session.command_id() == settlement.command_id())
            .ok_or(TaskRuntimeError::Identity)?;
        if session.record.protocol_stdout.is_none() {
            return Err(TaskRuntimeError::Admission);
        }
        if settlement.identity() != &self.identity()
            || settlement.command_id() != session.command_id()
        {
            return Err(TaskRuntimeError::Identity);
        }
        let observation = session.observe(Duration::ZERO).await?;
        if observation.state == CommandState::Running || observation.state != settlement.state() {
            return Err(TaskRuntimeError::Protocol);
        }
        Ok(settlement)
    }

    /// Binds exact preparation to this activated task without starting a helper.
    pub fn prepare_external_driver(
        self: &Rc<Self>,
        prepared: PreparedExternalDriverCapability,
        trial: &ResolvedTrial,
        admission: &super::super::TaskAdmissionEvidence,
    ) -> Result<PreparedExternalDriverCommand, TaskRuntimeError> {
        self.ensure_open()?;
        if self.state.resource.role != TaskRole::Agent
            || self.state.phase.get() != Phase::AgentActive
        {
            return Err(TaskRuntimeError::Phase);
        }
        if !self.state.resource.mechanism.supports_agent_protocol() {
            return Err(TaskRuntimeError::Unsupported);
        }
        if admission.identity() != &self.identity() {
            return Err(TaskRuntimeError::Admission);
        }
        let keyless_endpoint = prepared.keyless_endpoint().cloned();
        let timeout = external_driver_timeout(trial.package().execution_plan(), trial)
            .map_err(|_| TaskRuntimeError::Admission)?;
        let deadline = Deadline::from_phase_timeout(
            self.state.resource.clock.clone(),
            EvalExecutionPhase::Agent,
            timeout,
        );
        let deadlines = external_driver_lifecycle_deadlines(timeout)
            .map_err(|_| TaskRuntimeError::Admission)?;
        let (driver, authorization) = prepared
            .into_authorized_spawn_for(
                trial.package(),
                trial,
                &self.identity().container,
                deadlines,
            )
            .map_err(|_| TaskRuntimeError::Admission)?;
        let mut command = self.command(CommandPurpose::Agent, authorization.argv().to_vec())?;
        command
            .environment
            .extend(authorization.environment().clone());
        Ok(PreparedExternalDriverCommand {
            identity: self.identity(),
            trial: trial.clone(),
            task: self.clone(),
            command,
            driver,
            authorization,
            deadline,
            deadlines,
            keyless_endpoint,
        })
    }
}
