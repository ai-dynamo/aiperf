// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Lifecycle-only advancement of one-shot views over original physical custody.

use super::super::context::TaskWindowInputs;
use aiperf_core::model::exchange::redact::SecretValues;

use super::{
    Deadline, Phase, Rc, RuntimeState, TaskQuiescence, TaskRole, TaskRuntime, TaskRuntimeError, io,
    nanos, timeout,
};

/// Sole worker-local authority to advance execution windows on an opened task.
///
/// The trial owner retains this value, never the Agent dispatcher. Advancing
/// does not establish artifact durability, verification success or restart
/// authority; the trial must close its step before admitting a successor.
/// Physical release remains exclusively with the original environment guard.
pub struct TaskWindowOwner {
    current: Rc<TaskRuntime>,
}

impl TaskWindowOwner {
    pub(in crate::execution::task_runtime) fn new(current: Rc<TaskRuntime>) -> Self {
        Self { current }
    }

    /// Consume this window's original quiescence and return a fresh one-shot view.
    ///
    /// The original allowance may expire before Agent activation; proven closed
    /// Agent quiescence, not prior activation, establishes this boundary.
    /// Every old view is retired before identity validation awaits. Cancellation
    /// or failure leaves admission closed and the original guard owing cleanup;
    /// it never restores an earlier view or fabricates a successor. Retained
    /// command observers continue to describe their original command only.
    pub async fn advance(
        &mut self,
        boundary: TaskQuiescence,
        inputs: TaskWindowInputs,
        deadline: &Deadline,
    ) -> Result<Rc<TaskRuntime>, TaskRuntimeError> {
        self.current.ensure_open()?;
        if !Rc::ptr_eq(&boundary.window, &self.current.state)
            || boundary.identity() != &self.current.identity()
        {
            return Err(TaskRuntimeError::Identity);
        }
        if self.current.state.resource.role != TaskRole::Agent
            || self.current.state.phase.get() != Phase::AgentClosed
        {
            return Err(TaskRuntimeError::Phase);
        }
        inputs.validate(&self.current.identity().task_id)?;
        deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        let mut views = vec![self.current.clone()];
        while let Some(bootstrap) = views
            .last()
            .and_then(|view| view.state.resource.bootstrap.borrow().clone())
        {
            views.push(bootstrap);
        }
        for view in &views {
            view.ensure_open()?;
            if view.has_live_command() {
                return Err(TaskRuntimeError::Busy);
            }
            if view.has_unretired_private_roots() {
                return Err(TaskRuntimeError::Uncertain);
            }
        }
        // No fresh command or transfer can race the identity observations,
        // including through retained topology bootstrap handles.
        for view in &views {
            view.state.is_retired.set(true);
        }
        for view in &views {
            view.state.resource.ensure_open()?;
            let remaining = deadline
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            timeout(
                &view.state.resource.clock,
                nanos(remaining),
                io::verify_identity(&view.state),
            )
            .await
            .map_err(|_| TaskRuntimeError::Deadline)??;
        }
        let controls = SecretValues::new(
            inputs
                .control_redactions
                .iter()
                .map(|value| value.exposed().to_owned()),
        );
        let mut admitted = TaskRuntime {
            state: Rc::new(RuntimeState::new(
                self.current.state.resource.clone(),
                None,
                None,
                Default::default(),
                self.current.state.redactions.union(&controls),
            )),
        };
        admitted
            .admit_window_inputs(inputs, super::admission::ContextBase::Command, deadline)
            .await?;
        deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        for view in &views {
            view.state.resource.ensure_open()?;
            let remaining = deadline
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            timeout(
                &view.state.resource.clock,
                nanos(remaining),
                io::verify_identity(&view.state),
            )
            .await
            .map_err(|_| TaskRuntimeError::Deadline)??;
            view.state.resource.ensure_open()?;
        }
        deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        let mut admitted = Some(admitted);
        let mut bootstrap = None;
        for (ordinal, view) in views.into_iter().enumerate().rev() {
            let mut runtime = if ordinal == 0 {
                admitted.take().ok_or(TaskRuntimeError::Identity)?
            } else {
                TaskRuntime {
                    state: Rc::new(RuntimeState::new(
                        view.state.resource.clone(),
                        view.state.context.clone(),
                        view.state.context_request.clone(),
                        view.state.agent_secret_environment.clone(),
                        view.state.redactions.union(&controls),
                    )),
                }
            };
            let state = Rc::get_mut(&mut runtime.state).ok_or(TaskRuntimeError::Uncertain)?;
            state.lineage = view.state.lineage.clone();
            state.window_sequence = view
                .state
                .window_sequence
                .checked_add(1)
                .ok_or(TaskRuntimeError::Uncertain)?;
            // Known private values still need diagnostic protection, but old
            // history/persistence and delivery overlays never join a successor.
            *state.diagnostic_redactions.borrow_mut() =
                view.state.diagnostic_redactions.borrow().clone();
            // The old window's retained commands are all terminal or
            // proven-dead (the view gate above proved `!has_live_command`), so
            // the successor starts with an empty pool.
            state.resource.current.borrow_mut().clear();
            // The dropped-result count belongs to the window that accrued it:
            // a successor step must not report a loss the previous step's model
            // never asked about.
            state.resource.dropped_owed.set(0);
            *state.resource.bootstrap.borrow_mut() = bootstrap;
            bootstrap = Some(Rc::new(runtime));
        }
        let next = bootstrap.ok_or(TaskRuntimeError::Identity)?;
        self.current = next.clone();
        Ok(next)
    }
}
