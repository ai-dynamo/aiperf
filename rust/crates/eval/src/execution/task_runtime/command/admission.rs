// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Shared initial and successor command-context admission.

use super::super::context::{
    TaskWindowInputs, validate_context_request, validate_effective_context,
};
use super::{Deadline, Rc, TaskRuntime, TaskRuntimeError, nanos, timeout};

pub(in crate::execution::task_runtime) enum ContextBase {
    Command,
    Startup,
}

impl TaskRuntime {
    pub(in crate::execution::task_runtime) async fn admit_window_inputs(
        &mut self,
        inputs: TaskWindowInputs,
        base: ContextBase,
        deadline: &Deadline,
    ) -> Result<(), TaskRuntimeError> {
        inputs.validate(&self.state.resource.identity.borrow().task_id)?;
        let observed_context = self.state.context.clone();
        let resource = self.state.resource.clone();
        let bounded = deadline.clone();
        let (request, context, delivery) = self
            .transfer(deadline, move |complete| async move {
                // Metadata/default composition starts no helper command. Once a
                // Resolve transport starts, retain its transfer fence until proof.
                complete.set(true);
                resource.ensure_open()?;
                // Snapshot the retained identity once: no command-path
                // revalidation (its only writer) runs during this transfer.
                let identity = resource.identity.borrow().clone();
                if let Some(context) = observed_context {
                    // Some mechanisms directly observe the complete selected
                    // context. Preserve that explicit contract without inventing
                    // a raw user or HOME request from its numeric projection.
                    validate_effective_context(
                        &identity.task_id,
                        &inputs.agent_secret_environment,
                        &context,
                    )?;
                    return Ok((None, context, inputs.agent_secret_environment));
                }
                let remaining = bounded
                    .remaining()
                    .map_err(|_| TaskRuntimeError::Deadline)?;
                let base = timeout(&resource.clock, nanos(remaining), async {
                    match base {
                        ContextBase::Command => {
                            resource.mechanism.command_context_base(&identity).await
                        }
                        ContextBase::Startup => {
                            resource.mechanism.baseline_context(&identity).await
                        }
                    }
                })
                .await
                .map_err(|_| TaskRuntimeError::Deadline)??;
                resource.ensure_open()?;
                let request = inputs.compose(base);
                validate_context_request(&identity.task_id, &request)?;
                let mut agent_request = request.clone();
                agent_request.environment.extend(
                    inputs
                        .agent_secret_environment
                        .iter()
                        .map(|(key, value)| (key.clone(), value.exposed().to_owned())),
                );
                validate_context_request(&identity.task_id, &agent_request)?;
                let remaining = bounded
                    .remaining()
                    .map_err(|_| TaskRuntimeError::Deadline)?;
                complete.set(false);
                let context = timeout(
                    &resource.clock,
                    nanos(remaining),
                    super::transfer::resolve_context(&resource, request.clone()),
                )
                .await
                .map_err(|_| TaskRuntimeError::Deadline)??;
                complete.set(true);
                resource.ensure_open()?;
                validate_effective_context(
                    &identity.task_id,
                    &inputs.agent_secret_environment,
                    &context,
                )?;
                Ok((Some(request), context, inputs.agent_secret_environment))
            })
            .await?;
        let state = Rc::get_mut(&mut self.state).ok_or(TaskRuntimeError::Uncertain)?;
        state.context = Some(context);
        state.context_request = request;
        state.agent_secret_environment = delivery;
        Ok(())
    }
}
