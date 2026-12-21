// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Effect-free Open Lab environment preflight facts.

use std::fmt;

use super::{OpenLabEnvironmentClassV1, OpenLabOverlayTaskV1};

/// Immutable preflight facts accepted before model or sandbox execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenLabPreflightV1 {
    /// Stable suite-local task identity.
    pub task_id: String,
    /// Digest-pinned OCI image identity to give the existing environment owner.
    pub image: String,
    /// Requested platform stated by the descriptor.
    pub requested_platform: String,
    /// Resolved image platform proven by the environment owner.
    pub resolved_image_platform: String,
    /// Platform on which the task will execute.
    pub execution_platform: String,
}

impl OpenLabPreflightV1 {
    /// Validates descriptor platform facts without creating an environment or model call.
    pub fn for_task(task: &OpenLabOverlayTaskV1) -> Result<Self, OpenLabPreflightError> {
        let environment = &task.environment;
        if environment.class != OpenLabEnvironmentClassV1::GuardedDocker {
            return Err(OpenLabPreflightError::EnvironmentMismatch {
                task_id: task.id.clone(),
                class: environment.class,
            });
        }
        if environment.requested_platform != environment.resolved_image_platform
            || environment.resolved_image_platform != environment.execution_platform
        {
            return Err(OpenLabPreflightError::PlatformMismatch {
                task_id: task.id.clone(),
                requested_platform: environment.requested_platform.clone(),
                resolved_image_platform: environment.resolved_image_platform.clone(),
                execution_platform: environment.execution_platform.clone(),
            });
        }
        Ok(Self {
            task_id: task.id.clone(),
            image: format!(
                "{}@{}",
                environment.image_reference, environment.image_digest
            ),
            requested_platform: environment.requested_platform.clone(),
            resolved_image_platform: environment.resolved_image_platform.clone(),
            execution_platform: environment.execution_platform.clone(),
        })
    }
}

/// A preflight refusal before environment or model effects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenLabPreflightError {
    /// The task requests an environment class the native guarded replay path cannot contain.
    EnvironmentMismatch {
        /// Stable suite-local task identity.
        task_id: String,
        /// Descriptor containment class that was refused.
        class: OpenLabEnvironmentClassV1,
    },
    /// The requested, resolved, and execution platforms do not agree.
    PlatformMismatch {
        /// Stable suite-local task identity.
        task_id: String,
        /// Descriptor requested platform.
        requested_platform: String,
        /// Resolved image platform.
        resolved_image_platform: String,
        /// Actual task execution platform.
        execution_platform: String,
    },
    /// No task with the requested suite-local identity exists.
    UnknownTask(String),
}

impl fmt::Display for OpenLabPreflightError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EnvironmentMismatch { task_id, class } => write!(
                formatter,
                "Open Lab task {task_id:?} requires guarded_docker containment, got {class:?}"
            ),
            Self::PlatformMismatch {
                task_id,
                requested_platform,
                resolved_image_platform,
                execution_platform,
            } => write!(
                formatter,
                "Open Lab task {task_id:?} platform mismatch: requested {requested_platform:?}, resolved {resolved_image_platform:?}, execution {execution_platform:?}"
            ),
            Self::UnknownTask(task_id) => write!(formatter, "unknown Open Lab task {task_id:?}"),
        }
    }
}

impl std::error::Error for OpenLabPreflightError {}
