// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit observations of the original activation and Pod helper identities.

use crate::kubernetes::KubernetesTaskMechanism;
use crate::model::wire::task::runtime::{OwnedTaskIdentity, TargetObservation, TaskRuntimeError};
use crate::model::wire::task::topology::ServiceActivation;

/// Original helper installer name in the actual Pod constructor.
pub const HELPER_CONTAINER: &str = crate::kubernetes::pod::HELPER_CONTAINER;

impl KubernetesTaskMechanism {
    /// Revalidates the original held activation against the actual exec observation.
    pub fn revalidate_activation_for_probe(
        &self,
        target: &OwnedTaskIdentity,
        outer: &TargetObservation,
        activation: &ServiceActivation,
        inspect_stdout: &[u8],
    ) -> Result<TargetObservation, TaskRuntimeError> {
        self.revalidate_activation(target, outer, activation, inspect_stdout)
    }
}
