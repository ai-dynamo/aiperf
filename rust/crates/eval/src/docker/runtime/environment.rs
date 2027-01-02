// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Phase environment resolution over the Docker provider.

use std::collections::BTreeMap;

use crate::execution::contracts::execution::SecretProvider;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::plan::{EnvironmentPlan, PhasePlan};
use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};

/// Resolved environment data split between renderable and secret values.
#[derive(Debug)]
pub struct DockerEnvironment {
    public: BTreeMap<EnvName, String>,
    secrets: BTreeMap<EnvName, SecretValue>,
}

impl DockerEnvironment {
    /// Returns literal values that may appear in command diagnostics.
    pub fn public(&self) -> &BTreeMap<EnvName, String> {
        &self.public
    }

    /// Returns secret variable names in deterministic order.
    pub fn secret_names(&self) -> Vec<&str> {
        self.secrets.keys().map(String::as_str).collect()
    }

    pub fn secrets(&self) -> &BTreeMap<EnvName, SecretValue> {
        &self.secrets
    }
}

/// Resolves exactly the bindings needed by one execution phase.
pub fn resolve_phase_environment(
    environment: &EnvironmentPlan,
    phase: &PhasePlan,
    secrets: &dyn SecretProvider,
) -> Result<DockerEnvironment, EvalExecutionError> {
    let mut bindings = environment.env().clone();
    bindings.extend(phase.env().clone());
    resolve_bindings(bindings, secrets)
}

/// Resolves the environment baseline without activating any phase bindings.
pub fn resolve_environment(
    environment: &EnvironmentPlan,
    secrets: &dyn SecretProvider,
) -> Result<DockerEnvironment, EvalExecutionError> {
    resolve_bindings(environment.env().clone(), secrets)
}

fn resolve_bindings(
    bindings: BTreeMap<EnvName, crate::model::wire::plan::EnvBinding>,
    secrets: &dyn SecretProvider,
) -> Result<DockerEnvironment, EvalExecutionError> {
    let mut public = BTreeMap::new();
    let mut resolved_secrets = BTreeMap::new();
    for (name, binding) in bindings {
        if let Some(value) = binding.literal() {
            public.insert(name, value.to_owned());
            continue;
        }
        let reference = binding
            .secret_reference()
            .ok_or(EvalExecutionError::InvalidRecipe("environment binding"))?;
        let value = match secrets.resolve(&reference.to_owned()) {
            Ok(value) => value,
            Err(EvalExecutionError::MissingSecret(_)) => binding
                .default_value()
                .map(|value| SecretValue::new(value.to_owned()))
                .ok_or_else(|| EvalExecutionError::MissingSecret(reference.to_owned()))?,
            Err(error) => return Err(error),
        };
        resolved_secrets.insert(name, value);
    }
    Ok(DockerEnvironment {
        public,
        secrets: resolved_secrets,
    })
}
