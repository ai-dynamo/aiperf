// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-private phase-scoped environment resolution, retained before task effects.

use crate::capture::run_config::EvalRunConfig;
use crate::model::wire::plan::{BenchmarkStepPlan, EnvBinding, EnvironmentPlan};
use crate::source::import::ImportedTask;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};
use std::collections::BTreeMap;

/// A content-free private-input resolution or installation refusal.
#[derive(Debug, thiserror::Error)]
pub enum TaskEnvironmentError {
    /// A required binding could not be resolved faithfully.
    #[error("a required task environment variable is unavailable")]
    Unavailable,
    /// Package and step selection must be valid for preparation and installation.
    #[error("resolved task environment does not match the bound package or selected step")]
    BindingMismatch,
}

/// Move-only host-private values. No serialization or diagnostic value projection exists.
pub struct ResolvedTaskEnvironment {
    package_identity: Option<ArtifactDigest>,
    step_ordinal: usize,
    has_opaque_inputs: bool,
    parts: ResolvedEnvironmentParts,
}

impl ResolvedTaskEnvironment {
    /// Whether effective operator overrides or actual host reads require run-scoped comparison.
    pub fn has_opaque_inputs(&self) -> bool {
        self.has_opaque_inputs
    }

    pub(crate) fn into_parts(
        self,
        step_ordinal: usize,
        package_identity: Option<ArtifactDigest>,
    ) -> Result<ResolvedEnvironmentParts, TaskEnvironmentError> {
        if self.step_ordinal != step_ordinal || self.package_identity != package_identity {
            return Err(TaskEnvironmentError::BindingMismatch);
        }
        Ok(self.parts)
    }
}

pub(crate) struct ResolvedEnvironmentParts {
    pub(crate) agent_environment_values: BTreeMap<EnvName, SecretValue>,
    pub(crate) verifier_environment_values: BTreeMap<EnvName, SecretValue>,
    pub(crate) agent_readiness_values: BTreeMap<EnvName, SecretValue>,
    pub(crate) verifier_readiness_values: BTreeMap<EnvName, SecretValue>,
    pub(crate) output_redactions: [Vec<SecretValue>; 2],
}

pub(crate) struct EnvironmentBindingViews<'a> {
    pub(crate) package_identity: Option<ArtifactDigest>,
    pub(crate) step_ordinal: usize,
    pub(crate) agent: &'a BTreeMap<String, EnvBinding>,
    pub(crate) verifier: &'a BTreeMap<String, EnvBinding>,
    pub(crate) agent_readiness: Option<&'a BTreeMap<String, EnvBinding>>,
    pub(crate) verifier_readiness: Option<&'a BTreeMap<String, EnvBinding>>,
}

/// Resolves one original plan ordinal and admitted overrides before binding or image effects.
/// Each role retains its original lookup order; installation never re-reads inputs.
pub fn prepare_task_environment(
    imported: &ImportedTask,
    step_ordinal: usize,
    config: &EvalRunConfig,
    mut lookup: impl FnMut(&str) -> Option<String>,
) -> Result<ResolvedTaskEnvironment, TaskEnvironmentError> {
    let plan = imported.package.execution_plan();
    let step = plan
        .steps()
        .get(step_ordinal)
        .ok_or(TaskEnvironmentError::BindingMismatch)?;
    let (agent, verifier) = authored_environment_bindings(plan.environment(), step);
    resolve_bindings(
        EnvironmentBindingViews {
            package_identity: Some(imported.package.identity_digest()),
            step_ordinal,
            agent: &agent,
            verifier: &verifier,
            agent_readiness: Some(plan.environment().env()),
            verifier_readiness: Some(step.verifier().environment().env()),
        },
        &config.agent.env,
        &config.verifier.env,
        |name| {
            config
                .task_environment
                .get(name)
                .map(|value| value.exposed().to_owned())
                .or_else(|| lookup(name))
        },
    )
}

/// Resolves one original ordinal's verifier startup/execution inputs for a new verification pass.
/// Agent-only overrides and host bindings are not read; package scope and redaction remain intact.
pub fn prepare_verifier_environment(
    imported: &ImportedTask,
    step_ordinal: usize,
    config: &EvalRunConfig,
    mut lookup: impl FnMut(&str) -> Option<String>,
) -> Result<ResolvedTaskEnvironment, TaskEnvironmentError> {
    let plan = imported.package.execution_plan();
    let step = plan
        .steps()
        .get(step_ordinal)
        .ok_or(TaskEnvironmentError::BindingMismatch)?;
    let (_, verifier) = authored_environment_bindings(plan.environment(), step);
    let empty_bindings = BTreeMap::new();
    resolve_bindings(
        EnvironmentBindingViews {
            package_identity: Some(imported.package.identity_digest()),
            step_ordinal,
            agent: &empty_bindings,
            verifier: &verifier,
            agent_readiness: None,
            verifier_readiness: Some(step.verifier().environment().env()),
        },
        &BTreeMap::new(),
        &config.verifier.env,
        |name| {
            config
                .task_environment
                .get(name)
                .map(|value| value.exposed().to_owned())
                .or_else(|| lookup(name))
        },
    )
}

pub(crate) fn authored_environment_bindings(
    environment: &EnvironmentPlan,
    step: &BenchmarkStepPlan,
) -> (BTreeMap<String, EnvBinding>, BTreeMap<String, EnvBinding>) {
    let verifier = step.verifier();
    let agent_environment_bindings: BTreeMap<_, _> = environment
        .env()
        .iter()
        .chain(step.agent().env())
        .map(|(key, binding)| (key.clone(), binding.clone()))
        .collect();
    let verifier_environment_bindings: BTreeMap<_, _> = verifier
        .environment()
        .env()
        .iter()
        .chain(verifier.phase().env())
        .map(|(key, binding)| (key.clone(), binding.clone()))
        .collect();
    (agent_environment_bindings, verifier_environment_bindings)
}

pub(crate) fn resolve_bindings(
    bindings: EnvironmentBindingViews<'_>,
    agent: &BTreeMap<String, String>,
    verifier: &BTreeMap<String, String>,
    mut lookup: impl FnMut(&str) -> Option<String>,
) -> Result<ResolvedTaskEnvironment, TaskEnvironmentError> {
    let failure = || TaskEnvironmentError::Unavailable;
    let mut has_opaque_inputs = !agent.is_empty() || !verifier.is_empty();
    let mut resolve = |bindings: &BTreeMap<String, crate::model::wire::plan::EnvBinding>,
                       overrides: &BTreeMap<String, String>| {
        let mut bindings = bindings.clone();
        for (name, value) in overrides {
            if name.is_empty() || name.contains(['=', '\0']) {
                return Err(failure());
            }
            bindings.insert(
                name.clone(),
                crate::model::wire::plan::EnvBinding::parse(value).map_err(|_| failure())?,
            );
        }
        let mut values = BTreeMap::new();
        let mut redactions = Vec::new();
        for (name, binding) in bindings {
            let mut is_host_resolved = false;
            let value = binding
                .resolve_with(|name| {
                    let value = lookup(name);
                    is_host_resolved = value.is_some();
                    has_opaque_inputs |= is_host_resolved;
                    value
                })
                .map_err(|_| failure())?;
            if name.is_empty() || name.contains(['=', '\0']) || value.contains('\0') {
                return Err(failure());
            }
            if binding.needs_persistence_redaction(&name, is_host_resolved) && !value.is_empty() {
                redactions.push(SecretValue::new(value.clone()));
            }
            values.insert(name, SecretValue::new(value));
        }
        Ok((values, redactions))
    };
    // Resolve both first: a missing verifier input cannot leave a half-bound task.
    let (agent, mut agent_redactions) = resolve(bindings.agent, agent)?;
    let (verifier, mut verifier_redactions) = resolve(bindings.verifier, verifier)?;
    let empty = BTreeMap::new();
    let (agent_readiness, agent_readiness_redactions) =
        resolve(bindings.agent_readiness.unwrap_or(&empty), &BTreeMap::new())?;
    let (verifier_readiness, verifier_readiness_redactions) = resolve(
        bindings.verifier_readiness.unwrap_or(&empty),
        &BTreeMap::new(),
    )?;

    agent_redactions.extend(agent_readiness_redactions);
    verifier_redactions.extend(verifier_readiness_redactions);
    // Verification can observe files left by Agent; the reverse authority
    // flow is forbidden. Never import verifier-only values into Agent
    // model-history/trajectory persistence.
    verifier_redactions.extend(agent_redactions.iter().cloned());

    Ok(ResolvedTaskEnvironment {
        package_identity: bindings.package_identity,
        step_ordinal: bindings.step_ordinal,
        has_opaque_inputs,
        parts: ResolvedEnvironmentParts {
            agent_environment_values: agent,
            verifier_environment_values: verifier,
            agent_readiness_values: agent_readiness,
            verifier_readiness_values: verifier_readiness,
            output_redactions: [agent_redactions, verifier_redactions],
        },
    })
}
