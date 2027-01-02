// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Agent selection contracts, the host-secret seam and fail-closed sandbox
//! capability preflight.

use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};

use super::HarborSandboxRecipe;
use crate::model::wire::execution_error::{AgentCapability, EvalExecutionError};

/// Resolves named host secrets for the command phase that requires them.
pub trait SecretProvider {
    /// Resolves one declared secret reference without exposing it in diagnostics.
    fn resolve(&self, name: &EnvName) -> Result<SecretValue, EvalExecutionError>;
}

/// A native evaluation agent selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HarborAgentContract {
    /// A command supplied by the caller.
    External { required: Vec<AgentCapability> },
    /// An agent installed into the resolved sandbox image.
    Installed { required: Vec<AgentCapability> },
    /// A native graph agent executed by the runtime.
    NativeGraph { required: Vec<AgentCapability> },
}

impl HarborAgentContract {
    /// Creates an installed-agent contract.
    pub fn installed(required: Vec<AgentCapability>) -> Self {
        Self::Installed { required }
    }

    /// Returns every capability required by this contract.
    pub fn required_capabilities(&self) -> &[AgentCapability] {
        match self {
            Self::External { required }
            | Self::Installed { required }
            | Self::NativeGraph { required } => required,
        }
    }
}

/// Provider boundary for capability preflight and environment opening.
pub trait EvalSandboxFactory {
    /// Returns capabilities guaranteed by this factory.
    fn capabilities(&self) -> &[AgentCapability];

    /// Opens an already preflighted evaluation environment.
    fn open(&self, recipe: &HarborSandboxRecipe) -> Result<(), EvalExecutionError>;

    /// Rejects missing capabilities before environment opening.
    fn preflight(
        &self,
        _: &HarborSandboxRecipe,
        contract: &HarborAgentContract,
    ) -> Result<(), EvalExecutionError> {
        for required in contract.required_capabilities() {
            if !self.capabilities().contains(required) {
                return Err(EvalExecutionError::MissingCapability(*required));
            }
        }
        Ok(())
    }
}
