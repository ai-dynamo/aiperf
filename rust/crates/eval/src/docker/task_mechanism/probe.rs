// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original provider operations and read-only ownership for integration proofs.
//!
//! These accessors add no timers, waits, assertions or alternate lifecycle paths.

use super::*;
use std::any::Any;

pub use super::connection::{ConnectionSelectionProbe, daemon_site};

/// Parsed, materialized Docker config observed by the actual provider parser.
pub struct ContainerConfigProbe {
    /// Image/container startup working directory.
    pub working_directory: String,
    /// Exact configured user, empty when absent.
    pub user: String,
    /// Exact configured hostname.
    pub hostname: String,
    /// Materialized environment with the provider's duplicate-key semantics.
    pub environment: BTreeMap<String, String>,
}

/// Parse with the production parser and project its read-only result.
pub fn parse_container_config(raw: &[u8]) -> Result<ContainerConfigProbe, TaskRuntimeError> {
    let config = super::parse_container_config(raw)?;
    Ok(ContainerConfigProbe {
        working_directory: config.working_directory,
        user: config.user,
        hostname: config.hostname,
        environment: config.environment,
    })
}

/// Current retained preparation references for one never-reused task entry.
pub struct PreparationEntryProbe {
    /// The original entry still retains unresolved preparation strongly.
    pub has_unresolved: bool,
    /// The entry's original weak preparation reference remains live.
    pub has_preparation: bool,
}

/// Read-only original binding and material state, without acquiring new custody.
#[cfg(unix)]
pub struct BoundPreparationProbe {
    /// Revalidation of the original retained scope, absent if it was never bound.
    pub ownership: Option<Result<(), TaskRuntimeError>>,
    /// Original retained material directory, absent if it was never established.
    pub material_root: Option<PathBuf>,
}

/// Observe the actual provider-owned preparation behind the public opaque handle.
#[cfg(unix)]
pub fn bound_preparation(provider: &dyn Any) -> Option<BoundPreparationProbe> {
    let prepared = provider.downcast_ref::<PreparedDockerTask>()?;
    Some(BoundPreparationProbe {
        ownership: prepared.ownership.get().map(|scope| scope.revalidate()),
        material_root: prepared
            .material
            .get()
            .map(|material| material.root.clone()),
    })
}

impl DockerTaskMechanism {
    /// Retain the mechanism's actual injected clock without constructing another.
    pub fn clock_for_probe(&self) -> Rc<dyn Clock> {
        self.clock.clone()
    }

    /// Replace only the mechanism clock; independently retained watchdogs stay intact.
    pub fn replace_clock_for_probe(&mut self, clock: Rc<dyn Clock>) {
        self.clock = clock;
    }

    /// Qualify the original connection using the production admission path.
    pub async fn qualified_connection_for_probe(&self) -> Result<(), TaskRuntimeError> {
        self.qualified_connection().await.map(|_| ())
    }

    /// Ensure the public network through the original provider operation.
    pub async fn ensure_public_network_for_probe(&self) -> Result<(), TaskRuntimeError> {
        self.ensure_public_network().await
    }

    /// Retain the actual original connection selection, not an ambient reconstruction.
    pub fn selection_for_probe(&self) -> ConnectionSelectionProbe {
        ConnectionSelectionProbe {
            selection: self.selection.clone(),
        }
    }

    /// Replace the original selection without changing an already-qualified connection.
    pub fn replace_selection_for_probe(&mut self, selection: ConnectionSelectionProbe) {
        self.selection = selection.selection;
    }

    /// Build a fresh mechanism over the exact retained selection.
    pub fn with_selection_for_probe(
        clock: Rc<dyn Clock>,
        selection: ConnectionSelectionProbe,
        cli: &str,
    ) -> Result<Self, TaskRuntimeError> {
        let mut mechanism = Self::with_selection(clock, selection.selection)?;
        mechanism.cli = cli.to_owned();
        Ok(mechanism)
    }

    /// Observe strong and weak references in the actual original preparation entry.
    pub fn preparation_entry_for_probe(&self, task_id: &str) -> Option<PreparationEntryProbe> {
        self.prepared
            .borrow()
            .get(task_id)
            .map(|entry| PreparationEntryProbe {
                has_unresolved: entry.unresolved.is_some(),
                has_preparation: entry.preparation.upgrade().is_some(),
            })
    }

    /// Exact fixture binary already retained by this mechanism.
    pub fn cli_for_probe(&self) -> &str {
        &self.cli
    }

    /// Network policy retained by the actual identity-validated preparation.
    pub fn preparation_network_for_probe(
        &self,
        identity: &OwnedTaskIdentity,
    ) -> Result<String, TaskRuntimeError> {
        Ok(self.preparation(identity)?.network_lease.clone())
    }

    /// Number of original never-reused task entries, including retired tombstones.
    pub fn preparation_count_for_probe(&self) -> usize {
        self.prepared.borrow().len()
    }
}
