// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Cleanup-only recovery of retained direct native task custody after a crash.

use crate::capture::run_config::{AgentKind, DatasetConfig, EvalRunConfig, SandboxBackend};
use crate::runs::run_plan::ownership::DirectRunOwner;
use crate::runs::trial::LocalProvider;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
#[cfg(unix)]
use aiperf_core::fsio::artifact_file::open_regular_file_at;
use anyhow::{Result, bail};
use std::{path::Path, rc::Rc};

/// Reconcile only a previously bound direct Kubernetes run. The source's existing
/// journal/client/namespace/exact-UID checks remain the sole external authority.
/// No task binding, task creation, model profile preparation or scoring occurs.
/// Unresolved custody returns an error; callers may retry this same command.
pub async fn cleanup_task_custody(
    config: &EvalRunConfig,
    output: &Path,
    provider: &LocalProvider,
) -> Result<()> {
    config.validate()?;
    if config.is_suite()
        || config.agent.kind != AgentKind::Native
        || matches!(config.dataset, DatasetConfig::Instruction { .. })
        || config.sandbox.as_ref().map(|sandbox| sandbox.backend)
            != Some(SandboxBackend::Kubernetes)
    {
        bail!(
            "eval cleanup supports only a direct native Kubernetes task run; suites use eval resume"
        );
    }
    let owner = DirectRunOwner::acquire(output)?;
    owner.validate_cleanup(config)?;
    // initialize_run may create storage for new runs. Recovery must never mint
    // a replacement journal for a missing original, even if no Pods are visible.
    #[cfg(unix)]
    let custody = open_regular_file_at(owner.directory()?, "task-custody.jsonl")?;
    #[cfg(unix)]
    if !custody.metadata()?.is_file() {
        bail!("retained task custody must be a regular file");
    }
    let Some(source) = provider.task_source() else {
        bail!("eval cleanup requires the explicit task provider from the original config");
    };
    let clock: Rc<dyn Clock> = RealClock::new();
    source
        .initialize_run(owner.directory()?, owner.root_label(), &clock)
        .await?;
    if !source.quarantined_executions().is_empty() {
        bail!(
            "task custody remains unresolved; retained resources were not force-released; retry eval cleanup with the same config and original output"
        );
    }
    Ok(())
}
