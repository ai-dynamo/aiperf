// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Profiling-phase server-profiler sidecar composition.

use std::cell::Cell;
use std::rc::Rc;

use anyhow::Result;

use crate::capture::control_hooks::ServerProfilerCoordinator;
use crate::kernel::distributed_hooks::WorkerGroupPhaseSignal;
use aiperf_core::model::distributed::ModuloWorkerGroupPartition;
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use aiperf_workloads::timing::LocalPhaseFuture;

/// Build the profiling-phase sidecar for one phase name.
pub fn sidecar(
    coordinator: Rc<ServerProfilerCoordinator>,
    phase_name: impl Into<String>,
) -> Rc<dyn ScheduledPhaseSidecar> {
    let phase_name = phase_name.into();
    let partitioned = ModuloWorkerGroupPartition::from_env().is_some();
    let hooks_registered = crate::kernel::distributed_hooks::global_distributed_hooks().is_some();
    if partitioned && hooks_registered {
        return Rc::new(ServerProfilerSidecar {
            mode: ServerProfilerMode::Distributed { phase_name },
        });
    }
    if partitioned && !hooks_registered {
        tracing::debug!(
            phase_name,
            "worker-group partition env set but no distributed hooks registered; \
             falling back to local server-profiler mode"
        );
    }
    Rc::new(ServerProfilerSidecar {
        mode: ServerProfilerMode::Local {
            coordinator,
            has_ownership: Rc::new(Cell::new(false)),
        },
    })
}

struct ServerProfilerSidecar {
    mode: ServerProfilerMode,
}

enum ServerProfilerMode {
    Local {
        coordinator: Rc<ServerProfilerCoordinator>,
        has_ownership: Rc<Cell<bool>>,
    },
    Distributed {
        phase_name: String,
    },
}

impl ScheduledPhaseSidecar for ServerProfilerSidecar {
    fn start(&self) -> LocalPhaseFuture<Result<()>> {
        match &self.mode {
            ServerProfilerMode::Local {
                coordinator,
                has_ownership,
            } => {
                let coordinator = coordinator.clone();
                let has_ownership = has_ownership.clone();
                Box::pin(async move {
                    coordinator.acquire().await?;
                    has_ownership.set(true);
                    Ok(())
                })
            }
            ServerProfilerMode::Distributed { phase_name } => {
                let phase_name = phase_name.clone();
                Box::pin(async move {
                    let hooks = crate::kernel::distributed_hooks::global_distributed_hooks()
                        .ok_or_else(|| anyhow::anyhow!("no distributed hooks registered"))?;
                    hooks
                        .send_controller_phase_signal(&phase_name, WorkerGroupPhaseSignal::Ready)
                        .await?;
                    hooks.await_controller_phase_advance(&phase_name).await?;
                    Ok(())
                })
            }
        }
    }

    fn finish(&self) -> LocalPhaseFuture<Result<()>> {
        match &self.mode {
            ServerProfilerMode::Local {
                coordinator,
                has_ownership,
            } => {
                let coordinator = coordinator.clone();
                let has_ownership = has_ownership.clone();
                Box::pin(async move {
                    if !has_ownership.replace(false) {
                        return Ok(());
                    }
                    if let Err(error) = coordinator.release().await {
                        tracing::warn!(
                            error = %error,
                            "server profiler stop failed after profiling drain"
                        );
                    }
                    Ok(())
                })
            }
            ServerProfilerMode::Distributed { phase_name } => {
                let phase_name = phase_name.clone();
                Box::pin(async move {
                    let hooks = crate::kernel::distributed_hooks::global_distributed_hooks()
                        .ok_or_else(|| anyhow::anyhow!("no distributed hooks registered"))?;
                    hooks
                        .send_controller_phase_signal(&phase_name, WorkerGroupPhaseSignal::Complete)
                        .await?;
                    Ok(())
                })
            }
        }
    }
}
