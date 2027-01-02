// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual terminal thread and finalizer ownership for integration proof.

use super::*;

impl WorkerGroupOtelDrainRelease {
    /// Transfer fixture-created channels and terminal thread into the actual guard.
    pub fn from_parts_for_probe(
        worker_group_id: u32,
        release: tokio::sync::oneshot::Receiver<()>,
        complete: tokio::sync::oneshot::Sender<()>,
        thread: std::thread::JoinHandle<Result<()>>,
    ) -> Self {
        Self {
            worker_group_id,
            #[cfg(debug_assertions)]
            wait_started: None,
            release: Some(release),
            complete: Some(complete),
            thread: Some(thread),
        }
    }
    /// Observe the actual guard's retained terminal thread ownership.
    pub fn has_thread_for_probe(&self) -> bool {
        self.thread.is_some()
    }
}

/// Execute the actual release-versus-completion authorization race.
pub async fn terminal_otel_drain_authorized(
    worker_group_id: u32,
    report_commit: impl std::future::Future<Output = Result<()>>,
    release_sender: tokio::sync::oneshot::Sender<()>,
    complete_receiver: tokio::sync::oneshot::Receiver<()>,
) -> Result<bool> {
    super::terminal_otel_drain_authorized(
        worker_group_id,
        report_commit,
        release_sender,
        complete_receiver,
    )
    .await
}

/// The actual dedicated worker-group finalizer host.
pub struct FinalizerHost(crate::distributed::worker_group::host::WorkerGroupHost);
impl FinalizerHost {
    /// Start the production host with integration-owned connection fixtures.
    pub fn start(
        coordinate: String,
        group: u32,
        bootstrap: std::sync::Arc<aiperf_core::protocol::controller::PrivateBootstrapMaterial>,
    ) -> Result<Self> {
        crate::distributed::worker_group::host::WorkerGroupHost::start(coordinate, group, bootstrap)
            .map(Self)
    }
    /// Execute the production absolute finalization deadline, including connection.
    pub async fn send_finalized(&self, group: u32, timeout: std::time::Duration) -> Result<()> {
        super::send_worker_group_finalized(&self.0, group, 0, false, timeout).await
    }
}

/// Run the actual source-validation path before START admission.
pub async fn preflight_worker_group_run(
    run: &aiperf_core::config::model::BenchmarkRun,
    overrides: &mut aiperf_workloads::input::prepared_source::PreparedSourceOverrides,
) -> Result<(), String> {
    super::preflight_worker_group_run(run, overrides).await
}
