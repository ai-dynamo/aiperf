// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Complete explicit access to the actual collector and summary job owners.

use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_results::metrics::MetricsAccumulator;
use std::{rc::Rc, time::Duration};
use tokio::sync::{mpsc::UnboundedReceiver, oneshot};
use {
    crate::capture::execute::capture_service::processors::ScheduledShardOutcome,
    crate::capture::execute::sharded_live::LiveTickSummary,
    crate::capture::execute::sharded_live::ShardedLiveInputs,
};

/// An owned actual diagnostics receiver, without exposing private event internals.
pub struct ShardDiagnosticsReceiver(
    UnboundedReceiver<aiperf_workloads::scheduled_phase::runtime::ShardPhaseDiagnosticsEvent>,
);

/// Complete caller-authored phase collection inputs.
pub struct ShardPhaseInputs {
    /// Every admitted phase's configuration.
    pub configs: Vec<aiperf_workloads::timing::PhaseConfig>,
    /// Actual run cancellation authority, if supplied.
    pub cancellation: Option<RunCancellation>,
    /// Retained startup failure, if any.
    pub startup_error: Option<anyhow::Error>,
}

/// Every argument accepted by the actual worker-result collector, with no defaults.
pub struct CollectWorkerResultsInputs {
    /// Admitted worker count.
    pub workers: usize,
    /// Caller-selected live publication cadence.
    pub live_interval: Duration,
    /// Actual coordinator clock, unchanged by this transfer.
    pub coordinator_clock: Rc<dyn Clock>,
    /// Actual optional live input owners.
    pub live: Option<ShardedLiveInputs>,
    /// Actual shard result channel.
    pub result_rx: UnboundedReceiver<(usize, anyhow::Result<ScheduledShardOutcome>)>,
    /// Caller-selected optional diagnostics channel.
    pub diagnostics_rx: Option<ShardDiagnosticsReceiver>,
    /// Complete phase collection inputs.
    pub phases: ShardPhaseInputs,
}

/// Drive the actual result collector with every caller-supplied input.
pub async fn collect_worker_results(
    inputs: CollectWorkerResultsInputs,
) -> anyhow::Result<(Vec<Option<anyhow::Result<ScheduledShardOutcome>>>, i64)> {
    super::collect_worker_results(
        inputs.workers,
        inputs.live_interval,
        inputs.coordinator_clock,
        inputs.live,
        inputs.result_rx,
        inputs.diagnostics_rx.map(|receiver| receiver.0),
        super::ShardPhaseInputs {
            configs: inputs.phases.configs,
            cancellation: inputs.phases.cancellation,
            startup_error: inputs.phases.startup_error,
        },
    )
    .await
}

/// Run the actual terminal shard merge and owner cleanup.
pub async fn merge_shards(
    shards: Vec<Option<anyhow::Result<ScheduledShardOutcome>>>,
    shutdown: anyhow::Result<()>,
    admitted: usize,
    startup_error: Option<anyhow::Error>,
) -> anyhow::Result<ScheduledShardOutcome> {
    super::merge_shards(shards, shutdown, admitted, startup_error, None, None).await
}

/// Spawn the original blocking summary job, retaining its real join handle.
pub fn spawn_summary_job(
    snapshot: MetricsAccumulator,
) -> tokio::task::JoinHandle<(Result<LiveTickSummary, ()>, MetricsAccumulator)> {
    super::spawn_summary_job(snapshot)
}

/// Drive the actual centralized live owner with the caller's clock and done channel.
pub async fn drive_centralized_live(
    live_interval: Duration,
    coordinator_clock: Rc<dyn Clock>,
    live: ShardedLiveInputs,
    done: oneshot::Receiver<()>,
) {
    super::drive_centralized_live(live_interval, coordinator_clock, live, done, None).await;
}
