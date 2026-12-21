// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nonwaiting graph worker census followed by supervised ordinary-output drains.

use super::phase_ownership::GraphPhaseRunFailure;
use super::*;
#[cfg(test)]
use anyhow::anyhow;
use anyhow::ensure;
use {
    crate::kernel::output_worker::DrainedOutput, crate::kernel::output_worker::PendingOutputDrain,
};

type SetupIntake = (
    Option<usize>,
    usize,
    std::sync::mpsc::Receiver<SelectedShardHandoff>,
);

/// Setup can fail after a partial roster has already closed its output owners.
/// Retain those completion receivers until the async run owner reconciles them.
pub struct GraphSelectedSetupFailure {
    source: anyhow::Error,
    // Error-only custody must be Sync for anyhow; this is never a hot-path lock.
    intake: std::sync::Mutex<Option<SetupIntake>>,
}

impl GraphSelectedSetupFailure {
    pub fn wrap(
        source: anyhow::Error,
        expected: Option<usize>,
        maximum: usize,
        receiver: Option<std::sync::mpsc::Receiver<SelectedShardHandoff>>,
    ) -> anyhow::Error {
        match receiver {
            Some(receiver) => anyhow::Error::new(Self {
                source,
                intake: std::sync::Mutex::new(Some((expected, maximum, receiver))),
            }),
            None => source,
        }
    }
}

impl std::fmt::Debug for GraphSelectedSetupFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("GraphSelectedSetupFailure")
            .field(&self.source)
            .finish()
    }
}

impl std::fmt::Display for GraphSelectedSetupFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.source, formatter)
    }
}

impl std::error::Error for GraphSelectedSetupFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref())
    }
}

/// All reachable closed owners plus census faults. No writer is awaited here.
pub struct SelectedShardCensus {
    pending: Vec<PendingOutputDrain>,
    errors: Vec<String>,
}

impl SelectedShardCensus {
    fn collect_phase(
        &mut self,
        expected: Option<usize>,
        maximum: usize,
        receiver: std::sync::mpsc::Receiver<SelectedShardHandoff>,
    ) {
        let mut handoffs = 0usize;
        loop {
            match receiver.try_recv() {
                Ok(handoff) => {
                    handoffs += 1;
                    match handoff {
                        Ok(pending) => self.pending.push(pending),
                        Err(error) => self
                            .errors
                            .push(format!("selected outputs worker handoff failed: {error}")),
                    }
                    if handoffs > maximum {
                        self.errors.push(format!(
                            "selected outputs intake received more than {maximum} worker handoffs"
                        ));
                        break;
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.errors.push(
                        "selected outputs worker sender retained after placement teardown".into(),
                    );
                    break;
                }
            }
        }
        if let Some(width) = expected
            && handoffs != width
        {
            self.errors.push(format!("selected outputs intake received {handoffs} worker handoff(s) for {width} admitted workers"));
        }
    }

    fn collect_setup_failure(&mut self, error: &mut anyhow::Error) {
        if let Some(setup) = error.downcast_mut::<GraphSelectedSetupFailure>() {
            let intake = match setup.intake.get_mut() {
                Ok(intake) => intake.take(),
                Err(poisoned) => {
                    self.errors
                        .push("selected outputs setup custody was poisoned".into());
                    poisoned.into_inner().take()
                }
            };
            if let Some((expected, maximum, receiver)) = intake {
                self.collect_phase(expected, maximum, receiver);
            }
        }
    }

    /// Reconcile every discovered owner even when census or another drain failed.
    pub async fn drain(mut self) -> Result<Vec<DrainedOutput>> {
        let mut drained = Vec::with_capacity(self.pending.len());
        for pending in self.pending {
            match pending.drain().await {
                Ok(output) => drained.push(output),
                Err(error) => self
                    .errors
                    .push(format!("selected outputs worker drain failed: {error}")),
            }
        }
        ensure!(self.errors.is_empty(), "{}", self.errors.join("; "));
        Ok(drained)
    }
}

/// Inspect the complete admitted roster without blocking its teardown reactor.
/// Only after every receiver has been inspected may the returned census drain.
pub fn collect_selected_shards(
    intake: Vec<(usize, std::sync::mpsc::Receiver<SelectedShardHandoff>)>,
) -> SelectedShardCensus {
    let mut census = SelectedShardCensus {
        pending: Vec::new(),
        errors: Vec::new(),
    };
    for (width, receiver) in intake {
        census.collect_phase(Some(width), width, receiver);
    }
    census
}

/// Reconcile a failed no-work setup before returning its original execution error.
pub async fn drain_selected_setup_failure(mut error: anyhow::Error) -> anyhow::Error {
    let mut census = collect_selected_shards(Vec::new());
    census.collect_setup_failure(&mut error);
    match census.drain().await {
        Ok(_) => error,
        Err(output) => error.context(format!(
            "graph selected output setup cleanup also failed: {output:#}"
        )),
    }
}

pub(super) async fn finish_selected_graph_result(
    execution: Result<aiperf_workloads::graph::phase_runtime::GraphPhaseRunOutput>,
    intake: Vec<(usize, std::sync::mpsc::Receiver<SelectedShardHandoff>)>,
) -> Result<GraphPhaseRunOutput> {
    let mut execution = into_native_execution(execution);
    let mut census = collect_selected_shards(intake);
    if let Err(error) = &mut execution {
        census.collect_setup_failure(error);
    }
    let selected = census.drain().await;
    match (execution, selected) {
        (Ok(mut output), Ok(selected)) => {
            output.selected_outputs = selected;
            Ok(output)
        }
        (Err(mut execution), Ok(selected)) => {
            if let Some(partial) = execution.downcast_mut::<GraphPhaseRunFailure>() {
                partial.partial.selected_outputs = selected;
            }
            Err(execution)
        }
        (Ok(_), Err(output)) => Err(output),
        (Err(execution), Err(output)) => Err(execution.context(format!(
            "graph selected output finalization also failed: {output:#}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::fsio::results_root::PreparedResultsRoot;
    use aiperf_core::model::metrics::MetricsConfig;
    use {
        crate::kernel::output_worker::OutputProducer, crate::kernel::output_worker::OutputWorker,
    };
    use {
        aiperf_results::records::selected_outputs::FragmentPresence,
        aiperf_results::records::selected_outputs::SelectedOutputsSpool,
    };

    fn producer(output: &OutputWorker, path: &Path) -> OutputProducer {
        let root = PreparedResultsRoot::prepare(path).unwrap();
        output
            .handle()
            .adopt_selected(
                SelectedOutputsSpool::new(
                    crate::kernel::results_marker::selected_outputs_scratch(&root).unwrap(),
                    FragmentPresence::Present,
                ),
                MetricsConfig::default(),
                None,
            )
            .unwrap()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn census_visits_all_phases_before_waiting_and_drains_despite_missing_worker() {
        let dir = tempfile::tempdir().unwrap();
        let output = OutputWorker::start().unwrap();
        let first = producer(&output, dir.path());
        let second = producer(&output, dir.path());
        let (_, release) = output.handle().gate_for_test().await.unwrap();
        let (tx_a, rx_a) = std::sync::mpsc::sync_channel(2);
        let (tx_b, rx_b) = std::sync::mpsc::sync_channel(1);
        assert!(tx_a.send(Ok(first.close().unwrap())).is_ok());
        assert!(tx_b.send(Ok(second.close().unwrap())).is_ok());
        drop(tx_a);
        drop(tx_b);
        let census = collect_selected_shards(vec![(2, rx_a), (1, rx_b)]);
        assert_eq!(
            census.pending.len(),
            2,
            "the later phase was visited despite the first phase's short census"
        );
        assert!(
            census
                .errors
                .iter()
                .any(|error| error.contains("for 2 admitted workers"))
        );
        release.send(false).unwrap();
        let error = census
            .drain()
            .await
            .err()
            .expect("short census remains fatal after drain");
        assert!(error.to_string().contains("for 2 admitted workers"));
        assert!(
            output.handle().failures().borrow().is_none(),
            "all completion receivers were reconciled"
        );
        output.shutdown().await.unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn earlier_failed_drain_does_not_abandon_later_owner() {
        let dir = tempfile::tempdir().unwrap();
        let failed = OutputWorker::start().unwrap();
        let healthy = OutputWorker::start().unwrap();
        let first = producer(&failed, dir.path());
        let second = producer(&healthy, dir.path());
        first.abort();
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        assert!(tx.send(Ok(first.close().unwrap())).is_ok());
        assert!(tx.send(Ok(second.close().unwrap())).is_ok());
        drop(tx);
        let error = collect_selected_shards(vec![(2, rx)])
            .drain()
            .await
            .err()
            .expect("revoked owner drain must fail");
        assert!(error.to_string().contains("drain failed"));
        assert!(healthy.handle().failures().borrow().is_none());
        healthy.shutdown().await.unwrap();
        assert!(failed.shutdown().await.is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn partial_startup_failure_keeps_primary_error_and_reconciles_constructed_owners() {
        let dir = tempfile::tempdir().unwrap();
        let output = OutputWorker::start().unwrap();
        let owner = producer(&output, dir.path());
        let (tx, rx) = std::sync::mpsc::sync_channel(8);
        assert!(tx.send(Ok(owner.close().unwrap())).is_ok());
        drop(tx);
        let failure = GraphSelectedSetupFailure::wrap(
            anyhow!("original graph setup failure"),
            None,
            8,
            Some(rx),
        );
        let error = drain_selected_setup_failure(failure).await;
        assert_eq!(error.to_string(), "original graph setup failure");
        assert!(output.handle().failures().borrow().is_none());
        output.shutdown().await.unwrap();
    }
}
