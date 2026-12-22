// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-owned ordinary-output failure observation and unconditional thread joining.

use std::future::Future;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::CancelOutcome;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_core::clock::cancellation::RunCancellationError;
use anyhow::{Context, Result};

use crate::kernel::output_worker::OutputWorker;
use crate::runtime::execute::entrypoints::NativeExecutionOutcome;

pub(super) async fn execute(
    worker: OutputWorker,
    cancellation: RunCancellation,
    clock: Rc<dyn Clock>,
    execution: impl Future<Output = Result<NativeExecutionOutcome>>,
) -> Result<NativeExecutionOutcome> {
    let handle = worker.handle();
    let supervision = supervise(worker, cancellation, execution);
    // Never create diagnostic timers in the strict virtual-clock driver. Real
    // runs without this debug target enabled retain the unsampled path too.
    if clock.is_virtual() || !tracing::enabled!(tracing::Level::DEBUG) {
        return supervision.await;
    }
    let mut supervision = std::pin::pin!(supervision);
    loop {
        sample_backlog(clock.as_ref(), &handle);
        tokio::select! {
            biased;
            result = &mut supervision => {
                sample_backlog(clock.as_ref(), &handle);
                return result;
            }
            () = clock.clone().sleep(1_000_000_000) => {}
        }
    }
}

fn sample_backlog(clock: &dyn Clock, handle: &crate::kernel::output_worker::OutputWorkerHandle) {
    let backlog = handle.backlog();
    // Separate atomic readings are diagnostic samples, not identity receipts.
    tracing::debug!(
        sample_ns = clock.now_ns(),
        pending_records = backlog.pending_records,
        retained_payload_bytes = backlog.retained_payload_bytes,
        high_water_records = backlog.high_water_records,
        high_water_payload_bytes = backlog.high_water_payload_bytes,
        accepted_record_commands = backlog.accepted_record_commands,
        processed_record_commands = backlog.processed_record_commands,
        "ordinary output backlog sample"
    );
}

async fn supervise(
    worker: OutputWorker,
    cancellation: RunCancellation,
    execution: impl Future<Output = Result<NativeExecutionOutcome>>,
) -> Result<NativeExecutionOutcome> {
    let handle = worker.handle();
    let mut failures = handle.failures();
    let mut execution = std::pin::pin!(execution);
    let mut output_failure = None;
    let mut did_cancel_for_output = false;
    let result = tokio::select! {
        biased;
        result = &mut execution => result,
        failure = async {
            failures
                .wait_for(Option::is_some)
                .await
                .map(|failure| failure.clone())
                .context("ordinary output failure notification closed")
        } => {
            output_failure = Some(match failure {
                Ok(Some(failure)) => anyhow::Error::new(failure),
                Ok(None) => anyhow::anyhow!("ordinary output notification lacks its failure"),
                Err(error) => error,
            });
            did_cancel_for_output =
                cancellation.cancel_with_outcome() == CancelOutcome::Accepted;
            // Keep polling the same operation owner: dropping it here would skip
            // executor shutdown, terminal accounting and stopped-shard census.
            execution.await
        }
    };
    let shutdown_failure = worker.shutdown().await.err();
    let output_failure = output_failure.or_else(|| shutdown_failure.map(anyhow::Error::new));
    tracing::debug!(backlog = ?handle.backlog(), "ordinary output reconciliation complete");
    if result.is_err() || output_failure.is_some() {
        tracing::warn!(
            publication_status = ?handle.publication_status(),
            publication_receipt = ?handle.publication_receipt(),
            "failed run retains the actual selected publication disposition"
        );
    }
    reconcile(result, output_failure, did_cancel_for_output)
}

fn reconcile(
    execution: Result<NativeExecutionOutcome>,
    output_failure: Option<anyhow::Error>,
    did_cancel_for_output: bool,
) -> Result<NativeExecutionOutcome> {
    let Some(output_failure) = output_failure else {
        return execution;
    };
    match execution {
        Ok(outcome) => match outcome.deferred_execution_failure {
            Some(failure) => Err(failure.with_secondary(output_failure)),
            None => Err(output_failure),
        },
        Err(error) if did_cancel_for_output && error.is::<RunCancellationError>() => {
            Err(output_failure
                .context(format!("execution stopped after output failure: {error:#}")))
        }
        Err(error) => {
            Err(error.context(format!("ordinary output also failed: {output_failure:#}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use aiperf_core::model::metrics::MetricsConfig;
    use aiperf_results::records::selected_outputs::{
        FragmentPresence, SelectedOutputsScratch, SelectedOutputsSpool,
    };

    use super::*;

    fn selected_producer(worker: &OutputWorker) -> crate::kernel::output_worker::OutputProducer {
        let spool = SelectedOutputsSpool::new(
            SelectedOutputsScratch::new(
                tempfile::tempfile().unwrap(),
                tempfile::tempfile().unwrap(),
                tempfile::tempfile().unwrap(),
            )
            .unwrap(),
            FragmentPresence::Present,
        );
        worker
            .handle()
            .adopt_selected(spool, MetricsConfig::default(), None)
            .unwrap()
    }

    #[test]
    fn debug_sampling_does_not_add_virtual_clock_events() {
        struct ClockProbe {
            inner: Rc<aiperf_core::clock::SimClock>,
            sleeps: Rc<Cell<usize>>,
        }

        impl Clock for ClockProbe {
            fn now_ns(&self) -> i64 {
                self.inner.now_ns()
            }

            fn sleep(
                self: Rc<Self>,
                duration_ns: i64,
            ) -> std::pin::Pin<Box<dyn Future<Output = ()>>> {
                self.sleeps.set(self.sleeps.get() + 1);
                self.inner.clone().sleep(duration_ns)
            }

            fn is_virtual(&self) -> bool {
                true
            }

            fn drive(
                self: std::rc::Rc<Self>,
                body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
            ) -> aiperf_core::clock::RunOutcome {
                aiperf_core::clock::drive_local(body)
            }
        }

        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(std::io::sink)
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            assert!(tracing::enabled!(tracing::Level::DEBUG));
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let diagnostic_sleeps = Rc::new(Cell::new(0));
            let execution_clock = Rc::new(ClockProbe {
                inner: clock.clone(),
                sleeps: diagnostic_sleeps.clone(),
            });
            let sleep_clock = clock.clone();
            let finished = Rc::new(Cell::new(false));
            let completion = finished.clone();
            let outcome = clock.clone().drive(Box::pin(async move {
                let worker = OutputWorker::start_for_clock(true).unwrap();
                execute(
                    worker,
                    RunCancellation::new(),
                    execution_clock,
                    async move {
                        sleep_clock.sleep(10).await;
                        Ok(NativeExecutionOutcome::from(
                            aiperf_core::model::metrics::NativeReport::from_outcome(
                                &aiperf_core::model::metrics::AccumulatorSummary::default(),
                                &aiperf_core::model::metrics::RunOutcome::default(),
                            ),
                        ))
                    },
                )
                .await
                .unwrap();
                completion.set(true);
            }));
            assert!(!outcome.deadlocked);
            assert!(finished.get());
            assert_eq!(diagnostic_sleeps.get(), 0);
            assert_eq!(clock.now_ns(), 10);
        });
    }

    #[tokio::test]
    async fn ready_independent_cancellation_is_not_reclassified_by_shutdown_failure() {
        let worker = OutputWorker::start_for_clock(false).unwrap();
        let producer = selected_producer(&worker);
        producer.abort();
        let cancellation = RunCancellation::new();
        cancellation.cancel();
        let result = execute(
            worker,
            cancellation,
            crate::kernel::event_clock::EventClock::new(),
            async { Err(RunCancellationError("independent cancellation").into()) },
        )
        .await;
        let error = result.err().unwrap();
        assert!(error.is::<RunCancellationError>());
        assert!(format!("{error:#}").contains("ordinary output also failed"));
    }

    #[tokio::test]
    async fn output_failure_cancels_but_still_polls_the_operation_through_cleanup() {
        let worker = OutputWorker::start_for_clock(false).unwrap();
        let producer = selected_producer(&worker);
        let cancellation = RunCancellation::new();
        let operation_cancellation = cancellation.clone();
        let did_cleanup = Cell::new(false);
        let (started, wait) = tokio::sync::oneshot::channel();
        let operation = async {
            started.send(()).unwrap();
            operation_cancellation.cancelled().await;
            did_cleanup.set(true);
            Err(RunCancellationError("output-induced cancellation").into())
        };
        let fail_output = async {
            wait.await.unwrap();
            producer.abort();
        };
        let (result, ()) = tokio::join!(
            execute(
                worker,
                cancellation,
                crate::kernel::event_clock::EventClock::new(),
                operation,
            ),
            fail_output
        );
        let error = result.err().unwrap();
        assert!(did_cleanup.get());
        assert!(error.is::<crate::kernel::output_worker::OutputFailure>());
        assert!(!error.is::<RunCancellationError>());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn processor_panic_cancels_supervised_execution_and_joins_every_sibling() {
        use crate::capture::execute::capture_service::RunCapturePolicy;
        use {
            crate::capture::execute::capture_service::processors::ProcessorSet,
            crate::capture::execute::capture_service::processors::WorkerCaptureRecipe,
        };

        let worker = OutputWorker::start_for_clock(true).unwrap();
        let mut processors = ProcessorSet::spawn(
            (0..2)
                .map(|index| {
                    (
                        format!("aiperf-supervised-{index}-records"),
                        WorkerCaptureRecipe {
                            anchor: aiperf_core::clock::RealClockAnchor::now(),
                            origin_ns: 0,
                            metrics_config: MetricsConfig::default(),
                            policy: RunCapturePolicy {
                                is_raw_enabled: false,
                                needs_live_record: false,
                                needs_adaptive_record: false,
                                is_exact_fold: true,
                                drops_agentic_overflow_records: false,
                            },
                            lane_paths: Default::default(),
                            output: worker.handle(),
                            selected: None,
                            profile_contract:
                                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                            worker_label: format!("supervised-{index}").into(),
                            prefix_cache_lookup: None,
                            live: None,
                            accuracy_associations: None,
                            forwarded: None,
                        },
                    )
                })
                .collect(),
        )
        .unwrap();
        let cancellation = RunCancellation::new();
        let operation_cancellation = cancellation.clone();
        let did_join = Cell::new(false);
        let operation = async {
            processors.panic_for_test(0);
            operation_cancellation.cancelled().await;
            assert!(processors.seal().await.is_err());
            assert!(processors.join().is_err());
            did_join.set(true);
            Err(RunCancellationError("processor-induced cancellation").into())
        };
        let error = execute(
            worker,
            cancellation.clone(),
            crate::kernel::event_clock::EventClock::new(),
            operation,
        )
        .await
        .err()
        .unwrap();
        assert!(did_join.get());
        assert!(!error.is::<RunCancellationError>());
        assert!(error.is::<crate::kernel::output_worker::OutputFailure>());
        assert!(format!("{error:#}").contains("aiperf-supervised-0-records"));
        assert_eq!(
            cancellation.cancel_with_outcome(),
            CancelOutcome::AlreadyApplied
        );
    }

    #[test]
    fn output_failure_is_primary_without_an_independent_execution_failure() {
        let outcome =
            NativeExecutionOutcome::from(aiperf_core::model::metrics::NativeReport::from_outcome(
                &aiperf_core::model::metrics::AccumulatorSummary::default(),
                &aiperf_core::model::metrics::RunOutcome::default(),
            ));
        let error = reconcile(Ok(outcome), Some(anyhow::anyhow!("writer failed")), false)
            .err()
            .unwrap();
        assert_eq!(error.to_string(), "writer failed");
    }

    #[test]
    fn independent_execution_failure_keeps_its_typed_cause() {
        let error = reconcile(
            Err(std::io::Error::other("execution failed").into()),
            Some(anyhow::anyhow!("writer failed")),
            false,
        )
        .err()
        .unwrap();
        assert!(error.is::<std::io::Error>());
        assert!(format!("{error:#}").contains("writer failed"));
    }

    #[test]
    fn induced_cancellation_does_not_replace_the_writer_failure() {
        let error = reconcile(
            Err(RunCancellationError("execution cancelled").into()),
            Some(std::io::Error::other("writer failed").into()),
            true,
        )
        .err()
        .unwrap();
        assert!(error.is::<std::io::Error>());
        assert!(!error.is::<RunCancellationError>());
        assert!(format!("{error:#}").contains("execution cancelled"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn processor_failures_keep_first_latch_and_deferred_execution_precedence() {
        for (first, second) in [
            ("processor-a", "processor-b"),
            ("processor-b", "processor-a"),
        ] {
            let worker = OutputWorker::start_for_clock(true).unwrap();
            let handle = worker.handle();
            let first_writer = handle.inline_writer();
            let second_writer = handle.inline_writer();
            first_writer.fail_processor(first);
            let original = handle.failures().borrow().clone().unwrap();
            second_writer.fail_processor(second);
            assert_eq!(handle.failures().borrow().as_ref(), Some(&original));
            assert!(original.to_string().contains(first));
            assert!(!original.to_string().contains(second));
            let mut outcome = NativeExecutionOutcome::from(
                aiperf_core::model::metrics::NativeReport::from_outcome(
                    &aiperf_core::model::metrics::AccumulatorSummary::default(),
                    &aiperf_core::model::metrics::RunOutcome::default(),
                ),
            );
            outcome.deferred_execution_failure =
                Some(crate::kernel::prepared_run::DeferredExecutionFailure::new(
                    &anyhow::anyhow!("independent deferred execution failure"),
                ));
            let error = reconcile(Ok(outcome), Some(original.clone().into()), true)
                .err()
                .unwrap();
            assert!(error.is::<crate::kernel::prepared_run::DeferredExecutionFailure>());
            let message = format!("{error:#}");
            assert!(message.starts_with("independent deferred execution failure"));
            assert!(message.contains(first));
            assert!(!message.contains(second));
            assert!(first_writer.finish_inline_writer().is_err());
            assert!(second_writer.finish_inline_writer().is_err());
            assert_eq!(worker.shutdown().await.unwrap_err(), original);
        }
    }

    #[test]
    fn independent_cancellation_keeps_its_typed_cause() {
        let error = reconcile(
            Err(RunCancellationError("execution cancelled").into()),
            Some(anyhow::anyhow!("writer failed")),
            false,
        )
        .err()
        .unwrap();
        assert!(error.is::<RunCancellationError>());
        assert!(format!("{error:#}").contains("writer failed"));
    }
}
