// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for native scheduled composition and sharded diagnostics.

use aiperf_core::clock::{SimClock, drive_sim};
use aiperf_core::config::failure::OnFailure;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::{ReplayTerminalStatus, RequestObserver};
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_workloads::scheduled_phase::policy::ScheduledPhasePolicy;
use aiperf_workloads::scheduled_phase::runtime::{
    ScheduledPhasePlan, finish_phase_sidecars, start_phase_sidecars,
};
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use aiperf_workloads::scheduling::request_rate::{RequestRateConfig, RequestRateWorkload};
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, ScheduledRuntime, TurnDispatcher, Workload,
};
use aiperf_workloads::scheduling::test_util::synthetic_prepared_source;
use aiperf_workloads::timing::{LocalPhaseFuture, PhaseConfig, PhaseKind, StopConfig};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use std::cell::RefCell;
use std::rc::Rc;
use tokio::sync::Notify;

struct EmptyWorkload;

#[async_trait(?Send)]
impl Workload for EmptyWorkload {
    fn name(&self) -> &'static str {
        "empty"
    }

    async fn execute(&self, _runtime: Rc<ScheduledRuntime>) -> Result<()> {
        Ok(())
    }
}

fn plan() -> ScheduledPhasePlan {
    ScheduledPhasePlan::new(
        PhaseConfig::new("phase", PhaseKind::Profiling, StopConfig::default()),
        Rc::new(EmptyWorkload),
        ScheduledAncillaryPolicies::default(),
    )
}

mod setup_epoch {
    use super::*;
    use aiperf_core::clock::Clock;
    use aiperf_core::dispatch::turn::TurnToSend;
    use aiperf_core::model::exchange::dispatch::RequestObserver;
    use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
    use aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOrigin;
    use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
    use aiperf_workloads::timing::NoopPhaseObserver;

    #[derive(Debug)]
    struct Observation {
        participant: usize,
        local_epoch: i64,
        shared_epoch: i64,
        starts: [i64; 2],
        sealed: bool,
    }

    struct SetupReplay {
        participant: usize,
        clock: Rc<dyn Clock>,
        origin: std::sync::Arc<FixedScheduleOrigin>,
        observations: Rc<RefCell<Vec<Observation>>>,
    }

    #[async_trait(?Send)]
    impl Workload for SetupReplay {
        fn name(&self) -> &'static str {
            "setup_replay"
        }

        fn sending_sealed(&self) -> Result<()> {
            let mut observations = self.observations.borrow_mut();
            let observation = observations
                .iter_mut()
                .find(|observation| observation.participant == self.participant)
                .ok_or_else(|| anyhow!("replay sealed before execution completed"))?;
            observation.sealed = true;
            Ok(())
        }

        async fn setup(&self) -> Result<()> {
            self.clock
                .clone()
                .sleep((self.participant as i64 + 1) * 200_000_000)
                .await;
            Ok(())
        }

        async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()> {
            let local_epoch = runtime.phase_start_ns();
            let shared_epoch = self.origin.synchronize(local_epoch).await?.unwrap();
            let mut starts = [0; 2];
            for (index, offset) in [0, 100_000_000].into_iter().enumerate() {
                let delay = shared_epoch + offset - self.clock.now_ns();
                if delay > 0 {
                    self.clock.clone().sleep(delay).await;
                }
                starts[index] = self.clock.now_ns();
            }
            self.observations.borrow_mut().push(Observation {
                participant: self.participant,
                local_epoch,
                shared_epoch,
                starts,
                sealed: false,
            });
            Ok(())
        }
    }

    struct NoDispatch;

    #[async_trait(?Send)]
    impl TurnDispatcher for NoDispatch {
        async fn dispatch_turn(
            &self,
            _turn: TurnToSend,
            _observer: &dyn RequestObserver,
            _on_first_token: &dyn Fn(i64),
        ) -> Result<TurnDispatchOutcome> {
            Err(anyhow!("epoch regression does not dispatch requests"))
        }
    }

    fn assert_setup_epoch(participants: usize) {
        let clock = Rc::new(SimClock::new());
        let origin = FixedScheduleOrigin::new(participants, None, None);
        let observations = Rc::new(RefCell::new(Vec::new()));
        let runs = (0..participants)
            .map(|participant| {
                let clock: Rc<dyn Clock> = clock.clone();
                let workload = Rc::new(SetupReplay {
                    participant,
                    clock: clock.clone(),
                    origin: origin.clone(),
                    observations: observations.clone(),
                });
                let mut phase = super::plan();
                phase.workload = workload;
                async move {
                    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases(
                        vec![phase],
                        clock,
                        Rc::new(NoDispatch),
                        Rc::new(NoopPhaseObserver),
                        aiperf_results::metrics::native_report_observer_factory(),
                    )
                    .await
                    .unwrap();
                }
            })
            .collect::<Vec<_>>();
        aiperf_core::clock::drive_sim_body(clock, async move {
            futures::future::join_all(runs).await;
        });
        let observations = observations.borrow();
        assert_eq!(observations.len(), participants);
        let expected_shared = participants as i64 * 200_000_000;
        for observation in observations.iter() {
            assert!(observation.sealed);
            assert_eq!(
                observation.local_epoch,
                (observation.participant as i64 + 1) * 200_000_000
            );
            assert_eq!(observation.shared_epoch, expected_shared);
            assert_eq!(
                observation.starts,
                [expected_shared, expected_shared + 100_000_000]
            );
        }
    }

    #[test]
    fn single_replay_epoch_excludes_async_setup_cost() {
        assert_setup_epoch(1);
    }

    #[test]
    fn shared_replay_epoch_uses_post_setup_participant_epochs() {
        assert_setup_epoch(2);
    }
}

/// Retained-memory census seam tests: honest coverage arms and failure
/// dominance (no final census after a failed run).
mod census {
    use aiperf_core::model::exchange::dispatch::RequestObserver;
    use aiperf_workloads::timing::NoopPhaseObserver;
    use {
        aiperf_core::protocol::runner_v2::event::MemoryInventoryClassV2,
        aiperf_core::protocol::runner_v2::event::MemoryInventoryPointV2,
    };

    use super::*;
    use aiperf_core::dispatch::turn::TurnToSend;
    use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
    use aiperf_workloads::input::dataset_input::ScheduledMemoryCensus;
    use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
    use {
        aiperf_workloads::scheduled_phase::runtime::publish_scheduled_memory_inventory,
        aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases_with_cancellation,
    };
    use {
        aiperf_workloads::scheduling::memory_inventory::MemoryInventoryCensus,
        aiperf_workloads::scheduling::memory_inventory::MemoryInventoryPublication,
        aiperf_workloads::scheduling::memory_inventory::MemoryInventorySink,
    };

    /// Records every census publication for assertion.
    #[derive(Default)]
    struct RecordingSink {
        published: RefCell<Vec<(MemoryInventoryPointV2, MemoryInventoryCensus)>>,
    }

    impl MemoryInventorySink for RecordingSink {
        fn publish(&self, point: MemoryInventoryPointV2, census: MemoryInventoryCensus) {
            self.published.borrow_mut().push((point, census));
        }
    }

    /// Never dispatches: the census tests drive no turns.
    struct NoopDispatcher;

    #[async_trait(?Send)]
    impl TurnDispatcher for NoopDispatcher {
        async fn dispatch_turn(
            &self,
            _turn: TurnToSend,
            _observer: &dyn RequestObserver,
            _on_first_token: &dyn Fn(i64),
        ) -> Result<TurnDispatchOutcome> {
            Err(anyhow!("the census tests never dispatch a turn"))
        }
    }

    fn census_without_dataset(sink: Rc<RecordingSink>) -> ScheduledMemoryCensus {
        ScheduledMemoryCensus {
            publication: MemoryInventoryPublication {
                sink: sink as Rc<dyn MemoryInventorySink>,
                on_demand: None,
            },
            dataset: None,
        }
    }

    /// The no-resident-dataset arm (agent runs) walks nothing, claims no
    /// classes, and labels what it skipped.
    #[test]
    fn census_without_resident_dataset_claims_no_classes() {
        let sink = Rc::new(RecordingSink::default());
        let census = census_without_dataset(sink.clone());
        publish_scheduled_memory_inventory(
            &census,
            MemoryInventoryPointV2::Admission,
            &(Rc::new(NoopDispatcher) as Rc<dyn TurnDispatcher>),
        );
        let published = sink.published.borrow();
        assert_eq!(published.len(), 1);
        let (point, published_census) = &published[0];
        assert_eq!(*point, MemoryInventoryPointV2::Admission);
        let coverage = &published_census.coverage;
        assert!(coverage.classes_present.is_empty());
        for class in [
            MemoryInventoryClassV2::PlansArenas,
            MemoryInventoryClassV2::SharedStore,
            MemoryInventoryClassV2::ActiveSinks,
            MemoryInventoryClassV2::Pins,
            MemoryInventoryClassV2::WorkerStatics,
        ] {
            assert!(
                coverage.classes_absent.contains(&class),
                "missing {class:?}"
            );
        }
        assert_eq!(coverage.workers_expected, 0);
        assert_eq!(coverage.workers_observed, 0);
        let note = coverage.residency_note.as_deref().unwrap_or_default();
        assert!(note.contains("no resident dataset admitted"), "{note}");
        assert!(note.contains("NOT a zero-worker claim"), "{note}");
        assert!(
            published_census
                .root
                .untracked_owners
                .iter()
                .any(|owner| owner == "scheduled.phase_plans")
        );
        assert!(
            published_census
                .root
                .untracked_owners
                .iter()
                .any(|owner| owner == "scheduled.agent_task_corpus_and_services")
        );
        assert!(published_census.workers.is_empty());
    }

    /// A run that fails after admission publishes the admission census and
    /// never a final one: failure dominates, no half-state claims.
    #[test]
    fn census_failure_paths_publish_admission_but_never_final() {
        struct FailingWorkload;

        #[async_trait(?Send)]
        impl Workload for FailingWorkload {
            fn name(&self) -> &'static str {
                "failing"
            }

            async fn execute(&self, _runtime: Rc<ScheduledRuntime>) -> Result<()> {
                Err(anyhow!("intentional workload failure"))
            }
        }

        let sink = Rc::new(RecordingSink::default());
        let census = census_without_dataset(sink.clone());
        let mut failing = plan();
        failing.workload = Rc::new(FailingWorkload);
        let clock = Rc::new(SimClock::new());
        let clock_dyn: Rc<dyn aiperf_core::clock::Clock> = clock.clone();
        let result = aiperf_core::clock::drive_sim_body(clock, async move {
            run_scheduled_phases_with_cancellation(
                vec![failing],
                clock_dyn,
                Rc::new(NoopDispatcher),
                Rc::new(NoopPhaseObserver),
                aiperf_results::metrics::native_report_observer_factory(),
                None,
                Some(census),
            )
            .await
        });
        assert!(result.is_err(), "the failing workload fails the run");
        let published = sink.published.borrow();
        assert_eq!(
            published.len(),
            1,
            "admission publishes; a failed run never publishes final"
        );
        assert_eq!(published[0].0, MemoryInventoryPointV2::Admission);
    }
}

struct RecordingSidecar {
    name: &'static str,
    events: Rc<RefCell<Vec<String>>>,
    start_error: Option<&'static str>,
    finish_error: Option<&'static str>,
    finish_only_after_success: bool,
}

impl RecordingSidecar {
    fn new(name: &'static str, events: Rc<RefCell<Vec<String>>>) -> Self {
        Self {
            name,
            events,
            start_error: None,
            finish_error: None,
            finish_only_after_success: false,
        }
    }

    fn with_start_error(mut self, error: &'static str) -> Self {
        self.start_error = Some(error);
        self
    }

    fn with_finish_error(mut self, error: &'static str) -> Self {
        self.finish_error = Some(error);
        self
    }

    fn success_only(mut self) -> Self {
        self.finish_only_after_success = true;
        self
    }
}

impl ScheduledPhaseSidecar for RecordingSidecar {
    fn finish_only_after_success(&self) -> bool {
        self.finish_only_after_success
    }

    fn start(&self) -> LocalPhaseFuture<Result<()>> {
        let events = self.events.clone();
        let name = self.name;
        let start_error = self.start_error;
        Box::pin(async move {
            events.borrow_mut().push(format!("start:{name}"));
            start_error.map_or(Ok(()), |error| Err(anyhow!(error)))
        })
    }

    fn finish(&self) -> LocalPhaseFuture<Result<()>> {
        let events = self.events.clone();
        let name = self.name;
        let finish_error = self.finish_error;
        Box::pin(async move {
            events.borrow_mut().push(format!("finish:{name}"));
            finish_error.map_or(Ok(()), |error| Err(anyhow!(error)))
        })
    }

    fn abort(&self) -> LocalPhaseFuture<Result<()>> {
        let events = self.events.clone();
        let name = self.name;
        let success_only = self.finish_only_after_success;
        Box::pin(async move {
            if success_only {
                events.borrow_mut().push(format!("abort:{name}"));
            }
            Ok(())
        })
    }
}

struct DelayedStartSidecar {
    clock: Rc<SimClock>,
    starts: Rc<RefCell<Vec<i64>>>,
}

impl ScheduledPhaseSidecar for DelayedStartSidecar {
    fn start(&self) -> LocalPhaseFuture<Result<()>> {
        use aiperf_core::clock::Clock;
        let clock = self.clock.clone();
        Box::pin(async move {
            clock.sleep(25).await;
            Ok(())
        })
    }

    fn on_phase_start(&self, timestamp_ns: i64) {
        self.starts.borrow_mut().push(timestamp_ns);
    }

    fn finish(&self) -> LocalPhaseFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

#[test]
fn phase_start_is_observed_after_every_sidecar_start_completes() {
    let clock = Rc::new(SimClock::new());
    let starts = Rc::new(RefCell::new(Vec::new()));
    let sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = vec![Rc::new(DelayedStartSidecar {
        clock: clock.clone(),
        starts: starts.clone(),
    })];
    drive_sim(clock.clone(), move |_handle| async move {
        start_phase_sidecars(&sidecars, clock.as_ref(), "scheduled")
            .await
            .unwrap();
    });
    assert_eq!(starts.borrow().as_slice(), &[25]);
}

#[test]
fn sidecar_setup_failure_finishes_already_started_siblings() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let events = Rc::new(RefCell::new(Vec::new()));
    let sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = vec![
        Rc::new(RecordingSidecar::new("first", events.clone())),
        Rc::new(RecordingSidecar::new("second", events.clone()).with_start_error("boom")),
    ];

    let error = runtime
        .block_on(start_phase_sidecars(
            &sidecars,
            &SimClock::new(),
            "scheduled",
        ))
        .expect_err("setup must fail");

    assert_eq!(error.to_string(), "starting scheduled phase sidecar: boom");
    assert_eq!(
        events.borrow().as_slice(),
        ["start:first", "start:second", "finish:first"]
    );
}

#[test]
fn sidecar_setup_failure_skips_success_only_acknowledgements() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let events = Rc::new(RefCell::new(Vec::new()));
    let sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = vec![
        Rc::new(RecordingSidecar::new("success-ack", events.clone()).success_only()),
        Rc::new(RecordingSidecar::new("failing", events.clone()).with_start_error("boom")),
    ];
    runtime
        .block_on(start_phase_sidecars(
            &sidecars,
            &SimClock::new(),
            "scheduled",
        ))
        .expect_err("setup must fail");
    assert_eq!(
        events.borrow().as_slice(),
        ["start:success-ack", "start:failing", "abort:success-ack"]
    );
}

#[test]
fn sidecar_setup_failure_includes_sibling_cleanup_failure() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let events = Rc::new(RefCell::new(Vec::new()));
    let sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = vec![
        Rc::new(RecordingSidecar::new("first", events.clone()).with_finish_error("cleanup boom")),
        Rc::new(RecordingSidecar::new("second", events.clone()).with_start_error("setup boom")),
    ];

    let error = runtime
        .block_on(start_phase_sidecars(
            &sidecars,
            &SimClock::new(),
            "scheduled",
        ))
        .expect_err("setup must fail");

    assert_eq!(
        error.to_string(),
        "starting scheduled phase sidecar: setup boom; cleanup: cleanup boom"
    );
    assert_eq!(
        events.borrow().as_slice(),
        ["start:first", "start:second", "finish:first"]
    );
}

#[test]
fn sidecar_finish_failure_finishes_remaining_siblings() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let events = Rc::new(RefCell::new(Vec::new()));
    let sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = vec![
        Rc::new(RecordingSidecar::new("first", events.clone()).with_finish_error("boom")),
        Rc::new(RecordingSidecar::new("second", events.clone())),
    ];

    let error = runtime
        .block_on(finish_phase_sidecars(
            &sidecars,
            &SimClock::new(),
            "scheduled",
            true,
        ))
        .expect_err("finish must fail");

    assert_eq!(error.to_string(), "finishing scheduled phase sidecar: boom");
    assert_eq!(
        events.borrow().as_slice(),
        ["finish:first", "finish:second"]
    );
}

#[test]
fn sidecar_finish_failure_skips_success_acknowledgement_but_not_cleanup() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let events = Rc::new(RefCell::new(Vec::new()));
    let sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = vec![
        Rc::new(RecordingSidecar::new("metrics", events.clone()).with_finish_error("boom")),
        Rc::new(RecordingSidecar::new("ack", events.clone()).success_only()),
        Rc::new(RecordingSidecar::new("cleanup", events.clone())),
    ];

    runtime
        .block_on(finish_phase_sidecars(
            &sidecars,
            &SimClock::new(),
            "scheduled",
            true,
        ))
        .expect_err("finish must fail");
    assert_eq!(
        events.borrow().as_slice(),
        ["finish:metrics", "finish:cleanup", "abort:ack"]
    );
}

#[test]
fn sidecar_success_acknowledgement_follows_all_ordinary_cleanup() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let events = Rc::new(RefCell::new(Vec::new()));
    let sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = vec![
        Rc::new(RecordingSidecar::new("ack", events.clone()).success_only()),
        Rc::new(RecordingSidecar::new("metrics", events.clone())),
    ];

    runtime
        .block_on(finish_phase_sidecars(
            &sidecars,
            &SimClock::new(),
            "scheduled",
            true,
        ))
        .expect("successful phase acknowledges");
    assert_eq!(events.borrow().as_slice(), ["finish:metrics", "finish:ack"]);
}

#[test]
fn workload_failure_aborts_without_a_success_acknowledgement() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let events = Rc::new(RefCell::new(Vec::new()));
    let sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = vec![
        Rc::new(RecordingSidecar::new("ack", events.clone()).success_only()),
        Rc::new(RecordingSidecar::new("metrics", events.clone())),
    ];

    runtime
        .block_on(finish_phase_sidecars(
            &sidecars,
            &SimClock::new(),
            "scheduled",
            false,
        ))
        .expect("ordinary cleanup succeeds");
    assert_eq!(events.borrow().as_slice(), ["finish:metrics", "abort:ack"]);
}

#[test]
fn later_sidecar_failure_aborts_an_earlier_success_acknowledgement() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let events = Rc::new(RefCell::new(Vec::new()));
    let sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = vec![
        Rc::new(RecordingSidecar::new("ack", events.clone()).success_only()),
        Rc::new(RecordingSidecar::new("metrics", events.clone()).with_finish_error("boom")),
        Rc::new(RecordingSidecar::new("cleanup", events.clone())),
    ];

    runtime
        .block_on(finish_phase_sidecars(
            &sidecars,
            &SimClock::new(),
            "scheduled",
            true,
        ))
        .expect_err("ordinary sidecar failure remains fatal");
    assert_eq!(
        events.borrow().as_slice(),
        ["finish:metrics", "finish:cleanup", "abort:ack"]
    );
}

fn capture_phase_diagnostics_logs(run: impl FnOnce()) -> String {
    use std::io::Write;
    use std::sync::{Arc, Mutex};
    struct Writer(Arc<Mutex<Vec<u8>>>);
    impl Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let bytes = Arc::new(Mutex::new(Vec::new()));
    let writer_bytes = bytes.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .without_time()
        .with_ansi(false)
        .with_writer(move || Writer(writer_bytes.clone()))
        .finish();
    tracing::subscriber::with_default(subscriber, run);
    let output = bytes.lock().unwrap().clone();
    String::from_utf8(output).unwrap()
}

fn diagnostic_stats(
    config: &PhaseConfig,
    sent: u64,
    completed: u64,
) -> aiperf_workloads::timing::PhaseStats {
    use {
        aiperf_workloads::timing::PhaseLifecycle, aiperf_workloads::timing::PhaseProgress,
        aiperf_workloads::timing::PhaseStats,
    };
    let mut stats = PhaseStats::snapshot(
        config,
        &PhaseLifecycle::new(Rc::new(SimClock::new()), config),
        &PhaseProgress::new(config.stop),
    );
    stats.start_ns = Some(10);
    stats.sent_end_ns = Some(30);
    stats.requests_end_ns = Some(50);
    stats.requests_sent = sent;
    stats.requests_completed = completed;
    stats.requests_cancelled = sent - completed;
    stats.final_requests_sent = Some(sent);
    stats.final_requests_completed = Some(completed);
    stats.final_requests_cancelled = Some(sent - completed);
    stats
}

#[test]
fn sharded_phase_diagnostics_logs_once_with_full_coverage_and_unsliced_targets() {
    use {
        crate::phase::phase_runtime::ShardedPhaseDiagnostics,
        aiperf_workloads::scheduled_phase::runtime::ShardPhaseDiagnosticsEvent as Event,
    };
    use {
        aiperf_workloads::timing::PhaseCompletionReason, aiperf_workloads::timing::PhaseEventKind,
        aiperf_workloads::timing::RecordingPhaseObserver,
    };
    let mut config = plan().config;
    config.stop.total_expected_requests = Some(100);
    let output = capture_phase_diagnostics_logs(|| {
        let delegate = Rc::new(RecordingPhaseObserver::default());
        let mut diagnostics = ShardedPhaseDiagnostics::new_with_phase_observer(
            2,
            vec![config.clone()],
            delegate.clone(),
        );
        let mut empty = diagnostic_stats(&config, 4, 0);
        empty.completion_reason = Some(PhaseCompletionReason::GraceTimeout);
        diagnostics.observe(Event::Start {
            shard_id: 0,
            config: config.clone(),
            stats: empty.clone(),
        });
        diagnostics.observe(Event::SendingComplete {
            shard_id: 0,
            stats: empty.clone(),
        });
        diagnostics.observe(Event::Complete {
            shard_id: 0,
            stats: empty.clone(),
            branch_stats: None,
        });
        diagnostics.finish();
        assert!(delegate.events().is_empty());
        let mut completed = diagnostic_stats(&config, 4, 3);
        completed.completion_reason = Some(PhaseCompletionReason::Completed);
        diagnostics.observe(Event::Start {
            shard_id: 1,
            config: config.clone(),
            stats: completed.clone(),
        });
        assert_eq!(delegate.events().len(), 1);
        assert_eq!(
            delegate.events()[0].stats.total_expected_requests,
            Some(100)
        );
        diagnostics.observe(Event::SendingComplete {
            shard_id: 1,
            stats: completed.clone(),
        });
        diagnostics.observe(Event::Complete {
            shard_id: 1,
            stats: completed,
            branch_stats: None,
        });
        // Duplicate delivery cannot duplicate terminal logs or warnings.
        diagnostics.observe(Event::Complete {
            shard_id: 0,
            stats: empty,
            branch_stats: None,
        });
        diagnostics.finish();
        diagnostics.finish();
        let events = delegate.events();
        assert_eq!(
            events.iter().map(|event| event.kind).collect::<Vec<_>>(),
            [
                PhaseEventKind::Start,
                PhaseEventKind::SendingComplete,
                PhaseEventKind::Complete
            ]
        );
        let terminal = &events[2].stats;
        assert_eq!(terminal.final_requests_sent, Some(8));
        assert_eq!(terminal.final_requests_completed, Some(3));
        assert_eq!(terminal.final_requests_cancelled, Some(5));
        assert_eq!(
            terminal.completion_reason,
            Some(PhaseCompletionReason::GraceTimeout)
        );
        assert_eq!(delegate.completed_runs(), vec![vec![terminal.clone()]]);
    });
    assert!(!output.contains("WARN"), "{output}");
    for message in [
        "Initialized",
        "Phase phase (profiling) started",
        "Phase phase (profiling) sending complete",
        "Phase phase (profiling) complete",
        "All credits completed",
    ] {
        assert_eq!(output.matches(message).count(), 1, "{output}");
    }
}

#[test]
fn sharded_phase_diagnostics_warns_for_true_empty_aggregate_in_any_delivery_order() {
    use aiperf_workloads::timing::PhaseCompletionReason;
    use {
        crate::phase::phase_runtime::ShardedPhaseDiagnostics,
        aiperf_workloads::scheduled_phase::runtime::ShardPhaseDiagnosticsEvent as Event,
    };
    let config = plan().config;
    for order in [[0, 1], [1, 0]] {
        let output = capture_phase_diagnostics_logs(|| {
            let mut diagnostics = ShardedPhaseDiagnostics::new(2, vec![config.clone()]);
            for shard_id in order {
                let mut stats = diagnostic_stats(&config, if shard_id == 0 { 0 } else { 4 }, 0);
                stats.completion_reason = Some(if shard_id == 0 {
                    PhaseCompletionReason::Completed
                } else {
                    PhaseCompletionReason::ForceCompleted
                });
                // Latest cumulative terminal edges must still synthesize all
                // intermediate aggregate transitions exactly once.
                diagnostics.observe(Event::Complete {
                    shard_id,
                    stats,
                    branch_stats: None,
                });
            }
            diagnostics.finish();
        });
        assert_eq!(
            output.matches("before any request completed").count(),
            1,
            "{output}"
        );
        assert_eq!(
            output.matches("Phase phase (profiling) complete").count(),
            1,
            "{output}"
        );
        assert_eq!(
            output.matches("All credits completed").count(),
            1,
            "{output}"
        );
    }
}

#[test]
fn scheduled_phase_policy_defaults_and_builders() {
    let defaults = ScheduledPhasePolicy::default();
    assert!(defaults.is_stop_enforced);
    assert!(defaults.needs_performance_records);
    assert!(defaults.needs_performance_summary);
    assert!(defaults.needs_native_record_dimensions);
    assert!(defaults.needs_timing_records);
    assert!(!defaults.needs_parallel_report_reduction);
    assert!(!defaults.is_credit_dispatch_enabled);
    assert!(!defaults.is_local_measurement_discarded);
    assert_eq!(plan().policy, defaults);

    let mut expected = defaults;
    expected.is_stop_enforced = false;
    assert_eq!(plan().with_enforce_stop(false).policy, expected);

    let mut expected = defaults;
    expected.needs_performance_records = false;
    assert_eq!(
        plan().with_performance_record_capture(false).policy,
        expected
    );

    let mut expected = defaults;
    expected.needs_performance_summary = false;
    assert_eq!(
        plan().with_performance_summary_collection(false).policy,
        expected
    );

    let mut expected = defaults;
    expected.needs_native_record_dimensions = false;
    assert_eq!(
        plan().with_native_metric_record_dimensions(false).policy,
        expected
    );

    let mut expected = defaults;
    expected.needs_timing_records = false;
    assert_eq!(plan().with_timing_record_capture(false).policy, expected);

    let mut expected = defaults;
    expected.needs_timing_record_identities = false;
    assert_eq!(plan().with_timing_record_identities(false).policy, expected);

    let mut expected = defaults;
    expected.is_credit_dispatch_enabled = true;
    assert_eq!(plan().with_credit_dispatch(true).policy, expected);

    let mut expected = defaults;
    expected.is_local_measurement_discarded = true;
    assert_eq!(
        plan().with_discarded_local_measurement(true).policy,
        expected
    );

    assert_eq!(
        plan()
            .with_enforce_stop(false)
            .with_performance_record_capture(false)
            .with_performance_summary_collection(false)
            .with_native_metric_record_dimensions(false)
            .with_timing_record_capture(false)
            .with_timing_record_identities(false)
            .with_credit_dispatch(true)
            .with_discarded_local_measurement(true)
            .policy,
        ScheduledPhasePolicy {
            is_stop_enforced: false,
            needs_agent_request_reservation: false,
            needs_performance_records: false,
            needs_performance_summary: false,
            needs_native_record_dimensions: false,
            needs_timing_records: false,
            needs_timing_record_identities: false,
            needs_parallel_report_reduction: false,
            is_credit_dispatch_enabled: true,
            is_local_measurement_discarded: true,
        }
    );
}

// -----------------------------------------------------------------------
// The branch-work bracket runs exactly once on every session
// end. A counting observer around the phase dispatch tracker proves
// on_session_opened / on_session_retired each fire once per session and
// the pending-branch-work balance returns to zero; no end produces
// RetireError::BranchWorkUnderflow.
// -----------------------------------------------------------------------

use aiperf_core::clock::Clock;
use aiperf_workloads::scheduling::scheduled::TurnLifecycleObserver;
use std::cell::Cell;
use {
    aiperf_workloads::scheduled_phase::runtime::PhaseDispatchTracker,
    aiperf_workloads::timing::PhaseExecution,
};
use {
    aiperf_workloads::timing::ClockPhaseRunner, aiperf_workloads::timing::NoopPhaseExecution,
    aiperf_workloads::timing::NoopPhaseObserver, aiperf_workloads::timing::PhaseContext,
    aiperf_workloads::timing::PhaseExecutionFactory, aiperf_workloads::timing::RetireError,
};
use {
    aiperf_workloads::timing::phase::SessionEnd, aiperf_workloads::timing::phase::SessionRetirement,
};

/// Captures the `PhaseContext` the runner hands its execution factory.
struct CaptureContextFactory {
    context: RefCell<Option<PhaseContext>>,
}

impl PhaseExecutionFactory for CaptureContextFactory {
    fn create(&self, _config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
        *self.context.borrow_mut() = Some(context);
        Rc::new(NoopPhaseExecution)
    }
}

fn captured_context(stop: StopConfig) -> PhaseContext {
    let factory = Rc::new(CaptureContextFactory {
        context: RefCell::new(None),
    });
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let config = PhaseConfig::new("retirement-bracket", PhaseKind::Profiling, stop);
    let factory_dyn: Rc<dyn PhaseExecutionFactory> = factory.clone();
    let _runner = ClockPhaseRunner::new(config, clock, Rc::new(NoopPhaseObserver), factory_dyn)
        .expect("the test config validates");
    factory
        .context
        .borrow()
        .clone()
        .expect("the factory captured the context")
}

/// Counting observer wrapping the phase dispatch tracker.
struct CountingTracker {
    inner: PhaseDispatchTracker,
    opened: Cell<u64>,
    retired: Cell<u64>,
}

impl CountingTracker {
    fn new(context: PhaseContext) -> Self {
        Self {
            inner: PhaseDispatchTracker::new(context),
            opened: Cell::new(0),
            retired: Cell::new(0),
        }
    }
}

impl TurnLifecycleObserver for CountingTracker {
    fn on_issue(&self, turn: &aiperf_core::dispatch::turn::TurnToSend) -> bool {
        self.inner.on_issue(turn)
    }

    fn on_first_token(&self, uuid: uuid::Uuid) {
        self.inner.on_first_token(uuid);
    }

    fn on_terminal(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        outcome: &aiperf_core::model::exchange::measure::TurnDispatchOutcome,
    ) {
        self.inner.on_terminal(credit, outcome);
    }

    fn on_session_opened(&self) {
        self.opened.set(self.opened.get() + 1);
        self.inner.on_session_opened();
    }

    fn on_session_retired(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> std::result::Result<aiperf_workloads::timing::RetireOutcome, RetireError> {
        self.retired.set(self.retired.get() + 1);
        self.inner.on_session_retired(retirement)
    }
}

/// One bracket run for one end: open once, retire once with the given
/// issued/planned, assert the counts and the balance.
fn run_bracket_case(
    stop: StopConfig,
    planned: u64,
    issued: u64,
    end: SessionEnd,
    expected_completed_delta: u64,
    expected_cancelled_delta: u64,
) {
    let context = captured_context(stop);
    let tracker = CountingTracker::new(context.clone());
    let before = context.progress().snapshot();
    tracker.on_session_opened();
    assert_eq!(tracker.opened.get(), 1);
    assert_eq!(
        context.progress().snapshot().pending_branch_work,
        before.pending_branch_work + 1,
        "open brackets the session"
    );
    let outcome = tracker
        .on_session_retired(&SessionRetirement {
            session_id: "bracket",
            planned,
            issued,
            end,
        })
        .expect("no end produces BranchWorkUnderflow");
    assert_eq!(tracker.retired.get(), 1);
    let after = context.progress().snapshot();
    assert_eq!(
        after.pending_branch_work, before.pending_branch_work,
        "the bracket closes exactly once"
    );
    assert_eq!(
        after.completed_sessions - before.completed_sessions,
        expected_completed_delta
    );
    assert_eq!(
        after.cancelled_sessions - before.cancelled_sessions,
        expected_cancelled_delta
    );
    if expected_completed_delta + expected_cancelled_delta == 0 {
        assert!(
            !outcome.is_sending_complete,
            "a no-op retirement never completes sending"
        );
    }
}

#[test]
fn session_bracket_runs_once_on_every_end() {
    let stop = StopConfig::default();
    // Turn-0 refusal: nothing was added; the bracket still balances.
    run_bracket_case(stop, 4, 0, SessionEnd::Cancelled, 0, 0);
    // Full length: the final turn's return counted the session already.
    {
        let context = captured_context(stop);
        let tracker = CountingTracker::new(context.clone());
        tracker.on_session_opened();
        context
            .record_sent(aiperf_workloads::timing::PhaseSend {
                is_root: true,
                starts_session: true,
                planned_session_turns: 2,
            })
            .unwrap();
        context
            .record_sent(aiperf_workloads::timing::PhaseSend::root_continuation())
            .unwrap();
        context.record_returned(aiperf_workloads::timing::PhaseReturn {
            completes_session: true,
            ..aiperf_workloads::timing::PhaseReturn::default()
        });
        tracker
            .on_session_retired(&SessionRetirement {
                session_id: "full",
                planned: 2,
                issued: 2,
                end: SessionEnd::Finished,
            })
            .expect("full-length retirement is clean");
        assert_eq!(tracker.opened.get(), 1);
        assert_eq!(tracker.retired.get(), 1);
        let snapshot = context.progress().snapshot();
        assert_eq!(snapshot.pending_branch_work, 0);
        assert_eq!(snapshot.completed_sessions, 1);
    }
    // Early close: the unsent turns release; Finished counts completed.
    {
        let context = captured_context(stop);
        let tracker = CountingTracker::new(context.clone());
        tracker.on_session_opened();
        context
            .record_sent(aiperf_workloads::timing::PhaseSend {
                is_root: true,
                starts_session: true,
                planned_session_turns: 3,
            })
            .unwrap();
        tracker
            .on_session_retired(&SessionRetirement {
                session_id: "early",
                planned: 3,
                issued: 1,
                end: SessionEnd::Finished,
            })
            .expect("early-close retirement is clean");
        let snapshot = context.progress().snapshot();
        assert_eq!(snapshot.pending_branch_work, 0);
        assert_eq!(snapshot.completed_sessions, 1);
        assert_eq!(snapshot.total_session_turns, 1);
    }
    // Soft stop: Cancelled counts cancelled.
    {
        let context = captured_context(stop);
        let tracker = CountingTracker::new(context.clone());
        tracker.on_session_opened();
        context
            .record_sent(aiperf_workloads::timing::PhaseSend {
                is_root: true,
                starts_session: true,
                planned_session_turns: 2,
            })
            .unwrap();
        tracker
            .on_session_retired(&SessionRetirement {
                session_id: "soft",
                planned: 2,
                issued: 1,
                end: SessionEnd::Cancelled,
            })
            .expect("soft-stop retirement is clean");
        let snapshot = context.progress().snapshot();
        assert_eq!(snapshot.cancelled_sessions, 1);
        assert_eq!(snapshot.pending_branch_work, 0);
    }
    // Abort: Aborted counts cancelled, bracket balanced.
    {
        let context = captured_context(stop);
        let tracker = CountingTracker::new(context.clone());
        tracker.on_session_opened();
        context
            .record_sent(aiperf_workloads::timing::PhaseSend {
                is_root: true,
                starts_session: true,
                planned_session_turns: 5,
            })
            .unwrap();
        tracker
            .on_session_retired(&SessionRetirement {
                session_id: "abort",
                planned: 5,
                issued: 2,
                end: SessionEnd::Aborted,
            })
            .expect("abort retirement is clean");
        let snapshot = context.progress().snapshot();
        assert_eq!(snapshot.cancelled_sessions, 1);
        assert_eq!(snapshot.total_session_turns, 2);
        assert_eq!(snapshot.pending_branch_work, 0);
    }
}

// -----------------------------------------------------------------------
// DAG-child accounting: the tracker admits a child through
// the child gate, records it as `PhaseSend::dag_child()` (no session slot,
// no planned turns), and the child's final turn never closes a session
// (Python `increment_returned`, oracle
// `30e1005d6`).

/// One authored turn carrying the requested accounting class.
/// Monotonic ordinal used to mint fixture request ids.
///
/// A fixture turn models one *request*, and the same logical turn may be issued
/// more than once (the prewarm admission and the benchmark admission are
/// exactly that). Deriving the id from `turn_index` alone gives both the same
/// id, which the duplicate-identity guard then correctly rejects.
fn next_request_ordinal() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn accounting_turn(
    turn_index: usize,
    planned_turns: usize,
    accounting: aiperf_core::model::exchange::credit::TurnAccounting,
) -> aiperf_core::dispatch::turn::TurnToSend {
    let mut turn = aiperf_workloads::multiturn::authored_turn(
        aiperf_workloads::multiturn::AuthoredTurnStamp {
            session_id: "session".to_string(),
            correlation_id: "session".to_string(),
            turn_index,
            planned_turns,
            is_owner_managed: false,
        },
        aiperf_workloads::multiturn::AuthoredTurn {
            endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
                aiperf_core::model::exchange::credit::PreparedEndpointReference {
                    key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                    endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("chat")
                        .unwrap(),
                },
            ),
            request_body: None,
            request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            effective_model: None,
            input_length: 1,
            max_output_tokens: 1,
            is_streaming: false,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        },
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        // Each call models a *distinct request*, so it needs its own id.
        // Deriving the id from `turn_index` alone collides whenever one logical
        // turn is issued more than once — the prewarm admission and the
        // benchmark admission of the same turn are exactly that case — and the
        // duplicate-identity guard then correctly rejects the second one.
        uuid::Uuid::from_u128(u128::from(next_request_ordinal())),
    );
    turn.accounting = accounting;
    turn
}

#[test]
fn prewarm_admissions_do_not_enter_benchmark_live_mirror() {
    use {
        aiperf_workloads::timing::PhaseBranchStats, aiperf_workloads::timing::PhaseLiveCounters,
        aiperf_workloads::timing::PhaseObserver, aiperf_workloads::timing::PhaseStats,
    };
    struct MirrorObserver(RefCell<Option<std::sync::Arc<PhaseLiveCounters>>>);
    impl PhaseObserver for MirrorObserver {
        fn on_phase_start(&self, _: &PhaseConfig, _: PhaseStats) {}
        fn on_progress(&self, _: PhaseStats) {}
        fn on_sending_complete(&self, _: PhaseStats) {}
        fn on_phase_complete(&self, _: PhaseStats, _: Option<PhaseBranchStats>) {}
        fn wants_live_counters(&self) -> bool {
            true
        }
        fn on_live_counters(&self, _: usize, counters: std::sync::Arc<PhaseLiveCounters>) {
            *self.0.borrow_mut() = Some(counters);
        }
    }
    for accounting in [
        aiperf_core::model::exchange::credit::TurnAccounting::Session,
        aiperf_core::model::exchange::credit::TurnAccounting::DagChild,
    ] {
        let factory = Rc::new(CaptureContextFactory {
            context: RefCell::new(None),
        });
        let observer = Rc::new(MirrorObserver(RefCell::new(None)));
        let config = PhaseConfig::new(
            "benchmark-admissions",
            PhaseKind::Profiling,
            StopConfig::default(),
        );
        let _runner = ClockPhaseRunner::new(
            config,
            Rc::new(SimClock::new()),
            observer.clone(),
            factory.clone(),
        )
        .unwrap();
        let context = factory.context.borrow().clone().unwrap();
        let tracker = PhaseDispatchTracker::new(context.clone());
        let mirror = observer.0.borrow().clone().unwrap();
        let mut prewarm = accounting_turn(0, 1, accounting);
        prewarm.generate = Some(false);
        assert!(tracker.on_issue(&prewarm));
        assert_eq!(mirror.load_benchmark_issued(), 0);
        assert_eq!(mirror.load_consistent().in_flight_requests(), 1);
        let benchmark = accounting_turn(0, 1, accounting);
        assert!(tracker.on_issue(&benchmark));
        assert_eq!(mirror.load_benchmark_issued(), 1);
        assert_eq!(mirror.load_consistent().requests_sent, 2);
        assert_eq!(mirror.load_consistent().in_flight_requests(), 2);
        assert_eq!(context.progress().snapshot().benchmark_requests_sent, 1);
        tracker.finish_for_probe(
            prewarm.uuid,
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        );
        assert_eq!(mirror.load_benchmark_issued(), 1);
        assert_eq!(mirror.load_consistent().in_flight_requests(), 1);
    }
}

#[test]
fn dag_child_turn_acquires_no_session_slot_and_never_completes_a_session() {
    let context = captured_context(StopConfig::default());
    let tracker = PhaseDispatchTracker::new(context.clone());
    let before = context.progress().snapshot();

    // The child's only turn is also its final turn.
    let child = accounting_turn(
        0,
        1,
        aiperf_core::model::exchange::credit::TurnAccounting::DagChild,
    );
    assert!(tracker.on_issue(&child));
    let during = context.progress().snapshot();
    // `PhaseSend::dag_child()`: the wire counter ticks; no session starts
    // and no planned turns are reserved (Python
    // `needs_session_slot = is_session_start and not is_child`).
    assert_eq!(during.requests_sent, before.requests_sent + 1);
    assert_eq!(during.sent_sessions, before.sent_sessions);
    assert_eq!(during.root_requests_sent, before.root_requests_sent);
    assert_eq!(during.total_session_turns, before.total_session_turns);

    tracker.finish_for_probe(
        child.uuid,
        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
    );
    let after = context.progress().snapshot();
    // `increment_returned`'s `is_final_turn and not is_child` rule: the
    // child's final turn bumps the request-level counters only.
    assert_eq!(after.requests_completed, before.requests_completed + 1);
    assert_eq!(after.completed_sessions, before.completed_sessions);
    assert_eq!(after.cancelled_sessions, before.cancelled_sessions);
}

#[test]
fn dag_child_turn_is_admitted_through_the_child_gate() {
    // SessionCount reached: `can_send_any` refuses a new root session,
    // while the child gate — which skips SessionCount —
    // still admits the child.
    let stop = StopConfig {
        expected_num_sessions: Some(1),
        ..StopConfig::default()
    };
    let context = captured_context(stop);
    let tracker = PhaseDispatchTracker::new(context.clone());

    let root = accounting_turn(
        0,
        1,
        aiperf_core::model::exchange::credit::TurnAccounting::Session,
    );
    assert!(
        tracker.on_issue(&root),
        "the first root session is admitted"
    );
    let new_session = accounting_turn(
        0,
        1,
        aiperf_core::model::exchange::credit::TurnAccounting::Session,
    );
    assert!(
        !tracker.on_issue(&new_session),
        "SessionCount refuses a second root session"
    );
    let child = accounting_turn(
        1,
        2,
        aiperf_core::model::exchange::credit::TurnAccounting::DagChild,
    );
    assert!(
        tracker.on_issue(&child),
        "the child gate skips SessionCount and admits the child"
    );
    let snapshot = context.progress().snapshot();
    assert_eq!(snapshot.sent_sessions, 1);
    assert_eq!(snapshot.requests_sent, 2);
    assert_eq!(snapshot.root_requests_sent, 1);
}

/// A drain-time DAG child that crosses the request cap re-snapshots the frozen
/// sent counts, so the exported `final_requests_sent` includes it.
///
/// The session target freezes sending at the root. Children keep dispatching
/// (the oracle opts `LifecycleStopCondition` out of child gating), and the
/// child that reaches the wire-request cap is the oracle's `is_final_credit`,
/// whose unguarded `freeze_sent_counts` re-snapshots `_final_requests_sent`.
#[test]
fn a_dag_child_crossing_the_request_cap_re_snapshots_the_final_sent_count() {
    let stop = StopConfig {
        total_expected_requests: Some(3),
        expected_num_sessions: Some(1),
        ..StopConfig::default()
    };
    let context = captured_context(stop);
    let tracker = PhaseDispatchTracker::new(context.clone());

    let root = accounting_turn(
        0,
        1,
        aiperf_core::model::exchange::credit::TurnAccounting::Session,
    );
    assert!(tracker.on_issue(&root), "the root session is admitted");
    assert_eq!(
        context.progress().snapshot().final_requests_sent,
        Some(1),
        "the session target freezes the sent count at the root"
    );

    let first_child = accounting_turn(
        0,
        2,
        aiperf_core::model::exchange::credit::TurnAccounting::DagChild,
    );
    assert!(
        tracker.on_issue(&first_child),
        "a child below the request cap is admitted after the freeze"
    );
    assert_eq!(
        context.progress().snapshot().final_requests_sent,
        Some(1),
        "a child below the cap leaves the earlier snapshot in place"
    );

    let crossing_child = accounting_turn(
        1,
        2,
        aiperf_core::model::exchange::credit::TurnAccounting::DagChild,
    );
    assert!(
        tracker.on_issue(&crossing_child),
        "the child that reaches the cap is still admitted"
    );
    let snapshot = context.progress().snapshot();
    assert_eq!(snapshot.requests_sent, 3);
    assert_eq!(
        snapshot.final_requests_sent,
        Some(3),
        "the cap-crossing child is included in the re-snapshotted final count"
    );
}

#[test]
fn retirement_after_completion_is_after_completion_not_silent() {
    let context = captured_context(StopConfig::default());
    let tracker = CountingTracker::new(context.clone());
    tracker.on_session_opened();
    context
        .record_sent(aiperf_workloads::timing::PhaseSend {
            is_root: true,
            starts_session: true,
            planned_session_turns: 2,
        })
        .unwrap();
    context.progress().mark_sending_complete();
    context.progress().freeze_completed_counts();
    let result = tracker.on_session_retired(&SessionRetirement {
        session_id: "late",
        planned: 2,
        issued: 1,
        end: SessionEnd::Aborted,
    });
    assert_eq!(result, Err(RetireError::AfterCompletion));
    // The bracket still closes exactly once: the underflow guard is not
    // tripped by the frozen-phase path.
    assert_eq!(context.progress().snapshot().pending_branch_work, 0);
}

// Native profile checks both worker-local and phase-level admission.
mod hs11_retry;

fn run_centralized_with_abort(
    report: CentralizedReport,
) -> Result<aiperf_workloads::scheduling::scheduled::ScheduledRunReport> {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(synthetic_prepared_source(1, 8, 4, Some(0), "m"));
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let mut captured = None;
    let captured_slot = &mut captured;
    drive_sim(clock, move |_handle| async move {
        let workload = RequestRateWorkload::new(
            RequestRateConfig {
                arrival_pattern: ArrivalPattern::ConcurrencyBurst,
                request_rate: None,
                arrival_smoothness: None,
                session_concurrency: Some(1),
                prefill_concurrency: None,
                seed: 0,
            },
            source,
        )
        .unwrap()
        .with_failure_policy(OnFailure::Abort);
        let plan = aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan::new(
            aiperf_workloads::timing::PhaseConfig::new(
                "profiling",
                aiperf_workloads::timing::PhaseKind::Profiling,
                StopConfig {
                    total_expected_requests: Some(1),
                    ..StopConfig::default()
                },
            ),
            Rc::new(workload),
            aiperf_workloads::scheduling::scheduled::ScheduledAncillaryPolicies::default(),
        )
        .with_credit_dispatch(true);
        *captured_slot = Some(
            aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases(
                vec![plan],
                runtime_clock,
                Rc::new(ScriptedCentralizedDispatcher {
                    report,
                    credit_uuid: RefCell::new(None),
                    report_ready: Notify::new(),
                }),
                Rc::new(aiperf_workloads::timing::NoopPhaseObserver),
                aiperf_results::metrics::native_report_observer_factory(),
            )
            .await
            .map(|mut result| result.reports.pop().expect("one profiling report").report),
        );
    });
    captured.expect("centralized run completed")
}

#[test]
fn centralized_cancellation_settles_without_fail_fast_abort() {
    let report = run_centralized_with_abort(CentralizedReport::Cancelled)
        .expect("cancelled centralized credit must not latch abort");
    assert_eq!(report.turns.len(), 1);
    assert_eq!(
        report.turns[0].terminal_status,
        Some(ReplayTerminalStatus::Canceled)
    );
}

#[test]
fn centralized_sink_error_remains_failed_and_aborts() {
    let error = run_centralized_with_abort(CentralizedReport::Failed)
        .expect_err("transport failure must still latch abort");
    assert!(
        error.to_string().contains("failed under abort-on-failure"),
        "unexpected abort error: {error:#}"
    );
}

enum CentralizedReport {
    Cancelled,
    Failed,
}

struct ScriptedCentralizedDispatcher {
    report: CentralizedReport,
    credit_uuid: RefCell<Option<uuid::Uuid>>,
    report_ready: Notify,
}

#[async_trait(?Send)]
impl TurnDispatcher for ScriptedCentralizedDispatcher {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        panic!("centralized must route this test through send_credit")
    }

    fn credit_transport(
        &self,
    ) -> Option<&dyn aiperf_workloads::scheduling::scheduled::TurnCreditTransport> {
        Some(self)
    }
}

#[async_trait(?Send)]
impl aiperf_workloads::scheduling::scheduled::TurnCreditTransport
    for ScriptedCentralizedDispatcher
{
    fn send_credit(
        &self,
        turn: TurnToSend,
        _cancellation: aiperf_core::request_execution::credit::CreditCancellation,
        _responses: aiperf_core::request_execution::credit::CreditResponses,
    ) -> Result<()> {
        assert!(
            self.credit_uuid.replace(Some(turn.uuid)).is_none(),
            "test dispatcher received more than one credit"
        );
        self.report_ready.notify_one();
        Ok(())
    }

    async fn next_credit_report(
        &self,
    ) -> Option<aiperf_workloads::scheduling::scheduled::TurnCreditReport> {
        if self.credit_uuid.borrow().is_none() {
            self.report_ready.notified().await;
        }
        let uuid = self.credit_uuid.borrow_mut().take()?;
        let kind = match self.report {
            CentralizedReport::Cancelled => {
                aiperf_workloads::scheduling::scheduled::TurnCreditReportKind::Cancelled
            }
            CentralizedReport::Failed => {
                aiperf_workloads::scheduling::scheduled::TurnCreditReportKind::CreditReturn(
                    Box::new(Err(anyhow!("scripted centralized transport failure"))),
                )
            }
        };
        Some(aiperf_workloads::scheduling::scheduled::TurnCreditReport {
            uuid,
            kind,
            origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
        })
    }

    fn cancel_credits(&self) {}

    fn local_worker_losses(&self) -> u64 {
        0
    }
}
