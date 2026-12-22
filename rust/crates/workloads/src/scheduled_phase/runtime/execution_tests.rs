// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private scheduled-execution ordering and abort-disposition tests.

use crate::timing::StopConfig;
use aiperf_core::clock::SimClock;
use async_trait::async_trait;

use super::test_support::measured_runtime;
use super::*;

#[test]
fn progress_stall_retains_profile_cancel_abort_identity() {
    let error = super::profile_cancel_abort_error(&crate::timing::RunAbort {
        reason: crate::timing::RunAbortReason::ProgressStall,
        detail: "Benchmark stalled: witness".to_owned(),
    });
    let abort = error.downcast_ref::<super::ProfileCancelAbort>().unwrap();
    assert_eq!(abort.reason, "progress_stall");
    assert_eq!(abort.reason_detail, "Benchmark stalled: witness");
    let failure = error
        .downcast_ref::<crate::prepared_run::PreparedRunFailure>()
        .unwrap();
    assert_eq!(failure.code, "progress_stall");
}

#[test]
fn phase_error_does_not_hide_self_abort_identity() {
    for reason in [
        crate::timing::RunAbortReason::ProgressStall,
        crate::timing::RunAbortReason::FailedRequestThreshold,
    ] {
        let abort = crate::timing::RunAbort {
            reason,
            detail: "abort witness".to_owned(),
        };
        let error = super::phase_abort_disposition::<()>(
            Err(anyhow::Error::new(
                aiperf_core::clock::cancellation::RunCancellationError("runner cleanup witness"),
            )),
            Some(&abort),
        )
        .unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<crate::prepared_run::PreparedRunFailure>()
                .unwrap()
                .code,
            reason.as_str()
        );
        assert!(error.downcast_ref::<super::ProfileCancelAbort>().is_some());
        let published = &error
            .downcast_ref::<crate::prepared_run::PreparedRunFailure>()
            .unwrap()
            .message;
        assert!(published.contains("abort witness"), "{published}");
        assert!(published.contains("runner cleanup witness"), "{published}");
        assert!(
            error
                .downcast_ref::<aiperf_core::clock::cancellation::RunCancellationError>()
                .is_none(),
            "the self-abort must not be reclassified as operator cancellation"
        );
    }
}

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

/// The owner-unit build must expose the real adaptive sampler without test-util.
#[cfg(not(feature = "test-util"))]
#[test]
fn phase_runtime_probe_retains_the_actual_adaptive_sampler() {
    use crate::adaptive::{
        AdaptiveControlVariable, AdaptiveRunConfig, AdaptiveStepConfig, CorrelationContext,
        SlaFilter, SlaOp, SlaStat, SlotPool, intervals::Constant,
    };
    use crate::scheduled_phase::adaptive::AdaptiveRuntimeExtension;
    use crate::timing::{ClockPhaseRunner, NoopPhaseExecutionFactory, NoopPhaseObserver};

    struct ObserveExtension {
        adaptive: AdaptiveRuntimeExtension,
        observer: RefCell<Option<Rc<dyn RequestObserver>>>,
    }

    impl ScheduledRuntimeExtension for ObserveExtension {
        fn build(
            &self,
            clock: Rc<dyn aiperf_core::clock::Clock>,
            observer_origin_ns: i64,
            phase_start_ns: i64,
            delegate: Rc<dyn RequestObserver>,
            controller: Rc<dyn ScheduledPhaseController>,
        ) -> Result<ScheduledRuntimeExtensionParts> {
            let parts = self.adaptive.build(
                clock,
                observer_origin_ns,
                phase_start_ns,
                delegate,
                controller,
            )?;
            // Retain the actual installed observer, not a separately built sampler.
            *self.observer.borrow_mut() = Some(parts.observer.clone());
            Ok(parts)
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
            panic!("sampler construction must not dispatch requests")
        }
    }

    let artifacts = tempfile::tempdir().unwrap();
    let extension = Rc::new(ObserveExtension {
        adaptive: AdaptiveRuntimeExtension {
            config: AdaptiveRunConfig {
                control_variable: AdaptiveControlVariable::Concurrency,
                minimum: 1.0,
                maximum: 4.0,
                assessment_period_ns: 1_000_000_000,
                sustain_duration_ns: 1_000_000_000,
                min_completed_requests: 1,
                sla_filters: vec![
                    SlaFilter::new("request_latency", SlaStat::P95, SlaOp::Le, 100.0).unwrap(),
                ],
                step: AdaptiveStepConfig::FixedPercent { percent: 10.0 },
                artifact_dir: artifacts.path().to_path_buf(),
                correlation: CorrelationContext::default(),
            },
            intervals: Rc::new(RefCell::new(Box::new(Constant::new(2.0).unwrap()))),
            session_slots: Some(Rc::new(SlotPool::new(4))),
            prefill_slots: None,
            user_target: None,
            session_target: Some(4),
            prefill_target: None,
            record_source: None,
            live: None,
        },
        observer: RefCell::new(None),
    });
    let clock = Rc::new(SimClock::new());
    let plan = plan().with_runtime_extension(extension.clone());
    let config = plan.config.clone();
    let runner = ClockPhaseRunner::new(
        config.clone(),
        clock.clone(),
        Rc::new(NoopPhaseObserver),
        Rc::new(NoopPhaseExecutionFactory),
    )
    .unwrap();
    let built = build_phase_runtime_for_probe(PhaseRuntimeProbeRequest {
        clock,
        native_results: super::test_support::noop_native_results(),
        dispatcher: Rc::new(NoDispatch),
        config: &config,
        plan,
        start_ns: 0,
        phase_start_ns: 0,
        context: runner.context(),
    })
    .unwrap();
    let sampler = built
        .sampler_witness()
        .expect("the adaptive sampler is retained");
    let observer = extension.observer.borrow().clone().unwrap();
    let uuid = Uuid::from_u128(1);
    observer.on_arrival(uuid, 0, 2, 1);
    observer.on_token(uuid, 10);
    observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 20);
    let window = sampler.borrow_mut().take(30);
    assert_eq!(window.completed(), 1);
    assert_eq!(window.total(), 1);
}

/// Exercise the production select, not a copy of its branch ordering.
#[tokio::test(start_paused = true)]
async fn completed_workload_error_wins_a_same_poll_controller_stop() {
    use crate::timing::{
        ClockPhaseRunner, NoopPhaseExecutionFactory, NoopPhaseObserver, Phase, PhaseExecution,
        ScheduledPhaseController,
    };
    use aiperf_core::clock::Clock;
    use futures::{FutureExt as _, poll};

    struct CompletingWorkload(Rc<SimClock>);

    #[async_trait(?Send)]
    impl Workload for CompletingWorkload {
        fn name(&self) -> &'static str {
            "tie_injection"
        }

        async fn execute(&self, _runtime: Rc<ScheduledRuntime>) -> Result<()> {
            self.0.clone().sleep(10).await;
            Err(anyhow!("completion outcome witness"))
        }
    }

    struct StoppingController(Rc<SimClock>);

    impl ScheduledPhaseController for StoppingController {
        fn start(&self) -> Result<()> {
            Ok(())
        }

        fn stop(&self) -> LocalPhaseFuture<Result<()>> {
            Box::pin(async { Ok(()) })
        }

        fn wait_until_stop(&self) -> LocalPhaseFuture<()> {
            self.0.clone().sleep(10)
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
            panic!("tie injection must not dispatch requests")
        }
    }

    let clock = Rc::new(SimClock::new());
    let config = plan().config;
    let runner = ClockPhaseRunner::new(
        config.clone(),
        clock.clone(),
        Rc::new(NoopPhaseObserver),
        Rc::new(NoopPhaseExecutionFactory),
    )
    .unwrap();
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(NoDispatch);
    let measured = measured_runtime(
        clock.clone(),
        0,
        dispatcher.clone(),
        config.stop,
        false,
        aiperf_core::model::metrics::MetricsConfig::default(),
        Phase::Profiling,
    );
    let execution = super::ScheduledPhaseExecution {
        phase_id: config.id,
        clock: clock.clone(),
        workload: Rc::new(CompletingWorkload(clock.clone())),
        runtime: measured.runtime,
        native_metrics: measured.native_metrics,
        tracker: Rc::new(super::PhaseDispatchTracker::new(runner.context())),
        wait_for_natural_drain: true,
        credit_returns: super::CreditReturnDemux::new(dispatcher),
        controller: Rc::new(StoppingController(clock.clone())),
        resources: Rc::new(super::NoopScheduledPhaseResources),
        sidecars: Vec::new(),
        reports: Rc::new(RefCell::new(Vec::new())),
        defer_report: false,
        finalized: std::cell::Cell::new(false),
    };
    let mut future = execution.execute();
    assert!(poll!(future.as_mut()).is_pending());
    assert_eq!(
        clock.scheduled_count(),
        2,
        "both select arms must be parked"
    );

    // Wake both deadlines before polling the select again. Neither branch can
    // win by waking earlier; both sleeps are ready in this exact next poll.
    clock.advance_to(10);
    let result = future
        .now_or_never()
        .expect("the tie must resolve in one poll");
    assert_eq!(
        result
            .expect_err("completion must win, not the stop arm's Ok(())")
            .message(),
        "scheduled workload: completion outcome witness"
    );
}
