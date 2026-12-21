// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Piecewise-linear request-rate schedule driven through [`Clock`].

use std::cell::RefCell;
use std::rc::Rc;

use crate::adaptive::{IntervalGenerator, intervals::IntervalError};
use crate::timing::{LocalPhaseFuture, ScheduledPhaseController};
use aiperf_core::clock::Clock;
use aiperf_core::config::model::rate_series::{RateSeriesPoint, validate_points};

/// Piecewise-linear request-rate schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct RateSeriesSchedule {
    /// Strictly increasing control points (≥2), validated at construction.
    points: Vec<RateSeriesPoint>,
}

impl RateSeriesSchedule {
    /// Build a validated schedule from `(time_s, qps)` pairs.
    pub fn new(points: impl IntoIterator<Item = (f64, f64)>) -> anyhow::Result<Self> {
        let points = points
            .into_iter()
            .map(|(time_s, qps)| RateSeriesPoint { time_s, qps })
            .collect::<Vec<_>>();
        validate_points(&points)?;
        Ok(Self { points })
    }
}

/// Interpolate the configured request rate at elapsed phase seconds.
#[expect(
    clippy::expect_used,
    reason = "invariant: a validated rate series has at least one control point"
)]
pub fn value_at(series: &RateSeriesSchedule, elapsed_sec: f64) -> f64 {
    // Index the control points directly: the points are already a strictly
    // increasing time series, so no per-call projection into two temporary
    // `Vec<f64>` is needed.
    let points = &series.points;
    if elapsed_sec <= points[0].time_s {
        return points[0].qps;
    }
    let last = points.last().expect("validated series");
    if elapsed_sec >= last.time_s {
        return last.qps;
    }
    let right = points.partition_point(|point| point.time_s <= elapsed_sec);
    let left = right.saturating_sub(1);
    let left_time = points[left].time_s;
    let right_time = points[right].time_s;
    let progress = (elapsed_sec - left_time) / (right_time - left_time);
    points[left].qps + (points[right].qps - points[left].qps) * progress
}

/// Clock-driven controller applying a rate series through an interval generator.
pub struct RateSeriesDriver {
    clock: Rc<dyn Clock>,
    series: RateSeriesSchedule,
    intervals: Rc<RefCell<Box<dyn IntervalGenerator>>>,
    start_delay_ns: u64,
    update_interval_ns: u64,
}

/// Errors from driving a rate series.
#[derive(Debug)]
pub enum RateSeriesError {
    /// The interval generator rejected a computed rate.
    Interval(IntervalError),
    /// The `AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL` override was rejected;
    /// the error names the variable.
    Env(crate::timing::TimingEnvError),
}

impl std::fmt::Display for RateSeriesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Interval(error) => write!(f, "{error}"),
            Self::Env(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for RateSeriesError {}

impl From<IntervalError> for RateSeriesError {
    fn from(error: IntervalError) -> Self {
        Self::Interval(error)
    }
}

impl From<crate::timing::TimingEnvError> for RateSeriesError {
    fn from(error: crate::timing::TimingEnvError) -> Self {
        Self::Env(error)
    }
}

impl RateSeriesDriver {
    /// Build a driver that updates `intervals` on a fixed cadence after an optional delay.
    ///
    /// The cadence is the oracle's public `AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL`
    /// override when set (validated at [`Self::spawn_local`], hard-erroring
    /// with the variable named), else [`crate::timing::RATE_RAMP_UPDATE_INTERVAL_NS`]
    /// (100ms, the oracle's default).
    pub fn new(
        clock: Rc<dyn Clock>,
        series: RateSeriesSchedule,
        intervals: Rc<RefCell<Box<dyn IntervalGenerator>>>,
        start_delay_ns: u64,
    ) -> Self {
        Self {
            clock,
            series,
            intervals,
            start_delay_ns,
            update_interval_ns: crate::timing::RATE_RAMP_UPDATE_INTERVAL_NS,
        }
    }

    /// Apply an undelayed initial rate synchronously, then spawn the update loop.
    pub fn spawn_local(
        mut self,
    ) -> Result<tokio::task::JoinHandle<Result<(), IntervalError>>, RateSeriesError> {
        self.update_interval_ns = crate::timing::rate_ramp_update_interval_override_ns()?
            .unwrap_or(crate::timing::RATE_RAMP_UPDATE_INTERVAL_NS);
        if self.start_delay_ns == 0 {
            let initial = value_at(&self.series, 0.0);
            self.intervals.borrow_mut().set_rate(initial)?;
        }
        Ok(tokio::task::spawn_local(async move { self.run().await }))
    }

    async fn run(self) -> Result<(), IntervalError> {
        if self.start_delay_ns > 0 {
            self.clock.clone().sleep(self.start_delay_ns as i64).await;
            let initial = value_at(&self.series, 0.0);
            self.intervals.borrow_mut().set_rate(initial)?;
        }
        let started_at_ns = self.clock.now_ns();
        let final_time_s = self.series.points.last().map(|p| p.time_s).unwrap_or(0.0);
        loop {
            self.clock
                .clone()
                .sleep(self.update_interval_ns as i64)
                .await;
            let elapsed_sec =
                (self.clock.now_ns().saturating_sub(started_at_ns).max(0) as f64) / 1e9;
            let rate = value_at(&self.series, elapsed_sec);
            self.intervals.borrow_mut().set_rate(rate)?;
            if elapsed_sec >= final_time_s {
                break;
            }
        }
        Ok(())
    }
}

/// Phase controller owning one rate-series background task.
pub struct RateSeriesScheduledPhaseController {
    driver: RefCell<Option<RateSeriesDriver>>,
    handle: RefCell<Option<tokio::task::JoinHandle<Result<(), IntervalError>>>>,
}

impl RateSeriesScheduledPhaseController {
    /// Take ownership of the prepared driver for one phase.
    pub fn new(driver: RateSeriesDriver) -> Self {
        Self {
            driver: RefCell::new(Some(driver)),
            handle: RefCell::new(None),
        }
    }
}

impl ScheduledPhaseController for RateSeriesScheduledPhaseController {
    fn start(&self) -> anyhow::Result<()> {
        let driver = self
            .driver
            .borrow_mut()
            .take()
            .ok_or_else(|| anyhow::anyhow!("rate-series controller was already started"))?;
        *self.handle.borrow_mut() = Some(driver.spawn_local()?);
        Ok(())
    }

    fn stop(&self) -> LocalPhaseFuture<anyhow::Result<()>> {
        self.driver.borrow_mut().take();
        let handle = self.handle.borrow_mut().take();
        Box::pin(async move {
            if let Some(handle) = handle {
                handle.abort();
                match handle.await {
                    Ok(result) => result?,
                    Err(error) if error.is_cancelled() => {}
                    Err(error) => return Err(error.into()),
                }
            }
            Ok(())
        })
    }

    // Intentionally inherits the default `pending` wait_until_stop: rate series
    // only updates arrival rate and never independently ends issuance. An
    // immediately-ready future would cancel the workload in
    // `ScheduledPhaseExecution::execute`'s select.
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adaptive::make_interval_generator;
    use aiperf_core::protocol::protocol_dto::ArrivalPattern;

    type RateApplications = Rc<RefCell<Vec<(i64, f64)>>>;
    type SharedIntervals = Rc<RefCell<Box<dyn IntervalGenerator>>>;

    struct RecordingIntervals {
        inner: Box<dyn IntervalGenerator>,
        clock: Rc<dyn Clock>,
        applications: RateApplications,
    }

    impl IntervalGenerator for RecordingIntervals {
        fn next_interval_ns(&mut self) -> i64 {
            self.inner.next_interval_ns()
        }

        fn set_rate(&mut self, rate: f64) -> Result<(), IntervalError> {
            self.inner.set_rate(rate)?;
            self.applications
                .borrow_mut()
                .push((self.clock.now_ns(), rate));
            Ok(())
        }

        fn rate(&self) -> f64 {
            self.inner.rate()
        }

        fn rate_changes(&self) -> Option<tokio::sync::watch::Receiver<()>> {
            self.inner.rate_changes()
        }
    }

    fn recorded_intervals_with_arrival(
        clock: Rc<dyn Clock>,
        pattern: ArrivalPattern,
        initial_rate: f64,
        smoothness: Option<f64>,
    ) -> (SharedIntervals, RateApplications) {
        let applications = Rc::new(RefCell::new(Vec::new()));
        let intervals: SharedIntervals = Rc::new(RefCell::new(Box::new(RecordingIntervals {
            inner: make_interval_generator(
                pattern,
                Some(initial_rate),
                smoothness,
                aiperf_core::rng::RngRoot::new(Some(42)),
            )
            .unwrap(),
            clock,
            applications: applications.clone(),
        })));
        (intervals, applications)
    }

    fn recorded_intervals(clock: Rc<dyn Clock>) -> (SharedIntervals, RateApplications) {
        recorded_intervals_with_arrival(clock, ArrivalPattern::Constant, 0.8, None)
    }

    fn recorded_gamma_intervals(clock: Rc<dyn Clock>) -> (SharedIntervals, RateApplications) {
        recorded_intervals_with_arrival(clock, ArrivalPattern::Gamma, 10.0, Some(2.0))
    }

    fn invalid_gamma_scale_series() -> RateSeriesSchedule {
        RateSeriesSchedule::new([(0.0, 10.0), (0.1, f64::MAX)])
            .expect("finite positive control points pass construction validation")
    }

    #[test]
    fn delayed_series_does_not_overwrite_the_ramp_before_its_first_tick() {
        use crate::timing::{LinearRamp, RampDriver, RamperConfig};
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::drive_sim;
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let (intervals, applications) = recorded_intervals(clock.clone());
        let outcome = drive_sim(clock, move |_handle| async move {
            let ramp_intervals = intervals.clone();
            let ramp = RampDriver::new_checked(
                body_clock.clone(),
                Box::new(LinearRamp::new(
                    RamperConfig::new(0.8, 8.0, 1_000_000_000)
                        .unwrap()
                        .with_update_interval_ns(100_000_000)
                        .unwrap(),
                )),
                move |rate| {
                    ramp_intervals.borrow_mut().set_rate(rate)?;
                    Ok(())
                },
            );
            let ramp_handle = ramp.spawn_local().unwrap();
            let series = RateSeriesDriver::new(
                body_clock.clone(),
                RateSeriesSchedule::new([(0.0, 8.0), (0.5, 16.0)]).unwrap(),
                intervals.clone(),
                1_000_000_000,
            )
            .spawn_local()
            .unwrap();
            assert_eq!(intervals.borrow().rate(), 0.8, "ramp owns phase start");
            body_clock.sleep(50_000_000).await;
            assert_eq!(
                intervals.borrow().rate(),
                0.8,
                "ramp owns the pre-tick interval"
            );
            assert_eq!(*applications.borrow(), vec![(0, 0.8)]);
            ramp_handle.stop();
            assert!(ramp_handle.wait().await.unwrap_err().is_cancelled());
            series.abort();
            assert!(series.await.unwrap_err().is_cancelled());
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn delayed_series_applies_initial_at_handoff_without_an_extra_cadence() {
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::drive_sim;
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let (intervals, applications) = recorded_intervals(clock.clone());
        let outcome = drive_sim(clock, move |_handle| async move {
            RateSeriesDriver::new(
                body_clock,
                RateSeriesSchedule::new([(0.0, 8.0), (0.5, 16.0)]).unwrap(),
                intervals,
                1_000_000_000,
            )
            .spawn_local()
            .unwrap()
            .await
            .unwrap()
            .unwrap();
            let applications = applications.borrow();
            let first_handoff = applications.iter().find(|(at, _)| *at >= 1_000_000_000);
            // Real oracle _run sleeps the delay, then applies value_at(0).
            assert_eq!(first_handoff, Some(&(1_000_000_000, 8.0)));
            assert_eq!(applications.first(), first_handoff);
            assert_eq!(applications.last(), Some(&(1_500_000_000, 16.0)));
        });
        assert!(!outcome.deadlocked);
    }

    /// premise guard: rate-series replicas sample the phase-elapsed
    /// clock and interpolate (`value_at`) at each wake; nothing indexes the
    /// schedule by tick. A replica whose wake is delayed applies the rate at
    /// its OWN elapsed time, so the same successful-set ordinal is a different
    /// phase event on each replica — per-replica set ordinals are not a common
    /// epoch, and a phase-owned renewal authority cannot identify rate
    /// events across workers by ordinal. If the driver ever becomes
    /// tick-indexed instead of elapsed-sampled, this guard fails.
    #[test]
    fn delayed_replica_set_ordinals_are_not_a_common_epoch() {
        use std::cell::Cell;
        use std::future::Future;
        use std::pin::Pin;

        use aiperf_core::clock::Clock;
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::drive_sim;
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        /// The driver's first loop sleep overshoots by one fixed amount,
        /// emulating an executor-delayed wake on an otherwise punctual
        /// replica.
        struct OversleepClock {
            sim: Rc<SimClock>,
            overshoot_ns: Cell<Option<i64>>,
        }

        impl Clock for OversleepClock {
            fn now_ns(&self) -> i64 {
                self.sim.now_ns()
            }

            fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
                let extra = self.overshoot_ns.take().unwrap_or(0);
                self.sim.clone().sleep(duration_ns + extra)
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

        let series = RateSeriesSchedule::new([(0.0, 10.0), (1.0, 20.0)]).unwrap();
        let rate_at = |elapsed_ns: i64| value_at(&series, elapsed_ns as f64 / 1e9);

        let punctual_clock = Rc::new(SimClock::new());
        let punctual_body_clock = punctual_clock.clone();
        let punctual_series = series.clone();
        let (punctual_intervals, punctual_applications) =
            recorded_intervals(punctual_clock.clone());
        let outcome = drive_sim(punctual_clock, move |_handle| async move {
            RateSeriesDriver::new(punctual_body_clock, punctual_series, punctual_intervals, 0)
                .spawn_local()
                .unwrap()
                .await
                .unwrap()
                .unwrap();
        });
        assert!(!outcome.deadlocked);

        let delayed_sim = Rc::new(SimClock::new());
        let delayed_clock: Rc<dyn Clock> = Rc::new(OversleepClock {
            sim: delayed_sim.clone(),
            overshoot_ns: Cell::new(Some(250_000_000)),
        });
        let delayed_series = series.clone();
        let (delayed_intervals, delayed_applications) = recorded_intervals(delayed_clock.clone());
        let outcome = drive_sim(delayed_sim, move |_handle| async move {
            RateSeriesDriver::new(delayed_clock, delayed_series, delayed_intervals, 0)
                .spawn_local()
                .unwrap()
                .await
                .unwrap()
                .unwrap();
        });
        assert!(!outcome.deadlocked);

        let punctual = punctual_applications.borrow();
        let delayed = delayed_applications.borrow();
        // Both replicas share the synchronous initial application.
        assert_eq!(punctual[0], (0, rate_at(0)));
        assert_eq!(delayed[0], (0, rate_at(0)));
        // The punctual replica's first loop tick lands on the 100ms cadence;
        // the delayed replica's first tick lands at 350ms and interpolates the
        // rate at ITS elapsed time.
        assert_eq!(punctual[1], (100_000_000, rate_at(100_000_000)));
        assert_eq!(delayed[1], (350_000_000, rate_at(350_000_000)));
        assert_ne!(
            punctual[1], delayed[1],
            "set ordinal 1 is a different phase event on each replica"
        );
        // The delayed replica never applies the punctual replica's ordinal-1
        // rate at all: elapsed sampling skips the intermediate points, so no
        // ordinal-wise join across replicas is meaningful.
        let punctual_rates: Vec<f64> = punctual.iter().map(|(_, rate)| *rate).collect();
        assert!(
            !delayed.iter().any(|(_, rate)| *rate == punctual_rates[1]),
            "the delayed replica skipped the punctual replica's ordinal-1 event"
        );
    }

    fn sample_series() -> RateSeriesSchedule {
        RateSeriesSchedule::new([(10.0, 5.0), (20.0, 15.0), (30.0, 10.0)]).unwrap()
    }

    #[test]
    fn invalid_points_are_rejected_at_construction() {
        let cases = [
            (vec![], "at least two points"),
            (vec![(0.0, 1.0)], "at least two points"),
            (
                vec![(0.0, 1.0), (f64::INFINITY, 2.0)],
                "values must be finite",
            ),
            (vec![(0.0, 1.0), (1.0, f64::NAN)], "values must be finite"),
            (vec![(0.0, 1.0), (-1.0, 2.0)], "time_s must be non-negative"),
            (vec![(1.0, 1.0), (0.0, 2.0)], "strictly increasing"),
            (vec![(0.0, 1.0), (0.0, 2.0)], "strictly increasing"),
            (vec![(0.0, 0.0), (1.0, 2.0)], "qps must be greater than 0"),
            (vec![(0.0, -1.0), (1.0, 2.0)], "qps must be greater than 0"),
        ];

        for (points, expected) in cases {
            let error = RateSeriesSchedule::new(points)
                .expect_err("invalid points must fail before a schedule can be evaluated");
            assert!(
                error.to_string().contains(expected),
                "expected {expected:?}: {error:#}"
            );
        }
    }

    #[test]
    fn value_at_interpolates_and_holds_edges() {
        let series = sample_series();
        assert!((value_at(&series, 0.0) - 5.0).abs() < f64::EPSILON);
        assert!((value_at(&series, 10.0) - 5.0).abs() < f64::EPSILON);
        assert!((value_at(&series, 15.0) - 10.0).abs() < f64::EPSILON);
        assert!((value_at(&series, 20.0) - 15.0).abs() < f64::EPSILON);
        assert!((value_at(&series, 25.0) - 12.5).abs() < f64::EPSILON);
        assert!((value_at(&series, 40.0) - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    fn undelayed_driver_applies_initial_rate_synchronously() {
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::drive_sim;
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let (intervals, applications) = recorded_intervals(clock.clone());
        let outcome = drive_sim(clock, move |_handle| async move {
            let handle = RateSeriesDriver::new(
                body_clock,
                RateSeriesSchedule::new([(0.0, 5.0), (0.2, 15.0)]).unwrap(),
                intervals.clone(),
                0,
            )
            .spawn_local()
            .unwrap();
            assert_eq!(intervals.borrow().rate(), 5.0);
            assert_eq!(*applications.borrow(), vec![(0, 5.0)]);
            handle.await.unwrap().unwrap();
            assert_eq!(
                *applications.borrow(),
                vec![(0, 5.0), (100_000_000, 10.0), (200_000_000, 15.0)]
            );
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn driver_honors_start_delay_and_reaches_final_rate() {
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::drive_sim;
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let clock = Rc::new(SimClock::new());
        let clock_for_body = clock.clone();
        let intervals = Rc::new(RefCell::new(
            make_interval_generator(
                ArrivalPattern::Constant,
                Some(1.0),
                None,
                aiperf_core::rng::RngRoot::new(Some(0)),
            )
            .unwrap(),
        ));
        let observed_intervals = intervals.clone();
        let series = RateSeriesSchedule::new([(0.0, 5.0), (0.2, 15.0)]).unwrap();

        let outcome = drive_sim(clock.clone(), move |_handle| async move {
            let driver = RateSeriesDriver::new(
                clock_for_body,
                series,
                observed_intervals.clone(),
                300_000_000,
            );
            let handle = driver.spawn_local().unwrap();
            assert!((observed_intervals.borrow().rate() - 1.0).abs() < f64::EPSILON);
            handle.await.unwrap().unwrap();
        });

        assert!(!outcome.deadlocked);
        assert_eq!(clock.now_ns(), 500_000_000);
        assert!((intervals.borrow().rate() - 15.0).abs() < f64::EPSILON);
    }

    #[test]
    fn valid_series_gamma_scale_failure_is_returned_from_the_driver_task() {
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::drive_sim;
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let (intervals, applications) = recorded_gamma_intervals(clock.clone());
        let outcome = drive_sim(clock, move |_handle| async move {
            let error = RateSeriesDriver::new(
                body_clock,
                invalid_gamma_scale_series(),
                intervals.clone(),
                0,
            )
            .spawn_local()
            .unwrap()
            .await
            .unwrap()
            .unwrap_err();
            assert!(matches!(
                error,
                IntervalError::InvalidGammaScale { rate, smoothness }
                    if rate == f64::MAX && smoothness == 2.0
            ));
            assert_eq!(intervals.borrow().rate(), 10.0);
            assert_eq!(
                *applications.borrow(),
                vec![(0, 10.0)],
                "the rejected update must not replace or re-notify the prior rate"
            );
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn scheduled_controller_stop_reports_valid_series_gamma_scale_failure() {
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::drive_sim;
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let (intervals, applications) = recorded_gamma_intervals(clock.clone());
        let outcome = drive_sim(clock, move |_handle| async move {
            let controller = RateSeriesScheduledPhaseController::new(RateSeriesDriver::new(
                body_clock.clone(),
                invalid_gamma_scale_series(),
                intervals.clone(),
                0,
            ));
            controller.start().unwrap();
            body_clock.sleep(200_000_000).await;
            let error = controller
                .stop()
                .await
                .expect_err("a completed driver failure must reach scheduled teardown");
            assert!(matches!(
                error.downcast_ref::<IntervalError>(),
                Some(IntervalError::InvalidGammaScale { rate, smoothness })
                    if *rate == f64::MAX && *smoothness == 2.0
            ));
            assert_eq!(intervals.borrow().rate(), 10.0);
            assert_eq!(*applications.borrow(), vec![(0, 10.0)]);
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn ramp_update_interval_env_override_drives_the_series_cadence() {
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::drive_sim;

        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // 20ms override vs the 100ms default: over a 110ms observation the
        // flat series lands five cadence updates with the override against one
        // without it.
        let run_case = |override_seconds: Option<&str>| -> RateApplications {
            match override_seconds {
                Some(value) => unsafe {
                    std::env::set_var(crate::timing::RATE_RAMP_UPDATE_INTERVAL_ENV, value)
                },
                None => unsafe {
                    std::env::remove_var(crate::timing::RATE_RAMP_UPDATE_INTERVAL_ENV)
                },
            }
            let clock = Rc::new(SimClock::new());
            let body_clock = clock.clone();
            let (intervals, applications) = recorded_intervals(clock.clone());
            let observed = applications.clone();
            let outcome = drive_sim(clock, move |_handle| async move {
                let series = RateSeriesDriver::new(
                    body_clock.clone(),
                    RateSeriesSchedule::new([(0.0, 4.0), (1.0, 4.0)]).unwrap(),
                    intervals,
                    0,
                )
                .spawn_local()
                .unwrap();
                body_clock.sleep(110_000_000).await;
                series.abort();
                assert!(series.await.unwrap_err().is_cancelled());
            });
            unsafe { std::env::remove_var(crate::timing::RATE_RAMP_UPDATE_INTERVAL_ENV) };
            assert!(!outcome.deadlocked);
            observed
        };

        let with_override = run_case(Some("0.02"));
        assert_eq!(
            with_override.borrow().as_slice(),
            &[
                (0, 4.0),
                (20_000_000, 4.0),
                (40_000_000, 4.0),
                (60_000_000, 4.0),
                (80_000_000, 4.0),
                (100_000_000, 4.0),
            ],
            "the override cadence lands an update every 20ms"
        );
        let with_default = run_case(None);
        assert_eq!(
            with_default.borrow().as_slice(),
            &[(0, 4.0), (100_000_000, 4.0)],
            "the default keeps the oracle's 100ms cadence"
        );
    }

    #[test]
    fn ramp_update_interval_env_invalid_hard_errors_naming_the_variable() {
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // The env rejection happens before any task spawn, so no runtime is
        // needed; a rate-series driver and recording intervals are enough.
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let (intervals, _) = recorded_intervals(clock.clone());
        for raw in ["bogus", "0.001", "20", "nan"] {
            unsafe { std::env::set_var(crate::timing::RATE_RAMP_UPDATE_INTERVAL_ENV, raw) };
            let error = RateSeriesDriver::new(
                clock.clone(),
                RateSeriesSchedule::new([(0.0, 1.0), (1.0, 1.0)]).unwrap(),
                intervals.clone(),
                0,
            )
            .spawn_local()
            .expect_err("an out-of-range or unparseable override must be rejected");
            let message = error.to_string();
            assert!(
                message.contains(crate::timing::RATE_RAMP_UPDATE_INTERVAL_ENV),
                "the rejection must name the variable: {message}"
            );
        }
        unsafe { std::env::remove_var(crate::timing::RATE_RAMP_UPDATE_INTERVAL_ENV) };
    }
}
