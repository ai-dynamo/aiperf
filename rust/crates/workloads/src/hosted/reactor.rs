// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive local runtime: construction has no clock; only the host advances it.

use crate::hosted::{executor::EmbedExecutor, *};
use aiperf_core::clock::{
    SimClock,
    park::{SimPollProgress, Starved, poll_until_parked},
};
use std::{
    future::Future,
    pin::{Pin, pin},
    rc::Rc,
    sync::Arc,
    task::Poll,
};

pub type Body = Pin<Box<dyn Future<Output = Result<(), EmbedError>>>>;
/// Builds one fresh workload body per reactor from immutable prepared state.
///
/// Shared, so one preparation can construct any number of independent
/// participants. The factory therefore captures only immutable prepared input;
/// everything a body mutates while it runs is created inside the call.
pub type MakeBody = Arc<dyn Fn(Rc<SimClock>, Rc<EmbedExecutor>) -> Body + Send + Sync>;

/// A `tokio` runtime whose blocking pool is shut down in the background when it
/// is dropped.
///
/// Dropping a `tokio::runtime::Runtime` inline panics when it happens inside an
/// async context, because shutdown would have to block. An embedder's replay
/// loop commonly runs under `#[tokio::main]`, so the runtime must be released
/// without blocking. `shutdown_background` is documented as safe there.
pub struct OwnedRuntime(Option<tokio::runtime::Runtime>);

impl OwnedRuntime {
    pub fn new(runtime: tokio::runtime::Runtime) -> Self {
        Self(Some(runtime))
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: the runtime is only taken in `Drop`, which ends the value's life"
    )]
    fn enter(&self) -> tokio::runtime::EnterGuard<'_> {
        self.0
            .as_ref()
            .expect("the hosted runtime is live for the reactor's whole life")
            .enter()
    }
}

impl Drop for OwnedRuntime {
    fn drop(&mut self) {
        if let Some(runtime) = self.0.take() {
            runtime.shutdown_background();
        }
    }
}

// One hosted contract for preparation and execution; never sampled from ambient
// process state. Python preserves the default native/oracle-compatible stream.
pub const HOSTED_RNG_BACKEND: aiperf_core::rng::RuntimeRngBackend =
    aiperf_core::rng::RuntimeRngBackend::Python;

/// Time-free executable state, including its immutable RNG construction policy.
///
/// Reusable: every reactor calls the same factory and receives a fresh body.
#[derive(Clone)]
pub struct BodyFactory {
    pub make: MakeBody,
    pub rng_backend: aiperf_core::rng::RuntimeRngBackend,
}

impl BodyFactory {
    pub fn new(
        make: impl Fn(Rc<SimClock>, Rc<EmbedExecutor>) -> Body + Send + Sync + 'static,
    ) -> Self {
        Self {
            make: Arc::new(make),
            rng_backend: HOSTED_RNG_BACKEND,
        }
    }

    /// A factory consumed exactly once, moving its prepared state into the body.
    ///
    /// A prepared participant owns its own factory and starts once, so the
    /// scheduled path moves its run into the body instead of deep-cloning it
    /// per construction. A second construction fails rather than replaying
    /// moved-out state.
    pub fn single_use(
        make: impl FnOnce(Rc<SimClock>, Rc<EmbedExecutor>) -> Body + Send + 'static,
    ) -> Self {
        let slot = std::sync::Mutex::new(Some(make));
        Self::new(move |clock, executor| {
            let make = slot.lock().ok().and_then(|mut slot| slot.take());
            match make {
                Some(make) => make(clock, executor),
                None => Box::pin(async {
                    Err(EmbedError::Execution(
                        "a single-use body was constructed twice".into(),
                    ))
                }),
            }
        })
    }

    /// Test alias for [`Self::single_use`].
    #[cfg(any(test, feature = "test-util"))]
    pub fn once(
        make: impl FnOnce(Rc<SimClock>, Rc<EmbedExecutor>) -> Body + Send + 'static,
    ) -> Self {
        Self::single_use(make)
    }
}

pub struct Reactor {
    // Drop all task futures before their runtime and executor.
    pub body: Option<Body>,
    pub local: tokio::task::LocalSet,
    pub reports: tokio::task::LocalSet,
    pub tasks_done: bool,
    pub runtime: OwnedRuntime,
    pub executor: Rc<EmbedExecutor>,
    pub clock: Rc<SimClock>,
    pub progress: SimPollProgress,
    pub rng_backend: aiperf_core::rng::RuntimeRngBackend,
    pub done: bool,
}
impl Reactor {
    pub fn start(
        now: SimInstant,
        factory: BodyFactory,
        native_results: &'static dyn aiperf_core::model::metrics::observer_metadata::NativeReportObserverFactory,
        server_metrics: &'static dyn aiperf_core::model::metrics::NativeServerMetricsAccumulatorFactory,
    ) -> Result<Self, EmbedError> {
        // Timer order is arming order: a sleep
        // already due when armed keeps its arming sequence, and
        // `poll_until_parked` releases it in `(effective deadline, sequence)`
        // order at each park.
        let clock = Rc::new(SimClock::new_at(now.as_nanos()).ordering_due_sleeps());
        // Wrap immediately: if body construction panics under an embedder's
        // async runtime, an unwrapped `Runtime` would panic again during
        // unwinding and abort the process instead of unwinding to the caller.
        let runtime = OwnedRuntime::new(
            tokio::runtime::Builder::new_current_thread()
                .build()
                .map_err(|error| EmbedError::Lowering(Box::new(error)))?,
        );
        let local = tokio::task::LocalSet::new();
        let executor = Rc::new(EmbedExecutor::new(
            clock.clone(),
            now.as_nanos(),
            native_results,
            server_metrics,
        ));
        // Same-instant progress is judged by finished work, not poll count: the
        // executor's completed-work counter keeps a long zero-delay burst that
        // retires tasks or takes in engine effects from looking like a spin.
        let progress = SimPollProgress::with_work(&clock, executor.completed_work());
        // Construction may spawn local tasks; it happens only after start and
        // while both the local scheduler and the runtime are entered.
        let rng_backend = factory.rng_backend;
        let body = aiperf_core::rng::with_runtime_rng_backend(rng_backend, || {
            let _runtime = runtime.enter();
            let _local = local.enter();
            (factory.make)(clock.clone(), executor.clone())
        });
        Ok(Self {
            clock,
            executor,
            runtime,
            local,
            reports: tokio::task::LocalSet::new(),
            tasks_done: false,
            body: Some(body),
            progress,
            rng_backend,
            done: false,
        })
    }
    pub fn step(&mut self, input: StepInput<'_>) -> Result<StepOutput, EmbedError> {
        // Scope the entire pump, not just the root future: LocalSet child tasks
        // can lazily construct samplers and arrival generators after an await.
        // Nothing remains installed while the host handles the returned batch.
        aiperf_core::rng::with_runtime_rng_backend(self.rng_backend, || self.step_inner(input))
    }

    fn step_inner(&mut self, input: StepInput<'_>) -> Result<StepOutput, EmbedError> {
        let previous = SimInstant::from_nanos(self.clock.now_ns());
        if input.now < previous {
            return Err(ContractViolation::TimeRegressed {
                from: previous,
                to: input.now,
            }
            .into());
        }
        // Validate stop authority before accepting any engine observation or
        // report mutation from this step.
        match input.halt.as_ref() {
            Some(HaltCause::VirtualTimeLimit { limit }) if *limit != input.now => {
                return Err(ContractViolation::HaltCutoffMismatch {
                    limit: *limit,
                    now: input.now,
                }
                .into());
            }
            Some(HaltCause::Host(label))
                if !crate::hosted::is_printable_label(label, MAX_HALT_LABEL_LEN) =>
            {
                return Err(ContractViolation::HaltLabel {
                    max: MAX_HALT_LABEL_LEN,
                }
                .into());
            }
            _ => {}
        }
        // A pending timer fires at its own instant. Stepping past it would
        // wake it late and stamp the work it releases with the wrong time.
        if let Some(next_ns) = self.clock.next_event_time()
            && next_ns < input.now.as_nanos()
        {
            return Err(ContractViolation::TimeOvershoot {
                next: SimInstant::from_nanos(next_ns),
                now: input.now,
            }
            .into());
        }
        refuse_deadline_ties(
            self.clock.next_event_time() == Some(input.now.as_nanos()),
            &input,
        )?;
        refuse_crossed_feedback_boundary(&input)?;
        // Observations are previous host effects, in emission order. The host
        // calls us before it settles physical events tied with a timer or halt
        // at T, so every observation applied here precedes the halt below.
        for observation in input.observations {
            self.executor
                .observe(observation, input.now, &self.reports)?;
        }
        if let Some(cause) = input.halt {
            self.executor.state.borrow_mut().halt(cause, input.now);
            // Abandon workload work, not client custody. Remaining obligations
            // require withdrawal, client-only settlement, or an engine terminal;
            // none may introduce a future transport start after this halt.
            self.body.take();
            // Dropping the workload LocalSet also drops detached generators and
            // their request guards. Report tasks have separate custody and live
            // through the halt until their accepted terminals are reconciled.
            self.local = tokio::task::LocalSet::new();
            self.done = true;
        }
        self.clock.advance_to(input.now.as_nanos());
        let _guard = self.runtime.enter();
        loop {
            // Polling LocalSet itself supplies its physical task-retirement witness;
            // a root future returning is not proof that detached generators retired.
            let body = &mut self.body;
            let done = &mut self.done;
            let tasks_done = &mut self.tasks_done;
            let local = &mut self.local;
            let reports = &mut self.reports;
            let drive = std::future::poll_fn(|cx| {
                {
                    let _local = local.enter();
                    if let Some(future) = body.as_mut() {
                        match future.as_mut().poll(cx) {
                            Poll::Ready(result) => {
                                *body = None;
                                *done = true;
                                if let Err(error) = result {
                                    return Poll::Ready(Err(error));
                                }
                            }
                            Poll::Pending => {}
                        }
                    }
                }
                let workload_done = Pin::new(&mut *local).poll(cx).is_ready();
                let reports_done = Pin::new(&mut *reports).poll(cx).is_ready();
                *tasks_done = workload_done && reports_done;
                // The extracted helper, not the body's completion, ends a turn.
                Poll::Pending::<Result<(), EmbedError>>
            });
            match poll_until_parked(&self.clock, &mut self.progress, pin!(drive)) {
                Ok(Poll::Ready(result)) => result?,
                Ok(Poll::Pending) => {}
                Err(Starved { at_ns }) => {
                    return Err(
                        ContractViolation::ClockStarved(SimInstant::from_nanos(at_ns)).into(),
                    );
                }
            }
            if let Some(error) = self.executor.state.borrow().failure() {
                return Err(error);
            }
            // Withdrawal can wake a dispatch waiter after the poll helper has
            // parked. Re-poll at this same instant until no withdrawal remains;
            // only then is the advertised wakeup a true host-loop park witness.
            if !self.executor.state.borrow_mut().withdraw_batch() {
                break;
            }
        }
        let next_wakeup = self.clock.next_event_time().map(SimInstant::from_nanos);
        if next_wakeup.is_some_and(|at| at <= input.now) {
            return Err(ContractViolation::NotParked(input.now).into());
        }
        Ok(self.executor.state.borrow_mut().batch(next_wakeup))
    }
}

/// A newly reported start can release a zero-delay child; send completion can
/// arm a zero-delay cancel. Both need a full park before downstream effects even
/// when the clock had no timer before this batch. Independent same-kind facts
/// may share a round, but a mixed round cannot establish that causal closure.
fn refuse_crossed_feedback_boundary(input: &StepInput<'_>) -> Result<(), EmbedError> {
    for observation in input.observations {
        let (id, at, kind, is_homogeneous) = match observation {
            Observation::TransportStarted { id, at } => (
                *id,
                *at,
                "transport start",
                input
                    .observations
                    .iter()
                    .all(|observation| matches!(observation, Observation::TransportStarted { .. })),
            ),
            Observation::RequestSent { id, at } => (
                *id,
                *at,
                "request sent",
                input
                    .observations
                    .iter()
                    .all(|observation| matches!(observation, Observation::RequestSent { .. })),
            ),
            _ => continue,
        };
        if !is_homogeneous {
            return Err(ContractViolation::FeedbackBoundary { id, at, kind }.into());
        }
        // A homogeneous round needs just one scan, independent of its size.
        break;
    }
    Ok(())
}

/// A due timer or halt owns its instant before tied request facts. The host
/// must first obtain the deadline's cancellations/submissions, then report
/// compatible facts in a subsequent same-instant step.
pub(crate) fn refuse_deadline_ties(
    is_timer_due: bool,
    input: &StepInput<'_>,
) -> Result<(), EmbedError> {
    if !is_timer_due && input.halt.is_none() {
        return Ok(());
    }
    for observation in input.observations {
        let (id, at, kind) = match observation {
            Observation::TransportStarted { id, at } => (*id, *at, "transport start"),
            Observation::RequestSent { id, at } => (*id, *at, "request sent"),
            Observation::EngineArrived { id, at } => (*id, *at, "engine arrival"),
            Observation::WithdrawnBeforeDispatch { id, at } => {
                (*id, *at, "pre-dispatch withdrawal")
            }
            Observation::TerminalBeforeEngine { id, at, .. } => (*id, *at, "client-only terminal"),
            Observation::Admitted { id, at, .. } => (*id, *at, "engine admission"),
            Observation::Token { id, at, .. } => (*id, *at, "token"),
            Observation::Terminal { id, at, .. } => (*id, *at, "terminal"),
            Observation::EngineMetrics { .. } => continue,
        };
        if at.as_nanos() == input.now.as_nanos() {
            return Err(ContractViolation::DeadlineTie { id, at, kind }.into());
        }
    }
    Ok(())
}
