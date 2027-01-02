// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded native authority loop; the supervisor never executes tasks or writes the PVC.

use std::future::Future;
use std::pin::Pin;
use std::process::{Command, ExitStatus};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::timeout;

use crate::kube::deployment::authority::{
    AuthorityError, AuthorityGuard, AuthorityIdentity, AuthorityObservation, EngineAction,
    EngineState, PauseInterval,
};
use crate::kube::deployment::pause::PauseWriter;
use crate::kube::deployment::process::{NativeEngine, ProcessError};

/// Authenticated live control observation; this implementation must not write the run root.
pub trait AuthoritySource {
    /// Confirms renewal and complete CR/slot/claim/Pod identity for this incarnation.
    /// The supervisor bounds the entire future, including retries and all API calls.
    fn observe(
        &mut self,
    ) -> Pin<Box<dyn Future<Output = Result<AuthorityObservation, AuthorityError>> + '_>>;

    /// Confirm immutable interval persistence before allowance publication or SIGCONT.
    /// An ambiguous response must retry this exact interval; no PVC effects occur.
    fn prepare_resume(
        &mut self,
        interval: PauseInterval,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthorityError>> + '_>>;

    /// Retains a bounded in-memory observation for later control-plane publication.
    /// This hook must not block, issue requests, or perform file writes.
    fn record(&mut self, event: SupervisorEvent);
}

/// Local supervision evidence, never a remote fencing or cleanup assertion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupervisorEvent {
    /// A whole-engine stop request was issued at real monotonic time.
    PauseRequested(i64),
    /// Kernel stop was observed at real monotonic time.
    Stopped(i64),
    /// Published allowance exclusion before continuing the exact engine.
    Resumed { at_ns: i64, excluded_ns: i64 },
    /// Cooperative cancel was delivered under current authority.
    CancelDelivered(i64),
    /// Exact engine termination was observed and reaped.
    Exited(i64),
}

/// Positive bounded supervisor timings, all on real time rather than phase budgets.
#[derive(Clone, Copy, Debug)]
pub struct SupervisorPolicy {
    /// Entire API observation cycle timeout.
    pub observation_ns: i64,
    /// Maximum interval between exact process/control observations.
    pub poll_ns: i64,
    /// Real wall-clock grace after authorized cancellation before a forced local kill.
    /// Authority-loss suspension also consumes this operational shutdown grace;
    /// expiration is crash-equivalent, never a result or release assertion.
    pub drain_ns: i64,
    /// Maximum wait for exact local kill/reap evidence.
    pub reap_ns: i64,
}

impl SupervisorPolicy {
    fn validate(&self) -> Result<(), SupervisorError> {
        if [
            self.observation_ns,
            self.poll_ns,
            self.drain_ns,
            self.reap_ns,
        ]
        .into_iter()
        .any(|value| value <= 0)
            || self.observation_ns > 10_000_000_000
            || self.poll_ns > 1_000_000_000
        {
            return Err(SupervisorError::Policy);
        }
        Ok(())
    }
}

/// Why this supervisor stopped. None of these establishes ResourcesReleased.
#[derive(Debug)]
pub enum SupervisorOutcome {
    /// The engine returned; its sealed evidence/receipts, not this status, decide results.
    EngineExited(ExitStatus),
    /// Cancellation/deletion was observed before an engine was ever created.
    NoExecution,
    /// Authority was permanently revoked; exact engine death was observed when one existed.
    Revoked(Option<ExitStatus>),
    /// A bounded cooperative drain expired and exact local death was then observed.
    DrainExpired(ExitStatus),
}

/// Content-free supervision failures; drop/Pod teardown never become release evidence.
#[derive(Debug, thiserror::Error)]
pub enum SupervisorError {
    /// Invalid local policy.
    #[error("invalid detached eval supervisor policy")]
    Policy,
    /// Local process transition or cleanup remains unresolved.
    #[error(transparent)]
    Process(#[from] ProcessError),
    /// Signal/ledger setup failed.
    #[error("detached eval supervisor setup failed: {0}")]
    Io(#[from] std::io::Error),
    /// An internal engine transition was inconsistent.
    #[error("detached eval supervisor state is inconsistent")]
    State,
}

async fn prepare_continuation(
    source: &mut dyn AuthoritySource,
    clock: &Rc<dyn Clock>,
    policy: SupervisorPolicy,
    safe_until_ns: i64,
    interval: PauseInterval,
) -> Result<bool, AuthorityError> {
    let before = clock.now_ns();
    let runway = safe_until_ns
        .saturating_sub(before)
        .saturating_sub(policy.poll_ns);
    if runway <= 0 {
        return Ok(false);
    }
    match timeout(
        clock,
        runway.min(policy.observation_ns),
        source.prepare_resume(interval),
    )
    .await
    {
        Err(_) | Ok(Err(AuthorityError::Unavailable)) => return Ok(false),
        Ok(Err(error)) => return Err(error),
        Ok(Ok(())) => {}
    }
    let after = clock.now_ns();
    if after < before {
        return Err(AuthorityError::Clock);
    }
    // A completed future may have exhausted authority even if it won the timeout
    // race. Recheck after awaiting, before any allowance or process effect.
    Ok(after.saturating_add(policy.poll_ns) < safe_until_ns)
}

/// Trusted caller-owned native command and its inherited pause ledger.
/// The command must compose only in-cluster eval mechanisms with no local
/// session-escaping descendants; the installed role checks this before calling.
pub struct EngineLaunch {
    /// Exact installed native executable and hidden engine role arguments.
    pub command: Command,
    /// Ledger already inherited into command argv using PauseWriter::inherit_for.
    pub pauses: PauseWriter,
}

/// Supervises one incarnation. Production role admission requires namespace PID1.
///
/// Every child status is consumed by NativeEngine, including PID1 orphan reaping.
/// A terminating supervisor signal requests bounded drain only after renewed
/// authority; inability to renew keeps the engine frozen until Pod teardown.
pub async fn supervise(
    launch: EngineLaunch,
    expected: AuthorityIdentity,
    source: &mut dyn AuthoritySource,
    clock: Rc<dyn Clock>,
    policy: SupervisorPolicy,
) -> Result<SupervisorOutcome, SupervisorError> {
    policy.validate()?;
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
    let mut guard = AuthorityGuard::new(expected);
    let mut command = Some(launch.command);
    let mut pauses = launch.pauses;
    let mut engine: Option<NativeEngine> = None;
    let mut safe_until: Option<i64> = None;
    let mut drain_until: Option<i64> = None;
    let mut shutdown = false;
    loop {
        let now = clock.now_ns();
        if let Some(engine) = &mut engine {
            let prior = engine.state();
            match engine.poll()? {
                EngineState::Exited => {
                    source.record(SupervisorEvent::Exited(now));
                    return Ok(SupervisorOutcome::EngineExited(
                        engine.exit_status().ok_or(SupervisorError::State)?,
                    ));
                }
                EngineState::Stopped if prior != EngineState::Stopped => {
                    source.record(SupervisorEvent::Stopped(now));
                }
                _ => {}
            }
            if drain_until.is_some_and(|deadline| now >= deadline) {
                let exit = engine.kill_and_reap(clock.clone(), policy.reap_ns).await?;
                source.record(SupervisorEvent::Exited(clock.now_ns()));
                return Ok(SupervisorOutcome::DrainExpired(exit));
            }
            // Do not leave a running child active while an API cycle might
            // cross its previously confirmed safety horizon.
            if engine.state() == EngineState::Running
                && safe_until.is_none_or(|until| {
                    now.saturating_add(policy.observation_ns)
                        .saturating_add(policy.poll_ns)
                        >= until
                })
            {
                engine.request_pause()?;
                source.record(SupervisorEvent::PauseRequested(now));
            }
        }
        let observation = tokio::select! {
            result = timeout(&clock, policy.observation_ns, source.observe()) => {
                result.unwrap_or(Err(AuthorityError::Unavailable))
            }
            _ = terminate.recv(), if !shutdown => {
                shutdown = true;
                Err(AuthorityError::Unavailable)
            }
            _ = interrupt.recv(), if !shutdown => {
                shutdown = true;
                Err(AuthorityError::Unavailable)
            }
        };
        let mut observation = observation;
        let now = clock.now_ns();
        if observation
            .as_ref()
            .is_ok_and(|observed| now.saturating_add(policy.poll_ns) >= observed.valid_until_ns)
        {
            // A nominally fresh response with less than one poll of runway
            // cannot authorize start/resume followed by an ordinary sleep.
            observation = Err(AuthorityError::Unavailable);
        }
        if let Ok(observed) = &mut observation {
            safe_until = Some(observed.valid_until_ns);
            // A Pod termination request is local shutdown intent, not a claim
            // that the CR was cancelled or the node/storage writer is fenced.
            observed.deleting |= shutdown;
        } else {
            safe_until = None;
        }
        let now = clock.now_ns();
        let state = engine
            .as_ref()
            .map_or(EngineState::NotStarted, NativeEngine::state);
        for action in guard.reconcile(now, state, observation) {
            match action {
                EngineAction::Start => {
                    engine = Some(NativeEngine::spawn(
                        command.take().ok_or(SupervisorError::State)?,
                    )?);
                }
                EngineAction::CancelBeforeStart => return Ok(SupervisorOutcome::NoExecution),
                EngineAction::Kill => {
                    let exit = match &mut engine {
                        Some(engine) => {
                            Some(engine.kill_and_reap(clock.clone(), policy.reap_ns).await?)
                        }
                        None => None,
                    };
                    return Ok(SupervisorOutcome::Revoked(exit));
                }
                EngineAction::Pause => {
                    engine
                        .as_mut()
                        .ok_or(SupervisorError::State)?
                        .request_pause()?;
                    source.record(SupervisorEvent::PauseRequested(now));
                }
                EngineAction::Resume { excluded_pause_ns } => {
                    let interval = guard
                        .pending_resume()
                        .filter(|interval| interval.excluded_ns == excluded_pause_ns)
                        .ok_or(SupervisorError::State)?;
                    let decision = prepare_continuation(
                        source,
                        &clock,
                        policy,
                        safe_until.ok_or(SupervisorError::State)?,
                        interval,
                    )
                    .await;
                    match decision {
                        Ok(false) => continue,
                        Ok(true) => {}
                        Err(_) => {
                            let engine = engine.as_mut().ok_or(SupervisorError::State)?;
                            let exit = engine.kill_and_reap(clock.clone(), policy.reap_ns).await?;
                            source.record(SupervisorEvent::Exited(clock.now_ns()));
                            return Ok(SupervisorOutcome::Revoked(Some(exit)));
                        }
                    }
                    let engine = engine.as_mut().ok_or(SupervisorError::State)?;
                    if engine.poll()? == EngineState::Exited {
                        source.record(SupervisorEvent::Exited(clock.now_ns()));
                        return Ok(SupervisorOutcome::EngineExited(
                            engine.exit_status().ok_or(SupervisorError::State)?,
                        ));
                    }
                    pauses.publish_stopped(engine, interval)?;
                    engine.resume()?;
                    guard
                        .acknowledge_resume(interval)
                        .map_err(|_| SupervisorError::State)?;
                    source.record(SupervisorEvent::Resumed {
                        at_ns: clock.now_ns(),
                        excluded_ns: excluded_pause_ns,
                    });
                }
                EngineAction::Cancel => {
                    engine
                        .as_mut()
                        .ok_or(SupervisorError::State)?
                        .request_cancel()?;
                    drain_until = Some(now.saturating_add(policy.drain_ns));
                    source.record(SupervisorEvent::CancelDelivered(now));
                }
            }
        }
        tokio::select! {
            _ = clock.clone().sleep(policy.poll_ns) => {}
            _ = terminate.recv(), if !shutdown => shutdown = true,
            _ = interrupt.recv(), if !shutdown => shutdown = true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct GateSource {
        clock: Rc<aiperf_core::clock::SimClock>,
        after_ns: i64,
        outcome: Result<(), AuthorityError>,
        intervals: Vec<PauseInterval>,
    }

    impl AuthoritySource for GateSource {
        fn observe(
            &mut self,
        ) -> Pin<Box<dyn Future<Output = Result<AuthorityObservation, AuthorityError>> + '_>>
        {
            Box::pin(std::future::pending())
        }
        fn prepare_resume(
            &mut self,
            interval: PauseInterval,
        ) -> Pin<Box<dyn Future<Output = Result<(), AuthorityError>> + '_>> {
            Box::pin(async move {
                self.intervals.push(interval);
                self.clock.advance_to(self.after_ns);
                self.outcome
            })
        }
        fn record(&mut self, _event: SupervisorEvent) {}
    }

    #[tokio::test(flavor = "current_thread")]
    async fn successful_persistence_that_consumes_authority_cannot_continue() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let interval = PauseInterval {
            sequence: 1,
            stopped_at_ns: 0,
            excluded_ns: 0,
        };
        let policy = SupervisorPolicy {
            observation_ns: 50,
            poll_ns: 5,
            drain_ns: 100,
            reap_ns: 100,
        };
        let mut source = GateSource {
            clock: sim,
            after_ns: 101,
            outcome: Ok(()),
            intervals: Vec::new(),
        };
        assert!(
            !prepare_continuation(&mut source, &clock, policy, 100, interval)
                .await
                .unwrap()
        );
        assert_eq!(source.intervals, [interval]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unavailable_persistence_leaves_the_exact_interval_retryable() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let interval = PauseInterval {
            sequence: 1,
            stopped_at_ns: 0,
            excluded_ns: 0,
        };
        let policy = SupervisorPolicy {
            observation_ns: 50,
            poll_ns: 5,
            drain_ns: 100,
            reap_ns: 100,
        };
        let mut source = GateSource {
            clock: sim,
            after_ns: 1,
            outcome: Err(AuthorityError::Unavailable),
            intervals: Vec::new(),
        };
        assert!(
            !prepare_continuation(&mut source, &clock, policy, 100, interval)
                .await
                .unwrap()
        );
        source.outcome = Ok(());
        assert!(
            prepare_continuation(&mut source, &clock, policy, 100, interval)
                .await
                .unwrap()
        );
        assert_eq!(source.intervals, [interval, interval]);
    }
}
