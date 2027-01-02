// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual blocking-thread cancellation, delivery and quiet-window settlement.

use crate::docker_integration::lifecycle_inputs::{config, spec};
use crate::execution::contracts::execution::{
    ContainerLabelProbe, DockerBuildRequest, DockerCopyRequest, DockerCreateRequest,
    DockerExecRequest, DockerRemoveRequest, DockerRuntime, DockerStartRequest,
};
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::plan::ProviderCapabilities;
use aiperf_core::clock::Clock;
use aiperf_eval::docker::DockerAgentEnvironmentFactory;
use aiperf_workloads::agent::api::environment::{
    AgentEnvironmentFactory, EnvLabel, EnvironmentError, EnvironmentOpenContext,
};
use std::{cell::Cell, rc::Rc, time::Duration};

/// A condvar gate for the blocking-fake regressions: optionally blocks the
/// gated call until released; `entered` marks that the call started.
struct Gate {
    blocking: bool,
    entered: std::sync::Mutex<bool>,
    released: std::sync::Mutex<bool>,
    condvar: std::sync::Condvar,
}

impl Gate {
    fn new(blocking: bool) -> Self {
        Self {
            blocking,
            entered: std::sync::Mutex::new(false),
            released: std::sync::Mutex::new(false),
            condvar: std::sync::Condvar::new(),
        }
    }

    fn enter_and_wait(&self) {
        *self.entered.lock().unwrap() = true;
        if !self.blocking {
            return;
        }
        let mut released = self.released.lock().unwrap();
        while !*released {
            released = self.condvar.wait(released).unwrap();
        }
    }

    fn has_entered(&self) -> bool {
        *self.entered.lock().unwrap()
    }

    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.condvar.notify_all();
    }
}

struct GatedShared {
    create_gate: Gate,
    probe_gate: Gate,
    create_error: bool,
    probe_absences_remaining: std::sync::Mutex<u32>,
    calls: std::sync::Mutex<Vec<&'static str>>,
    label: String,
}

impl GatedShared {
    fn new(
        label: &str,
        gate_create: bool,
        gate_probe: bool,
        create_error: bool,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            create_gate: Gate::new(gate_create),
            probe_gate: Gate::new(gate_probe),
            create_error,
            probe_absences_remaining: std::sync::Mutex::new(0),
            calls: std::sync::Mutex::new(Vec::new()),
            label: label.to_owned(),
        })
    }

    /// The next `count` probes answer `Absent` before any `Present`: the
    /// late-creating incumbent shape.
    fn set_probe_absences(&self, count: u32) {
        *self.probe_absences_remaining.lock().unwrap() = count;
    }

    fn calls(&self) -> Vec<&'static str> {
        self.calls.lock().unwrap().clone()
    }
}

/// A failed assertion must never hang the process on a blocked thread.
struct ReleaseGatesOnDrop(std::sync::Arc<GatedShared>);

impl Drop for ReleaseGatesOnDrop {
    fn drop(&mut self) {
        self.0.create_gate.release();
        self.0.probe_gate.release();
    }
}

/// A blocking-backend fake with gated create/probe and recorded lifecycle
/// calls, for the cancellation-safety regressions.
struct GatedRuntime {
    shared: std::sync::Arc<GatedShared>,
}

impl DockerRuntime for GatedRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        unreachable!()
    }

    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        self.shared.create_gate.enter_and_wait();
        self.shared.calls.lock().unwrap().push("create");
        if self.shared.create_error {
            return Err(EvalExecutionError::ProcessFailure(
                "the provider refused the create".to_owned(),
            ));
        }
        Ok(())
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.shared.calls.lock().unwrap().push("start");
        Ok(())
    }

    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        unreachable!()
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        unreachable!()
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.shared.calls.lock().unwrap().push("remove");
        Ok(())
    }

    fn container_label_probe(
        &self,
        _: &str,
        _: &str,
        _: Duration,
    ) -> Result<ContainerLabelProbe, EvalExecutionError> {
        self.shared.probe_gate.enter_and_wait();
        self.shared.calls.lock().unwrap().push("probe");
        let mut absences = self.shared.probe_absences_remaining.lock().unwrap();
        if *absences > 0 {
            *absences -= 1;
            return Ok(ContainerLabelProbe::Absent);
        }
        drop(absences);
        Ok(ContainerLabelProbe::Present(Some(
            self.shared.label.clone(),
        )))
    }
}

fn gated_factory(shared: &std::sync::Arc<GatedShared>) -> DockerAgentEnvironmentFactory {
    let ctor_shared = shared.clone();
    DockerAgentEnvironmentFactory::with_blocking_fake(
        Rc::new(GatedRuntime {
            shared: shared.clone(),
        }),
        std::sync::Arc::new(move || {
            Box::new(GatedRuntime {
                shared: ctor_shared.clone(),
            })
        }),
        config(),
    )
    .expect("authority present on this build")
}

/// An open cancelled while its create is still blocked on the provider is
/// compensated by the abandonment supervisor, and the reaper's drain waits
/// for that compensation.
#[tokio::test(flavor = "current_thread")]
async fn cancelled_open_is_compensated_and_drain_waits_for_it() {
    use aiperf_workloads::agent::api::environment::EnvironmentReaper;

    tokio::task::LocalSet::new()
        .run_until(async {
            let shared = GatedShared::new("runx", true, false, false);
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 30_000_000_000);
            let factory = gated_factory(&shared);
            let label = EnvLabel::new("runx").expect("valid label");
            let spec = spec("sha256:proof");
            // Box::pin so the later drop(open) really drops the future:
            // tokio::pin! would shadow it as Pin<&mut _>, and dropping the
            // wrapper would leave the open (and its pending-open
            // registration) alive to the end of the scope.
            let mut open = Box::pin(factory.open(
                &spec,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
            ));
            assert!(futures::poll!(&mut open).is_pending());
            let _release = ReleaseGatesOnDrop(shared.clone());
            // Wait until the blocking create is actually in flight. Each
            // poll drives the open future forward (staging offload, then
            // the supervised create); nothing else advances it.
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while !shared.create_gate.has_entered() {
                assert!(std::time::Instant::now() < deadline, "create never entered");
                assert!(futures::poll!(&mut open).is_pending());
            }
            // Abandon the open mid-call: the call is owned by its
            // supervisor, which compensates after it completes.
            drop(open);
            // Start draining: the supervisor's registration must hold it.
            let mut drain = Box::pin(reaper.drain());
            assert!(
                futures::poll!(&mut drain).is_pending(),
                "drain must wait for the abandoned create's compensation"
            );
            shared.create_gate.release();
            drain.await;
            assert_eq!(
                shared.calls(),
                vec!["create", "probe", "remove"],
                "the supervisor compensated the completed create"
            );
            assert_eq!(reaper.leaked_environments(), 0);
        })
        .await;
}

/// Delivery is not ownership transfer: a create whose outcome was
/// DELIVERED to the still-alive open future but not yet CONSUMED (the
/// opener dropped before its next poll) is compensated by the open's
/// provisioning ownership, or the delivered container would leak. The
/// test-only delivery observer proves the successful send happened before
/// the cancellation, so this exercises the ownership guard and cannot
/// silently pass through the in-flight abandonment path.
#[tokio::test(flavor = "current_thread")]
async fn cancel_after_successful_delivery_is_compensated() {
    use aiperf_workloads::agent::api::environment::EnvironmentReaper;

    tokio::task::LocalSet::new()
        .run_until(async {
            let shared = GatedShared::new("runx", false, false, false);
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 30_000_000_000);
            let mut factory = gated_factory(&shared);
            let delivered = Rc::new(Cell::new(0));
            let observed = delivered.clone();
            factory.set_delivery_observer(Rc::new(move || {
                observed.set(observed.get() + 1);
            }));
            let label = EnvLabel::new("runx").expect("valid label");
            let spec = spec("sha256:proof");
            let mut open = Box::pin(factory.open(
                &spec,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
            ));
            // Drive until the supervisor PROVES it delivered the create's
            // outcome to the live receiver; the open is never polled
            // again after that, so the delivery stays unconsumed.
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while delivered.get() == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the create outcome was never delivered"
                );
                assert!(futures::poll!(&mut open).is_pending());
                tokio::task::yield_now().await;
            }
            // Cancel in the delivered-but-unconsumed window.
            drop(open);
            // The detached compensation carries a pending-open
            // registration, so drain waits for it.
            reaper.drain().await;
            assert_eq!(
                shared.calls(),
                vec!["create", "probe", "remove"],
                "the delivered container was compensated (no start was ever issued)"
            );
            assert_eq!(reaper.leaked_environments(), 0);
        })
        .await;
}

/// A live create error compensates under supervision: cancelling the open
/// while that compensation is mid-probe cannot strand it.
#[tokio::test(flavor = "current_thread")]
async fn cancel_during_live_error_compensation_still_compensates() {
    use aiperf_workloads::agent::api::environment::EnvironmentReaper;

    tokio::task::LocalSet::new()
        .run_until(async {
            let shared = GatedShared::new("runx", false, true, true);
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 30_000_000_000);
            let factory = gated_factory(&shared);
            let label = EnvLabel::new("runx").expect("valid label");
            let spec = spec("sha256:proof");
            let mut open = Box::pin(factory.open(
                &spec,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
            ));
            let _release = ReleaseGatesOnDrop(shared.clone());
            // Drive until the live-error compensation's probe is in
            // flight (blocked on its gate). The open cannot complete: the
            // probe stands between it and the error return.
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while !shared.probe_gate.has_entered() {
                assert!(std::time::Instant::now() < deadline, "probe never entered");
                assert!(futures::poll!(&mut open).is_pending());
                tokio::task::yield_now().await;
            }
            // Cancel mid-compensation, then let the probe finish.
            drop(open);
            shared.probe_gate.release();
            reaper.drain().await;
            assert_eq!(
                shared.calls(),
                vec!["create", "probe", "remove"],
                "the stranded-live-caller compensation completed"
            );
            assert_eq!(reaper.leaked_environments(), 0);
        })
        .await;
}

/// A kill-shorn CLI create can leave the daemon-side creation
/// outstanding: one `Absent` sample is not settled. The compensation
/// probe settles through the quiet window before answering, and removes
/// the incumbent once it materializes with this run's label.
#[tokio::test(flavor = "current_thread")]
async fn late_creating_incumbent_is_awaited_then_removed() {
    use aiperf_workloads::agent::api::environment::EnvironmentReaper;

    tokio::task::LocalSet::new()
        .run_until(async {
            let shared = GatedShared::new("runx", false, false, true);
            // The incumbent is invisible to the first two probes and
            // materializes (with this run's label) on the third.
            shared.set_probe_absences(2);
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 30_000_000_000);
            let factory = gated_factory(&shared);
            let label = EnvLabel::new("runx").expect("valid label");
            let spec = spec("sha256:proof");
            let result = factory
                .open(
                    &spec,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                )
                .await;
            let error = result.err();
            assert!(
                matches!(error, Some(EnvironmentError::Open(_))),
                "the refused create fails the open"
            );
            assert_eq!(
                shared.calls(),
                vec!["create", "probe", "probe", "probe", "remove"],
                "the probe settled the late materialization and removed it"
            );
            reaper.drain().await;
        })
        .await;
}

/// An incumbent that never materializes settles as absent through the
/// quiet window — no removal, and the sweep remains the backstop.
#[tokio::test(flavor = "current_thread")]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn permanently_absent_incumbent_settles_without_removal() {
    use aiperf_workloads::agent::api::environment::EnvironmentReaper;

    tokio::task::LocalSet::new()
        .run_until(async {
            let shared = GatedShared::new("runx", false, false, true);
            shared.set_probe_absences(1_000);
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 30_000_000_000);
            let factory = gated_factory(&shared);
            let label = EnvLabel::new("runx").expect("valid label");
            let spec = spec("sha256:proof");
            let started = std::time::Instant::now();
            let result = factory
                .open(
                    &spec,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                )
                .await;
            let elapsed = started.elapsed();
            let error = result.err();
            assert!(matches!(error, Some(EnvironmentError::Open(_))));
            let calls = shared.calls();
            assert!(
                !calls.contains(&"remove"),
                "settled absence never removes: {calls:?}"
            );
            assert!(
                calls.iter().filter(|call| **call == "probe").count() >= 3,
                "absence was sampled past the quiet window: {calls:?}"
            );
            assert!(
                elapsed >= Duration::from_millis(100),
                "settlement cannot conclude before the quiet window: {elapsed:?}"
            );
            reaper.drain().await;
        })
        .await;
}
