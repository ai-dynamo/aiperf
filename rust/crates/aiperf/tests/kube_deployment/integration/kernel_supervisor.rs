// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authority supervision against exact real kernel process state.

use aiperf::kube::deployment::{
    authority::{AuthorityError, AuthorityIdentity, AuthorityObservation, PauseInterval},
    pause::PauseWriter,
    supervisor::{
        AuthoritySource, EngineLaunch, SupervisorEvent, SupervisorOutcome, SupervisorPolicy,
        supervise,
    },
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::timeout;
use std::{collections::VecDeque, os::unix::process::ExitStatusExt};
use std::{future::Future, pin::Pin, process::Command, rc::Rc};

enum Step {
    Live,
    Narrow,
    Unavailable,
    Cancel,
    Revoked,
    Stall,
}

struct Source {
    expected: AuthorityIdentity,
    clock: Rc<dyn Clock>,
    steps: VecDeque<Step>,
    events: Vec<SupervisorEvent>,
}

impl AuthoritySource for Source {
    fn observe(
        &mut self,
    ) -> Pin<Box<dyn Future<Output = Result<AuthorityObservation, AuthorityError>> + '_>> {
        let step = self.steps.pop_front().unwrap_or(Step::Cancel);
        Box::pin(async move {
            match step {
                Step::Unavailable => Err(AuthorityError::Unavailable),
                Step::Revoked => Err(AuthorityError::Revoked),
                Step::Stall => std::future::pending().await,
                Step::Live | Step::Narrow | Step::Cancel => Ok(AuthorityObservation {
                    identity: self.expected.clone(),
                    valid_until_ns: self.clock.now_ns()
                        + if matches!(step, Step::Narrow) {
                            1
                        } else {
                            100_000_000
                        },
                    cancel: matches!(step, Step::Cancel),
                    deleting: false,
                }),
            }
        })
    }

    fn prepare_resume(
        &mut self,
        _interval: PauseInterval,
    ) -> Pin<Box<dyn Future<Output = Result<(), AuthorityError>> + '_>> {
        Box::pin(async { Ok(()) })
    }

    fn record(&mut self, event: SupervisorEvent) {
        self.events.push(event);
    }
}

fn source(steps: Vec<Step>) -> Source {
    Source {
        expected: AuthorityIdentity {
            eval_uid: "fixture-eval".into(),
            spec_sha256: "a".repeat(64),
            slot_sha256: "b".repeat(64),
            writer_epoch: 1,
            pod_uid: "fixture-controller".into(),
            resume_epoch: 0,
        },
        clock: RealClock::new(),
        steps: steps.into(),
        events: Vec::new(),
    }
}

async fn run(source: &mut Source) -> SupervisorOutcome {
    let pauses = PauseWriter::new().unwrap();
    let mut command = Command::new("/bin/sleep");
    command.arg("60");
    let clock = source.clock.clone();
    let expected = source.expected.clone();
    timeout(
        &clock,
        5_000_000_000,
        supervise(
            EngineLaunch { command, pauses },
            expected,
            source,
            clock.clone(),
            SupervisorPolicy {
                observation_ns: 10_000_000,
                poll_ns: 1_000_000,
                drain_ns: 1_000_000_000,
                reap_ns: 1_000_000_000,
            },
        ),
    )
    .await
    .unwrap()
    .unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn confirmed_renewal_resumes_and_cancels_the_exact_paused_engine() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::confirmed_renewal_resumes_and_cancels_the_exact_paused_engine"
        ),
        &[],
    ) {
        return;
    }
    let mut source = source(vec![
        Step::Live,
        Step::Unavailable,
        Step::Live,
        Step::Cancel,
    ]);
    let outcome = run(&mut source).await;
    assert!(
        matches!(outcome, SupervisorOutcome::EngineExited(exit) if exit.signal() == Some(libc::SIGTERM))
    );
    assert!(
        source
            .events
            .iter()
            .any(|event| matches!(event, SupervisorEvent::PauseRequested(_)))
    );
    assert!(
        source
            .events
            .iter()
            .any(|event| matches!(event, SupervisorEvent::Stopped(_)))
    );
    assert!(
        source
            .events
            .iter()
            .any(|event| matches!(event, SupervisorEvent::Resumed { .. }))
    );
    assert!(
        source
            .events
            .iter()
            .any(|event| matches!(event, SupervisorEvent::CancelDelivered(_)))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn stalled_observation_pauses_then_revocation_kills_without_resume() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::stalled_observation_pauses_then_revocation_kills_without_resume"
        ),
        &[],
    ) {
        return;
    }
    let mut source = source(vec![Step::Live, Step::Stall, Step::Revoked]);
    let outcome = run(&mut source).await;
    assert!(
        matches!(outcome, SupervisorOutcome::Revoked(Some(exit)) if exit.signal() == Some(libc::SIGKILL))
    );
    assert!(
        source
            .events
            .iter()
            .any(|event| matches!(event, SupervisorEvent::PauseRequested(_)))
    );
    assert!(
        !source
            .events
            .iter()
            .any(|event| matches!(event, SupervisorEvent::Resumed { .. }))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_before_authorized_start_creates_no_engine() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::cancellation_before_authorized_start_creates_no_engine"
        ),
        &[],
    ) {
        return;
    }
    let mut source = source(vec![Step::Narrow, Step::Cancel]);
    assert!(matches!(
        run(&mut source).await,
        SupervisorOutcome::NoExecution
    ));
    assert!(source.events.is_empty());
}
