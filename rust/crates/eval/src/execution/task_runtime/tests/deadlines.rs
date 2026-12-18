// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise distinct clock domains through the retained command protocol driver.

use std::sync::{
    Arc,
    atomic::{AtomicI64, Ordering},
};

use aiperf_core::clock::ClockDeadline;
use aiperf_core::clock::budget::BudgetClock;
use aiperf_core::clock::budget::BudgetPauseSource;

use super::*;

struct Pauses(AtomicI64);

impl BudgetPauseSource for Pauses {
    fn excluded_ns(&self) -> i64 {
        self.0.load(Ordering::Acquire)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn native_allowance_survives_confirmed_suspension() {
    check_command_domains(CommandPurpose::Agent, false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn authored_remote_lifetime_is_not_extended_by_native_suspension() {
    check_command_domains(CommandPurpose::Agent, true).await;
}

#[tokio::test(flavor = "current_thread")]
async fn verifier_allowance_survives_confirmed_suspension() {
    check_command_domains(CommandPurpose::Verifier, false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn verifier_authored_lifetime_stays_real() {
    check_command_domains(CommandPurpose::Verifier, true).await;
}

#[tokio::test(flavor = "current_thread")]
async fn verifier_start_cannot_replace_an_agent_allowance() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["held".into()])
                .unwrap();
            assert!(matches!(
                opened
                    .task
                    .start_verifier(
                        command,
                        ClockDeadline::start(clock.clone(), 100),
                        &deadline(&clock),
                    )
                    .await,
                Err(TaskRuntimeError::Phase)
            ));
            assert!(fake.commands().is_empty());
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

async fn check_command_domains(purpose: CommandPurpose, has_authored_lifetime: bool) {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                is_held: true,
                ..Default::default()
            });
            let real = Rc::new(SimClock::new());
            let pauses = Arc::new(Pauses(AtomicI64::new(0)));
            let allowance = BudgetClock::new(real.clone(), pauses.clone());
            let role = if purpose == CommandPurpose::Verifier {
                TaskRole::Verifier
            } else {
                TaskRole::Agent
            };
            let (opened, reaper, clock) = open_spec_role(&fake, &spec(), real.clone(), role).await;
            let allowance = ClockDeadline::start(allowance, 50);
            let mut command = opened.task.command(purpose, vec!["held".into()]).unwrap();
            command.lifetime = has_authored_lifetime.then_some(Duration::from_nanos(50));
            let admission = deadline(&clock);
            let mut session = if purpose == CommandPurpose::Verifier {
                opened
                    .task
                    .start_verifier(command, allowance, &admission)
                    .await
                    .unwrap()
            } else {
                opened.task.activate_agent(Some(allowance.clone())).unwrap();
                let retained = opened.task.agent_allowance().unwrap().unwrap();
                assert_eq!(retained.started_ns(), allowance.started_ns());
                assert_eq!(retained.timeout_ns(), allowance.timeout_ns());
                assert!(Rc::ptr_eq(retained.clock(), allowance.clock()));
                opened.task.start(command, &admission).await.unwrap()
            };
            // No engine consumer runs between the real jump and trusted publication.
            real.advance_to(105);
            pauses.0.store(100, Ordering::Release);
            for _ in 0..32 {
                tokio::task::yield_now().await;
            }
            let observed = session.observe(Duration::ZERO).await.unwrap();
            if has_authored_lifetime {
                assert!(matches!(
                    observed.state,
                    CommandState::Settled {
                        cause: SettlementCause::Deadline,
                        ..
                    }
                ));
            } else {
                assert_eq!(observed.state, CommandState::Running);
                assert_eq!(fake.stops(), 0);
                real.advance_to(150);
                for _ in 0..32 {
                    tokio::task::yield_now().await;
                }
                assert!(matches!(
                    session.observe(Duration::ZERO).await.unwrap().state,
                    CommandState::Settled {
                        cause: SettlementCause::Deadline,
                        ..
                    }
                ));
            }
            assert_eq!(fake.stops(), 1);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

/// A start that fails after registration marks the record IT registered.
///
/// Registration happens synchronously as the start future is created, before it
/// awaits admission, so a concurrent call can register after it. Marking "the
/// newest agent record" would then take a sibling's result instead: the
/// sibling returns `Running`, finishes before the next poll, and is excluded
/// from both the live and the undelivered view, so its terminal result would
/// disappear without ever being counted as a drop.
#[tokio::test(flavor = "current_thread")]
async fn a_failed_start_marks_its_own_record_and_not_a_later_registration() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                stdout: b"a".to_vec(),
                ..Default::default()
            });
            fake.push_command(FakeCommand {
                stdout: b"b".to_vec(),
                ..Default::default()
            });
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let (opened, reaper, _) = open_spec_clock(&fake, &spec(), clock.clone()).await;
            opened.task.activate_agent(None).unwrap();

            let first = opened
                .task
                .command(CommandPurpose::Agent, vec!["a".into()])
                .unwrap();
            let second = opened
                .task
                .command(CommandPurpose::Agent, vec!["b".into()])
                .unwrap();
            // Both register as their futures are created; the second is newer.
            let first_admission = Deadline::from_timeout(clock.clone(), Duration::from_nanos(100));
            let second_admission = Deadline::from_timeout(clock.clone(), Duration::from_secs(60));
            let mut first_start = opened.task.start(first, &first_admission);
            let mut second_start = opened.task.start(second, &second_admission);
            // The first call's admission window closes before it awaits, so its
            // start fails with its record already registered.
            sim.advance_to(100);
            assert_eq!(
                first_start.as_mut().await.err(),
                Some(TaskRuntimeError::Deadline)
            );

            let mut session = second_start.as_mut().await.unwrap();
            let second_id = session.command_id().to_owned();
            let _ = session.observe(Duration::from_secs(1)).await;

            assert_eq!(
                opened.task.live_command_count(),
                0,
                "both drivers settled, so the assertion below is not vacuous"
            );
            let owed: Vec<String> = opened
                .task
                .undelivered_sessions()
                .iter()
                .map(|session| session.command_id().to_owned())
                .collect();
            assert_eq!(
                owed,
                vec![second_id],
                "only the failed call's own record was marked; the later registration is still owed"
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}
