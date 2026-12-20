// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Terminal hints and cancellation cannot bypass authoritative phaser history.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn remote(
    server: Phaser,
    page_size: usize,
) -> (
    PhaserSubscription,
    tokio::sync::mpsc::UnboundedSender<BroadcastEvent<PhaseEvent>>,
) {
    let (tx, live) = tokio::sync::mpsc::unbounded_channel();
    let mut subscription = PhaserSubscription::from_subscription(Subscription {
        replay: Vec::new(),
        live,
    });
    subscription.install_recovery(PhaserRecovery {
        pull: Box::new(move |after, _budget| {
            let events = server.snapshot_events_after(after, page_size);
            Box::pin(async move { Ok(events) })
        }),
        tick: Duration::from_millis(10),
        max_consecutive_pull_failures: 2,
    });
    (subscription, tx)
}

#[tokio::test(start_paused = true)]
async fn terminal_hint_recovers_every_page_before_done_and_clean_close() {
    let server = Phaser::new();
    server.advance(PhaseTransition::Started);
    server.advance(PhaseTransition::PhaseAdvance("profiling".into()));
    server.finalize();
    let (mut subscription, tx) = remote(server, 1);
    // The live terminal overtakes every item, including Done.
    tx.send(BroadcastEvent::Finalized).unwrap();
    for generation in 1..=3 {
        let event = subscription.next().await.unwrap();
        assert_eq!(event.generation, generation);
        if generation == 3 {
            assert_eq!(event.transition, PhaseTransition::Done);
        }
    }
    assert!(subscription.next().await.is_none());
    assert!(!subscription.is_broken());
}

#[tokio::test(start_paused = true)]
async fn explicit_next_recovers_a_completely_lost_terminal_push() {
    let server = Phaser::new();
    server.finalize();
    let (mut subscription, _tx) = remote(server, 1);
    assert_eq!(
        subscription.next().await.unwrap().transition,
        PhaseTransition::Done
    );
    assert!(subscription.next().await.is_none());
    assert!(!subscription.is_broken());
}

#[tokio::test(start_paused = true)]
async fn a_terminal_hint_cannot_cleanly_close_when_recovery_fails() {
    let (mut subscription, tx) = remote(Phaser::new(), 1);
    subscription.recovery.as_mut().unwrap().pull =
        Box::new(|_, _| Box::pin(async { Err(anyhow::anyhow!("unreachable controller")) }));
    tx.send(BroadcastEvent::Finalized).unwrap();
    assert!(subscription.next().await.is_none());
    assert!(subscription.is_broken());
}

/// A DELIVERED (attested) terminal hint is verified with single-trial pulls:
/// every pull — the inline one and each waiter tick's — runs under
/// [`RecoveryPullBudget::TerminalVerification`], and an unreachable controller
/// breaks the wait only at the consecutive-failure budget.
#[tokio::test(start_paused = true)]
async fn attested_terminal_hint_verifies_with_single_trial_pulls_until_budget() {
    let (mut subscription, tx) = remote(Phaser::new(), 1);
    let budgets = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = budgets.clone();
    subscription.recovery.as_mut().unwrap().pull = Box::new(move |_, budget| {
        recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(budget);
        Box::pin(async { Err(anyhow::anyhow!("refused at the fenced registry")) })
    });
    tx.send(BroadcastEvent::Finalized).unwrap();
    assert!(subscription.next().await.is_none());
    assert!(subscription.is_broken());
    // max_consecutive_pull_failures = 2: the inline trial plus one tick trial.
    let budgets = budgets
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        budgets.len(),
        2,
        "each trial is one bounded pull: {budgets:?}"
    );
    assert!(
        budgets
            .iter()
            .all(|budget| *budget == RecoveryPullBudget::TerminalVerification),
        "an attested hint never spends the full budget: {budgets:?}"
    );
}

/// A terminal hint the authoritative snapshot does not confirm (empty suffix:
/// the producer never sealed) fails closed instead of sealing on the hint.
#[tokio::test(start_paused = true)]
async fn attested_terminal_hint_without_authoritative_seal_fails_closed() {
    // The producer is never finalized, so the authoritative suffix is empty.
    let (mut subscription, tx) = remote(Phaser::new(), 1);
    tx.send(BroadcastEvent::Finalized).unwrap();
    assert!(subscription.next().await.is_none());
    assert!(
        subscription.is_broken(),
        "an unverifiable terminal hint is terminal-unhealthy, never a seal"
    );
}

/// An unanswered attested-hint verification is re-driven by the waiter tick:
/// a pull that fails once and then answers lets the waiter observe the sealed
/// suffix cleanly instead of breaking on a single transient error.
#[tokio::test(start_paused = true)]
async fn attested_terminal_hint_verification_is_redriven_by_the_tick() {
    let server = Phaser::new();
    server.advance(PhaseTransition::Started); // generation 1
    server.finalize(); // generation 2 = Done, sealed
    let (mut subscription, tx) = remote(server.clone(), 10);
    let attempts = Arc::new(AtomicUsize::new(0));
    let count = attempts.clone();
    subscription.recovery.as_mut().unwrap().pull = Box::new(move |after, budget| {
        assert_eq!(
            budget,
            RecoveryPullBudget::TerminalVerification,
            "an attested hint never spends the full budget"
        );
        let attempt = count.fetch_add(1, Ordering::SeqCst);
        let events = server.snapshot_events_after(after, 4096);
        Box::pin(async move {
            if attempt == 0 {
                Err(anyhow::anyhow!("transient error"))
            } else {
                Ok(events)
            }
        })
    });
    tx.send(BroadcastEvent::Finalized).unwrap();
    subscription
        .await_started()
        .await
        .expect("the sealed suffix is observed after one tick re-drive");
    assert_eq!(
        subscription.next().await.map(|event| event.transition),
        Some(PhaseTransition::Done)
    );
    assert!(subscription.next().await.is_none());
    assert!(!subscription.is_broken());
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
}

/// A terminal hint SYNTHESIZED from a closed live channel is unattested: it
/// keeps the full retry budget, never the single-trial fast path.
#[tokio::test(start_paused = true)]
async fn synthesized_terminal_hint_keeps_the_full_budget() {
    let (mut subscription, tx) = remote(Phaser::new(), 1);
    let budgets = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = budgets.clone();
    subscription.recovery.as_mut().unwrap().pull = Box::new(move |_, budget| {
        recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(budget);
        Box::pin(async { Err(anyhow::anyhow!("unreachable controller")) })
    });
    drop(tx); // closing the channel synthesizes an unattested terminal hint
    assert!(subscription.next().await.is_none());
    assert!(subscription.is_broken());
    assert_eq!(
        *budgets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        vec![RecoveryPullBudget::Full],
        "silence is not attestation: one full-budget pull, then break"
    );
}

/// Gap recovery and waiter-tick recovery keep the full retry budget — no
/// terminal hint is pending, so nothing fast-tracks them.
#[tokio::test(start_paused = true)]
async fn gap_and_tick_recovery_keep_the_full_budget() {
    let server = Phaser::new();
    server.advance(PhaseTransition::Started); // 1
    server.advance(PhaseTransition::PhaseAdvance("warmup".into())); // 2
    let (mut subscription, tx) = remote(server.clone(), 10);
    let budgets = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = budgets.clone();
    subscription.recovery.as_mut().unwrap().pull = Box::new(move |after, budget| {
        recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(budget);
        let events = server.snapshot_events_after(after, 4096);
        Box::pin(async move { Ok(events) })
    });
    // The generation-1 push was lost; generation 2 arrives with a gap.
    tx.send(BroadcastEvent::Item(PhaseEvent {
        generation: 2,
        transition: PhaseTransition::PhaseAdvance("warmup".into()),
    }))
    .unwrap();
    assert_eq!(subscription.next().await.unwrap().generation, 1);
    assert_eq!(subscription.next().await.unwrap().generation, 2);
    let budgets = budgets
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(!budgets.is_empty(), "the gap triggered a pull");
    assert!(
        budgets
            .iter()
            .all(|budget| *budget == RecoveryPullBudget::Full),
        "gap recovery keeps the full budget: {budgets:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn cancelled_gap_pull_cannot_skip_start_or_named_phase() {
    let server = Phaser::new();
    server.advance(PhaseTransition::ShardsAvailable(1));
    server.advance(PhaseTransition::Started);
    server.advance(PhaseTransition::PhaseAdvance("profiling".into()));
    let (mut subscription, tx) = remote(server.clone(), 10);
    subscription.sub.replay = server.snapshot_events_after(0, 1);
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    subscription.recovery.as_mut().unwrap().pull = Box::new(move |after, _budget| {
        let attempt = count.fetch_add(1, Ordering::SeqCst);
        let events = server.snapshot_events_after(after, 10);
        Box::pin(async move {
            if attempt == 0 {
                std::future::pending::<()>().await;
            }
            Ok(events)
        })
    });
    tx.send(BroadcastEvent::Item(PhaseEvent {
        generation: 3,
        transition: PhaseTransition::PhaseAdvance("profiling".into()),
    }))
    .unwrap();
    assert_eq!(subscription.next().await.unwrap().generation, 1);
    subscription.await_started().await.unwrap();
    assert_eq!(subscription.seen_generation(), 2);
    assert_eq!(
        subscription.await_phase_advance("profiling").await.unwrap(),
        3
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[tokio::test(start_paused = true)]
async fn passive_host_stream_does_not_poll_without_an_application_waiter() {
    let server = Phaser::new();
    server.advance(PhaseTransition::Started);
    let (mut subscription, _tx) = remote(server.clone(), 10);
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    subscription.recovery.as_mut().unwrap().pull = Box::new(move |after, _budget| {
        count.fetch_add(1, Ordering::SeqCst);
        let events = server.snapshot_events_after(after, 10);
        Box::pin(async move { Ok(events) })
    });
    assert!(
        crate::distributed::testing::paused_timeout(
            Duration::from_secs(1),
            subscription.next_push()
        )
        .await
        .is_err()
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    subscription.await_started().await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
