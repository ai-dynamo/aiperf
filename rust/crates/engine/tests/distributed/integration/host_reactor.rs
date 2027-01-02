// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dedicated host-reactor OS-thread integration proof.

use aiperf_engine::distributed::host_reactor_probe::{
    HOST_ACTIVE_TASKS, HOST_QUEUE_CAPACITY, ReactorHost,
};
use anyhow::Context;
use std::{rc::Rc, sync::Arc};
use tokio::sync::{oneshot, watch};

#[tokio::test]
async fn queued_host_operation_reports_the_sanitized_initializer_failure() {
    let (release, ready) = oneshot::channel();
    let host = ReactorHost::<()>::start(move || async move {
        ready.await.context("initializer gate")?;
        anyhow::bail!(
            "controller DNS unavailable: tcp://user-canary:password-canary@controller:9500/?token=query-canary"
        );
    })
    .expect("start host");
    let operation = host.run(|_| Box::pin(async { 7 }));
    tokio::pin!(operation);
    assert!(futures::poll!(&mut operation).is_pending());
    assert_eq!(host.queued_capacity(), HOST_QUEUE_CAPACITY - 1);
    release.send(()).expect("release initializer");
    let error = tokio::time::timeout(std::time::Duration::from_secs(2), operation)
        .await
        .expect("initializer failure reaches the queued caller")
        .expect_err("initializer failed");
    for diagnostic in [
        error.to_string(),
        format!("{error:#}"),
        format!("{error:?}"),
    ] {
        assert!(diagnostic.contains("controller DNS unavailable"));
        for canary in ["user-canary", "password-canary", "query-canary"] {
            assert!(!diagnostic.contains(canary));
        }
    }
    let later = host
        .blocking(|_| Box::pin(async { 7 }))
        .expect_err("later blocking submission must retain the failure");
    assert!(later.to_string().contains("controller DNS unavailable"));
    host.stop();
}

#[tokio::test]
async fn queued_host_operation_waits_for_successful_initialization() {
    let (release, ready) = oneshot::channel();
    let host = ReactorHost::start(move || async move {
        ready.await.context("initializer gate")?;
        Ok(41)
    })
    .expect("start host");
    let operation = host.run(|session| Box::pin(async move { *session + 1 }));
    tokio::pin!(operation);
    assert!(futures::poll!(&mut operation).is_pending());
    assert_eq!(host.queued_capacity(), HOST_QUEUE_CAPACITY - 1);
    release.send(()).expect("release initializer");
    let answer = tokio::time::timeout(std::time::Duration::from_secs(2), operation)
        .await
        .expect("initializer releases the queued caller")
        .expect("queued operation succeeds");
    assert_eq!(answer, 42);
    host.stop();
}

#[test]
fn host_tasks_survive_caller_runtime_drop() {
    let host = ReactorHost::start(|| async { Ok(()) }).expect("host");
    let caller = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (release, released) = oneshot::channel();
    let (finished, completion) = std::sync::mpsc::sync_channel(1);
    caller
        .block_on(host.run(move |_| {
            Box::pin(async move {
                tokio::task::spawn_local(async move {
                    released.await.expect("release host task after caller drop");
                    finished.send(()).unwrap();
                });
            })
        }))
        .expect("task installed");
    drop(caller);
    release.send(()).unwrap();
    completion
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("host task survives caller");
    host.stop();
}

#[test]
fn concurrent_callers_share_one_initialized_session() {
    let initialized = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = initialized.clone();
    let host = ReactorHost::start(move || async move {
        counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Rc::new(()))
    })
    .expect("host");
    std::thread::scope(|scope| {
        let mut callers = Vec::new();
        for _ in 0..8 {
            let host = &host;
            callers.push(scope.spawn(move || {
                host.blocking(|session| Box::pin(async move { Rc::as_ptr(&session) as usize }))
                    .unwrap()
            }));
        }
        let identities: Vec<_> = callers
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect();
        assert!(identities.iter().all(|identity| *identity == identities[0]));
    });
    assert_eq!(initialized.load(std::sync::atomic::Ordering::SeqCst), 1);
    host.stop();
}

#[test]
fn active_host_tasks_are_bounded_under_a_submission_flood() {
    const SUBMISSIONS: usize = 4 * HOST_ACTIVE_TASKS;
    let host = std::sync::Arc::new(ReactorHost::start(|| async { Ok(()) }).expect("host"));
    let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (gate, _) = watch::channel(false);
    let (entered, mut entries) = tokio::sync::mpsc::unbounded_channel();
    let caller = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    caller.block_on(async {
        let mut operations = Vec::new();
        for _ in 0..SUBMISSIONS {
            let host = host.clone();
            let active = active.clone();
            let peak = peak.clone();
            let entered = entered.clone();
            let mut released = gate.subscribe();
            operations.push(tokio::spawn(async move {
                host.run(move |_| {
                    Box::pin(async move {
                        let running = active.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                        peak.fetch_max(running, std::sync::atomic::Ordering::SeqCst);
                        entered.send(()).expect("report active operation");
                        while !*released.borrow_and_update() {
                            released.changed().await.expect("release gate open");
                        }
                        active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    })
                })
                .await
            }));
        }
        // Every permit is held by a parked operation while the rest of the
        // flood waits in the bounded queue.
        // A live watchdog bounds the OS-thread handshake, not a pacing claim.
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            for _ in 0..HOST_ACTIVE_TASKS {
                entries.recv().await.expect("active operation report");
            }
        })
        .await
        .expect("host operations saturated at the active-task cap");
        assert_eq!(
            peak.load(std::sync::atomic::Ordering::SeqCst),
            HOST_ACTIVE_TASKS,
            "active host operations must saturate at the cap, not the flood size"
        );
        gate.send(true).expect("release parked operations");
        for operation in operations {
            operation
                .await
                .expect("operation task")
                .expect("operation completed");
        }
    });
    assert_eq!(active.load(std::sync::atomic::Ordering::SeqCst), 0);
    // Inspect the peak after every submission has completed: no late start can
    // evade the cap assertion just because the saturation handshake won a race.
    assert_eq!(
        peak.load(std::sync::atomic::Ordering::SeqCst),
        HOST_ACTIVE_TASKS
    );
    host.stop();
}

#[test]
fn parked_phase_waiters_cannot_starve_other_host_jobs() {
    // The product envelope of parked long-lived operations (START/phase waits,
    // the OTLP report-commit wait) is single digits; they hold permits while
    // dataset/control/finalize-shaped quick jobs must still make progress.
    const PARKED: usize = 3;
    let host = std::sync::Arc::new(ReactorHost::start(|| async { Ok(()) }).expect("host"));
    let (gate, _) = watch::channel(false);
    let (parked, mut parked_reports) = tokio::sync::mpsc::channel(PARKED);
    let caller = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    caller.block_on(async {
        let mut waiters = Vec::new();
        for _ in 0..PARKED {
            let host = host.clone();
            let mut released = gate.subscribe();
            let parked = parked.clone();
            waiters.push(tokio::spawn(async move {
                host.run(move |_| {
                    Box::pin(async move {
                        parked.send(()).await.expect("report parked");
                        while !*released.borrow_and_update() {
                            released.changed().await.expect("release gate open");
                        }
                    })
                })
                .await
            }));
        }
        // Every parked waiter is running (holding a permit) before any quick job.
        for _ in 0..PARKED {
            tokio::time::timeout(std::time::Duration::from_secs(2), parked_reports.recv())
                .await
                .expect("waiter parked promptly")
                .expect("park report");
        }
        // Quick jobs (dataset/control/finalize-shaped) complete while the
        // waiters stay parked — the cap leaves headroom, so parked waits queue
        // nothing behind them.
        let mut quick = Vec::new();
        for job in 0..8usize {
            let host = host.clone();
            quick.push(tokio::spawn(async move {
                host.run(move |_| Box::pin(async move { job })).await
            }));
        }
        for (index, handle) in quick.into_iter().enumerate() {
            let value = tokio::time::timeout(std::time::Duration::from_secs(2), handle)
                .await
                .expect("quick job starved by parked waiters")
                .expect("quick task")
                .expect("quick job");
            assert_eq!(value, index);
        }
        for waiter in &waiters {
            assert!(!waiter.is_finished(), "waiter must still be parked");
        }
        gate.send(true).expect("release waiters");
        for waiter in waiters {
            tokio::time::timeout(std::time::Duration::from_secs(2), waiter)
                .await
                .expect("waiter join")
                .expect("waiter task")
                .expect("waiter completed");
        }
    });
    host.stop();
}
