// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Real-loopback session retirement cancellation proofs.

#[path = "../support/session_close.rs"]
mod session_close;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::{client::pool::ConnectionManager, config::ClientConfig};
use aiperf_engine::request::turn_execution::integration_support::SessionRetirementProbe;
use session_close::*;
use std::{rc::Rc, sync::Arc};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use url::Url;

async fn parked_server() -> (Url, tokio::task::JoinHandle<()>, Arc<Notify>, Arc<Notify>) {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let server_entered = entered.clone();
    let server_release = release.clone();
    let server = tokio::task::spawn_local(async move {
        let app = axum::Router::new().fallback(move || {
            let entered = server_entered.clone();
            let release = server_release.clone();
            async move {
                entered.notify_one();
                release.notified().await;
                axum::Json(serde_json::json!({"choices":[]}))
            }
        });
        axum::serve(listener, app).await.unwrap();
    });
    (url, server, entered, release)
}

#[tokio::test]
async fn grace_abort_of_planned_final_turn_closes_transport_on_last_side() {
    use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
    tokio::task::LocalSet::new()
        .run_until(async {
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                let (url, server, entered, release) = parked_server().await;
                let (other, other_server) = self::server().await;
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let pool = Rc::new(ObservedPool::default());
                let probe = composition(
                    clock.clone(),
                    pool.clone(),
                    ConnectionReuseStrategy::StickyUserSessions,
                    url.as_str(),
                );

                let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                    clock.clone(),
                    0,
                    probe.dispatcher(),
                    aiperf_workloads::timing::StopConfig::default(),
                    false,
                    aiperf_workloads::timing::cancellation::Phase::Profiling,
                );
                let guard = runtime
                    .open_session(std::num::NonZeroU32::new(1).unwrap())
                    .unwrap();
                let id = guard.id().to_string();
                let state = SessionRetirementProbe::new(&guard);
                probe.seed_responses_continuation(&id, "response-1");
                let session_runtime = runtime.clone();
                runtime.scheduler().execute_async(Box::pin(async move {
                    session_runtime
                        .issue_turn_and_wait(
                            &guard,
                            authored_chat_turn(),
                            &CancellationToken::new(),
                            Box::new(|_| {}),
                        )
                        .await
                        .unwrap();
                    guard
                        .close(aiperf_workloads::timing::phase::SessionEnd::Finished)
                        .await
                        .unwrap();
                }));
                entered.notified().await;
                assert_eq!(state.issued(), state.planned());
                assert!(pool.released.borrow().is_empty());
                runtime.scheduler().cancel_all();
                runtime.scheduler().wait_idle().await;
                assert!(state.is_retired());
                assert_eq!(
                    state.end(),
                    Some(aiperf_workloads::timing::phase::SessionEnd::Aborted)
                );
                assert_eq!(&*pool.released.borrow(), std::slice::from_ref(&id));
                assert!(!probe.has_responses_continuation(&id));
                assert_eq!(runtime.session_retire_errors(), 0);
                drop(
                    pool.acquire(
                        &other,
                        &ClientConfig::default(),
                        clock,
                        ConnectionReuseStrategy::StickyUserSessions,
                        Some(&id),
                        &mut TraceData::default(),
                    )
                    .await
                    .unwrap(),
                );
                println!(
                    "FINAL_ABORT_REGRESSION issued=1 planned=1 binding_removed_on_last_side=true"
                );
                release.notify_waiters();
                finish_session(&probe, &runtime).await.unwrap();
                server.abort();
                other_server.abort();
                let _ = server.await;
                let _ = other_server.await;
            })
            .await
            .expect("grace-abort proof must settle");
        })
        .await;
}

#[tokio::test]
async fn cancelled_planned_final_turn_retains_binding_until_explicit_close() {
    tokio::task::LocalSet::new().run_until(async {
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            let (url, server, entered, release) = parked_server().await;
            let (other, other_server) = self::server().await;
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let pool = Rc::new(ObservedPool::default());
            let probe = composition(clock.clone(), pool.clone(), ConnectionReuseStrategy::StickyUserSessions, url.as_str());

            let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(clock.clone(), 0, probe.dispatcher(), aiperf_workloads::timing::StopConfig::default(), false, aiperf_workloads::timing::cancellation::Phase::Profiling);
            let guard = runtime.open_session(std::num::NonZeroU32::new(1).unwrap()).unwrap();
            let session_id = guard.id().to_string();
            let cancellation = CancellationToken::new();
            let turn = authored_chat_turn();
            let (settled, ()) = tokio::join!(
                runtime.issue_turn_and_wait(&guard, turn, &cancellation, Box::new(|_| {})),
                async { entered.notified().await; cancellation.cancel(); }
            );
            assert_eq!(settled.unwrap().1.terminal, aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled);
            assert_eq!(guard.issued(), guard.planned().get());
            assert!(pool.released.borrow().is_empty());
            // Dropping the final HTTP future leaves its sticky origin binding;
            // the guard's retirement, not the ordinary final-turn arm, owns it.
            let binding_error = match pool.acquire(&other, &ClientConfig::default(), clock.clone(), ConnectionReuseStrategy::StickyUserSessions, Some(&session_id), &mut TraceData::default()).await {
                Ok(_) => panic!("a cancelled final dispatch still owns its sticky binding before close"),
                Err(error) => error,
            };
            assert!(binding_error.message.contains("is bound to"));
            guard.close(aiperf_workloads::timing::phase::SessionEnd::Cancelled).await.unwrap();
            assert_eq!(&*pool.released.borrow(), std::slice::from_ref(&session_id));
            println!("FINAL_CANCEL_REGRESSION issued=1 planned=1 binding_removed_after_guard_close=true");
            drop(pool.acquire(&other, &ClientConfig::default(), clock, ConnectionReuseStrategy::StickyUserSessions, Some(&session_id), &mut TraceData::default()).await.unwrap());
            release.notify_waiters();
            finish_session(&probe, &runtime).await.unwrap();
            server.abort(); other_server.abort();
            let _ = server.await; let _ = other_server.await;
        }).await.expect("cancelled final-turn cleanup must settle");
    }).await;
}
