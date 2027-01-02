// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native flat streaming socket cancellation and session-affinity boundaries.

use crate::request_integration::session_capture;

use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::client::pool::ConnectionManager;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_engine::request::streaming_session_lifecycle::StreamingSessionLifecycle;
use url::Url;
use {
    aiperf_engine::request::capture_probes::ColocatedSessionProbe,
    aiperf_engine::request::turn_execution::integration_support::StreamingSessionRunGuardProbe as StreamingSessionRunGuard,
    aiperf_engine::request::turn_execution::integration_support::streaming_session_identity_for_probe,
};
use {
    aiperf_engine::transports::http::sink::TransportSink,
    aiperf_engine::transports::http::sink::TransportSinkConfig,
};

use crate::request_integration::flat_streaming_session_fixtures::{
    Actions, HttpTerminalDiagnostic, ObservedPool, UnusedMaterializer, bindings, budget,
    chat_table, composition, finish_session_reports, server, settle,
};

#[tokio::test]
async fn flat_streaming_cancellation_and_outer_drop_join_before_session_release() {
    use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
    use futures::FutureExt;
    tokio::task::LocalSet::new()
        .run_until(async {
            for outer_drop in [false, true] {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let first =
                    Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
                let started = Arc::new(tokio::sync::Notify::new());
                let entered = started.clone();
                let app = axum::Router::new().fallback(move || {
                    let entered = entered.clone();
                    async move {
                        entered.notify_one();
                        std::future::pending::<axum::Json<serde_json::Value>>().await
                    }
                });
                let serving =
                    tokio::task::spawn_local(
                        async move { axum::serve(listener, app).await.unwrap() },
                    );
                let (second, second_server) = server().await;
                let clock: Rc<dyn Clock> = RealClock::new();
                let pool = Rc::new(ObservedPool::default());
                let (dispatcher, executor) = composition(
                    clock.clone(),
                    pool.clone(),
                    ConnectionReuseStrategy::StickyUserSessions,
                    first.as_str(),
                );
                let reports = dispatcher;
                let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                    clock.clone(),
                    clock.now_ns(),
                    reports.dispatcher(),
                    aiperf_workloads::timing::StopConfig::default(),
                    false,
                    aiperf_workloads::timing::cancellation::Phase::Profiling,
                );
                let state_budget = budget(1);
                let owner = StreamingSessionLifecycle::new(executor.clone(), state_budget.clone());
                let mut cleanup = StreamingSessionRunGuard::new(owner.clone(), runtime.scheduler());
                let actions = Actions::new();
                let (mut requests, mut terminals) =
                    bindings(runtime.clone(), owner.clone(), &actions);
                let submitted = requests
                    .submitter
                    .submit(actions.action(10, 1, None, false))
                    .await
                    .unwrap();
                tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
                    .await
                    .unwrap();
                let a = streaming_session_identity_for_probe(&[10; 32]);
                assert!(
                    pool.acquire(
                        &second,
                        &ClientConfig::default(),
                        clock.clone(),
                        ConnectionReuseStrategy::StickyUserSessions,
                        Some(&a),
                        &mut TraceData::default()
                    )
                    .await
                    .is_err()
                );
                if outer_drop {
                    drop(cleanup);
                    // cancel_all wakes the task; it does not synchronously invent a
                    // terminal or release a still-running network future.
                    assert_eq!(owner.retained_sessions(), 1);
                    tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        runtime.scheduler().wait_idle(),
                    )
                    .await
                    .unwrap();
                } else {
                    let mut close = Box::pin(terminals.submitter.submit(actions.action(
                        10,
                        2,
                        Some(1),
                        true,
                    )));
                    assert!(close.as_mut().now_or_never().is_none());
                    assert_eq!(owner.retained_sessions(), 1);
                    submitted.control.cancel();
                    tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        runtime.scheduler().wait_idle(),
                    )
                    .await
                    .unwrap();
                    tokio::time::timeout(std::time::Duration::from_secs(5), close)
                        .await
                        .unwrap()
                        .unwrap();
                    cleanup.finish(false).await;
                }
                assert_eq!(runtime.scheduler().task_count(), 0);
                let drained = requests.driver.drain().await.unwrap();
                assert_eq!(drained.submitted, 1);
                assert_eq!(drained.terminal, 1);
                assert_eq!(owner.retained_sessions(), 0);
                assert_eq!(state_budget.snapshot().used_items, 0);
                assert_eq!(state_budget.snapshot().used_bytes, 0);
                assert!(
                    pool.acquire(
                        &second,
                        &ClientConfig::default(),
                        clock,
                        ConnectionReuseStrategy::StickyUserSessions,
                        Some(&a),
                        &mut TraceData::default()
                    )
                    .await
                    .is_ok()
                );
                finish_session_reports(&runtime, &reports, executor.as_ref()).await;
                serving.abort();
                second_server.abort();
                let _ = serving.await;
                let _ = second_server.await;
            }
        })
        .await;
}

#[tokio::test]
async fn flat_streaming_close_preserves_socket_affinity_and_releases_second_origin() {
    tokio::task::LocalSet::new().run_until(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let first = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let rows = observed.clone();
        let app = axum::Router::new().route("/v1/chat/completions", axum::routing::post(move |axum::extract::ConnectInfo(peer): axum::extract::ConnectInfo<std::net::SocketAddr>, headers: axum::http::HeaderMap, axum::Json(body): axum::Json<serde_json::Value>| {
            let rows = rows.clone();
            async move {
                rows.lock().unwrap().push((peer, headers.get("X-Session-Affinity").unwrap().to_str().unwrap().to_owned(), body));
                axum::Json(serde_json::json!({"id":"r", "object":"chat.completion", "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}))
            }
        }));
        let serving = tokio::task::spawn_local(async move { axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>()).await.unwrap() });
        let (second, second_server) = server().await;
        let clock: Rc<dyn Clock> = RealClock::new();
        let pool = Rc::new(ObservedPool::default());
        let sink = TransportSink::new_multi_configured_with_connections(clock.clone(), 0, &[first.to_string()], "m", TransportSinkConfig {
            connection_reuse: ConnectionReuseStrategy::StickyUserSessions,
            session_header: Some("X-Session-Affinity".into()), ..Default::default()
        }, pool.clone()).unwrap().with_prepared_endpoints(chat_table());
        let capture = session_capture::capture(clock.clone());
        let reports = ColocatedSessionProbe::new(sink, Some(Box::new(UnusedMaterializer)), clock.clone(), capture, "m".into()).unwrap();
        let executor = reports.executor();
        let dispatcher = reports.dispatcher();
                let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(clock.clone(), clock.now_ns(), dispatcher, aiperf_workloads::timing::StopConfig::default(), false, aiperf_workloads::timing::cancellation::Phase::Profiling);
        runtime.add_record_processor(Rc::new(HttpTerminalDiagnostic));
        let state_budget = budget(2);
        let owner = StreamingSessionLifecycle::new(executor.clone(), state_budget.clone());
        let mut cleanup = StreamingSessionRunGuard::new(owner.clone(), runtime.scheduler());
        let actions = Actions::new();
        let (mut requests, mut terminals) = bindings(runtime.clone(), owner.clone(), &actions);
        for (session, id) in [(10, 1), (20, 2), (10, 3), (20, 4)] {
            settle(&mut requests, actions.action(session, id, None, false), &runtime).await;
        }
        let a = streaming_session_identity_for_probe(&[10; 32]);
        let b = streaming_session_identity_for_probe(&[20; 32]);
        {
            let rows = observed.lock().unwrap();
            assert_eq!(rows.len(), 4);
            assert_eq!(rows[0].0, rows[2].0);
            assert_eq!(rows[1].0, rows[3].0);
            assert_ne!(rows[0].0, rows[1].0);
            assert_eq!([rows[0].1.as_str(), rows[1].1.as_str(), rows[2].1.as_str(), rows[3].1.as_str()], [a.as_str(), b.as_str(), a.as_str(), b.as_str()]);
            for (index, row) in rows.iter().enumerate() { assert_eq!(row.2["messages"][0]["content"], format!("request-{}", index + 1)); }
        }
        assert_eq!(owner.retained_sessions(), 2);
        let config = ClientConfig::default();
        assert!(pool.acquire(&second, &config, clock.clone(), ConnectionReuseStrategy::StickyUserSessions, Some(&a), &mut TraceData::default()).await.is_err());
        settle(&mut terminals, actions.action(10, 5, Some(3), true), &runtime).await;
        assert_eq!(owner.retained_sessions(), 1);
        assert_eq!(state_budget.snapshot().used_items, 1);
        assert!(pool.acquire(&second, &config, clock.clone(), ConnectionReuseStrategy::StickyUserSessions, Some(&a), &mut TraceData::default()).await.is_ok());
        assert!(pool.acquire(&second, &config, clock.clone(), ConnectionReuseStrategy::StickyUserSessions, Some(&b), &mut TraceData::default()).await.is_err());
        // A repeated old terminal must not close the newly issued generation.
        pool.release_session(&a);
        settle(&mut requests, actions.action(10, 6, None, false), &runtime).await;
        settle(&mut terminals, actions.action(10, 7, Some(3), true), &runtime).await;
        assert!(pool.acquire(&second, &config, clock.clone(), ConnectionReuseStrategy::StickyUserSessions, Some(&a), &mut TraceData::default()).await.is_err());
        settle(&mut terminals, actions.action(10, 8, Some(6), true), &runtime).await;
        settle(&mut terminals, actions.action(20, 9, Some(4), true), &runtime).await;
        cleanup.finish(false).await;
        assert_eq!(owner.retained_sessions(), 0);
        assert_eq!(state_budget.snapshot().used_items, 0);
        assert_eq!(state_budget.snapshot().used_bytes, 0);
        finish_session_reports(&runtime, &reports, executor.as_ref()).await;
        serving.abort(); second_server.abort();
        let _ = serving.await; let _ = second_server.await;
    }).await;
}
