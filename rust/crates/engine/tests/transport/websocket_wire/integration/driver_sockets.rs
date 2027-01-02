// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native WebSocket driver socket composition proofs.

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::endpoint::PreparedWsMessage;
use aiperf_core::model::exchange::endpoint::PreparedWsMessageRole;
use aiperf_core::model::exchange::endpoint::PreparedWsOperation;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_engine::transport::websocket_wire::{
    connector,
    driver::{
        ApplicationQueueLimits, DriverEvent, DriverTiming, SocketOperationDriver, WsDriverError,
    },
};
use futures::{SinkExt, StreamExt};
use std::rc::Rc;
use std::time::Duration;
use tokio::{net::TcpListener, sync::oneshot};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{accept_async, tungstenite::protocol::WebSocketConfig};

#[test]
fn peer_initiated_close_is_flushed_before_driver_reports_peer_closed() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener binds");
        let address = listener.local_addr().expect("listener has an address");
        let (reply_seen, reply_result) = oneshot::channel();
        tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.expect("server accepts client");
            let mut socket = accept_async(stream).await.expect("server upgrades client");
            loop {
                match socket.next().await {
                    Some(Ok(Message::Text(_))) => break,
                    Some(Ok(_)) => {}
                    Some(Err(error)) => panic!("server read failed: {error}"),
                    None => panic!("client closed before its application message"),
                }
            }
            socket
                .send(Message::Close(None))
                .await
                .expect("server sends Close");
            let saw_reply = matches!(socket.next().await, Some(Ok(Message::Close(_))));
            let _ = reply_seen.send(saw_reply);
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let url =
            url::Url::parse(&format!("ws://{address}/v1/responses")).expect("test URL is valid");
        let socket = connector::connect(
            &url,
            &aiperf_core::model::exchange::headers::HeaderList::new(),
            &ClientConfig::default(),
            WebSocketConfig::default(),
            clock.clone(),
            None,
            &aiperf_core::transport_sdk::resolver::CachingDnsResolver::default(),
        )
        .await
        .expect("client upgrades server");
        let operation = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                bytes::Bytes::from_static(b"request"),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let now_ns = clock.now_ns();
        let mut driver = SocketOperationDriver::start(
            socket,
            clock,
            &operation,
            ApplicationQueueLimits::new(1, 64),
            DriverTiming {
                deadline_ns: Some(now_ns.saturating_add(1_000_000_000)),
                rotation_deadline_ns: now_ns.saturating_add(1_000_000_000),
                ping_interval_ns: 1_000_000_000,
                stream_idle_timeout_ns: 1_000_000_000,
                cancel_after_ns: None,
            },
            64,
        )
        .expect("driver starts");
        let error = loop {
            match driver.next().await {
                Ok(_) => {}
                Err(error) => break error,
            }
        };

        assert!(matches!(error, WsDriverError::PeerClosed));
        assert!(
            tokio::time::timeout(Duration::from_secs(1), reply_result)
                .await
                .expect("server observes reciprocal Close")
                .expect("client flushed reciprocal Close")
        );
    });
}

#[test]
fn split_driver_flushes_input_while_receiving_application_events() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener binds");
        let address = listener.local_addr().expect("listener has an address");
        tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.expect("server accepts client");
            let mut socket = accept_async(stream).await.expect("server upgrades client");
            let request = socket
                .next()
                .await
                .expect("client sends request")
                .expect("request frame is valid");
            assert_eq!(request.into_text().expect("request is text"), "request");
            socket
                .send(Message::Ping(bytes::Bytes::from_static(b"health")))
                .await
                .expect("server sends ping");
            let pong = socket
                .next()
                .await
                .expect("client answers ping")
                .expect("pong frame is valid");
            assert_eq!(pong, Message::Pong(bytes::Bytes::from_static(b"health")));
            socket
                .send(Message::Text("reply".into()))
                .await
                .expect("server sends reply");
            let _ = socket.next().await;
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let url =
            url::Url::parse(&format!("ws://{address}/v1/responses")).expect("test URL is valid");
        let socket = connector::connect(
            &url,
            &aiperf_core::model::exchange::headers::HeaderList::new(),
            &ClientConfig::default(),
            WebSocketConfig::default(),
            clock.clone(),
            None,
            &aiperf_core::transport_sdk::resolver::CachingDnsResolver::default(),
        )
        .await
        .expect("client upgrades server");
        let operation = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                bytes::Bytes::from_static(b"request"),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let now_ns = clock.now_ns();
        let mut driver = SocketOperationDriver::start(
            socket,
            clock,
            &operation,
            ApplicationQueueLimits::new(1, 7),
            DriverTiming {
                deadline_ns: Some(now_ns.saturating_add(1_000_000_000)),
                rotation_deadline_ns: now_ns.saturating_add(1_000_000_000),
                ping_interval_ns: 1_000_000_000,
                stream_idle_timeout_ns: 1_000_000_000,
                cancel_after_ns: None,
            },
            64,
        )
        .expect("driver starts");

        let mut flushed = false;
        let mut received = false;
        for _ in 0..2 {
            match driver.next().await.expect("driver progresses") {
                DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    ..
                } => flushed = true,
                DriverEvent::Application {
                    payload, is_text, ..
                } => {
                    assert!(is_text);
                    assert_eq!(payload, bytes::Bytes::from_static(b"reply"));
                    received = true;
                }
                DriverEvent::Flushed { .. } => {}
            }
            if flushed && received {
                break;
            }
        }
        assert!(flushed, "measured input must flush");
        assert!(received, "reader must receive the server application event");
        let (socket, _) = driver.finish().await;
        assert!(socket.is_some(), "driver reunites a healthy socket");
    });
}
