// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real HTTP/2 RPCs pin pooled reuse and recovery without replaying failed RPCs.

use std::cell::Cell;
use std::rc::Rc;

use aiperf_core::clock::SimClock;
use aiperf_core::grpc_protocols::{
    GrpcApplicationRequest, GrpcMethodCardinality, GrpcMethodDescriptor,
};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_engine::grpc_wire::transport::{ChannelConnector, DefaultChannelConnector, GrpcTarget};
use aiperf_engine::grpc_wire::{
    GrpcClientConfig, GrpcErrorKind, GrpcRequestConfig, GrpcTransport, GrpcTransportError,
};
use bytes::Bytes;
use http_body_util::Full;
use tonic::transport::{Channel, Endpoint};

struct CountedConnector {
    calls: Cell<usize>,
    refuse: Cell<bool>,
    inner: DefaultChannelConnector,
}

#[async_trait::async_trait(?Send)]
impl ChannelConnector for CountedConnector {
    async fn connect(
        &self,
        endpoint: &Endpoint,
        target: &GrpcTarget,
    ) -> Result<Channel, GrpcTransportError> {
        self.calls.set(self.calls.get() + 1);
        if self.refuse.get() {
            return Err(GrpcTransportError::new(
                GrpcErrorKind::Connect,
                "offline",
                503,
            ));
        }
        self.inner.connect(endpoint, target).await
    }
}

#[tokio::test(flavor = "current_thread")]
async fn pooled_mid_run_drop_reengages_full_connect_budget_and_healthy_reuse() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let rpc_calls = Rc::new(Cell::new(0));
            let observed = rpc_calls.clone();
            let server = tokio::task::spawn_local(async move {
                loop {
                    let (socket, _) = listener.accept().await.unwrap();
                    let calls = observed.clone();
                    tokio::task::spawn_local(async move {
                        let (disconnect, disconnected) = tokio::sync::oneshot::channel();
                        let disconnect = std::cell::RefCell::new(Some(disconnect));
                        let service = hyper::service::service_fn(move |_request| {
                            calls.set(calls.get() + 1);
                            let drop_connection = calls.get() == 3;
                            if drop_connection {
                                disconnect.borrow_mut().take().unwrap().send(()).unwrap();
                            }
                            async move {
                                if drop_connection {
                                    return std::future::pending().await;
                                }
                                Ok::<_, std::io::Error>(
                                    http::Response::builder()
                                        .header("content-type", "application/grpc")
                                        .header("grpc-status", "0")
                                        .body(Full::new(Bytes::from_static(b"\0\0\0\0\x02ok")))
                                        .unwrap(),
                                )
                            }
                        });
                        let builder = hyper::server::conn::http2::Builder::new(
                            hyper_util::rt::TokioExecutor::new(),
                        );
                        let connection =
                            builder.serve_connection(hyper_util::rt::TokioIo::new(socket), service);
                        tokio::select! {
                            _ = connection => {},
                            _ = disconnected => {},
                        }
                    });
                }
            });
            let config = GrpcClientConfig {
                max_connect_retries: 2,
                connect_retry_backoff_ns: 0,
                ..Default::default()
            };
            let connector = Rc::new(CountedConnector {
                calls: Cell::new(0),
                refuse: Cell::new(false),
                inner: DefaultChannelConnector::new(&config),
            });
            let transport = GrpcTransport::new(
                Rc::new(SimClock::new()),
                config,
                [format!("grpc://{address}")],
            )
            .unwrap()
            .with_channel_connector(connector.clone());
            let request = GrpcRequestConfig::new("model").reuse(ConnectionReuseStrategy::Pooled);
            let method =
                GrpcMethodDescriptor::new("/test.Pool/Unary", GrpcMethodCardinality::Unary);
            let application = GrpcApplicationRequest::new(&method, [Bytes::new()]).unwrap();
            for expected_reuse in [false, true] {
                let mut dispatch = transport
                    .dispatch_application(&request, &application)
                    .await
                    .unwrap();
                while dispatch.next_event().await.unwrap().is_some() {}
                let record = dispatch.into_record();
                assert_eq!(record.status, Some(200));
                assert_eq!(record.trace.channel_reused_ns.is_some(), expected_reuse);
                assert_eq!(connector.calls.get(), 1, "healthy RPCs share one channel");
            }
            transport
                .dispatch_application(&request, &application)
                .await
                .expect_err("connection drops during third RPC");
            assert_eq!(transport.pooled_channel_count(), 0);
            assert_eq!(rpc_calls.get(), 3, "failed RPC must not be replayed");
            connector.refuse.set(true);
            let error = transport
                .dispatch_application(&request, &application)
                .await
                .expect_err("redial exhausts budget");
            assert_eq!(error.error().details().kind, GrpcErrorKind::Connect);
            assert_eq!(
                connector.calls.get(),
                4,
                "one initial dial plus three fresh trials"
            );
            assert_eq!(transport.pooled_channel_count(), 0);
            connector.refuse.set(false);
            let mut recovered = transport
                .dispatch_application(&request, &application)
                .await
                .unwrap();
            while recovered.next_event().await.unwrap().is_some() {}
            assert_eq!(recovered.into_record().status, Some(200));
            assert_eq!(connector.calls.get(), 5);
            assert_eq!(transport.pooled_channel_count(), 1);
            server.abort();
        })
        .await;
}
