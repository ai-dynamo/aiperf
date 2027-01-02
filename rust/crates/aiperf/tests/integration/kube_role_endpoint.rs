// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint probing and results-WebSocket upgrade contracts.

use crate::isolation;
use aiperf::kube::roles::integration_support::{
    EndpointObservation as PrivateEndpointProbe,
    EndpointProbePolicyForProbe as EndpointProbePolicy, json_response, private_http_endpoint_probe,
    resolve_endpoint_with_retry, results_websocket, run_private_endpoint_probe,
};
use bytes::Bytes;
use hyper::{StatusCode, service::service_fn};
use hyper_util::rt::TokioIo;
use std::{convert::Infallible, time::Duration};

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn endpoint_probe_blocking_dns_child_exits_within_bound() {
    let start = std::time::Instant::now();
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(endpoint_probe_blocking_dns_child_exits_within_bound)
        ),
        &[],
    ) {
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "blocking resolver child did not exit within its bound"
        );
        return;
    }
    let started = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let policy = EndpointProbePolicy::from_values(Some("0.02"), Some("1"), Some("0.5")).unwrap();
    let result = run_private_endpoint_probe(async {
        let resolved = resolve_endpoint_with_retry(policy, || {
            let started = started.clone();
            async move {
                // A genuine blocking resolver stand-in, not a pending async
                // future: cancellation cannot stop this thread. Its finite
                // fallback makes a shutdown regression fail, not hang CI.
                tokio::task::spawn_blocking(move || {
                    started.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    std::thread::sleep(Duration::from_secs(4));
                    None::<()>
                })
                .await
                .ok()
                .flatten()
            }
        })
        .await;
        PrivateEndpointProbe {
            checked: true,
            reachable: false,
            dns_failed: resolved.is_none(),
        }
    })
    .unwrap();
    assert_eq!(started.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(result.checked && result.dns_failed && !result.reachable);
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "production runtime teardown defeated the DNS timeout"
    );
}

#[tokio::test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn endpoint_probe_http_timeout_changes_real_probe_result() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = [0_u8; 8192];
                let _ = socket.read(&mut buf).await;
                tokio::time::sleep(Duration::from_millis(100)).await;
                let _ = socket
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await;
            });
        }
    });
    let url = reqwest::Url::parse(&format!("http://{address}")).unwrap();
    for (seconds, reachable) in [("0.005", false), ("2", true)] {
        let policy = EndpointProbePolicy::from_values(Some(seconds), Some("1"), None).unwrap();
        let result = private_http_endpoint_probe(&url, policy).await;
        assert_eq!(result.reachable, reachable);
        assert!(!result.dns_failed);
    }
    server.abort();
}

#[tokio::test]
async fn websocket_http_upgrade_routes_to_controller_and_forwards_frames() {
    for protocol in [
        None,
        Some(aiperf_results::live_view::schema::LIVE_VIEW_SUBPROTOCOL),
    ] {
        websocket_http_upgrade_round_trip(protocol).await;
    }
}

// Tungstenite's handshake callback requires an unboxed HTTP error response.
#[allow(clippy::result_large_err)]
async fn websocket_http_upgrade_round_trip(protocol: Option<&'static str>) {
    use futures::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::{accept_hdr_async, connect_async, tungstenite::Message};

    let controller_listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let controller_port = controller_listener.local_addr().unwrap().port();
    let controller = tokio::spawn(async move {
        let (stream, _) = controller_listener.accept().await.unwrap();
        let mut socket = accept_hdr_async(stream, |request: &tokio_tungstenite::tungstenite::handshake::server::Request, mut response: tokio_tungstenite::tungstenite::handshake::server::Response| {
            assert_eq!(
                request.headers().get("sec-websocket-protocol").map(|value| value.to_str().unwrap()),
                protocol,
            );
            if let Some(protocol) = protocol {
                response.headers_mut().insert("sec-websocket-protocol", protocol.parse().unwrap());
            }
            Ok(response)
        }).await.unwrap();
        assert_eq!(
            socket.next().await.unwrap().unwrap(),
            Message::Text("client-one".into())
        );
        socket
            .send(Message::Text("upstream-one".into()))
            .await
            .unwrap();
        assert_eq!(
            socket.next().await.unwrap().unwrap(),
            Message::Binary(Bytes::from_static(b"client-two"))
        );
        socket
            .send(Message::Binary(Bytes::from_static(b"upstream-two")))
            .await
            .unwrap();
    });
    let controller_job = serde_json::json!({
        "status": {"jobSetName": "bench-set"}
    });
    let controller_endpoint = format!("127.0.0.1:{controller_port}");

    let results_listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let results_port = results_listener.local_addr().unwrap().port();
    let results = tokio::spawn(async move {
        let (stream, _) = results_listener.accept().await.unwrap();
        let service = service_fn(move |request| {
            let job = controller_job.clone();
            let endpoint = controller_endpoint.clone();
            async move {
                if request.uri().path().ends_with("/ws") {
                    Ok::<_, Infallible>(results_websocket(request, job, Some(endpoint)).await)
                } else {
                    Ok::<_, Infallible>(json_response(
                        StatusCode::NOT_FOUND,
                        serde_json::json!({"detail": "not found"}),
                    ))
                }
            }
        });
        hyper::server::conn::http1::Builder::new()
            .serve_connection(TokioIo::new(stream), service)
            .with_upgrades()
            .await
            .unwrap();
    });

    let url = format!("ws://127.0.0.1:{results_port}/api/v1/jobs/bench-ns/bench/ws");
    let mut request = url.into_client_request().unwrap();
    if let Some(protocol) = protocol {
        request
            .headers_mut()
            .insert("sec-websocket-protocol", protocol.parse().unwrap());
    }
    let (mut client, response) = connect_async(request).await.unwrap();
    assert_eq!(
        response
            .headers()
            .get("sec-websocket-protocol")
            .map(|value| value.to_str().unwrap()),
        protocol,
    );
    client
        .send(Message::Text("client-one".into()))
        .await
        .unwrap();
    assert_eq!(
        client.next().await.unwrap().unwrap(),
        Message::Text("upstream-one".into())
    );
    client
        .send(Message::Binary(Bytes::from_static(b"client-two")))
        .await
        .unwrap();
    assert_eq!(
        client.next().await.unwrap().unwrap(),
        Message::Binary(Bytes::from_static(b"upstream-two"))
    );
    client.close(None).await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), controller)
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), results)
        .await
        .unwrap()
        .unwrap();
}
