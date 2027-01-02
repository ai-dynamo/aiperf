// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The native Kubernetes client must route API requests through a configured HTTP proxy.

use aiperf_kube::client::integration_support::create_kubernetes_client;
use k8s_openapi::api::core::v1::Pod;

#[tokio::test]
async fn kubernetes_client_uses_configured_http_proxy() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // This test does not run the binary's process-level TLS setup, so install the rustls provider here.
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local proxy");
    let address = listener.local_addr().expect("proxy address");
    let mut config = kube::Config::new("http://kubernetes.invalid".parse().expect("cluster URL"));
    config.proxy_url = Some(format!("http://{address}").parse().expect("proxy URL"));
    let client = create_kubernetes_client(config).expect("HTTP proxy support");
    let api: kube::Api<Pod> = kube::Api::namespaced(client, "bench");
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let proxy = async {
            let (mut stream, _) = listener.accept().await.expect("proxy connection");
            let mut request = Vec::new();
            loop {
                let byte = stream.read_u8().await.expect("proxy request header");
                request.push(byte);
                assert!(request.len() <= 8192, "bounded proxy request header");
                if request.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            let request = String::from_utf8(request).expect("HTTP request");
            assert!(request.contains("/api/v1/namespaces/bench/pods"));
            assert!(request.contains("kubernetes.invalid"));
            let body = r#"{"apiVersion":"v1","kind":"PodList","metadata":{},"items":[]}"#;
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .expect("proxy response");
        };
        let request = async {
            let pods = api.list(&Default::default()).await.expect("proxied API list");
            assert!(pods.items.is_empty());
        };
        tokio::join!(proxy, request);
    })
    .await
    .expect("proxied request deadline");
}
