// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config admission through real HTTP profiler dispatch for gRPC inference origins.

use std::rc::Rc;

use aiperf_core::clock::{Clock, SimClock};
use aiperf_core::config::model::BenchmarkConfig;
use aiperf_core::config::model::endpoint::{Endpoint, ResetKvCacheConfig, ServerProfilerConfig};
use aiperf_core::config::model::transport::Transport;
use aiperf_engine::capture::control_hooks::{
    ServerProfilerCoordinator, prepare_endpoint_control_hooks_from_profile_value,
};
use aiperf_engine::endpoint_control::{
    EndpointControlClientPolicy, EndpointControlHttpProviderFactory,
    NativeEndpointControlHttpProviderFactory,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn grpc_config(url: String, profiler_url: Option<String>) -> BenchmarkConfig {
    let mut endpoint = Endpoint::materialized("vllm_grpc_generate", vec![url]);
    endpoint.server_profiler = Some(ServerProfilerConfig {
        urls: profiler_url.map(|url| vec![url]),
        ..Default::default()
    });
    BenchmarkConfig {
        endpoint: Some(endpoint),
        transport: Some(Transport::Grpc),
        phases: Some(vec![
            serde_json::from_value(serde_json::json!({
                "name": "profiling", "kind": "profiling", "exclude_from_results": false,
                "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1
            }))
            .expect("phase"),
        ]),
        ..Default::default()
    }
}

#[tokio::test]
async fn grpc_profiler_override_posts_only_to_the_http_control_origin() {
    for scheme in ["grpc", "grpcs"] {
        let inference = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        inference.set_nonblocking(true).unwrap();
        let control = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let control_address = control.local_addr().unwrap();
        let config = grpc_config(
            format!("{scheme}://{}", inference.local_addr().unwrap()),
            Some(format!("http://{control_address}/ignored?trace=ignored")),
        );
        aiperf_core::config::validate::validate(&config)
            .expect("shared config admission must retain gRPC with an HTTP profiler override");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let provider = NativeEndpointControlHttpProviderFactory::default()
            .prepare(clock.clone(), EndpointControlClientPolicy::default());
        let hooks = prepare_endpoint_control_hooks_from_profile_value(
            clock,
            provider.as_ref(),
            &serde_json::to_value(config.endpoint.as_ref().unwrap()).unwrap(),
        )
        .expect("prepare HTTP profiler without interpreting gRPC inference URLs as HTTP");
        assert!(hooks.reset_kv_cache.is_none());
        let profiler = Rc::new(ServerProfilerCoordinator::new(
            hooks.server_profiler.unwrap(),
        ));
        let server = async {
            let mut requests = Vec::new();
            for _ in 0..2 {
                let (mut socket, _) = control.accept().await.unwrap();
                let mut request = Vec::new();
                let mut chunk = [0; 1024];
                while !request.windows(4).any(|part| part == b"\r\n\r\n") {
                    let read = socket.read(&mut chunk).await.unwrap();
                    assert_ne!(read, 0);
                    request.extend_from_slice(&chunk[..read]);
                    assert!(request.len() < 64 * 1024);
                }
                requests.push(String::from_utf8(request).unwrap());
                socket
                    .write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
            }
            requests
        };
        let client = async {
            profiler.acquire().await.expect("HTTP profiler start");
            profiler.release().await.expect("HTTP profiler stop");
        };
        // A watchdog only: correctness uses request bytes, not elapsed time.
        let (requests, ()) = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            tokio::task::LocalSet::new().run_until(async { tokio::join!(server, client) }),
        )
        .await
        .expect("profiler exchange must finish");
        for (request, path) in requests.iter().zip(["/start_profile", "/stop_profile"]) {
            assert!(
                request.starts_with(&format!("POST {path} HTTP/1.1\r\n")),
                "{request}"
            );
            assert!(
                request
                    .to_ascii_lowercase()
                    .contains(&format!("host: {control_address}\r\n"))
            );
            assert!(!request.contains("ignored"), "{request}");
        }
        assert!(matches!(
            inference.accept(),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
        ));
    }
}

#[test]
fn grpc_control_hooks_do_not_reinterpret_inference_origins_as_http() {
    for scheme in ["grpc", "grpcs"] {
        for reset in [false, true] {
            let mut config = grpc_config(format!("{scheme}://127.0.0.1:50051"), None);
            if reset {
                let endpoint = config.endpoint.as_mut().unwrap();
                endpoint.server_profiler = None;
                endpoint.reset_kv_cache = Some(ResetKvCacheConfig::default());
            }
            let error = aiperf_core::config::validate::validate(&config)
                .expect_err("shared validation must reject non-HTTP control origins early");
            assert!(error.to_string().contains("http:// or https://"), "{error}");
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let provider = NativeEndpointControlHttpProviderFactory::default()
                .prepare(clock.clone(), EndpointControlClientPolicy::default());
            let error = prepare_endpoint_control_hooks_from_profile_value(
                clock,
                provider.as_ref(),
                &serde_json::to_value(config.endpoint.as_ref().unwrap()).unwrap(),
            )
            .expect_err("control origins must remain HTTP(S)");
            assert!(
                error
                    .to_string()
                    .contains("require http:// or https:// endpoint URLs"),
                "{error}"
            );
        }
    }
}
