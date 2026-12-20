// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset proxy decisions at each redirect acquisition, with isolated environments.

use std::cell::RefCell;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::client::pool::{
    ConnectionLease, ConnectionManager, ConnectionPool,
};
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use async_trait::async_trait;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use url::Url;

struct RecordingConnections {
    local: Url,
    pool: ConnectionPool,
    routes: RefCell<Vec<(String, Option<String>)>>,
}

#[async_trait(?Send)]
impl ConnectionManager for RecordingConnections {
    async fn acquire(
        &self,
        url: &Url,
        cfg: &ClientConfig,
        clock: Rc<dyn Clock>,
        reuse: ConnectionReuseStrategy,
        correlation_id: Option<&str>,
        trace: &mut TraceData,
    ) -> Result<ConnectionLease, ErrorDetails> {
        self.routes.borrow_mut().push((
            url.to_string(),
            cfg.proxy.as_ref().map(|proxy| proxy.host.clone()),
        ));
        // A direct dataset decision has no proxy route identity, so its
        // connection may be pooled; a proxied one must stay one-shot because
        // the pool keys by origin, not by route.
        let expected = if cfg.proxy.is_some() {
            ConnectionReuseStrategy::Never
        } else {
            ConnectionReuseStrategy::Pooled
        };
        assert_eq!(
            reuse,
            expected,
            "url={url}, proxy={:?}",
            cfg.proxy.as_ref().map(|proxy| &proxy.host)
        );
        // Only the dial is substituted: real HTTP requests/responses still run
        // through the shared redirect loop and credential stripping policy.
        self.pool
            .acquire(
                &self.local,
                &ClientConfig::default(),
                clock,
                reuse,
                correlation_id,
                trace,
            )
            .await
    }

    fn release_session(&self, correlation_id: &str) {
        self.pool.release_session(correlation_id);
    }
}

#[test]
fn dataset_proxy_redirect_decisions() {
    const CHILD: &str = "AIPERF_PROXY_REDIRECT_CHILD";
    let Ok(case) = std::env::var(CHILD) else {
        for case in [
            "bypass-first",
            "proxy-first",
            "authenticated-target",
            "authenticated-origin",
        ] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args([
                "--exact",
                &format!(
                    "{}::dataset_proxy_redirect_decisions",
                    module_path!().split_once("::").unwrap().1
                ),
                "--nocapture",
            ]);
            for name in [
                "HTTP_PROXY",
                "http_proxy",
                "HTTPS_PROXY",
                "https_proxy",
                "ALL_PROXY",
                "all_proxy",
                "NO_PROXY",
                "no_proxy",
            ] {
                command.env_remove(name);
            }
            let proxy = if case.starts_with("authenticated-") {
                "http://test-user:test-password@proxy.invalid:3128"
            } else {
                "http://proxy.invalid:3128"
            };
            let output = command
                .env(CHILD, case)
                .env("HTTPS_PROXY", proxy)
                .env("NO_PROXY", "bypass.invalid")
                .output()
                .unwrap();
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout)
                        .contains("test result: ok. 1 passed;"),
                "{case}: child must execute exactly one passing test: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return;
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let local = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let authenticated_origin = case == "authenticated-origin";
        let authenticated = case.starts_with("authenticated-");
        let (first, next) = if case == "proxy-first" || authenticated_origin {
            ("proxied.invalid", "bypass.invalid")
        } else {
            ("bypass.invalid", "proxied.invalid")
        };
        let locations = [Some(if authenticated_origin { format!("https://{next}/foreign") } else { format!("https://{first}/same") }), Some(format!("https://{next}/foreign")), Some(format!("https://{first}/returned")), None];
        let count = if authenticated_origin { 1 } else if authenticated { 2 } else { 4 };
        let server = tokio::task::spawn_local(async move {
            for (index, location) in locations.iter().take(count).enumerate() {
                let (mut stream, _) = tokio::time::timeout(std::time::Duration::from_secs(3), listener.accept()).await.expect("expected redirect hop").unwrap();
                let mut bytes = Vec::new();
                loop {
                    let mut chunk = [0; 1024];
                    let size = stream.read(&mut chunk).await.unwrap();
                    assert!(size > 0);
                    bytes.extend_from_slice(&chunk[..size]);
                    if bytes.windows(4).any(|window| window == b"\r\n\r\n") { break; }
                }
                let request = String::from_utf8(bytes).unwrap().to_ascii_lowercase();
                for header in ["authorization: bearer origin-secret", "cookie: private-cookie", "x-custom-auth: custom-secret"] {
                    assert_eq!(request.contains(header), index < 2, "hop {index}: {request}");
                }
                let response = if let Some(location) = location {
                    format!("HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                } else {
                    "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nright".into()
                };
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });
        let connections = Rc::new(RecordingConnections { local, pool: ConnectionPool::new(), routes: RefCell::new(Vec::new()) });
        let transport = HttpTransport::with_connection_manager(RealClock::new(), ClientConfig { proxy_from_env: true, ..ClientConfig::default() }, connections.clone());
        let request = RequestConfig::new(format!("https://{first}/start"))
            .header("Authorization", "Bearer origin-secret")
            .header("Cookie", "private-cookie")
            .header("X-Custom-Auth", "custom-secret");
        let record = transport.get_dataset(&request).await;
        server.await.unwrap();
        if authenticated {
            assert_eq!(record.status, Some(302));
            assert!(record.error.is_some());
            assert_eq!(connections.routes.borrow().len(), count, "authenticated proxy redirect must not acquire its target");
            if authenticated_origin {
                assert_eq!(connections.routes.borrow()[0].1.as_deref(), Some("proxy.invalid"));
            }
        } else {
            assert_eq!(record.status, Some(200), "{:?}", record.error);
            assert!(record.error.is_none(), "{:?}", record.error);
            assert!(matches!(&record.responses[0], Response::Binary(response) if response.raw_bytes.as_ref() == b"right"));
            let expected = if case == "proxy-first" {
                vec![Some("proxy.invalid"), Some("proxy.invalid"), None, Some("proxy.invalid")]
            } else {
                vec![None, None, Some("proxy.invalid"), None]
            };
            assert_eq!(connections.routes.borrow().iter().map(|(_, proxy)| proxy.as_deref()).collect::<Vec<_>>(), expected);
        }
    });
}
