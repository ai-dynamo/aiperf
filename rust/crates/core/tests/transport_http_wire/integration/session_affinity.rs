// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::rc::Rc;

use aiperf_core::clock::SimClock;
use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use url::Url;

#[test]
fn invalid_correlation_toggles_are_rejected() {
    const CHILD: &str = "AIPERF_TEST_INVALID_CORRELATION_TOGGLE";
    if let Ok(name) = std::env::var(CHILD) {
        let policy =
            aiperf_core::transport_http_wire::transport::headers::HeaderPolicy::from_env("test");
        let result = policy.compose(
            &RequestConfig::new("http://127.0.0.1:1/x").correlation_id("session"),
            &HeaderDict::new(),
            false,
            2,
        );
        println!("{name}={:?}: {result:?}", std::env::var(&name).unwrap());
        let error = result.expect_err("invalid boolean must reject header composition");
        assert!(error.message.contains(&name), "{error:?}");
        return;
    }
    for name in [
        "AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID",
        "AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID",
        "AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID",
        "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID",
    ] {
        for value in [" true", "maybe", " 0 "] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!(
                        "{}::invalid_correlation_toggles_are_rejected",
                        module_path!().split_once("::").unwrap().1
                    ),
                    "--nocapture",
                ])
                .env(CHILD, name)
                .env(name, value)
                .output()
                .unwrap();
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout)
                        .contains("test result: ok. 1 passed;"),
                "{name}={value:?}: child must execute exactly one passing test: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

#[test]
fn disabled_session_affinity_is_absent_on_prepared_request_wire() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::disabled_session_affinity_is_absent_on_prepared_request_wire"
        ),
        &[(
            "AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID",
            Some("false"),
        )],
    ) {
        return;
    }

    assert_affinity_wire(true, false);
}

#[test]
fn run_scoped_affinity_defaults_preserve_unset_environment() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::run_scoped_affinity_defaults_preserve_unset_environment"
        ),
        &[("AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID", None)],
    ) {
        return;
    }
    assert_affinity_wire(false, false);
    assert_affinity_wire(true, true);
}

#[test]
fn explicit_affinity_opt_in_overrides_the_unset_default() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::explicit_affinity_opt_in_overrides_the_unset_default"
        ),
        &[(
            "AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID",
            Some("true"),
        )],
    ) {
        return;
    }
    assert_affinity_wire(false, true);
}

fn assert_affinity_wire(default: bool, effective: bool) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        for authored_affinity in [None, Some("endpoint-authored")] {
            for prepared in [false, true] {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let url = Url::parse(&format!(
                    "http://{}/v1/chat/completions",
                    listener.local_addr().unwrap()
                ))
                .unwrap();
                let server = tokio::spawn(async move {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut request = Vec::new();
                    loop {
                        let mut chunk = [0_u8; 1024];
                        let read = stream.read(&mut chunk).await.unwrap();
                        assert!(read > 0, "connection closed before request headers");
                        request.extend_from_slice(&chunk[..read]);
                        if request.windows(4).any(|window| window == b"\r\n\r\n") {
                            break;
                        }
                    }
                    stream
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                        )
                        .await
                        .unwrap();
                    String::from_utf8(request).unwrap().to_ascii_lowercase()
                });

                let transport =
                    HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default())
                        .with_session_affinity_default(default);
                let mut cfg = RequestConfig::new(url.as_str()).correlation_id("session-42");
                let mut authored = aiperf_core::model::exchange::headers::HeaderList::new();
                if let Some(value) = authored_affinity {
                    authored.insert("x-session-affinity".into(), value.into());
                }
                cfg.headers = authored;
                let authored = HeaderDict::from_header_list(&cfg.headers).unwrap();
                let record = if prepared {
                    transport
                        .send_prepared_request_bytes_with_first_token_filter(
                            &cfg,
                            &url,
                            &authored,
                            Bytes::from_static(b"{}"),
                            false,
                            |_, _| true,
                        )
                        .await
                } else {
                    transport
                        .send_request_bytes(&cfg, Bytes::from_static(b"{}"), false, |_| {})
                        .await
                };
                assert_eq!(record.status, Some(200), "{:?}", record.error);
                let wire = tokio::time::timeout(std::time::Duration::from_secs(5), server)
                    .await
                    .expect("server did not receive request")
                    .unwrap();
                assert!(wire.contains("x-correlation-id: session-42\r\n"), "{wire}");
                let expected = if effective {
                    Some("session-42")
                } else {
                    authored_affinity
                };
                assert_eq!(
                    wire.lines()
                        .find(|line| line.starts_with("x-session-affinity:")),
                    expected
                        .map(|value| format!("x-session-affinity: {value}"))
                        .as_deref(),
                    "{wire}"
                );
                assert_eq!(
                    record
                        .request_headers
                        .get("x-session-affinity")
                        .map(String::as_str),
                    expected.map(|_| aiperf_core::model::exchange::redact::REDACTED_VALUE)
                );
            }
        }
    });
}
