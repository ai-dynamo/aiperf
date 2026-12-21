// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Negative control for the crate split's fail-closed contract: a binary that
//! never installs the credential-chain loader must fail with the linkage
//! diagnostic (never the oracle's missing-credentials message) and must send
//! nothing. Each test runs alone in a fresh child process where
//! `aiperf_core::transport_http_wire::sigv4_aws::install()` is deliberately never called — sharing a
//! process with an installing test would pass for the wrong reason.
//!
//! This is the permanent pin for the fail-closed property the
//! design rests on.

use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::SimClock;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::sigv4::SigV4Request;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;

#[test]
fn no_loader_signing_fails_closed_without_sending() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::no_loader_signing_fails_closed_without_sending"
        ),
        &[],
    ) {
        return;
    }
    // Deliberately no aiperf_core::transport_http_wire::sigv4_aws::install().

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let accepted = tokio::spawn(async move {
            tokio::time::timeout(Duration::from_millis(300), listener.accept())
                .await
                .is_ok()
        });

        let anchor =
            UtcMonotonicAnchor::new(1_440_938_160_000_000_000, 0, 0).expect("valid anchor");
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default())
            .with_sigv4_utc_anchor(anchor);
        let config = RequestConfig::new(format!("http://{address}/invocations"))
            .sigv4(SigV4Request::explicit("eu-west-1", "sagemaker", None).unwrap());
        let record = transport
            .send_request_bytes(&config, Bytes::from_static(b"{}"), false, |_| {})
            .await;

        assert_eq!(record.status, None, "no response may be produced");
        let error = format!("{:?}", record.error);
        assert!(
            error.contains("no credential-chain loader"),
            "expected the linkage diagnostic, got: {error}"
        );
        assert!(
            !error.contains("No AWS credentials found"),
            "must not masquerade as the oracle's missing-credentials message: {error}"
        );
        assert!(
            !accepted.await.unwrap(),
            "a silent unsigned request would have been accepted"
        );
    });
}

#[test]
fn no_loader_preflight_fails_with_linkage_diagnostic() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::no_loader_preflight_fails_with_linkage_diagnostic"
        ),
        &[],
    ) {
        return;
    }
    // Deliberately no aiperf_core::transport_http_wire::sigv4_aws::install().

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let error =
            aiperf_core::transport_http_wire::transport::http_transport::preflight_sigv4_credentials(
                None,
            )
            .await
            .expect_err("preflight without a loader must fail");
        let text = error.to_string();
        assert!(
            text.contains("no credential-chain loader"),
            "expected the linkage diagnostic, got: {text}"
        );
        assert!(
            !text.contains("No AWS credentials found"),
            "must not masquerade as the oracle's missing-credentials message: {text}"
        );
    });
}
