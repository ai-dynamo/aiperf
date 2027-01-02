// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A URL the `url` crate refuses to parse must not leak its credentials into
//! the transport's error text: the malformed input is exactly when
//! a parse-based redactor is a no-op, so the `bad url` diagnostics redact
//! userinfo string-wise and the persisted error-details boundary removes the
//! whole query/fragment, including innocently named parameters.

use std::rc::Rc;

use aiperf_core::clock::SimClock;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;

#[test]
fn malformed_url_with_credentials_leaks_nothing_into_the_error() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        // Port 99999 is rejected by url::ParseError, so this never touches the
        // network; the error text is the only observable.
        let record = transport
            .get_metrics(&RequestConfig::new(
                "http://user:secret@host:99999/metrics?api_key=QUERY_CREDENTIAL_2111&innocent=QUERY_VALUE_2111#FRAGMENT_PRIVATE_2111".to_string(),
            ))
            .await;
        let error = record.error.expect("a malformed URL must error");
        assert_eq!(
            error.message,
            "TransportError('bad url http://<redacted>@host:99999/metrics?<redacted> invalid port number')",
        );
        let serialized = serde_json::to_string(&error).unwrap();
        for private in [
            "secret",
            "api_key",
            "innocent",
            "QUERY_CREDENTIAL_2111",
            "QUERY_VALUE_2111",
            "FRAGMENT_PRIVATE_2111",
        ] {
            assert!(!serialized.contains(private), "{serialized}");
        }
    });
}
