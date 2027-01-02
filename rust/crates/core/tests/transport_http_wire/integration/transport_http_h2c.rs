// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::transport_http_wire_integration::transport_http::{MockServer, run_local};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::transport_http_wire::client::http_client::HttpClient;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::HttpVersion;
use bytes::Bytes;

fn body() -> Bytes {
    Bytes::from(
        serde_json::to_vec(&serde_json::json!({
            "model": "gpt2", "stream": true, "max_tokens": 8,
            "messages": [{"role":"user","content":"hi"}]
        }))
        .unwrap(),
    )
}

#[test]
fn h2c_prior_knowledge_completes_streaming() {
    run_local(async {
        let Some(mock) = MockServer::spawn(&[]).await else {
            return;
        };
        let clock: Rc<dyn Clock> = RealClock::new();
        let cfg = ClientConfig {
            http_version: HttpVersion::Http2PriorKnowledge,
            ..ClientConfig::default()
        };
        let client = HttpClient::new(clock, cfg);
        let url = url::Url::parse(&format!("{}/v1/chat/completions", mock.base_url)).unwrap();
        let mut headers = aiperf_core::model::exchange::headers::HeaderList::new();
        headers.insert("Content-Type".into(), "application/json".into());
        headers.insert("Accept".into(), "text/event-stream".into());

        let rec = client.request(&url, &headers, body(), true, |_| {}).await;
        assert!(!rec.has_error(), "h2c error: {:?}", rec.error);
        assert_eq!(rec.status, Some(200));
        assert!(!rec.responses.is_empty());
    });
}
