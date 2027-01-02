// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::rc::Rc;

use crate::transport_http_wire_integration::transport_http::{MockServer, run_local};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;

async fn cancelled_request(cancel_after_ns: i64) -> Option<RequestRecord> {
    // Keep the SSE stream open so both the zero- and positive-delay timers win.
    let mock = MockServer::spawn(&["--ttft", "500", "--itl", "500"]).await?;
    let clock: Rc<dyn Clock> = RealClock::new();
    let transport = HttpTransport::new(clock, ClientConfig::default());
    let config = RequestConfig::new(format!("{}/v1/chat/completions", mock.base_url))
        .cancel_after_ns(cancel_after_ns);
    let payload = serde_json::json!({
        "model": "gpt2",
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_tokens": 200,
        "messages": [{"role": "user", "content": "complete body must arrive"}]
    });
    Some(transport.send_request(&config, payload, true, |_| {}).await)
}

fn assert_post_send_cancelled(record: &RequestRecord, minimum_delay_ns: i64) {
    assert!(
        record.was_cancelled(),
        "record should be cancelled: {record:?}"
    );
    let error = record.error.as_ref().expect("cancellation error");
    assert_eq!(error.kind, ErrorKind::Cancelled);
    assert_eq!(error.code, Some(499));
    assert_eq!(
        error.message,
        format!(
            "Request cancelled {:.3}s after being sent",
            minimum_delay_ns as f64 / 1_000_000_000.0
        )
    );

    let sent_ns = record
        .trace
        .as_ref()
        .and_then(|trace| trace.request_send_end_ns)
        .expect("send-complete timestamp must survive cancellation");
    let cancelled_ns = record.cancellation_ns.unwrap();
    assert!(cancelled_ns >= sent_ns.saturating_add(minimum_delay_ns));
}

#[test]
fn positive_delay_is_measured_after_send_completion() {
    run_local(async {
        let Some(record) = cancelled_request(50_000_000).await else {
            return;
        };
        assert_post_send_cancelled(&record, 50_000_000);
    });
}

#[test]
fn zero_delay_still_waits_until_the_complete_request_is_sent() {
    run_local(async {
        let Some(record) = cancelled_request(0).await else {
            return;
        };
        assert_post_send_cancelled(&record, 0);
    });
}
