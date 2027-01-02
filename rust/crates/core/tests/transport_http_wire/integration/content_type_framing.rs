// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Non-stream response framing remains text while the SSE framing decision is pending.
//!
//! The oracle selects SSE for any POST whose response media type is
//! `text/event-stream`, independent of the request's authored `stream` flag.
//! Native deliberately keeps its streaming-only gate for now: a `stream: false`
//! request answered with SSE retains one whole-body text response rather than
//! manufacturing parsed SSE completions.

use std::io::Write as _;
use std::net::TcpListener;
use std::rc::Rc;
use std::thread;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;

use crate::transport_http_wire_integration::sync_request::read_request;
use crate::transport_http_wire_integration::transport_http::run_local;

/// One fixed SSE reply, served regardless of the request's `stream` field.
const SSE_BODY: &str = concat!(
    "data: {\"id\":\"chunk-1\",\"object\":\"chat.completion.chunk\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer\"}}]}\n\n",
    "data: [DONE]\n\n",
);

/// Serve exactly one request with `content_type` and `body`, then close.
fn serve_once(content_type: &'static str, body: &'static str) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let address = listener.local_addr().expect("fixture address");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept one request");
        // Drain the whole request before answering.
        read_request(&mut stream);
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream
            .write_all(wire.as_bytes())
            .expect("write fixture response");
    });
    (format!("http://{address}/v1/chat/completions"), handle)
}

#[test]
fn non_streaming_post_collects_an_sse_response_as_text() {
    run_local(async {
        let (url, server) = serve_once("text/event-stream", SSE_BODY);
        let clock: Rc<dyn Clock> = RealClock::new();
        let transport = HttpTransport::new(clock, ClientConfig::default());
        let cfg = RequestConfig::new(url);
        let payload = serde_json::json!({
            "model": "gpt2",
            "stream": false,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hello"}],
        });

        // `streaming = false`: the authored request asks for a JSON body, but
        // the server answered with `text/event-stream`.
        let record = transport.send_request(&cfg, payload, false, |_| {}).await;
        assert!(record.error.is_none(), "{:?}", record.error);
        assert_eq!(record.responses.len(), 1, "{:?}", record.responses);
        match &record.responses[0] {
            Response::Text(text) => assert_eq!(text.text, SSE_BODY),
            other => panic!("non-stream SSE must remain text, got {other:?}"),
        }
        assert!(
            !record
                .responses
                .iter()
                .any(|response| matches!(response, Response::Sse(_))),
            "non-stream response-selected SSE remains pending"
        );

        server.join().expect("fixture thread");
    });
}

#[test]
fn non_streaming_post_keeps_a_json_response_as_text() {
    run_local(async {
        let (url, server) =
            serve_once("application/json", "{\"id\":\"response-1\",\"choices\":[]}");
        let clock: Rc<dyn Clock> = RealClock::new();
        let transport = HttpTransport::new(clock, ClientConfig::default());
        let cfg = RequestConfig::new(url);
        let payload = serde_json::json!({
            "model": "gpt2",
            "stream": false,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hello"}],
        });

        let record = transport.send_request(&cfg, payload, false, |_| {}).await;
        assert!(record.error.is_none(), "{:?}", record.error);
        match record.responses.first() {
            Some(Response::Text(text)) => {
                assert_eq!(text.json().expect("JSON body")["id"], "response-1");
            }
            other => panic!("expected a Text response, got {other:?}"),
        }
        assert!(
            !record
                .responses
                .iter()
                .any(|response| matches!(response, Response::Sse(_))),
            "a JSON body must not be parsed as SSE"
        );

        server.join().expect("fixture thread");
    });
}
