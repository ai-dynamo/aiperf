// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A non-streaming request answered with `text/event-stream`
//! keeps native's pending streaming-only behavior. The raw HTTP
//! exchange succeeds and retains one Text body, but no parsed completion is
//! manufactured; with every request in that state, the real CLI exits 1 and
//! retains the diagnostic report rather than exporting a successful summary.

use crate::common;
use common::*;

use std::io::{Read as _, Write as _};
use std::net::TcpListener as StdTcpListener;

/// Chat SSE chunks returned for every POST, whatever its `stream` field says.
const SSE_BODY: &str = concat!(
    "data: {\"id\":\"ns\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-model\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"he\"}}]}\n\n",
    "data: {\"id\":\"ns\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-model\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"llo\"}}]}\n\n",
    "data: {\"id\":\"ns\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-model\",",
    "\"choices\":[],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":2,\"total_tokens\":10}}\n\n",
    "data: [DONE]\n\n",
);

/// Serve [`SSE_BODY`] as `text/event-stream` to every request. Runs on plain
/// std threads so the fixture has no async runtime to tear down inside the
/// async test.
fn start_sse_server() -> String {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let port = listener.local_addr().expect("fixture addr").port();
    std::thread::spawn(move || {
        for connection in listener.incoming() {
            let Ok(mut stream) = connection else {
                return;
            };
            std::thread::spawn(move || {
                let mut scratch = [0u8; 4096];
                let mut bytes = Vec::new();
                let head_end = loop {
                    if let Some(index) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                        break index + 4;
                    }
                    let Ok(size) = stream.read(&mut scratch) else {
                        return;
                    };
                    if size == 0 {
                        return;
                    }
                    bytes.extend_from_slice(&scratch[..size]);
                };
                // Drain the declared request body before answering, so closing
                // the socket never discards unread request bytes.
                let head = String::from_utf8_lossy(&bytes[..head_end]).into_owned();
                let length = head
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while bytes.len() < head_end + length {
                    let Ok(size) = stream.read(&mut scratch) else {
                        return;
                    };
                    if size == 0 {
                        return;
                    }
                    bytes.extend_from_slice(&scratch[..size]);
                }
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{SSE_BODY}",
                    SSE_BODY.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            });
        }
    });
    format!("http://127.0.0.1:{port}")
}

#[tokio::test]
async fn non_streaming_request_answered_with_sse_stays_text_without_a_completion() {
    let h = AIPerfHarness::new().await;
    let url = start_sse_server();
    // No `--streaming`: every dispatched request authors `stream: false`.
    let result = h.run(&format!(
        "--model mock-model --tokenizer builtin --url {url} --endpoint-type chat \
         --request-count 2 --concurrency 1 --workers-max 1 --isl 8 --osl 2 \
         --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
         --export-level raw --ui none"
    ));
    assert_eq!(
        result.exit_code,
        1,
        "two responses without parsed completions must fail the run: {}",
        result.output()
    );

    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "expected two raw records: {raw:#?}");
    for wire in &raw {
        assert_eq!(wire["payload"]["stream"], false, "{wire}");
        assert_eq!(wire["status"], 200, "{wire}");
        let responses = wire["responses"].as_array().expect("raw responses");
        assert_eq!(responses.len(), 1, "{wire}");
        assert!(
            responses[0]["text"]
                .as_str()
                .is_some_and(|text| text.contains("chat.completion.chunk")),
            "the non-stream response must retain its whole SSE text: {wire}"
        );
    }

    let report = result.artifacts.native_json();
    assert_eq!(
        report
            .pointer("/metrics/error_request_count/series/0/stats/total")
            .and_then(serde_json::Value::as_f64),
        Some(2.0),
        "both non-stream responses must lack parsed completions: {report}"
    );
    assert!(report["metrics"]["request_count"].is_null(), "{report}");
}
