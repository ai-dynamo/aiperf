// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deduplicated Responses `output_text.done` frames stay in the token-timing
//! trace: with one streamed delta and its deduplicated done
//! placeholder, the oracle derives TTST and one inter-chunk gap from the
//! done timestamp, so the empty-text frame must reach the token trace.

use crate::common;
use common::*;

use std::io::{Read as _, Write as _};
use std::net::TcpListener as StdTcpListener;

/// Serve a Responses SSE stream with exactly one `output_text.delta`, its
/// deduplicated `output_text.done`, a usage-bearing `response.completed`, and
/// `[DONE]`. Runs on plain std threads so the fixture has no async runtime to
/// tear down inside the async test.
fn start_done_timing_server() -> String {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let port = listener.local_addr().expect("fixture addr").port();
    let frames = concat!(
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi\"}\n\n",
        "data: {\"type\":\"response.output_text.done\",\"output_index\":0,\"content_index\":0,\"text\":\"hi\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"output\":[{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"hi\"}]}],\"usage\":{\"input_tokens\":8,\"output_tokens\":1,\"total_tokens\":9}}}\n\n",
        "data: [DONE]\n\n"
    );
    std::thread::spawn(move || {
        for connection in listener.incoming() {
            let Ok(mut stream) = connection else {
                return;
            };
            std::thread::spawn(move || {
                let mut scratch = [0u8; 4096];
                let mut bytes = Vec::new();
                while !bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                    let Ok(size) = stream.read(&mut scratch) else {
                        return;
                    };
                    if size == 0 {
                        return;
                    }
                    bytes.extend_from_slice(&scratch[..size]);
                }
                let _ = stream.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        frames.len()
                    )
                    .as_bytes(),
                );
                let _ = stream.write_all(frames.as_bytes());
                let _ = stream.flush();
            });
        }
    });
    for _ in 0..50 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    format!("http://127.0.0.1:{port}")
}

#[tokio::test]
async fn deduplicated_done_frame_stays_visible_to_icl_and_ttst() {
    let h = AIPerfHarness::new().await;
    let url = start_done_timing_server();
    let result = h.run(&format!(
        "--model mock-model --tokenizer builtin --url {url} --endpoint-type responses \
         --streaming --request-count 2 --concurrency 1 --workers-max 1 --isl 8 --osl 1 \
         --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
         --export-level raw --ui none"
    ));
    assert!(
        result.success(),
        "responses done-timing run failed: {}",
        result.stderr
    );
    let json = result.artifacts.json();
    for key in ["time_to_second_token", "inter_chunk_latency"] {
        let entry = json.get(key).unwrap_or_else(|| {
            panic!("{key} missing: the deduplicated done frame left the token trace\n{json:#}")
        });
        let avg = entry
            .get("avg")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_else(|| panic!("{key} has no numeric avg: {entry}"));
        assert!(avg.is_finite() && avg >= 0.0, "{key} avg is {avg}");
    }
    for record in result.artifacts.raw_records() {
        assert!(
            record.get("error").is_none_or(|e| e.is_null()),
            "request succeeded: {record}"
        );
    }
}
