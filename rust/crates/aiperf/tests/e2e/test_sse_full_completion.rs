// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SSE frames carrying full `chat.completion` objects: a
//! low-realism server streams complete completion objects instead of chunks.
//! The oracle's chat extractor reads the `message` key of any
//! `chat.completion` frame — streaming or not — so the run records successes;
//! the native typed fast path must decline those frames INTO the generic
//! extractor rather than swallow them.

use crate::common;
use common::*;

use std::io::{Read as _, Write as _};
use std::net::TcpListener as StdTcpListener;

/// Serve an SSE stream whose data frames are complete `chat.completion`
/// objects (no usage), then `[DONE]`. Runs on plain std threads so the
/// fixture has no async runtime to tear down inside the async test.
fn start_full_completion_server() -> String {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let port = listener.local_addr().expect("fixture addr").port();
    let frames = concat!(
        "data: {\"id\":\"fc\",\"object\":\"chat.completion\",\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"he\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"fc\",\"object\":\"chat.completion\",\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"llo\"},\"finish_reason\":null}]}\n\n",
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
async fn sse_full_completion_frames_reach_the_generic_extractor() {
    let h = AIPerfHarness::new().await;
    let url = start_full_completion_server();
    let result = h.run(&format!(
        "--model mock-model --tokenizer builtin --url {url} --endpoint-type chat \
         --streaming --request-count 2 --concurrency 1 --workers-max 1 --isl 8 --osl 2 \
         --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
         --export-level raw --ui none"
    ));
    assert!(
        result.success(),
        "full-completion SSE run failed: {}",
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2, "two requests: {records:?}");
    for record in &records {
        assert!(
            record.get("error").is_none_or(|e| e.is_null()),
            "request succeeded: {record}"
        );
        let text = record["responses"]
            .as_array()
            .map(|responses| {
                responses
                    .iter()
                    .filter_map(|response| {
                        response["packets"].as_array().map(|packets| {
                            packets
                                .iter()
                                .filter_map(|packet| packet["value"].as_str())
                                .collect::<Vec<_>>()
                                .join("\n")
                        })
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
        assert!(text.contains("\"he\""), "first frame kept: {record}");
        assert!(text.contains("\"llo\""), "second frame kept: {record}");
    }
}
