// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Chat reasoning-to-content transition chunk is the first output-content
//! frame: the oracle's TTFO qualifies on non-empty `content`
//! regardless of `reasoning_content` on the same chunk, so TTFO lands on the
//! mixed transition chunk, not the next content-only chunk.

use crate::common;
use common::*;

use std::io::{Read as _, Write as _};
use std::net::TcpListener as StdTcpListener;

/// Frame pacing: reasoning-only chunk, then the mixed reasoning+content
/// transition chunk after FRAME_GAP, then a content-only chunk after another
/// FRAME_GAP. The margin between the transition (≈ FRAME_GAP) and the
/// content-only chunk (≈ 2 × FRAME_GAP) is what distinguishes the fixed
/// behavior from the bug.
const FRAME_GAP: std::time::Duration = std::time::Duration::from_millis(400);

/// Serve a chat SSE stream with the reasoning→content transition shape.
/// Runs on plain std threads so the fixture has no async runtime to tear
/// down inside the async test.
fn start_transition_server() -> String {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let port = listener.local_addr().expect("fixture addr").port();
    let reasoning_only = "data: {\"id\":\"tr\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n".to_string();
    let mixed = "data: {\"id\":\"tr\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\" more\",\"content\":\"he\"}}]}\n\n".to_string();
    let content_only = "data: {\"id\":\"tr\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"llo\"}}]}\n\n".to_string();
    let usage = "data: {\"id\":\"tr\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-model\",\"choices\":[],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":2,\"total_tokens\":10}}\n\ndata: [DONE]\n\n".to_string();
    std::thread::spawn(move || {
        for connection in listener.incoming() {
            let Ok(mut stream) = connection else {
                return;
            };
            let (reasoning_only, mixed, content_only, usage) = (
                reasoning_only.clone(),
                mixed.clone(),
                content_only.clone(),
                usage.clone(),
            );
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
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                );
                let frames = [&reasoning_only, &mixed, &content_only, &usage];
                for (index, frame) in frames.iter().enumerate() {
                    let _ =
                        stream.write_all(format!("{:x}\r\n{}\r\n", frame.len(), frame).as_bytes());
                    let _ = stream.flush();
                    if index + 1 < frames.len() {
                        std::thread::sleep(FRAME_GAP);
                    }
                }
                let _ = stream.write_all(b"0\r\n\r\n");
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
async fn reasoning_to_content_transition_chunk_is_the_first_output_token() {
    let h = AIPerfHarness::new().await;
    let url = start_transition_server();
    let result = h.run(&format!(
        "--model mock-model --tokenizer builtin --url {url} --endpoint-type chat \
         --streaming --request-count 2 --concurrency 1 --workers-max 1 --isl 8 --osl 2 \
         --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
         --export-level raw --ui none"
    ));
    assert!(result.success(), "transition run failed: {}", result.stderr);
    let json = result.artifacts.json();
    let ttfo_ms = json["time_to_first_output_token"]["avg"]
        .as_f64()
        .unwrap_or_else(|| panic!("time_to_first_output_token missing or non-numeric\n{json:#}"));
    // The transition chunk arrives ≈ FRAME_GAP after the response starts; the
    // content-only chunk ≈ 2 × FRAME_GAP. The bug places TTFO on the latter.
    // Milliseconds, mean over the two requests; the midpoint is the verdict
    // boundary with a full half-gap of slack on either side.
    let boundary_ms = 1.5 * FRAME_GAP.as_secs_f64() * 1000.0;
    assert!(
        ttfo_ms < boundary_ms,
        "TTFO {ttfo_ms}ms must land on the transition chunk (< {boundary_ms}ms), \
         not the following content-only chunk"
    );
    let ttft_ms = json["time_to_first_token"]["avg"]
        .as_f64()
        .unwrap_or_else(|| panic!("time_to_first_token missing\n{json:#}"));
    assert!(ttft_ms < ttfo_ms, "TTFT {ttft_ms} precedes TTFO {ttfo_ms}");
}

/// Oracle parity: `outputs.json` `response_text` is the per-frame
/// `ReasoningResponseData.get_text()` join (reasoning then content for each
/// frame, no separator), so the transition stream's text is
/// `think` + ` more` + `he` + `llo`. The separate native `reasoning_text` keeps
/// only the reasoning channel, and the envelope carries the oracle's `"1.1"`
/// schema token. This synthetic dataset assigns conversation labels, which
/// must agree with the corresponding per-request record.
#[tokio::test]
async fn outputs_json_response_text_joins_reasoning_and_content_like_the_oracle() {
    let h = AIPerfHarness::new().await;
    let url = start_transition_server();
    let result = h.run(&format!(
        "--model mock-model --tokenizer builtin --url {url} --endpoint-type chat \
         --streaming --request-count 2 --concurrency 1 --workers-max 1 --isl 8 --osl 2 \
         --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
         --export-level raw --ui none"
    ));
    assert!(result.success(), "transition run failed: {}", result.stderr);
    let path = result
        .artifacts
        .find_file("**/outputs.json")
        .expect("outputs.json exported at raw level");
    let outputs: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(outputs["schema_version"], "1.1");
    let rows = outputs["data"].as_array().expect("outputs.data");
    assert_eq!(rows.len(), 2);
    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), 2);
    for row in rows {
        assert_eq!(row["response_text"], "think morehello", "{row}");
        assert_eq!(row["reasoning_text"], "think more", "{row}");
        let record = records
            .iter()
            .find(|record| record["metadata"]["x_request_id"] == row["x_request_id"])
            .expect("outputs row has a matching request record");
        assert_eq!(
            row["conversation_id"],
            record["metadata"]["conversation_id"]
        );
        assert!(
            row["conversation_id"]
                .as_str()
                .is_some_and(|id| !id.is_empty())
        );
    }
}
