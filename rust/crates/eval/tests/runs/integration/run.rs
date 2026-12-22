// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native single-trial product integration proofs over real sockets and artifacts.

/// Exercise the actual instruction writer, then model its pre-marker artifact
/// by removing only the new field. Unknown must be observable in published output.
#[tokio::test(flavor = "current_thread")]
async fn instruction_writer_completion_and_historical_unknown_reach_reports() {
    use crate::capture::run_config::EvalRunConfig;
    use aiperf_core::clock::cancellation::RunCancellation;
    use aiperf_eval::runs::reporting::{reader::read_run_dir, write_report};
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    tokio::task::LocalSet::new()
        .run_until(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let model = tokio::task::spawn_local(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    assert!(head.len() < 64 * 1024);
                    head.push(stream.read_u8().await.unwrap());
                }
                let head = String::from_utf8(head).unwrap();
                let length: usize = head
                    .lines()
                    .filter_map(|line| line.split_once(':'))
                    .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                    .unwrap()
                    .1
                    .trim()
                    .parse()
                    .unwrap();
                assert!(length < 1024 * 1024);
                let mut body = vec![0; length];
                stream.read_exact(&mut body).await.unwrap();
                let chunk = json!({
                    "id": "submit", "object": "chat.completion.chunk", "created": 0, "model": "m",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [{
                        "index": 0, "id": "submit-call", "type": "function",
                        "function": {"name": "submit", "arguments": "{}"}
                    }]}, "finish_reason": "tool_calls"}]
                });
                let response = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    response.len(),
                );
                stream.write_all(header.as_bytes()).await.unwrap();
                stream.write_all(response.as_bytes()).await.unwrap();
                stream.shutdown().await.unwrap();
            });
            let config: EvalRunConfig = serde_json::from_value(json!({
                "schema": "aiperf.eval/1",
                "dataset": {"kind": "instruction", "instruction": "Submit."},
                "endpoint_profiles": {"p": {
                    "urls": [format!("http://{address}/v1")], "model": "m", "streaming": true
                }},
                "agent": {"kind": "native", "preset": "echo", "limits": {"model_calls": 2},
                    "sampling": {"temperature": 0.0, "max_output_tokens": 128}}
            }))
            .unwrap();
            let root = tempfile::tempdir().unwrap();
            let output = root.path().join("run");
            let summary = aiperf_eval::runs::run::run(&config, &output, &RunCancellation::new())
                .await
                .unwrap();
            model.await.unwrap();
            assert_eq!(
                summary.stop,
                Some(aiperf_core::model::agent::stop::AgentStopReason::Submitted),
            );
            let path = output.join("trials/p/instruction/rep-0/trial-0/trial.json");
            let original = std::fs::read(&path).unwrap();
            let mut trial: Value = serde_json::from_slice(&original).unwrap();
            assert_eq!(
                trial["completion"],
                json!({
                    "schema": "aiperf.eval.terminal-completion/1", "disposition": "completed"
                }),
            );
            assert_eq!(read_run_dir(&output).unwrap().journal_complete, Some(true));
            write_report(&output).unwrap();
            let report: Value =
                serde_json::from_slice(&std::fs::read(output.join("report.json")).unwrap()).unwrap();
            assert_eq!(report["profiles"]["p"]["complete"], true);
            assert_eq!(report["profiles"]["p"]["completion"], "complete");

            trial.as_object_mut().unwrap().remove("completion");
            std::fs::write(&path, serde_json::to_vec(&trial).unwrap()).unwrap();
            assert_eq!(read_run_dir(&output).unwrap().journal_complete, None);
            write_report(&output).unwrap();
            let report: Value =
                serde_json::from_slice(&std::fs::read(output.join("report.json")).unwrap()).unwrap();
            assert_eq!(report["profiles"]["p"]["complete"], false);
            assert_eq!(report["profiles"]["p"]["completion"], "unknown");
            assert!(
                std::fs::read_to_string(output.join("report.md"))
                    .unwrap()
                    .contains("complete: false (completion unknown)"),
            );
            std::fs::write(path, original).unwrap();
        })
        .await;
}
