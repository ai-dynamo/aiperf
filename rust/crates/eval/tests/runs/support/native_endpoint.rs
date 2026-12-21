// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Independent SSE score fixture for the real native client.

use serde_json::Value;
use std::sync::Arc;

// Test-only independent endpoint: the model calls bash once, then submit.
// Alpha fixes the fake task, beta deliberately writes a wrong answer.
pub(crate) struct SubmitGate {
    arrived: std::sync::atomic::AtomicUsize,
    ready: tokio::sync::Notify,
    release: tokio::sync::Semaphore,
}

#[allow(
    dead_code,
    reason = "Unit consumers deliberately use only the ungated endpoint."
)]
impl SubmitGate {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            arrived: std::sync::atomic::AtomicUsize::new(0),
            ready: tokio::sync::Notify::new(),
            release: tokio::sync::Semaphore::new(0),
        })
    }

    pub(crate) async fn wait_for(&self, count: usize) {
        loop {
            let ready = self.ready.notified();
            tokio::pin!(ready);
            ready.as_mut().enable();
            if self.arrived.load(std::sync::atomic::Ordering::Acquire) >= count {
                return;
            }
            ready.await;
        }
    }

    pub(crate) fn release(&self, count: usize) {
        self.release.add_permits(count);
    }

    /// Best-effort gate snapshot for timeout diagnostics.
    pub(crate) fn diagnostic_state(&self) -> String {
        format!(
            "arrivals={} available_permits={}",
            self.arrived.load(std::sync::atomic::Ordering::Acquire),
            self.release.available_permits()
        )
    }

    async fn hold(&self) {
        self.arrived
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        self.ready.notify_waiters();
        self.release.acquire().await.unwrap().forget();
    }
}

pub(crate) async fn score_endpoint(
    gate: Option<Arc<SubmitGate>>,
) -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("http://{}/v1", listener.local_addr().expect("address"));
    // Tool-call ids are session-unique on a real endpoint (the trajectory
    // fold refuses a reused declaration), and the shell presets' submit
    // double-confirm means a trial can submit more than once: mint a fresh
    // id per response instead of repeating a fixed one.
    let call_ids = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let server = tokio::spawn(async move {
        let mut connections = tokio::task::JoinSet::new();
        loop {
            let (mut socket, _) = tokio::select! {
                accepted = listener.accept() => accepted.expect("accept"),
                // Reap finished connections and propagate a failed connection
                // task through the server handle; a panicked handler must not
                // vanish into the JoinSet while the suite keeps awaiting it.
                joined = connections.join_next(), if !connections.is_empty() => {
                    if let Some(Err(error)) = joined {
                        match error.try_into_panic() {
                            Ok(payload) => std::panic::resume_unwind(payload),
                            Err(join_error) => {
                                panic!("score endpoint connection task failed: {join_error}")
                            }
                        }
                    }
                    continue;
                }
            };
            let call_ids = call_ids.clone();
            let gate = gate.clone();
            connections.spawn(async move {
                let mut bytes = Vec::new();
                let header_end = loop {
                    let mut buffer = [0; 4096];
                    let size = socket.read(&mut buffer).await.expect("read headers");
                    if size == 0 {
                        return;
                    }
                    bytes.extend_from_slice(&buffer[..size]);
                    if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                        break end + 4;
                    }
                };
                let headers = std::str::from_utf8(&bytes[..header_end]).expect("headers");
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().expect("length"))
                    })
                    .expect("content length");
                while bytes.len() < header_end + length {
                    let mut buffer = [0; 4096];
                    let size = socket.read(&mut buffer).await.expect("read body");
                    if size == 0 {
                        return;
                    }
                    bytes.extend_from_slice(&buffer[..size]);
                }
                let request: Value =
                    serde_json::from_slice(&bytes[header_end..header_end + length]).expect("body");
                let messages = request["messages"].as_array().expect("messages");
                let submitted = messages.iter().any(|message| message["role"] == "tool");
                let ordinal = call_ids.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if submitted && let Some(gate) = &gate {
                    gate.hold().await;
                }
                let (name, arguments) = if submitted {
                    ("submit", "{}".to_owned())
                } else {
                    let answer = if request["messages"].to_string().contains("fix beta") {
                        "0"
                    } else {
                        "42"
                    };
                    (
                        "bash",
                        serde_json::json!({"command": format!("write answer.txt {answer}")})
                            .to_string(),
                    )
                };
                let call_id = format!("score-{name}-{ordinal}");
                let chunk = serde_json::json!({
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [{
                                "index": 0,
                                "id": call_id,
                                "type": "function",
                                "function": {"name": name, "arguments": arguments}
                            }]
                        },
                        "finish_reason": null
                    }]
                });
                let finish = serde_json::json!({
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
                });
                let usage = serde_json::json!({
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 10,
                        "prompt_tokens_details": {"cached_tokens": 3},
                        "completion_tokens": 2,
                        "total_tokens": 12
                    }
                });
                let body =
                    format!("data: {chunk}\n\ndata: {finish}\n\ndata: {usage}\n\ndata: [DONE]\n\n");
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                     content-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                socket.write_all(head.as_bytes()).await.expect("headers");
                socket.write_all(body.as_bytes()).await.expect("body");
                socket.shutdown().await.expect("shutdown");
            });
        }
    });
    (url, server)
}
