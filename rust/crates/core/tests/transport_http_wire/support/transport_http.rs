// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spawns the workspace `aiperf-mock-server` binary for integration tests.
//!
//! Shared helper for the `transport_http_*` suites.

use std::path::PathBuf;
use std::process::Stdio;

use tokio::net::TcpStream;
use tokio::process::{Child, Command};

pub struct MockServer {
    child: Child,
    pub base_url: String,
}

fn binary() -> PathBuf {
    if let Some(path) = std::env::var_os("AIPERF_MOCK_RS_BIN") {
        return PathBuf::from(path);
    }

    let binary_name = format!("aiperf-mock-server{}", std::env::consts::EXE_SUFFIX);
    if let Ok(current_exe) = std::env::current_exe()
        && let Some(profile_dir) = current_exe.parent().and_then(|deps_dir| deps_dir.parent())
    {
        let candidate = profile_dir.join(&binary_name);
        if candidate.is_file() {
            return candidate;
        }
    }

    // From the `aiperf-core` crate to the workspace root.
    let target_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target");
    for profile in ["debug", "release"] {
        let candidate = target_dir.join(profile).join(&binary_name);
        if candidate.is_file() {
            return candidate;
        }
    }

    PathBuf::from(binary_name)
}

impl MockServer {
    /// Spawn the mock on an ephemeral port with `extra_args`. Returns `None`
    /// (and prints a skip note) if the binary can't be launched.
    /// `--no-tokenizer` is always passed so the server starts fast and offline
    /// (no HF download).
    ///
    /// The port is **not** chosen here. Asking the OS for a free port, closing
    /// it, and handing the number to a child is a time-of-check/time-of-use
    /// race, and the mock binds with `SO_REUSEPORT`, so two tests racing in the
    /// same window can both own one port and the kernel then spreads their
    /// connections across two servers — one of which belongs to another test
    /// and disappears when that test ends. `--port 0` lets the kernel assign a
    /// port nothing else holds, and the server announces what it bound.
    pub async fn spawn(extra_args: &[&str]) -> Option<MockServer> {
        let bin = binary();
        let mut cmd = Command::new(&bin);
        cmd.arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg("0")
            .arg("--no-tokenizer")
            // Pin the announcement: the port is read from an INFO line, and
            // `AIPERF_MOCK_LOG` can raise the filter above it while
            // `CLICOLOR_FORCE` splits the `addr=` field across style escapes.
            // Either would leave this helper waiting for a line that will
            // never arrive, and skipping every test that uses it.
            .arg("--log-level")
            .arg("info")
            .env_remove("AIPERF_MOCK_LOG")
            .env_remove("MOCK_SERVER_LOG_LEVEL")
            .env_remove("CLICOLOR_FORCE")
            .args(extra_args)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                eprintln!(
                    "SKIP: cannot launch {}: {e} (set AIPERF_MOCK_RS_BIN)",
                    bin.display()
                );
                return None;
            }
        };
        let stdout = child.stdout.take()?;
        // Keep draining stdout after the port is known: dropping the read end
        // would break the server's next log write.
        let (announce_tx, announce_rx) = tokio::sync::oneshot::channel();
        tokio::task::spawn_local(async move {
            use tokio::io::AsyncBufReadExt as _;
            let mut lines = tokio::io::BufReader::new(stdout).lines();
            let mut announce_tx = Some(announce_tx);
            while let Ok(Some(line)) = lines.next_line().await {
                let Some(sender) = announce_tx.take() else {
                    continue;
                };
                match listening_port(&line) {
                    Some(port) => {
                        let _ = sender.send(port);
                    }
                    None => announce_tx = Some(sender),
                }
            }
        });
        let port = match tokio::time::timeout(std::time::Duration::from_secs(30), announce_rx).await
        {
            Ok(Ok(port)) => port,
            _ => {
                eprintln!("SKIP: mock server did not announce a listening port");
                let _ = child.start_kill();
                return None;
            }
        };
        let base_url = format!("http://127.0.0.1:{port}");
        for _ in 0..250 {
            if TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
                return Some(MockServer { child, base_url });
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        eprintln!("SKIP: mock server did not become ready on port {port}");
        let _ = child.start_kill();
        None
    }
}

/// The port from the server's `Listening addr=127.0.0.1:<port>` line.
///
/// Matched on the whole phrase, not just `addr=`: the TLS, gRPC and balancer
/// listeners log their own `addr=` too, and those can be emitted before the
/// HTTP one is bound (with `--port 0` they would even render port `0`). A line
/// that is not this announcement, or that announces port 0, is not the answer.
fn listening_port(line: &str) -> Option<u16> {
    if !line.contains(" Listening ") {
        return None;
    }
    let rest = line.split("addr=").nth(1)?;
    let authority = rest.split_whitespace().next()?;
    let port: u16 = authority.rsplit(':').next()?.trim().parse().ok()?;
    (port != 0).then_some(port)
}

impl Drop for MockServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

/// Run `fut` on a fresh current-thread runtime and `LocalSet`.
pub fn run_local<F: std::future::Future>(fut: F) -> F::Output {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    local.block_on(&rt, fut)
}

/// Build a streaming chat-completions request body.
pub fn chat_body(model: &str) -> bytes::Bytes {
    bytes::Bytes::from(
        serde_json::to_vec(&serde_json::json!({
            "model": model,
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hello"}],
        }))
        .unwrap(),
    )
}
