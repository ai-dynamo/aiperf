// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spawn the real `aiperf-mock-server` binary on a kernel-assigned port and
//! learn that port from the process itself.
//!
//! Reserving a port in the test (bind `:0`, read it, drop it) and passing it
//! to the child races every other concurrently starting server and client in
//! the shared test executable: the port can be taken in the gap, so the child
//! either fails to bind or, where an engine sets `SO_REUSEPORT`, silently
//! shares the port with an unrelated server that answers some of this test's
//! requests. Instead the child binds `--port 0` and announces the address it
//! bound together with its pid; the harness accepts only the announcement
//! carrying its own child's pid, so the address is owned by the process it
//! spawned.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aiperf_mock_server::listener::parse_listening_announcement;

/// How long a spawned server has to bind and announce its address.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);

/// Combined stdout and stderr of the child, filled for the server's lifetime.
pub type SharedLog = Arc<Mutex<String>>;

/// A spawned server that announced the address it bound. Dropping it kills
/// and reaps the child.
pub struct AnnouncedServer {
    child: Child,
    addr: SocketAddr,
    log: SharedLog,
}

impl AnnouncedServer {
    /// Spawn `--host 127.0.0.1 --port 0 --no-tokenizer` plus `extra_args`.
    pub fn spawn(extra_args: &[&str]) -> Self {
        let mut command = Command::new(crate::binary::mock_server_bin());
        command
            .args(["--host", "127.0.0.1", "--port", "0", "--no-tokenizer"])
            .args(extra_args);
        Self::spawn_command(command)
    }

    /// Spawn `command`, which must bind `--port 0`, and wait until the process
    /// announces its listening address and answers an HTTP request there.
    pub fn spawn_command(mut command: Command) -> Self {
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().expect("spawn aiperf-mock-server");
        let pid = child.id();
        let log: SharedLog = Arc::new(Mutex::new(String::new()));
        let (announce_tx, announce_rx) = channel();
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        collect(stdout, pid, log.clone(), announce_tx.clone());
        collect(stderr, pid, log.clone(), announce_tx);

        let addr = match wait_for_announcement(&mut child, &announce_rx) {
            Ok(addr) => addr,
            Err(reason) => {
                let _ = child.kill();
                let _ = child.wait();
                // Let the readers drain what the process wrote before it ended.
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline {
                    match announce_rx.recv_timeout(Duration::from_millis(50)) {
                        Err(RecvTimeoutError::Disconnected) => break,
                        Ok(_) | Err(RecvTimeoutError::Timeout) => {}
                    }
                }
                let captured = log.lock().expect("server log").clone();
                panic!("mock server pid {pid} {reason}; output:\n{captured}");
            }
        };
        let server = Self { child, addr, log };
        server.wait_until_answering();
        server
    }

    /// The address the spawned process announced it bound.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    // The Linux-gated accessors below are used only by the Linux-only refusal,
    // `--reuse-port` sharing and parent-death suites.

    #[cfg(target_os = "linux")]
    /// The spawned process id.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    #[cfg(target_os = "linux")]
    /// Whether the spawned process is still running.
    pub fn is_running(&mut self) -> bool {
        self.child.try_wait().expect("poll mock server").is_none()
    }

    #[cfg(target_os = "linux")]
    /// SIGKILL the spawned process and reap it, for tests whose subject is
    /// what happens when it dies.
    pub fn kill_and_reap(&mut self) {
        self.child.kill().expect("kill mock server");
        self.child.wait().expect("reap mock server");
    }

    /// Everything the process has written to stdout and stderr so far.
    pub fn log(&self) -> SharedLog {
        self.log.clone()
    }

    /// The listener is bound before it is announced, so connections queue
    /// already; one answered request additionally proves the accept/serve path
    /// is running. Any HTTP status counts: authentication and readiness gates
    /// are the tests' subject, not the harness's.
    fn wait_until_answering(&self) {
        let deadline = Instant::now() + STARTUP_TIMEOUT;
        loop {
            if let Ok(mut stream) = TcpStream::connect(self.addr) {
                let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                // Only the status line is read: --ludicrous-speed keeps the
                // connection alive even for a probe that asks to close.
                if stream
                    .write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
                    .is_ok()
                {
                    let mut head = [0u8; 16];
                    if stream
                        .read(&mut head)
                        .is_ok_and(|n| head[..n].starts_with(b"HTTP/1."))
                    {
                        return;
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "mock server announced {} but never answered: {}",
                self.addr,
                self.log.lock().expect("server log")
            );
            std::thread::sleep(Duration::from_millis(25));
        }
    }
}

impl Drop for AnnouncedServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Append every line of `pipe` to `log` and report this process's
/// announcement. The sender drops when the pipe closes.
fn collect(
    pipe: impl Read + Send + 'static,
    pid: u32,
    log: SharedLog,
    announce: Sender<SocketAddr>,
) {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(pipe);
        // Bytes, not `read_line`: a non-UTF-8 line must not stop the drain and
        // leave the server blocked on a full pipe.
        let mut bytes = Vec::new();
        loop {
            bytes.clear();
            match reader.read_until(b'\n', &mut bytes) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let line = String::from_utf8_lossy(&bytes);
            if let Some(addr) = parse_listening_announcement(&line, pid) {
                let _ = announce.send(addr);
            }
            log.lock().expect("server log").push_str(&line);
        }
    });
}

/// Wait for the announcement, failing early when the process exits first.
fn wait_for_announcement(
    child: &mut Child,
    announce: &Receiver<SocketAddr>,
) -> Result<SocketAddr, String> {
    let deadline = Instant::now() + STARTUP_TIMEOUT;
    loop {
        match announce.recv_timeout(Duration::from_millis(50)) {
            Ok(addr) => return Ok(addr),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                return Err("closed its output without announcing a listener".into());
            }
        }
        if let Some(status) = child.try_wait().expect("poll mock server") {
            return Err(format!("exited before announcing a listener with {status}"));
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "did not announce a listener within {STARTUP_TIMEOUT:?}"
            ));
        }
    }
}
