// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire tests for the multi-process round-robin balancer.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use crate::announced::AnnouncedServer;

/// Block until `GET /health` on `addr` returns HTTP 200, or panic after `timeout`.
fn wait_healthy(addr: SocketAddr, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if http_get(addr, "/health")
            .map(|(status, _)| status == 200)
            .unwrap_or(false)
        {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("balancer at {addr} never became healthy within {timeout:?}");
}

/// `Connection: close` permits reading the HTTP/1.0 response to EOF.
fn http_get(addr: SocketAddr, path: &str) -> std::io::Result<(u16, String)> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    write!(
        stream,
        "GET {path} HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    Ok(parse_response(&raw))
}

fn http_post_json(addr: SocketAddr, path: &str, body: &str) -> std::io::Result<(u16, String)> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    write!(
        stream,
        "POST {path} HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    Ok(parse_response(&raw))
}

fn parse_response(raw: &str) -> (u16, String) {
    let status = raw
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let body = raw.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    (status, body)
}

/// Spawn the balancer on a port it binds and announces itself. The backends
/// share its output and announce their own listeners under their own pids, so
/// the announced address is the balancer's front port.
fn spawn_balancer(processes: usize) -> (AnnouncedServer, SocketAddr) {
    let processes = processes.to_string();
    let server = AnnouncedServer::spawn(&["--processes", &processes, "--fast"]);
    let addr = server.addr();
    wait_healthy(addr, Duration::from_secs(30));
    (server, addr)
}

#[test]
fn balancer_serves_health_and_chat_through_one_port() {
    let (_server, addr) = spawn_balancer(3);

    let (status, body) = http_get(addr, "/health").unwrap();
    assert_eq!(status, 200, "health status");
    assert!(body.contains("healthy"), "health body: {body}");

    let payload =
        r#"{"model":"mock-model","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#;
    for i in 0..30 {
        let (status, body) = http_post_json(addr, "/v1/chat/completions", payload)
            .unwrap_or_else(|e| panic!("request {i} failed: {e}"));
        assert_eq!(status, 200, "request {i} status; body={body}");
        assert!(
            body.contains("chat.completion"),
            "request {i} body missing completion object: {body}"
        );
    }
}

#[test]
fn balancer_distributes_connections_across_backends() {
    let (_server, addr) = spawn_balancer(4);
    let payload =
        r#"{"model":"mock-model","messages":[{"role":"user","content":"x"}],"max_tokens":2}"#;

    let mut handles = Vec::new();
    for _ in 0..64 {
        let payload = payload.to_string();
        handles.push(std::thread::spawn(move || {
            http_post_json(addr, "/v1/chat/completions", &payload).map(|(s, _)| s)
        }));
    }
    let mut ok = 0usize;
    for h in handles {
        if matches!(h.join().unwrap(), Ok(200)) {
            ok += 1;
        }
    }
    assert_eq!(
        ok, 64,
        "all 64 concurrent requests should succeed through the balancer"
    );
}

#[test]
fn single_process_serves_directly() {
    let (_server, addr) = spawn_balancer(1);
    let (status, _) = http_get(addr, "/health").unwrap();
    assert_eq!(status, 200);
}

#[cfg(target_os = "linux")]
mod parent_death {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    use super::*;

    struct Subreaper(i32);

    impl Subreaper {
        fn install() -> Self {
            let mut previous = 0_i32;
            // SAFETY: PR_GET_CHILD_SUBREAPER writes to a valid stack integer.
            assert_eq!(
                unsafe { libc::prctl(libc::PR_GET_CHILD_SUBREAPER, &mut previous as *mut i32) },
                0,
                "read child-subreaper setting: {}",
                std::io::Error::last_os_error()
            );
            // SAFETY: PR_SET_CHILD_SUBREAPER takes an integer, not a pointer.
            assert_eq!(
                unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1) },
                0,
                "set child-subreaper setting: {}",
                std::io::Error::last_os_error()
            );
            Self(previous)
        }
    }

    impl Drop for Subreaper {
        fn drop(&mut self) {
            // SAFETY: restore this isolated test process's previous setting.
            let _ = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, self.0) };
        }
    }

    struct Backend {
        pid: i32,
        start: u64,
        fd: OwnedFd,
    }

    impl Backend {
        fn pin(pid: u32, expected_parent: u32) -> Self {
            let before = process_parent_start(pid);
            assert_eq!(before.0, expected_parent as i32);
            assert_ne!(before.2, 'Z', "backend {pid} was already a zombie at pin");
            // SAFETY: pidfd_open takes an integer PID and zero flags.
            let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
            assert!(
                fd >= 0,
                "pidfd_open({pid}): {}",
                std::io::Error::last_os_error()
            );
            // SAFETY: a successful pidfd_open returned this new descriptor.
            let fd = unsafe { OwnedFd::from_raw_fd(i32::try_from(fd).unwrap()) };
            let after = process_parent_start(pid);
            // Compare only the stable identity: a healthy backend legitimately
            // moves between running and sleeping while the pidfd is opened.
            assert_eq!(
                (before.0, before.1),
                (after.0, after.1),
                "backend PID {pid} changed while pinning"
            );
            assert_ne!(after.2, 'Z', "backend {pid} exited while pinning");
            Self {
                pid: i32::try_from(pid).unwrap(),
                start: before.1,
                fd,
            }
        }

        fn assert_live_before_parent_kill(&self, expected_parent: u32) {
            let (parent, start, state) = process_parent_start(self.pid as u32);
            assert_eq!(parent, expected_parent as i32, "backend parent changed");
            assert_eq!(start, self.start, "backend PID was recycled");
            assert_ne!(
                state, 'Z',
                "backend {} exited before the intended parent kill; not a guard verdict",
                self.pid
            );
        }

        fn wait_for_sigkill(&self) {
            let mut descriptor = libc::pollfd {
                fd: self.fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            loop {
                // SAFETY: descriptor points to one initialized pollfd.
                let result = unsafe { libc::poll(&mut descriptor, 1, 10_000) };
                if result > 0 {
                    break;
                }
                assert!(result != 0, "backend {} did not exit", self.pid);
                let error = std::io::Error::last_os_error();
                assert_eq!(
                    error.kind(),
                    std::io::ErrorKind::Interrupted,
                    "poll backend {}: {error}",
                    self.pid
                );
            }
            let status = loop {
                let mut status = 0;
                // SAFETY: reap only this exact adopted backend PID.
                let result = unsafe { libc::waitpid(self.pid, &mut status, 0) };
                if result == self.pid {
                    break status;
                }
                let error = std::io::Error::last_os_error();
                if error.kind() != std::io::ErrorKind::Interrupted {
                    panic!(
                        "backend {} exited before the guard verdict was observable: {error}",
                        self.pid
                    );
                }
            };
            assert!(
                libc::WIFSIGNALED(status),
                "backend {} exited without SIGKILL before the guard verdict: {status:#x}",
                self.pid
            );
            assert_eq!(libc::WTERMSIG(status), libc::SIGKILL);
        }
    }

    impl Drop for Backend {
        fn drop(&mut self) {
            // SAFETY: the pidfd cannot retarget a recycled PID on cleanup.
            let _ = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    self.fd.as_raw_fd(),
                    libc::SIGKILL,
                    std::ptr::null::<libc::siginfo_t>(),
                    0,
                )
            };
            let mut status = 0;
            // Best-effort only; the explicit success path performs the bound.
            let _ = unsafe { libc::waitpid(self.pid, &mut status, libc::WNOHANG) };
        }
    }

    fn process_parent_start(pid: u32) -> (i32, u64, char) {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .unwrap_or_else(|error| panic!("backend {pid} is not live: {error}"));
        let (_, tail) = stat.rsplit_once(')').expect("process comm terminator");
        let fields: Vec<_> = tail.split_whitespace().collect();
        assert!(fields.len() > 19, "short process stat for {pid}");
        let state = fields[0]
            .chars()
            .next()
            .expect("backend process state is missing");
        (
            fields[1].parse().unwrap(),
            fields[19].parse().unwrap(),
            state,
        )
    }

    fn direct_children(pid: u32) -> Vec<u32> {
        std::fs::read_to_string(format!("/proc/{pid}/task/{pid}/children"))
            .expect("read balancer children")
            .split_whitespace()
            .map(|pid| pid.parse().unwrap())
            .collect()
    }

    #[test]
    fn healthy_balancer_backends_die_with_their_parent() {
        const TEST: &str = concat!(
            module_path!(),
            "::",
            stringify!(healthy_balancer_backends_die_with_their_parent)
        );
        if crate::isolation::ran_in_child(TEST, &[]) {
            return;
        }
        let _subreaper = Subreaper::install();
        let (mut server, _addr) = spawn_balancer(2);
        let pids = direct_children(server.pid());
        assert_eq!(pids.len(), 2, "expected two healthy backend children");
        let backends: Vec<_> = pids
            .into_iter()
            .map(|pid| Backend::pin(pid, server.pid()))
            .collect();
        for backend in &backends {
            backend.assert_live_before_parent_kill(server.pid());
        }

        server.kill_and_reap();
        for backend in backends {
            backend.wait_for_sigkill();
        }
    }
}
