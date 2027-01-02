// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linux-only ownership checks for a refused connection whose peer stays open.

use std::io::Write;
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

/// A FIN proves only SHUT_WR, not release of the task/socket. Match the exact
/// connection's inode against this server process's descriptors instead.
fn owns_connection(pid: u32, addr: SocketAddr, peer: SocketAddr) -> bool {
    let local = format!("0100007F:{:04X}", addr.port());
    let remote = format!("0100007F:{:04X}", peer.port());
    let table = std::fs::read_to_string(format!("/proc/{pid}/net/tcp"))
        .expect("read owned server TCP table");
    let inode = table.lines().skip(1).find_map(|line| {
        let fields: Vec<_> = line.split_whitespace().collect();
        (fields.get(1) == Some(&local.as_str()) && fields.get(2) == Some(&remote.as_str()))
            .then(|| fields[9])
    });
    let Some(inode) = inode else { return false };
    let socket = format!("socket:[{inode}]");
    std::fs::read_dir(format!("/proc/{pid}/fd"))
        .expect("list owned server descriptors")
        .any(|entry| {
            let entry = entry.expect("read owned server descriptor entry");
            match std::fs::read_link(entry.path()) {
                Ok(target) => target.as_os_str() == socket.as_str(),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
                Err(error) => panic!("read owned server descriptor link: {error}"),
            }
        })
}

/// A writer started before reading the response and stopped only after socket
/// release. Waiting for the first successful write makes the trickle non-vacuous.
/// RAII cleanup also stops/joins it if a response or ownership assertion panics.
pub struct TrickleWriter {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl TrickleWriter {
    pub fn start(peer: &TcpStream) -> Self {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, mpsc};

        let mut peer = peer.try_clone().expect("clone trickle writer socket");
        peer.set_write_timeout(Some(Duration::from_millis(100)))
            .expect("trickle write timeout");
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let thread = std::thread::spawn(move || {
            let mut first = true;
            while !thread_stop.load(Ordering::Relaxed) {
                let written = peer.write_all(b"x").is_ok();
                if first {
                    let _ = ready_tx.send(written);
                    first = false;
                }
                if !written {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        let writer = Self {
            stop,
            thread: Some(thread),
        };
        assert!(
            ready_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("trickle writer startup"),
            "trickle writer must send before response reading"
        );
        writer
    }
}

impl Drop for TrickleWriter {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Keep the peer's write half open until the server releases the exact socket.
/// Any trickle writer must remain active until this returns. The five-second
/// limit is a defensive watchdog, not a performance assertion.
pub fn assert_released(pid: u32, addr: SocketAddr, peer: &TcpStream) {
    let peer_addr = peer.local_addr().expect("peer address");
    let deadline = Instant::now() + Duration::from_secs(5);
    while owns_connection(pid, addr, peer_addr) {
        assert!(Instant::now() < deadline, "server retained refused socket");
        std::thread::sleep(Duration::from_millis(10));
    }
}
