// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual interruptible reader, descendant-held bridge and no-follow FIFO proofs.

use crate::model::wire::execution_error::EvalExecutionError;
use aiperf_core::clock::Clock;
use aiperf_eval::docker::process_probe::{
    InterruptiblePipe, StreamCapture, check_config_headers, exchange,
};
use std::thread;
use std::{
    io::{self, Read},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

#[test]
fn cancelled_nonblocking_reader_stops_even_when_pipe_never_closes() {
    struct NeverReady;
    impl Read for NeverReady {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::ErrorKind::WouldBlock.into())
        }
    }
    let cancelled = Arc::new(AtomicBool::new(false));
    let worker_cancelled = cancelled.clone();
    let worker = thread::spawn(move || {
        let mut reader = InterruptiblePipe::new(NeverReady, worker_cancelled);
        let mut byte = [0];
        reader.read_exact(&mut byte)
    });
    thread::sleep(Duration::from_millis(30));
    cancelled.store(true, Ordering::Release);
    assert_eq!(
        worker
            .join()
            .expect("reader thread joined")
            .unwrap_err()
            .kind(),
        io::ErrorKind::BrokenPipe
    );
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn descendant_retaining_stdout_cannot_block_bridge_shutdown() {
    use std::os::unix::fs::PermissionsExt;

    let temporary = tempfile::tempdir().expect("create shim root");
    let shim = temporary.path().join("docker-shim");
    std::fs::write(&shim, "#!/bin/sh\nsleep 60 &\nwait\n").expect("write shim");
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755))
        .expect("make shim executable");
    let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
    let deadline = clock.now_ns().saturating_add(100_000_000);
    let start = std::time::Instant::now();
    let result = exchange(
        &clock,
        Some(deadline),
        Some(Duration::from_millis(100)),
        "GET",
        "/_ping",
        &[],
        false,
        StreamCapture::Discard,
        shim.to_str().expect("UTF-8 shim path"),
    );
    assert!(matches!(result, Err(EvalExecutionError::Timeout { .. })));
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "descendant-held pipe must not keep the reader joined indefinitely"
    );
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn rejects_fifo_and_symlink_config_without_waiting_for_a_writer() {
    use std::os::unix::ffi::OsStrExt;

    let temporary = tempfile::tempdir().expect("create Docker config root");
    let fifo = temporary.path().join("config.json");
    let path = std::ffi::CString::new(fifo.as_os_str().as_bytes()).expect("FIFO path");
    // SAFETY: the nul-terminated path remains live and this test owns its directory.
    assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
    let start = std::time::Instant::now();
    assert!(check_config_headers(&fifo).is_err());
    let symlink = temporary.path().join("linked-config.json");
    std::os::unix::fs::symlink(&fifo, &symlink).expect("link to FIFO");
    assert!(check_config_headers(&symlink).is_err());
    assert!(start.elapsed() < Duration::from_secs(3));

    let regular = temporary.path().join("regular-config.json");
    std::fs::write(&regular, b"{}").expect("write ordinary Docker config");
    assert!(check_config_headers(&regular).is_ok());
    std::fs::write(&regular, br#"{"HttpHeaders":{"X-Test":"value"}}"#)
        .expect("write configured header");
    assert!(matches!(
        check_config_headers(&regular),
        Err(EvalExecutionError::UnsupportedEnforcement(_))
    ));
}
