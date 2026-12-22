// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native inherited file-descriptor console sink proofs.

use std::io::{self, Write};

use aiperf::logging::probe_bounded_console_sink;

#[cfg(target_os = "linux")]
#[test]
fn child_sink_redirected_file_shares_offset_and_preserves_append() {
    use std::io::{Read, Seek, SeekFrom};
    use std::os::fd::AsRawFd;
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"parent\n").unwrap();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut sink =
        probe_bounded_console_sink(file.as_raw_fd(), std::sync::Arc::clone(&stop), None).unwrap();
    sink.write_all(b"child\n").unwrap();
    file.write_all(b"summary\n").unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut result = String::new();
    file.read_to_string(&mut result).unwrap();
    assert_eq!(result, "parent\nchild\nsummary\n");
    // SAFETY: file owns a live fd; adding O_APPEND tests inherited >> semantics.
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    assert_eq!(
        unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFL, flags | libc::O_APPEND) },
        0
    );
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut sink = probe_bounded_console_sink(file.as_raw_fd(), stop, None).unwrap();
    sink.write_all(b"append\n").unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    result.clear();
    file.read_to_string(&mut result).unwrap();
    assert_eq!(result, "parent\nchild\nsummary\nappend\n");
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn child_sink_stalled_pipe_is_bounded_and_does_not_change_inherited_flags() {
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut fds = [0; 2];
    // SAFETY: pipe2 initializes these two owned descriptors; CLOEXEC is atomic.
    assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
    // SAFETY: each successful pipe2 descriptor is adopted exactly once.
    let read = unsafe { std::fs::File::from_raw_fd(fds[0]) };
    let write = unsafe { std::fs::File::from_raw_fd(fds[1]) };
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let mut sink = probe_bounded_console_sink(
        write.as_raw_fd(),
        std::sync::Arc::clone(&stop),
        Some(std::time::Duration::from_millis(20)),
    )
    .unwrap();
    // SAFETY: write owns a live descriptor, queried without mutation.
    assert_eq!(
        unsafe { libc::fcntl(write.as_raw_fd(), libc::F_GETFL) } & libc::O_NONBLOCK,
        0
    );
    let chunk = [b'x'; 4096];
    loop {
        match sink.write(&chunk) {
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
            Err(error) => panic!("fill pipe: {error}"),
        }
    }
    let started = std::time::Instant::now();
    assert_eq!(
        sink.write_all(b"record").unwrap_err().kind(),
        io::ErrorKind::TimedOut
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(1));
    stop.store(true, Ordering::Release);
    assert_eq!(
        sink.write_all(b"late record").unwrap_err().kind(),
        io::ErrorKind::TimedOut
    );
    drop(read);
}
