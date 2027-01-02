// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inherited pipe validation and real reactor EOF proof.

use aiperf_engine::distributed::transport::connect::probe::take_inherited_pipe_reader;
use aiperf_engine::distributed::transport::connect::wait_for_pipe_eof;
use std::os::fd::{AsRawFd, FromRawFd};
use std::time::Duration;

fn cloexec_pipe() -> std::io::Result<[i32; 2]> {
    let mut fds = [0; 2];
    #[cfg(target_os = "linux")]
    let result = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    #[cfg(not(target_os = "linux"))]
    let result = unsafe { libc::pipe(fds.as_mut_ptr()) };
    if result == -1 {
        return Err(std::io::Error::last_os_error());
    }

    #[cfg(not(target_os = "linux"))]
    for fd in fds {
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } == -1 {
            let error = std::io::Error::last_os_error();
            for owned_fd in fds {
                unsafe {
                    libc::close(owned_fd);
                }
            }
            return Err(error);
        }
    }

    Ok(fds)
}

#[cfg(unix)]
#[tokio::test]
async fn inherited_pipe_requires_reader_and_waits_for_eof_without_blocking() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::inherited_pipe_requires_reader_and_waits_for_eof_without_blocking"
        ),
        &[],
    ) {
        return;
    }
    let fds = cloexec_pipe().expect("create rejected writer fixture");
    unsafe { std::env::set_var("AIPERF_TEST_INHERITED_PIPE", fds[1].to_string()) };
    assert!(take_inherited_pipe_reader("AIPERF_TEST_INHERITED_PIPE").is_err());
    assert!(std::env::var_os("AIPERF_TEST_INHERITED_PIPE").is_none());
    // Prevalidation borrows the rejected writer; both endpoints remain caller-owned.
    let reader = unsafe { std::fs::File::from_raw_fd(fds[0]) };
    let rejected_writer = unsafe { std::fs::File::from_raw_fd(fds[1]) };
    drop(rejected_writer);
    let fds = cloexec_pipe().expect("create valid reader fixture");
    unsafe { std::env::set_var("AIPERF_TEST_INHERITED_PIPE", fds[0].to_string()) };
    let gate = take_inherited_pipe_reader("AIPERF_TEST_INHERITED_PIPE")
        .expect("consume pipe")
        .expect("pipe supplied");
    // SAFETY: fcntl only reads the returned descriptor flags.
    let descriptor_flags = unsafe { libc::fcntl(gate.as_raw_fd(), libc::F_GETFD) };
    let status_flags = unsafe { libc::fcntl(gate.as_raw_fd(), libc::F_GETFL) };
    assert_ne!(descriptor_flags & libc::FD_CLOEXEC, 0);
    assert_ne!(status_flags & libc::O_NONBLOCK, 0);
    let writer = unsafe { std::fs::File::from_raw_fd(fds[1]) };
    drop(writer);
    tokio::time::timeout(Duration::from_millis(200), wait_for_pipe_eof(gate))
        .await
        .expect("EOF wait must be readiness-driven")
        .expect("EOF wait");
    drop(reader);
}
