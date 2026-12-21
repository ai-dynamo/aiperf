// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared bounded no-follow reader fails closed.

use aiperf_core::fsio::artifact_file::BoundedReadError;
use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
use aiperf_core::fsio::artifact_file::read_open_file_bounded;
use aiperf_core::fsio::artifact_file::read_stream_bounded;

#[test]
fn reads_a_regular_file_at_and_under_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a");
    std::fs::write(&path, b"abcd").unwrap();
    assert_eq!(read_no_follow_bounded(&path, 4).unwrap(), b"abcd");
    assert_eq!(read_no_follow_bounded(&path, 10).unwrap(), b"abcd");
}

#[test]
fn refuses_one_byte_over_the_limit_without_truncating() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a");
    std::fs::write(&path, b"abcde").unwrap();
    assert!(matches!(
        read_no_follow_bounded(&path, 4),
        Err(BoundedReadError::TooLarge {
            limit: 4,
            actual: Some(5)
        })
    ));
}

#[test]
fn refuses_a_missing_file_and_a_directory() {
    let dir = tempfile::tempdir().unwrap();
    assert!(matches!(
        read_no_follow_bounded(&dir.path().join("nope"), 4),
        Err(BoundedReadError::Open(_))
    ));
    assert!(matches!(
        read_no_follow_bounded(dir.path(), 4),
        Err(BoundedReadError::Open(_))
    ));
}

#[cfg(unix)]
#[test]
fn refuses_a_symlink_and_does_not_block_on_a_fifo() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target");
    std::fs::write(&target, b"abcd").unwrap();
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert!(matches!(
        read_no_follow_bounded(&link, 16),
        Err(BoundedReadError::Open(_))
    ));
    let fifo = dir.path().join("fifo");
    let name = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    assert!(matches!(
        read_no_follow_bounded(&fifo, 16),
        Err(BoundedReadError::Open(_))
    ));
}

#[test]
fn a_file_grown_before_the_read_is_a_consistent_snapshot_or_oversize() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a");
    std::fs::write(&path, b"abcd").unwrap();
    let file = std::fs::File::open(&path).unwrap();
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"ef")
        .unwrap();
    // The length is observed once, at read time: no torn snapshot is possible
    // here, and the limit still applies to the grown length.
    assert!(matches!(
        read_open_file_bounded(file.try_clone().unwrap(), 5),
        Err(BoundedReadError::TooLarge {
            limit: 5,
            actual: Some(6)
        })
    ));
    assert_eq!(read_open_file_bounded(file, 16).unwrap(), b"abcdef");
}

/// A file whose stat length disagrees with the bytes it actually yields is
/// refused as [`BoundedReadError::SizeChanged`], never returned as a torn
/// snapshot.
///
/// `/proc/self/status` reports a stat length of zero while still yielding
/// bytes, so this reaches the changed-size refusal deterministically instead of
/// racing a concurrent writer.
#[cfg(target_os = "linux")]
#[test]
fn refuses_a_file_whose_length_disagrees_with_the_bytes_it_yields() {
    let path = std::path::Path::new("/proc/self/status");
    assert!(matches!(
        read_no_follow_bounded(path, 4096),
        Err(BoundedReadError::SizeChanged)
    ));
}

#[test]
fn stream_read_accepts_a_regular_file_at_and_under_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a");
    std::fs::write(&path, b"abcd").unwrap();
    assert_eq!(read_stream_bounded(&path, 4).unwrap(), b"abcd");
    assert_eq!(read_stream_bounded(&path, 10).unwrap(), b"abcd");
}

/// An oversized regular file is refused before any byte is read, and the error
/// names both the observed size and the limit so the message can say what the
/// user actually pointed at.
#[test]
fn stream_read_refuses_an_oversized_regular_file_naming_its_size() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a");
    std::fs::write(&path, b"abcde").unwrap();
    let error = read_stream_bounded(&path, 4).expect_err("five bytes over a four-byte cap");
    assert!(matches!(
        error,
        BoundedReadError::TooLarge {
            limit: 4,
            actual: Some(5)
        }
    ));
    assert_eq!(
        error.to_string(),
        "artifact is 5 bytes, over the 4-byte limit"
    );
}

#[cfg(unix)]
#[test]
fn stream_read_accepts_a_symlink_to_a_regular_file() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target");
    std::fs::write(&target, b"abcd").unwrap();
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert_eq!(read_stream_bounded(&link, 16).unwrap(), b"abcd");
}

/// The workflow the no-follow reader would refuse: `aiperf compare <(cmd) <(cmd)`
/// hands the command a FIFO. It must be read normally, because it has no size
/// to refuse up front.
#[cfg(unix)]
#[test]
fn stream_read_accepts_a_fifo() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let fifo = dir.path().join("fifo");
    let name = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let writer_path = fifo.clone();
    let writer = std::thread::spawn(move || {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(&writer_path)
            .unwrap();
        file.write_all(b"abcd").unwrap();
    });
    assert_eq!(read_stream_bounded(&fifo, 16).unwrap(), b"abcd");
    writer.join().unwrap();
}

/// A FIFO that yields more than the cap is refused during the read; its size is
/// unknowable up front, so the error carries the limit without an actual size.
#[cfg(unix)]
#[test]
fn stream_read_refuses_a_fifo_over_the_cap() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let fifo = dir.path().join("fifo");
    let name = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let writer_path = fifo.clone();
    let writer = std::thread::spawn(move || {
        let Ok(mut file) = std::fs::OpenOptions::new().write(true).open(&writer_path) else {
            // The reader refused and closed; a broken pipe is the expected end.
            return;
        };
        let _ = file.write_all(b"abcdef");
    });
    assert!(matches!(
        read_stream_bounded(&fifo, 4),
        Err(BoundedReadError::TooLarge {
            limit: 4,
            actual: None
        })
    ));
    writer.join().unwrap();
}
