// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared bounded symlink-following reader, exercised through its public
//! entry point: a legitimate symlink leaf is followed, and every other target
//! (dangling, loop, directory, device, oversized, FIFO) is refused.

use aiperf_core::fsio::artifact_file::BoundedReadError;
use aiperf_core::fsio::artifact_file::read_regular_following_bounded;

#[cfg(unix)]
fn symlink_file(target: &std::path::Path, link: &std::path::Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

#[cfg(windows)]
fn symlink_file(target: &std::path::Path, link: &std::path::Path) {
    std::os::windows::fs::symlink_file(target, link).unwrap();
}

#[cfg(unix)]
fn symlink_dir(target: &std::path::Path, link: &std::path::Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

#[cfg(windows)]
fn symlink_dir(target: &std::path::Path, link: &std::path::Path) {
    std::os::windows::fs::symlink_dir(target, link).unwrap();
}

#[test]
fn reads_a_regular_file_at_and_under_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a");
    std::fs::write(&path, b"abcd").unwrap();
    assert_eq!(read_regular_following_bounded(&path, 4).unwrap(), b"abcd");
    assert_eq!(read_regular_following_bounded(&path, 10).unwrap(), b"abcd");
}

#[test]
fn refuses_a_missing_file_and_a_directory() {
    let dir = tempfile::tempdir().unwrap();
    assert!(matches!(
        read_regular_following_bounded(&dir.path().join("nope"), 4),
        Err(BoundedReadError::Open(_))
    ));
    assert!(matches!(
        read_regular_following_bounded(dir.path(), 4),
        Err(BoundedReadError::Open(_))
    ));
}

#[cfg(any(unix, windows))]
#[test]
fn follows_a_relative_symlink_to_a_regular_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("target.pem"), b"trusted").unwrap();
    let link = dir.path().join("0123abcd.0");
    symlink_file(std::path::Path::new("target.pem"), &link);
    assert_eq!(
        read_regular_following_bounded(&link, 1024).unwrap(),
        b"trusted"
    );
}

#[cfg(any(unix, windows))]
#[test]
fn follows_a_symlink_chain() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("target.pem"), b"trusted").unwrap();
    let first = dir.path().join("first.link");
    symlink_file(std::path::Path::new("target.pem"), &first);
    let second = dir.path().join("second.link");
    symlink_file(std::path::Path::new("first.link"), &second);
    assert_eq!(
        read_regular_following_bounded(&second, 1024).unwrap(),
        b"trusted"
    );
}

#[cfg(any(unix, windows))]
#[test]
fn refuses_a_dangling_symlink() {
    let dir = tempfile::tempdir().unwrap();
    let link = dir.path().join("dangling.pem");
    symlink_file(std::path::Path::new("missing.pem"), &link);
    assert!(matches!(
        read_regular_following_bounded(&link, 1024),
        Err(BoundedReadError::Open(_))
    ));
}

#[cfg(any(unix, windows))]
#[test]
fn refuses_a_symlink_loop() {
    let dir = tempfile::tempdir().unwrap();
    let link = dir.path().join("loop.pem");
    symlink_file(&link, &link);
    assert!(matches!(
        read_regular_following_bounded(&link, 1024),
        Err(BoundedReadError::Open(_))
    ));
}

#[cfg(any(unix, windows))]
#[test]
fn refuses_a_symlink_to_a_directory() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("images");
    std::fs::create_dir(&target).unwrap();
    let link = dir.path().join("images.link");
    symlink_dir(&target, &link);
    assert!(matches!(
        read_regular_following_bounded(&link, 1024),
        Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::InvalidData
    ));
}

#[cfg(any(unix, windows))]
#[test]
fn refuses_an_oversized_symlink_target_before_reading() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("large.pem"), vec![b'x'; 2048]).unwrap();
    let link = dir.path().join("0123abcd.0");
    symlink_file(std::path::Path::new("large.pem"), &link);
    assert!(matches!(
        read_regular_following_bounded(&link, 1024),
        Err(BoundedReadError::TooLarge {
            limit: 1024,
            actual: Some(2048)
        })
    ));
}

#[cfg(unix)]
#[test]
fn refuses_a_symlink_to_a_character_device() {
    let dir = tempfile::tempdir().unwrap();
    let link = dir.path().join("device.pem");
    symlink_file(std::path::Path::new("/dev/null"), &link);
    assert!(matches!(
        read_regular_following_bounded(&link, 1024),
        Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::InvalidData
    ));
}

#[cfg(unix)]
#[test]
fn refuses_a_writerless_fifo_and_a_symlink_to_it_without_blocking() {
    let dir = tempfile::tempdir().unwrap();
    let fifo = dir.path().join("input.fifo");
    let name = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    assert!(matches!(
        read_regular_following_bounded(&fifo, 1024),
        Err(BoundedReadError::Open(_))
    ));
    let link = dir.path().join("link.fifo");
    symlink_file(&fifo, &link);
    assert!(matches!(
        read_regular_following_bounded(&link, 1024),
        Err(BoundedReadError::Open(_))
    ));
}
