// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared held-file reads do not establish pathname, privacy or identity custody.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};

use aiperf_core::fsio::artifact_file::read_held_at;

fn held(bytes: &[u8]) -> File {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(bytes).unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    file
}

#[test]
fn positional_read_preserves_alias_cursor_and_reports_short_read_and_eof() {
    let mut file = held(b"abcdef");
    file.seek(SeekFrom::Start(2)).unwrap();
    let mut alias = file.try_clone().unwrap();
    let mut bytes = [b'!'; 4];
    assert_eq!(read_held_at(&file, &mut bytes, 1).unwrap(), 4);
    assert_eq!(&bytes, b"bcde");
    assert_eq!(alias.stream_position().unwrap(), 2);
    bytes.fill(b'!');
    assert_eq!(read_held_at(&file, &mut bytes, 4).unwrap(), 2);
    assert_eq!(&bytes, b"ef!!");
    assert_eq!(read_held_at(&file, &mut bytes, 6).unwrap(), 0);
    assert_eq!(read_held_at(&file, &mut [], 0).unwrap(), 0);
    assert_eq!(alias.stream_position().unwrap(), 2);
}

#[test]
fn private_spill_can_append_and_resize_after_every_read() {
    let mut file = held(&vec![b'a'; 9000]);
    file.seek(SeekFrom::End(0)).unwrap();
    let mut alias = file.try_clone().unwrap();
    let mut bytes = [b'!'; 8];
    assert_eq!(read_held_at(&file, &mut bytes, 17).unwrap(), 8);
    assert_eq!(&bytes, b"aaaaaaaa");
    assert_eq!(alias.stream_position().unwrap(), 9000);
    file.write_all(b"tail").unwrap();
    bytes.fill(b'!');
    assert_eq!(read_held_at(&file, &mut bytes, 9000).unwrap(), 4);
    assert_eq!(&bytes, b"tail!!!!");
    assert_eq!(alias.stream_position().unwrap(), 9004);
    file.set_len(4).unwrap();
    assert_eq!(read_held_at(&file, &mut bytes, 3).unwrap(), 1);
    assert_eq!(bytes[0], b'a');
    assert_eq!(read_held_at(&file, &mut bytes, 4).unwrap(), 0);
    assert_eq!(alias.stream_position().unwrap(), 9004);
}

#[test]
fn failed_read_of_write_only_handle_does_not_change_alias_cursor() {
    let mut private = tempfile::NamedTempFile::new().unwrap();
    private.write_all(b"abcdef").unwrap();
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .open(private.path())
        .unwrap();
    file.seek(SeekFrom::Start(2)).unwrap();
    let mut alias = file.try_clone().unwrap();
    assert!(read_held_at(&file, &mut [0; 4], 0).is_err());
    assert_eq!(alias.stream_position().unwrap(), 2);
    let mut original = String::new();
    File::open(private.path())
        .unwrap()
        .read_to_string(&mut original)
        .unwrap();
    assert_eq!(original, "abcdef");
}

#[cfg(windows)]
#[test]
fn windows_unshared_read_only_source_supports_short_read_and_eof() {
    use std::os::windows::fs::OpenOptionsExt;
    let mut private = tempfile::NamedTempFile::new().unwrap();
    private.write_all(b"abcdef").unwrap();
    let path = private.into_temp_path();
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(&path)
        .unwrap();
    file.seek(SeekFrom::Start(2)).unwrap();
    let mut alias = file.try_clone().unwrap();
    let mut bytes = [b'!'; 8];
    assert_eq!(read_held_at(&file, &mut bytes, 4).unwrap(), 2);
    assert_eq!(&bytes, b"ef!!!!!!");
    assert_eq!(read_held_at(&file, &mut bytes, 6).unwrap(), 0);
    assert_eq!(read_held_at(&file, &mut [], 0).unwrap(), 0);
    assert_eq!(alias.stream_position().unwrap(), 2);
}
