// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decoding for zstd-compressed test fixtures.
//!
//! Large fixtures are stored zstd-compressed in-tree so that a checkout and a
//! worktree sync carry kilobytes instead of megabytes. Embedding them with
//! `include_bytes!` of the `.json.zst` keeps the same saving inside the test
//! binary. Both helpers pass uncompressed input through unchanged, so a
//! fixture can migrate one at a time and a stale copy still reads correctly.
//!
//! Frame identification comes from [`crate::fsio::compression`], the single
//! owner of the magic table. This module decides only what to do once a frame
//! is recognized.

use std::path::{Path, PathBuf};

use crate::fsio::compression::FrameEncoding;

/// Decode fixture bytes, transparently decompressing a zstd frame.
///
/// # Panics
///
/// Panics when the bytes are a zstd frame that does not decode. Fixtures are
/// checked in and reviewed, so a corrupt frame is a repository defect rather
/// than a runtime input, and failing loudly here beats a confusing parse error
/// downstream.
#[expect(
    clippy::expect_used,
    reason = "fixture decoding: a corrupt checked-in fixture is a repository defect; panicking mirrors include_bytes!"
)]
pub fn decode(bytes: &[u8]) -> Vec<u8> {
    if FrameEncoding::sniff(bytes) != FrameEncoding::Zstd {
        return bytes.to_vec();
    }
    zstd::stream::decode_all(bytes).expect("compressed fixture is a valid zstd frame")
}

/// Decode fixture bytes to `String`, transparently decompressing a zstd frame.
///
/// # Panics
///
/// Panics when the decoded bytes are not UTF-8, matching `include_str!`.
#[expect(
    clippy::expect_used,
    reason = "fixture decoding: a non-UTF-8 fixture is a repository defect; panicking mirrors include_str!"
)]
pub fn decode_str(bytes: &[u8]) -> String {
    String::from_utf8(decode(bytes)).expect("fixture is valid UTF-8")
}

/// Read a fixture that may be stored compressed, naming the plain member.
///
/// Reads `<path>.zst` when it exists and `path` otherwise, so a caller does
/// not repeat the selection and a fixture can be compressed without touching
/// its readers.
pub fn read_fixture(path: &Path) -> std::io::Result<String> {
    let mut compressed = path.as_os_str().to_owned();
    compressed.push(".zst");
    let compressed = PathBuf::from(compressed);
    if compressed.is_file() {
        return Ok(decode_str(&std::fs::read(&compressed)?));
    }
    std::fs::read_to_string(path)
}
