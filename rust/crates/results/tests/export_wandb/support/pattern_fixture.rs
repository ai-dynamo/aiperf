// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared deterministic byte and digest fixtures.

use base64::Engine;
use md5::{Digest as _, Md5};

/// Deterministic byte pattern: byte i is `i % 251` (prime period, so slices at
/// offsets that differ by less than the period are distinct).
#[cfg(unix)]
pub(crate) fn pattern(len: usize) -> impl Iterator<Item = u8> {
    (0..len).map(|i| (i % 251) as u8)
}

/// Hex MD5 of the pattern slice `[start, start + len)` without materializing
/// the file again.
#[cfg(unix)]
pub(crate) fn pattern_md5_hex(start: usize, len: usize) -> String {
    let mut hash = Md5::new();
    let mut chunk: Vec<u8> = Vec::with_capacity(1 << 20);
    for byte in (0..len).map(|j| ((start + j) % 251) as u8) {
        chunk.push(byte);
        if chunk.len() == chunk.capacity() {
            hash.update(&chunk);
            chunk.clear();
        }
    }
    hash.update(&chunk);
    format!("{:x}", hash.finalize())
}

/// Decode a base64 MD5 into lowercase hex for comparison with pattern slices.
#[cfg(unix)]
pub(crate) fn md5_b64_to_hex(value: &str) -> String {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(value)
        .unwrap();
    assert_eq!(raw.len(), 16);
    raw.iter().map(|byte| format!("{byte:02x}")).collect()
}
