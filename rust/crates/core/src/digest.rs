// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The digest floor: domain-separated BLAKE3 field hashing and the
//! validated `blake3:` artifact digest identity.
//!
//! Both members are pure values with no I/O and serve multiple consumers.
//! The capability-limited artifact **I/O** surface lives in `aiperf-results`
//! (`report::io`).
//!
//! - [`artifact_digest`] — the validated `blake3:` artifact digest and its
//!   identity error shared by graph and evaluation consumers.
//! - [`field_digest`] — domain-separated, length-prefixed BLAKE3 over ordered
//!   field lists.
//! - [`lower_hex`] — the lowercase hex spelling digests are recorded in.

pub mod artifact_digest;
pub mod field_digest;

/// Lowercase hex, two digits per byte, most significant nibble first.
#[must_use]
pub fn lower_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        // Writing to a `String` cannot fail.
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn lower_hex_spells_each_byte_as_two_lowercase_digits() {
        assert_eq!(super::lower_hex(&[0x00, 0x0f, 0xa5, 0xff]), "000fa5ff");
        assert_eq!(super::lower_hex(&[]), "");
    }
}
