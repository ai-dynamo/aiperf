// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Domain-separated, length-prefixed BLAKE3 over ordered field lists.
//!
//! The length prefix is what makes a digest over several fields unforgeable
//! across field boundaries: without it `("ab", "c")` and `("a", "bc")` feed the
//! hasher identical bytes. Every identity that folds more than one
//! variable-length field into a BLAKE3 digest must frame each field through
//! [`update_field`] rather than concatenating raw bytes.

/// Feed one field into `hasher` as `u64` little-endian length then the bytes.
pub fn update_field(hasher: &mut blake3::Hasher, field: &[u8]) {
    hasher.update(&(field.len() as u64).to_le_bytes());
    hasher.update(field);
}

/// Domain-separated, length-prefixed BLAKE3 over an ordered field list, so a
/// field boundary can never be forged by concatenating adjacent values.
#[must_use]
pub fn domain_hash(domain: &[u8], fields: &[&[u8]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    update_field(&mut hasher, domain);
    for field in fields {
        update_field(&mut hasher, field);
    }
    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_boundaries_cannot_be_forged_by_concatenation() {
        assert_ne!(
            domain_hash(b"d", &[b"ab", b"c"]),
            domain_hash(b"d", &[b"a", b"bc"])
        );
    }

    #[test]
    fn domain_separates_otherwise_equal_fields() {
        assert_ne!(domain_hash(b"one", &[b"x"]), domain_hash(b"two", &[b"x"]));
    }

    #[test]
    fn framing_is_u64_le_length_then_bytes() {
        let mut framed = blake3::Hasher::new();
        update_field(&mut framed, b"abc");
        let mut manual = blake3::Hasher::new();
        manual.update(&3_u64.to_le_bytes());
        manual.update(b"abc");
        assert_eq!(framed.finalize(), manual.finalize());
    }
}
