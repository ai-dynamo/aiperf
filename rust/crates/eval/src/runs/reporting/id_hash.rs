// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The private-identity report hash: a private task id
//! renders as `HMAC-SHA256(report_hash_key, task_id)`, truncated to the first
//! 16 hex digits, where `report_hash_key` is the 32 OS-RNG bytes `eval run`
//! stored in the Protected `plan.json`. The MAC comes from the workspace's
//! `hmac` 0.12 pin over its paired `sha2` 0.10, and is pinned by the RFC 4231
//! test vectors below.

use hmac::{Hmac, Mac};
use sha2::Sha256;

/// HMAC-SHA256 over `key` and `message` (RFC 2104).
#[must_use]
#[expect(
    clippy::expect_used,
    reason = "invariant: HMAC accepts a key of any length"
)]
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(key).expect("HMAC accepts any key length");
    mac.update(message);
    mac.finalize().into_bytes().into()
}

/// A hash's display form: the first 16 lowercase hex digits.
fn hex16(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(16);
    for byte in &digest[..8] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

/// A private task id's display form:
/// `HMAC-SHA256(report_hash_key, task_id)` as 16 hex digits.
#[must_use]
pub fn keyed_task_hash(report_hash_key: &[u8; 32], task_id: &str) -> String {
    hex16(&hmac_sha256(report_hash_key, task_id.as_bytes()))
}

/// A private task's repository-cluster label: `HMAC-SHA256(report_hash_key,
/// "repo:" || repo)` as 16 hex digits. The `repo:` prefix domain-separates
/// cluster labels from task hashes; a private task's raw repository prefix
/// never renders.
#[must_use]
pub fn keyed_repo_hash(report_hash_key: &[u8; 32], repo: &str) -> String {
    let mut message = b"repo:".to_vec();
    message.extend_from_slice(repo.as_bytes());
    hex16(&hmac_sha256(report_hash_key, &message))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc4231_test_case_1() {
        // key = 0x0b * 20, data = "Hi There".
        let mac = hmac_sha256(&[0x0b; 20], b"Hi There");
        let mut expected = [0u8; 32];
        let hex = b"b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7";
        let (pairs, rest) = hex.as_chunks::<2>();
        assert!(rest.is_empty());
        for (index, pair) in pairs.iter().enumerate() {
            expected[index] = u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap();
        }
        assert_eq!(mac, expected);
    }

    #[test]
    fn rfc4231_test_case_3() {
        // key = 0xaa * 20, data = 0xdd * 50 (a shorter-than-block key with
        // a longer-than-block message).
        let mac = hmac_sha256(&[0xaa; 20], &[0xdd; 50]);
        let mut expected = [0u8; 32];
        let hex = b"773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe";
        let (pairs, rest) = hex.as_chunks::<2>();
        assert!(rest.is_empty());
        for (index, pair) in pairs.iter().enumerate() {
            expected[index] = u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap();
        }
        assert_eq!(mac, expected);
    }

    #[test]
    fn task_and_repo_hashes_are_domain_separated() {
        let key = [0x42; 32];
        // Computed with Python hmac/hashlib (lane oracle).
        assert_eq!(
            keyed_task_hash(&key, "secret-corp-internal-42"),
            "0b9d443cd0f1947c"
        );
        assert_eq!(keyed_repo_hash(&key, "corp/internal"), "1118726fd2ac81b2");
        // A repo label never collides with the same string as a task id.
        assert_ne!(
            keyed_task_hash(&key, "corp/internal"),
            keyed_repo_hash(&key, "corp/internal")
        );
    }
}
