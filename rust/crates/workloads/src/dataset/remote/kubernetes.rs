// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Content-pin integrity for remote datasets carried through Kubernetes publication.

use sha2::Digest as _;

use super::error::{RemoteError, RemoteErrorKind, RemoteStage};

/// Parse exactly one optional authored `sha256` content pin before any I/O.
/// Duplicate, malformed, or non-hex pins fail closed without echoing secrets.
pub fn carried_content_pin(reference: &str) -> Result<Option<[u8; 32]>, RemoteError> {
    let malformed = || {
        RemoteError::new(
            reference,
            RemoteErrorKind::ManifestInvalid,
            RemoteStage::Parse,
            "the authored content pin must be exactly one #sha256= fragment with 64 hexadecimal digits",
            "remove duplicate or malformed pin fragments before submitting",
        )
    };
    let mut parts = reference.split("#sha256=");
    let prefix = parts.next().unwrap_or_default();
    let Some(hex) = parts.next() else {
        if reference.contains("#sha256") {
            return Err(malformed());
        }
        return Ok(None);
    };
    if prefix.is_empty()
        || parts.next().is_some()
        || hex.len() != 64
        || !hex.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(malformed());
    }
    let mut digest = [0_u8; 32];
    for (index, pair) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let nibble = |byte: u8| match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            _ => 0,
        };
        digest[index] = (nibble(pair[0]) << 4) | nibble(pair[1]);
    }
    Ok(Some(digest))
}

/// Verify actual fetched or cached bytes against the authored content pin.
/// The resolver may compute its own version identity; this independent check
/// never substitutes that identity for the authored fragment.
pub fn verify_carried_content_pin(
    reference: &str,
    path: &std::path::Path,
) -> Result<(), RemoteError> {
    let Some(expected) = carried_content_pin(reference)? else {
        return Ok(());
    };
    let mismatch = |what: String| {
        RemoteError::new(
            reference,
            RemoteErrorKind::ChecksumMismatch,
            RemoteStage::Materialize,
            what,
            "fetch the exact pinned object or deliberately author a new content pin",
        )
    };
    let mut file = aiperf_core::fsio::artifact_file::open_no_follow(path)
        .map_err(|error| mismatch(format!("could not open the pinned local bytes: {error}")))?;
    let mut hasher = sha2::Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = std::io::Read::read(&mut file, &mut buffer)
            .map_err(|error| mismatch(format!("could not read the pinned local bytes: {error}")))?;
        if count == 0 {
            break;
        }
        sha2::Digest::update(&mut hasher, &buffer[..count]);
    }
    let actual: [u8; 32] = sha2::Digest::finalize(hasher).into();
    if actual != expected {
        return Err(mismatch(
            "the fetched or cached bytes do not match the authored sha256 content pin".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carried_pin_rejects_malformed_and_duplicate_fragments() {
        let digest = "a".repeat(64);
        assert!(
            carried_content_pin(&format!("https://bucket.test/data#sha256={digest}"))
                .unwrap()
                .is_some()
        );
        assert!(
            carried_content_pin("https://bucket.test/data")
                .unwrap()
                .is_none()
        );
        for reference in [
            "https://bucket.test/data#sha256=abc",
            "https://bucket.test/data#sha256",
            "https://bucket.test/data#sha256=not-hex",
            "https://bucket.test/data#sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa#sha256=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        ] {
            let error = carried_content_pin(reference).expect_err("malformed pin");
            assert_eq!(error.kind, RemoteErrorKind::ManifestInvalid);
        }
    }

    #[test]
    fn carried_pin_verifies_actual_cached_bytes_and_refuses_changes() {
        let directory = tempfile::tempdir().expect("pin fixture");
        let path = directory.path().join("data.jsonl");
        std::fs::write(&path, b"{\"timestamp\":1}\n").expect("fixture bytes");
        let digest = format!("{:x}", sha2::Sha256::digest(b"{\"timestamp\":1}\n"));
        let reference = format!("https://bucket.test/data#sha256={digest}");
        verify_carried_content_pin(&reference, &path).expect("exact cached bytes");
        std::fs::write(&path, b"{\"timestamp\":2}\n").expect("changed bytes");
        let error = verify_carried_content_pin(&reference, &path).expect_err("changed bytes");
        assert_eq!(error.kind, RemoteErrorKind::ChecksumMismatch);
    }
}
