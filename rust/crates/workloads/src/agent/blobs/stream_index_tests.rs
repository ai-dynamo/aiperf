// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Portable index-frame correspondence, not payload or custody proof.

use super::*;
use std::io::{Cursor, Read};

fn digest() -> String {
    "0123456789abcdef".repeat(4)
}

fn row(sequence: u32, length: u64, digest: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "blob_seq": sequence, "sha256": digest, "len": length,
    }))
    .unwrap()
}

#[test]
fn single_index_stream_checks_full_length_domain_without_consuming_the_payload() {
    for length in [0, 7, MAX_BLOB_PAYLOAD_BYTES + 1, u64::MAX] {
        for newline in [false, true] {
            let digest = digest();
            let mut index = row(0, length, &digest);
            if newline {
                index.push(b'\n');
            }
            let frame_length = index.len() as u64;
            index.extend_from_slice(b"following payload frame");
            let mut source = Cursor::new(index);
            validate_single_blob_index(
                &mut source.by_ref().take(frame_length),
                &BlobRef::Stored {
                    blob_seq: 0,
                    len: length,
                },
                &digest,
            )
            .unwrap();
            assert_eq!(source.position(), frame_length);
            let mut remaining = Vec::new();
            source.read_to_end(&mut remaining).unwrap();
            assert_eq!(remaining, b"following payload frame");
        }
    }
}

#[test]
fn single_index_stream_reuses_strict_rows_and_requires_independent_correspondence() {
    let digest = digest();
    let reference = BlobRef::Stored {
        blob_seq: 0,
        len: 7,
    };
    let valid = row(0, 7, &digest);
    let mut duplicate_row = valid.clone();
    duplicate_row.push(b'\n');
    duplicate_row.extend_from_slice(&valid);
    let mut extra_blank = valid.clone();
    extra_blank.extend_from_slice(b"\n\n");
    let unknown = serde_json::to_vec(&serde_json::json!({
        "blob_seq": 0, "sha256": digest, "len": 7, "unknown": true,
    }))
    .unwrap();
    let duplicate_field =
        format!("{{\"blob_seq\":0,\"blob_seq\":0,\"sha256\":\"{digest}\",\"len\":7}}").into_bytes();
    for index in [
        Vec::new(),
        b" \n".to_vec(),
        vec![0xff],
        duplicate_row,
        extra_blank,
        unknown,
        duplicate_field,
        row(1, 7, &digest),
        row(0, 8, &digest),
        row(0, 7, &digest[..63]),
        row(0, 7, &digest.to_uppercase()),
    ] {
        assert_eq!(
            validate_single_blob_index(&mut index.as_slice(), &reference, &digest)
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::InvalidData,
        );
    }
    for reference in [
        BlobRef::Stored {
            blob_seq: 1,
            len: 7,
        },
        BlobRef::Stored {
            blob_seq: 0,
            len: 8,
        },
        BlobRef::Elided { len: 7 },
    ] {
        assert!(validate_single_blob_index(&mut valid.as_slice(), &reference, &digest).is_err());
    }
    for expected in [
        "0".repeat(64),
        digest.to_uppercase(),
        digest[..63].to_owned(),
    ] {
        assert!(validate_single_blob_index(&mut valid.as_slice(), &reference, &expected).is_err());
    }
    let uppercase = row(0, 7, &digest.to_uppercase());
    assert!(
        validate_single_blob_index(
            &mut uppercase.as_slice(),
            &reference,
            &digest.to_uppercase(),
        )
        .is_err()
    );
}

#[test]
fn single_index_stream_preserves_the_original_row_bound_and_bounded_lookahead() {
    let digest = digest();
    let reference = BlobRef::Stored {
        blob_seq: 0,
        len: 7,
    };
    let mut index = row(0, 7, &digest);
    index.resize(256, b' ');
    validate_single_blob_index(&mut index.as_slice(), &reference, &digest).unwrap();
    index.push(b'\n');
    validate_single_blob_index(&mut index.as_slice(), &reference, &digest).unwrap();
    index.insert(256, b' ');
    assert!(validate_single_blob_index(&mut index.as_slice(), &reference, &digest).is_err());
    let mut oversized = Cursor::new(vec![b' '; 1024]);
    assert!(validate_single_blob_index(&mut oversized, &reference, &digest).is_err());
    assert_eq!(oversized.position(), 258);
}

#[test]
fn single_index_stream_retries_interrupted_fragmented_reads_and_preserves_io_errors() {
    struct Fragmented {
        source: Cursor<Vec<u8>>,
        interrupt: bool,
    }
    impl Read for Fragmented {
        fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
            self.interrupt = !self.interrupt;
            if self.interrupt {
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            let length = output.len().min(1);
            self.source.read(&mut output[..length])
        }
    }
    struct Broken;
    impl Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::PermissionDenied.into())
        }
    }
    let digest = digest();
    let reference = BlobRef::Stored {
        blob_seq: 0,
        len: 7,
    };
    validate_single_blob_index(
        &mut Fragmented {
            source: Cursor::new(row(0, 7, &digest)),
            interrupt: false,
        },
        &reference,
        &digest,
    )
    .unwrap();
    assert_eq!(
        validate_single_blob_index(&mut Broken, &reference, &digest)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::PermissionDenied,
    );
}
