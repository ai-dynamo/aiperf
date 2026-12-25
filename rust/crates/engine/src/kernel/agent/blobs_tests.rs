// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Held read/copy controls, not a source of Session, grading or close authority.

use aiperf_core::model::agent::trajectory::{BlobRef, TrajectoryRef};
use aiperf_workloads::agent::blobs::*;
use bytes::Bytes;
use sha2::{Digest, Sha256};

fn original(root: &std::path::Path) -> (std::fs::File, TrajectoryRef, BlobRef) {
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root).unwrap();
    let reference =
        crate::kernel::agent::trajectory::seal_single_blob_store_at(&held, b"original payload")
            .unwrap();
    let bytes = b"original fixture bytes\n";
    aiperf_core::fsio::artifact_file::write_create_new_at(&held, "trajectory.jsonl", bytes)
        .unwrap();
    // A synthetic descriptive digest for filesystem coverage, not a Session close ACK.
    let trajectory = TrajectoryRef {
        sha256: format!("{:x}", Sha256::digest(bytes)),
        records: 1,
    };
    (held, trajectory, reference)
}

#[test]
fn held_resolver_opens_original_store_after_its_label_is_replaced() {
    let root = tempfile::tempdir().unwrap();
    let label = root.path().join("source");
    std::fs::create_dir(&label).unwrap();
    let (held, _, blob) = original(&label);
    std::fs::rename(&label, root.path().join("original-source")).unwrap();
    std::fs::create_dir(&label).unwrap();
    let replacement = aiperf_core::fsio::artifact_file::open_directory_no_follow(&label).unwrap();
    let replacement_blob = crate::kernel::agent::trajectory::seal_single_blob_store_at(
        &replacement,
        b"replacement data",
    )
    .unwrap();
    assert_eq!(
        replacement_blob, blob,
        "sequence/length alone are not original custody"
    );
    let resolver = FileBlobResolver::open_at(&held).unwrap();
    drop(held);
    assert_eq!(
        resolver.resolve(&blob).unwrap(),
        Bytes::from_static(b"original payload")
    );
    assert_eq!(
        FileBlobResolver::open(&label)
            .unwrap()
            .resolve(&blob)
            .unwrap(),
        Bytes::from_static(b"replacement data")
    );
}

#[test]
fn held_resolver_reuses_index_validation_and_rejects_symlink_index() {
    use std::os::unix::fs::symlink;
    let source = tempfile::tempdir().unwrap();
    let (held, _, _) = original(source.path());
    let index = source.path().join("blobs.idx");
    let bytes = std::fs::read(&index).unwrap();
    let duplicated = [bytes.as_slice(), bytes.as_slice()].concat();
    std::fs::write(&index, duplicated).unwrap();
    assert!(
        FileBlobResolver::open_at(&held).is_err(),
        "duplicate index rows remain invalid"
    );
    let outside = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(outside.path(), &bytes).unwrap();
    std::fs::remove_file(&index).unwrap();
    symlink(outside.path(), &index).unwrap();
    assert!(FileBlobResolver::open_at(&held).is_err());
    assert_eq!(std::fs::read(outside.path()).unwrap(), bytes);
}

#[test]
fn held_resolver_keeps_payload_hash_and_no_follow_checks() {
    use std::os::unix::fs::symlink;
    let source = tempfile::tempdir().unwrap();
    let (held, _, blob) = original(source.path());
    let resolver = FileBlobResolver::open_at(&held).unwrap();
    let payload = source
        .path()
        .join("blobs")
        .join(format!("{:x}", Sha256::digest(b"original payload")));
    std::fs::write(&payload, b"tampered payload").unwrap();
    assert_eq!(
        resolver.resolve(&blob).unwrap_err().kind,
        BlobResolveErrorKind::Invalid
    );
    let outside = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(outside.path(), b"original payload").unwrap();
    std::fs::remove_file(&payload).unwrap();
    symlink(outside.path(), &payload).unwrap();
    assert_eq!(
        resolver.resolve(&blob).unwrap_err().kind,
        BlobResolveErrorKind::Invalid
    );
    assert_eq!(std::fs::read(outside.path()).unwrap(), b"original payload");
}

#[test]
fn single_index_reader_is_positional_and_does_not_apply_the_payload_cap() {
    use std::io::{Seek as _, SeekFrom};
    let source = tempfile::tempdir().unwrap();
    let (held, _, _) = original(source.path());
    let mut index =
        aiperf_core::fsio::artifact_file::open_regular_file_at(&held, "blobs.idx").unwrap();
    index.seek(SeekFrom::Start(3)).unwrap();
    let entry = read_single_blob_index(&index).unwrap();
    assert_eq!(entry.blob_seq, 0);
    assert_eq!(entry.len, b"original payload".len() as u64);
    assert_eq!(index.stream_position().unwrap(), 3);
    // Synthetic index-only control: no huge payload, sealed-report or runtime
    // authority is fabricated by permitting the complete u64 length domain.
    let entry = aiperf_workloads::agent::trajectory::BlobIndexEntry {
        blob_seq: 0,
        sha256: "a".repeat(64),
        len: u64::MAX,
    };
    let mut bytes = serde_json::to_vec(&entry).unwrap();
    bytes.push(b'\n');
    std::fs::write(source.path().join("blobs.idx"), bytes).unwrap();
    assert_eq!(read_single_blob_index(&index).unwrap().len, u64::MAX);
    assert_eq!(index.stream_position().unwrap(), 3);
    assert!(
        FileBlobResolver::open_at(&held).is_err(),
        "general resolver retains its existing payload bound"
    );
}

#[test]
fn single_store_index_requires_one_valid_row_without_restricting_general_stores() {
    let source = tempfile::tempdir().unwrap();
    let (held, _, _) = original(source.path());
    let path = source.path().join("blobs.idx");
    let mut first = std::fs::read(&path).unwrap();
    let second = aiperf_workloads::agent::trajectory::BlobIndexEntry {
        blob_seq: 1,
        sha256: format!("{:x}", Sha256::digest(b"original payload")),
        len: b"original payload".len() as u64,
    };
    first.extend_from_slice(&serde_json::to_vec(&second).unwrap());
    first.push(b'\n');
    std::fs::write(&path, &first).unwrap();
    let index = aiperf_core::fsio::artifact_file::open_regular_file_at(&held, "blobs.idx").unwrap();
    assert!(read_single_blob_index(&index).is_err());
    assert!(
        FileBlobResolver::open_at(&held).is_ok(),
        "valid general multirow stores remain accepted"
    );
    let invalid_digest = serde_json::to_vec(&aiperf_workloads::agent::trajectory::BlobIndexEntry {
        blob_seq: 0,
        sha256: "F".repeat(64),
        len: 0,
    })
    .unwrap();
    for bytes in [
        Vec::new(),
        b"{}\n".to_vec(),
        invalid_digest,
        vec![b' '; 258],
    ] {
        std::fs::write(&path, bytes).unwrap();
        assert!(read_single_blob_index(&index).is_err());
    }
}

#[test]
fn original_copy_keeps_exact_bytes_under_replaced_source_and_destination_labels() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let destination = root.path().join("destination");
    std::fs::create_dir(&source).unwrap();
    std::fs::create_dir(&destination).unwrap();
    let (source_held, trajectory, blob) = original(&source);
    let destination_held =
        aiperf_core::fsio::artifact_file::open_directory_no_follow(&destination).unwrap();
    let original_source = root.path().join("original-source");
    let original_destination = root.path().join("original-destination");
    std::fs::rename(&source, &original_source).unwrap();
    std::fs::rename(&destination, &original_destination).unwrap();
    std::fs::create_dir(&source).unwrap();
    std::fs::create_dir(&destination).unwrap();
    FileBlobResolver::copy_closed_at(&source_held, &destination_held, &trajectory).unwrap();
    for name in ["trajectory.jsonl", "blobs.idx"] {
        assert_eq!(
            std::fs::read(original_source.join(name)).unwrap(),
            std::fs::read(original_destination.join(name)).unwrap()
        );
        assert!(!destination.join(name).exists());
    }
    let resolver = FileBlobResolver::open(&original_destination).unwrap();
    assert_eq!(
        resolver.resolve(&blob).unwrap(),
        Bytes::from_static(b"original payload")
    );
    assert!(
        FileBlobResolver::copy_closed_at(&source_held, &destination_held, &trajectory).is_err()
    );
    assert_eq!(
        std::fs::read(original_destination.join("trajectory.jsonl")).unwrap(),
        b"original fixture bytes\n"
    );
}

#[test]
fn digest_or_blob_disagreement_never_reports_a_successful_original_copy() {
    for corrupt_blob in [false, true] {
        let source = tempfile::tempdir().unwrap();
        let destination = tempfile::tempdir().unwrap();
        let (source_held, mut trajectory, _) = original(source.path());
        let destination_held =
            aiperf_core::fsio::artifact_file::open_directory_no_follow(destination.path()).unwrap();
        if corrupt_blob {
            let digest = format!("{:x}", Sha256::digest(b"original payload"));
            std::fs::write(
                source.path().join("blobs").join(digest),
                b"different payload",
            )
            .unwrap();
        } else {
            trajectory.sha256 = "0".repeat(64);
        }
        assert!(
            FileBlobResolver::copy_closed_at(&source_held, &destination_held, &trajectory).is_err()
        );
        assert!(!destination.path().join("blobs.idx").exists());
    }
}

#[test]
fn original_copy_refuses_symlink_blob_entries_without_touching_their_targets() {
    use std::os::unix::fs::symlink;
    let source = tempfile::tempdir().unwrap();
    let destination = tempfile::tempdir().unwrap();
    let outside = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(outside.path(), b"original payload").unwrap();
    let (source_held, trajectory, _) = original(source.path());
    let digest = format!("{:x}", Sha256::digest(b"original payload"));
    let entry = source.path().join("blobs").join(digest);
    std::fs::remove_file(&entry).unwrap();
    symlink(outside.path(), entry).unwrap();
    let destination_held =
        aiperf_core::fsio::artifact_file::open_directory_no_follow(destination.path()).unwrap();
    assert!(
        FileBlobResolver::copy_closed_at(&source_held, &destination_held, &trajectory).is_err()
    );
    assert_eq!(std::fs::read(outside.path()).unwrap(), b"original payload");
    assert!(!destination.path().join("blobs.idx").exists());
}
