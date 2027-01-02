// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Genuine single-store byte/custody controls, not grading or live-resource proof.

use super::*;

fn digest(payload: &[u8]) -> String {
    format!("{:x}", Sha256::digest(payload))
}

#[test]
fn held_report_verification_keeps_original_parent_and_never_writes() {
    let root = tempfile::tempdir().unwrap();
    let original = root.path().join("original");
    let moved = root.path().join("moved");
    std::fs::create_dir(&original).unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(&original).unwrap();
    let payload = b"actual original sealed payload";
    let reference = seal_single_blob_store_at(&held, payload).unwrap();
    let index = std::fs::read(original.join("blobs.idx")).unwrap();
    std::fs::rename(&original, &moved).unwrap();
    std::fs::create_dir(&original).unwrap();
    std::fs::write(original.join("foreign"), b"untouched").unwrap();
    verify_single_blob_store_at(&held, &reference, &digest(payload)).unwrap();
    assert_eq!(std::fs::read(moved.join("blobs.idx")).unwrap(), index);
    assert_eq!(
        std::fs::read(moved.join("blobs").join(digest(payload))).unwrap(),
        payload
    );
    assert_eq!(
        std::fs::read(original.join("foreign")).unwrap(),
        b"untouched"
    );
    assert!(!original.join("blobs.idx").exists());
    assert!(!original.join("blobs").exists());
    assert!(seal_single_blob_store_at(&held, b"replacement").is_err());
    verify_single_blob_store_at(&held, &reference, &digest(payload)).unwrap();
}

#[test]
fn original_report_length_hash_reference_and_strict_index_are_independent() {
    for case in [
        "digest",
        "length",
        "sequence",
        "elided",
        "blob",
        "index-unknown",
        "index-extra",
        "index-tail",
    ] {
        let root = tempfile::tempdir().unwrap();
        let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
        let payload = b"actual original payload";
        let mut reference = seal_single_blob_store_at(&held, payload).unwrap();
        let mut expected = digest(payload);
        let index_path = root.path().join("blobs.idx");
        let blob_path = root.path().join("blobs").join(&expected);
        match case {
            "digest" => expected = "0".repeat(64),
            "length" => {
                reference = BlobRef::Stored {
                    blob_seq: 0,
                    len: payload.len() as u64 + 1,
                }
            }
            "sequence" => {
                reference = BlobRef::Stored {
                    blob_seq: 1,
                    len: payload.len() as u64,
                }
            }
            "elided" => {
                reference = BlobRef::Elided {
                    len: payload.len() as u64,
                }
            }
            "blob" => std::fs::write(&blob_path, vec![b'x'; payload.len()]).unwrap(),
            "index-unknown" => {
                let mut value: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
                value["foreign"] = serde_json::json!(true);
                let mut bytes = serde_json::to_vec(&value).unwrap();
                bytes.push(b'\n');
                std::fs::write(&index_path, bytes).unwrap();
            }
            "index-extra" => {
                let mut bytes = std::fs::read(&index_path).unwrap();
                let duplicate = bytes.clone();
                bytes.extend(duplicate);
                std::fs::write(&index_path, bytes).unwrap();
            }
            "index-tail" => {
                let mut bytes = std::fs::read(&index_path).unwrap();
                bytes.truncate(bytes.len() - 2);
                std::fs::write(&index_path, bytes).unwrap();
            }
            _ => panic!("unexpected test case"),
        }
        let before_index = std::fs::read(&index_path).unwrap();
        let before_blob = std::fs::read(&blob_path).unwrap();
        assert!(
            verify_single_blob_store_at(&held, &reference, &expected).is_err(),
            "{case}"
        );
        assert_eq!(std::fs::read(&index_path).unwrap(), before_index, "{case}");
        assert_eq!(std::fs::read(&blob_path).unwrap(), before_blob, "{case}");
    }
}

#[test]
fn identical_named_replacement_and_in_place_mutation_refuse_before_ack() {
    for case in ["index", "blob", "directory", "index-write", "blob-write"] {
        let root = tempfile::tempdir().unwrap();
        let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
        let payload = b"actual original sealed bytes";
        let reference = seal_single_blob_store_at(&held, payload).unwrap();
        let hash = digest(payload);
        let index = root.path().join("blobs.idx");
        let blob = root.path().join("blobs").join(&hash);
        let before_index = std::fs::read(&index).unwrap();
        assert!(
            verify_single_blob_store_with(&held, &reference, &hash, || {
                match case {
                    "index" => {
                        std::fs::rename(&index, root.path().join("detached-index"))?;
                        std::fs::write(&index, &before_index)?;
                    }
                    "blob" => {
                        std::fs::rename(&blob, root.path().join("detached-blob"))?;
                        std::fs::write(&blob, payload)?;
                    }
                    "directory" => {
                        std::fs::rename(
                            root.path().join("blobs"),
                            root.path().join("detached-blobs"),
                        )?;
                        std::fs::create_dir(root.path().join("blobs"))?;
                        std::fs::write(&blob, payload)?;
                    }
                    "index-write" => {
                        let mut bytes = before_index.clone();
                        let at = bytes
                            .windows(hash.len())
                            .position(|bytes| bytes == hash.as_bytes())
                            .unwrap();
                        bytes[at] = if bytes[at] == b'a' { b'b' } else { b'a' };
                        std::fs::write(&index, bytes)?;
                    }
                    "blob-write" => std::fs::write(&blob, vec![b'x'; payload.len()])?,
                    _ => panic!("unexpected test case"),
                }
                Ok(())
            })
            .is_err(),
            "{case}"
        );
        if case != "index-write" {
            assert_eq!(std::fs::read(&index).unwrap(), before_index, "{case}");
        }
        if case != "blob-write" {
            assert_eq!(std::fs::read(&blob).unwrap(), payload, "{case}");
        }
        match case {
            "index" => assert_eq!(
                std::fs::read(root.path().join("detached-index")).unwrap(),
                before_index
            ),
            "blob" => assert_eq!(
                std::fs::read(root.path().join("detached-blob")).unwrap(),
                payload
            ),
            "directory" => assert_eq!(
                std::fs::read(root.path().join("detached-blobs").join(&hash)).unwrap(),
                payload
            ),
            "blob-write" => assert_eq!(std::fs::read(&blob).unwrap(), vec![b'x'; payload.len()]),
            "index-write" => assert_ne!(std::fs::read(&index).unwrap(), before_index),
            _ => panic!("unexpected test case"),
        }
    }
}

#[test]
fn report_index_blob_and_child_symlinks_never_follow_or_overwrite_foreign_files() {
    for case in ["index", "blob", "directory"] {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
        let payload = b"actual original payload";
        let reference = seal_single_blob_store_at(&held, payload).unwrap();
        let hash = digest(payload);
        let index = std::fs::read(root.path().join("blobs.idx")).unwrap();
        std::fs::write(outside.path().join("index"), &index).unwrap();
        std::fs::write(outside.path().join(&hash), payload).unwrap();
        match case {
            "index" => {
                std::fs::rename(
                    root.path().join("blobs.idx"),
                    root.path().join("detached-index"),
                )
                .unwrap();
                std::os::unix::fs::symlink(
                    outside.path().join("index"),
                    root.path().join("blobs.idx"),
                )
                .unwrap();
            }
            "blob" => {
                std::fs::rename(
                    root.path().join("blobs").join(&hash),
                    root.path().join("detached-blob"),
                )
                .unwrap();
                std::os::unix::fs::symlink(
                    outside.path().join(&hash),
                    root.path().join("blobs").join(&hash),
                )
                .unwrap();
            }
            "directory" => {
                std::fs::rename(
                    root.path().join("blobs"),
                    root.path().join("detached-blobs"),
                )
                .unwrap();
                std::os::unix::fs::symlink(outside.path(), root.path().join("blobs")).unwrap();
            }
            _ => panic!("unexpected test case"),
        }
        assert!(
            verify_single_blob_store_at(&held, &reference, &hash).is_err(),
            "{case}"
        );
        assert_eq!(std::fs::read(outside.path().join("index")).unwrap(), index);
        assert_eq!(std::fs::read(outside.path().join(&hash)).unwrap(), payload);
    }
}

#[test]
fn original_single_report_streams_beyond_trajectory_payload_bound() {
    let root = tempfile::tempdir().unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
    let payload = vec![b'x'; usize::try_from(MAX_BLOB_PAYLOAD_BYTES).unwrap() + 1];
    let expected = digest(&payload);
    let reference = seal_single_blob_store_at(&held, &payload).unwrap();
    drop(payload);
    verify_single_blob_store_at(&held, &reference, &expected).unwrap();
}
