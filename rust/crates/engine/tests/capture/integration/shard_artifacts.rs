// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public-boundary controls for shard artifact merge integrity.

use std::path::{Path, PathBuf};

use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use aiperf_engine::capture::shard_artifacts::{
    ShardArtifactDirectories, concatenate_shard_artifacts, concatenate_worker_group_artifacts,
    shard_dir,
};
use uuid::Uuid;

fn write_source(path: &Path, bytes: impl AsRef<[u8]>) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn write_shard(root: &Path, shard: usize, name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
    let path = shard_dir(root, shard).join(name);
    write_source(&path, bytes);
    path
}

fn record_row(end: i64, dispatch: Option<usize>, uuid: u128, id: &str) -> String {
    let mut row = serde_json::to_string(&serde_json::json!({
        "metadata": {
            "x": id,
            "request_end_monotonic_ns": end,
            "global_dispatch_index": dispatch,
            "x_request_id": Uuid::from_u128(uuid),
        }
    }))
    .unwrap();
    row.push('\n');
    row
}

fn records_artifacts() -> ArtifactSpec {
    ArtifactSpec {
        records_path: Some(PathBuf::from("profile_export.jsonl")),
        ..ArtifactSpec::default()
    }
}

fn outputs_artifacts() -> ArtifactSpec {
    ArtifactSpec {
        outputs_path: Some(PathBuf::from("outputs.json")),
        ..ArtifactSpec::default()
    }
}

#[test]
fn missing_eager_jsonl_sources_fail_the_public_merge() {
    let artifacts = ArtifactSpec {
        records_path: Some(PathBuf::from("profile_export.jsonl")),
        raw_path: Some(PathBuf::from("profile_export_raw.jsonl")),
        ..ArtifactSpec::default()
    };
    // The records lane is merged by completion order and every shard writes it
    // eagerly, so an absent one is an incomplete source set and must fail. The
    // raw lane is byte-appended and released as it goes, so an absent raw shard
    // contributes nothing rather than failing the merge.
    for missing_name in ["profile_export.jsonl"] {
        let root = tempfile::tempdir().unwrap();
        for shard in 0..2 {
            write_shard(
                root.path(),
                shard,
                "profile_export.jsonl",
                record_row(shard as i64, None, shard as u128, "record"),
            );
            write_shard(root.path(), shard, "profile_export_raw.jsonl", b"");
        }
        let missing = shard_dir(root.path(), 1).join(missing_name);
        std::fs::remove_file(&missing).unwrap();

        let owned = ShardArtifactDirectories::default();
        let error = concatenate_shard_artifacts(root.path(), &artifacts, 2, &owned)
            .expect_err("a missing eager source must fail the public merge");
        let message = format!("{error:#}");
        assert!(
            message.contains(missing.to_str().unwrap()),
            "error names the missing source: {message}"
        );
        assert!(!root.path().join(missing_name).exists());
    }
}

#[test]
fn missing_outputs_sources_fail_both_public_merge_topologies() {
    let artifacts = outputs_artifacts();
    let document = br#"{"schema_version":"1.1","data":[],"warmup":[]}"#;

    let shard_root = tempfile::tempdir().unwrap();
    write_shard(shard_root.path(), 0, "outputs.json", document);
    let missing = shard_dir(shard_root.path(), 1).join("outputs.json");
    let owned = ShardArtifactDirectories::default();
    let error = concatenate_shard_artifacts(shard_root.path(), &artifacts, 2, &owned)
        .expect_err("a missing in-process outputs source must fail");
    assert!(format!("{error:#}").contains(missing.to_str().unwrap()));
    assert!(!shard_root.path().join("outputs.json").exists());

    let distributed_root = tempfile::tempdir().unwrap();
    let groups = vec![
        distributed_root.path().join("worker-group-0"),
        distributed_root.path().join("worker-group-1"),
    ];
    write_source(&groups[0].join("outputs.json"), document);
    let missing = groups[1].join("outputs.json");
    let final_dir = distributed_root.path().join("final");
    let error = concatenate_worker_group_artifacts(&groups, &final_dir, &artifacts)
        .expect_err("a missing worker-group outputs source must fail");
    assert!(format!("{error:#}").contains(missing.to_str().unwrap()));
    assert!(!final_dir.join("outputs.json").exists());
}

#[test]
fn outputs_document_missing_a_phase_array_fails_the_public_merge() {
    let root = tempfile::tempdir().unwrap();
    let source = write_shard(
        root.path(),
        0,
        "outputs.json",
        br#"{"schema_version":"1.1","warmup":[]}"#,
    );

    let owned = ShardArtifactDirectories::default();
    let error = concatenate_shard_artifacts(root.path(), &outputs_artifacts(), 1, &owned)
        .expect_err("an outputs document without data must fail");
    let message = format!("{error:#}");
    assert!(
        message.contains(source.to_str().unwrap())
            && message.contains("data")
            && message.contains("missing"),
        "error names the source and missing phase: {message}"
    );
    assert!(!root.path().join("outputs.json").exists());
}

#[test]
fn public_records_merge_uses_canonical_dispatch_and_uuid_tiebreaks() {
    let root = tempfile::tempdir().unwrap();
    let dispatch_100 = record_row(40, Some(100), 1, "dispatch-100");
    let uuid_high = record_row(40, Some(2), 200, "uuid-high");
    let dispatch_1 = record_row(40, Some(1), 100, "dispatch-1");
    let uuid_low = record_row(40, Some(2), 2, "uuid-low");
    write_shard(
        root.path(),
        0,
        "profile_export.jsonl",
        format!("{uuid_high}{dispatch_100}"),
    );
    write_shard(
        root.path(),
        1,
        "profile_export.jsonl",
        format!("{dispatch_1}{uuid_low}"),
    );

    let owned = ShardArtifactDirectories::default();
    concatenate_shard_artifacts(root.path(), &records_artifacts(), 2, &owned).unwrap();

    let expected = format!("{dispatch_1}{uuid_low}{uuid_high}{dispatch_100}");
    assert_eq!(
        std::fs::read(root.path().join("profile_export.jsonl")).unwrap(),
        expected.as_bytes(),
        "merged bytes follow (end_ns, global_dispatch_index, uuid)"
    );
}

#[test]
fn public_records_merge_sorts_descending_shard_rows() {
    let root = tempfile::tempdir().unwrap();
    let end_30 = record_row(30, None, 30, "end-30");
    let end_10 = record_row(10, None, 10, "end-10");
    let end_20 = record_row(20, None, 20, "end-20");
    write_shard(
        root.path(),
        0,
        "profile_export.jsonl",
        format!("{end_30}{end_10}"),
    );
    write_shard(root.path(), 1, "profile_export.jsonl", &end_20);

    let owned = ShardArtifactDirectories::default();
    concatenate_shard_artifacts(root.path(), &records_artifacts(), 2, &owned).unwrap();

    let expected = format!("{end_10}{end_20}{end_30}");
    assert_eq!(
        std::fs::read(root.path().join("profile_export.jsonl")).unwrap(),
        expected.as_bytes()
    );
}

fn csv_artifacts() -> ArtifactSpec {
    ArtifactSpec {
        records_csv_path: Some(PathBuf::from("profile_export.csv")),
        ..ArtifactSpec::default()
    }
}

#[test]
fn public_csv_merge_rejects_a_truncated_source_header() {
    let root = tempfile::tempdir().unwrap();
    write_shard(root.path(), 0, "profile_export.csv", b"a,b\n1,2\n");
    let malformed = write_shard(root.path(), 1, "profile_export.csv", b"a,b");

    let owned = ShardArtifactDirectories::default();
    let error = concatenate_shard_artifacts(root.path(), &csv_artifacts(), 2, &owned)
        .expect_err("a truncated source header must fail");
    let message = format!("{error:#}");
    assert!(
        message.contains(malformed.to_str().unwrap()) && message.contains("newline"),
        "error names the malformed source: {message}"
    );
    assert!(!root.path().join("profile_export.csv").exists());
}

#[test]
fn public_csv_merge_rejects_incompatible_source_columns() {
    let root = tempfile::tempdir().unwrap();
    write_shard(root.path(), 0, "profile_export.csv", b"a,b\n1,2\n");
    let incompatible = write_shard(root.path(), 1, "profile_export.csv", b"a,c\n3,4\n");

    let owned = ShardArtifactDirectories::default();
    let error = concatenate_shard_artifacts(root.path(), &csv_artifacts(), 2, &owned)
        .expect_err("an incompatible source header must fail");
    let message = format!("{error:#}");
    assert!(
        message.contains(incompatible.to_str().unwrap()) && message.contains("header"),
        "error names the incompatible source: {message}"
    );
    assert!(!root.path().join("profile_export.csv").exists());
}
