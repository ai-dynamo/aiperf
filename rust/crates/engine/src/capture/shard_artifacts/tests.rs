// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::*;
use aiperf_results::records::record_lane::RecordArtifactLane;
use uuid::Uuid;
use {
    aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::Phase,
    aiperf_core::model::metrics::RecordIngest, aiperf_core::model::metrics::TokenCounts,
};
use {
    aiperf_core::model::metrics::captured::CapturedModelOutput,
    aiperf_core::model::metrics::captured::CapturedRecord,
    aiperf_results::records::write_outputs_json, aiperf_results::records::write_raw_records_jsonl,
    aiperf_results::records::write_records_csv, aiperf_results::records::write_records_jsonl,
};

fn record(session_num: u64, phase: Phase, cancelled: bool) -> CapturedRecord {
    let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, phase);
    ingest.session_num = session_num;
    ingest.turn_index = 0;
    ingest.conversation_id = Some(format!("conversation-{session_num}"));
    ingest.canceled = cancelled;
    ingest.first_token_ns = Some(6_000_000);
    ingest.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
    ingest.tokens = TokenCounts {
        input: Some(8),
        output: Some(3),
        requested_output: Some(3),
        ..TokenCounts::default()
    };
    CapturedRecord {
        uuid: Uuid::from_u128(u128::from(session_num)),
        x_correlation_id: format!("session-{session_num}"),
        output: CapturedModelOutput::from_parts(
            &format!("answer-{session_num}"),
            Some(&format!("why-{session_num}")),
        ),
        raw: None,
        ingest,
    }
}

fn union_records() -> Vec<CapturedRecord> {
    vec![
        record(1, Phase::Profiling, false),
        record(2, Phase::Profiling, false),
        record(3, Phase::Profiling, true),
        record(4, Phase::Profiling, false),
        record(5, Phase::Profiling, false),
        record(6, Phase::Profiling, false),
        record(9, Phase::Warmup, false),
    ]
}

fn all_artifacts() -> ArtifactSpec {
    ArtifactSpec {
        records_path: Some(PathBuf::from("profile_export.jsonl")),
        raw_path: Some(PathBuf::from("profile_export_raw.jsonl")),
        records_csv_path: Some(PathBuf::from("profile_export_records.csv")),
        records_parquet_path: Some(PathBuf::from("profile_export.parquet")),
        outputs_path: Some(PathBuf::from("outputs.json")),
        inputs_path: None,
        trace: false,
        dataset_analysis_path: None,
        ..Default::default()
    }
}

fn drive_shard_lane(
    artifact_dir: &Path,
    shard_id: usize,
    slice: &[CapturedRecord],
    artifacts: &ArtifactSpec,
    config: &MetricsConfig,
) {
    let per_shard = |relative: &Option<PathBuf>| -> Option<PathBuf> {
        relative
            .as_ref()
            .map(|path| shard_artifact_path(artifact_dir, shard_id, path))
    };
    let lane = RecordArtifactLane::new(
        per_shard(&artifacts.records_path).map(|path| aiperf_results::records::RecordArtifact {
            path,
            wall_clock: crate::capture::shard_artifacts::test_outputs_wall_clock(),
        }),
        per_shard(&artifacts.raw_path).map(|path| aiperf_results::records::RecordArtifact {
            path,
            wall_clock: crate::capture::shard_artifacts::test_outputs_wall_clock(),
        }),
        per_shard(&artifacts.records_csv_path),
        per_shard(&artifacts.records_parquet_path).map(|path| {
            aiperf_results::records::RecordArtifact {
                path,
                wall_clock: crate::capture::shard_artifacts::test_outputs_wall_clock(),
            }
        }),
        per_shard(&artifacts.outputs_path).map(|path| aiperf_results::records::OutputsArtifact {
            path,
            wall_clock: crate::capture::shard_artifacts::test_outputs_wall_clock(),
        }),
        artifacts.trace,
        aiperf_core::model::metrics::RecordMetricPolicy::of(config),
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
    )
    .unwrap()
    .expect("all artifacts requested");
    for captured in slice {
        lane.write(captured, config).unwrap();
    }
    lane.finish().unwrap();
}

fn line_set(path: &Path) -> BTreeMap<String, usize> {
    let mut set = BTreeMap::new();
    if let Ok(text) = std::fs::read_to_string(path) {
        for line in text.lines() {
            *set.entry(line.to_string()).or_insert(0) += 1;
        }
    }
    set
}

struct ReadRequestCap {
    remaining: usize,
}

impl Read for ReadRequestCap {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if buffer.len() > JSONL_COPY_BUFFER_BYTES {
            return Err(io::Error::other(format!(
                "reader requested {} bytes, limit is {JSONL_COPY_BUFFER_BYTES}",
                buffer.len()
            )));
        }
        let read = self.remaining.min(buffer.len());
        buffer[..read].fill(b'x');
        self.remaining -= read;
        Ok(read)
    }
}

#[cfg(unix)]
fn assert_empty_deferred_cleanup_staging(root: &Path, expected: usize) {
    use std::os::unix::fs::MetadataExt;
    let retained: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".aiperf-staging-")
        })
        .collect();
    assert_eq!(retained.len(), expected);
    for staging in retained {
        let metadata = std::fs::symlink_metadata(&staging).unwrap();
        assert!(metadata.is_dir());
        assert_eq!(metadata.mode() & 0o777, 0o700);
        assert_eq!(metadata.uid(), unsafe { libc::geteuid() });
        assert_eq!(std::fs::read_dir(staging).unwrap().count(), 0);
    }
}

#[cfg(unix)]
#[test]
fn stage_only_shard_cleanup_retains_empty_staging_and_preserves_foreign_siblings() {
    use std::os::unix::fs::MetadataExt;
    let root = tempfile::tempdir().unwrap();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(root.path(), 1).unwrap();
    std::fs::write(shard_dir(root.path(), 0).join("records.jsonl"), b"owned\n").unwrap();
    let foreign = root.path().join("foreign-empty");
    std::fs::create_dir(&foreign).unwrap();
    let before = foreign.metadata().unwrap();
    owned.cleanup().unwrap();
    assert!(!shard_dir(root.path(), 0).exists());
    let after = foreign.metadata().unwrap();
    assert_eq!((after.dev(), after.ino()), (before.dev(), before.ino()));
    assert_empty_deferred_cleanup_staging(root.path(), 1);
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 2);
}

#[test]
fn shard_cleanup_survives_failed_concatenation_without_removing_unowned_paths() {
    let dir = tempfile::tempdir().unwrap();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(dir.path(), 2).unwrap();
    let artifacts = ArtifactSpec {
        records_path: Some("records.jsonl".into()),
        ..Default::default()
    };
    std::fs::write(
        shard_dir(dir.path(), 0).join("records.jsonl"),
        b"not JSON\n",
    )
    .unwrap();
    let unrelated = shard_dir(dir.path(), 2);
    std::fs::create_dir(&unrelated).unwrap();
    std::fs::write(unrelated.join("keep"), b"unowned").unwrap();
    assert!(concatenate_shard_artifacts(dir.path(), &artifacts, 2, &owned).is_err());
    assert!(
        shard_dir(dir.path(), 0).exists(),
        "concatenation does not own cleanup"
    );
    owned.cleanup().unwrap();
    assert!(!shard_dir(dir.path(), 0).exists());
    assert!(!shard_dir(dir.path(), 1).exists());
    assert_eq!(std::fs::read(unrelated.join("keep")).unwrap(), b"unowned");
}

/// Shard reservation retains custody of each lane for cleanup.
///
/// This does NOT pin the mechanism that keeps a run startable on a
/// filesystem rejecting `RENAME_NOREPLACE`. The staged install and the
/// exclusive create leave the same end state, so this test passes against
/// either implementation and guards the custody the cleanup path depends on,
/// not that mechanism.
///
/// That mechanism was proven separately, on two real Lustre mounts
/// on a production cluster, by calling both primitives
/// on one directory: `renameat2(..., RENAME_NOREPLACE)` returned `EINVAL`
/// while `mkdirat` succeeded. So the filesystem really does refuse the
/// staged install and accept its replacement. What is asserted here: the
/// descriptor retained at reservation still names the directory at the path.
#[cfg(unix)]
#[test]
fn shard_reservation_retains_custody_of_each_lane() {
    let dir = tempfile::tempdir().unwrap();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(dir.path(), 3).unwrap();
    for id in 0..3 {
        let path = shard_dir(dir.path(), id);
        let held = owned
            .directories
            .iter()
            .find(|(candidate, _)| candidate == &path)
            .map(|(_, directory)| directory)
            .expect("the reserved lane is retained");
        assert!(
            same_shard_directory(held, &pin_shard_directory(&path).unwrap()).unwrap(),
            "shard {id}: the retained descriptor names the directory at the path"
        );
    }
    owned.cleanup().unwrap();
    for id in 0..3 {
        assert!(!shard_dir(dir.path(), id).exists(), "lane {id} is removed");
    }
}

#[cfg(unix)]
#[test]
fn shard_cleanup_refuses_symlink_and_replaced_directory() {
    let dir = tempfile::tempdir().unwrap();
    let foreign = tempfile::tempdir().unwrap();
    std::fs::write(foreign.path().join("keep"), b"foreign").unwrap();
    let first = shard_dir(dir.path(), 0);
    std::os::unix::fs::symlink(foreign.path(), &first).unwrap();
    let mut refused = ShardArtifactDirectories::default();
    assert!(refused.reserve(dir.path(), 1).is_err());
    refused.cleanup().unwrap();
    assert!(
        std::fs::symlink_metadata(&first)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    std::fs::remove_file(&first).unwrap();

    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(dir.path(), 2).unwrap();
    std::fs::rename(&first, dir.path().join("moved-owned")).unwrap();
    std::fs::create_dir(&first).unwrap();
    std::fs::write(first.join("keep"), b"replacement").unwrap();
    assert!(owned.cleanup().is_err(), "a successor is not our directory");
    assert_eq!(std::fs::read(first.join("keep")).unwrap(), b"replacement");
    assert_eq!(
        std::fs::read(foreign.path().join("keep")).unwrap(),
        b"foreign"
    );
    assert!(
        !shard_dir(dir.path(), 1).exists(),
        "cleanup must continue past a refused directory"
    );
}

#[test]
fn shard_cleanup_preserves_replacement_after_identity_check() {
    let dir = tempfile::tempdir().unwrap();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(dir.path(), 2).unwrap();
    let first = shard_dir(dir.path(), 0);
    std::fs::write(first.join("keep"), b"owned").unwrap();
    owned.before_cleanup_capture = Some(|path| {
        let moved = path.parent().unwrap().join("moved-owned");
        std::fs::rename(path, &moved).unwrap();
        std::fs::create_dir(path).unwrap();
        std::fs::write(path.join("keep"), b"replacement").unwrap();
    });
    let result = owned.cleanup();
    #[cfg(unix)]
    assert!(format!("{:#}", result.unwrap_err()).contains("changed during cleanup capture"));
    #[cfg(windows)]
    result.unwrap();
    assert_eq!(std::fs::read(first.join("keep")).unwrap(), b"replacement");
    assert!(
        !shard_dir(dir.path(), 1).exists(),
        "unaffected sibling still cleaned"
    );
    #[cfg(unix)]
    assert_empty_deferred_cleanup_staging(dir.path(), 2);
}

#[test]
fn jsonl_concat_copy_uses_a_bounded_read_buffer() {
    let total = JSONL_COPY_BUFFER_BYTES * 8;
    let reader = ReadRequestCap { remaining: total };
    let mut output = Vec::new();

    let copied = copy_jsonl_reader(reader, &mut output)
        .expect("copy must never request more than its fixed buffer");

    assert_eq!(copied as usize, total);
    assert_eq!(output.len(), total);
}

/// Deterministic JSONL rows of `len` bytes each, newline-terminated.
fn jsonl_shard_bytes(seed: u64, lens: &[usize]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (index, &len) in lens.iter().enumerate() {
        let start = bytes.len();
        bytes.extend_from_slice(format!("{{\"shard\":{seed},\"row\":{index},\"p\":\"").as_bytes());
        while bytes.len() - start + 3 < len {
            bytes.push(b'a' + ((bytes.len() as u64 ^ seed) % 26) as u8);
        }
        bytes.extend_from_slice(b"\"}\n");
    }
    bytes
}

/// Raw shard contents that straddle the copy buffer: rows smaller than, equal
/// to, and larger than it, an empty shard, and a shard id with no file.
fn raw_shard_fixture() -> Vec<Option<Vec<u8>>> {
    let buffer = JSONL_COPY_BUFFER_BYTES;
    vec![
        Some(jsonl_shard_bytes(0, &[300, 4_096, 77])),
        Some(Vec::new()),
        None,
        Some(jsonl_shard_bytes(3, &[buffer])),
        Some(jsonl_shard_bytes(4, &[buffer - 10, 11])),
        Some(jsonl_shard_bytes(5, &[3 * buffer + 17, 512, 1])),
        Some(jsonl_shard_bytes(6, &[64])),
    ]
}

#[test]
fn raw_shard_finalize_is_byte_identical_to_shard_order_concatenation_and_releases_raw_shards() {
    let dir = tempfile::tempdir().unwrap();
    let raw = Path::new("profile_export_raw.jsonl");
    let csv = Path::new("profile_export_records.csv");
    let shards = raw_shard_fixture();
    let workers = shards.len();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(dir.path(), workers).unwrap();
    for (id, bytes) in shards.iter().enumerate() {
        // A non-raw shard artifact stays for the run's directory cleanup.
        std::fs::write(shard_artifact_path(dir.path(), id, csv), b"").unwrap();
        if let Some(bytes) = bytes {
            std::fs::write(shard_artifact_path(dir.path(), id, raw), bytes).unwrap();
        }
    }

    concatenate_shard_artifacts(
        dir.path(),
        &ArtifactSpec {
            raw_path: Some(raw.into()),
            ..Default::default()
        },
        workers,
        &owned,
    )
    .unwrap();

    let expected: Vec<u8> = shards.iter().flatten().flatten().copied().collect();
    let merged_bytes = std::fs::read(dir.path().join(raw)).unwrap();
    assert!(
        merged_bytes == expected,
        "raw finalize diverged from the shard-order concatenation ({} vs {} bytes)",
        merged_bytes.len(),
        expected.len()
    );
    for id in 0..workers {
        assert!(
            !shard_artifact_path(dir.path(), id, raw).exists(),
            "raw shard {id} is released once appended"
        );
        assert!(
            shard_artifact_path(dir.path(), id, csv).exists(),
            "non-raw shard {id} is left for directory cleanup"
        );
    }
}

#[test]
fn raw_shard_finalize_without_shard_files_creates_an_empty_file() {
    let dir = tempfile::tempdir().unwrap();
    let owned = ShardArtifactDirectories::default();
    concatenate_shard_artifacts(
        dir.path(),
        &ArtifactSpec {
            raw_path: Some("profile_export_raw.jsonl".into()),
            ..Default::default()
        },
        1,
        &owned,
    )
    .unwrap();
    assert_eq!(
        std::fs::read(dir.path().join("profile_export_raw.jsonl")).unwrap(),
        Vec::<u8>::new()
    );
}

#[cfg(unix)]
#[test]
fn raw_shard_release_removes_a_symlink_entry_not_its_target() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("foreign.jsonl");
    std::fs::write(&target, b"{\"foreign\":true}\n").unwrap();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(dir.path(), 1).unwrap();
    let raw = Path::new("profile_export_raw.jsonl");
    let link = shard_artifact_path(dir.path(), 0, raw);
    std::os::unix::fs::symlink(&target, &link).unwrap();

    concatenate_shard_artifacts(
        dir.path(),
        &ArtifactSpec {
            raw_path: Some(raw.into()),
            ..Default::default()
        },
        1,
        &owned,
    )
    .unwrap();

    assert!(
        std::fs::symlink_metadata(&link).is_err(),
        "the shard entry is gone"
    );
    assert_eq!(
        std::fs::read(&target).unwrap(),
        b"{\"foreign\":true}\n",
        "the symlink target survives"
    );
}

#[test]
fn raw_shard_release_refuses_replaced_directory_before_identity_check() {
    let dir = tempfile::tempdir().unwrap();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(dir.path(), 1).unwrap();
    let raw = Path::new("profile_export_raw.jsonl");
    let shard = shard_artifact_path(dir.path(), 0, raw);
    let owned_bytes = b"{\"owner\":true}\n";
    let replacement_bytes = b"{\"replacement\":true}\n";
    std::fs::write(&shard, owned_bytes).unwrap();

    // Swap before the identity check so early release must refuse the new lane.
    owned.before_raw_shard_identity_check = Some(|shard| {
        let lane = shard.parent().unwrap();
        let moved = lane.parent().unwrap().join("moved-owned");
        std::fs::rename(lane, &moved).unwrap();
        std::fs::create_dir(lane).unwrap();
        std::fs::write(shard, b"{\"replacement\":true}\n").unwrap();
    });
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        concatenate_shard_artifacts(
            dir.path(),
            &ArtifactSpec {
                raw_path: Some(raw.into()),
                ..Default::default()
            },
            1,
            &owned,
        )
    });

    result.unwrap();
    assert_eq!(std::fs::read(dir.path().join(raw)).unwrap(), owned_bytes);
    assert_eq!(std::fs::read(&shard).unwrap(), replacement_bytes);
    assert_eq!(
        std::fs::read(dir.path().join("moved-owned").join(raw)).unwrap(),
        owned_bytes,
        "the owned source remains recoverable at its moved path"
    );
    assert!(
        logs.contains("shard directory changed before raw shard release"),
        "{logs}"
    );
    assert!(logs.contains("best effort"), "{logs}");
    assert!(logs.contains(&shard.display().to_string()), "{logs}");
    assert!(!logs.contains("directory cleanup removes it"), "{logs}");
}

#[test]
fn raw_shard_release_preserves_replacement_and_deletes_moved_source_after_directory_swap() {
    let dir = tempfile::tempdir().unwrap();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(dir.path(), 1).unwrap();
    let raw = Path::new("profile_export_raw.jsonl");
    let shard = shard_artifact_path(dir.path(), 0, raw);
    let owned_bytes = b"{\"owner\":true}\n";
    let replacement_bytes = b"{\"replacement\":true}\n";
    std::fs::write(&shard, owned_bytes).unwrap();

    // Swap after the identity check and immediately before deletion. Pathname
    // deletion would remove the replacement; retained-handle deletion must
    // instead remove the copied source after it was renamed to moved-owned.
    owned.after_raw_shard_identity_check = Some(|shard| {
        let lane = shard.parent().unwrap();
        let moved = lane.parent().unwrap().join("moved-owned");
        std::fs::rename(lane, &moved).unwrap();
        std::fs::create_dir(lane).unwrap();
        std::fs::write(shard, b"{\"replacement\":true}\n").unwrap();
    });
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        concatenate_shard_artifacts(
            dir.path(),
            &ArtifactSpec {
                raw_path: Some(raw.into()),
                ..Default::default()
            },
            1,
            &owned,
        )
    });

    result.unwrap();
    assert_eq!(std::fs::read(dir.path().join(raw)).unwrap(), owned_bytes);
    assert_eq!(std::fs::read(&shard).unwrap(), replacement_bytes);
    assert!(
        !dir.path().join("moved-owned").join(raw).exists(),
        "the reserved handle deletes the copied source at its moved path"
    );
    assert!(
        !logs.contains("appended raw shard could not be released early"),
        "{logs}"
    );
}

#[test]
fn raw_shard_release_failure_preserves_output_and_defers_to_directory_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(dir.path(), 1).unwrap();
    let raw = Path::new("profile_export_raw.jsonl");
    let shard = shard_artifact_path(dir.path(), 0, raw);
    let expected = b"{\"shard\":0}\n";
    std::fs::write(&shard, expected).unwrap();

    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        concat_jsonl_releasing_sources_with(
            std::slice::from_ref(&shard),
            &dir.path().join(raw),
            |_| {
                Err(
                    io::Error::new(io::ErrorKind::PermissionDenied, "injected release failure")
                        .into(),
                )
            },
        )
    });

    result.unwrap();
    assert_eq!(std::fs::read(dir.path().join(raw)).unwrap(), expected);
    assert!(
        shard.exists(),
        "the failed early release leaves the shard for final cleanup"
    );
    assert!(
        logs.contains("appended raw shard could not be released early"),
        "{logs}"
    );

    owned.cleanup().unwrap();
    assert!(
        !shard_dir(dir.path(), 0).exists(),
        "final cleanup removes the retained shard"
    );
}

#[test]
fn a_failed_raw_merge_removes_a_stale_final_artifact() {
    let dir = tempfile::tempdir().unwrap();
    let raw = Path::new("profile_export_raw.jsonl");
    let artifacts = ArtifactSpec {
        raw_path: Some(raw.to_path_buf()),
        ..ArtifactSpec::default()
    };
    // A previous run published a raw artifact here; a reader must never mistake
    // it for this run's output after the merge fails.
    let final_path = dir.path().join(raw);
    std::fs::write(&final_path, b"stale prior-run raw\n").unwrap();
    // A shard whose raw "file" is a directory cannot be read, so the merge fails
    // after it has opened its temporary output.
    std::fs::create_dir_all(shard_dir(dir.path(), 1).join(raw)).unwrap();

    let owned = ShardArtifactDirectories::default();
    concatenate_shard_artifacts(dir.path(), &artifacts, 2, &owned)
        .expect_err("an unreadable raw source must fail the merge");

    assert!(
        !final_path.exists(),
        "a failed merge must not leave the previous run's raw artifact"
    );
}

#[test]
fn per_shard_concat_matches_batch_over_union() {
    let config = MetricsConfig::default();
    let records = union_records();
    let artifacts = all_artifacts();
    let workers = 3usize;

    let shard_dir_root = tempfile::tempdir().unwrap();
    let mut owned = ShardArtifactDirectories::default();
    owned.reserve(shard_dir_root.path(), workers).unwrap();
    let slices: [&[CapturedRecord]; 3] = [&records[0..3], &[], &records[3..7]];
    for (id, slice) in slices.iter().enumerate() {
        drive_shard_lane(shard_dir_root.path(), id, slice, &artifacts, &config);
    }
    assert!(
        !shard_artifact_path(
            shard_dir_root.path(),
            1,
            artifacts.records_csv_path.as_ref().unwrap()
        )
        .exists(),
        "an empty shard writes no CSV"
    );

    concatenate_shard_artifacts(shard_dir_root.path(), &artifacts, workers, &owned).unwrap();
    assert!(shard_dir(shard_dir_root.path(), 0).exists());
    owned.cleanup().unwrap();

    for id in 0..workers {
        assert!(
            !shard_dir(shard_dir_root.path(), id).exists(),
            "shard temp dir {id} removed"
        );
    }

    let batch_dir = tempfile::tempdir().unwrap();
    write_records_jsonl(
        &batch_dir.path().join("profile_export.jsonl"),
        &records,
        &config,
        false,
        &crate::capture::shard_artifacts::test_outputs_wall_clock(),
    )
    .unwrap();
    write_raw_records_jsonl(
        &batch_dir.path().join("profile_export_raw.jsonl"),
        &records,
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        &crate::capture::shard_artifacts::test_outputs_wall_clock(),
    )
    .unwrap();
    write_records_csv(
        &batch_dir.path().join("profile_export_records.csv"),
        &records,
        &config,
        false,
    )
    .unwrap();
    write_outputs_json(
        &batch_dir.path().join("outputs.json"),
        &records,
        &config,
        &crate::capture::shard_artifacts::test_outputs_wall_clock(),
    )
    .unwrap();

    assert_eq!(
        std::fs::read(shard_dir_root.path().join("profile_export.jsonl")).unwrap(),
        std::fs::read(batch_dir.path().join("profile_export.jsonl")).unwrap(),
        "merged records bytes must equal the canonical batch writer over the union"
    );
    assert_eq!(
        line_set(&shard_dir_root.path().join("profile_export_raw.jsonl")),
        line_set(&batch_dir.path().join("profile_export_raw.jsonl")),
        "raw JSONL line set must equal the batch writer over the union"
    );

    let merged_csv =
        std::fs::read_to_string(shard_dir_root.path().join("profile_export_records.csv")).unwrap();
    let batch_csv =
        std::fs::read_to_string(batch_dir.path().join("profile_export_records.csv")).unwrap();
    assert_eq!(
        merged_csv.lines().next(),
        batch_csv.lines().next(),
        "CSV header identical"
    );
    assert_eq!(
        line_set(&shard_dir_root.path().join("profile_export_records.csv")),
        line_set(&batch_dir.path().join("profile_export_records.csv")),
        "CSV line set (header once + data rows) must equal the batch writer"
    );

    // Both the merge and the batch writer sort each array by
    // `(session_num, turn_index)`, so the parsed documents compare directly.
    let merged_outputs: serde_json::Value =
        serde_json::from_slice(&std::fs::read(shard_dir_root.path().join("outputs.json")).unwrap())
            .unwrap();
    let batch_outputs: serde_json::Value =
        serde_json::from_slice(&std::fs::read(batch_dir.path().join("outputs.json")).unwrap())
            .unwrap();
    assert_eq!(merged_outputs["schema_version"], "1.1");
    assert_eq!(merged_outputs["data"].as_array().unwrap().len(), 6);
    assert_eq!(merged_outputs["warmup"].as_array().unwrap().len(), 1);
    assert_eq!(merged_outputs["warmup"][0]["session_num"], 9);
    assert_eq!(merged_outputs["warmup"][0]["benchmark_phase"], "warmup");
    assert_eq!(merged_outputs, batch_outputs);
    assert_eq!(
        std::fs::read(shard_dir_root.path().join("outputs.json")).unwrap(),
        std::fs::read(batch_dir.path().join("outputs.json")).unwrap(),
        "unique-coordinate merged bytes, including warmup, match the batch writer"
    );

    {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        let count_rows = |path: &Path| -> usize {
            let file = std::fs::File::open(path).unwrap();
            ParquetRecordBatchReaderBuilder::try_new(file)
                .unwrap()
                .metadata()
                .row_groups()
                .iter()
                .map(|rg| rg.num_rows() as usize)
                .sum()
        };
        aiperf_results::records::per_record_parquet::write_per_record_parquet(
            &batch_dir.path().join("profile_export.parquet"),
            &records
                .iter()
                .map(|captured| {
                    aiperf_results::records::per_record_parquet_row(
                        captured,
                        &config,
                        false,
                        &crate::capture::shard_artifacts::test_outputs_wall_clock(),
                    )
                })
                .collect::<Vec<_>>(),
            &aiperf_core::model::metrics::record_metric_columns(Default::default()),
            false,
        )
        .unwrap();
        assert_eq!(
            count_rows(&shard_dir_root.path().join("profile_export.parquet")),
            count_rows(&batch_dir.path().join("profile_export.parquet")),
            "merged parquet row count equals the batch writer over the union"
        );
    }
}

fn drive_worker_group_lane(
    worker_group_dir: &Path,
    slice: &[CapturedRecord],
    artifacts: &ArtifactSpec,
    config: &MetricsConfig,
) {
    std::fs::create_dir_all(worker_group_dir).unwrap();
    let in_worker_group = |relative: &Option<PathBuf>| -> Option<PathBuf> {
        relative.as_ref().map(|path| worker_group_dir.join(path))
    };
    let lane = RecordArtifactLane::new(
        in_worker_group(&artifacts.records_path).map(|path| {
            aiperf_results::records::RecordArtifact {
                path,
                wall_clock: crate::capture::shard_artifacts::test_outputs_wall_clock(),
            }
        }),
        in_worker_group(&artifacts.raw_path).map(|path| aiperf_results::records::RecordArtifact {
            path,
            wall_clock: crate::capture::shard_artifacts::test_outputs_wall_clock(),
        }),
        in_worker_group(&artifacts.records_csv_path),
        in_worker_group(&artifacts.records_parquet_path).map(|path| {
            aiperf_results::records::RecordArtifact {
                path,
                wall_clock: crate::capture::shard_artifacts::test_outputs_wall_clock(),
            }
        }),
        in_worker_group(&artifacts.outputs_path).map(|path| {
            aiperf_results::records::OutputsArtifact {
                path,
                wall_clock: crate::capture::shard_artifacts::test_outputs_wall_clock(),
            }
        }),
        artifacts.trace,
        aiperf_core::model::metrics::RecordMetricPolicy::of(config),
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
    )
    .unwrap()
    .expect("all artifacts requested");
    for captured in slice {
        lane.write(captured, config).unwrap();
    }
    lane.finish().unwrap();
}

#[test]
fn per_worker_group_concat_matches_batch_over_union() {
    let config = MetricsConfig::default();
    let records = union_records();
    let artifacts = all_artifacts();
    let worker_group_count = 3usize;

    let temp_root = tempfile::tempdir().unwrap();
    let worker_group_dirs: Vec<PathBuf> = (0..worker_group_count)
        .map(|id| temp_root.path().join(format!("worker-group-{id}")))
        .collect();
    let slices: [&[CapturedRecord]; 3] = [&records[0..3], &[], &records[3..7]];
    for (dir, slice) in worker_group_dirs.iter().zip(slices) {
        drive_worker_group_lane(dir, slice, &artifacts, &config);
    }

    let run_dir = tempfile::tempdir().unwrap();
    concatenate_worker_group_artifacts(&worker_group_dirs, run_dir.path(), &artifacts).unwrap();

    for dir in &worker_group_dirs {
        assert!(
            dir.exists(),
            "worker group dir {} must survive concat",
            dir.display()
        );
    }

    let batch_dir = tempfile::tempdir().unwrap();
    write_records_jsonl(
        &batch_dir.path().join("profile_export.jsonl"),
        &records,
        &config,
        false,
        &crate::capture::shard_artifacts::test_outputs_wall_clock(),
    )
    .unwrap();
    write_raw_records_jsonl(
        &batch_dir.path().join("profile_export_raw.jsonl"),
        &records,
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        &crate::capture::shard_artifacts::test_outputs_wall_clock(),
    )
    .unwrap();
    write_records_csv(
        &batch_dir.path().join("profile_export_records.csv"),
        &records,
        &config,
        false,
    )
    .unwrap();
    write_outputs_json(
        &batch_dir.path().join("outputs.json"),
        &records,
        &config,
        &crate::capture::shard_artifacts::test_outputs_wall_clock(),
    )
    .unwrap();

    for name in ["profile_export.jsonl", "profile_export_raw.jsonl"] {
        assert_eq!(
            line_set(&run_dir.path().join(name)),
            line_set(&batch_dir.path().join(name)),
            "{name} line set must equal the batch writer over the union"
        );
    }
    assert_eq!(
        line_set(&run_dir.path().join("profile_export_records.csv")),
        line_set(&batch_dir.path().join("profile_export_records.csv")),
        "CSV line set (header once + data rows) must equal the batch writer"
    );
    // Both the merge and the batch writer sort each array by
    // `(session_num, turn_index)`, so the parsed documents compare directly.
    let merged_outputs: serde_json::Value =
        serde_json::from_slice(&std::fs::read(run_dir.path().join("outputs.json")).unwrap())
            .unwrap();
    let batch_outputs: serde_json::Value =
        serde_json::from_slice(&std::fs::read(batch_dir.path().join("outputs.json")).unwrap())
            .unwrap();
    assert_eq!(
        merged_outputs["data"].as_array().unwrap().len(),
        6,
        "six profiling records, warmup in its own array"
    );
    assert_eq!(merged_outputs["warmup"].as_array().unwrap().len(), 1);
    assert_eq!(
        merged_outputs, batch_outputs,
        "merged outputs.json must equal the batch writer over the union"
    );
    assert_eq!(
        std::fs::read(run_dir.path().join("outputs.json")).unwrap(),
        std::fs::read(batch_dir.path().join("outputs.json")).unwrap(),
        "unique-coordinate worker-group bytes, including warmup, match the batch writer"
    );

    {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        let count_rows = |path: &Path| -> usize {
            let file = std::fs::File::open(path).unwrap();
            ParquetRecordBatchReaderBuilder::try_new(file)
                .unwrap()
                .metadata()
                .row_groups()
                .iter()
                .map(|rg| rg.num_rows() as usize)
                .sum()
        };
        aiperf_results::records::per_record_parquet::write_per_record_parquet(
            &batch_dir.path().join("profile_export.parquet"),
            &records
                .iter()
                .map(|captured| {
                    aiperf_results::records::per_record_parquet_row(
                        captured,
                        &config,
                        false,
                        &crate::capture::shard_artifacts::test_outputs_wall_clock(),
                    )
                })
                .collect::<Vec<_>>(),
            &aiperf_core::model::metrics::record_metric_columns(Default::default()),
            false,
        )
        .unwrap();
        assert_eq!(
            count_rows(&run_dir.path().join("profile_export.parquet")),
            count_rows(&batch_dir.path().join("profile_export.parquet")),
            "merged parquet row count equals the batch writer over the union"
        );
    }
}

#[test]
fn in_process_jsonl_merges_fail_closed_on_missing_eager_sources() {
    let config = MetricsConfig::default();
    let records = union_records();
    let artifacts = ArtifactSpec {
        records_path: Some(PathBuf::from("profile_export.jsonl")),
        raw_path: Some(PathBuf::from("profile_export_raw.jsonl")),
        ..ArtifactSpec::default()
    };

    // Records are merged by completion order and every shard writes them
    // eagerly, so an absent one is an incomplete source set. The raw lane is
    // byte-appended and released as it goes, so an absent raw shard contributes
    // nothing rather than failing.
    for missing_name in ["profile_export.jsonl"] {
        let dir = tempfile::tempdir().unwrap();
        for (shard_id, captured) in records[..2].iter().enumerate() {
            drive_shard_lane(
                dir.path(),
                shard_id,
                std::slice::from_ref(captured),
                &artifacts,
                &config,
            );
        }
        let missing = shard_dir(dir.path(), 1).join(missing_name);
        std::fs::remove_file(&missing).unwrap();

        let owned = ShardArtifactDirectories::default();
        let error = concatenate_shard_artifacts(dir.path(), &artifacts, 2, &owned)
            .expect_err("a missing eager JSONL source must fail the merge");
        let message = format!("{error:#}");
        assert!(
            message.contains("missing") && message.contains(missing.to_str().unwrap()),
            "the error must name the missing source: {message}"
        );
        assert!(
            !dir.path().join(missing_name).exists(),
            "a failed merge must not leave a partial or stale {missing_name}"
        );
    }
}

#[test]
fn outputs_merges_fail_closed_on_missing_sources_for_both_topologies() {
    let config = MetricsConfig::default();
    let artifacts = ArtifactSpec {
        outputs_path: Some(PathBuf::from("outputs.json")),
        ..ArtifactSpec::default()
    };

    let shard_root = tempfile::tempdir().unwrap();
    for shard_id in 0..2 {
        drive_shard_lane(shard_root.path(), shard_id, &[], &artifacts, &config);
    }
    let missing = shard_dir(shard_root.path(), 1).join("outputs.json");
    std::fs::remove_file(&missing).unwrap();
    let owned = ShardArtifactDirectories::default();
    let error = concatenate_shard_artifacts(shard_root.path(), &artifacts, 2, &owned)
        .expect_err("an in-process shard without outputs.json must fail the merge");
    let message = format!("{error:#}");
    assert!(
        message.contains(missing.to_str().unwrap()),
        "the error must name the missing in-process source: {message}"
    );
    assert!(!shard_root.path().join("outputs.json").exists());

    let distributed_root = tempfile::tempdir().unwrap();
    let worker_group_dirs = (0..2)
        .map(|id| distributed_root.path().join(format!("worker-group-{id}")))
        .collect::<Vec<_>>();
    for dir in &worker_group_dirs {
        drive_worker_group_lane(dir, &[], &artifacts, &config);
    }
    let missing = worker_group_dirs[1].join("outputs.json");
    std::fs::remove_file(&missing).unwrap();
    let final_dir = distributed_root.path().join("final");
    let error = concatenate_worker_group_artifacts(&worker_group_dirs, &final_dir, &artifacts)
        .expect_err("a worker group without outputs.json must fail the merge");
    let message = format!("{error:#}");
    assert!(
        message.contains(missing.to_str().unwrap()),
        "the error must name the missing worker-group source: {message}"
    );
    assert!(!final_dir.join("outputs.json").exists());
}

#[test]
fn all_empty_shards_leave_empty_jsonl_and_no_csv() {
    let config = MetricsConfig::default();
    let artifacts = all_artifacts();
    let workers = 2usize;
    let dir = tempfile::tempdir().unwrap();
    let owned = ShardArtifactDirectories::default();
    for id in 0..workers {
        drive_shard_lane(dir.path(), id, &[], &artifacts, &config);
    }
    concatenate_shard_artifacts(dir.path(), &artifacts, workers, &owned).unwrap();

    for name in ["profile_export.jsonl", "profile_export_raw.jsonl"] {
        let bytes = std::fs::read(dir.path().join(name)).unwrap();
        assert!(bytes.is_empty(), "{name} is an empty file");
    }
    assert!(!dir.path().join("profile_export_records.csv").exists());
    assert!(!dir.path().join("profile_export.parquet").exists());
    let outputs: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("outputs.json")).unwrap()).unwrap();
    assert_eq!(outputs["data"].as_array().unwrap().len(), 0);
    assert_eq!(outputs["warmup"].as_array().unwrap().len(), 0);
}

/// Shard `outputs.json` documents with interleaved `(session_num, turn_index)`
/// keys merge into one document whose `data` and `warmup` arrays are each fully
/// sorted, matching the batch writer's ordering over the same records.
#[test]
fn concat_outputs_json_sorts_interleaved_shards() {
    let dir = tempfile::tempdir().unwrap();
    let row = |session: u64, turn: u64, phase: &str| {
        format!(
            "{{\"session_num\":{session},\"conversation_id\":\"\",\"turn_index\":{turn},\
             \"x_request_id\":\"00000000-0000-0000-0000-000000000000\",\
             \"benchmark_phase\":\"{phase}\",\"request_start_ns\":null,\
             \"request_end_ns\":null,\"request_start_monotonic_ns\":0,\
             \"request_end_monotonic_ns\":0,\"metrics\":{{}},\"response_text\":null}}"
        )
    };
    let write_shard = |name: &str, data: String, warmup: String| -> PathBuf {
        let path = dir.path().join(name);
        std::fs::write(
            &path,
            format!("{{\"schema_version\":\"1.1\",\"data\":[{data}],\"warmup\":[{warmup}]}}"),
        )
        .unwrap();
        path
    };
    let shards = vec![
        write_shard("a.json", row(5, 0, "profiling"), row(7, 0, "warmup")),
        write_shard(
            "b.json",
            format!("{},{}", row(1, 1, "profiling"), row(1, 0, "profiling")),
            String::new(),
        ),
        write_shard("c.json", String::new(), row(2, 0, "warmup")),
    ];
    let final_path = dir.path().join("merged.json");

    concat_outputs_json(&shards, &final_path).unwrap();

    let merged: serde_json::Value =
        serde_json::from_slice(&std::fs::read(final_path).unwrap()).unwrap();
    let keys = |array: &serde_json::Value| -> Vec<(u64, u64)> {
        array
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["session_num"].as_u64().unwrap(),
                    row["turn_index"].as_u64().unwrap(),
                )
            })
            .collect()
    };
    assert_eq!(merged["schema_version"], "1.1");
    assert_eq!(
        keys(&merged["data"]),
        vec![(1, 0), (1, 1), (5, 0)],
        "data rows sorted by (session_num, turn_index)"
    );
    assert_eq!(
        keys(&merged["warmup"]),
        vec![(2, 0), (7, 0)],
        "warmup rows sorted by (session_num, turn_index)"
    );
}

#[test]
fn concat_outputs_json_fifty_thousand_rows_emits_no_memory_warning() {
    let dir = tempfile::tempdir().unwrap();
    let mut shards = Vec::new();
    for shard in 0..34_u64 {
        let rows: Vec<_> = (0..1_471_u64)
            .map(|row| {
                let arrival = shard * 1_471 + row;
                serde_json::json!({
                    "session_num": 50_014 - arrival,
                    "conversation_id": "",
                    "turn_index": 0,
                    "x_request_id": "00000000-0000-0000-0000-000000000000",
                    "benchmark_phase": "profiling",
                    "request_start_ns": null,
                    "request_end_ns": null,
                    "request_start_monotonic_ns": 0,
                    "request_end_monotonic_ns": 0,
                    "metrics": {},
                    "response_text": null,
                    "arrival": arrival,
                })
            })
            .collect();
        let path = dir.path().join(format!("shard-{shard}.json"));
        std::fs::write(
            &path,
            serde_json::to_vec(
                &serde_json::json!({"schema_version": "1.1", "data": rows, "warmup": []}),
            )
            .unwrap(),
        )
        .unwrap();
        shards.push(path);
    }
    let final_path = dir.path().join("outputs.json");
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        concat_outputs_json(&shards, &final_path)
    });
    result.unwrap();
    assert!(!logs.contains("materializes"), "{logs}");
    assert!(!logs.contains("held in memory"), "{logs}");
    assert!(!logs.contains("--no-export-outputs-json"), "{logs}");
}

#[test]
fn descendant_rows_survive_resident_projection_and_distributed_merge() {
    use aiperf_core::model::distributed::ModuloWorkerGroupPartition;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use bytes::Bytes;
    use {
        aiperf_workloads::dataset::model::BranchId, aiperf_workloads::dataset::model::Conversation,
        aiperf_workloads::dataset::model::ConversationBranch,
        aiperf_workloads::dataset::model::ConversationBranchMode,
        aiperf_workloads::dataset::model::ConversationContextMode,
        aiperf_workloads::dataset::model::DagMetadata,
        aiperf_workloads::dataset::model::DispatchTiming,
        aiperf_workloads::dataset::model::SessionId, aiperf_workloads::dataset::model::Turn,
    };
    use {
        aiperf_workloads::multiturn::NativeDatasetConversationSource,
        aiperf_workloads::multiturn::PreparedEndpointTableResolver,
        aiperf_workloads::multiturn::PreparedTurnEndpointResolver,
    };

    let mut store = LayeredSegmentBuilder::new();
    let message = store
        .intern_message(
            "user",
            Bytes::from_static(br#"{"role":"user","content":"hello"}"#),
            vec![1_u32].into_boxed_slice(),
        )
        .unwrap();
    let mut conversations = Vec::new();
    for (root_id, child_id) in [("z-root", "z-child"), ("a-root", "a-child")] {
        let branch_id = BranchId::from(format!("{root_id}:0").as_str());
        let mut root = Conversation::new(root_id);
        root.turns.push(Turn {
            body: smallvec::smallvec![message],
            branch_ids: smallvec::smallvec![branch_id.clone()],
            input_tokens: Some(1),
            ..Turn::default()
        });
        root.dag = Some(DagMetadata {
            branches: smallvec::smallvec![ConversationBranch {
                branch_id,
                child_conversation_ids: smallvec::smallvec![SessionId::from(child_id)],
                mode: ConversationBranchMode::Spawn,
                dispatch_timing: DispatchTiming::Post,
                background: false,
            }],
            is_root: true,
            agent_depth: 0,
            parent_conversation_id: None,
            root_conversation_id: SessionId::from(root_id),
        });
        let mut child = Conversation::new(child_id);
        child.turns.push(Turn {
            body: smallvec::smallvec![message],
            input_tokens: Some(1),
            ..Turn::default()
        });
        child.dag = Some(DagMetadata {
            branches: smallvec::smallvec![],
            is_root: false,
            agent_depth: 1,
            parent_conversation_id: Some(SessionId::from(root_id)),
            root_conversation_id: SessionId::from(root_id),
        });
        conversations.extend([root, child]);
    }
    let dataset = aiperf_workloads::dataset::Dataset::new(
        conversations,
        Arc::new(store.freeze().expect("seal test store")),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithoutResponses,
    )
    .unwrap();
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(Arc::new(dataset));
    assert_eq!(view.sampleable_positions().collect::<Vec<_>>(), [0, 2]);

    let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap();
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig::default(),
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver> = std::rc::Rc::new(
        PreparedEndpointTableResolver::single(
            std::rc::Rc::new(table),
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let dir = tempfile::tempdir().unwrap();
    let artifacts = ArtifactSpec {
        inputs_path: Some(PathBuf::from("inputs.json")),
        ..ArtifactSpec::default()
    };
    let write_source = |path: &Path, partition| {
        let source =
            NativeDatasetConversationSource::sequential_with_prepared_resolver_for_partition(
                view.clone(),
                "test-model",
                2,
                resolver.clone(),
                partition,
            )
            .unwrap();
        let rows = source
            .build_input_payloads()
            .unwrap()
            .unwrap()
            .into_iter()
            .map(|row| aiperf_core::model::metrics::captured::InputSession {
                session_id: row.session_id,
                payloads: row.payloads,
            })
            .collect::<Vec<_>>();
        aiperf_results::records::write_inputs_json(path, &rows).unwrap();
    };
    let full_path = dir.path().join("full.json");
    write_source(&full_path, None);
    let worker_group_dirs = (0..2)
        .map(|id| {
            let worker_dir = dir.path().join(format!("worker-group-{id}"));
            std::fs::create_dir(&worker_dir).unwrap();
            write_source(
                &worker_dir.join("inputs.json"),
                Some(ModuloWorkerGroupPartition::new(id, 2).unwrap()),
            );
            worker_dir
        })
        .collect::<Vec<_>>();
    merge_worker_group_inputs_json(&worker_group_dirs, dir.path(), &artifacts).unwrap();
    let merged_bytes = std::fs::read(dir.path().join("inputs.json")).unwrap();
    let full_bytes = std::fs::read(&full_path).unwrap();
    // Byte-identity with the single-process writer, not merely parsed-value equality:
    // the merge streams the interleaved rows through the same layout owner, so the
    // distributed artifact is exactly what one worker group would have written.
    assert_eq!(
        merged_bytes, full_bytes,
        "merged inputs.json must be byte-identical to the single-process document"
    );
    let merged: serde_json::Value = serde_json::from_slice(&merged_bytes).unwrap();
    let full: serde_json::Value = serde_json::from_slice(&full_bytes).unwrap();
    assert_eq!(merged, full);
    assert_eq!(
        merged["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["session_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["z-root", "z-child", "a-root", "a-child"]
    );
}

/// Each worker group's file covers only its round-robin slice (`position % C == worker_group_id`),
/// so the controller must union them and restore resident insertion order. Session ids
/// deliberately do not sort in resident order, and request bodies must keep their key
/// order and values in the single-process indented layout.
#[test]
fn merged_inputs_json_reinterleaves_nonlexical_ids_and_indents_bodies() {
    let dir = tempfile::tempdir().unwrap();
    let artifacts = ArtifactSpec {
        inputs_path: Some(PathBuf::from("inputs.json")),
        ..ArtifactSpec::default()
    };
    let resident_ids = ["z-2", "a-9", "m-1", "x-0", "b-7", "q-3", "c-4"];
    let worker_group_count = 3usize;
    let worker_group_dirs: Vec<PathBuf> = (0..worker_group_count)
        .map(|worker_group_id| dir.path().join(format!("worker-group-{worker_group_id}")))
        .collect();
    for (worker_group_id, worker_group_dir) in worker_group_dirs.iter().enumerate() {
        std::fs::create_dir_all(worker_group_dir).unwrap();
        let rows = resident_ids
            .iter()
            .enumerate()
            .filter(|(position, _)| position % worker_group_count == worker_group_id)
            .map(|(position, session_id)| {
                format!(
                    r#"{{"session_id":"{session_id}","payloads":[{{"source_position" : {position}, "kind":"raw"}}]}}"#
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        std::fs::write(
            worker_group_dir.join("inputs.json"),
            format!(r#"{{"data":[{rows}]}}"#),
        )
        .unwrap();
    }

    merge_worker_group_inputs_json(&worker_group_dirs, dir.path(), &artifacts).unwrap();

    let bytes = std::fs::read(dir.path().join("inputs.json")).unwrap();
    let merged: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let ids: Vec<&str> = merged["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["session_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids, resident_ids,
        "union must preserve resident insertion order"
    );
    // Bodies keep their key order and values, re-emitted in the
    // single-process writer's indented layout with no trailing newline.
    for (position, row) in merged["data"].as_array().unwrap().iter().enumerate() {
        let body = row["payloads"][0].as_object().unwrap();
        assert_eq!(
            body.keys().map(String::as_str).collect::<Vec<_>>(),
            ["source_position", "kind"]
        );
        assert_eq!(body["source_position"], position);
    }
    assert!(bytes.windows(2).any(|w| w == b"{\n"));
    assert!(!bytes.ends_with(b"\n"));
}

#[test]
fn merged_inputs_json_skips_a_partial_worker_group_set() {
    let dir = tempfile::tempdir().unwrap();
    let artifacts = ArtifactSpec {
        inputs_path: Some(PathBuf::from("inputs.json")),
        ..ArtifactSpec::default()
    };
    let worker_group_dirs = vec![
        dir.path().join("worker-group-0"),
        dir.path().join("worker-group-1"),
    ];
    std::fs::create_dir_all(&worker_group_dirs[0]).unwrap();
    std::fs::write(
        worker_group_dirs[0].join("inputs.json"),
        r#"{"data":[{"session_id":"z-2","payloads":[{"raw" : true}]}]}"#,
    )
    .unwrap();

    let final_path = dir.path().join("inputs.json");
    std::fs::write(&final_path, b"stale prior-run artifact").unwrap();

    merge_worker_group_inputs_json(&worker_group_dirs, dir.path(), &artifacts)
        .expect("a partial worker-group inputs.json set skips publication");

    assert!(
        !final_path.exists(),
        "partial merge must remove a stale final artifact instead of exposing it"
    );
}

/// A mid-publication failure must not destroy the previous complete artifact:
/// the merger writes a staging sibling and renames only after the document is
/// fsynced, so an injected failure before the rename leaves `inputs.json`
/// untouched instead of truncating it.
#[test]
fn merged_inputs_json_publication_failure_preserves_the_previous_artifact() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            aiperf_results::records::inject_inputs_publish_failure(false);
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let artifacts = ArtifactSpec {
        inputs_path: Some(PathBuf::from("inputs.json")),
        ..ArtifactSpec::default()
    };
    let worker_group_dirs = vec![dir.path().join("worker-group-0")];
    std::fs::create_dir_all(&worker_group_dirs[0]).unwrap();
    std::fs::write(
        worker_group_dirs[0].join("inputs.json"),
        r#"{"data":[{"session_id":"s-1","payloads":[{"kind":"raw"}]}]}"#,
    )
    .unwrap();
    let final_path = dir.path().join("inputs.json");
    std::fs::write(&final_path, b"previous complete document").unwrap();

    aiperf_results::records::inject_inputs_publish_failure(true);
    let _reset = Reset;
    let error = merge_worker_group_inputs_json(&worker_group_dirs, dir.path(), &artifacts)
        .expect_err("an injected publication failure must fail the merge");
    assert!(
        format!("{error:#}").contains("injected inputs publication failure"),
        "{error:#}"
    );
    assert_eq!(
        std::fs::read(&final_path).unwrap(),
        b"previous complete document",
        "a failed merge must preserve the previous complete artifact"
    );
    // The exact directory contents prove every staging sibling is removed on
    // the error path without depending on the staging naming scheme.
    let mut names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["inputs.json", "worker-group-0"]);
}

/// A directory-sync failure after the rename must not fail the controller: the
/// complete merged document is already at the published path, so the merge
/// degrades to a labelled warning instead of turning a previously-successful run
/// into a failed one. This is the caller that distinguishes
/// `InputsCommitStateError` from a real publication failure.
#[test]
fn merged_inputs_json_directory_sync_failure_degrades_without_failing_the_merge() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            aiperf_results::results_layout::inject_directory_sync_failure(false);
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let artifacts = ArtifactSpec {
        inputs_path: Some(PathBuf::from("inputs.json")),
        ..ArtifactSpec::default()
    };
    let worker_group_dirs = vec![dir.path().join("worker-group-0")];
    std::fs::create_dir_all(&worker_group_dirs[0]).unwrap();
    std::fs::write(
        worker_group_dirs[0].join("inputs.json"),
        r#"{"data":[{"session_id":"s-1","payloads":[{"kind":"raw"}]}]}"#,
    )
    .unwrap();
    let final_path = dir.path().join("inputs.json");

    merge_worker_group_inputs_json(&worker_group_dirs, dir.path(), &artifacts)
        .expect("the successful merge establishes the complete expected document");
    let expected = std::fs::read(&final_path).unwrap();
    std::fs::remove_file(&final_path).unwrap();

    aiperf_results::results_layout::inject_directory_sync_failure(true);
    let _reset = Reset;
    merge_worker_group_inputs_json(&worker_group_dirs, dir.path(), &artifacts)
        .expect("an unconfirmed directory sync must not fail the merge");
    let published = std::fs::read(&final_path).unwrap();
    assert_eq!(
        published, expected,
        "the degraded merge must preserve the complete successful-merge bytes"
    );
}

/// Two worker groups: group 1 was evicted after posting DONE, so the controller
/// merges only surviving group 0. If group 0's records JSONL never landed, the
/// merge must fail instead of publishing an empty records artifact beside a report
/// that counts group 0's requests.
#[test]
fn worker_group_records_merge_fails_closed_on_a_missing_surviving_source() {
    let dir = tempfile::tempdir().unwrap();
    let artifacts = ArtifactSpec {
        records_path: Some(PathBuf::from("profile_export.jsonl")),
        raw_path: Some(PathBuf::from("profile_export_raw.jsonl")),
        ..ArtifactSpec::default()
    };
    let evicted = dir.path().join("worker-group-1");
    std::fs::create_dir_all(&evicted).unwrap();
    std::fs::write(
        evicted.join("profile_export.jsonl"),
        b"{\"evicted\":true}\n",
    )
    .unwrap();
    let surviving = dir.path().join("worker-group-0");
    std::fs::create_dir_all(&surviving).unwrap();
    let final_dir = dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let final_path = final_dir.join("profile_export.jsonl");
    std::fs::write(&final_path, b"stale prior-run artifact\n").unwrap();

    let error = concatenate_worker_group_artifacts(
        std::slice::from_ref(&surviving),
        &final_dir,
        &artifacts,
    )
    .expect_err("a surviving worker group without its records JSONL must fail the merge");
    let message = format!("{error:#}");
    assert!(
        message.contains("worker-group-0"),
        "the error must name the missing surviving source: {message}"
    );
    assert!(
        !final_path.exists(),
        "a failed merge must not leave a stale or partial records artifact"
    );

    // Once the surviving group's eager (possibly empty) lane file has landed, the
    // merge publishes exactly its rows and never the evicted group's.
    std::fs::write(
        surviving.join("profile_export.jsonl"),
        b"{\"survivor\":0}\n",
    )
    .unwrap();
    std::fs::write(surviving.join("profile_export_raw.jsonl"), b"").unwrap();
    concatenate_worker_group_artifacts(std::slice::from_ref(&surviving), &final_dir, &artifacts)
        .expect("a complete surviving set merges");
    assert_eq!(
        std::fs::read(&final_path).unwrap(),
        b"{\"survivor\":0}\n".to_vec()
    );
}

#[test]
fn worker_group_sidecar_jsonl_tolerates_a_group_that_wrote_none() {
    let dir = tempfile::tempdir().unwrap();
    let worker_group_dirs = vec![
        dir.path().join("worker-group-0"),
        dir.path().join("worker-group-1"),
    ];
    std::fs::create_dir_all(&worker_group_dirs[0]).unwrap();
    std::fs::write(
        worker_group_dirs[0].join("media.jsonl"),
        b"{\"primary\":0}\n",
    )
    .unwrap();
    concatenate_worker_group_jsonl(&worker_group_dirs, dir.path(), Path::new("media.jsonl"))
        .expect("a primary-only sidecar merges without the other groups");
    assert_eq!(
        std::fs::read(dir.path().join("media.jsonl")).unwrap(),
        b"{\"primary\":0}\n".to_vec()
    );
}

#[test]
fn merged_inputs_json_is_a_noop_without_worker_group_files() {
    let dir = tempfile::tempdir().unwrap();
    let artifacts = ArtifactSpec {
        inputs_path: Some(PathBuf::from("inputs.json")),
        ..ArtifactSpec::default()
    };
    let worker_group_dirs = vec![
        dir.path().join("worker-group-0"),
        dir.path().join("worker-group-1"),
    ];
    let final_path = dir.path().join("inputs.json");
    std::fs::write(&final_path, b"stale prior-run artifact").unwrap();

    merge_worker_group_inputs_json(&worker_group_dirs, dir.path(), &artifacts).unwrap();
    assert!(
        !final_path.exists(),
        "all-absent merge must remove a stale final artifact without publishing a warning"
    );
}

fn merge_rows(rows: &[&[&str]]) -> (tempfile::TempDir, Vec<PathBuf>, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let paths = rows
        .iter()
        .enumerate()
        .map(|(index, lines)| {
            let path = dir.path().join(format!("shard-{index}.jsonl"));
            std::fs::write(&path, lines.concat()).unwrap();
            path
        })
        .collect();
    let out = dir.path().join("out.jsonl");
    (dir, paths, out)
}

fn row(end: i64, id: &str) -> String {
    let uuid = id
        .bytes()
        .fold(0_u128, |value, byte| (value << 8) | u128::from(byte));
    keyed_row(end, None, uuid, id)
}

fn keyed_row(end: i64, dispatch: Option<usize>, uuid: u128, id: &str) -> String {
    let dispatch = dispatch.map_or_else(|| "null".to_owned(), |value| value.to_string());
    let uuid = Uuid::from_u128(uuid);
    format!(
        "{{\"metadata\":{{\"x\":\"{id}\",\"request_end_monotonic_ns\":{end},\
         \"global_dispatch_index\":{dispatch},\"x_request_id\":\"{uuid}\"}}}}\n"
    )
}

fn merged_ids(out: &Path) -> Vec<String> {
    std::fs::read_to_string(out)
        .unwrap()
        .lines()
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line).unwrap()["metadata"]["x"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect()
}

#[test]
fn sharded_records_merge_into_run_wide_completion_order() {
    let (a0, a1, a2) = (row(10, "a0"), row(40, "a1"), row(41, "a2"));
    let (b0, b1) = (row(5, "b0"), row(40, "b1"));
    let (_dir, paths, out) = merge_rows(&[&[&a0, &a1, &a2], &[&b0, &b1]]);
    merge_jsonl_by_completion(&paths, &out).unwrap();
    assert_eq!(merged_ids(&out), ["b0", "a0", "a1", "b1", "a2"]);
}

#[test]
fn equal_terminal_rows_use_dispatch_and_uuid_tiebreaks() {
    let dispatch_100 = keyed_row(40, Some(100), 1, "dispatch-100");
    let uuid_high = keyed_row(40, Some(2), 200, "uuid-high");
    let dispatch_1 = keyed_row(40, Some(1), 100, "dispatch-1");
    let uuid_low = keyed_row(40, Some(2), 2, "uuid-low");
    let (_dir, paths, out) = merge_rows(&[&[&uuid_high, &dispatch_100], &[&dispatch_1, &uuid_low]]);

    merge_jsonl_by_completion(&paths, &out).unwrap();

    assert_eq!(
        merged_ids(&out),
        ["dispatch-1", "uuid-low", "uuid-high", "dispatch-100"]
    );
}

#[test]
fn descending_shard_rows_are_sorted_into_canonical_order() {
    let (a0, a1) = (row(30, "a0"), row(10, "a1"));
    let b0 = row(20, "b0");
    let (_dir, paths, out) = merge_rows(&[&[&a0, &a1], &[&b0]]);
    merge_jsonl_by_completion(&paths, &out).unwrap();
    assert_eq!(merged_ids(&out), ["a1", "b0", "a0"]);
}

#[test]
fn malformed_shard_rows_fail_the_merge_with_context_and_publish_nothing() {
    let good = row(1, "ok");
    for (bad, why) in [
        (
            "{\"metadata\":{\"request_end_monotonic_ns\":",
            "truncated JSON",
        ),
        (
            "{\"metadata\":{\"request_end_monotonic_ns\":\"5\"}}\n",
            "string key",
        ),
        ("{\"metadata\":{}}\n", "missing key"),
    ] {
        let (_dir, paths, out) = merge_rows(&[&[&good, bad]]);
        let error = format!("{:#}", merge_jsonl_by_completion(&paths, &out).unwrap_err());
        assert!(error.contains("shard-0.jsonl row 2"), "{why}: {error}");
        assert!(!out.exists(), "{why}: no partial merged artifact");
    }
}

fn csv_sources(second: &[u8]) -> (tempfile::TempDir, Vec<PathBuf>, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let paths = [b"a,b\n1,2\n".as_slice(), second]
        .iter()
        .enumerate()
        .map(|(index, bytes)| {
            let path = dir.path().join(format!("shard-{index}.csv"));
            std::fs::write(&path, bytes).unwrap();
            path
        })
        .collect();
    let out = dir.path().join("merged.csv");
    (dir, paths, out)
}

#[test]
fn csv_merge_rejects_a_truncated_source_header() {
    let (_dir, paths, out) = csv_sources(b"a,b");

    let error = concat_csv(&paths, &out).expect_err("a truncated CSV header must fail");
    let message = format!("{error:#}");
    assert!(
        message.contains("shard-1.csv") && message.contains("newline"),
        "the error must name the malformed source and its defect: {message}"
    );
    assert!(!out.exists(), "a failed CSV merge publishes nothing");
}

#[test]
fn csv_merge_rejects_incompatible_source_columns() {
    let (_dir, paths, out) = csv_sources(b"a,c\n3,4\n");

    let error = concat_csv(&paths, &out).expect_err("incompatible CSV columns must fail");
    let message = format!("{error:#}");
    assert!(
        message.contains("shard-1.csv") && message.contains("header"),
        "the error must name the incompatible source and its header: {message}"
    );
    assert!(!out.exists(), "a failed CSV merge publishes nothing");
}
