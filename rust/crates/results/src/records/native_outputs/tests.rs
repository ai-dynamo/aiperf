// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native sorter, shard-streaming, and atomic-publication controls.

use super::*;
use serde_json::json;

fn seed(spool: &mut NativeOutputsSpool, phase: Phase, session: u64, turn: u64, arrival: u64) {
    let row = format!("    {{\"arrival\":{arrival}}}");
    spool.append(phase, session, turn, &row).unwrap();
}

fn arrivals(document: &Value, array: &str) -> Vec<u64> {
    document[array]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["arrival"].as_u64().unwrap())
        .collect()
}

/// A merge-eligible native row carrying every mandatory field plus the
/// `arrival` marker these tests use to observe document order.
fn row(session: u64, turn: u64, arrival: u64) -> Value {
    json!({
        "session_num": session,
        "conversation_id": "",
        "turn_index": turn,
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
}

#[test]
fn equal_coordinates_keep_arrival_order_and_phase_partition() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("outputs.json");
    let mut spool = NativeOutputsSpool::new(&path).unwrap();
    seed(&mut spool, Phase::Warmup, 1, 0, 30);
    seed(&mut spool, Phase::Profiling, 2, 0, 20);
    seed(&mut spool, Phase::Profiling, 1, 0, 10);
    seed(&mut spool, Phase::Profiling, 1, 0, 11);
    seed(&mut spool, Phase::Warmup, 1, 0, 31);
    spool.finish(&path).unwrap();
    let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(arrivals(&document, "data"), [10, 11, 20]);
    assert_eq!(arrivals(&document, "warmup"), [30, 31]);
}

#[test]
fn empty_document_matches_the_existing_native_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("outputs.json");
    NativeOutputsSpool::new(&path)
        .unwrap()
        .finish(&path)
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(path).unwrap(),
        "{\n  \"schema_version\": \"1.1\",\n  \"data\": [],\n  \"warmup\": []\n}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn spool_files_live_beside_the_destination() {
    use std::os::fd::AsRawFd;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested/outputs.json");
    let spool = NativeOutputsSpool::new(&path).unwrap();
    for file in [&spool.payload, &spool.indices[0], &spool.indices[1]] {
        let spool_path = std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).unwrap();
        assert_eq!(spool_path.parent(), path.parent());
    }
}

#[cfg(unix)]
#[test]
fn published_document_uses_native_export_permissions() {
    use std::os::unix::fs::PermissionsExt;

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(published_document_uses_native_export_permissions)
        ),
        &[],
    ) {
        return;
    }
    // umask is process-global, so this probe runs in an isolated child. Use a
    // non-default mask so forcing 0644 cannot accidentally satisfy the assertion.
    let umask = 0o027;
    let previous_umask = unsafe { libc::umask(umask) };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("outputs.json");
    NativeOutputsSpool::new(&path)
        .unwrap()
        .finish(&path)
        .unwrap();
    assert_eq!(
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777,
        0o640
    );
    unsafe { libc::umask(previous_umask) };
}

struct OrderedSink {
    next: u64,
    lines: Vec<u8>,
}

impl Write for OrderedSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        // Only one physical line is retained, never the complete document.
        for byte in bytes {
            self.lines.push(*byte);
            if *byte == b'\n' {
                let line = std::mem::take(&mut self.lines);
                let line = String::from_utf8(line).map_err(std::io::Error::other)?;
                if line.trim_start().starts_with("{\"arrival\":") {
                    let row: Value = serde_json::from_str(line.trim().trim_end_matches(','))
                        .map_err(std::io::Error::other)?;
                    assert_eq!(row["arrival"].as_u64(), Some(self.next));
                    self.next += 1;
                }
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn chunk_boundary_and_multi_pass_merge_hold_only_fixed_index_heads() {
    for rows in [
        SORT_CHUNK_ROWS as u64,
        SORT_CHUNK_ROWS as u64 + 1,
        (SORT_CHUNK_ROWS * (MERGE_FAN_IN + 1) + 1) as u64,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("outputs.json");
        let mut spool = NativeOutputsSpool::new(&path).unwrap();
        for arrival in (0..rows).rev() {
            seed(&mut spool, Phase::Profiling, arrival, 0, arrival);
        }
        let mut writer = OrderedSink {
            next: 0,
            lines: Vec::new(),
        };
        let high = spool.write_document(&mut writer).unwrap();
        assert_eq!(writer.next, rows);
        assert_eq!(high.chunk_rows, SORT_CHUNK_ROWS);
        assert!(high.merge_heads <= MERGE_FAN_IN);
        assert_eq!(
            high.merge_heads,
            if rows == SORT_CHUNK_ROWS as u64 {
                0
            } else if rows == SORT_CHUNK_ROWS as u64 + 1 {
                2
            } else {
                MERGE_FAN_IN
            }
        );
        assert_eq!(high.copy_buffer_bytes, COPY_BUFFER_BYTES);
    }
}

#[test]
fn more_shards_than_fan_in_stream_into_one_stably_sorted_document() {
    let dir = tempfile::tempdir().unwrap();
    let mut shards = Vec::new();
    let mut expected = Vec::new();
    for shard in 0..(MERGE_FAN_IN + 2) as u64 {
        let path = dir.path().join(format!("shard-{shard}.json"));
        let session = (MERGE_FAN_IN + 1) as u64 - shard;
        let first = row(session, 0, shard * 2);
        let second = row(session, 0, shard * 2 + 1);
        std::fs::write(
            &path,
            serde_json::to_vec_pretty(&json!({
                "schema_version":"1.1",
                "data":[first, second],
                "warmup":[]
            }))
            .unwrap(),
        )
        .unwrap();
        shards.push(path);
        expected.extend([shard * 2, shard * 2 + 1]);
    }
    expected.sort_by_key(|arrival| {
        let shard = arrival / 2;
        ((MERGE_FAN_IN + 1) as u64 - shard, *arrival)
    });
    let final_path = dir.path().join("merged.json");
    merge_outputs_json(&shards, &final_path).unwrap();
    let document: Value = serde_json::from_slice(&std::fs::read(final_path).unwrap()).unwrap();
    assert_eq!(arrivals(&document, "data"), expected);
}

#[test]
fn non_u64_turn_coordinates_sort_as_zero_without_panicking() {
    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("shard.json");
    let mut null_turn = row(1, 0, 1);
    null_turn["turn_index"] = Value::Null;
    std::fs::write(
        &shard,
        serde_json::to_vec(&json!({
            "schema_version": "1.1",
            "data": [row(1, 1, 2), row(1, 0, 0), null_turn],
            "warmup": []
        }))
        .unwrap(),
    )
    .unwrap();
    let final_path = dir.path().join("merged.json");
    merge_outputs_json(std::slice::from_ref(&shard), &final_path).unwrap();
    let document: Value = serde_json::from_slice(&std::fs::read(final_path).unwrap()).unwrap();
    assert_eq!(arrivals(&document, "data"), [0, 1, 2]);
}

/// A shard whose version is not the one this merge produces is refused by name:
/// merging it would silently re-stamp foreign rows as the current schema.
#[test]
fn foreign_schema_version_shard_is_rejected_and_names_the_shard() {
    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("foreign.json");
    std::fs::write(
        &shard,
        serde_json::to_vec(&json!({
            "schema_version": "aiperf-outputs.v2",
            "data": [row(1, 0, 0)],
            "warmup": []
        }))
        .unwrap(),
    )
    .unwrap();
    let final_path = dir.path().join("merged.json");
    let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
        .expect_err("a foreign outputs schema must not be merged");
    let message = format!("{error:#}");
    assert!(
        message.contains(shard.to_str().unwrap())
            && message.contains("schema_version")
            && message.contains("aiperf-outputs.v2"),
        "the error must name the shard and its version: {message}"
    );
    assert!(!final_path.exists(), "a rejected shard publishes nothing");
}

/// Native shards always carry `schema_version`; a document without it cannot be
/// attributed to a schema and is refused rather than assumed current.
#[test]
fn missing_schema_version_shard_is_rejected_and_names_the_shard() {
    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("unversioned.json");
    std::fs::write(
        &shard,
        serde_json::to_vec(&json!({
            "data": [row(1, 0, 0)],
            "warmup": []
        }))
        .unwrap(),
    )
    .unwrap();
    let final_path = dir.path().join("merged.json");
    let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
        .expect_err("an unversioned outputs shard must not be merged");
    let message = format!("{error:#}");
    assert!(
        message.contains(shard.to_str().unwrap()) && message.contains("schema_version"),
        "the error must name the shard and the missing version: {message}"
    );
    assert!(!final_path.exists(), "a rejected shard publishes nothing");
}

/// A duplicated `schema_version` key is ambiguous and must be refused rather
/// than resolved by whichever duplicate the parser sees last.
#[test]
fn duplicate_schema_version_shard_is_rejected_and_names_the_shard() {
    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("duplicated.json");
    std::fs::write(
        &shard,
        r#"{"schema_version":"1.1","schema_version":"1.1","data":[],"warmup":[]}"#,
    )
    .unwrap();
    let final_path = dir.path().join("merged.json");
    let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
        .expect_err("a duplicated outputs schema_version must not be merged");
    let message = format!("{error:#}");
    assert!(
        message.contains(shard.to_str().unwrap()) && message.contains("duplicate"),
        "the error must name the shard and the duplicate: {message}"
    );
    assert!(!final_path.exists(), "a rejected shard publishes nothing");
}

/// A non-string `schema_version` is a foreign value, not a missing one: it must
/// be rejected by the version check rather than silently treated as absent.
#[test]
fn non_string_schema_version_shard_is_rejected() {
    for version in ["1", "null", "{}"] {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("nonstring.json");
        std::fs::write(
            &shard,
            format!(r#"{{"schema_version":{version},"data":[],"warmup":[]}}"#),
        )
        .unwrap();
        let final_path = dir.path().join("merged.json");
        let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
            .expect_err("a non-string outputs schema_version must not be merged");
        let message = format!("{error:#}");
        assert!(
            message.contains(shard.to_str().unwrap()) && message.contains("schema_version"),
            "the error must name the shard and the version: {message}"
        );
        assert!(!final_path.exists(), "a rejected shard publishes nothing");
    }
}

/// Every mandatory shared-schema field needs its own deletion control. Keep this
/// list literal and independent from the production constant so deleting a
/// production requirement cannot silently delete the corresponding test case.
#[test]
fn shard_row_missing_each_mandatory_field_is_rejected() {
    for phase in ["data", "warmup"] {
        for field in [
            "session_num",
            "conversation_id",
            "turn_index",
            "x_request_id",
            "benchmark_phase",
            "request_start_ns",
            "request_end_ns",
            "metrics",
            "response_text",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let shard = dir.path().join("holey.json");
            let mut incomplete = row(1, 0, 0);
            incomplete.as_object_mut().unwrap().remove(field);
            let document = if phase == "data" {
                json!({"schema_version":"1.1", "data":[incomplete], "warmup":[]})
            } else {
                json!({"schema_version":"1.1", "data":[], "warmup":[incomplete]})
            };
            std::fs::write(&shard, serde_json::to_vec(&document).unwrap()).unwrap();
            let final_path = dir.path().join("merged.json");
            let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
                .expect_err("a row missing a mandatory field must not be merged");
            let message = format!("{error:#}");
            assert!(
                message.contains(shard.to_str().unwrap())
                    && message.contains(field)
                    && message.contains(&format!("{phase} row 0")),
                "the error must name the source, {phase}, and missing {field} field: {message}"
            );
            assert!(
                !final_path.exists(),
                "a row missing {field} must publish nothing"
            );
        }
    }
}

#[test]
fn non_object_shard_row_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("scalar.json");
    std::fs::write(
        &shard,
        serde_json::to_vec(&json!({
            "schema_version": "1.1",
            "data": [7],
            "warmup": []
        }))
        .unwrap(),
    )
    .unwrap();
    let final_path = dir.path().join("merged.json");
    let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
        .expect_err("a non-object row must not be merged");
    assert!(format!("{error:#}").contains("not a JSON object"));
    assert!(!final_path.exists());
}

/// The merger must accept the artifact schema it claims to accept. The pinned
/// oracle's real `1.1` document carries only the nine shared fields — no native
/// `request_{start,end}_monotonic_ns` pair — so it must merge rather than be
/// refused on its first row.
#[test]
fn oracle_schema_1_1_document_merges_unchanged() {
    const GOLDEN: &str = include_str!("../golden/oracle_outputs.json");
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    assert_eq!(golden["schema_version"], "1.1");
    assert!(
        !GOLDEN.contains("monotonic"),
        "the oracle golden is wall-clock only; if this changes the premise is stale"
    );

    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("oracle_outputs.json");
    std::fs::write(&shard, GOLDEN).unwrap();
    let final_path = dir.path().join("merged.json");
    merge_outputs_json(std::slice::from_ref(&shard), &final_path)
        .expect("a legitimate Python-produced schema-1.1 document must merge");

    let merged: Value = serde_json::from_slice(&std::fs::read(&final_path).unwrap()).unwrap();
    assert_eq!(merged["schema_version"], "1.1");
    assert_eq!(merged["data"], golden["data"]);
    assert_eq!(merged["warmup"], golden["warmup"]);
}

#[test]
fn dropped_spool_cancellation_preserves_the_previous_document() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("outputs.json");
    std::fs::write(&path, b"previous complete document").unwrap();
    let mut spool = NativeOutputsSpool::new(&path).unwrap();
    seed(&mut spool, Phase::Profiling, 0, 0, 0);
    drop(spool);
    assert_eq!(std::fs::read(&path).unwrap(), b"previous complete document");
}

#[test]
fn injected_document_write_failure_preserves_the_previous_document() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FAIL_DOCUMENT_WRITE.with(|flag| flag.set(false));
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("outputs.json");
    std::fs::write(&path, b"previous complete document").unwrap();
    let mut spool = NativeOutputsSpool::new(&path).unwrap();
    seed(&mut spool, Phase::Profiling, 0, 0, 0);
    FAIL_DOCUMENT_WRITE.with(|flag| flag.set(true));
    let _reset = Reset;
    let error = spool.finish(&path).unwrap_err();
    assert!(error.to_string().contains("injected native outputs"));
    assert_eq!(std::fs::read(&path).unwrap(), b"previous complete document");
}

#[test]
fn malformed_shard_failure_preserves_the_previous_document_and_sources() {
    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("shard.json");
    std::fs::write(&shard, b"{not-json").unwrap();
    let final_path = dir.path().join("outputs.json");
    std::fs::write(&final_path, b"previous complete document").unwrap();
    let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path).unwrap_err();
    assert!(format!("{error:#}").contains("parsing shard outputs.json"));
    assert_eq!(
        std::fs::read(&final_path).unwrap(),
        b"previous complete document"
    );
    assert_eq!(std::fs::read(&shard).unwrap(), b"{not-json");
}

/// Syntax damage in the second row is attributed to its exact source phase and
/// zero-based row index. The merge remains a parse-classified failure, retains
/// the input for diagnosis, and never replaces an existing destination.
#[test]
fn malformed_second_row_names_shard_phase_and_index_without_publishing() {
    let valid = serde_json::to_string(&row(1, 0, 0)).unwrap();
    for (phase, document) in [
        (
            "data",
            format!(r#"{{"schema_version":"1.1","data":[{valid},{{"broken":]}},"warmup":[]}}"#),
        ),
        (
            "warmup",
            format!(r#"{{"schema_version":"1.1","data":[],"warmup":[{valid},{{"broken":]}}]}}"#),
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join(format!("malformed-{phase}.json"));
        std::fs::write(&shard, document.as_bytes()).unwrap();
        let final_path = dir.path().join("outputs.json");
        std::fs::write(&final_path, b"previous complete document").unwrap();

        let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
            .expect_err("the malformed second row must fail the merge");
        let message = format!("{error:#}");
        assert!(
            message.contains("parsing shard outputs.json")
                && message.contains(shard.to_str().unwrap())
                && message.contains(&format!("{phase} row 1")),
            "the error must classify the parse and name {phase} row 1 in the shard: {message}"
        );
        assert_eq!(
            std::fs::read(&final_path).unwrap(),
            b"previous complete document"
        );
        assert_eq!(std::fs::read(&shard).unwrap(), document.as_bytes());
    }
}

#[test]
fn missing_shard_fails_without_publishing_a_partial_document() {
    let dir = tempfile::tempdir().unwrap();
    let present = dir.path().join("present.json");
    std::fs::write(
        &present,
        b"{\"schema_version\":\"1.1\",\"data\":[],\"warmup\":[]}",
    )
    .unwrap();
    let missing = dir.path().join("missing.json");
    let final_path = dir.path().join("outputs.json");

    let error = merge_outputs_json(&[present, missing.clone()], &final_path)
        .expect_err("an expected source document that is absent must fail the merge");
    let message = format!("{error:#}");
    assert!(
        message.contains(missing.to_str().unwrap()),
        "the error must name the missing source: {message}"
    );
    assert!(!final_path.exists(), "a failed merge publishes nothing");
}

#[test]
fn shard_missing_a_phase_array_is_rejected_without_replacing_the_document() {
    for (document, missing_phase) in [
        (r#"{"schema_version":"1.1","warmup":[]}"#, "data"),
        (r#"{"schema_version":"1.1","data":[]}"#, "warmup"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("incomplete.json");
        std::fs::write(&shard, document).unwrap();
        let final_path = dir.path().join("outputs.json");
        std::fs::write(&final_path, b"previous complete document").unwrap();

        let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
            .expect_err("a document missing a required phase array must fail");
        let message = format!("{error:#}");
        assert!(
            message.contains(shard.to_str().unwrap())
                && message.contains(missing_phase)
                && message.contains("missing"),
            "the error must name the source and missing phase: {message}"
        );
        assert!(
            !message.contains("data row ") && !message.contains("warmup row "),
            "a missing-phase rejection must not inherit a row location: {message}"
        );
        assert_eq!(
            std::fs::read(&final_path).unwrap(),
            b"previous complete document"
        );
    }
}

#[test]
fn duplicate_phase_array_rejection_has_no_row_context() {
    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("duplicate-phase.json");
    let valid = serde_json::to_string(&row(1, 0, 0)).unwrap();
    let document = format!(r#"{{"schema_version":"1.1","data":[{valid}],"data":[],"warmup":[]}}"#);
    std::fs::write(&shard, document).unwrap();
    let final_path = dir.path().join("outputs.json");
    std::fs::write(&final_path, b"previous complete document").unwrap();

    let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
        .expect_err("a duplicate phase array must fail the merge");
    let message = format!("{error:#}");
    assert!(
        message.contains(shard.to_str().unwrap())
            && message.contains("duplicate outputs shard data array"),
        "the error must name the shard and duplicate phase: {message}"
    );
    assert!(
        !message.contains("data row ") && !message.contains("warmup row "),
        "a duplicate-phase rejection must not inherit a row location: {message}"
    );
    assert_eq!(
        std::fs::read(&final_path).unwrap(),
        b"previous complete document"
    );
}

#[test]
fn trailing_document_rejection_has_no_row_context() {
    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("trailing-document.json");
    let valid = serde_json::to_string(&row(1, 0, 0)).unwrap();
    let document = format!(r#"{{"schema_version":"1.1","data":[],"warmup":[{valid}]}}x"#);
    std::fs::write(&shard, document).unwrap();
    let final_path = dir.path().join("outputs.json");
    std::fs::write(&final_path, b"previous complete document").unwrap();

    let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path)
        .expect_err("a trailing document must fail the merge");
    let message = format!("{error:#}");
    assert!(
        message.contains(shard.to_str().unwrap()) && message.contains("trailing characters"),
        "the error must name the shard and trailing content: {message}"
    );
    assert!(
        !message.contains("data row ") && !message.contains("warmup row "),
        "a trailing-document rejection must not inherit a row location: {message}"
    );
    assert_eq!(
        std::fs::read(&final_path).unwrap(),
        b"previous complete document"
    );
}

#[test]
fn spool_append_failure_preserves_io_chain_and_classification() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FAIL_APPEND_WRITE.with(|flag| flag.set(false));
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("shard.json");
    std::fs::write(
        &shard,
        serde_json::to_vec(&json!({
            "schema_version": "1.1",
            "data": [row(1, 0, 0)],
            "warmup": []
        }))
        .unwrap(),
    )
    .unwrap();
    let final_path = dir.path().join("outputs.json");
    FAIL_APPEND_WRITE.with(|flag| flag.set(true));
    let _reset = Reset;
    let error = merge_outputs_json(std::slice::from_ref(&shard), &final_path).unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("writing native outputs spool"),
        "{message}"
    );
    assert!(
        message.contains("write native outputs payload"),
        "{message}"
    );
    assert!(message.contains("injected spool ENOSPC"), "{message}");
    assert!(!message.contains("parsing shard outputs.json"), "{message}");
}

/// A storage failure while decoding the second row retains serde_json's typed
/// I/O category and kind while gaining the same shard/phase/row attribution as
/// malformed input. It must not be reclassified as a spool write failure.
#[test]
fn shard_read_io_failure_preserves_typed_error_and_row_context() {
    struct FailingReader {
        bytes: Vec<u8>,
        position: usize,
        fail_after: usize,
    }

    impl std::io::Read for FailingReader {
        fn read(&mut self, destination: &mut [u8]) -> std::io::Result<usize> {
            if self.position >= self.fail_after {
                return Err(std::io::Error::other("injected shard read failure"));
            }
            let count = destination.len().min(self.fail_after - self.position);
            destination[..count].copy_from_slice(&self.bytes[self.position..self.position + count]);
            self.position += count;
            Ok(count)
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let shard = dir.path().join("read-failure.json");
    let final_path = dir.path().join("outputs.json");
    std::fs::write(&final_path, b"previous complete document").unwrap();
    let valid = serde_json::to_string(&row(1, 0, 0)).unwrap();
    let prefix = format!(r#"{{"schema_version":"1.1","data":[{valid},"#);
    let document = format!(r#"{prefix}{{"broken":1}}],"warmup":[]}}"#);
    let reader = FailingReader {
        bytes: document.into_bytes(),
        position: 0,
        fail_after: prefix.len(),
    };
    let mut spool = NativeOutputsSpool::new(&final_path).unwrap();
    let error = absorb_shard_reader(&mut spool, reader, &shard).unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("parsing shard outputs.json")
            && message.contains(shard.to_str().unwrap())
            && message.contains("data row 1")
            && message.contains("injected shard read failure")
            && !message.contains("writing native outputs spool"),
        "the read failure must retain its classification and row context: {message}"
    );
    let serde_error = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<serde_json::Error>())
        .expect("the original serde_json error must remain in the chain");
    assert_eq!(serde_error.classify(), serde_json::error::Category::Io);
    assert_eq!(serde_error.io_error_kind(), Some(std::io::ErrorKind::Other));
    drop(spool);
    assert_eq!(
        std::fs::read(&final_path).unwrap(),
        b"previous complete document"
    );
}

#[cfg(unix)]
#[test]
fn atomic_publication_replaces_a_final_symlink_without_following_it() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let outside = dir.path().join("outside.json");
    std::fs::write(&outside, b"outside must survive").unwrap();
    let path = dir.path().join("outputs.json");
    symlink(&outside, &path).unwrap();
    let mut spool = NativeOutputsSpool::new(&path).unwrap();
    seed(&mut spool, Phase::Profiling, 0, 0, 0);
    spool.finish(&path).unwrap();
    assert_eq!(std::fs::read(&outside).unwrap(), b"outside must survive");
    assert!(
        !std::fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(arrivals(&document, "data"), [0]);
}
