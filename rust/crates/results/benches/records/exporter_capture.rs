// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Exporter calibration: `cargo bench -p aiperf-results --bench records_exporter_capture`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::io::Write;

use aiperf_core::model::metrics::captured::{CapturedModelOutput, CapturedRecord};
use aiperf_core::model::metrics::{MetricsConfig, Phase, RecordIngest, TokenCounts};
use aiperf_results::records::{OutputsWallClock, create_export_writer, write_record_jsonl_row};
use serde_json::{Value, json};
use uuid::Uuid;

#[cfg(not(windows))]
#[path = "../support/counting_allocator.rs"]
mod counting_allocator;
#[path = "support/exporter_measurement.rs"]
mod exporter_measurement;
use exporter_measurement::{
    ArtifactTreeEntry, artifact_tree_observable_bytes, measure_exporter_interval,
};

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }
    exporter_capture_allocation_and_duration_baseline();
}

fn exporter_capture_allocation_and_duration_baseline() {
    const CORPUS_RECORDS: u64 = 100_000;
    const MINIMUM_SAMPLE_REPETITIONS: u64 = 16;
    const MINIMUM_INTERVAL_SECONDS: u64 = 30;
    const CORPUS_DEFINITION: &[u8] = include_bytes!("data/exporter-static-calibration-corpus.json");
    const OBSERVABLE_POLICY: &[u8] = include_bytes!("data/exporter-observable-policy.json");

    fn digest_environment(name: &str, local_seed: &[u8]) -> String {
        let value =
            std::env::var(name).unwrap_or_else(|_| format!("blake3:{}", blake3::hash(local_seed)));
        let digest = value.strip_prefix("blake3:").unwrap_or_default();
        assert!(
            digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "{name} must contain a BLAKE3 digest"
        );
        value
    }

    let corpus_definition: Value =
        serde_json::from_slice(CORPUS_DEFINITION).expect("parse exporter corpus definition");
    assert_eq!(corpus_definition["schema_version"], 1);
    assert_eq!(corpus_definition["corpus_records"], CORPUS_RECORDS);
    let policy: Value = serde_json::from_slice(OBSERVABLE_POLICY).expect("parse observable policy");
    assert_eq!(policy["schema_version"], 1);
    assert_eq!(policy["mode"], "static_calibration");
    let scenarios = policy["scenarios"]
        .as_array()
        .expect("observable policy scenarios must be an array");
    assert_eq!(scenarios.len(), 1);
    let scenario = &scenarios[0];
    assert_eq!(scenario["scenario_id"], "exporter_100k");
    assert_eq!(scenario["observable_kind"], "artifact_tree");
    assert_eq!(scenario["provenance_slots"], json!([]));
    let corpus_blake3 = format!("blake3:{}", blake3::hash(CORPUS_DEFINITION));
    let experiment_identity_blake3 = digest_environment(
        "AIPERF_EXPORTER_EXPERIMENT_IDENTITY_BLAKE3",
        b"local exporter calibration identity",
    );
    let build_artifact_blake3 = digest_environment(
        "AIPERF_EXPORTER_BUILD_ARTIFACT_BLAKE3",
        b"local exporter engine artifact",
    );
    let build_receipt_blake3 = digest_environment(
        "AIPERF_EXPORTER_BUILD_RECEIPT_BLAKE3",
        b"local exporter engine build receipt",
    );

    let directory = tempfile::tempdir().expect("temporary export directory");
    let probe_root = std::env::var_os("AIPERF_EXPORTER_PROBE_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| directory.path().to_path_buf());
    std::fs::create_dir_all(&probe_root).expect("create exporter probe root");
    let path = probe_root.join("exporter-corpus.jsonl");
    let observable_root = probe_root.join("observable");
    std::fs::create_dir_all(&observable_root).expect("create exporter observable root");
    let record = &corpus_definition["record"];
    let integer = |field: &str| {
        record[field]
            .as_u64()
            .unwrap_or_else(|| panic!("corpus record `{field}` must be an unsigned integer"))
    };
    let timestamp = |field: &str| {
        i64::try_from(integer(field))
            .unwrap_or_else(|_| panic!("corpus timestamp `{field}` must fit i64"))
    };
    let mut ingest = RecordIngest::minimal(
        timestamp("request_start_monotonic_ns"),
        timestamp("request_end_monotonic_ns"),
        Phase::Profiling,
    );
    ingest.first_token_ns = Some(timestamp("first_token_monotonic_ns"));
    let arrivals: Vec<i64> = record["token_arrival_ns"]
        .as_array()
        .expect("corpus token arrivals must be an array")
        .iter()
        .map(|value| {
            let timestamp = value
                .as_u64()
                .expect("corpus token arrival must be unsigned");
            i64::try_from(timestamp).expect("corpus token arrival must fit i64")
        })
        .collect();
    ingest.set_token_arrivals(&arrivals);
    ingest.tokens = TokenCounts {
        input: Some(integer("input_tokens")),
        output: Some(integer("output_tokens")),
        requested_output: Some(integer("requested_output_tokens")),
        ..TokenCounts::default()
    };
    let captured = CapturedRecord {
        uuid: Uuid::parse_str(
            record["uuid"]
                .as_str()
                .expect("corpus record UUID must be text"),
        )
        .expect("corpus record UUID must be valid"),
        x_correlation_id: record["x_correlation_id"]
            .as_str()
            .expect("corpus correlation id must be text")
            .to_owned(),
        output: CapturedModelOutput::from_parts(
            record["response_text"]
                .as_str()
                .expect("corpus response text must be text"),
            None,
        ),
        raw: None,
        ingest,
    };
    let metrics = MetricsConfig::default();

    write_record_jsonl_row(
        &mut std::io::sink(),
        &captured,
        &metrics,
        false,
        &OutputsWallClock::Virtual,
    )
    .expect("warm exporter serializer");
    let mut active_nanoseconds = 0_u128;
    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut comparison_observable_blake3 = None;
    let provenance_bytes = b"[]\n";
    let provenance_receipt_blake3 = format!("blake3:{}", blake3::hash(provenance_bytes));
    let mut repetitions = Vec::new();
    let mut retained_observable_bytes;
    let minimum_interval_ns = std::time::Duration::from_secs(MINIMUM_INTERVAL_SECONDS).as_nanos();
    let mut repetition_ordinal = 0_u64;
    loop {
        let mut writer = create_export_writer(&path, "probe directory", "probe output")
            .expect("create exporter sample writer");
        let (elapsed, repetition_sample, ()) = measure_exporter_interval(
            || {
                for _ in 0..CORPUS_RECORDS {
                    write_record_jsonl_row(
                        &mut writer,
                        &captured,
                        &metrics,
                        false,
                        &OutputsWallClock::Virtual,
                    )
                    .expect("export deterministic record");
                }
                writer.flush().expect("flush exporter sample");
            },
            || (),
            std::time::Instant::now,
            |start| {
                u64::try_from(start.elapsed().as_nanos())
                    .expect("exporter repetition duration fits u64")
            },
        );
        assert!(
            elapsed > 0,
            "exporter repetition {repetition_ordinal} made no measured progress; refusing an unbounded calibration loop"
        );
        active_nanoseconds = active_nanoseconds
            .checked_add(u128::from(elapsed))
            .expect("exporter active duration fits u128");
        allocation_count = allocation_count
            .checked_add(repetition_sample.allocation_count)
            .expect("exporter allocation count fits u64");
        allocated_bytes = allocated_bytes
            .checked_add(repetition_sample.allocated_bytes)
            .expect("exporter allocated bytes fit u64");
        let bytes = std::fs::read(&path).expect("read retained exporter corpus");
        let output_blake3 = format!("blake3:{}", blake3::hash(&bytes));
        let raw_observable_bytes = artifact_tree_observable_bytes(ArtifactTreeEntry {
            path: "exporter-corpus.jsonl",
            kind: "regular_file",
            length: bytes.len() as u64,
            blake3: &output_blake3,
        });
        let raw_observable_blake3 = format!("blake3:{}", blake3::hash(&raw_observable_bytes));
        if let Some(expected) = comparison_observable_blake3.as_ref() {
            assert_eq!(
                &raw_observable_blake3, expected,
                "exporter comparison observable changed by repetition"
            );
        } else {
            comparison_observable_blake3 = Some(raw_observable_blake3.clone());
        }
        retained_observable_bytes = raw_observable_bytes;
        repetitions.push(serde_json::json!({
            "schema_version": 1,
            "experiment_identity_blake3": experiment_identity_blake3,
            "attempt_ordinal": 0,
            "scenario_id": "exporter_100k",
            "pair_id": "static-calibration",
            "member": "static",
            "repetition_ordinal": repetition_ordinal,
            "corpus_blake3": corpus_blake3,
            "processed_records": CORPUS_RECORDS,
            "observable_kind": "artifact_tree",
            "raw_observable_blake3": raw_observable_blake3,
            "comparison_observable_blake3": comparison_observable_blake3.as_ref().expect("comparison digest exists"),
            "provenance_receipt_blake3": provenance_receipt_blake3,
            "active_duration_ns": elapsed,
            "build_artifact_blake3": build_artifact_blake3,
            "build_receipt_blake3": build_receipt_blake3,
        }));
        // Complete repetitions keep the measured operation deterministic; the
        // stop rule uses actual active duration rather than a fixed count.
        if repetition_ordinal + 1 >= MINIMUM_SAMPLE_REPETITIONS
            && active_nanoseconds >= minimum_interval_ns
        {
            break;
        }
        repetition_ordinal = repetition_ordinal
            .checked_add(1)
            .expect("exporter repetition ordinal fits u64");
    }
    std::fs::write(
        observable_root.join("retained-raw-observable.json"),
        &retained_observable_bytes,
    )
    .expect("retain raw exporter observable");
    std::fs::write(
        observable_root.join("retained-comparison-observable.json"),
        &retained_observable_bytes,
    )
    .expect("retain comparison exporter observable");
    std::fs::write(
        observable_root.join("retained-provenance-receipt.json"),
        provenance_bytes,
    )
    .expect("retain exporter provenance receipt");
    let sample_repetitions =
        u64::try_from(repetitions.len()).expect("exporter repetition count fits u64");
    let processed_records = CORPUS_RECORDS
        .checked_mul(sample_repetitions)
        .expect("exporter processed record count fits u64");
    let mut repetition_receipt_bytes =
        serde_json::to_vec(&repetitions).expect("serialize exporter repetition receipts");
    repetition_receipt_bytes.push(b'\n');
    std::fs::write(
        observable_root.join("member-repetition-receipts.json"),
        &repetition_receipt_bytes,
    )
    .expect("retain exporter repetition receipt vector");
    let sample = aiperf_core::host_probe::allocation_probe::AllocationSample {
        allocation_count,
        allocated_bytes,
    };
    let repetition_durations_ns = repetitions
        .iter()
        .map(|receipt| {
            receipt["active_duration_ns"]
                .as_u64()
                .expect("repetition active duration must fit u64")
        })
        .collect::<Vec<_>>();
    eprintln!(
        "exporter calibration active_nanoseconds={active_nanoseconds} minimum_interval_nanoseconds={minimum_interval_ns} sample_repetitions={sample_repetitions} processed_records={processed_records} repetition_durations_ns={repetition_durations_ns:?} allocation_count={} allocated_bytes={} output_bytes={}",
        sample.allocation_count,
        sample.allocated_bytes,
        std::fs::metadata(&path)
            .expect("read exporter corpus metadata")
            .len(),
    );
    // Keep an independent floor guard even though the only loop exit also
    // requires the minimum active duration.
    assert!(
        active_nanoseconds >= minimum_interval_ns,
        "duration-bounded calibration must last at least {MINIMUM_INTERVAL_SECONDS} seconds after at least {MINIMUM_SAMPLE_REPETITIONS} repetitions; active_nanoseconds={active_nanoseconds} sample_repetitions={sample_repetitions}"
    );

    println!(
        "AIPERF_ALLOCATION_SAMPLE {}",
        serde_json::json!({
            "path": "exporter_capture",
            "iterations": processed_records,
            "corpus_records": CORPUS_RECORDS,
            "sample_repetitions": sample_repetitions,
            "processed_records": processed_records,
            "retained_artifact_records": CORPUS_RECORDS,
            "allocation_count": sample.allocation_count,
            "allocated_bytes": sample.allocated_bytes,
            "allocation_count_per_request": sample.allocation_count as f64 / processed_records as f64,
            "allocated_bytes_per_request": sample.allocated_bytes as f64 / processed_records as f64,
            "exporter_interval_nanoseconds": active_nanoseconds,
            "exporter_nanoseconds_per_record": active_nanoseconds as f64 / processed_records as f64,
            "corpus_blake3": corpus_blake3,
            "observable_kind": "artifact_tree",
            "observable_policy_blake3": format!("blake3:{}", blake3::hash(OBSERVABLE_POLICY)),
            "experiment_identity_blake3": experiment_identity_blake3,
            "attempt_ordinal": 0,
            "pair_id": "static-calibration",
            "member": "static",
            "repetition_receipts_blake3": format!("blake3:{}", blake3::hash(&repetition_receipt_bytes)),
            "retained_raw_observable_path": "observable/retained-raw-observable.json",
            "retained_comparison_observable_path": "observable/retained-comparison-observable.json",
            "retained_provenance_receipt_path": "observable/retained-provenance-receipt.json",
            "repetition_receipts_path": "observable/member-repetition-receipts.json",
            "repetition_receipts": repetitions,
            "ttft_p50": 5.0,
            "ttft_p90": 5.0,
            "ttft_p99": 5.0,
            "itl_p50": 2.5,
            "itl_p90": 2.5,
            "itl_p99": 2.5,
        })
    );
    assert!(sample.allocation_count >= processed_records);
    assert!(sample.allocated_bytes >= CORPUS_RECORDS);
}
