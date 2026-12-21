// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Core dataset file-framing calibration.
//!
//! Run with
//! `cargo bench -p aiperf-workloads --bench dataset_load_speed`.
//!
//! One receipt line per framing, each on its own allocation interval:
//! `jsonl_universal`, `jsonl_lf`, `json`, `gzip_jsonl`, `parquet`. A
//! `jsonl_universal_copy` control arm runs the same framing through the
//! per-row-copy entry point in the same process, so the before/after delta is
//! measured against a live control instead of a previous run. A `csv` line
//! records why that framing is not measured from this crate: the CSV reader is
//! the BurstGPT loader in `crate::dataset::loaders`, which depends on this crate,
//! so reaching it from a bench here would be a dev-dependency cycle the
//! workspace edge gate rejects.
//!
//! The instrument is the allocation count, not wall clock. A few hundred rows
//! single-shot on a shared cluster drifts by more than these changes move the
//! clock; `nanoseconds` is printed as an interleaved tiebreaker only, never as
//! the claim.
//!
//! Each framing loads the same deterministic fixture shape, so the printed
//! `checksum` is comparable across framings and across a change: an optimization
//! that alters any loaded row changes it.
//!
//! On Windows no counting allocator is installed (matching
//! the results crate's bench support counting allocator), so the
//! allocation fields are zero there; measure on Linux.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_workloads::dataset::loader::{
    DatasetSource, RawRow, RowOrigin, gzip_jsonl_rows, jsonl_rows, jsonl_rows_lf, rows_from_bytes,
};
use serde_json::{Value, json};

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Rows in every generated fixture.
const FIXTURE_ROWS: usize = 300;
/// Timed repetitions per framing.
const ITERATIONS: u64 = 30;
/// Untimed repetitions that warm parser and allocator state.
const WARMUP_ITERATIONS: usize = 3;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown load_speed argument");
    }
    let directory = tempfile::tempdir().expect("create the fixture directory");
    let fixture = Fixture::write(directory.path());

    measure_jsonl_universal(&fixture);
    measure_jsonl_universal_copy(&fixture);
    measure_jsonl_lf(&fixture);
    measure_json(&fixture);
    measure_gzip_jsonl(&fixture);
    measure_parquet(&fixture);
    println!(
        "{}",
        json!({
            "framing": "csv",
            "skipped": "the CSV framing is the BurstGPT loader in aiperf-dataset-loaders; \
                        reaching it from this crate's bench would be a dev-dependency cycle",
        })
    );
}

/// One generated fixture row, shared by the JSONL and Parquet fixtures.
struct Row {
    text: String,
    session_id: String,
    output_length: i64,
}

/// Deterministic fixture inputs, written once before any measured interval.
struct Fixture {
    jsonl: PathBuf,
    gzip: PathBuf,
    parquet: PathBuf,
    inline: DatasetSource,
}

impl Fixture {
    fn write(directory: &Path) -> Self {
        let rows = fixture_rows();
        let jsonl_bytes = jsonl_fixture(&rows);
        let jsonl = directory.join("fixture.jsonl");
        std::fs::write(&jsonl, &jsonl_bytes).expect("write the JSONL fixture");
        let gzip = directory.join("fixture.jsonl.gz");
        std::fs::write(&gzip, gzip_bytes(&jsonl_bytes)).expect("write the gzip fixture");
        let parquet = directory.join("fixture.parquet");
        write_parquet_fixture(&parquet, &rows);
        let inline = DatasetSource::Inline(Value::Array(
            rows.iter()
                .map(|row| {
                    json!({
                        "text": row.text,
                        "session_id": row.session_id,
                        "output_length": row.output_length,
                    })
                })
                .collect(),
        ));
        Self {
            jsonl,
            gzip,
            parquet,
            inline,
        }
    }
}

fn measure_jsonl_universal(fixture: &Fixture) {
    let source = DatasetSource::Path(fixture.jsonl.clone());
    measure("jsonl_universal", || {
        jsonl_rows(&source).expect("load the JSONL fixture")
    });
}

/// Control arm: the same framing and parse through the borrowed-bytes entry
/// point, which copies each record's wire bytes per row. It is measured in the
/// same run as the shared-buffer arms so the delta cannot be drift; its checksum must equal
/// `jsonl_universal`'s.
fn measure_jsonl_universal_copy(fixture: &Fixture) {
    let bytes = std::fs::read(&fixture.jsonl).expect("read the JSONL fixture");
    measure("jsonl_universal_copy", || {
        rows_from_bytes(&bytes, Some(&fixture.jsonl)).expect("load the JSONL fixture")
    });
}

fn measure_jsonl_lf(fixture: &Fixture) {
    let source = DatasetSource::Path(fixture.jsonl.clone());
    measure("jsonl_lf", || {
        jsonl_rows_lf(&source).expect("load the LF-only fixture")
    });
}

fn measure_json(fixture: &Fixture) {
    measure("json", || {
        jsonl_rows(&fixture.inline).expect("load the inline JSON fixture")
    });
}

fn measure_gzip_jsonl(fixture: &Fixture) {
    let source = DatasetSource::Path(fixture.gzip.clone());
    measure("gzip_jsonl", || {
        gzip_jsonl_rows(&source).expect("load the gzip fixture")
    });
}

fn measure_parquet(fixture: &Fixture) {
    let source = DatasetSource::Path(fixture.parquet.clone());
    measure("parquet", || {
        gzip_jsonl_rows(&source).expect("load the parquet fixture")
    });
}

/// Run one framing on its own allocation interval and print its receipt.
fn measure(name: &str, mut load: impl FnMut() -> Vec<RawRow>) {
    for _ in 0..WARMUP_ITERATIONS {
        std::hint::black_box(load());
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut nanoseconds = 0_u64;
    let mut rows_loaded = 0_u64;
    let mut expected_checksum = None;

    for _ in 0..ITERATIONS {
        let probe = AllocationProbe::start();
        let started = Instant::now();
        let rows = load();
        let elapsed = started.elapsed();
        let sample = probe.finish();

        allocation_count += sample.allocation_count;
        allocated_bytes += sample.allocated_bytes;
        nanoseconds += u64::try_from(elapsed.as_nanos()).expect("iteration duration fits u64");
        rows_loaded += rows.len() as u64;

        // Digesting allocates, so it runs outside the measured interval.
        let mut checksum = Checksum::new();
        checksum_rows(&mut checksum, &rows);
        let checksum = checksum.value();
        match expected_checksum {
            Some(expected) => assert_eq!(
                expected, checksum,
                "{name}: repetition changed the loaded rows"
            ),
            None => expected_checksum = Some(checksum),
        }
    }

    let allocations_per_row = allocation_count as f64 / rows_loaded as f64;
    let nanoseconds_per_row = nanoseconds as f64 / rows_loaded as f64;
    println!(
        "{}",
        json!({
            "framing": name,
            "iterations": ITERATIONS,
            "rows": rows_loaded,
            "allocation_count": allocation_count,
            "allocated_bytes": allocated_bytes,
            "allocs_per_row": allocations_per_row,
            "nanoseconds": nanoseconds,
            "ns_per_row": nanoseconds_per_row,
            "checksum": expected_checksum.expect("at least one measured iteration"),
        })
    );
}

/// The deterministic fixture corpus: a few hundred single-turn rows whose text
/// length varies per row so the parser sees more than one record size.
fn fixture_rows() -> Vec<Row> {
    const FILLER: &str = "the quick brown fox jumps over the lazy dog over and over";
    (0..FIXTURE_ROWS)
        .map(|index| Row {
            text: format!("row {index:04}: {}", FILLER.repeat(1 + index % 3)),
            session_id: format!("session-{index:04}"),
            output_length: 32 + (index % 64) as i64,
        })
        .collect()
}

/// LF-terminated JSONL bytes for the fixture.
fn jsonl_fixture(rows: &[Row]) -> Vec<u8> {
    let mut buffer = Vec::new();
    for row in rows {
        let value = json!({
            "text": row.text,
            "session_id": row.session_id,
            "output_length": row.output_length,
        });
        serde_json::to_writer(&mut buffer, &value).expect("fixture row serializes");
        buffer.push(b'\n');
    }
    buffer
}

/// One gzip member holding `bytes`.
fn gzip_bytes(bytes: &[u8]) -> Vec<u8> {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::GzEncoder;

    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(bytes).expect("gzip the fixture");
    encoder.finish().expect("finish the gzip fixture")
}

fn write_parquet_fixture(path: &Path, rows: &[Row]) {
    use std::sync::Arc;

    use parquet::data_type::{ByteArray, ByteArrayType, Int64Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let schema = Arc::new(
        parse_message_type(
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); \
             REQUIRED BYTE_ARRAY session_id (UTF8); REQUIRED INT64 output_length; }",
        )
        .expect("parse the fixture schema"),
    );
    let mut bytes = Vec::new();
    {
        let mut writer =
            SerializedFileWriter::new(&mut bytes, schema, Default::default()).expect("open writer");
        let mut group = writer.next_row_group().expect("open row group");
        let text: Vec<ByteArray> = rows
            .iter()
            .map(|row| ByteArray::from(row.text.as_bytes().to_vec()))
            .collect();
        let mut column = group
            .next_column()
            .expect("text column")
            .expect("text column");
        column
            .typed::<ByteArrayType>()
            .write_batch(&text, None, None)
            .expect("write text column");
        column.close().expect("close text column");
        let session_id: Vec<ByteArray> = rows
            .iter()
            .map(|row| ByteArray::from(row.session_id.as_bytes().to_vec()))
            .collect();
        let mut column = group
            .next_column()
            .expect("session_id column")
            .expect("session_id column");
        column
            .typed::<ByteArrayType>()
            .write_batch(&session_id, None, None)
            .expect("write session_id column");
        column.close().expect("close session_id column");
        let output_length: Vec<i64> = rows.iter().map(|row| row.output_length).collect();
        let mut column = group
            .next_column()
            .expect("output_length column")
            .expect("output_length column");
        column
            .typed::<Int64Type>()
            .write_batch(&output_length, None, None)
            .expect("write output_length column");
        column.close().expect("close output_length column");
        group.close().expect("close row group");
        writer.close().expect("close writer");
    }
    std::fs::write(path, &bytes).expect("write the parquet fixture");
}

fn checksum_rows(checksum: &mut Checksum, rows: &[RawRow]) {
    checksum.int(rows.len() as u64);
    for row in rows {
        // The source coordinate is digested without its path: the fixture lives
        // in a fresh temporary directory each run, and the receipt has to be
        // comparable across runs. The line/row number still pins the framing.
        match &row.origin {
            RowOrigin::FileLine { line, .. } => {
                checksum.int(1);
                checksum.int(*line as u64);
            }
            RowOrigin::Inline { index } => {
                checksum.int(2);
                checksum.int(*index as u64);
            }
            RowOrigin::JsonPointer { pointer, .. } => {
                checksum.int(3);
                checksum.bytes(pointer.as_bytes());
            }
            RowOrigin::ParquetRow { row, .. } => {
                checksum.int(4);
                checksum.int(*row as u64);
            }
        }
        // Both the retained wire bytes and the decoded value are digested, so a
        // change to either shows up in the receipt.
        match &row.wire {
            Some(wire) => checksum.bytes(wire),
            None => checksum.int(0),
        }
        checksum.bytes(&serde_json::to_vec(&row.value).expect("serialize a loaded fixture row"));
    }
}

/// Order-sensitive 64-bit content digest (FNV-1a).
struct Checksum(u64);

impl Checksum {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn value(self) -> u64 {
        self.0
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn int(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }
}
