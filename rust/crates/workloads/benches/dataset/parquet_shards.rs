// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parquet shard-set calibration: one shard directory against one large shard.
//!
//! Run with
//! `cargo bench -p aiperf-workloads --bench dataset_parquet_shards`.
//!
//! The measured unit is the whole local-Parquet load (`gzip_jsonl_rows` on a
//! path, which is the loader's own `read_rows` entry point for Parquet input):
//! enumerate the shards, open each, decode every row, convert it, and retain the
//! authored wire bytes. Two fixtures hold the *same rows in the same order*:
//!
//! * `parquet_many_shards` — `SHARDS` Hugging Face shard files, each a slice of
//!   the corpus;
//! * `parquet_single_shard` — one file holding the whole corpus.
//!
//! Comparing the two separates the per-file cost (open, reader setup, schema
//! check) from the per-row cost (decode, `row_value`, `serde_json::to_vec`).
//!
//! # Instruments
//!
//! Allocation count is the primary instrument: it is an exact integer, so a
//! change that removes an allocation moves it by a whole unit on a shared pod
//! where a single-shot wall-clock comparison cannot separate a real win from
//! drift. The counting allocator is `ProcessGlobal` because a parallel load
//! allocates on worker threads, which a thread-local interval would miss.
//!
//! Elapsed time is taken in a *separate* pass with the probe disabled: an
//! active process-global interval serializes every worker on two shared
//! counters, so sharing the region would report contention instead of work.
//!
//! `checksum` folds over every loaded row (origin coordinate, retained wire
//! bytes, decoded value) in order, so a change that reorders a row, drops one,
//! or reshapes a value changes it. Each arm asserts its checksum is stable
//! across repetitions; a before/after pair must report the same checksum.
//!
//! The `*_phase_split` lines attribute the load inside the reader. They are a
//! bench-local replica of `loader::parquet`'s read loop with a stopwatch around
//! each stage (`open`, `setup`, `decode`, `row_value`, `to_vec`), used only to
//! decide which site is worth parallelizing; they are not the claim.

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
use std::sync::Arc;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_core::host_probe::test_util::{CountingAllocator, ProcessGlobal};
use aiperf_workloads::dataset::loader::{DatasetSource, RawRow, RowOrigin, gzip_jsonl_rows};
use serde_json::json;

/// Process-global counting allocator for the measured interval.
#[global_allocator]
static ALLOCATOR: CountingAllocator<ProcessGlobal> = CountingAllocator::new();

/// Shard files in the many-shard fixture.
const SHARDS: usize = 64;
/// Rows in each shard, so the corpus is `SHARDS * ROWS_PER_SHARD` rows.
const ROWS_PER_SHARD: usize = 1000;
/// Timed repetitions per arm.
const ITERATIONS: u64 = 7;
/// Untimed repetitions that warm parser, page cache, and allocator state.
const WARMUP_ITERATIONS: usize = 2;
/// Approximate literal prompt size per row, in bytes.
const PROMPT_BYTES: usize = 512;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown parquet_shards argument");
    }
    let directory = tempfile::tempdir().expect("create the fixture directory");
    let rows = fixture_rows();
    let many = write_many_shards(directory.path(), &rows);
    let single = write_single_shard(directory.path(), &rows);

    measure("parquet_many_shards", &many);
    measure("parquet_single_shard", &single);

    diagnose("parquet_many_shards_phase_split", &many);
    diagnose("parquet_single_shard_phase_split", &single);
}

/// One generated fixture row, shared by both fixtures.
struct Row {
    text: String,
    session_id: String,
    output_length: i64,
}

/// The deterministic corpus: `SHARDS * ROWS_PER_SHARD` single-turn rows whose
/// text length varies per row so the decoder sees more than one record size.
fn fixture_rows() -> Vec<Row> {
    const FILLER: &str = "the quick brown fox jumps over the lazy dog over and over";
    let total = SHARDS * ROWS_PER_SHARD;
    (0..total)
        .map(|index| {
            let repeats = PROMPT_BYTES / FILLER.len() + 1 + index % 3;
            Row {
                text: format!("row {index:06}: {}", FILLER.repeat(repeats)),
                session_id: format!("session-{index:06}"),
                output_length: 32 + (index % 64) as i64,
            }
        })
        .collect()
}

/// Write the corpus as `SHARDS` Hugging Face shard files, one slice each.
fn write_many_shards(directory: &Path, rows: &[Row]) -> PathBuf {
    let folder = directory.join("many");
    std::fs::create_dir(&folder).expect("create the shard directory");
    for shard in 0..SHARDS {
        let start = shard * ROWS_PER_SHARD;
        let end = start + ROWS_PER_SHARD;
        let name = format!("train-{shard:05}-of-{SHARDS:05}.parquet");
        write_parquet_fixture(&folder.join(name), &rows[start..end]);
    }
    folder
}

/// Write the whole corpus as one shard file.
fn write_single_shard(directory: &Path, rows: &[Row]) -> PathBuf {
    let path = directory.join("single.parquet");
    write_parquet_fixture(&path, rows);
    path
}

fn write_parquet_fixture(path: &Path, rows: &[Row]) {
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

/// Measure one arm: elapsed in one pass, allocations in another, checksum
/// asserted stable across repetitions.
fn measure(name: &str, path: &Path) {
    let source = DatasetSource::Path(path.to_path_buf());
    for _ in 0..WARMUP_ITERATIONS {
        std::hint::black_box(gzip_jsonl_rows(&source).expect("warm the parquet fixture"));
    }

    let mut nanoseconds = 0_u64;
    let mut rows_loaded = 0_u64;
    let mut expected_checksum = None;
    for _ in 0..ITERATIONS {
        // Elapsed-only pass: the probe counts nothing, so no worker contends on
        // the shared allocation counters.
        let probe = AllocationProbe::disabled();
        let started = Instant::now();
        let rows = gzip_jsonl_rows(&source).expect("load the parquet fixture");
        let elapsed = started.elapsed();
        let _ = probe.finish();
        nanoseconds += u64::try_from(elapsed.as_nanos()).expect("iteration duration fits u64");
        rows_loaded += rows.len() as u64;

        // Digesting allocates, so it runs outside the measured interval.
        let checksum = checksum_rows(&rows);
        match expected_checksum {
            Some(expected) => assert_eq!(
                expected, checksum,
                "{name}: repetition changed the loaded rows"
            ),
            None => expected_checksum = Some(checksum),
        }
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    for _ in 0..ITERATIONS {
        let probe = AllocationProbe::start();
        let rows = gzip_jsonl_rows(&source).expect("load the parquet fixture");
        let sample = probe.finish();
        allocation_count += sample.allocation_count;
        allocated_bytes += sample.allocated_bytes;
        std::hint::black_box(rows);
    }

    println!(
        "{}",
        json!({
            "arm": name,
            "iterations": ITERATIONS,
            "rows": rows_loaded,
            "allocation_count": allocation_count,
            "allocated_bytes": allocated_bytes,
            "allocs_per_row": allocation_count as f64 / rows_loaded as f64,
            "nanoseconds": nanoseconds,
            "ns_per_row": nanoseconds as f64 / rows_loaded as f64,
            "checksum": expected_checksum.expect("at least one measured iteration"),
        })
    );
}

/// Attribute one whole load across the reader's stages.
///
/// A bench-local replica of `loader::parquet`'s read loop with a stopwatch per
/// stage. `row_value` is reproduced here (finite check, `to_json_value`, drop
/// null keys at every depth) because the product helper is private to its
/// module.
fn diagnose(name: &str, path: &Path) {
    use parquet::file::reader::{FileReader, SerializedFileReader};

    let files =
        aiperf_workloads::dataset::loader::parquet::parquet_files(path).expect("enumerate shards");
    let mut open_ns = 0_u64;
    let mut setup_ns = 0_u64;
    let mut decode_ns = 0_u64;
    let mut row_value_ns = 0_u64;
    let mut to_vec_ns = 0_u64;
    let mut rows = 0_u64;
    let mut wire_bytes = 0_u64;
    for file in &files {
        let started = Instant::now();
        let handle = std::fs::File::open(file).expect("open shard");
        open_ns += u64::try_from(started.elapsed().as_nanos()).expect("duration fits u64");

        let started = Instant::now();
        let reader = SerializedFileReader::new(handle).expect("read shard metadata");
        let iter = reader.get_row_iter(None).expect("open the row iterator");
        setup_ns += u64::try_from(started.elapsed().as_nanos()).expect("duration fits u64");

        for row in iter {
            let started = Instant::now();
            let row = row.expect("decode a row");
            decode_ns += u64::try_from(started.elapsed().as_nanos()).expect("duration fits u64");

            let started = Instant::now();
            let value = bench_row_value(row).expect("convert a row");
            row_value_ns += u64::try_from(started.elapsed().as_nanos()).expect("duration fits u64");

            let started = Instant::now();
            let wire = serde_json::to_vec(&value).expect("serialize a row");
            to_vec_ns += u64::try_from(started.elapsed().as_nanos()).expect("duration fits u64");
            wire_bytes += wire.len() as u64;
            rows += 1;
        }
    }
    let total = open_ns + setup_ns + decode_ns + row_value_ns + to_vec_ns;
    let share = |part: u64| part as f64 / total as f64;
    println!(
        "{}",
        json!({
            "arm": name,
            "files": files.len(),
            "rows": rows,
            "wire_bytes": wire_bytes,
            "total_ns": total,
            "open_ns": open_ns,
            "setup_ns": setup_ns,
            "decode_ns": decode_ns,
            "row_value_ns": row_value_ns,
            "to_vec_ns": to_vec_ns,
            "open_share": share(open_ns),
            "setup_share": share(setup_ns),
            "decode_share": share(decode_ns),
            "row_value_share": share(row_value_ns),
            "to_vec_share": share(to_vec_ns),
        })
    );
}

/// Reproduce `loader::parquet::row_value` for the phase attribution.
fn bench_row_value(row: parquet::record::Row) -> Result<serde_json::Value, String> {
    use parquet::record::Field;

    fn finite(field: &Field) -> bool {
        match field {
            Field::Float16(value) => value.is_finite(),
            Field::Float(value) => value.is_finite(),
            Field::Double(value) => value.is_finite(),
            Field::Group(row) => row.get_column_iter().all(|(_, field)| finite(field)),
            Field::ListInternal(list) => list.elements().iter().all(finite),
            Field::MapInternal(map) => map
                .entries()
                .iter()
                .all(|(key, value)| finite(key) && finite(value)),
            _ => true,
        }
    }

    for (_, field) in row.get_column_iter() {
        if !finite(field) {
            return Err("non-finite".to_owned());
        }
    }
    let mut value = row.to_json_value();
    drop_null_keys(&mut value);
    Ok(value)
}

/// Reproduce `loader::parquet::drop_null_keys`: null-valued object keys are
/// dropped at every depth, and null list elements are kept.
fn drop_null_keys(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => object.retain(|_, value| {
            drop_null_keys(value);
            !value.is_null()
        }),
        serde_json::Value::Array(items) => items.iter_mut().for_each(drop_null_keys),
        _ => {}
    }
}

fn checksum_rows(rows: &[RawRow]) -> u64 {
    let mut checksum = Checksum::new();
    checksum.int(rows.len() as u64);
    for row in rows {
        // The source coordinate is digested without its path: the fixture lives
        // in a fresh temporary directory each run, and the receipt has to be
        // comparable across runs. The row number still pins the framing.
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
        checksum.bytes(&serde_json::to_vec(&row.value).expect("serialize a loaded row"));
    }
    checksum.value()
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
