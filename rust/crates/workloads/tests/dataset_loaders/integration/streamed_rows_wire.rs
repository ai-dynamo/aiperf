// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The streamed JSONL reader retains no corpus-sized `wire` copy.
//!
//! `multi_turn` and `bailian_trace` load through
//! `streamed_jsonl_rows_from_path`, whose whole-file counterpart retains each
//! record's authored bytes zero-copy via `Bytes::slice_ref`; retaining them on
//! the streamed path is a copy per record instead, and neither composer reads
//! `wire`. `single_turn` reads through `JsonlLines` directly and frames a
//! bounded batch, so its bound is the batch cap rather than one record — see
//! [`SINGLE_TURN_BOUNDED_BATCH_ALLOWANCE_BYTES`].
//!
//! These tests pin the absence of a retained copy against a counting allocator,
//! and pin that removing it changes nothing else: the decoded values, the
//! origins, and the row order are identical to the padded fixture's.
//!
//! # Why the fixture is padded instead of simply large
//!
//! Structural whitespace inside a JSON object is skipped by `serde_json`
//! without allocating, and decodes to the same `Value` as the compact form.
//! Padding therefore adds bytes to each *record* while leaving every other
//! allocation — the decoded value, the origin path, the row vector — byte for
//! byte identical. The only thing that can respond to the padding is a copy of
//! the record's own bytes, which is exactly the operation under test.
//!
//! The reader's own line buffer does grow with the record length, so the bound
//! is a small constant number of line lengths, not zero. A per-record copy
//! costs one line length per record and blows through it by construction.

use std::path::Path;

use aiperf_core::host_probe::allocation_probe::{AllocationProbe, AllocationSample};
use aiperf_workloads::dataset::loader::{
    DatasetLoader, DatasetSource, LoadConfig, RawRow, RowOrigin,
};
use aiperf_workloads::dataset::loaders::{
    BailianTraceDatasetLoader, MultiTurnDatasetLoader, SingleTurnDatasetLoader,
};

/// Records per fixture. Enough that a per-record copy dwarfs the fixed
/// allocation traffic of one load.
const ROWS: usize = 64;

/// Records in the `single_turn` fixture.
///
/// `single_turn` frames a bounded batch, so this fixture must be **larger than
/// one batch** for the batch buffer to be distinguishable from a retained
/// per-record copy: at [`PADDED_RECORD_BYTES`] a per-record copy costs
/// `5,000 * 8,192 = 40.96 MB`, past the 32 MiB batch cap. A fixture smaller
/// than one batch would make the two indistinguishable.
///
/// This size also takes the **parallel** decode leg, so the per-record decode
/// and any `wire` copy run on a rayon worker. The probe this binary installs is
/// thread-local, so the allowance below measures the **main-thread framing
/// buffer only**; retention is asserted directly by `wire.is_none()`.
const SINGLE_TURN_ROWS: usize = 5_000;

/// Authored bytes per padded record, including the surrounding braces.
const PADDED_RECORD_BYTES: usize = 8192;

/// How much more the padded fixture may allocate than the compact one.
///
/// The only length-sensitive allocations left on this path are the reader's own
/// bookkeeping for one record — its line buffer and the framing around it —
/// which cost a small multiple of a single record's length however many records
/// follow. Allowing one eighth of what a per-record copy would cost
/// (`ROWS * PADDED_RECORD_BYTES`, 512 KiB here) leaves that bookkeeping a wide
/// margin while a retained copy cannot fit inside it by a factor of eight.
const PADDED_FIXTURE_ALLOWANCE_BYTES: u64 = (ROWS as u64 * PADDED_RECORD_BYTES as u64) / 8;

/// What the `single_turn` loader may allocate beyond the compact fixture.
///
/// This bounds the **framing buffer**, which the loader fills on the calling
/// thread: one buffer, cleared when the batch is decoded, capped at
/// `SINGLE_TURN_READ_BATCH_BYTES` (32 MiB). The fixture is larger than one
/// batch, so an unbounded buffer would show up as ~41 MB and fail here.
///
/// It does **not** bound per-record retention. The fixture takes the parallel
/// decode leg, so a `wire` copy would be made on a rayon worker, and the
/// thread-local probe this binary installs cannot see worker allocations — the
/// process-global scope exists for exactly that case. Retention is asserted
/// directly by `wire.is_none()` instead, and a `row.wire = Some(copy)` mutation
/// fails there.
const SINGLE_TURN_BOUNDED_BATCH_ALLOWANCE_BYTES: u64 = 36 * 1024 * 1024;

/// One JSON object of exactly [`PADDED_RECORD_BYTES`], with `inner` as its
/// members and structural whitespace making up the difference.
fn padded_record(inner: &str) -> String {
    let padding = PADDED_RECORD_BYTES - 2 - inner.len();
    let mut record = String::with_capacity(PADDED_RECORD_BYTES);
    record.push('{');
    record.extend(std::iter::repeat_n(' ', padding));
    record.push_str(inner);
    record.push('}');
    assert_eq!(record.len(), PADDED_RECORD_BYTES);
    record
}

fn compact_record(inner: &str) -> String {
    format!("{{{inner}}}")
}

fn write_jsonl(path: &Path, rows: usize, record: impl Fn() -> String) {
    let mut contents = String::new();
    for _ in 0..rows {
        contents.push_str(&record());
        contents.push('\n');
    }
    std::fs::write(path, contents).expect("write fixture");
}

/// Load `path` through `loader` with only the allocation probe active.
fn load_measured(loader: &dyn DatasetLoader, path: &Path) -> (Vec<RawRow>, AllocationSample) {
    let config = LoadConfig::new(DatasetSource::Path(path.to_path_buf()));
    // Built before the interval opens: the runtime's own allocation is not
    // part of the load.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    let probe = AllocationProbe::start();
    let rows = runtime
        .block_on(loader.load(&config))
        .expect("load rows from the fixture");
    let sample = probe.finish();
    (rows, sample)
}

/// Load a compact and a same-value padded fixture of `rows` records and assert
/// that the padded one paid no corpus-sized copy, while both decoded
/// identically.
fn assert_no_per_record_wire_copy(
    loader: &dyn DatasetLoader,
    inner: &str,
    rows: usize,
    allowance: u64,
) {
    let directory = tempfile::tempdir().expect("tempdir");
    // Equal-length file names: the per-row origin holds the path, so a name
    // length difference would show up as an allocation difference unrelated to
    // the copy under test.
    let compact = directory.path().join("compact.jsonl");
    let padded = directory.path().join("padded_.jsonl");
    assert_eq!(
        compact.file_name().map(|name| name.len()),
        padded.file_name().map(|name| name.len())
    );
    write_jsonl(&compact, rows, || compact_record(inner));
    write_jsonl(&padded, rows, || padded_record(inner));

    let (padded_rows, padded_sample) = load_measured(loader, &padded);
    let (compact_rows, compact_sample) = load_measured(loader, &compact);

    assert_eq!(padded_rows.len(), rows);
    assert_eq!(compact_rows.len(), rows);
    for (index, (padded_row, compact_row)) in padded_rows.iter().zip(&compact_rows).enumerate() {
        let line = index + 1;
        // The contract: no retained authored bytes on this reader.
        assert!(
            padded_row.wire.is_none(),
            "{loader_name}: row {line} retained a wire copy",
            loader_name = loader.name()
        );
        assert!(
            compact_row.wire.is_none(),
            "{loader_name}: row {line} retained a wire copy",
            loader_name = loader.name()
        );
        // Observable behaviour is unchanged: same decoded value, same origin,
        // same order, whether or not the record carried structural whitespace.
        assert_eq!(
            padded_row.value,
            compact_row.value,
            "{loader_name}: padding changed the decoded value of row {line}",
            loader_name = loader.name()
        );
        assert_eq!(
            padded_row.origin,
            RowOrigin::FileLine {
                path: std::sync::Arc::from(padded.as_path()),
                line,
            }
        );
        assert_eq!(
            compact_row.origin,
            RowOrigin::FileLine {
                path: std::sync::Arc::from(compact.as_path()),
                line,
            }
        );
    }

    let extra = padded_sample.allocated_bytes - compact_sample.allocated_bytes;
    println!(
        "STREAMED-WIRE {}: rows={rows} record_bytes={PADDED_RECORD_BYTES} \
         padded_allocated={} compact_allocated={} extra_from_padding={extra} \
         allowance={allowance} per_record_copy_would_cost={}",
        loader.name(),
        padded_sample.allocated_bytes,
        compact_sample.allocated_bytes,
        rows * PADDED_RECORD_BYTES,
    );
    assert!(
        padded_sample.allocated_bytes > compact_sample.allocated_bytes && extra < allowance,
        "{}: padding {rows} records with structural whitespace allocated {extra} more bytes \
         (padded {} / compact {}); retaining each record's authored bytes would cost {} and \
         exceed the {allowance}-byte allowance",
        loader.name(),
        padded_sample.allocated_bytes,
        compact_sample.allocated_bytes,
        rows * PADDED_RECORD_BYTES,
    );
}

/// `single_turn` frames a bounded batch instead of one record, so this fixture
/// is larger than one batch and the two assertions cover different things:
/// `wire.is_none()` covers per-record retention, and the allowance bounds the
/// main-thread framing buffer (see
/// [`SINGLE_TURN_BOUNDED_BATCH_ALLOWANCE_BYTES`]).
///
/// **Limitation, stated rather than hidden:** the allowance cannot be exercised
/// in isolation by a mutation that makes a *dead* temporary copy inside the
/// decode closure — the compiler elides that allocation, and the measured
/// `extra_from_padding` does not move. The allowance was instead shown live by
/// lowering it below the measured value, which fails at the allowance
/// assertion; the retention regression is shown by a `row.wire = Some(copy)`
/// mutation, which fails at `wire.is_none()`.
#[test]
fn single_turn_streamed_rows_retain_no_wire_and_bound_the_batch() {
    assert_no_per_record_wire_copy(
        &SingleTurnDatasetLoader,
        r#""type":"single_turn","text":"hello world""#,
        SINGLE_TURN_ROWS,
        SINGLE_TURN_BOUNDED_BATCH_ALLOWANCE_BYTES,
    );
}

#[test]
fn multi_turn_streamed_rows_do_not_copy_each_record() {
    assert_no_per_record_wire_copy(
        &MultiTurnDatasetLoader,
        r#""session_id":"session-0","turns":[{"role":"user","text":"hello world"}]"#,
        ROWS,
        PADDED_FIXTURE_ALLOWANCE_BYTES,
    );
}

#[test]
fn bailian_trace_streamed_rows_do_not_copy_each_record() {
    assert_no_per_record_wire_copy(
        &BailianTraceDatasetLoader,
        r#""chat_id":1,"parent_chat_id":-1,"timestamp":1.0,"input_length":8,"output_length":4,"turn":1,"hash_ids":[1,2],"text_input":"hello world""#,
        ROWS,
        PADDED_FIXTURE_ALLOWANCE_BYTES,
    );
}
