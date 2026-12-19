// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decompose the local-file JSONL read path into its stages.
//!
//! Run with
//! `cargo run --release -p aiperf-workloads --example dataset_jsonl_read_probe -- <file.jsonl>`.
//!
//! The product's `read_rows` phase is one span, so a slow corpus does not say
//! which stage owns the time. This probe runs the same bytes through framing
//! alone, framing plus trimming, framing plus trimming plus a `Value` decode,
//! the same with a `RawValue` decode, and finally the public `jsonl_rows` entry
//! point, and prints one line per stage. The stages are cumulative so the
//! differences are attributable: `decode - trim` is the `Value` tree, and
//! `trim - frame` is the UTF-8 validation `trim_jsonl_line` performs.
//!
//! This is a diagnostic, not a benchmark: it prints wall clock once per stage
//! with no repetition, so it locates a cost rather than proving a delta.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::path::PathBuf;
use std::time::Instant;

use aiperf_workloads::dataset::loader::{
    DatasetSource, jsonl_rows, trim_jsonl_line, universal_jsonl_lines,
};
use bytes::Bytes;

fn main() {
    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: jsonl_read_probe <file.jsonl>"),
    );
    let shared_path: std::sync::Arc<std::path::Path> = std::sync::Arc::from(path.as_path());
    // The public entry point runs first, on a cold page cache and a cold
    // allocator, so its number is the one the product's first load pays. The
    // stage decomposition below then re-reads the same bytes warm.
    let started = Instant::now();
    let rows = jsonl_rows(&DatasetSource::Path(path.clone())).expect("load the corpus");
    let cold_whole = started.elapsed();
    println!("jsonl_rows_cold: {cold_whole:?} rows={}", rows.len());
    drop(rows);

    let started = Instant::now();
    let bytes = Bytes::from(std::fs::read(&path).expect("read the corpus"));
    let read_only = started.elapsed();
    println!("corpus_bytes={} read_only={read_only:?}", bytes.len());

    let started = Instant::now();
    let mut framed = 0usize;
    let mut framed_bytes = 0usize;
    for line in universal_jsonl_lines(&bytes) {
        framed += 1;
        framed_bytes += line.len();
    }
    let frame = started.elapsed();
    println!("frame: {frame:?} lines={framed} bytes={framed_bytes}");

    let started = Instant::now();
    let mut trimmed = 0usize;
    for line in universal_jsonl_lines(&bytes) {
        if !trim_jsonl_line(line).is_empty() {
            trimmed += 1;
        }
    }
    let trim = started.elapsed();
    println!("frame+trim: {trim:?} lines={trimmed}");

    let started = Instant::now();
    let mut decoded = 0usize;
    let mut members = 0usize;
    for line in universal_jsonl_lines(&bytes) {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        let value: serde_json::Value =
            serde_json::from_slice(line).expect("the corpus is valid JSONL");
        members += value.as_object().map_or(0, serde_json::Map::len);
        decoded += 1;
    }
    let decode = started.elapsed();
    println!("frame+trim+value: {decode:?} rows={decoded} members={members}");

    let started = Instant::now();
    let mut raw = 0usize;
    for line in universal_jsonl_lines(&bytes) {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        let _value: Box<serde_json::value::RawValue> =
            serde_json::from_slice(line).expect("the corpus is valid JSONL");
        raw += 1;
    }
    let raw_decode = started.elapsed();
    println!("frame+trim+rawvalue: {raw_decode:?} rows={raw}");

    let started = Instant::now();
    let mut retained: Vec<serde_json::Value> = Vec::new();
    for line in universal_jsonl_lines(&bytes) {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        retained.push(serde_json::from_slice(line).expect("the corpus is valid JSONL"));
    }
    let retain_value = started.elapsed();
    println!(
        "frame+trim+retain_value: {retain_value:?} rows={}",
        retained.len()
    );
    drop(retained);

    let started = Instant::now();
    let mut retained_rows = Vec::new();
    for (index, line) in universal_jsonl_lines(&bytes).enumerate() {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        let value: serde_json::Value =
            serde_json::from_slice(line).expect("the corpus is valid JSONL");
        retained_rows.push(aiperf_workloads::dataset::loader::RawRow {
            source_scope: None,
            value,
            wire: Some(bytes.slice_ref(line)),
            session_id: None,
            group_key: None,
            typed: None,
            origin: aiperf_workloads::dataset::loader::RowOrigin::Inline { index },
        });
    }
    let retain_row_inline = started.elapsed();
    println!(
        "frame+trim+retain_rawrow(inline origin): {retain_row_inline:?} rows={}",
        retained_rows.len()
    );
    drop(retained_rows);

    let started = Instant::now();
    let mut retained_rows = Vec::new();
    for (index, line) in universal_jsonl_lines(&bytes).enumerate() {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        let value: serde_json::Value =
            serde_json::from_slice(line).expect("the corpus is valid JSONL");
        retained_rows.push(aiperf_workloads::dataset::loader::RawRow {
            source_scope: None,
            value,
            wire: Some(bytes.slice_ref(line)),
            session_id: None,
            group_key: None,
            typed: None,
            origin: aiperf_workloads::dataset::loader::RowOrigin::FileLine {
                path: std::sync::Arc::clone(&shared_path),
                line: index + 1,
            },
        });
    }
    let retain_row_fileline = started.elapsed();
    println!(
        "frame+trim+retain_rawrow(fileline origin): {retain_row_fileline:?} rows={}",
        retained_rows.len()
    );
    drop(retained_rows);

    let started = Instant::now();
    let warm_rows = jsonl_rows(&DatasetSource::Path(path)).expect("load the corpus");
    let whole = started.elapsed();
    println!("jsonl_rows_warm: {whole:?} rows={}", warm_rows.len());
}
