// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A file-backed load shares one source-path allocation across its rows.
//!
//! [`RowOrigin`] carries the source coordinate of every parsed row. The path is
//! a shared handle, so a load of `N` rows from one file allocates the path once
//! and clones the handle `N` times, and the rendered coordinate stays
//! `<path>:<ordinal>`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_workloads::dataset::loader::{DatasetSource, RowOrigin, jsonl_rows};

/// Rows in the allocation fixture.
const ROWS: usize = 64;

/// Pinned allocation ceiling for one file-backed load of [`ROWS`] rows.
///
/// Measured on a Linux development host: 264 allocations with the shared path
/// handle. A per-row path copy would add one allocation per row (327 for
/// [`ROWS`]), so 296 separates the two without pinning an exact count.
const SHARED_PATH_ALLOCATION_CEILING: u64 = 296;

fn write_fixture(directory: &Path) -> PathBuf {
    let mut text = String::new();
    for index in 0..ROWS {
        // Fixed-width records keep the per-row work uniform across the file.
        text.push_str(&format!("{{\"text\":\"row {index:04}\"}}\n"));
    }
    let path = directory.join("rows.jsonl");
    std::fs::write(&path, text).expect("write the JSONL fixture");
    path
}

/// Every row of one file-backed load shares a single path allocation, and each
/// row still renders its own one-based line against that path.
#[test]
fn file_backed_rows_share_one_path_handle() {
    let directory = tempfile::tempdir().expect("create the fixture directory");
    let path = write_fixture(directory.path());

    let rows = jsonl_rows(&DatasetSource::Path(path.clone())).expect("load the fixture");
    assert_eq!(rows.len(), ROWS);

    let first: &Arc<Path> = match &rows[0].origin {
        RowOrigin::FileLine { path, .. } => path,
        other => panic!("a file-backed row is not a file line: {other}"),
    };
    for (index, row) in rows.iter().enumerate() {
        let RowOrigin::FileLine {
            path: origin_path,
            line,
        } = &row.origin
        else {
            panic!("file-backed row {index} is not a file line: {}", row.origin);
        };
        assert_eq!(*line, index + 1);
        assert_eq!(
            row.origin.to_string(),
            format!("{}:{}", path.display(), index + 1),
            "row {index} renders a different source coordinate"
        );
        assert!(
            Arc::ptr_eq(first, origin_path),
            "row {index} allocated its own copy of the source path"
        );
    }
}

/// The path-bearing origin variants keep their exact rendering.
///
/// This pins the format itself rather than trusting a rendered string that
/// happens to match by construction at one call site.
#[test]
fn origin_display_keeps_the_path_and_ordinal_formats() {
    let path: Arc<Path> = Arc::from(Path::new("/data/traces.jsonl"));
    assert_eq!(
        RowOrigin::FileLine {
            path: Arc::clone(&path),
            line: 7
        }
        .to_string(),
        "/data/traces.jsonl:7"
    );
    assert_eq!(
        RowOrigin::JsonPointer {
            path: Some(Arc::clone(&path)),
            pointer: "/data/0/payloads/1".to_owned(),
        }
        .to_string(),
        "/data/traces.jsonl:/data/0/payloads/1"
    );
    assert_eq!(
        RowOrigin::JsonPointer {
            path: None,
            pointer: "/data/0/payloads/1".to_owned(),
        }
        .to_string(),
        "inline JSON:/data/0/payloads/1"
    );
    // A remote coordinate names its own source, so it renders without the
    // `inline JSON:` prefix that would misdescribe it as an in-memory pointer.
    assert_eq!(
        RowOrigin::JsonPointer {
            path: None,
            pointer: "hf://org/ds@rev/traces.jsonl#/0".to_owned(),
        }
        .to_string(),
        "hf://org/ds@rev/traces.jsonl#/0"
    );
    assert_eq!(
        RowOrigin::JsonPointer {
            path: None,
            pointer: "https://example.test/data.json#/0".to_owned(),
        }
        .to_string(),
        "https://example.test/data.json#/0"
    );
    assert_eq!(
        RowOrigin::ParquetRow {
            path: Arc::clone(&path),
            row: 3
        }
        .to_string(),
        "/data/traces.jsonl: parquet row 3"
    );
    assert_eq!(
        RowOrigin::Inline { index: 4 }.to_string(),
        "inline record 4"
    );
}

/// A malformed record still fails with the same path and one-based line.
#[test]
fn malformed_record_names_the_source_path_and_line() {
    let directory = tempfile::tempdir().expect("create the fixture directory");
    let path = directory.path().join("bad.jsonl");
    std::fs::write(&path, b"{\"text\":\"ok\"}\n{\"text\":\n").expect("write the fixture");

    let error = jsonl_rows(&DatasetSource::Path(path.clone())).expect_err("line 2 is malformed");
    let message = error.to_string();
    assert!(
        message.starts_with(&format!(
            "invalid dataset: {}:2: invalid JSON: ",
            path.display()
        )),
        "the error does not name the same path and line: {message}"
    );
}

/// One load of a multi-row file allocates the source path once, not per row.
#[test]
fn multi_row_file_load_allocates_the_path_once() {
    let directory = tempfile::tempdir().expect("create the fixture directory");
    let path = write_fixture(directory.path());

    // Warm the parser and allocator state so the measured pass reflects
    // steady-state row work.
    let warm = jsonl_rows(&DatasetSource::Path(path.clone())).expect("warm the loader");
    assert_eq!(warm.len(), ROWS);
    drop(warm);

    let probe = AllocationProbe::start();
    let rows = jsonl_rows(&DatasetSource::Path(path)).expect("load the fixture");
    let sample = probe.finish();

    assert_eq!(rows.len(), ROWS);
    assert!(
        sample.allocation_count <= SHARED_PATH_ALLOCATION_CEILING,
        "loading {ROWS} rows from one file allocated {} times; the source path \
         is being allocated per row again",
        sample.allocation_count
    );
}
