// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local Parquet dataset input: one file, a directory of shards, and the
//! record shape every file-backed loader receives.
//!
//! The oracle reads local Parquet through
//! `common/record_files.py::iter_records`, which every file-backed
//! loader shares. These tests pin the parts of that contract a loader can
//! observe: the row shape (nulls dropped), split selection over a shard
//! directory, and the refusals (non-finite floats, columns with no JSON
//! equivalent, an ambiguous split set).

use std::path::Path;
use std::sync::Arc;

use aiperf_workloads::dataset::error::DatasetError;
use aiperf_workloads::dataset::loader::parquet as local_parquet;
use aiperf_workloads::dataset::loader::{
    DatasetSource, RawRow, RowOrigin, gzip_jsonl_rows, probe_source,
};
use parquet::data_type::{ByteArray, ByteArrayType, FloatType, Int64Type};
use parquet::file::writer::{SerializedFileWriter, SerializedRowGroupWriter};
use parquet::schema::parser::parse_message_type;
use serde_json::json;

/// One column's values for a single-row-group fixture.
enum Column<'a> {
    /// A `REQUIRED BYTE_ARRAY (UTF8)` column.
    Str(&'a [&'a str]),
    /// An `OPTIONAL BYTE_ARRAY (UTF8)` column; `None` writes a null.
    OptionalStr(&'a [Option<&'a str>]),
    /// A `REQUIRED INT64` column.
    Int(&'a [i64]),
    /// A `REQUIRED FLOAT` column.
    Float(&'a [f32]),
}

fn write_parquet(path: &Path, message: &str, columns: &[Column<'_>]) {
    let schema = Arc::new(parse_message_type(message).unwrap());
    let mut bytes = Vec::new();
    {
        let mut writer = SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
        let mut group = writer.next_row_group().unwrap();
        for column in columns {
            write_column(&mut group, column);
        }
        group.close().unwrap();
        writer.close().unwrap();
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, &bytes).unwrap();
}

fn write_column(group: &mut SerializedRowGroupWriter<'_, &mut Vec<u8>>, column: &Column<'_>) {
    let mut writer = group.next_column().unwrap().unwrap();
    match column {
        Column::Str(values) => {
            let values: Vec<ByteArray> = values
                .iter()
                .map(|value| ByteArray::from(value.as_bytes().to_vec()))
                .collect();
            writer
                .typed::<ByteArrayType>()
                .write_batch(&values, None, None)
                .unwrap();
        }
        Column::OptionalStr(values) => {
            let defined: Vec<ByteArray> = values
                .iter()
                .flatten()
                .map(|value| ByteArray::from(value.as_bytes().to_vec()))
                .collect();
            let levels: Vec<i16> = values
                .iter()
                .map(|value| i16::from(value.is_some()))
                .collect();
            writer
                .typed::<ByteArrayType>()
                .write_batch(&defined, Some(&levels), None)
                .unwrap();
        }
        Column::Int(values) => {
            writer
                .typed::<Int64Type>()
                .write_batch(values, None, None)
                .unwrap();
        }
        Column::Float(values) => {
            writer
                .typed::<FloatType>()
                .write_batch(values, None, None)
                .unwrap();
        }
    }
    writer.close().unwrap();
}

fn values(rows: &[RawRow]) -> Vec<serde_json::Value> {
    rows.iter().map(|row| row.value.clone()).collect()
}

#[test]
fn local_parquet_file_reads_as_records_and_drops_top_level_nulls() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prompts.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); OPTIONAL BYTE_ARRAY image (UTF8); \
         REQUIRED INT64 tokens; }",
        &[
            Column::Str(&["hello", "world"]),
            Column::OptionalStr(&[Some("a.png"), None]),
            Column::Int(&[3, 4]),
        ],
    );

    let rows = gzip_jsonl_rows(&DatasetSource::Path(path.clone())).unwrap();

    // A null column the row never had is dropped, so the record keeps the
    // shape its JSONL twin had.
    assert_eq!(
        values(&rows),
        vec![
            json!({"text": "hello", "image": "a.png", "tokens": 3}),
            json!({"text": "world", "tokens": 4}),
        ]
    );
    assert_eq!(
        rows[1].origin,
        RowOrigin::ParquetRow {
            path: std::sync::Arc::from(path.as_path()),
            row: 1
        }
    );
    // A Parquet row has no authored JSON text to retain: `wire` would be a
    // re-serialization of `value`, and no loader that reads Parquet through
    // this reader consumes it, so the reader releases it
    // (`WireRetention::Release`). `None` means "not retained", not "the row had
    // no authored bytes".
    assert_eq!(rows[0].wire, None);
}

#[test]
fn nested_null_parquet_matches_the_oracle_fixture() {
    use sha2::{Digest as _, Sha256};

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nested-null");
    let parquet_bytes = std::fs::read(fixture.join("nested-null.parquet")).unwrap();
    let expected_bytes = std::fs::read(fixture.join("nested-null.expected.json")).unwrap();
    let provenance: serde_json::Value = serde_json::from_slice(
        &std::fs::read(fixture.join("nested-null.provenance.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        provenance["oracle"]["commit"],
        "bb79be22fdc8ce7860e7b81eda1e7765474d568c"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(&parquet_bytes)),
        provenance["fixture_sha256"]
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(&expected_bytes)),
        provenance["expected_sha256"]
    );

    let expected: Vec<serde_json::Value> = serde_json::from_slice(&expected_bytes).unwrap();
    let rows = gzip_jsonl_rows(&DatasetSource::Path(fixture.join("nested-null.parquet"))).unwrap();
    assert_eq!(values(&rows), expected);
}

#[test]
fn local_parquet_directory_reads_only_the_train_split() {
    let directory = tempfile::tempdir().unwrap();
    for (name, text) in [
        ("test-00000-of-00001.parquet", "from-test"),
        ("train-00000-of-00001.parquet", "from-train"),
    ] {
        write_parquet(
            &directory.path().join(name),
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
            &[Column::Str(&[text])],
        );
    }
    // Hadoop/Spark bookkeeping beside the shards is not data.
    std::fs::write(directory.path().join("_SUCCESS"), b"").unwrap();
    std::fs::write(directory.path().join("README.md"), b"docs").unwrap();
    std::fs::write(directory.path().join("aiperf.json"), b"{}").unwrap();

    assert!(local_parquet::is_parquet_input(directory.path()).unwrap());
    let rows = gzip_jsonl_rows(&DatasetSource::Path(directory.path().to_path_buf())).unwrap();

    assert_eq!(values(&rows), vec![json!({"text": "from-train"})]);
}

#[test]
fn local_parquet_directory_without_a_train_split_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    for name in [
        "alpha-00000-of-00001.parquet",
        "beta-00000-of-00001.parquet",
    ] {
        write_parquet(
            &directory.path().join(name),
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
            &[Column::Str(&["x"])],
        );
    }

    let error = local_parquet::parquet_files(directory.path()).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("hold the splits alpha, beta and none is named 'train'"),
        "{message}"
    );
    assert!(message.contains("point at one split's files"), "{message}");
}

#[test]
fn local_parquet_directory_mixing_formats_is_not_parquet_input() {
    let directory = tempfile::tempdir().unwrap();
    write_parquet(
        &directory.path().join("part-00000.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
        &[Column::Str(&["x"])],
    );
    std::fs::write(directory.path().join("notes.jsonl"), b"{}").unwrap();

    assert!(!local_parquet::is_parquet_input(directory.path()).unwrap());
}

#[test]
fn local_parquet_non_finite_float_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("scores.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED FLOAT score; }",
        &[Column::Str(&["x"]), Column::Float(&[f32::NAN])],
    );

    let error = gzip_jsonl_rows(&DatasetSource::Path(path)).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("parquet column 'score' in scores.parquet holds NaN or infinity"),
        "{message}"
    );
}

#[test]
fn local_parquet_binary_column_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("blobs.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED BYTE_ARRAY payload; }",
        &[Column::Str(&["raw"])],
    );

    let error = gzip_jsonl_rows(&DatasetSource::Path(path)).unwrap_err();
    assert!(
        matches!(error, DatasetError::Validation(ref message)
            if message.contains("parquet column 'payload' in blobs.parquet")),
        "{error}"
    );
}

#[test]
fn local_parquet_timestamp_nanos_column_is_refused() {
    // pandas' default `datetime64[ns]` writes TIMESTAMP(NANOS) with no
    // converted-type twin; the record API would otherwise hand back bare
    // integer nanoseconds, which the oracle refuses.
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("events.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED INT64 ts (TIMESTAMP(NANOS,false)); }",
        &[Column::Int(&[1_700_000_000_000_000_000])],
    );

    let error = gzip_jsonl_rows(&DatasetSource::Path(path)).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("parquet column 'ts' in events.parquet has type"),
        "{message}"
    );
    assert!(message.contains("cannot hold"), "{message}");
}

#[test]
fn probing_skips_an_empty_first_shard() {
    let directory = tempfile::tempdir().unwrap();
    write_parquet(
        &directory.path().join("train-00000-of-00002.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
        &[Column::Str(&[])],
    );
    write_parquet(
        &directory.path().join("train-00001-of-00002.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
        &[Column::Str(&["second-shard"])],
    );

    let probe = probe_source(&DatasetSource::Path(directory.path().to_path_buf())).unwrap();
    assert_eq!(probe.value, Some(json!({"text": "second-shard"})));
}

#[test]
fn probing_a_parquet_directory_reports_the_first_shard() {
    // The oracle probes with `_parquet_probe_name`, the first shard, so a
    // suffix-gated loader can claim a shard directory and then be refused by
    // the format gate with the named remedy.
    let directory = tempfile::tempdir().unwrap();
    write_parquet(
        &directory.path().join("train-00000-of-00001.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
        &[Column::Str(&["shard"])],
    );

    let probe = probe_source(&DatasetSource::Path(directory.path().to_path_buf())).unwrap();
    assert_eq!(
        probe.path,
        Some(directory.path().join("train-00000-of-00001.parquet"))
    );
}

#[test]
fn shard_split_names_match_case_insensitively() {
    let directory = tempfile::tempdir().unwrap();
    for name in [
        "test-00000-of-00001.parquet",
        "train-00000-OF-00001.parquet",
    ] {
        write_parquet(
            &directory.path().join(name),
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
            &[Column::Str(&["x"])],
        );
    }

    let files = local_parquet::parquet_files(directory.path()).unwrap();
    assert_eq!(
        files,
        vec![directory.path().join("train-00000-OF-00001.parquet")]
    );
}

#[test]
fn probing_parquet_input_reads_the_first_record() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prompts.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
        &[Column::Str(&["first", "second"])],
    );

    let probe = probe_source(&DatasetSource::Path(path.clone())).unwrap();
    assert_eq!(probe.value, Some(json!({"text": "first"})));
    assert_eq!(probe.path, Some(path));
}

#[test]
fn probing_a_parquet_directory_reads_the_first_train_shard() {
    let directory = tempfile::tempdir().unwrap();
    write_parquet(
        &directory.path().join("train-00000-of-00001.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
        &[Column::Str(&["shard"])],
    );

    let probe = probe_source(&DatasetSource::Path(directory.path().to_path_buf())).unwrap();
    assert_eq!(probe.value, Some(json!({"text": "shard"})));
}

#[test]
fn a_projected_probe_reads_only_the_named_columns() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prompts.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED BYTE_ARRAY audio (UTF8); \
         REQUIRED INT64 tokens; }",
        &[
            Column::Str(&["hello", "world"]),
            Column::Str(&["a.wav", "b.wav"]),
            Column::Int(&[3, 4]),
        ],
    );

    let projected = local_parquet::first_parquet_value_projected(&path, &["text"]).unwrap();
    assert_eq!(projected, Some(json!({"text": "hello"})));

    // Projection is a probe-only restriction: the full read keeps every column.
    let full = local_parquet::first_parquet_value(&path).unwrap();
    assert_eq!(
        full,
        Some(json!({"text": "hello", "audio": "a.wav", "tokens": 3}))
    );
}

#[test]
fn a_projected_probe_omits_a_column_the_file_does_not_carry() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prompts.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
        &[Column::Str(&["first", "second"])],
    );

    // The timing probe asks for columns a non-trace dataset does not have; the
    // projection drops them rather than refusing the file, and the record is
    // empty rather than the full row.
    let projected =
        local_parquet::first_parquet_value_projected(&path, &["timestamp", "delay", "turns"])
            .unwrap();
    assert_eq!(projected, Some(json!({})));
}

#[test]
fn a_projected_probe_matches_the_full_read_restricted_to_its_columns() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prompts.parquet");
    write_parquet(
        &path,
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED BYTE_ARRAY audio (UTF8); \
         REQUIRED INT64 tokens; }",
        &[
            Column::Str(&["hello", "world"]),
            Column::Str(&["a.wav", "b.wav"]),
            Column::Int(&[3, 4]),
        ],
    );

    let full = local_parquet::first_parquet_value(&path)
        .unwrap()
        .expect("first record");
    let projected =
        local_parquet::first_parquet_value_projected(&path, &["audio", "tokens"]).unwrap();
    let mut expected = full;
    expected
        .as_object_mut()
        .expect("record is an object")
        .retain(|key, _| key == "audio" || key == "tokens");
    assert_eq!(projected, Some(expected));
}

#[test]
fn parquet_directory_reads_shards_in_name_order() {
    // More than one shard, each under the row-conversion parallel floor, so the
    // shard-parallel read is exercised while every shard converts serially.
    let directory = tempfile::tempdir().unwrap();
    let total = 8;
    for shard in 0..total {
        let name = format!("train-{shard:05}-of-{total:05}.parquet");
        let first = format!("shard-{shard}-a");
        let second = format!("shard-{shard}-b");
        write_parquet(
            &directory.path().join(name),
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
            &[Column::Str(&[first.as_str(), second.as_str()])],
        );
    }

    let rows = gzip_jsonl_rows(&DatasetSource::Path(directory.path().to_path_buf())).unwrap();

    let expected: Vec<serde_json::Value> = (0..total)
        .flat_map(|shard| {
            [
                json!({"text": format!("shard-{shard}-a")}),
                json!({"text": format!("shard-{shard}-b")}),
            ]
        })
        .collect();
    assert_eq!(values(&rows), expected);
    // Each shard restarts its own zero-based row index, matching the serial
    // read's `RowOrigin`.
    let row_indices: Vec<usize> = rows
        .iter()
        .map(|row| match &row.origin {
            RowOrigin::ParquetRow { row, .. } => *row,
            other => panic!("unexpected origin {other:?}"),
        })
        .collect();
    assert_eq!(row_indices, [0, 1].repeat(total));
}

#[test]
fn parquet_row_cap_spans_shards_in_read_order() {
    // The cap carries a running budget between shards, so the shards are read
    // sequentially and the first `max_rows` rows across them are kept.
    let directory = tempfile::tempdir().unwrap();
    let total = 4;
    for shard in 0..total {
        let name = format!("train-{shard:05}-of-{total:05}.parquet");
        let rows = [
            format!("shard-{shard}-0"),
            format!("shard-{shard}-1"),
            format!("shard-{shard}-2"),
        ];
        let refs: Vec<&str> = rows.iter().map(String::as_str).collect();
        write_parquet(
            &directory.path().join(name),
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
            &[Column::Str(&refs)],
        );
    }

    let rows = local_parquet::read_parquet_rows(directory.path(), Some(5)).unwrap();

    assert_eq!(
        values(&rows),
        vec![
            json!({"text": "shard-0-0"}),
            json!({"text": "shard-0-1"}),
            json!({"text": "shard-0-2"}),
            json!({"text": "shard-1-0"}),
            json!({"text": "shard-1-1"}),
        ]
    );
    let row_indices: Vec<usize> = rows
        .iter()
        .map(|row| match &row.origin {
            RowOrigin::ParquetRow { row, .. } => *row,
            other => panic!("unexpected origin {other:?}"),
        })
        .collect();
    assert_eq!(row_indices, vec![0, 1, 2, 0, 1]);
}

#[test]
fn parquet_shard_error_is_reported_in_read_order() {
    // The second shard holds a non-finite float and the third a column with no
    // JSON equivalent. The parallel read must still publish the second shard's
    // failure, which is the one the serial read reports first.
    let directory = tempfile::tempdir().unwrap();
    write_parquet(
        &directory.path().join("train-00000-of-00003.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); }",
        &[Column::Str(&["ok"])],
    );
    write_parquet(
        &directory.path().join("train-00001-of-00003.parquet"),
        "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED FLOAT score; }",
        &[Column::Str(&["x"]), Column::Float(&[f32::NAN])],
    );
    write_parquet(
        &directory.path().join("train-00002-of-00003.parquet"),
        "message schema { REQUIRED BYTE_ARRAY payload; }",
        &[Column::Str(&["raw"])],
    );

    let error = gzip_jsonl_rows(&DatasetSource::Path(directory.path().to_path_buf())).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains(
            "parquet column 'score' in train-00001-of-00003.parquet holds NaN or infinity"
        ),
        "{message}"
    );
}
