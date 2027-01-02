// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local Parquet input reaches the file-backed loaders.
//!
//! The oracle reads local Parquet through `common/record_files.py::iter_records`,
//! which `BaseFileLoader._iter_record_dicts` shares, so `single_turn` and
//! `multi_turn` accept a `.parquet` file exactly as they accept JSONL. These
//! tests drive the registry, not the reader, so they prove the loader and
//! detection wiring rather than the decoder.

use std::path::Path;
use std::sync::Arc;

use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::loader::parquet as local_parquet;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::loaders::registry::LoaderRegistry;
use parquet::data_type::{ByteArray, ByteArrayType};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

/// Write a one-column `(text)` Parquet file holding `rows`.
fn write_text_parquet(path: &Path, rows: &[&str]) {
    let schema = Arc::new(
        parse_message_type("message schema { REQUIRED BYTE_ARRAY text (UTF8); }").unwrap(),
    );
    let mut bytes = Vec::new();
    {
        let mut writer = SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
        let mut group = writer.next_row_group().unwrap();
        let mut column = group.next_column().unwrap().unwrap();
        let values: Vec<ByteArray> = rows
            .iter()
            .map(|row| ByteArray::from(row.as_bytes().to_vec()))
            .collect();
        column
            .typed::<ByteArrayType>()
            .write_batch(&values, None, None)
            .unwrap();
        column.close().unwrap();
        group.close().unwrap();
        writer.close().unwrap();
    }
    std::fs::write(path, &bytes).unwrap();
}

fn compose() -> ComposeConfig {
    ComposeConfig::new("mock-model", RngRoot::new(Some(42)))
}

#[tokio::test]
async fn single_turn_loads_a_local_parquet_file() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prompts.parquet");
    write_text_parquet(&path, &["alpha", "beta", "gamma"]);
    assert!(local_parquet::is_parquet_input(&path).unwrap());

    let registry = LoaderRegistry::with_core_formats().unwrap();
    let dataset = registry
        .build_dataset(
            Some("single_turn"),
            &LoadConfig::new(DatasetSource::Path(path)),
            &compose(),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();

    assert_eq!(dataset.conversations().len(), 3);
}

#[tokio::test]
async fn local_parquet_input_auto_detects_single_turn() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prompts.parquet");
    write_text_parquet(&path, &["alpha"]);

    let registry = LoaderRegistry::with_core_formats().unwrap();
    let (dataset, format) = registry
        .build_dataset_with_format(
            None,
            &LoadConfig::new(DatasetSource::Path(path)),
            &compose(),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();

    assert_eq!(format, "single_turn");
    assert_eq!(dataset.conversations().len(), 1);
}

#[tokio::test]
async fn parquet_input_is_refused_for_a_format_that_cannot_read_it() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prompts.parquet");
    write_text_parquet(&path, &["alpha"]);

    let registry = LoaderRegistry::with_core_formats().unwrap();
    let error = registry
        .build_dataset(
            Some("raw_payload"),
            &LoadConfig::new(DatasetSource::Path(path)),
            &compose(),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap_err();

    let message = error.to_string();
    assert!(
        message.contains("Dataset format 'raw_payload' does not read parquet files"),
        "{message}"
    );
}
