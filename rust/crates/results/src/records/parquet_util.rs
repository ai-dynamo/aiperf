// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared Arrow/Parquet writer boilerplate.
//!
//! The aggregated server-metrics sink (`super::parquet`) and the per-request
//! sidecar (`super::per_record_parquet`) build nullable Arrow columns and
//! Zstd-plus-metadata writer properties identically. Those primitives live
//! here so both sinks share one definition; each sink keeps its own
//! `build_schema`/`build_record_batch` and its own `write_parquet` wrapper
//! (which differ in their `with_context` messages and directory handling).

#[cfg(test)]
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow::array::{ArrayRef, Float64Array, StringArray};
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

/// Build a nullable UTF-8 column.
///
/// Accepts any `AsRef<str>` element so callers holding borrowed slices pass
/// them directly: `StringArray` copies into its own contiguous values buffer, so
/// an owned `String` built only to be consumed here is a wasted allocation per
/// row per column.
pub fn string_column<I, Ptr>(values: I) -> ArrayRef
where
    I: Iterator<Item = Option<Ptr>>,
    Ptr: AsRef<str>,
{
    Arc::new(StringArray::from_iter(values)) as ArrayRef
}

/// Build a nullable float64 column.
pub fn float_column<I: Iterator<Item = Option<f64>>>(values: I) -> ArrayRef {
    Arc::new(Float64Array::from_iter(values)) as ArrayRef
}

/// Zstd compression with schema key-value metadata copied to the file
/// metadata, so every Parquet file this crate writes carries identical
/// `aiperf.*` metadata and codec.
///
/// Zstd at its default level is the shared default, and every reader in the
/// workspace enables the `zstd` parquet feature. In parquet 58.x
/// `ZstdLevel::default()` is level 1 (parquet-58.4.0 `src/compression.rs`), not
/// a high ratio-oriented level. Python consumers (`aiperf plot`) read through
/// `pyarrow`, which decodes Zstd natively. The size ratio against Snappy on
/// AIPerf's record and server-metrics rows is **unmeasured**; do not size
/// storage from an assumed multiple.
///
/// The entries are sorted by key before they reach the writer. `Schema`
/// metadata is a `HashMap`, whose iteration order depends on a per-instance
/// random seed, so copying it in iteration order wrote the same key/value pairs
/// in a different order on every export and made two identical exports differ in
/// their footer bytes. Sorting restores byte reproducibility without changing
/// the logical schema. (The embedded `ARROW:schema` blob that `ArrowWriter`
/// appends is already key-sorted by `arrow-ipc`.)
pub(crate) fn writer_properties(schema: &Arc<Schema>) -> WriterProperties {
    let mut kv: Vec<KeyValue> = schema
        .metadata()
        .iter()
        .map(|(key, value)| KeyValue::new(key.clone(), value.clone()))
        .collect();
    kv.sort_unstable_by(|left, right| left.key.cmp(&right.key));
    WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_key_value_metadata(Some(kv))
        .build()
}

#[cfg(test)]
thread_local! {
    static FAIL_PARQUET_AFTER_BATCH_WRITE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn set_parquet_failure_after_batch_for_test(enabled: bool) {
    FAIL_PARQUET_AFTER_BATCH_WRITE.with(|flag| flag.set(enabled));
}

#[cfg(test)]
pub(crate) fn inject_parquet_failure_after_batch_for_test(
    writer: &mut ArrowWriter<File>,
    subject: &str,
) -> Result<()> {
    if FAIL_PARQUET_AFTER_BATCH_WRITE.with(std::cell::Cell::get) {
        writer
            .flush()
            .with_context(|| format!("flushing {subject} before injected failure"))?;
        anyhow::bail!("injected {subject} failure after batch write");
    }
    Ok(())
}

/// Write one `RecordBatch` to a Parquet file at `path` under the shared Zstd +
/// metadata writer properties, creating the parent directory (idempotent).
///
/// `subject` labels the `with_context` diagnostics — e.g. `"parquet export"` for
/// the aggregated sink, `"per-record parquet"` for the sidecar — so each sink's
/// error context stays specific while the one-shot writer sequence lives once.
pub fn write_parquet_table(
    path: &Path,
    schema: Arc<Schema>,
    batch: &RecordBatch,
    subject: &str,
) -> Result<()> {
    let file = crate::records::writers::create_staged_record_file(
        path,
        &format!("{subject} directory"),
        subject,
    )?;
    let mut publication = file
        .try_clone()
        .with_context(|| format!("cloning staged {subject} {}", path.display()))?;
    let props = writer_properties(&schema);
    let mut writer = ArrowWriter::try_new(file, schema, Some(props))
        .with_context(|| format!("constructing {subject} arrow writer"))?;
    writer
        .write(batch)
        .with_context(|| format!("writing {subject} batch"))?;
    #[cfg(test)]
    inject_parquet_failure_after_batch_for_test(&mut writer, subject)?;
    writer
        .close()
        .with_context(|| format!("finalizing {subject} file"))?;
    crate::records::writers::publish_staged_record_file(path, subject, &mut publication)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::file::reader::{FileReader, SerializedFileReader};

    fn sample() -> (Arc<Schema>, RecordBatch) {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from_iter_values(0..64)) as ArrayRef],
        )
        .expect("sample batch");
        (schema, batch)
    }

    /// Every file this module writes is Zstd-compressed, and the rows decode
    /// back identically. A codec change that no reader can decode, or that
    /// alters the values, fails here before it reaches an artifact.
    #[test]
    fn writes_zstd_and_round_trips_identically() {
        let (schema, batch) = sample();
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("sample.parquet");
        write_parquet_table(&path, schema, &batch, "test").expect("write");

        let reader =
            SerializedFileReader::new(File::open(&path).expect("open")).expect("serialized reader");
        let row_group = reader.metadata().row_group(0);
        assert!(row_group.num_columns() > 0, "written file has no columns");
        for index in 0..row_group.num_columns() {
            assert_eq!(
                row_group.column(index).compression(),
                Compression::ZSTD(ZstdLevel::default()),
                "column {index} must be Zstd-compressed"
            );
        }

        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).expect("open"))
            .expect("arrow reader builder");
        let mut read = builder.build().expect("arrow reader");
        let round_tripped = read.next().expect("one batch").expect("decoded batch");
        assert!(read.next().is_none(), "sample fits in one batch");
        assert_eq!(round_tripped.schema(), batch.schema());
        let original = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("int64 column");
        let decoded = round_tripped
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("int64 column");
        assert_eq!(original.values(), decoded.values());
    }

    #[test]
    fn failed_shared_parquet_write_never_publishes_a_partial_generation() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_parquet_failure_after_batch_for_test(false);
            }
        }

        let (schema, batch) = sample();
        let previous = b"previous complete parquet generation".as_slice();
        let mut observed = Vec::new();
        let mut expected = Vec::new();
        for prior in [None, Some(previous)] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("sample.parquet");
            if let Some(bytes) = prior {
                std::fs::write(&path, bytes).unwrap();
            }
            set_parquet_failure_after_batch_for_test(true);
            let _reset = Reset;
            let result = write_parquet_table(&path, schema.clone(), &batch, "test");
            let actual = std::fs::read(&path).ok();
            let mut entries: Vec<_> = std::fs::read_dir(directory.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            entries.sort();
            observed.push((prior.is_some(), result.is_err(), actual, entries));
            expected.push((
                prior.is_some(),
                true,
                prior.map(|bytes| bytes.to_vec()),
                prior
                    .map(|_| vec![std::ffi::OsString::from("sample.parquet")])
                    .unwrap_or_default(),
            ));
        }
        assert_eq!(observed, expected);
    }

    #[cfg(unix)]
    #[test]
    fn shared_parquet_write_rejects_final_symlink_without_touching_target() {
        use std::os::unix::fs::symlink;

        let (schema, batch) = sample();
        let directory = tempfile::tempdir().unwrap();
        let outside = directory.path().join("outside");
        let path = directory.path().join("sample.parquet");
        std::fs::write(&outside, b"outside must survive").unwrap();
        symlink(&outside, &path).unwrap();

        let result = write_parquet_table(&path, schema, &batch, "test");
        assert!(result.is_err(), "a final symlink must fail closed");
        assert_eq!(std::fs::read(&outside).unwrap(), b"outside must survive");
        assert!(
            std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        let mut entries: Vec<_> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        entries.sort();
        assert_eq!(
            entries,
            [
                std::ffi::OsString::from("outside"),
                std::ffi::OsString::from("sample.parquet")
            ]
        );
    }
}
