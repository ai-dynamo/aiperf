// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local Parquet dataset input: one file, or a directory of shards.
//!
//! The pinned oracle reads local Parquet through
//! its shared record-file iteration helper, which every file-backed
//! loader shares. A Parquet row becomes the same record the JSONL path
//! produces from one line, with three Parquet-specific rules carried over
//! verbatim:
//!
//! - a directory whose data files are all `.parquet` is read as a shard set,
//!   Hugging Face `<split>-NNNNN-of-NNNNN.parquet` names grouped by split and
//!   `train` selected when several splits are present;
//! - Hadoop bookkeeping names (`_SUCCESS`, `.crc`, `_metadata`, `README*`,
//!   `aiperf.json`) beside the shards are not data;
//! - a column whose type has no JSON equivalent, or a value that is `NaN` or
//!   infinite, is refused rather than silently reshaped, and a `null`-valued key
//!   is dropped at every depth so a record keeps the shape its JSONL twin had.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use super::RawRow;
use super::RowOrigin;
use crate::dataset::error::{DatasetError, Result};

/// Suffix identifying a Parquet data file.
pub const PARQUET_SUFFIX: &str = ".parquet";

/// Split read from a directory that holds several Hugging Face shard splits.
pub const DEFAULT_SPLIT: &str = "train";

/// Whether `name` is documentation or Hadoop/Spark bookkeeping, not data.
///
/// Names starting with `_` or `.` follow the Hadoop convention Spark and Hive
/// writers rely on: `_SUCCESS`, `_committed_*`, `_metadata` and `.crc`
/// checksums sit beside the `part-*.parquet` data files.
fn is_ignored_name(name: &str) -> bool {
    let lowered = name.to_ascii_lowercase();
    name.starts_with('.')
        || name.starts_with('_')
        || lowered.starts_with("readme")
        || lowered == "aiperf.json"
        || lowered.ends_with(".aiperf.json")
}

/// The data-file names of one directory, excluding ignored bookkeeping names.
///
/// Symlinks are followed, matching the oracle's `Path.is_file()`.
fn data_names(directory: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        if !entry.path().is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if !is_ignored_name(&name) {
            names.push(name);
        }
    }
    Ok(names)
}

/// Group Parquet file names by their Hugging Face split, `""` when unnamed.
fn split_groups(names: &[String]) -> Vec<(String, Vec<String>)> {
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    let mut parquet: Vec<&String> = names
        .iter()
        .filter(|name| name.to_ascii_lowercase().ends_with(PARQUET_SUFFIX))
        .collect();
    parquet.sort();
    for name in parquet {
        let split = hf_shard_split(name).unwrap_or_default();
        match groups.iter_mut().find(|(key, _)| *key == split) {
            Some((_, files)) => files.push(name.clone()),
            None => groups.push((split, vec![name.clone()])),
        }
    }
    groups
}

/// The split named by a Hugging Face shard file name, when it follows
/// `<split>-NNNNN-of-NNNNN.parquet` (case-insensitive).
fn hf_shard_split(name: &str) -> Option<String> {
    let stem = name
        .get(..name.len().checked_sub(PARQUET_SUFFIX.len())?)
        .filter(|_| name.to_ascii_lowercase().ends_with(PARQUET_SUFFIX))?;
    let mut parts = stem.rsplitn(3, '-');
    let total = parts.next()?;
    let of = parts.next()?;
    let rest = parts.next()?;
    let (split, index) = rest.rsplit_once('-')?;
    let five_digits =
        |text: &str| text.len() == 5 && text.bytes().all(|byte| byte.is_ascii_digit());
    if split.is_empty()
        || !of.eq_ignore_ascii_case("of")
        || !five_digits(index)
        || !five_digits(total)
    {
        return None;
    }
    Some(split.to_owned())
}

/// The Parquet file names to read from one directory, in read order.
///
/// Names following Hugging Face's `<split>-NNNNN-of-NNNNN.parquet` are grouped
/// by split; with more than one split, [`DEFAULT_SPLIT`] is read. Shard
/// numbers are zero-padded, so sorted order is publication order.
fn select_parquet_shards(names: &[String], folder: Option<&Path>) -> Result<Vec<String>> {
    let groups = split_groups(names);
    if groups.len() <= 1 {
        return Ok(groups
            .into_iter()
            .next()
            .map(|(_, files)| files)
            .unwrap_or_default());
    }
    if let Some((_, files)) = groups.iter().find(|(split, _)| split == DEFAULT_SPLIT) {
        return Ok(files.clone());
    }
    let mut named: Vec<&str> = groups
        .iter()
        .map(|(split, _)| {
            if split.is_empty() {
                "(unnamed)"
            } else {
                split.as_str()
            }
        })
        .collect();
    named.sort_unstable();
    let where_ = match folder {
        Some(folder) => format!(" in {}", folder.display()),
        None => String::new(),
    };
    Err(DatasetError::Validation(format!(
        "the parquet files{where_} hold the splits {} and none is named \
         '{DEFAULT_SPLIT}'; point at one split's files",
        named.join(", ")
    )))
}

/// Whether `path` is Parquet input: a `.parquet` file, or a directory whose
/// non-bookkeeping data files are all `.parquet`.
///
/// Enumeration failures are returned rather than folded into `false`: an
/// unreadable directory is not evidence that the input is JSONL, and the
/// ingestion boundary must report it instead of falling through to a text read.
pub fn is_parquet_input(path: &Path) -> Result<bool> {
    if path.is_file() {
        return Ok(path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("parquet")));
    }
    if !path.is_dir() {
        return Ok(false);
    }
    let names = data_names(path)?;
    Ok(!names.is_empty()
        && names
            .iter()
            .all(|name| name.to_ascii_lowercase().ends_with(PARQUET_SUFFIX)))
}

/// The Parquet files to read for an [`is_parquet_input`] path, in read order.
pub fn parquet_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let names = data_names(path)?;
    Ok(select_parquet_shards(&names, Some(path))?
        .into_iter()
        .map(|name| path.join(name))
        .collect())
}

/// Reject a dataset format whose loader cannot take this Parquet input.
///
/// Call it only for Parquet input; every caller guards with
/// [`is_parquet_input`]. `is_directory` is true for a folder of shards, which
/// some Parquet-reading loaders cannot open.
pub fn require_parquet_reader(
    dataset_type: &str,
    reads_parquet: bool,
    reads_parquet_directories: bool,
    is_directory: bool,
) -> Result<()> {
    if !reads_parquet {
        return Err(DatasetError::Validation(format!(
            "Dataset format '{dataset_type}' does not read parquet files; \
             convert the data to JSONL or choose a format that reads parquet"
        )));
    }
    if is_directory && !reads_parquet_directories {
        return Err(DatasetError::Validation(format!(
            "Dataset format '{dataset_type}' reads a single parquet or Arrow file, \
             not a directory of shards"
        )));
    }
    Ok(())
}

/// Read at most `max_rows` records from local Parquet input.
///
/// `SerializedFileReader` seeks, so only the row groups the iterator touches
/// are read; a multi-GB shard is never fully buffered.
pub fn read_parquet_rows(path: &Path, max_rows: Option<usize>) -> Result<Vec<RawRow>> {
    let files = parquet_files(path)?;
    // A row cap carries a running budget from one shard to the next, so the
    // shards are inherently sequential. The whole-load path passes `None` and
    // reads every shard, which is the case that fans out.
    if max_rows.is_none() && files.len() > 1 {
        return read_uncapped_parquet_rows(&files);
    }
    let mut rows = Vec::new();
    let mut remaining = max_rows.unwrap_or(usize::MAX);
    for file in files {
        if remaining == 0 {
            break;
        }
        let mut file_rows = read_parquet_file(&file, remaining, None)?;
        remaining -= file_rows.len();
        rows.append(&mut file_rows);
    }
    Ok(rows)
}

/// Read every shard of a shard set with no row cap, one worker per shard.
///
/// The shards are independent, so their open, metadata read, and decode run
/// concurrently. Results are collected in shard order and then flattened in
/// that order, so the row sequence and every `RowOrigin::ParquetRow` index
/// are exactly the serial read's. At most one shard is open per rayon worker,
/// which bounds concurrent descriptors to the pool width.
fn read_uncapped_parquet_rows(files: &[PathBuf]) -> Result<Vec<RawRow>> {
    use rayon::prelude::*;

    // Indexed `Vec<Result<_>>`, deliberately not `Result<Vec<_>>`: the serial
    // site publishes the first shard error in read order.
    let per_file: Vec<Result<Vec<RawRow>>> = files
        .par_iter()
        .map(|file| read_parquet_file(file, usize::MAX, None))
        .collect();
    let mut rows = Vec::new();
    for file_rows in per_file {
        let mut file_rows = file_rows?;
        rows.append(&mut file_rows);
    }
    Ok(rows)
}

/// The first record of local Parquet input, or `None` when it holds none.
///
/// One row is decoded per shard, never a default batch, so probing a large
/// shard stays cheap; an empty shard falls through to the next one, matching
/// the oracle's `first_record`.
pub fn first_parquet_value(path: &Path) -> Result<Option<Value>> {
    first_parquet_value_with(path, None)
}

/// The first record of local Parquet input, restricted to `columns`.
///
/// `columns` names root-level Parquet columns. A column the file does not have
/// is omitted rather than refused, so a consumer can ask for the columns it
/// reads without first inspecting the schema. An empty `columns` yields an
/// empty record; use [`first_parquet_value`] for the full row.
///
/// This is the probe-shaped read: a consumer that only inspects a few columns
/// (the fixed-schedule timing probe reads `timestamp`/`delay`/`turns`) never
/// builds a column reader for the others, so an unprojected column's dictionary
/// page is never decompressed. The record path decodes one row group's worth of
/// triplets per column on the first `next()`, so a wide column is paid in full
/// once per read that leaves it unprojected.
///
/// This does not widen what the reader accepts: [`check_schema`] still runs on
/// the whole schema, so a file with a column AIPerf records cannot hold is
/// refused whether or not that column is projected.
pub fn first_parquet_value_projected(path: &Path, columns: &[&str]) -> Result<Option<Value>> {
    first_parquet_value_with(path, Some(columns))
}

fn first_parquet_value_with(path: &Path, columns: Option<&[&str]>) -> Result<Option<Value>> {
    for file in parquet_files(path)? {
        if let Some(row) = read_parquet_file(&file, 1, columns)?.into_iter().next() {
            return Ok(Some(row.value));
        }
    }
    Ok(None)
}

/// The first record of one already-open local Parquet file.
///
/// Callers that must preserve their own no-follow open — a plan-time probe, for
/// example — pass the descriptor they opened instead of letting this module
/// reopen the path.
pub fn first_parquet_value_from_file(path: &Path, file: std::fs::File) -> Result<Option<Value>> {
    first_parquet_value_from_file_with(path, file, None)
}

/// [`first_parquet_value_from_file`] restricted to `columns`.
pub fn first_parquet_value_from_file_projected(
    path: &Path,
    file: std::fs::File,
    columns: &[&str],
) -> Result<Option<Value>> {
    first_parquet_value_from_file_with(path, file, Some(columns))
}

fn first_parquet_value_from_file_with(
    path: &Path,
    file: std::fs::File,
    columns: Option<&[&str]>,
) -> Result<Option<Value>> {
    Ok(read_parquet_file_from(path, file, 1, columns)?
        .into_iter()
        .next()
        .map(|row| row.value))
}

fn read_parquet_file(
    path: &Path,
    max_rows: usize,
    columns: Option<&[&str]>,
) -> Result<Vec<RawRow>> {
    read_parquet_file_from(path, std::fs::File::open(path)?, max_rows, columns)
}

/// Rows to reserve for one file's result vector.
///
/// Both inputs are writer-controlled. `declared` is the footer's `num_rows`, a
/// bare `i64` that a corrupt footer can set to any positive value; `row_groups`
/// is the sum of the row groups the metadata actually lists, which is bounded by
/// the metadata's own size. Reserving `declared` alone panics with a capacity
/// overflow before a single row is decoded, where growing from empty would have
/// reported the file normally, so the reservation takes the smaller of the two
/// and never exceeds the row cap. On a valid file the two agree and the single
/// allocation is kept.
fn pre_size_rows(declared: usize, row_groups: usize, max_rows: usize) -> usize {
    declared.min(row_groups).min(max_rows)
}

fn read_parquet_file_from(
    path: &Path,
    file: std::fs::File,
    max_rows: usize,
    columns: Option<&[&str]>,
) -> Result<Vec<RawRow>> {
    use parquet::file::reader::{FileReader, SerializedFileReader};

    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let reader = SerializedFileReader::new(file)
        .map_err(|error| parquet_error(&name, "is not a readable parquet file", &error))?;
    let root_schema = reader
        .metadata()
        .file_metadata()
        .schema_descr()
        .root_schema();
    check_schema(root_schema, &name)?;
    // The footer already states how many rows this file holds, so the result
    // vector can be sized once instead of growing through `log2(n)` reallocations
    // that each memcpy every `RawRow` pushed so far.
    //
    // Both counts are writer-controlled, so neither is trusted on its own. A
    // footer that cannot be read as a row count pre-sizes nothing rather than
    // reserving `usize::MAX`; and a footer that reads as a huge positive count
    // is bounded by the row groups the metadata actually lists, because summing
    // them is bounded by the metadata's own size while `num_rows` is a bare
    // `i64`. Without that bound a corrupt footer panics with a capacity
    // overflow before a single row is decoded, where growing from empty would
    // have reported the file normally. On a valid file the two counts agree, so
    // the single allocation is kept for the common case.
    let declared_rows = usize::try_from(reader.metadata().file_metadata().num_rows()).unwrap_or(0);
    let row_group_rows = reader
        .metadata()
        .row_groups()
        .iter()
        .map(|group| usize::try_from(group.num_rows()).unwrap_or(0))
        .fold(0usize, usize::saturating_add);
    let expected_rows = pre_size_rows(declared_rows, row_group_rows, max_rows);
    // A projected read builds a column reader only for the projected fields, so
    // an unprojected column's pages (its dictionary page included) are never
    // touched. `None` keeps the full-row read every load path uses.
    let projection = columns
        .map(|columns| projected_schema(root_schema, columns))
        .transpose()?;
    let iter = reader
        .get_row_iter(projection)
        .map_err(|error| parquet_error(&name, "is not a readable parquet file", &error))?;
    // One shared handle for the whole file: each row clones the `Arc`, so the
    // path is allocated once per load rather than once per row.
    let shared_path: Arc<Path> = Arc::from(path);
    let mut rows = Vec::with_capacity(expected_rows);
    // Row conversion stays on the calling thread. A measured attempt to fan it
    // out over the rayon pool regressed the single-shard load even at four
    // workers: the conversion is allocation-bound, so spreading it across
    // threads raised allocator and page-fault pressure instead of dividing the
    // work. Shard-level parallelism (see `read_uncapped_parquet_rows`) is where
    // the measured win is.
    for (index, row) in iter.enumerate() {
        if index >= max_rows {
            break;
        }
        let row =
            row.map_err(|error| parquet_error(&name, "is not a readable parquet file", &error))?;
        let value = row_value(row, &name)?;
        rows.push(RawRow {
            source_scope: None,
            // Parquet has no authored per-row JSON text, so `wire` here was
            // never a view of the source — it was `serde_json::to_vec(&value)`,
            // a second serialization of the whole payload per row. Every format
            // that reads a Parquet source through `streamed_jsonl_rows`
            // (`single_turn`, `multi_turn`, `bailian_trace`) composes from
            // `value` and `origin` only, and the consumers that do want bytes
            // (`dag_source`, `raws_from_rows`, `acquire_hf_rows`) already fall
            // back to re-serializing `value` when `wire` is absent. This is
            // `WireRetention::Release`: `None` means "not retained", not "the
            // row had no authored bytes".
            wire: None,
            value,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::ParquetRow {
                path: std::sync::Arc::clone(&shared_path),
                row: index,
            },
        });
    }
    Ok(rows)
}

fn parquet_error(name: &str, what: &str, error: &parquet::errors::ParquetError) -> DatasetError {
    DatasetError::Validation(format!("{name} {what}: {error}"))
}

/// The file's root schema reduced to the named root-level columns.
///
/// The record reader accepts a projected schema and builds a column reader for
/// exactly the fields it lists, so a name the file does not carry is dropped
/// instead of refused. The root keeps the file's own name and (absent)
/// repetition so the projection stays a subset the reader accepts.
fn projected_schema(
    root: &parquet::schema::types::Type,
    columns: &[&str],
) -> Result<parquet::schema::types::Type> {
    use parquet::schema::types::Type;

    let fields = root
        .get_fields()
        .iter()
        .filter(|field| columns.contains(&field.name()))
        .cloned()
        .collect();
    Type::group_type_builder(root.name())
        .with_fields(fields)
        .build()
        .map_err(|error| {
            DatasetError::Validation(format!(
                "cannot project parquet columns {columns:?}: {error}"
            ))
        })
}

/// Refuse a column whose Parquet type has no JSON equivalent.
///
/// The oracle accepts integers, floats, booleans, strings, nulls, and lists or
/// structs of those; binary, decimal, date/time/timestamp and map columns are
/// refused rather than converted into a shape the JSONL twin never had.
///
/// The oracle works on Arrow types, so a writer that emits a *logical* type with
/// no converted equivalent must be refused too: pandas' default
/// `datetime64[ns]` is `TIMESTAMP(NANOS)` with `ConvertedType::NONE` and a
/// physical `INT64`, which the record API would otherwise decode as a bare
/// integer. The logical type is therefore consulted first.
fn check_schema(schema: &parquet::schema::types::Type, name: &str) -> Result<()> {
    use parquet::basic::{ConvertedType, LogicalType, Type as PhysicalType};
    use parquet::schema::types::Type;

    fn physical_supported(physical: &PhysicalType, converted: ConvertedType) -> bool {
        match converted {
            ConvertedType::DECIMAL
            | ConvertedType::DATE
            | ConvertedType::TIME_MILLIS
            | ConvertedType::TIME_MICROS
            | ConvertedType::TIMESTAMP_MILLIS
            | ConvertedType::TIMESTAMP_MICROS
            | ConvertedType::INTERVAL
            | ConvertedType::BSON => false,
            ConvertedType::UTF8 | ConvertedType::ENUM | ConvertedType::JSON => true,
            _ => matches!(
                physical,
                PhysicalType::BOOLEAN
                    | PhysicalType::INT32
                    | PhysicalType::INT64
                    | PhysicalType::FLOAT
                    | PhysicalType::DOUBLE
            ),
        }
    }

    fn supported(ty: &Type) -> bool {
        match ty {
            Type::GroupType { basic_info, fields } => match basic_info.converted_type() {
                ConvertedType::MAP | ConvertedType::MAP_KEY_VALUE => false,
                ConvertedType::LIST => fields.len() == 1 && supported(&fields[0]),
                _ => fields.iter().all(|field| supported(field)),
            },
            Type::PrimitiveType {
                basic_info,
                physical_type,
                ..
            } => match basic_info.logical_type_ref() {
                // Arrow's `is_floating` covers halffloat, and `is_string`
                // covers json/enum; `is_integer` covers every width.
                Some(LogicalType::String)
                | Some(LogicalType::Enum)
                | Some(LogicalType::Json)
                | Some(LogicalType::Float16)
                | Some(LogicalType::Integer { .. }) => true,
                // Decimal, date, time, timestamp, map, list, BSON, UUID,
                // variant and the geospatial annotations all map to Arrow types
                // the oracle refuses.
                Some(LogicalType::Unknown) | None => {
                    physical_supported(physical_type, basic_info.converted_type())
                }
                Some(_) => false,
            },
        }
    }

    /// Render the offending type the way the oracle's message names it.
    fn describe(ty: &Type) -> String {
        match ty {
            Type::GroupType { basic_info, .. } => match basic_info.converted_type() {
                ConvertedType::MAP | ConvertedType::MAP_KEY_VALUE => "map".to_owned(),
                ConvertedType::LIST => "list".to_owned(),
                _ => "group".to_owned(),
            },
            Type::PrimitiveType {
                basic_info,
                physical_type,
                ..
            } => match basic_info.logical_type_ref() {
                Some(logical) => format!("{physical_type:?} ({logical:?})"),
                None => match basic_info.converted_type() {
                    ConvertedType::NONE => format!("{physical_type:?}"),
                    converted => format!("{physical_type:?} ({converted:?})"),
                },
            },
        }
    }

    fn first_unsupported(ty: &Type) -> Option<(&str, String)> {
        // The oracle iterates the top-level fields and names the first one
        // whose (recursive) type it cannot represent, so the reported column is
        // the outermost field, not the offending leaf.
        match ty {
            Type::GroupType { fields, .. } => fields
                .iter()
                .find(|field| !supported(field))
                .map(|field| (field.get_basic_info().name(), describe(field))),
            _ => None,
        }
    }

    if let Some((column, ty)) = first_unsupported(schema) {
        return Err(DatasetError::Validation(format!(
            "parquet column '{column}' in {name} has type {ty}, which AIPerf records \
             cannot hold"
        )));
    }
    Ok(())
}

/// Convert one decoded row, refusing non-finite floats and dropping null keys at every depth.
///
/// The record API hands back an owned `Row`: its column names and every string
/// payload are already allocated. Converting by reference (`Row::to_json_value`)
/// re-allocates each column name and re-copies each payload, so a text-heavy
/// corpus pays for the whole corpus a second time before composition reads a
/// byte of it. This consumes the row and moves those allocations into the
/// `Value` instead.
///
/// The finiteness check runs inside the conversion rather than as a pre-pass, so
/// the consuming scalar and group path visits every field once. Lists and maps
/// are the exception: they expose only borrowed accessors, so they take
/// `check_finite` plus the dependency's own recursive conversion. Both walks use
/// column order, so the reported first offending column is unchanged, and a
/// non-finite value nested in a group is still reported under the outermost
/// column name, which is the name the oracle reports.
fn row_value(row: parquet::record::Row, name: &str) -> Result<Value> {
    use parquet::record::Field;
    use serde_json::Map;

    fn non_finite(column: &str, name: &str) -> DatasetError {
        DatasetError::Validation(format!(
            "parquet column '{column}' in {name} holds NaN or infinity, which \
             AIPerf records cannot hold"
        ))
    }

    /// Refuse a non-finite float anywhere under `field`.
    ///
    /// A top-level group is walked by [`into_value`] itself, so checking it here
    /// would be the second pass this function exists to avoid. This is reached
    /// only for a value with no consuming accessor (a list or map) and for a
    /// group nested inside one, which keeps the record API's conversion.
    fn check_finite(field: &Field, column: &str, name: &str) -> Result<()> {
        match field {
            Field::Float16(value) if !value.is_finite() => Err(non_finite(column, name)),
            Field::Float(value) if !value.is_finite() => Err(non_finite(column, name)),
            Field::Double(value) if !value.is_finite() => Err(non_finite(column, name)),
            Field::Group(row) => row
                .get_column_iter()
                .try_for_each(|(_, field)| check_finite(field, column, name)),
            Field::ListInternal(list) => list
                .elements()
                .iter()
                .try_for_each(|field| check_finite(field, column, name)),
            Field::MapInternal(map) => map.entries().iter().try_for_each(|(key, value)| {
                check_finite(key, column, name)?;
                check_finite(value, column, name)
            }),
            _ => Ok(()),
        }
    }

    fn number(value: f64, column: &str, name: &str) -> Result<Value> {
        serde_json::Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| non_finite(column, name))
    }

    /// Move one decoded field into a JSON value.
    ///
    /// `Str` is the payload case that matters: moving its `String` avoids a
    /// full copy of every authored text. The remaining variants either hold a
    /// `Copy` scalar or are refused by [`check_schema`] before a row is ever
    /// decoded (decimal, date/time/timestamp, binary, map), so they keep the
    /// record API's own converter — a future widening of the schema gate then
    /// cannot silently reshape them here.
    ///
    /// `column` is the outermost column name, so an error raised inside a group
    /// names the column the oracle names.
    fn into_value(field: Field, column: &str, name: &str) -> Result<Value> {
        Ok(match field {
            Field::Null => Value::Null,
            Field::Bool(value) => Value::Bool(value),
            Field::Byte(value) => Value::Number(value.into()),
            Field::Short(value) => Value::Number(value.into()),
            Field::Int(value) => Value::Number(value.into()),
            Field::Long(value) => Value::Number(value.into()),
            Field::UByte(value) => Value::Number(value.into()),
            Field::UShort(value) => Value::Number(value.into()),
            Field::UInt(value) => Value::Number(value.into()),
            Field::ULong(value) => Value::Number(value.into()),
            Field::Float16(value) => number(f64::from(value), column, name)?,
            Field::Float(value) => number(f64::from(value), column, name)?,
            Field::Double(value) => number(value, column, name)?,
            Field::Str(text) => Value::String(text),
            // A group keeps the nulls its row had; [`drop_null_keys`] removes
            // them at every depth after the row is built, matching the oracle.
            Field::Group(row) => {
                let fields = row.into_columns();
                let mut object = Map::with_capacity(fields.len());
                for (key, field) in fields {
                    object.insert(key, into_value(field, column, name)?);
                }
                Value::Object(object)
            }
            // A list or map exposes only borrowed accessors, so it keeps the
            // record API's conversion after the same finiteness refusal.
            other => {
                check_finite(&other, column, name)?;
                other.to_json_value()
            }
        })
    }

    // `push_to_hub` turns a key a row never had into null, at the top level and
    // inside nested structs (a list of turns or messages); dropping null-valued
    // keys at every depth restores the record shape the JSONL file had, which is
    // what the oracle's `_drop_null_keys` does. Insert first and drop after, so a
    // later same-named null column still overwrites an earlier value before the
    // null is removed — the borrowed conversion's last-wins-then-drop order, not
    // "skip nulls before insertion".
    let fields = row.into_columns();
    let mut object = Map::with_capacity(fields.len());
    for (column, field) in fields {
        let value = into_value(field, &column, name)?;
        object.insert(column, value);
    }
    let mut value = Value::Object(object);
    drop_null_keys(&mut value);
    Ok(value)
}

/// Drop null-valued object keys at every depth, matching the oracle's
/// `_drop_null_keys` in its shared record-file loader.
///
/// A parquet struct holds the union of the keys its rows had, at the top level
/// and inside nested structs and lists, so `push_to_hub` writes a key a record
/// never had as null. The oracle drops those keys at every depth; a
/// top-level-only drop would leave a nested `{"content": null}` the JSONL twin
/// never had, and that null reaches the request body. A null list *element* is
/// kept, as the oracle keeps it.
fn drop_null_keys(value: &mut Value) {
    match value {
        Value::Object(object) => object.retain(|_, value| {
            drop_null_keys(value);
            !value.is_null()
        }),
        Value::Array(items) => items.iter_mut().for_each(drop_null_keys),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::record::{Field, Row};
    use serde_json::json;

    fn row(fields: Vec<(&str, Field)>) -> Row {
        Row::new(
            fields
                .into_iter()
                .map(|(name, field)| (name.to_owned(), field))
                .collect(),
        )
    }

    /// The consuming conversion emits what the borrowed one did apart from the
    /// null-valued keys it drops at every depth (the oracle's
    /// `_drop_null_keys`), so `expected` is the borrowed conversion with the
    /// same drop applied at both levels before comparing.
    #[test]
    fn row_value_matches_the_borrowed_conversion_with_nulls_dropped() {
        let decoded = row(vec![
            ("text", Field::Str("hello".to_owned())),
            ("tokens", Field::Int(3)),
            ("absent", Field::Null),
            (
                "meta",
                Field::Group(row(vec![("kept", Field::Long(7)), ("absent", Field::Null)])),
            ),
        ]);
        let mut expected = decoded.to_json_value();
        expected
            .as_object_mut()
            .expect("a row converts to an object")
            .retain(|_, value| !value.is_null());
        // The nested group loses its null key too, matching the oracle.
        expected["meta"]
            .as_object_mut()
            .expect("a group converts to an object")
            .retain(|_, value| !value.is_null());
        assert_eq!(row_value(decoded, "fixture").unwrap(), expected);
        assert_eq!(expected["meta"], json!({"kept": 7}));
    }

    /// The oracle drops null-valued keys at every depth (`_drop_null_keys`
    /// in its shared record-file loader): a parquet struct holds the union of
    /// the keys its rows had, so `push_to_hub` writes a key a record never had
    /// as null inside a nested struct too. A top-level-only drop leaves an
    /// explicit `null` the JSONL twin never had, and that null reaches the
    /// request body (`single_turn`'s `extra` is merged verbatim).
    #[test]
    fn null_keys_are_dropped_inside_nested_structs() {
        let decoded = row(vec![
            ("text", Field::Str("hello".to_owned())),
            (
                "extra",
                Field::Group(row(vec![("kept", Field::Long(7)), ("absent", Field::Null)])),
            ),
        ]);
        let value = row_value(decoded, "fixture").unwrap();
        assert_eq!(value["extra"], json!({"kept": 7}), "{value}");
    }

    /// The recursion reaches object keys inside a list, and keeps a null list
    /// *element*: the oracle's `_drop_null_keys` rebuilds dicts inside lists but
    /// leaves list items as they are.
    #[test]
    fn drop_null_keys_recurses_through_lists_and_keeps_null_elements() {
        let mut value = json!({
            "messages": [{"role": "user", "content": null}],
            "tags": ["a", null],
            "nested": {"outer": {"inner": null, "kept": 1}},
        });
        drop_null_keys(&mut value);
        assert_eq!(
            value,
            json!({
                "messages": [{"role": "user"}],
                "tags": ["a", null],
                "nested": {"outer": {"kept": 1}},
            })
        );
    }

    /// A later same-named null column overwrites an earlier value before the
    /// top-level null drop, matching the borrowed conversion's
    /// last-wins-then-drop order rather than "skip nulls before insertion".
    #[test]
    fn a_trailing_null_duplicate_column_drops_the_key() {
        let decoded = row(vec![
            ("a", Field::Str("first".to_owned())),
            ("a", Field::Null),
        ]);
        let mut expected = decoded.to_json_value();
        expected
            .as_object_mut()
            .expect("a row converts to an object")
            .retain(|_, value| !value.is_null());
        assert_eq!(expected, json!({}));
        assert_eq!(row_value(decoded, "fixture").unwrap(), expected);
    }

    /// A corrupt footer cannot make the result vector reserve an impossible
    /// capacity, and a valid file still gets its single allocation.
    #[test]
    fn pre_size_is_bounded_by_the_row_groups_the_metadata_lists() {
        // Valid file: footer and row groups agree, so the reservation is exact.
        assert_eq!(pre_size_rows(1_000, 1_000, usize::MAX), 1_000);
        // A footer claiming a huge positive count is bounded by what the row
        // groups prove. This is the case the i64->usize fallback cannot catch,
        // because `i64::MAX` converts to `usize` successfully.
        assert_eq!(pre_size_rows(i64::MAX as usize, 1_000, usize::MAX), 1_000);
        // Both corrupt: nothing is reserved, and the read grows normally.
        assert_eq!(pre_size_rows(i64::MAX as usize, 0, usize::MAX), 0);
        // A footer that cannot be read as a count pre-sizes nothing.
        assert_eq!(pre_size_rows(0, 1_000, usize::MAX), 0);
        // The row cap still wins when it is the smallest.
        assert_eq!(pre_size_rows(1_000, 1_000, 10), 10);
    }

    /// A non-finite float inside a group is refused under the outermost column
    /// name, which is the name the oracle reports.
    #[test]
    fn nested_non_finite_float_is_refused() {
        let decoded = row(vec![
            ("text", Field::Str("hello".to_owned())),
            (
                "meta",
                Field::Group(row(vec![("score", Field::Double(f64::NAN))])),
            ),
        ]);
        let error = row_value(decoded, "fixture").unwrap_err();
        assert!(
            matches!(&error, DatasetError::Validation(message)
                if message.contains("parquet column 'meta'") && message.contains("NaN")),
            "{error}"
        );
    }
}
