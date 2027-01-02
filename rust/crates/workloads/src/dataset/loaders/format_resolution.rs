// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resolution of omitted dataset formats before workload selection.
//!
//! A file dataset may omit its format. This module inspects the source once,
//! classifies every candidate loader, and writes the single matching format
//! back into the run. A source that is not readable yet defers detection to a
//! later process instead of failing the run.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::Value;

/// Whether omitted file formats could be inspected during source resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetFormatResolution {
    /// Every omitted format was inspected or no detection was needed.
    Complete,
    /// At least one source was unavailable for local detection.
    Deferred,
}

/// Resolve omitted file formats before selecting a workload or validating its options.
/// Explicit authoring retains its dispatch policy; inline records are inspected locally.
pub fn resolve_graph_dataset_formats(
    run: &mut aiperf_core::config::model::BenchmarkRun,
    formats: &crate::dataset::loaders::LoaderRegistry,
) -> Result<DatasetFormatResolution> {
    resolve_graph_dataset_formats_with_opener(run, formats, open_detection_file)
}

/// Resolve omitted formats for static admission, including a unique linear
/// loader match. Ambiguous and unrecognized linear inputs stay unset for the
/// existing dataset-build diagnostic. The probe is shared with graph detection
/// so admission never re-reads a source to validate registry options.
pub fn resolve_dataset_formats_for_static_admission(
    run: &mut aiperf_core::config::model::BenchmarkRun,
    formats: &crate::dataset::loaders::LoaderRegistry,
) -> Result<DatasetFormatResolution> {
    resolve_dataset_formats_with_opener(run, formats, open_detection_file, true)
}

fn resolve_graph_dataset_formats_with_opener(
    run: &mut aiperf_core::config::model::BenchmarkRun,
    formats: &crate::dataset::loaders::LoaderRegistry,
    open: impl FnMut(&Path) -> Result<fs::File>,
) -> Result<DatasetFormatResolution> {
    resolve_dataset_formats_with_opener(run, formats, open, false)
}

fn resolve_dataset_formats_with_opener(
    run: &mut aiperf_core::config::model::BenchmarkRun,
    formats: &crate::dataset::loaders::LoaderRegistry,
    mut open: impl FnMut(&Path) -> Result<fs::File>,
    stamp_unique_linear: bool,
) -> Result<DatasetFormatResolution> {
    use aiperf_core::config::model::dataset::Dataset;
    let mut resolution = DatasetFormatResolution::Complete;
    let needs_mooncake_identity = run
        .cfg
        .scenario
        .as_deref()
        .is_some_and(aiperf_core::model::report::agentx_provenance::is_agentx_scenario);
    for dataset in run.cfg.datasets.iter_mut().flatten() {
        let Dataset::File(file) = dataset else {
            continue;
        };
        if file.format.is_some() {
            continue;
        }
        let (probe, is_weka, source_label) = if let Some(path) = file.path.as_ref() {
            let path = Path::new(path);
            // Planning, archive restore and workers before source landing can
            // name a source that is not local yet. Optional detection defers.
            let Ok(metadata) = fs::metadata(path) else {
                resolution = DatasetFormatResolution::Deferred;
                continue;
            };
            let (probe, is_weka) = if metadata.is_dir() {
                let Ok(is_weka) = weka_directory_can_detect(path, &mut open) else {
                    resolution = DatasetFormatResolution::Deferred;
                    continue;
                };
                (
                    crate::dataset::loader::DatasetProbe {
                        value: None,
                        path: Some(path.to_path_buf()),
                    },
                    is_weka,
                )
            } else if metadata.is_file() {
                let Ok(file) = open(path) else {
                    resolution = DatasetFormatResolution::Deferred;
                    continue;
                };
                match probe_detection_file(path, file) {
                    Ok(result) => result,
                    Err(crate::dataset::DatasetError::Io(_)) => {
                        resolution = DatasetFormatResolution::Deferred;
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                }
            } else {
                resolution = DatasetFormatResolution::Deferred;
                continue;
            };
            (probe, is_weka, path.display().to_string())
        } else if let Some(records) = file.records.as_ref() {
            let value = inline_record_for_detection(records.get())
                .context("parsing inline records for dataset format detection")?;
            let probe = formats.probe(&crate::dataset::DatasetSource::Inline(value))?;
            let is_weka = probe
                .value
                .as_ref()
                .is_some_and(crate::graph::weka_trace::weka::schema::can_detect);
            (probe, is_weka, "inline records dataset".to_owned())
        } else {
            resolution = DatasetFormatResolution::Deferred;
            continue;
        };
        file.format = resolve_dataset_format_from_probe(
            formats,
            probe,
            is_weka,
            needs_mooncake_identity,
            stamp_unique_linear,
            &source_label,
        )?;
    }
    Ok(resolution)
}

/// Whether Config-v2 file authoring accepts an explicit loader block size.
/// Runtime sidecar metadata has a broader contract; do not use this predicate
/// to discard options from an already resolved run.
pub fn file_dataset_supports_authored_block_size(format: Option<&str>) -> bool {
    matches!(
        format,
        Some("random_pool" | "mooncake_trace" | "bailian_trace" | "baseten_trace" | "tracelab")
    )
}

/// Interpret retained sidecar metadata only after the effective loader is known.
/// Native WEKA requires a block size in each trace, never in loader options.
/// An unresolved format must not receive a speculative loader option.
pub fn loader_block_size_default(format: Option<&str>, block_size: Option<u64>) -> Option<u64> {
    match format {
        Some("weka_trace") => {
            if let Some(block_size) = block_size {
                tracing::debug!(
                    block_size,
                    "ignoring remote sidecar block_size for native WEKA; each trace declares its block size"
                );
            }
            None
        }
        Some(format) if !format.is_empty() => block_size,
        _ => {
            if let Some(block_size) = block_size {
                tracing::debug!(
                    block_size,
                    "not applying remote sidecar block_size because the effective loader is unresolved"
                );
            }
            None
        }
    }
}

/// Detect a materialized regular file using native loader rules and the bounded
/// probe over one no-follow descriptor. Untyped directories and ambiguous linear
/// formats remain unresolved rather than receiving speculative loader options.
pub fn detect_dataset_format_from_path(
    path: &Path,
    formats: &crate::dataset::loaders::LoaderRegistry,
) -> Result<Option<String>> {
    if fs::symlink_metadata(path)?.is_dir() {
        return Ok(None);
    }
    let file = aiperf_core::fsio::artifact_file::open_no_follow(path)?;
    let (mut probe, is_weka) = if path
        .extension()
        .and_then(|suffix| suffix.to_str())
        .is_some_and(|suffix| suffix.eq_ignore_ascii_case("parquet"))
    {
        let schema = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
            file.try_clone()?,
        )?
        .schema()
        .clone();
        if crate::dataset::baseten::can_load_columnar_schema(&schema) {
            // Registry detection gives a schema-only Baseten capture first
            // refusal. Defer the complete decision to that owner rather than
            // mistaking an overlapping row for a different content loader.
            return Ok(None);
        }
        let value = crate::dataset::loader::parquet::first_parquet_value_from_file(path, file)?;
        (
            crate::dataset::loader::DatasetProbe { value, path: None },
            false,
        )
    } else {
        probe_detection_file(path, file)?
    };
    // Content-based loaders inspect the held-descriptor probe. Path-based
    // detectors remain with the later owner instead of reopening here.
    probe.path = None;
    resolve_dataset_format_from_probe(
        formats,
        probe,
        is_weka,
        false,
        true,
        &path.display().to_string(),
    )
}

fn resolve_dataset_format_from_probe(
    formats: &crate::dataset::loaders::LoaderRegistry,
    probe: crate::dataset::loader::DatasetProbe,
    is_weka: bool,
    needs_mooncake_identity: bool,
    stamp_unique_linear: bool,
    source_label: &str,
) -> Result<Option<String>> {
    let mut graph_matches = Vec::new();
    // The same DAG rule the fixed-schedule timing probe and the request-cap
    // autofill apply: a first-record `type` naming another format keeps the
    // row off `dag_jsonl`. The hint branch below then routes or refuses it.
    if probe
        .value
        .as_ref()
        .is_some_and(crate::graph::input::detects_dag_jsonl_record)
    {
        graph_matches.push("dag_jsonl");
    }
    if is_weka {
        graph_matches.push("weka_trace");
    }
    if probe
        .value
        .as_ref()
        .is_some_and(crate::graph::weka_trace::tracelab::can_detect)
    {
        graph_matches.push("tracelab");
    }
    if let Some(hint) = probe
        .value
        .as_ref()
        .and_then(|value| value.get("type"))
        .and_then(Value::as_str)
    {
        if let Ok(registration) = formats.get(hint) {
            ensure!(
                registration.loader.can_load(&probe),
                "explicit type field {hint:?} is incompatible with its dataset loader; specify the dataset format explicitly (--custom-dataset-type or the Config `format:` field)"
            );
            // Preserve the accepted registry identity before workload selection:
            // an unset format plus an explicit graph selector would otherwise
            // override this loader's linear route.
            return Ok(Some(hint.to_owned()));
        }
        if ["dag_jsonl", "weka_trace", "tracelab"].contains(&hint) {
            ensure!(
                graph_matches.contains(&hint),
                "explicit type field {hint:?} is incompatible with its dataset loader; specify the dataset format explicitly (--custom-dataset-type or the Config `format:` field)"
            );
            return Ok(Some(hint.to_owned()));
        }
    }
    if graph_matches.is_empty() {
        // Ordinary linear inputs deliberately keep an omitted format by
        // default. A scenario-scoped run may need Mooncake's loader identity
        // to enforce its local-corpus lock.
        // Mooncake and raw_payload share message-shaped rows, so other
        // callers keep the generic ambiguity outcome instead of being
        // relabeled. This reuses the existing read instead of probing again.
        if needs_mooncake_identity
            && formats
                .get("mooncake_trace")
                .is_ok_and(|registration| registration.loader.can_load(&probe))
        {
            return Ok(Some("mooncake_trace".to_owned()));
        }
        if stamp_unique_linear {
            let matches: Vec<&str> = formats
                .names()
                .filter(|name| {
                    formats
                        .get(name)
                        .is_ok_and(|registration| registration.loader.can_load(&probe))
                })
                .collect();
            if let [format] = matches.as_slice() {
                return Ok(Some((*format).to_owned()));
            }
        }
        return Ok(None);
    }
    let mut matches: Vec<&str> = formats
        .names()
        .filter(|name| {
            formats
                .get(name)
                .is_ok_and(|registration| registration.loader.can_load(&probe))
        })
        .collect();
    matches.extend(graph_matches);
    matches.sort_unstable();
    ensure!(
        matches.len() == 1,
        "multiple dataset loaders recognize {source_label}: {}; specify the dataset format explicitly (--custom-dataset-type or the Config `format:` field)",
        matches.join(", ")
    );
    Ok(Some(matches[0].to_owned()))
}

/// Decode only the record the inline probe consumes.
///
/// An array is returned as a one-element array holding its first element (or
/// `null` when empty). The registry probe unwraps an array exactly once, so the
/// probe sees the same record it sees for the whole array, including an array
/// whose first element is itself an array. Later elements are validated as
/// `IgnoredAny` instead of being materialized into a second records tree during
/// admission. Non-array inputs keep their ordinary single-document decoding.
pub fn inline_record_for_detection(records: &str) -> std::result::Result<Value, serde_json::Error> {
    if records.trim_start().starts_with('[') {
        return serde_json::from_str::<FirstInlineArrayElement>(records)
            .map(|first| Value::Array(vec![first.0]));
    }
    serde_json::from_str(records)
}

struct FirstInlineArrayElement(Value);

impl<'de> serde::Deserialize<'de> for FirstInlineArrayElement {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct FirstElementVisitor;

        impl<'de> serde::de::Visitor<'de> for FirstElementVisitor {
            type Value = FirstInlineArrayElement;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an inline records array")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let first = seq.next_element::<Value>()?.unwrap_or(Value::Null);
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(FirstInlineArrayElement(first))
            }
        }

        deserializer.deserialize_seq(FirstElementVisitor)
    }
}

/// Open the file for format detection through the dataset plain-file admission
/// (`open_plain_file`), keeping detection's own refusal message for a
/// non-regular target; any other open failure keeps its I/O error.
fn open_detection_file(path: &Path) -> Result<fs::File> {
    crate::dataset::loader::file::open_plain_file(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::InvalidData {
            anyhow::anyhow!(
                "dataset auto-detection requires a regular file: {}",
                path.display()
            )
        } else {
            error.into()
        }
    })
}

fn probe_detection_file(
    path: &Path,
    mut file: fs::File,
) -> std::result::Result<(crate::dataset::loader::DatasetProbe, bool), crate::dataset::DatasetError>
{
    let probe = crate::dataset::loader::probe_open_file(path, file.try_clone()?)?;
    // Ordinary linear JSON must not incur a second whole-document read just
    // to disprove a schema whose required fields are absent from its probe.
    let possible_weka = probe.value.as_ref().is_some_and(|value| {
        ["id", "models", "block_size", "hash_id_scope", "requests"]
            .iter()
            .all(|key| value.get(*key).is_some())
    });
    let is_weka = possible_weka && weka_file_can_detect(path, &mut file)?;
    Ok((probe, is_weka))
}

/// Apply the CLI's WEKA path rules to an already-probed source.
///
/// Directories probe their first sorted JSON child. Files require the JSON
/// suffix and one whole WEKA document; the first-record probe is only a cheap
/// candidate filter. Inline callers use the schema predicate directly instead.
pub fn weka_path_can_detect(path: &Path, probe_value: Option<&Value>) -> Result<bool> {
    let metadata = fs::metadata(path)?;
    if metadata.is_dir() {
        return weka_directory_can_detect(path, &mut open_detection_file);
    }
    if !metadata.is_file()
        || !probe_value.is_some_and(|value| {
            ["id", "models", "block_size", "hash_id_scope", "requests"]
                .iter()
                .all(|key| value.get(*key).is_some())
        })
    {
        return Ok(false);
    }
    let mut file = open_detection_file(path)?;
    Ok(weka_file_can_detect(path, &mut file)?)
}

fn weka_file_can_detect(path: &Path, file: &mut fs::File) -> std::io::Result<bool> {
    if path.extension().is_none_or(|extension| extension != "json") {
        return Ok(false);
    }
    std::io::Seek::rewind(file)?;
    // The streamed document has no size ceiling: detection must not depend on
    // where its closing brace falls. Only the top-level value count is bounded.
    weka_reader_can_detect(std::io::BufReader::new(&mut *file))
}

fn weka_reader_can_detect(reader: impl std::io::Read) -> std::io::Result<bool> {
    // A WEKA source is one JSON document, not JSONL. Decode the first value,
    // then reject at the first trailing non-whitespace byte without parsing or
    // allocating a second value. Malformed input remains a non-match, while
    // I/O failures retain their original error kind.
    let mut deserializer = serde_json::Deserializer::from_reader(reader);
    let value = match <Value as serde::Deserialize>::deserialize(&mut deserializer) {
        Ok(value) => value,
        Err(error) => return weka_detection_error(error),
    };
    match deserializer.end() {
        Ok(()) => Ok(crate::graph::weka_trace::weka::schema::can_detect(&value)),
        Err(error) => weka_detection_error(error),
    }
}

fn weka_detection_error(error: serde_json::Error) -> std::io::Result<bool> {
    if error.is_io() {
        return Err(std::io::Error::new(
            error
                .io_error_kind()
                .unwrap_or(std::io::ErrorKind::InvalidData),
            error,
        ));
    }
    Ok(false)
}

/// Classify a directory by its first sorted `.json` child alone, as the CLI's
/// directory rule does.
///
/// The trailing-data check in [`weka_file_can_detect`] limits detection to one
/// top-level value, not its size: a child whose first value is one large
/// document is parsed whole. The directory branch has no cheap first-record
/// candidate filter, and the loader reads that same child in full if the
/// directory is then loaded.
fn weka_directory_can_detect(
    path: &Path,
    open: &mut impl FnMut(&Path) -> Result<fs::File>,
) -> Result<bool> {
    let mut paths = fs::read_dir(path)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.retain(|path| {
        path.extension()
            .is_some_and(|extension| extension == "json")
    });
    paths.sort();
    let Some(path) = paths.first() else {
        return Ok(false);
    };
    let mut file = open(path)?;
    Ok(weka_file_can_detect(path, &mut file)?)
}

/// Recorded graph formats that consume the trajectory-start window.
pub const TRAJECTORY_WINDOW_FORMATS: &[&str] =
    &["aiperf_trace", "weka_trace", "dynamo_trace", "tracelab"];

/// Formats whose route lowers an authored graph document rather than replaying a
/// recorded corpus.
///
/// The distinction is the route, not the authored `type`: a `type: "public"`
/// dataset reaches `prepare_recorded_public` for every recorded format, so the
/// dataset discriminator alone cannot tell an authored graph from a recorded
/// corpus. Adapters for these formats lower each node's authored `max_tokens`
/// verbatim and may leave it absent; a recorded replay compiler emits its own
/// per-node limit for every node, so a caller must not apply authored-graph body
/// policy to it. Keep this list in step with the built-in adapter inventory:
/// formats are classified by the route they lower, and an unlisted format is
/// treated as not authored, keeping the body behavior it had before this policy
/// existed.
const AUTHORED_GRAPH_FORMATS: &[&str] = &["dag_jsonl", "conditional_graph"];

/// Whether `format` selects an authored-graph lowering route.
///
/// The authored formats are the two whose adapters lower a graph document; see
/// the `AUTHORED_GRAPH_FORMATS` inventory. A format that is not a built-in graph
/// format is not an authored route either.
pub fn is_authored_graph_format(format: &str) -> bool {
    AUTHORED_GRAPH_FORMATS.contains(&format)
}

#[cfg(test)]
mod autodetection_tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use anyhow::anyhow;
    use serde_json::Map;

    #[test]
    fn remote_materialized_format_detection_reuses_native_no_follow_rules() {
        let directory = tempfile::tempdir().unwrap();
        let formats = crate::dataset::loaders::LoaderRegistry::with_builtin_formats().unwrap();
        assert!(
            detect_dataset_format_from_path(directory.path(), &formats)
                .unwrap()
                .is_none()
        );
        let weka = directory.path().join("trace.json");
        fs::write(
            &weka,
            r#"{"id":"s","models":[],"block_size":8,"hash_id_scope":"local","requests":[]}"#,
        )
        .unwrap();
        assert_eq!(
            detect_dataset_format_from_path(&weka, &formats)
                .unwrap()
                .as_deref(),
            Some("weka_trace")
        );
        let mooncake = directory.path().join("trace.jsonl");
        fs::write(&mooncake, r#"{"type":"mooncake_trace","timestamp":1,"input_length":8,"output_length":1,"hash_ids":[1]}"#).unwrap();
        assert_eq!(
            detect_dataset_format_from_path(&mooncake, &formats)
                .unwrap()
                .as_deref(),
            Some("mooncake_trace")
        );
        let bailian = directory.path().join("bailian.jsonl");
        fs::write(&bailian, r#"{"chat_id":1,"timestamp":0,"input_length":8,"output_length":1,"type":"bailian_trace"}"#).unwrap();
        let format = detect_dataset_format_from_path(&bailian, &formats).unwrap();
        assert_eq!(format.as_deref(), Some("bailian_trace"));
        assert_eq!(
            loader_block_size_default(format.as_deref(), Some(128)),
            Some(128)
        );
        #[cfg(unix)]
        {
            let link = directory.path().join("link.json");
            std::os::unix::fs::symlink(&weka, &link).unwrap();
            assert!(detect_dataset_format_from_path(&link, &formats).is_err());
        }
    }

    #[test]
    fn remote_parquet_detection_retains_mooncake_sidecar_default() {
        use arrow::array::{ArrayRef, Int64Array, RecordBatch};
        use parquet::arrow::ArrowWriter;
        use std::sync::Arc;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.parquet");
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("input_length", Arc::new(Int64Array::from(vec![8]))),
            ("output_length", Arc::new(Int64Array::from(vec![1]))),
            ("timestamp", Arc::new(Int64Array::from(vec![0]))),
        ];
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), batch.schema(), None)
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let formats = crate::dataset::loaders::LoaderRegistry::with_builtin_formats().unwrap();
        let format = detect_dataset_format_from_path(&path, &formats).unwrap();
        assert_eq!(format.as_deref(), Some("mooncake_trace"));
        assert_eq!(
            loader_block_size_default(format.as_deref(), Some(128)),
            Some(128)
        );
        #[cfg(unix)]
        {
            let link = directory.path().join("link.parquet");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(detect_dataset_format_from_path(&link, &formats).is_err());
        }
    }

    #[test]
    fn remote_parquet_schema_precedence_defers_overlapping_baseten_capture() {
        use arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray, UInt64Array};
        use parquet::arrow::ArrowWriter;
        use std::sync::Arc;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("overlap.parquet");
        let columns: Vec<(&str, ArrayRef)> = vec![
            (
                "timestamp_start_unix_ms",
                Arc::new(UInt64Array::from(vec![1])),
            ),
            (
                "prompt",
                Arc::new(StringArray::from(vec!["verbatim capture prompt"])),
            ),
            ("input_tokens", Arc::new(UInt64Array::from(vec![8]))),
            ("output_tokens", Arc::new(UInt64Array::from(vec![1]))),
            ("input_length", Arc::new(Int64Array::from(vec![8]))),
        ];
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), batch.schema(), None)
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let formats = crate::dataset::loaders::LoaderRegistry::with_builtin_formats().unwrap();
        let probe = formats
            .probe(&crate::dataset::DatasetSource::Path(path.clone()))
            .unwrap();
        assert!(
            formats
                .get("mooncake_trace")
                .unwrap()
                .loader
                .can_load(&probe),
            "control must overlap the row-based loader"
        );
        assert_eq!(
            formats
                .detect(&probe, "owned overlap control")
                .unwrap()
                .name,
            "baseten_trace"
        );
        let format = detect_dataset_format_from_path(&path, &formats).unwrap();
        assert_eq!(
            format, None,
            "held-descriptor defaults must not stamp the lower-precedence row loader"
        );
        assert_eq!(
            loader_block_size_default(format.as_deref(), Some(128)),
            None
        );
    }

    #[test]
    fn authored_block_size_contract_is_narrower_than_runtime_sidecar_metadata() {
        for format in [
            "random_pool",
            "mooncake_trace",
            "bailian_trace",
            "baseten_trace",
            "tracelab",
        ] {
            assert!(file_dataset_supports_authored_block_size(Some(format)));
        }
        for format in [
            None,
            Some(""),
            Some("single_turn"),
            Some("weka_trace"),
            Some("{{ loader }}"),
        ] {
            assert!(!file_dataset_supports_authored_block_size(format));
        }
        assert_eq!(
            loader_block_size_default(Some("single_turn"), Some(128)),
            Some(128)
        );
    }

    #[test]
    fn remote_block_size_defaults_require_a_known_compatible_loader() {
        for format in [None, Some(""), Some("weka_trace")] {
            assert_eq!(loader_block_size_default(format, Some(2)), None);
        }
        for format in ["mooncake_trace", "bailian_trace", "tracelab"] {
            assert_eq!(loader_block_size_default(Some(format), Some(2)), Some(2));
            assert_eq!(loader_block_size_default(Some(format), None), None);
        }
    }

    #[test]
    fn graph_autodetection_distinguishes_completed_and_deferred_probes() {
        let directory = tempfile::tempdir().unwrap();
        let formats = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
        let resolve =
            |path: &Path| resolve_graph_dataset_formats(&mut run(path, None), &formats).unwrap();
        assert_eq!(resolve(directory.path()), DatasetFormatResolution::Complete);
        assert_eq!(
            resolve(&directory.path().join("missing.json")),
            DatasetFormatResolution::Deferred
        );
        let ordinary = directory.path().join("ordinary.jsonl");
        fs::write(&ordinary, "{\"text\":\"hello\"}\n").unwrap();
        assert_eq!(resolve(&ordinary), DatasetFormatResolution::Complete);
        let trace = directory.path().join("trace.json");
        fs::write(&trace, "{}").unwrap();
        let resolution = resolve_graph_dataset_formats_with_opener(
            &mut run(directory.path(), None),
            &formats,
            |_| Err(anyhow!("source not yet readable")),
        )
        .unwrap();
        assert_eq!(resolution, DatasetFormatResolution::Deferred);
        assert!(
            weka_directory_can_detect(&directory.path().join("missing"), &mut open_detection_file)
                .is_err()
        );
    }

    #[test]
    fn graph_autodetection_uses_oracle_weka_path_rules() {
        let dir = tempfile::tempdir().unwrap();
        let row = serde_json::json!({"id":"s", "models":[], "block_size":64, "hash_id_scope":"local", "requests":[]});
        let valid = dir.path().join("b.json");
        fs::write(&valid, row.to_string()).unwrap();
        let detects = |path: &Path| {
            let mut request = run(path, None);
            resolve_graph_dataset_formats(
                &mut request,
                &crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap(),
            )
            .unwrap();
            serde_json::to_value(request.cfg.datasets).unwrap()[0]["format"] == "weka_trace"
        };
        assert!(detects(&valid));
        assert!(detects(dir.path()));
        let wrong_suffix = dir.path().join("b.txt");
        fs::write(&wrong_suffix, row.to_string()).unwrap();
        assert!(!detects(&wrong_suffix));
        fs::write(dir.path().join("a.json"), "{}").unwrap();
        assert!(!detects(dir.path()));
        fs::write(&valid, format!("{row}\n{row}\n")).unwrap();
        assert!(!detects(&valid));
        let mut file = open_detection_file(&valid).unwrap();
        assert!(!weka_file_can_detect(&valid, &mut file).unwrap());

        struct UnexpectedRefill;
        impl std::io::Read for UnexpectedRefill {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("unexpected detection refill"))
            }
        }

        // A buffered read may consume the prefix. Rejection must not parse or
        // allocate the second value, even when only its opening byte is present.
        for trailing in [row.to_string(), "{".to_owned(), "[".to_owned()] {
            let reader = std::io::Read::chain(
                std::io::Cursor::new(format!("{row}\n{trailing}").into_bytes()),
                UnexpectedRefill,
            );
            assert!(!weka_reader_can_detect(std::io::BufReader::new(reader)).unwrap());
        }
        let reader = std::io::Read::chain(
            std::io::Cursor::new(format!("{row}\n ").into_bytes()),
            UnexpectedRefill,
        );
        assert_eq!(
            weka_reader_can_detect(std::io::BufReader::new(reader))
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::Other,
            "a trailing I/O failure is not mistaken for EOF"
        );
        assert!(!weka_reader_can_detect(std::io::Cursor::new(b"{")).unwrap());
        assert!(!weka_reader_can_detect(std::io::empty()).unwrap());
    }

    #[test]
    fn inline_detection_retains_only_the_first_array_element() {
        let first = inline_record_for_detection(
            r#"[
                {"text":"first"},
                {"text":"second","ignored_nested":{"values":[1,2,3]}}
            ]"#,
        )
        .unwrap();
        assert_eq!(first, serde_json::json!([{"text":"first"}]));
        assert_eq!(
            inline_record_for_detection("[]").unwrap(),
            serde_json::json!([null])
        );
        assert_eq!(
            inline_record_for_detection(r#"{"text":"only"}"#).unwrap(),
            serde_json::json!({"text":"only"})
        );
        assert!(inline_record_for_detection(r#"[{"text":"first"},]"#).is_err());
        assert!(inline_record_for_detection(r#"[{"text":"first"}] trailing"#).is_err());
    }

    #[test]
    fn inline_detection_probes_exactly_what_the_whole_array_probes() {
        let formats = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
        for records in [
            r#"[{"text":"first"},{"text":"second"}]"#,
            r#"[[{"text":"nested"}],{"text":"later"}]"#,
            "[]",
            r#"{"text":"only"}"#,
        ] {
            let whole = formats
                .probe(&crate::dataset::DatasetSource::Inline(
                    serde_json::from_str(records).unwrap(),
                ))
                .unwrap();
            let first_only = formats
                .probe(&crate::dataset::DatasetSource::Inline(
                    inline_record_for_detection(records).unwrap(),
                ))
                .unwrap();
            assert_eq!(first_only.value, whole.value, "{records}");
        }
    }

    #[test]
    fn weka_autodetection_accepts_a_large_valid_document() {
        // A valid WEKA document is detected however large it is: the primary
        // probe already buffers it whole, so detection reads all of it too.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large.json");
        let mut document = serde_json::json!({"id":"s", "models":[], "block_size":64, "hash_id_scope":"local", "requests":[]})
            .to_string();
        document.insert_str(document.len() - 1, &" ".repeat(128 * 1024));
        assert!(document.len() > 64 * 1024);
        fs::write(&path, document).unwrap();
        let mut file = open_detection_file(&path).unwrap();
        assert!(
            weka_file_can_detect(&path, &mut file).unwrap(),
            "a large but valid WEKA document must still auto-detect"
        );
        let mut request = run(&path, None);
        resolve_graph_dataset_formats(
            &mut request,
            &crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap(),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(request.cfg.datasets).unwrap()[0]["format"],
            "weka_trace"
        );
    }

    fn run(path: &Path, format: Option<&str>) -> aiperf_core::config::model::BenchmarkRun {
        use {
            aiperf_core::config::model::BenchmarkConfig, aiperf_core::config::model::BenchmarkRun,
        };
        let mut dataset = serde_json::json!({"type":"file", "path":path, "sampling": "sequential", "options": {}});
        if let Some(format) = format {
            dataset["format"] = serde_json::json!(format);
        }
        BenchmarkRun {
            benchmark_id: "probe".into(),
            artifact_dir: PathBuf::from("/tmp/not-created"),
            cfg: BenchmarkConfig {
                datasets: Some(vec![serde_json::from_value(dataset).unwrap()]),
                ..BenchmarkConfig::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: None,
            planned_replay_traces: BTreeSet::new(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Map::new(),
        }
    }

    fn inline_run(records: serde_json::Value) -> aiperf_core::config::model::BenchmarkRun {
        let mut request = run(Path::new("/not-opened/inline"), None);
        request.cfg.datasets = Some(vec![
            serde_json::from_value(serde_json::json!({
                "type":"file", "records":records, "sampling":"sequential", "options":{}
            }))
            .unwrap(),
        ]);
        request
    }

    /// `validate_run_static` resolves omitted formats once
    /// and hands the outcome to selection (no second detection pass). These
    /// pins hold the resolver semantics that single pass relies on.
    #[test]
    fn resolution_probes_once_and_never_reprobes() {
        let dir = tempfile::tempdir().unwrap();
        let formats = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
        let opens = std::cell::Cell::new(0usize);
        let mut counting = |path: &Path| {
            opens.set(opens.get() + 1);
            Ok(fs::File::open(path)?)
        };

        // A graph-detected (Weka) file is probed once; the resolved format
        // then skips the probe entirely, so a caller reusing the resolved run
        // pays no second probe.
        let trace = dir.path().join("trace.json");
        fs::write(
            &trace,
            "{\"id\":\"s\",\"models\":[],\"block_size\":64,\"hash_id_scope\":\"local\",\"requests\":[]}",
        )
        .unwrap();
        let mut request = run(&trace, None);
        let resolution =
            resolve_graph_dataset_formats_with_opener(&mut request, &formats, &mut counting)
                .unwrap();
        assert_eq!(resolution, DatasetFormatResolution::Complete);
        assert_eq!(opens.get(), 1, "the weka file is probed once");
        let resolution =
            resolve_graph_dataset_formats_with_opener(&mut request, &formats, &mut counting)
                .unwrap();
        assert_eq!(resolution, DatasetFormatResolution::Complete);
        assert_eq!(opens.get(), 1, "a resolved format is never re-probed");

        // A linear (non-graph) file is probed but keeps `format` unset —
        // which is exactly why selection must not resolve a second time.
        let linear = dir.path().join("rows.jsonl");
        fs::write(&linear, "{\"text\":\"hello\"}\n").unwrap();
        let mut request = run(&linear, None);
        let resolution =
            resolve_graph_dataset_formats_with_opener(&mut request, &formats, &mut counting)
                .unwrap();
        assert_eq!(resolution, DatasetFormatResolution::Complete);
        assert_eq!(opens.get(), 2, "the linear file is probed once per call");
        assert!(
            serde_json::to_value(&request.cfg.datasets).unwrap()[0]
                .get("format")
                .is_none(),
            "linear detection leaves the format unset"
        );

        // Mooncake retains its detected identity for scenario admission and is
        // not re-probed after resolution.
        let mooncake = dir.path().join("mooncake.jsonl");
        fs::write(
            &mooncake,
            "{\"timestamp\":0,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"output_length\":1}\n",
        )
        .unwrap();
        let mut request = run(&mooncake, None);
        request.cfg.scenario = Some("inferencex-agentx-mvp".to_owned());
        resolve_graph_dataset_formats_with_opener(&mut request, &formats, &mut counting).unwrap();
        assert_eq!(
            serde_json::to_value(&request.cfg.datasets).unwrap()[0]["format"],
            "mooncake_trace"
        );
        assert_eq!(opens.get(), 3, "Mooncake uses the same single probe");
        resolve_graph_dataset_formats_with_opener(&mut request, &formats, &mut counting).unwrap();
        assert_eq!(
            opens.get(),
            3,
            "a resolved Mooncake format is not re-probed"
        );

        // The same message-shaped row is not relabeled Mooncake outside AgentX;
        // its existing raw-payload ambiguity remains untouched.
        let mut raw_payload = run(&mooncake, None);
        resolve_graph_dataset_formats_with_opener(&mut raw_payload, &formats, &mut counting)
            .unwrap();
        assert!(
            serde_json::to_value(&raw_payload.cfg.datasets).unwrap()[0]
                .get("format")
                .is_none(),
            "non-AgentX raw_payload ambiguity is preserved"
        );
        assert_eq!(opens.get(), 4, "the negative control is probed once");

        // A deferred (unprobeable) source is never opened, so it cannot be
        // detected behind the validation result.
        let missing = dir.path().join("missing.json");
        let mut request = run(&missing, None);
        let resolution =
            resolve_graph_dataset_formats_with_opener(&mut request, &formats, &mut counting)
                .unwrap();
        assert_eq!(resolution, DatasetFormatResolution::Deferred);
        assert_eq!(opens.get(), 4, "a deferred source is never opened");
    }

    #[test]
    fn graph_autodetection_preserves_ambiguity_and_recognized_hints() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("probe.jsonl");
        let formats = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
        let mut row = serde_json::json!({"session_id":"s", "turns":[{"messages":[]}], "round_index":0, "input_tokens_total":1, "prefix_tokens":0, "newly_append_tokens":1, "timing_events":[]});
        fs::write(&path, row.to_string()).unwrap();
        let error = resolve_graph_dataset_formats(&mut run(&path, None), &formats)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("dag_jsonl") && error.contains("tracelab"),
            "{error}"
        );
        row["type"] = serde_json::json!("dag_jsonl");
        fs::write(&path, row.to_string()).unwrap();
        let mut selected = run(&path, None);
        resolve_graph_dataset_formats(&mut selected, &formats).unwrap();
        assert_eq!(
            serde_json::to_value(&selected.cfg.datasets).unwrap()[0]["format"],
            "dag_jsonl"
        );
        row["type"] = serde_json::json!("single_turn");
        fs::write(&path, row.to_string()).unwrap();
        assert!(
            resolve_graph_dataset_formats(&mut run(&path, None), &formats)
                .unwrap_err()
                .to_string()
                .contains("incompatible")
        );
        let mut explicit = run(&path, Some("dag_jsonl"));
        resolve_graph_dataset_formats(&mut explicit, &formats).unwrap();
        row = serde_json::json!({"session_id":"s", "round_index":0});
        fs::write(&path, row.to_string()).unwrap();
        let mut rejected = run(&path, None);
        resolve_graph_dataset_formats(&mut rejected, &formats).unwrap();
        assert!(
            serde_json::to_value(rejected.cfg.datasets).unwrap()[0]
                .get("format")
                .is_none()
        );
    }

    #[test]
    fn recognized_linear_hints_survive_graph_selection_for_file_and_inline_sources() {
        use aiperf_core::config::model::workload_kind::{WorkloadKind, workload_kind};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("hinted.jsonl");
        let records = serde_json::json!([{"type":"single_turn", "text":"hello"}]);
        fs::write(&path, records[0].to_string()).unwrap();
        let formats = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
        for authored in [run(&path, None), inline_run(records)] {
            for static_admission in [false, true] {
                let mut resolved = authored.clone();
                resolved.cfg.replay_engine = Some("graph".to_owned());
                assert_eq!(workload_kind(&resolved.cfg), WorkloadKind::Graph);
                let resolution = if static_admission {
                    resolve_dataset_formats_for_static_admission(&mut resolved, &formats)
                } else {
                    resolve_graph_dataset_formats(&mut resolved, &formats)
                }
                .unwrap();
                assert_eq!(resolution, DatasetFormatResolution::Complete);
                assert_eq!(
                    serde_json::to_value(&resolved.cfg.datasets).unwrap()[0]["format"],
                    "single_turn"
                );
                assert_eq!(workload_kind(&resolved.cfg), WorkloadKind::Scheduled);
            }
            assert!(
                serde_json::to_value(&authored.cfg.datasets).unwrap()[0]
                    .get("format")
                    .is_none(),
                "resolution must not mutate the authored run"
            );
        }
    }

    #[test]
    fn inline_graph_resolution_selects_unique_matches_and_rejects_ambiguity() {
        let formats = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
        for (records, expected) in [
            (
                serde_json::json!([{"session_id":"s", "turns":[{"messages":[]}]}]),
                "dag_jsonl",
            ),
            (
                serde_json::json!([{
                    "session_id":"s", "round_index":0, "input_tokens_total":1,
                    "prefix_tokens":0, "newly_append_tokens":1, "timing_events":[]
                }]),
                "tracelab",
            ),
            (
                serde_json::json!([{
                    "id":"s", "models":[], "block_size":64,
                    "hash_id_scope":"local", "requests":[]
                }]),
                "weka_trace",
            ),
            (
                serde_json::json!([
                    {"session_id":"root", "orchestrator":true, "rounds":1, "spawns":["left"]},
                    {"session_id":"left", "turns":[{"messages":[], "timestamp":0}]}
                ]),
                "dag_jsonl",
            ),
        ] {
            let mut request = inline_run(records);
            let resolution = resolve_graph_dataset_formats(&mut request, &formats).unwrap();
            assert_eq!(resolution, DatasetFormatResolution::Complete);
            assert_eq!(
                serde_json::to_value(request.cfg.datasets).unwrap()[0]["format"],
                expected
            );
        }

        let mut ambiguous = inline_run(serde_json::json!([{
            "session_id":"s", "turns":[{"messages":[]}], "round_index":0,
            "input_tokens_total":1, "prefix_tokens":0, "newly_append_tokens":1,
            "timing_events":[]
        }]));
        let error = resolve_graph_dataset_formats(&mut ambiguous, &formats)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("dag_jsonl") && error.contains("tracelab"),
            "{error}"
        );
    }

    #[test]
    fn inline_parse_errors_name_the_detection_boundary() {
        let mut request = inline_run(serde_json::json!([{"session_id":"s", "turns":[]}]));
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &mut request.cfg.datasets.as_mut().unwrap()[0]
        else {
            panic!("file dataset")
        };
        file.records = Some(serde_json::value::RawValue::from_string("1e999".to_owned()).unwrap());
        let error = resolve_graph_dataset_formats(
            &mut request,
            &crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("parsing inline records for dataset format detection"),
            "{error}"
        );
    }

    #[test]
    fn graph_autodetection_defers_unavailable_sources() {
        let dir = tempfile::tempdir().unwrap();
        let mut request = run(&dir.path().join("controller-only.jsonl"), None);
        resolve_graph_dataset_formats(
            &mut request,
            &crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap(),
        )
        .unwrap();
        assert!(
            serde_json::to_value(request.cfg.datasets).unwrap()[0]
                .get("format")
                .is_none()
        );
    }

    #[test]
    fn graph_autodetection_resolver_keeps_one_inode_through_pretty_json_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let formats = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
        for (name, content, expected) in [
            ("dag.jsonl", "{\"session_id\":\"s\",\"turns\":[{\"messages\":[]}]}\n".to_owned(), "dag_jsonl"),
            ("weka.json", serde_json::to_string_pretty(&serde_json::json!({"id":"s", "models":[], "block_size":64, "hash_id_scope":"local", "requests":[]})).unwrap(), "weka_trace"),
        ] {
            let path = dir.path().join(name);
            fs::write(&path, content).unwrap();
            let mut count = 0;
            let mut request = run(&path, None);
            resolve_graph_dataset_formats_with_opener(&mut request, &formats, |path| {
                count += 1;
                let file = open_detection_file(path)?;
                fs::rename(path, path.with_extension("original"))?;
                fs::write(path, "{}")?;
                Ok(file)
            }).unwrap();
            assert_eq!(count, 1, "{name}");
            assert_eq!(serde_json::to_value(request.cfg.datasets).unwrap()[0]["format"], expected);
        }
    }

    #[cfg(unix)]
    #[test]
    fn graph_autodetection_follows_symlinks_and_refuses_fifo_without_hanging() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let regular = dir.path().join("regular.jsonl");
        fs::write(
            &regular,
            "{\"session_id\":\"s\",\"turns\":[{\"messages\":[]}]}\n",
        )
        .unwrap();
        let link = dir.path().join("link.jsonl");
        symlink(&regular, &link).unwrap();
        let mut request = run(&link, None);
        resolve_graph_dataset_formats(
            &mut request,
            &crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap(),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(request.cfg.datasets).unwrap()[0]["format"],
            "dag_jsonl"
        );
        let fifo = dir.path().join("pipe.jsonl");
        let name = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: the CString is NUL-terminated and lives through mkfifo.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(open_detection_file(&fifo).is_err());
        });
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_secs(1))
                .expect("FIFO admission must not block")
        );
    }
}
