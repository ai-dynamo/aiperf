// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native, python-free Hugging Face dataset acquisition.
//!
//! Downloads each benchmark's direct, manifest-declared source artifact from
//! its Python-worker-pinned Hub revision with the `hf-hub` client (ureq 3 /
//! Rustls backend — no reqwest, no Python). Parquet, JSONL, and CSV rows feed
//! the same native benchmark loaders, so acquisition joins grading and loading
//! on the fully-native path.

use std::collections::BTreeMap;

use async_trait::async_trait;
use bytes::Bytes;
use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Repo, RepoType};
use parquet::file::reader::{FileReader, SerializedFileReader};
use serde_json::Value;

use crate::accuracy::AccuracyError;
use crate::accuracy::benchmarks::DatasetResolver;
use crate::accuracy::benchmarks::InMemoryDatasetSource;
use crate::accuracy::benchmarks::{DatasetIdentity, DatasetSplit, ResolvedDataset};

use crate::accuracy::dataset::source_manifest::{
    RowDecoration, SourceFormat, decorate_rows, source_files, source_spec,
};

/// The download step, isolated so the parse → tag → assemble chain can be tested
/// end-to-end against local source artifacts without hitting the network.
pub(crate) trait HubBytesFetcher: Send + Sync {
    /// Return one exact source file at the caller's immutable dataset revision.
    fn fetch(
        &self,
        repository: &str,
        revision: &str,
        path: &str,
        token: Option<String>,
    ) -> Result<Vec<u8>, AccuracyError>;
}

/// Production fetcher: downloads direct files from a pinned Hub revision.
struct HfHubBytesFetcher;

impl HubBytesFetcher for HfHubBytesFetcher {
    fn fetch(
        &self,
        repository: &str,
        revision: &str,
        filename: &str,
        token: Option<String>,
    ) -> Result<Vec<u8>, AccuracyError> {
        let api = ApiBuilder::new()
            .with_token(token)
            .build()
            .map_err(|error| AccuracyError::ReadDataset {
                path: filename.into(),
                message: format!("building hf-hub client for {repository}@{revision}: {error}"),
            })?;
        let repo = api.repo(Repo::with_revision(
            repository.to_string(),
            RepoType::Dataset,
            revision.to_string(),
        ));
        let local_path = repo
            .get(filename)
            .map_err(|error| AccuracyError::ReadDataset {
                path: filename.into(),
                message: format!("downloading {repository}@{revision}/{filename}: {error}"),
            })?;
        let bytes = read_verified(&repo, repository, revision, filename, &local_path)?;
        Ok(bytes)
    }
}

/// Read one cached artifact, verifying it against the digest its cache entry
/// names, and repair a truncated blob with at most one re-download.
///
/// The revision is a pinned commit, so `hf-hub`'s cache-first `get` never
/// revalidates and its transfer renames a short download into place without
/// checking the length (`api/sync.rs:657-664`, `758-764`). A truncated JSONL or
/// CSV artifact cut on a record boundary would otherwise parse as a smaller
/// dataset with no error, so the blob's own digest name is the local identity
/// that catches it. A cache entry with no digest name (the Windows rename
/// fallback) is unverifiable and served, as before.
fn read_verified(
    repo: &hf_hub::api::sync::ApiRepo,
    repository: &str,
    revision: &str,
    filename: &str,
    local_path: &std::path::Path,
) -> Result<Vec<u8>, AccuracyError> {
    let read = |path: &std::path::Path| {
        std::fs::read(path).map_err(|error| AccuracyError::ReadDataset {
            path: path.to_path_buf(),
            message: format!("reading {repository}@{revision}/{filename}: {error}"),
        })
    };
    let bytes = read(local_path)?;
    match aiperf_core::hf_cache::verify_cached_blob_bytes(local_path, &bytes) {
        Ok(_) => Ok(bytes),
        Err(first) => {
            tracing::warn!(
                repository,
                revision,
                filename,
                cache_path = %local_path.display(),
                %first,
                "the cached Hugging Face artifact is truncated or corrupt; re-downloading it once"
            );
            // Bounded repair: exactly one re-download, then fail closed.
            let repaired_path =
                repo.download(filename)
                    .map_err(|error| AccuracyError::ReadDataset {
                        path: filename.into(),
                        message: format!(
                            "the cached copy of {repository}@{revision}/{filename} is truncated \
                             or corrupt and re-downloading it failed: {error}"
                        ),
                    })?;
            let repaired = read(&repaired_path)?;
            aiperf_core::hf_cache::verify_cached_blob_bytes(&repaired_path, &repaired).map_err(
                |error| AccuracyError::ReadDataset {
                    path: filename.into(),
                    message: format!(
                        "the cached copy of {repository}@{revision}/{filename} is truncated or \
                         corrupt and re-downloading it did not repair it: {error}"
                    ),
                },
            )?;
            Ok(repaired)
        }
    }
}

/// Native HF resolver: fetches pinned direct source artifacts and parses them in-process.
pub struct HfDatasetResolver {
    token: Option<String>,
    fetcher: std::sync::Arc<dyn HubBytesFetcher>,
}

/// Name of the environment variable carrying the Hugging Face Hub
/// authentication token.
///
/// @env type: string (secret)
/// @env default: null
/// @env description: Hugging Face Hub bearer token used to authenticate accuracy dataset downloads. Unset or non-Unicode leaves the resolver unauthenticated (public datasets only).
const HF_TOKEN_ENV: &str = "HF_TOKEN";

impl HfDatasetResolver {
    /// Builds a resolver, reading `HF_TOKEN` from the environment when present.
    pub fn new() -> Self {
        Self {
            token: aiperf_core::env::read_raw(HF_TOKEN_ENV).ok().flatten(),
            fetcher: std::sync::Arc::new(HfHubBytesFetcher),
        }
    }

    /// Builds a resolver with an injected byte fetcher (used by tests to feed
    /// local parquet without a network download).
    #[cfg(test)]
    pub(crate) fn with_fetcher(fetcher: std::sync::Arc<dyn HubBytesFetcher>) -> Self {
        Self {
            token: None,
            fetcher,
        }
    }
}

impl Default for HfDatasetResolver {
    fn default() -> Self {
        Self::new()
    }
}

/// Fetch and decode one declared direct source artifact. Blocking; run under
/// `spawn_blocking`.
fn fetch_source_rows(
    fetcher: &dyn HubBytesFetcher,
    repository: &str,
    revision: &str,
    file: &crate::accuracy::dataset::source_manifest::ResolvedSourceFile,
    decoration: RowDecoration,
    token: Option<String>,
) -> Result<Vec<Value>, AccuracyError> {
    let bytes = fetcher.fetch(repository, revision, &file.path, token)?;
    let mut rows = match file.format {
        SourceFormat::Parquet => parse_parquet_rows(bytes),
        SourceFormat::Jsonl => parse_jsonl_rows(&bytes),
        SourceFormat::Csv => parse_csv_rows(&bytes),
    }
    .map_err(|error| AccuracyError::ReadDataset {
        path: file.path.clone().into(),
        message: format!("decoding {repository}@{revision}/{}: {error}", file.path),
    })?;
    decorate_rows(&mut rows, file.config.as_deref(), decoration);
    Ok(rows)
}

/// Parse parquet bytes into one JSON object per row (column name -> value),
/// matching the row dicts `datasets.load_dataset` yields for flat schemas.
pub(crate) fn parse_parquet_rows(data: impl Into<Bytes>) -> Result<Vec<Value>, AccuracyError> {
    let reader =
        SerializedFileReader::new(data.into()).map_err(|error| AccuracyError::ParseDataset {
            source: "parquet".to_string(),
            message: format!("opening parquet: {error}"),
        })?;
    let mut rows = Vec::new();
    for row in reader
        .get_row_iter(None)
        .map_err(|error| AccuracyError::ParseDataset {
            source: "parquet".to_string(),
            message: format!("reading parquet rows: {error}"),
        })?
    {
        let row = row.map_err(|error| AccuracyError::ParseDataset {
            source: "parquet".to_string(),
            message: format!("decoding parquet row: {error}"),
        })?;
        rows.push(row.to_json_value());
    }
    Ok(rows)
}

/// Parse one JSON object per non-empty source line.
fn parse_jsonl_rows(data: &[u8]) -> Result<Vec<Value>, AccuracyError> {
    let text = std::str::from_utf8(data).map_err(|error| AccuracyError::ParseDataset {
        source: "jsonl".to_string(),
        message: format!("decoding UTF-8: {error}"),
    })?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
        .map(|(line, value)| {
            serde_json::from_str(value).map_err(|error| AccuracyError::ParseDataset {
                source: "jsonl".to_string(),
                message: format!("parsing line {}: {error}", line + 1),
            })
        })
        .collect()
}

/// Parse headered CSV records into JSON objects using the upstream column names.
fn parse_csv_rows(data: &[u8]) -> Result<Vec<Value>, AccuracyError> {
    let mut reader = csv::ReaderBuilder::new().from_reader(data);
    let headers = reader
        .headers()
        .map_err(|error| AccuracyError::ParseDataset {
            source: "csv".to_string(),
            message: format!("reading headers: {error}"),
        })?
        .clone();
    reader
        .records()
        .enumerate()
        .map(|(index, record)| {
            let record = record.map_err(|error| AccuracyError::ParseDataset {
                source: "csv".to_string(),
                message: format!("reading record {}: {error}", index + 1),
            })?;
            Ok(Value::Object(
                headers
                    .iter()
                    .zip(record.iter())
                    .map(|(name, value)| (name.to_string(), Value::String(value.to_string())))
                    .collect(),
            ))
        })
        .collect()
}

#[async_trait(?Send)]
impl DatasetResolver for HfDatasetResolver {
    async fn resolve(&self, benchmark: &str) -> Result<ResolvedDataset, AccuracyError> {
        let spec = source_spec(benchmark)?;
        let mut by_split = BTreeMap::<DatasetSplit, Vec<Value>>::new();
        for file in source_files(spec)? {
            let repository = spec.repository.to_string();
            let revision = spec.revision.to_string();
            let token = self.token.clone();
            let fetcher = self.fetcher.clone();
            let decoration = spec.decoration;
            let split = file.split;
            let task_repository = repository.clone();
            let task_revision = revision.clone();
            let rows = tokio::task::spawn_blocking(move || {
                fetch_source_rows(
                    fetcher.as_ref(),
                    &task_repository,
                    &task_revision,
                    &file,
                    decoration,
                    token,
                )
            })
            .await
            .map_err(|error| AccuracyError::ReadDataset {
                path: repository.into(),
                message: format!("hf fetch task for {revision} failed: {error}"),
            })??;
            by_split.entry(split).or_default().extend(rows);
        }
        Ok(ResolvedDataset {
            source: Box::new(InMemoryDatasetSource::from_splits(by_split)),
            identity: DatasetIdentity {
                repository: spec.repository.to_string(),
                subset: spec.subset.map(str::to_string),
                revision: spec.revision.to_string(),
                evaluation_splits: spec
                    .evaluation_splits
                    .iter()
                    .map(|split| (*split).to_string())
                    .collect(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;

    use super::*;

    #[test]
    fn parses_flat_parquet_rows_to_json_objects() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("question", DataType::Utf8, false),
            Field::new("answer", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["What is 2+2?", "What is 10-3?"])),
                Arc::new(StringArray::from(vec!["#### 4", "#### 7"])),
            ],
        )
        .unwrap();

        let mut buffer = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buffer, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let rows = parse_parquet_rows(buffer).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["question"], serde_json::json!("What is 2+2?"));
        assert_eq!(rows[0]["answer"], serde_json::json!("#### 4"));
        assert_eq!(rows[1]["question"], serde_json::json!("What is 10-3?"));
    }

    #[test]
    fn parses_jsonl_and_csv_source_rows() {
        let jsonl =
            parse_jsonl_rows(b"{\"question\":\"one\"}\n\n{\"question\":\"two\"}\n").unwrap();
        assert_eq!(
            jsonl,
            [
                serde_json::json!({ "question": "one" }),
                serde_json::json!({ "question": "two" })
            ]
        );

        let csv = parse_csv_rows(b"Question,Correct Answer\nfirst,A\nsecond,B\n").unwrap();
        assert_eq!(
            csv,
            [
                serde_json::json!({ "Question": "first", "Correct Answer": "A" }),
                serde_json::json!({ "Question": "second", "Correct Answer": "B" }),
            ]
        );
    }

    #[test]
    fn restores_mmlu_subject_decoration_from_manifest_config() {
        let mut rows = vec![serde_json::json!({ "question": "example" })];
        decorate_rows(
            &mut rows,
            Some("abstract_algebra"),
            RowDecoration::MmluSubject,
        );
        assert_eq!(rows[0]["_subject"], "abstract_algebra");
    }

    #[derive(Clone)]
    struct RecordingFetcher {
        files: Arc<std::sync::Mutex<BTreeMap<String, Vec<u8>>>>,
        requests: Arc<std::sync::Mutex<Vec<(String, String, String)>>>,
    }

    impl RecordingFetcher {
        fn new(files: impl IntoIterator<Item = (&'static str, Vec<u8>)>) -> Self {
            Self {
                files: Arc::new(std::sync::Mutex::new(
                    files
                        .into_iter()
                        .map(|(path, bytes)| (path.to_string(), bytes))
                        .collect(),
                )),
                requests: Arc::new(std::sync::Mutex::new(Vec::new())),
            }
        }

        fn requests(&self) -> Vec<(String, String, String)> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl HubBytesFetcher for RecordingFetcher {
        fn fetch(
            &self,
            repository: &str,
            revision: &str,
            path: &str,
            _token: Option<String>,
        ) -> Result<Vec<u8>, AccuracyError> {
            self.requests.lock().unwrap().push((
                repository.to_string(),
                revision.to_string(),
                path.to_string(),
            ));
            self.files
                .lock()
                .unwrap()
                .get(path)
                .cloned()
                .ok_or_else(|| AccuracyError::ReadDataset {
                    path: path.into(),
                    message: "fixture file not found".to_string(),
                })
        }
    }

    fn parquet_with_problem(problem: &str) -> Vec<u8> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "problem",
            DataType::Utf8,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(StringArray::from(vec![problem]))],
        )
        .unwrap();
        let mut buffer = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buffer, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        buffer
    }

    #[tokio::test]
    async fn aime24_requests_python_pinned_source_and_preserves_lowercase_rows() {
        let fetcher = RecordingFetcher::new([(
            "data/train-00000-of-00001.parquet",
            parquet_with_problem("lowercase source row"),
        )]);
        let resolver = HfDatasetResolver::with_fetcher(Arc::new(fetcher.clone()));
        let resolved = resolver.resolve("aime24").await.unwrap();

        assert_eq!(
            fetcher.requests(),
            vec![(
                ("HuggingFaceH4/aime_2024").into(),
                ("2fe88a2f1091d5048c0f36abc874fb997b3dd99a").into(),
                ("data/train-00000-of-00001.parquet").into()
            )]
        );
        assert_eq!(
            resolved.source.load_rows(DatasetSplit::Train).unwrap()[0]["problem"],
            "lowercase source row"
        );
    }

    #[tokio::test]
    async fn hellaswag_fetches_train_before_validation_without_config_decoration() {
        let fetcher = RecordingFetcher::new([
            (
                "data/train-00000-of-00001.parquet",
                parquet_with_problem("train"),
            ),
            (
                "data/validation-00000-of-00001.parquet",
                parquet_with_problem("validation"),
            ),
        ]);
        let resolver = HfDatasetResolver::with_fetcher(Arc::new(fetcher.clone()));
        let resolved = resolver.resolve("hellaswag").await.unwrap();

        assert_eq!(
            fetcher.requests(),
            vec![
                (
                    ("Rowan/hellaswag").into(),
                    ("218ec52e09a7e7462a5400043bb9a69a41d06b76").into(),
                    ("data/train-00000-of-00001.parquet").into()
                ),
                (
                    ("Rowan/hellaswag").into(),
                    ("218ec52e09a7e7462a5400043bb9a69a41d06b76").into(),
                    ("data/validation-00000-of-00001.parquet").into()
                ),
            ]
        );
        assert!(
            resolved.source.load_rows(DatasetSplit::Train).unwrap()[0]
                .get("_config")
                .is_none()
        );
    }

    #[tokio::test]
    async fn lcb_joins_declared_jsonl_files_in_python_release_order() {
        // The release tag is read from the process environment, so setting it
        // in the shared test process would leak into every other test that
        // resolves a source concurrently. Set it only in a fresh child, the
        // mechanism repository policy prescribes for process-wide state.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::lcb_joins_declared_jsonl_files_in_python_release_order"
            ),
            &[("AIPERF_ACCURACY_LCB_RELEASE_TAG", Some("v1_v2"))],
        ) {
            return;
        }
        let fetcher = RecordingFetcher::new([
            ("test.jsonl", b"{\"problem\":\"first\"}\n".to_vec()),
            ("test2.jsonl", b"{\"problem\":\"second\"}\n".to_vec()),
        ]);
        let resolver = HfDatasetResolver::with_fetcher(Arc::new(fetcher.clone()));
        let resolved = resolver.resolve("lcb-codegeneration").await.unwrap();

        assert_eq!(
            fetcher.requests(),
            vec![
                (
                    ("livecodebench/code_generation_lite").into(),
                    ("0fe84c3912ea0c4d4a78037083943e8f0c4dd505").into(),
                    ("test.jsonl").into()
                ),
                (
                    ("livecodebench/code_generation_lite").into(),
                    ("0fe84c3912ea0c4d4a78037083943e8f0c4dd505").into(),
                    ("test2.jsonl").into()
                ),
            ]
        );
        let rows = resolved.source.load_rows(DatasetSplit::Test).unwrap();
        assert_eq!(
            rows.iter().map(|row| &row["problem"]).collect::<Vec<_>>(),
            ["first", "second"]
        );
    }
}

#[cfg(test)]
mod hf_token_env_tests {
    use super::*;

    #[test]
    fn unset_leaves_the_resolver_unauthenticated() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::unset_leaves_the_resolver_unauthenticated"
            ),
            &[(HF_TOKEN_ENV, None)],
        ) {
            return;
        }
        let resolver = HfDatasetResolver::new();
        assert_eq!(resolver.token, None);
    }

    #[test]
    fn set_value_is_captured_as_the_token() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::set_value_is_captured_as_the_token"),
            &[(HF_TOKEN_ENV, Some("hf_fake_token"))],
        ) {
            return;
        }
        let resolver = HfDatasetResolver::new();
        assert_eq!(resolver.token.as_deref(), Some("hf_fake_token"));
    }
}
