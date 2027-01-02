// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Verified local-cache resolver for offline native accuracy evaluation.
//!
//! Layout: `<root>/<canonical-benchmark>/manifest.json` plus one JSON array at
//! every direct source path named by that manifest. The manifest freezes the
//! Python-worker source identity and artifact inventory before any cache rows
//! are accepted, so a similarly shaped but different dataset fails closed.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

use crate::accuracy::AccuracyError;
use crate::accuracy::benchmarks::{
    DatasetIdentity, DatasetResolver, DatasetSplit, InMemoryDatasetSource, ResolvedDataset,
};

use crate::accuracy::dataset::source_manifest::{decorate_rows, source_files, source_spec};

/// Manifest stored alongside a materialized offline source snapshot.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheManifest {
    repository: String,
    revision: String,
    subset: Option<String>,
    evaluation_splits: Vec<String>,
    files: Vec<CacheFile>,
}

/// One cached decoded source artifact.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheFile {
    split: String,
    path: String,
    format: String,
    #[serde(default)]
    config: Option<String>,
}

/// Resolver that serves validated benchmark snapshots from a local cache directory.
pub struct CachedDatasetResolver {
    root: PathBuf,
}

impl CachedDatasetResolver {
    /// Builds a resolver rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
}

fn cache_error(path: impl Into<PathBuf>, message: impl Into<String>) -> AccuracyError {
    AccuracyError::ReadDataset {
        path: path.into(),
        message: message.into(),
    }
}

fn load_manifest(path: &Path) -> Result<CacheManifest, AccuracyError> {
    let text = fs::read_to_string(path)
        .map_err(|error| cache_error(path, format!("reading cache manifest: {error}")))?;
    serde_json::from_str(&text)
        .map_err(|error| cache_error(path, format!("parsing cache manifest: {error}")))
}

fn load_cached_rows(path: &Path) -> Result<Vec<Value>, AccuracyError> {
    let text = fs::read_to_string(path)
        .map_err(|error| cache_error(path, format!("reading cached source rows: {error}")))?;
    serde_json::from_str::<Vec<Value>>(&text)
        .map_err(|error| cache_error(path, format!("parsing cached source rows: {error}")))
}

fn validate_manifest(
    manifest: &CacheManifest,
    spec: &crate::accuracy::dataset::source_manifest::SourceSpec,
    expected_files: &[crate::accuracy::dataset::source_manifest::ResolvedSourceFile],
    manifest_path: &Path,
) -> Result<(), AccuracyError> {
    let expected_splits = spec
        .evaluation_splits
        .iter()
        .map(|split| (*split).to_string())
        .collect::<Vec<_>>();
    if manifest.repository != spec.repository
        || manifest.revision != spec.revision
        || manifest.subset.as_deref() != spec.subset
        || manifest.evaluation_splits != expected_splits
    {
        return Err(cache_error(
            manifest_path,
            format!(
                "cache identity does not match {}@{}",
                spec.repository, spec.revision
            ),
        ));
    }
    if manifest.files.len() != expected_files.len()
        || manifest
            .files
            .iter()
            .zip(expected_files)
            .any(|(cached, expected)| {
                cached.split != expected.split.as_str()
                    || cached.path != expected.path
                    || cached.format != expected.format.as_str()
                    || cached.config.as_deref() != expected.config.as_deref()
            })
    {
        return Err(cache_error(
            manifest_path,
            format!(
                "cache artifact inventory does not match {}@{}",
                spec.repository, spec.revision
            ),
        ));
    }
    Ok(())
}

#[async_trait(?Send)]
impl DatasetResolver for CachedDatasetResolver {
    async fn resolve(&self, benchmark: &str) -> Result<ResolvedDataset, AccuracyError> {
        let spec = source_spec(benchmark)?;
        let dir = self.root.join(spec.canonical_benchmark);
        let manifest_path = dir.join("manifest.json");
        let manifest = load_manifest(&manifest_path)?;
        let expected_files = source_files(spec)?;
        validate_manifest(&manifest, spec, &expected_files, &manifest_path)?;

        let mut by_split = BTreeMap::<DatasetSplit, Vec<Value>>::new();
        for (cached, expected) in manifest.files.iter().zip(expected_files) {
            let path = dir.join(&cached.path);
            let mut rows = load_cached_rows(&path)?;
            decorate_rows(&mut rows, expected.config.as_deref(), spec.decoration);
            by_split.entry(expected.split).or_default().extend(rows);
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
    use std::fs;

    use crate::accuracy::benchmarks::DatasetSplit;
    use serde_json::json;
    use tempfile::tempdir;

    use super::*;
    use crate::accuracy::dataset::source_manifest::{source_files, source_spec};

    fn write_manifest(root: &Path, benchmark: &str) {
        let spec = source_spec(benchmark).unwrap();
        let files = source_files(spec).unwrap();
        let dir = root.join(benchmark);
        fs::create_dir_all(&dir).unwrap();
        for file in &files {
            let path = dir.join(&file.path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let rows = if file.config.as_deref() == Some("boolean_expressions") {
                json!([{"input":"x", "target":"true"}])
            } else {
                json!([])
            };
            fs::write(path, serde_json::to_vec(&rows).unwrap()).unwrap();
        }
        let manifest = json!({
            "repository": spec.repository,
            "revision": spec.revision,
            "subset": spec.subset,
            "evaluation_splits": spec.evaluation_splits,
            "files": files.iter().map(|file| json!({
                "split": file.split.as_str(),
                "path": file.path,
                "format": file.format.as_str(),
                "config": file.config,
            })).collect::<Vec<_>>(),
        });
        fs::write(
            dir.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[tokio::test]
    async fn cache_rejects_wrong_repository_or_revision() {
        let root = tempdir().unwrap();
        write_manifest(root.path(), "aime24");
        let path = root.path().join("aime24/manifest.json");
        let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        manifest["revision"] = Value::String("wrong".to_string());
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        assert!(
            CachedDatasetResolver::new(root.path())
                .resolve("aime24")
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn cache_decorates_multi_config_bbh_rows_before_loader_selection() {
        let root = tempdir().unwrap();
        write_manifest(root.path(), "bigbench");
        let resolved = CachedDatasetResolver::new(root.path())
            .resolve("bigbench")
            .await
            .unwrap();
        let rows = resolved.source.load_rows(DatasetSplit::Test).unwrap();
        let row = rows
            .iter()
            .find(|row| row["_task"] == "boolean_expressions")
            .unwrap();
        assert_eq!(row["_task"], "boolean_expressions");
        assert!(row["_cot_prompt"].as_str().unwrap().contains("Q:"));
        assert!(row["_shot_prompt"].as_str().unwrap().contains("Q:"));
    }
}
