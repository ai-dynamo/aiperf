// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Offline inspection of selected-source exports, without Hub or cache access.

use std::{collections::BTreeSet, ffi::CString, fs, path::Path};

use crate::model::wire::dataset::{DatasetLockV2, DatasetTaskSource};
use crate::source::import::{HarborImporter, acquire_source_tree};
use anyhow::Context as _;
use sha2::{Digest, Sha256};

use crate::source::{
    pinned_dir::anchored_path,
    source_tree::{open_artifact, open_private_directory, read_child},
};

/// Revalidate every exported byte and normalized receipt against the immutable selection.
pub fn inspect(lock: &DatasetLockV2, artifact: &Path) -> anyhow::Result<serde_json::Value> {
    let root = open_artifact(artifact)?;
    let stored =
        DatasetLockV2::from_json_bytes(&read_child(&root, c"dataset.lock.json", u64::MAX)?)?;
    anyhow::ensure!(&stored == lock, "dataset artifact lock mismatch");
    let root_path = anchored_path(&root)?;
    anyhow::ensure!(
        fs::read_dir(&root_path)?.count() == 3,
        "unexpected dataset artifact entries"
    );
    let tasks = open_private_directory(&root_path.join("tasks"))?;
    anyhow::ensure!(
        fs::read_dir(anchored_path(&tasks)?)?.count() == lock.acquired().len(),
        "dataset artifact task count mismatch"
    );
    let mut bytes = 0_u64;
    let mut entries = 0_usize;
    for receipt in lock.acquired() {
        let directory = open_private_directory(
            &anchored_path(&tasks)?.join(format!("{:08}", receipt.ordinal)),
        )?;
        let source = acquire_source_tree(&anchored_path(&directory)?.join("."), "task.toml")?;
        let member = &lock.release().members()[receipt.ordinal as usize];
        let hash = match &member.source {
            DatasetTaskSource::Git { .. } => source.harbor_sha256()?,
            DatasetTaskSource::Package { .. } => source.published_harbor_sha256()?,
        };
        anyhow::ensure!(
            source.source_digest() == receipt.source_digest && hash == receipt.harbor_sha256,
            "dataset artifact source digest mismatch"
        );
        let usage = source.source_usage();
        account(&mut bytes, &mut entries, usage.0, usage.1)?;
        let imported = HarborImporter::import_named_acquired(source, &member.name)?;
        anyhow::ensure!(
            imported.report.normalized_digest == receipt.normalized_package_digest,
            "dataset artifact normalized package mismatch"
        );
    }
    let files = open_private_directory(&root_path.join("files"))?;
    let expected = lock
        .release()
        .files()
        .iter()
        .map(|file| (file.path.as_str(), file.content_hash.as_str()))
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut paths = BTreeSet::new();
    for path in expected.keys() {
        let mut path = Path::new(path);
        while !path.as_os_str().is_empty() {
            paths.insert(path.to_path_buf());
            path = path.parent().context("dataset file parent")?;
        }
    }
    let mut seen = BTreeSet::new();
    let mut pending = vec![(std::path::PathBuf::new(), files)];
    while let Some((relative, directory)) = pending.pop() {
        for entry in fs::read_dir(anchored_path(&directory)?)? {
            let entry = entry?;
            let path = relative.join(entry.file_name());
            anyhow::ensure!(
                paths.contains(&path) && seen.insert(path.clone()),
                "unexpected dataset file entry"
            );
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push((path, open_private_directory(&entry.path())?));
            } else {
                anyhow::ensure!(kind.is_file(), "unsupported dataset file entry");
                let expected = expected
                    .get(path.to_str().context("dataset file path is not UTF-8")?)
                    .context("unexpected dataset file")?;
                let name = CString::new(entry.file_name().as_encoded_bytes())?;
                let content = read_child(&directory, &name, u64::MAX)?;
                account(&mut bytes, &mut entries, content.len() as u64, 1)?;
                anyhow::ensure!(
                    format!("{:x}", Sha256::digest(&content)) == *expected,
                    "dataset artifact file digest mismatch"
                );
            }
        }
    }
    anyhow::ensure!(seen == paths, "dataset artifact files missing");
    Ok(serde_json::json!({
        "kind": "harbor-dataset-lock-v2", "dataset_lock_sha256": lock.digest_sha256(),
        "verified_members": lock.acquired().len(), "dataset_files": expected.len(),
        "total_source_bytes": bytes, "total_source_entries": entries,
    }))
}

fn account(bytes: &mut u64, entries: &mut usize, size: u64, count: usize) -> anyhow::Result<()> {
    *bytes = bytes
        .checked_add(size)
        .context("dataset artifact byte overflow")?;
    *entries = entries
        .checked_add(count)
        .context("dataset artifact entry overflow")?;
    crate::source::validate_limits((*bytes).max(1), (*entries).max(1))?;
    Ok(())
}
