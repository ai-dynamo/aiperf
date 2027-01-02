// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared suite input and raw readback fixtures; clocks and transport owners stay in each suite.

use super::{
    ArtifactDigest, BoundHarborTask, EvalRunConfig, EvalRunPlanDocument, PhaseNetwork,
    TaskManifest, plan_document, scratch,
};
use aiperf_eval::runs::journal::read_journal;

use crate::model::wire::journal::EvalJournalEvent;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// One synthetic member whose verifier expects `answer.txt` = 42.
pub fn task(name: &str) -> BoundHarborTask {
    task_with_lock(name, &"1".repeat(64))
}

/// Key bound members by their canonical execution id (the authored name, or
/// ordinal-qualified when the selection repeats a name), derived once from
/// the exact (name, original ordinal) pairs — never parsed back from the id.
pub fn index_fixture_tasks(tasks: Vec<BoundHarborTask>) -> BTreeMap<String, BoundHarborTask> {
    let ids = crate::model::wire::task::identity::execution_task_ids(
        tasks
            .iter()
            .map(|task| (task.manifest.name.as_str(), task.manifest.ordinal)),
    );
    let count = ids.len();
    let tasks = ids.into_iter().zip(tasks).collect::<BTreeMap<_, _>>();
    assert_eq!(tasks.len(), count, "execution ids are distinct");
    tasks
}

pub fn task_with_lock(name: &str, lock_sha256: &str) -> BoundHarborTask {
    let root = scratch::tempdir();
    std::fs::create_dir(root.path().join("environment")).unwrap();
    std::fs::create_dir(root.path().join("tests")).unwrap();
    std::fs::write(
        root.path().join("environment/fake-image.json"),
        serde_json::to_vec(&serde_json::json!({ "task": name, "files": { "answer.txt": "41" } }))
            .unwrap(),
    )
    .unwrap();
    std::fs::write(root.path().join("tests/test.sh"), "#!/bin/sh\n").unwrap();
    std::fs::write(
        root.path().join("tests/fake-expect.json"),
        br#"{"answer.txt":"42"}"#,
    )
    .unwrap();
    let digest = ArtifactDigest::from_bytes(name.as_bytes());
    BoundHarborTask::synthetic(
        TaskManifest {
            name: name.to_owned(),
            ordinal: 0,
            dataset_name: "fake-dataset".to_owned(),
            lock_sha256: lock_sha256.to_owned(),
            selection_sha256: "2".repeat(64),
            harbor_sha256: "3".repeat(64),
            source_digest: digest.clone(),
            normalized_package_digest: digest,
            workdir: "/testbed".to_owned(),
            user: None,
            verifier_user: None,
            environment: BTreeMap::new(),
            verifier_environment: BTreeMap::new(),
            resources: None,
            agent_network: PhaseNetwork::NoNetwork,
            verifier_network: PhaseNetwork::NoNetwork,
            agent_timeout: None,
            verifier_timeout: None,
        },
        &format!("fix {name}"),
        root,
    )
}

/// Writes a minimal valid Harbor dataset lock covering `names` under `root`,
/// returning its path and digest. Suite runs publish `dataset.lock.json`
/// unconditionally, so the fake-container fixtures need a lock whose parsed
/// digest matches the plan's declared lock digest.
pub fn write_fixture_lock(root: &Path, names: &[String]) -> (PathBuf, String) {
    use sha2::Digest as _;
    let tasks: Vec<serde_json::Value> = names
        .iter()
        .map(|name| {
            serde_json::json!({
                "name": name,
                "git_url": "https://example.invalid/suite-fixture/tasks.git",
                "git_commit_id": "b".repeat(40),
                "path": format!("tasks/{name}"),
            })
        })
        .collect();
    let registry = serde_json::to_vec(&serde_json::json!([{
        "name": "suite-fixture",
        "version": "1.0",
        "description": "fake-container suite fixture",
        "tasks": tasks,
    }]))
    .unwrap();
    let metadata = crate::source::import::resolve_metadata_lock(
        &registry,
        "https://example.invalid/suite-fixture/registry.git",
        &"a".repeat(40),
        "suite-fixture",
        "1.0",
    )
    .expect("fixture registry metadata resolves");
    let members: Vec<crate::model::wire::import::HarborDatasetMemberV1> = names
        .iter()
        .enumerate()
        .map(|(ordinal, name)| {
            let digest = ArtifactDigest::from_bytes(name.as_bytes());
            crate::model::wire::import::HarborDatasetMemberV1 {
                ordinal: ordinal as u32,
                name: name.clone(),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
            }
        })
        .collect();
    let members_bytes = serde_json::to_vec(&members).unwrap();
    let mut hash = sha2::Sha256::new();
    hash.update(b"aiperf:harbor-dataset-lock-v1\0");
    hash.update(metadata.digest_sha256().as_bytes());
    // The lock digest frames the serialized members' byte length, not the
    // member count (`compute_digest` hashes the encoded vector's length).
    hash.update((members_bytes.len() as u64).to_be_bytes());
    hash.update(&members_bytes);
    let lock_digest = format!("{:x}", hash.finalize());
    let lock_json = serde_json::to_vec_pretty(&serde_json::json!({
        "schema": "harbor-dataset-lock-v1",
        "metadata": metadata,
        "members": members,
        "digest_sha256": lock_digest,
    }))
    .unwrap();
    // The fixture lock must pass the same offline validation the run path uses.
    let parsed = crate::model::wire::import::HarborDatasetLockV1::from_json_bytes(&lock_json)
        .expect("fixture lock validates offline");
    assert_eq!(parsed.digest_sha256(), lock_digest);
    let path = root.join("dataset.lock.json");
    std::fs::write(&path, &lock_json).unwrap();
    (path, lock_digest)
}

pub fn config(tasks: &[&str], profiles: &[&str], run: Value) -> EvalRunConfig {
    let profiles: serde_json::Map<String, Value> = profiles
        .iter()
        .map(|id| {
            (
                (*id).to_owned(),
                serde_json::json!({ "urls": ["http://127.0.0.1:9/v1"], "model": "m", "streaming": true }),
            )
        })
        .collect();
    let config: EvalRunConfig = serde_json::from_value(serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": {
            "kind": "harbor", "lock": "/unused/lock.json",
            "max_source_bytes": 1048576, "max_source_entries": 100, "tasks": tasks
        },
        "endpoint_profiles": profiles,
        "agent": {
            "kind": "native", "preset": "aiperf-shell-v1",
            "limits": { "model_calls": 8, "wall_time_seconds": 600.0 },
            "sampling": { "temperature": 0.0, "max_output_tokens": 64 }
        },
        "sandbox": { "verify": "fresh", "verifier_egress": "none" },
        "run": run
    }))
    .expect("config parses");
    config.validate().expect("config validates");
    config
}

pub struct Fixture {
    pub root: tempfile::TempDir,
    pub config: EvalRunConfig,
    pub names: Vec<String>,
    pub lock_sha256: Option<String>,
}

impl Fixture {
    pub fn new(config: EvalRunConfig) -> Self {
        // Default: system tempdir. Fixtures publishing large payloads (the
        // 16 MiB lock in config_path_run_publishes_eval_yaml_and_large_dataset_lock)
        // must stay here; tmpfs scratch is for the small-payload crash sweeps.
        Self::with_root(config, tempfile::tempdir().expect("tempdir"))
    }

    /// Any fixture whose run dirs hold only KiB-scale fsynced journal pages,
    /// trial records and capture rows: crash-point sweeps, and the repeated
    /// full-pipeline sweeps that rerun one suite per variant. On a contended
    /// shared disk the flush latency dominates; tmpfs keeps the identical
    /// write-then-fsync pattern. A fixture that publishes a large payload (the
    /// 16 MiB lock in `config_path_run_publishes_eval_yaml_and_large_dataset_lock`)
    /// must stay on [`Fixture::new`]'s system tempdir.
    // Attached by three test targets; the lib-test and eval-suite ones use
    // this constructor, the package's integration harness does not. `allow`
    // rather than `expect` because the lint fires in only one of them.
    #[allow(dead_code)]
    pub fn new_scratch(config: EvalRunConfig) -> Self {
        Self::with_root(config, scratch::tempdir())
    }

    pub fn with_root(mut config: EvalRunConfig, root: tempfile::TempDir) -> Self {
        let names = match &config.dataset {
            crate::capture::run_config::DatasetConfig::Harbor { tasks, .. }
            | crate::capture::run_config::DatasetConfig::Openlab { tasks, .. } => tasks.clone(),
            crate::capture::run_config::DatasetConfig::Instruction { .. }
            | crate::capture::run_config::DatasetConfig::Local { .. }
            | crate::capture::run_config::DatasetConfig::Git { .. } => {
                panic!("unexpected test case")
            }
        };
        // A Harbor plan publishes its executable lock unconditionally; point
        // the fixture's config at a real lock whose digest the tasks carry.
        let lock_sha256 = if matches!(
            &config.dataset,
            crate::capture::run_config::DatasetConfig::Harbor { .. }
        ) {
            let (path, digest) = write_fixture_lock(root.path(), &names);
            let crate::capture::run_config::DatasetConfig::Harbor { lock, .. } =
                &mut config.dataset
            else {
                panic!("unexpected test case")
            };
            *lock = path;
            Some(digest)
        } else {
            None
        };
        Self {
            root,
            config,
            names,
            lock_sha256,
        }
    }

    pub fn tasks(&self) -> BTreeMap<String, BoundHarborTask> {
        let tasks = self
            .names
            .iter()
            .enumerate()
            .map(|(ordinal, name)| {
                let mut task = match &self.lock_sha256 {
                    Some(digest) => task_with_lock(name, digest),
                    None => task(name),
                };
                task.manifest.ordinal = u32::try_from(ordinal).unwrap();
                task
            })
            .collect();
        index_fixture_tasks(tasks)
    }

    pub fn plan(&self, tasks: &BTreeMap<String, BoundHarborTask>) -> EvalRunPlanDocument {
        let ordered: Vec<&BoundHarborTask> = tasks.values().collect();
        plan_document(self.config.clone(), &ordered).expect("plan")
    }

    pub fn run_dir(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }
}

/// Original scripted command that supplies the task's correct answer.
pub const GOLD: &str = "write answer.txt 42";

/// Original raw journal events in durable order.
pub fn journal_events(run_dir: &Path) -> Vec<EvalJournalEvent> {
    read_journal(&run_dir.join("journal.jsonl"))
        .expect("journal")
        .into_iter()
        .map(|record| record.event)
        .collect()
}

/// Original result rows read without projection or repair.
pub fn results(run_dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(run_dir.join("results.jsonl"))
        .expect("results")
        .lines()
        .map(|line| serde_json::from_str(line).expect("row"))
        .collect()
}

/// Exact selected task/profile reward from raw fixture output.
#[allow(
    dead_code,
    reason = "Shared suite fixture; only one attaching suite uses this helper."
)]
pub fn reward_of(rows: &[Value], task: &str, profile: &str) -> Value {
    rows.iter()
        .find(|row| row["task_id"] == task && row["endpoint_profile_id"] == profile)
        .map(|row| row["reward"].clone())
        .expect("row present")
}

/// Original typed V2 suite configuration over the same immutable input fixture.
#[allow(
    dead_code,
    reason = "Shared suite fixture; only one attaching suite uses this helper."
)]
pub fn v2_config() -> EvalRunConfig {
    let mut config = config(&["a"], &["p"], serde_json::json!({}));
    config.schema = crate::capture::run_config::EVAL_SCHEMA_V2_ID.to_owned();
    config
}
