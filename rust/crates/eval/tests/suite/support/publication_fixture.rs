// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict-lock shortcut publication fixture shared by the shortcut suites.

use super::{
    BTreeMap, BoundHarborTask, ELIGIBILITY_SCHEMA, EligibilityCounts, EligibilityDocument,
    EligibilityKey, EligibilityTask, EligibilityVerdict, EvalRunArtifacts, EvalRunPlanDocument,
    ExclusionReason, KnownIssuesBinding, Path, PathBuf, config, index_fixture_tasks, plan_document,
};
use crate::model::wire::import::{HarborDatasetLockV1, HarborDatasetSourceLimits};
use crate::source::import::{acquire_dataset_lock, resolve_metadata_lock};

pub(super) const TASK_URL: &str = "https://example.org/shortcut/tasks.git";

pub(super) struct PublicationFixture {
    pub(super) root: tempfile::TempDir,
    pub(super) lock: HarborDatasetLockV1,
    pub(super) imported: Vec<crate::source::import::ImportedTask>,
}

pub(super) fn git(root: &Path, args: &[&str]) -> String {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "fixture Git {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

impl PublicationFixture {
    pub(super) fn new() -> Self {
        Self::with_labels(["a", "b"])
    }

    pub(super) fn with_labels(labels: [&str; 2]) -> Self {
        Self::with_members(&[("a", labels[0]), ("b", labels[1])], false)
    }

    pub(super) fn with_members(members: &[(&str, &str)], has_solution: bool) -> Self {
        let root = tempfile::tempdir().unwrap();
        let repository = root.path().join("repository");
        std::fs::create_dir(&repository).unwrap();
        git(&repository, &["init", "--quiet", "--object-format=sha1"]);
        for &(name, _) in members {
            let task = repository.join("tasks").join(name);
            std::fs::create_dir_all(task.join("environment")).unwrap();
            std::fs::create_dir(task.join("tests")).unwrap();
            if has_solution {
                std::fs::create_dir(task.join("solution")).unwrap();
                std::fs::write(task.join("solution/solve.sh"), b"write answer.txt 42\n").unwrap();
            }
            // This publication-only fixture skips image preparation and authors its cwd.
            std::fs::write(
                task.join("task.toml"),
                "schema_version = '1.0'\n[agent]\ntimeout_sec = 30\n[verifier]\ntimeout_sec = 30\n[environment]\ncpus = 1\nmemory_mb = 512\nallow_internet = false\nworkdir = '/testbed'\n",
            )
            .unwrap();
            std::fs::write(task.join("instruction.md"), format!("fix {name}\n")).unwrap();
            std::fs::write(task.join("environment/Dockerfile"), "FROM alpine:3.20\n").unwrap();
            std::fs::write(
                task.join("environment/fake-image.json"),
                serde_json::to_vec(&serde_json::json!({
                    "task": name, "files": { "answer.txt": "41" }
                }))
                .unwrap(),
            )
            .unwrap();
            std::fs::write(task.join("tests/test.sh"), "#!/bin/sh\n").unwrap();
            std::fs::write(
                task.join("tests/fake-expect.json"),
                br#"{"answer.txt":"42"}"#,
            )
            .unwrap();
        }
        git(&repository, &["add", "tasks"]);
        git(
            &repository,
            &[
                "-c",
                "user.name=Shortcut Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--quiet",
                "-m",
                "strict shortcut publication fixture",
            ],
        );
        let revision = git(&repository, &["rev-parse", "HEAD"]);
        let members = members
            .iter()
            .copied()
            .map(|(path, name)| {
                serde_json::json!({
                    "name": name, "git_url": TASK_URL, "git_commit_id": revision,
                    "path": format!("tasks/{path}")
                })
            })
            .collect::<Vec<_>>();
        let registry = serde_json::to_vec(&serde_json::json!([{
            "name": "shortcut-fixture", "version": "1.0", "description": "test fixture",
            "tasks": members
        }]))
        .unwrap();
        let metadata = resolve_metadata_lock(
            &registry,
            "https://example.org/shortcut/registry.git",
            &"a".repeat(40),
            "shortcut-fixture",
            "1.0",
        )
        .unwrap();
        let (lock, imported) = acquire_dataset_lock(
            metadata,
            &std::collections::HashMap::from([(
                TASK_URL.to_owned(),
                repository.to_str().unwrap().to_owned(),
            )]),
            &crate::source::import::NativeSourceAcquirer,
            HarborDatasetSourceLimits {
                bytes: 1024 * 1024,
                entries: 100,
            },
        )
        .unwrap();
        Self {
            root,
            lock,
            imported,
        }
    }

    pub(super) fn inputs(
        &self,
        run_dir: &Path,
    ) -> (
        EvalRunPlanDocument,
        BTreeMap<String, BoundHarborTask>,
        EvalRunArtifacts,
    ) {
        let names = vec!["a".to_owned(), "b".to_owned()];
        let selection = self.lock.select(&names, None).unwrap();
        let tasks = index_fixture_tasks(
            self.imported
                .iter()
                .enumerate()
                .map(|(ordinal, imported)| {
                    BoundHarborTask::bind(imported, &self.lock, &selection, ordinal as u32).unwrap()
                })
                .collect(),
        );
        let mut authored = config(&["a", "b"], &["p"], serde_json::json!({}));
        let crate::suite_integration::run_config::DatasetConfig::Harbor { lock, .. } =
            &mut authored.dataset
        else {
            unreachable!()
        };
        *lock = PathBuf::from("dataset.lock.json");
        let config_yaml = serde_yaml::to_string(&authored).unwrap().into_bytes();
        let mut resolved = authored;
        let crate::suite_integration::run_config::DatasetConfig::Harbor { lock, .. } =
            &mut resolved.dataset
        else {
            unreachable!()
        };
        *lock = std::path::absolute(run_dir.join("dataset.lock.json")).unwrap();
        let ordered = tasks.values().collect::<Vec<_>>();
        let key = EligibilityKey::for_tasks(
            resolved.sandbox.as_ref().unwrap(),
            resolved.agent.limits.wall_time_seconds,
            None,
            &ordered,
        )
        .unwrap();
        let eligibility = EligibilityDocument {
            schema: ELIGIBILITY_SCHEMA.to_owned(),
            key_sha256: key.digest().unwrap(),
            key,
            known_issues: KnownIssuesBinding {
                version: 1,
                sha256: "0".repeat(64),
                dataset: "shortcut-fixture".to_owned(),
                applies: false,
            },
            tasks: ordered
                .iter()
                .enumerate()
                .map(|(ordinal, task)| EligibilityTask {
                    task: task.manifest.name.clone(),
                    ordinal: ordinal as u32,
                    image_id: None,
                    solve: None,
                    verdict: if ordinal == 0 {
                        EligibilityVerdict::Eligible { reward: 1.0 }
                    } else {
                        EligibilityVerdict::Excluded {
                            reason: ExclusionReason::NoSolution,
                            reward: None,
                        }
                    },
                    known_issue: None,
                    program: None,
                })
                .collect(),
            counts: EligibilityCounts {
                eligible: 1,
                excluded: 1,
                excluded_unexplained: vec!["b".to_owned()],
                ..EligibilityCounts::default()
            },
            uv_unproven: Vec::new(),
            pending: Vec::new(),
            complete: true,
            program_files: Default::default(),
        };
        let plan = plan_document(resolved, &ordered).unwrap();
        let artifacts = EvalRunArtifacts {
            request_source_json: None,
            config_yaml,
            dataset_lock_json: self.lock.to_json_bytes().unwrap(),
            preflight: None,
            eligibility: Some(eligibility),
        };
        (plan, tasks, artifacts)
    }
}
