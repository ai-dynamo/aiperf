// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed visibility producer through persisted suite plans to shareable artifacts.

use std::fs;
use std::path::Path;

use crate::capture::run_config::{DatasetConfig, DatasetVisibility, EvalRunConfig};
use crate::runs::export::harbor::{HarborExportError, export_harbor};
use crate::runs::reporting::{CompareArgs, compare_runs, write_report};
use crate::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask, comparability_key};
use serde_json::json;

const TASKS: [&str; 3] = ["org__repo-1", "other__repo-2", "third__repo-3"];
// Independently calculated HMAC-SHA256([0x42; 32], task)[..16 hex].
const HASHES: [&str; 3] = ["251c659bfa24d15b", "25cc516e32c4aeda", "b008e6b93b82c678"];

// Stands in for the catalog entry that supplies the visibility marking.
struct CatalogEntryDouble {
    visibility: DatasetVisibility,
}

fn config(visibility: Option<DatasetVisibility>) -> EvalRunConfig {
    let mut value = json!({
        "schema": "aiperf.eval/1",
        "dataset": {
            "kind": "harbor", "lock": "dataset.lock.json",
            "max_source_bytes": 1048576, "max_source_entries": 100,
            "tasks": TASKS
        },
        "endpoint_profiles": {"default": {
            "urls": ["http://canary.invalid:8000/v1"], "model": "private-model-canary",
            "streaming": true
        }},
        "agent": {"kind": "native", "preset": "aiperf-shell-v1",
            "sampling": {"temperature": 0.0, "max_output_tokens": 8}},
        "sandbox": {},
        "run": {}
    });
    if let Some(visibility) = visibility {
        value["dataset"]["visibility"] = serde_json::to_value(visibility).unwrap();
    }
    let config: EvalRunConfig = serde_json::from_value(value).unwrap();
    config.validate().unwrap();
    config
}

fn plan(visibility: Option<DatasetVisibility>) -> EvalRunPlanDocument {
    let config = config(visibility);
    let lock = "ab".repeat(32);
    let selection = "cd".repeat(32);
    let definition = "ef".repeat(32);
    let key = comparability_key(&config, &lock, &selection, &definition, None, "test").unwrap();
    EvalRunPlanDocument {
        schema: "aiperf.eval/1".to_owned(),
        kind: crate::runs::run_plan::classification::SCHEDULED_PLAN_KIND.to_owned(),
        config,
        lock_sha256: lock,
        selection_sha256: selection,
        tasks: TASKS
            .iter()
            .enumerate()
            .map(|(ordinal, name)| PlannedTask {
                name: (*name).to_owned(),
                ordinal: ordinal as u32,
                harbor_sha256: "00".repeat(32),
                source_digest: "01".repeat(32),
                normalized_package_digest: "02".repeat(32),
            })
            .collect(),
        agent_definition_digest: definition,
        aiperf: "test".to_owned(),
        image_ledger_sha256: None,
        verifier_version: None,
        comparability_key: key,
        token_source: None,
        timing_comparability_key: None,
        environment: None,
        report_hash_key: "42".repeat(32),
        eligibility_task_timing: None,
        eligibility_program_timing: None,
    }
}

fn write_run(dir: &Path, plan: &EvalRunPlanDocument, asymmetric: bool) {
    fs::create_dir(dir).unwrap();
    fs::write(dir.join("plan.json"), serde_json::to_vec(plan).unwrap()).unwrap();
    let execution_ids = crate::model::wire::task::identity::execution_task_ids(
        plan.tasks
            .iter()
            .map(|task| (task.name.as_str(), task.ordinal)),
    );
    let rows: Vec<_> = execution_ids
        .iter()
        .enumerate()
        .map(|(index, task)| {
            let classification = if index == 1 {
                json!({"kind": "unscored", "reason": "no_verifier_input"})
            } else {
                json!({"kind": "scored", "passed": !(asymmetric && index == 0), "authority": "aiperf_verified"})
            };
            if asymmetric && index == 2 {
                json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "default",
                "task_id": task, "repetition_index": 0, "status": "not_finished"})
            } else {
                json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "default",
                "task_id": task, "repetition_index": 0, "status": "finished",
                "classification": classification, "reward": if index == 1 {None} else if asymmetric && index == 0 {Some(0.0)} else {Some(1.0)}})
            }
        })
        .collect();
    let text = rows
        .iter()
        .map(|row| serde_json::to_string(row).unwrap() + "\n")
        .collect::<String>();
    fs::write(dir.join("results.jsonl"), text).unwrap();
}

#[test]
fn harbor_visibility_does_not_change_comparability_or_old_private_plan_digest() {
    let private = plan(None);
    let explicit_private = plan(Some(DatasetVisibility::Private));
    let public = plan(Some(DatasetVisibility::Public));
    assert_eq!(private.comparability_key, public.comparability_key);
    assert_eq!(
        private.digest().unwrap(),
        explicit_private.digest().unwrap()
    );
    assert_ne!(
        private.digest().unwrap(),
        public.digest().unwrap(),
        "disclosure remains journal-bound"
    );
    let old_wire = serde_json::to_value(&private).unwrap();
    assert!(old_wire["config"]["dataset"].get("visibility").is_none());
    let decoded: EvalRunPlanDocument = serde_json::from_value(old_wire.clone()).unwrap();
    assert_eq!(serde_json::to_value(&decoded).unwrap(), old_wire);
    assert_eq!(decoded.digest().unwrap(), private.digest().unwrap());
}

#[test]
fn harbor_visibility_producer_controls_report_and_export() {
    let temp = tempfile::tempdir().unwrap();
    for (index, visibility) in [
        None,
        Some(DatasetVisibility::Private),
        Some(DatasetVisibility::Public),
    ]
    .into_iter()
    .enumerate()
    {
        let mut plan = plan(None);
        if let Some(visibility) = visibility {
            let entry = CatalogEntryDouble { visibility };
            let DatasetConfig::Harbor { visibility, .. } = &mut plan.config.dataset else {
                unreachable!()
            };
            *visibility = entry.visibility;
        }
        let dir = temp.path().join(index.to_string());
        write_run(&dir, &plan, false);
        write_report(&dir).unwrap();
        let is_public = visibility == Some(DatasetVisibility::Public);
        for name in ["report.json", "report.md"] {
            let text = fs::read_to_string(dir.join(name)).unwrap();
            for task in TASKS {
                if name == "report.json" || task == TASKS[1] || !is_public {
                    assert_eq!(text.contains(task), is_public, "{name}: {task}");
                }
            }
            // The repository label is a Markdown table cell, where `md_cell`
            // backslash-escapes `_` so a leading/trailing run cannot italicise;
            // the rendered text is still `org__repo`. `report.json` carries the
            // raw label.
            let repo_label = if name == "report.md" {
                "org\\_\\_repo"
            } else {
                "org__repo"
            };
            assert_eq!(
                text.contains(repo_label),
                is_public,
                "repository disclosure: {name}"
            );
            if !is_public {
                assert!(
                    text.contains(HASHES[1]),
                    "unscored identity is hashed: {name}"
                );
            }
            assert!(!text.contains("canary.invalid"));
            assert!(!text.contains("private-model-canary"));
        }
        if is_public {
            let export = export_harbor(&dir, None).unwrap();
            assert_eq!(export.jobs, 1);
            assert_eq!(export.trials, 3);
            for task in TASKS {
                let path = export
                    .output_path
                    .join("default")
                    .join(format!("{task}__rep-0"))
                    .join("result.json");
                let bytes = fs::read_to_string(path).unwrap();
                assert!(
                    bytes.contains(task),
                    "public export retains the raw identity"
                );
                assert!(!bytes.contains("canary.invalid"));
                assert!(!bytes.contains("private-model-canary"));
            }
        } else {
            assert!(matches!(
                export_harbor(&dir, None),
                Err(HarborExportError::PrivateIdentity(3))
            ));
            assert!(
                !dir.join("exports").exists(),
                "private refusal is pre-write"
            );
        }
    }
}

#[test]
fn harbor_same_name_members_export_authored_names_under_distinct_execution_paths() {
    let temp = tempfile::tempdir().unwrap();
    for visibility in [DatasetVisibility::Private, DatasetVisibility::Public] {
        let mut plan = plan(Some(visibility));
        plan.tasks[1].name = TASKS[0].to_owned();
        for (task, (ordinal, checksum)) in plan.tasks.iter_mut().zip([
            (42, "11".repeat(32)),
            (7, "22".repeat(32)),
            (901, "33".repeat(32)),
        ]) {
            task.ordinal = ordinal;
            task.harbor_sha256 = checksum;
        }
        let DatasetConfig::Harbor { tasks, .. } = &mut plan.config.dataset else {
            unreachable!()
        };
        *tasks = vec![TASKS[0].to_owned(), TASKS[2].to_owned()];
        let dir = temp
            .path()
            .join(if visibility == DatasetVisibility::Public {
                "public"
            } else {
                "private"
            });
        write_run(&dir, &plan, false);
        let data = crate::runs::reporting::reader::read_run_dir(&dir).unwrap();
        assert_eq!(data.profiles["default"].tasks.len(), 3);
        assert_eq!(
            data.plan.task_ids,
            [
                "org__repo-1.00000007",
                "org__repo-1.00000042",
                "third__repo-3.00000901"
            ]
        );
        write_report(&dir).unwrap();
        if visibility == DatasetVisibility::Private {
            assert!(matches!(
                export_harbor(&dir, None),
                Err(HarborExportError::PrivateIdentity(3))
            ));
            assert!(!dir.join("exports").exists());
            for name in ["report.json", "report.md"] {
                let text = fs::read_to_string(dir.join(name)).unwrap();
                assert!(!text.contains("org__repo"));
                assert!(!text.contains("third__repo"));
            }
            continue;
        }
        let export = export_harbor(&dir, None).unwrap();
        assert_eq!(export.trials, 3);
        let mut trial_ids = std::collections::BTreeSet::new();
        for (execution_id, authored_name, checksum, reward) in [
            ("org__repo-1.00000042", TASKS[0], "11".repeat(32), Some(1.0)),
            ("org__repo-1.00000007", TASKS[0], "22".repeat(32), None),
            (
                "third__repo-3.00000901",
                TASKS[2],
                "33".repeat(32),
                Some(1.0),
            ),
        ] {
            let path = export
                .output_path
                .join("default")
                .join(format!("{execution_id}__rep-0/result.json"));
            let bytes = fs::read(path).unwrap();
            let trial =
                crate::model::core::harbor_format::read_trial_result(bytes.as_slice()).unwrap();
            assert_eq!(trial.task_name, authored_name);
            assert_eq!(trial.config.task.name.as_deref(), Some(authored_name));
            let crate::model::core::harbor_format::HarborTaskId::Package(package) = trial.task_id
            else {
                panic!("expected a package identity")
            };
            assert_eq!(package.name, authored_name);
            assert_eq!(trial.task_checksum, checksum);
            assert_eq!(trial.trial_name, format!("{execution_id}__rep-0"));
            assert!(trial_ids.insert(trial.id));
            assert_eq!(
                trial
                    .verifier_result
                    .and_then(|result| result.rewards)
                    .and_then(|rewards| rewards.get("reward").copied())
                    .map(|reward| reward.get()),
                reward
            );
        }
        assert!(
            !export
                .output_path
                .join("default/org__repo-1__rep-0")
                .exists()
        );
    }
}

fn add_arm_only_task(plan: &mut EvalRunPlanDocument) {
    let DatasetConfig::Harbor { tasks, .. } = &mut plan.config.dataset else {
        unreachable!()
    };
    tasks.push("secret__hidden-9".to_owned());
    let mut task = plan.tasks[0].clone();
    task.name = "secret__hidden-9".to_owned();
    task.ordinal = plan.tasks.len() as u32;
    plan.tasks.push(task);
    plan.selection_sha256 = "ce".repeat(32);
    plan.comparability_key = comparability_key(
        &plan.config,
        &plan.lock_sha256,
        &plan.selection_sha256,
        &plan.agent_definition_digest,
        None,
        &plan.aiperf,
    )
    .unwrap();
    plan.config.validate().unwrap();
}

#[test]
fn harbor_visibility_compare_arm_only_tasks_requires_both_arms_public() {
    let temp = tempfile::tempdir().unwrap();
    let markings = [
        None,
        Some(DatasetVisibility::Private),
        Some(DatasetVisibility::Public),
    ];
    for (a, marking_a) in markings.iter().enumerate() {
        for (b, marking_b) in markings.iter().enumerate() {
            for mirror in [false, true] {
                let mut plan_a = plan(*marking_a);
                let mut plan_b = plan(*marking_b);
                plan_b.report_hash_key = "24".repeat(32);
                // Cover B-only membership, which requires the union's B half,
                // and its A-only mirror under an explicit selection waiver.
                add_arm_only_task(if mirror { &mut plan_a } else { &mut plan_b });
                let dir_a = temp.path().join(format!("a-{a}-{b}-{mirror}"));
                let dir_b = temp.path().join(format!("b-{a}-{b}-{mirror}"));
                write_run(&dir_a, &plan_a, false);
                write_run(&dir_b, &plan_b, true);
                let document = compare_runs(&CompareArgs {
                    dir_a,
                    dir_b: Some(dir_b),
                    profile_a: None,
                    profile_b: None,
                    tolerance: None,
                    allow_diff: vec![
                        "selection_sha256".to_owned(),
                        "comparability_key".to_owned(),
                    ],
                })
                .unwrap();
                let both_public = *marking_a == Some(DatasetVisibility::Public)
                    && *marking_b == Some(DatasetVisibility::Public);
                for text in [
                    serde_json::to_string(&document).unwrap(),
                    crate::model::report::compare::render_text(&document),
                ] {
                    let case = format!("arms {a}/{b}, A-only {mirror}");
                    assert_eq!(
                        text.contains("secret__hidden-9"),
                        both_public,
                        "{case}: raw id"
                    );
                    assert_eq!(
                        text.contains("secret__hidden"),
                        both_public,
                        "{case}: identity prefix"
                    );
                    // Independent stdlib HMAC oracles for the A and B keys.
                    assert_eq!(
                        text.contains("c80a687842ee5b15"),
                        !both_public,
                        "{case}: A-key hash"
                    );
                    assert!(
                        !text.contains("bb3196e48f8de3fb"),
                        "{case}: B-key hash must not print"
                    );
                }
            }
        }
    }
}

#[test]
fn harbor_visibility_compare_requires_both_arms_public() {
    let temp = tempfile::tempdir().unwrap();
    let markings = [
        None,
        Some(DatasetVisibility::Private),
        Some(DatasetVisibility::Public),
    ];
    for (a, marking_a) in markings.iter().enumerate() {
        for (b, marking_b) in markings.iter().enumerate() {
            let dir_a = temp.path().join(format!("a-{a}-{b}"));
            let dir_b = temp.path().join(format!("b-{a}-{b}"));
            write_run(&dir_a, &plan(*marking_a), false);
            let mut plan_b = plan(*marking_b);
            plan_b.report_hash_key = "24".repeat(32);
            write_run(&dir_b, &plan_b, true);
            let document = compare_runs(&CompareArgs {
                dir_a,
                dir_b: Some(dir_b),
                profile_a: None,
                profile_b: None,
                tolerance: None,
                allow_diff: Vec::new(),
            })
            .unwrap();
            let text = serde_json::to_string(&document).unwrap();
            let public = *marking_a == Some(DatasetVisibility::Public)
                && *marking_b == Some(DatasetVisibility::Public);
            for task in TASKS {
                assert_eq!(text.contains(task), public, "arms {a}/{b}: {task}");
            }
            for hash in HASHES {
                assert_eq!(
                    text.contains(hash),
                    !public,
                    "run-A keyed hash in arms {a}/{b}"
                );
            }
        }
    }
}
