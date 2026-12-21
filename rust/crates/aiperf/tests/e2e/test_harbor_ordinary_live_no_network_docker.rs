// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordinary no-network Harbor packages through locked `eval run` SWE trials.
//! Synthetic fixtures are not SWE corpus evidence or upstream image-pin attestation.

#![cfg(target_os = "linux")]
#![allow(clippy::await_holding_lock)]

use serde_json::json;
use std::fs;

use super::test_eval_run_harbor::DOCKER_E2E_LOCK;
use super::test_harbor_ordinary_live_docker::{
    TASK_ID, assert_bash_journey, bash_mock, chat_bodies, locked_dataset, run_case, source_tree,
    write_config, write_ordinary_task,
};
use crate::common::AIPerfHarness;

#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_live_no_network_shared_scores_one_and_legitimate_zero() {
    let _docker = DOCKER_E2E_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for (content, expected) in [("written-by-tool", 1.0), ("incorrect-by-tool", 0.0)] {
        run_journey("shared", content, "graded", Some(expected), false).await;
    }
}

#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_live_no_network_separate_scores_declared_artifact() {
    let _docker = DOCKER_E2E_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    run_journey("separate", "written-by-tool", "0.75", Some(0.75), false).await;
}

#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_live_no_network_missing_reward_never_publishes_score() {
    let _docker = DOCKER_E2E_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for mode in ["shared", "separate"] {
        run_journey(mode, "written-by-tool", "missing", None, false).await;
    }
}

#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_live_no_network_malformed_reward_never_publishes_score() {
    let _docker = DOCKER_E2E_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for mode in ["shared", "separate"] {
        run_journey(mode, "written-by-tool", "\"not-a-number\"", None, false).await;
    }
}

async fn run_journey(
    mode: &str,
    content: &str,
    raw_reward: &str,
    expected: Option<f64>,
    budget_stop: bool,
) {
    let root = tempfile::tempdir().unwrap();
    let task = root.path().join("ordinary task");
    write_ordinary_task(&task, "no-network", mode, Some(raw_reward), true);
    let before = source_tree(&task);
    // /tmp is deliberately outside declared artifacts: only shared grading
    // sees the agent's private state; a separate grader must not.
    let shell = format!(
        "printf %s {content} > result.txt; printf private-agent-state > /tmp/agent-only.txt; printf ordinary-tool-done"
    );
    let harness = AIPerfHarness::new_with(bash_mock(&[&shell])).await;
    assert!(harness.mock.url.starts_with("http://127.0.0.1:"));
    let dataset = locked_dataset(&harness, root.path(), &task);
    let verify = if mode == "shared" {
        "in_place"
    } else {
        "fresh"
    };
    let config = write_config(
        root.path(),
        dataset,
        &harness.mock.url,
        verify,
        if budget_stop { 1 } else { 3 },
        240.0,
        10.0,
    );
    let ran = run_case(&harness, &config, &root.path().join("run"), TASK_ID);
    assert_eq!(source_tree(&task), before, "attempt rewrote source package");
    assert_eq!(ran.verification["sandbox"]["agent_network"], "no-network");
    assert_eq!(
        ran.verification["sandbox"]["verifier_network"],
        "no-network"
    );
    assert_eq!(
        ran.verification["sandbox"]["verify"],
        if mode == "shared" {
            "in_place"
        } else {
            "fresh_verify"
        }
    );
    assert_eq!(
        ran.row["stop"],
        if budget_stop {
            json!({"limit": {"limit": "model_calls"}})
        } else {
            json!("submitted")
        }
    );
    ran.assert_grading_inputs(
        if mode == "shared" {
            "live_environment"
        } else {
            "declared_artifacts"
        },
        content,
    );
    assert!(!ran.stdout.contains("ordinary-tool-done"));
    match expected {
        Some(reward) => ran.assert_scored(
            reward,
            if mode == "shared" {
                "in_place"
            } else {
                "artifacts"
            },
        ),
        None => {
            ran.assert_scoreless();
            assert_eq!(ran.summary["complete"], true);
            assert_eq!(ran.exit_code, 0);
            assert_eq!(ran.row["classification"]["kind"], "excluded");
            assert_eq!(ran.row["classification"]["reason"], "invalid_verifier");
            assert!(!ran.trial_dir.parent().unwrap().join("trial-1").exists());
            assert_eq!(ran.verification["verification"]["kind"], "no_reward");
            assert_eq!(
                ran.verification["verification"]["cause"],
                if raw_reward == "missing" {
                    "reward_absent"
                } else {
                    "reward_invalid"
                }
            );
        }
    }
    if budget_stop {
        let bodies = chat_bodies(&harness);
        assert_eq!(
            bodies.len(),
            1,
            "no model submit; limit still runs verifier"
        );
        assert!(ran.attempt["agent"]["submit_call"].is_null());
    } else {
        assert_bash_journey(&harness, &shell, "ordinary-tool-done");
    }
}

#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn f3_ordinary_budget_verifies_workspace_without_model_terminal() {
    let _docker = DOCKER_E2E_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    // Every model-call budget stop verifies, including legitimate zero and bad reward.
    for mode in ["shared", "separate"] {
        for (reward, content, expected) in [
            ("0.75", "written-by-tool", Some(0.75)),
            ("graded", "incorrect-by-tool", Some(0.0)),
            ("\"not-a-number\"", "written-by-tool", None),
        ] {
            run_journey(mode, content, reward, expected, true).await;
        }
    }
}

#[tokio::test]
async fn ordinary_live_healthchecks_reach_image_preparation_without_host_execution() {
    use std::os::unix::fs::PermissionsExt;
    for environment in ["environment", "verifier.environment"] {
        let root = tempfile::tempdir().unwrap();
        let task = root.path().join("healthcheck task");
        write_ordinary_task(&task, "no-network", "separate", Some("1"), false);
        let marker = root.path().join("healthcheck-must-not-run");
        let script = format!("printf healthcheck-executed > '{}'", marker.display());
        let prefix = if environment == "verifier.environment" {
            "\n[verifier.environment]\nnetwork = \"no-network\"\nworkdir = \"/testbed\"\n"
        } else {
            ""
        };
        let path = task.join("task.toml");
        let manifest = fs::read_to_string(&path).unwrap();
        fs::write(path, format!("{manifest}{prefix}\n[{environment}.healthcheck]\ncommand = [\"/bin/sh\", \"-c\", {}]\ntimeout_sec = 1\nretries = 1\n", json!(script))).unwrap();
        let harness = AIPerfHarness::new_with(bash_mock(&["true"])).await;
        let dataset = locked_dataset(&harness, root.path(), &task);
        let config = write_config(
            root.path(),
            dataset,
            &harness.mock.url,
            "fresh",
            1,
            240.0,
            10.0,
        );
        let bin = root.path().join("bin");
        fs::create_dir(&bin).unwrap();
        let docker = bin.join("docker");
        let ledger = root.path().join("docker-called");
        fs::write(
            &docker,
            "#!/bin/sh\nprintf docker-called > \"$AIPERF_TEST_DOCKER_LEDGER\"\nexit 91\n",
        )
        .unwrap();
        fs::set_permissions(&docker, fs::Permissions::from_mode(0o755)).unwrap();
        let path_env = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
        let run_dir = root.path().join("run");
        let result = harness.run_no_server_env(
            &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
            &[
                ("PATH", &path_env),
                ("AIPERF_TEST_DOCKER_LEDGER", ledger.to_str().unwrap()),
            ],
        );
        assert!(!result.success());
        assert!(result.stdout.is_empty());
        assert!(
            !result
                .stderr
                .contains("environment.healthcheck is not supported"),
            "{}",
            result.stderr
        );
        assert!(chat_bodies(&harness).is_empty());
        assert!(
            ledger.exists(),
            "admitted healthchecks must reach native image preparation"
        );
        assert!(
            !marker.exists(),
            "authored healthcheck must not be run on the host"
        );
    }
}

#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_live_readiness_runs_before_agent_and_fresh_verifier() {
    let _docker = DOCKER_E2E_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let root = tempfile::tempdir().unwrap();
    let task = root.path().join("readiness task");
    write_ordinary_task(&task, "no-network", "separate", Some("1"), true);
    let manifest = fs::read_to_string(task.join("task.toml")).unwrap();
    fs::write(task.join("task.toml"), format!("{manifest}\n[environment.healthcheck]\ncommand = ['/bin/sh', '-c', 'printf ready > /tmp/aiperf-ready']\nretries = 1\ntimeout_sec = 3\n[verifier.environment]\nnetwork = 'no-network'\nworkdir = '/testbed'\n[verifier.environment.healthcheck]\ncommand = ['/bin/sh', '-c', 'printf verifier-ready > /tmp/aiperf-verifier-ready']\nretries = 1\ntimeout_sec = 3\n")).unwrap();
    let verifier = fs::read(task.join("tests/test.sh")).unwrap();
    let mut with_readiness = b"test -f /tmp/aiperf-verifier-ready || exit 73\n".to_vec();
    with_readiness.extend(verifier);
    fs::write(task.join("tests/test.sh"), with_readiness).unwrap();
    let shell = "test -f /tmp/aiperf-ready && printf written-by-tool > result.txt; printf ordinary-tool-done";
    let harness = AIPerfHarness::new_with(bash_mock(&[shell])).await;
    let dataset = locked_dataset(&harness, root.path(), &task);
    let config = write_config(
        root.path(),
        dataset,
        &harness.mock.url,
        "fresh",
        3,
        240.0,
        10.0,
    );
    let ran = run_case(&harness, &config, &root.path().join("run"), TASK_ID);
    // A separate verifier selects the declared-artifact strategy, so the
    // verifier consumes the captured /testbed/result.txt rather than a patch.
    ran.assert_scored(1.0, "artifacts");
    ran.assert_grading_inputs("declared_artifacts", "written-by-tool");
    assert_bash_journey(&harness, shell, "ordinary-tool-done");
}

#[tokio::test]
async fn ordinary_live_verifier_collect_hook_is_refused_before_model_or_artifacts() {
    let root = tempfile::tempdir().unwrap();
    let task = root.path().join("hook task");
    write_ordinary_task(&task, "no-network", "separate", Some("1"), false);
    let manifest = fs::read_to_string(task.join("task.toml")).unwrap();
    fs::write(task.join("task.toml"), format!("{manifest}\n[[verifier.collect]]\ncommand = [\"/bin/sh\", \"-c\", \"exit 7\"]\ntimeout_sec = 1\n")).unwrap();
    let harness = AIPerfHarness::new_with(bash_mock(&["true"])).await;
    let dataset = locked_dataset(&harness, root.path(), &task);
    let config = write_config(
        root.path(),
        dataset,
        &harness.mock.url,
        "fresh",
        1,
        240.0,
        10.0,
    );
    let run_dir = root.path().join("run");
    let result = harness.run_no_server(&format!(
        "eval run '{}' -o '{}'",
        config.display(),
        run_dir.display()
    ));
    assert!(!result.success());
    assert!(result.stdout.is_empty());
    assert!(
        result.stderr.contains("verifier.collect"),
        "{}",
        result.stderr
    );
    assert!(chat_bodies(&harness).is_empty());
    assert!(
        !run_dir.exists(),
        "hook refusal must precede execution artifacts"
    );
}

#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_budget_nonzero_verifier_exit_is_scoreless() {
    let _docker = DOCKER_E2E_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let root = tempfile::tempdir().unwrap();
    let task = root.path().join("hook task");
    write_ordinary_task(&task, "no-network", "separate", Some("1"), false);
    fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 7\n").unwrap();
    let harness =
        AIPerfHarness::new_with(bash_mock(&["printf written-by-tool > result.txt"])).await;
    let dataset = locked_dataset(&harness, root.path(), &task);
    let config = write_config(
        root.path(),
        dataset,
        &harness.mock.url,
        "fresh",
        1,
        240.0,
        10.0,
    );
    let ran = run_case(&harness, &config, &root.path().join("run"), TASK_ID);
    ran.assert_scoreless();
    assert_eq!(ran.row["stop"], json!({"limit": {"limit": "model_calls"}}));
    assert!(!ran.trial_dir.parent().unwrap().join("trial-1").exists());
    assert_eq!(ran.verification["verification"]["kind"], "no_reward");
    assert_eq!(ran.verification["verification"]["cause"], "reward_absent");
    assert_eq!(ran.verification["verification"]["exit_status"], 7);
    assert_eq!(ran.row["classification"]["kind"], "excluded");
    assert_eq!(ran.row["classification"]["reason"], "invalid_verifier");
    assert_eq!(ran.summary["complete"], true);
    assert_eq!(ran.exit_code, 0);
    assert_eq!(chat_bodies(&harness).len(), 1);
}
