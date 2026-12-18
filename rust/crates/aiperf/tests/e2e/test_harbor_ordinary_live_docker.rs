// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordinary Harbor fixtures through `eval run`, a test-built Git lock and SWE ToolLoop.
//! Canonical Docker acceptance proofs are Linux-scoped; authoring helpers are portable.
//! Synthetic content is not corpus evidence or upstream image-pin attestation.
//! Set `AIPERF_EVAL_MATERIAL_ROOT` to a private daemon-shared directory when needed.

#![allow(clippy::await_holding_lock)]

use std::{
    fs,
    path::{Path, PathBuf},
};

use aiperf_mock_server::MockServerConfig;
use serde_json::{Value, json};
#[cfg(target_os = "linux")]
use sha2::{Digest, Sha256};
#[cfg(target_os = "linux")]
use std::collections::BTreeMap;

#[cfg(target_os = "linux")]
use super::test_eval_run_harbor::{DOCKER_E2E_LOCK, commit_repository, copy_tree};
use crate::common::AIPerfHarness;
#[cfg(target_os = "linux")]
use crate::git_fixture::git;

#[cfg(target_os = "linux")]
pub(super) const TASK_ID: &str = "ordinary-live";
#[cfg(target_os = "linux")]
pub(super) const TASK_URL: &str = "https://example.invalid/ordinary-live-tasks.git";
#[cfg(target_os = "linux")]
pub(super) const DOCKERFILE: &str = "FROM alpine:3.20\nRUN apk add --no-cache git patch && mkdir -p /testbed /logs/verifier && chmod 0777 /logs/verifier\nWORKDIR /testbed\nRUN touch result.txt && git init -q && git add result.txt && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base\n";

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_live_cli_preserves_package_and_verifier_owned_one_and_zero_lineage() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let root = tempfile::tempdir().unwrap();
    let task = root.path().join("ordinary task");
    write_ordinary_task(&task, "public", "shared", None, false);
    let before = source_tree(&task);
    for (index, content, reward) in [(0, "written-by-tool", 1.0), (1, "incorrect-by-tool", 0.0)] {
        let shell = format!("printf %s {content} > result.txt; printf ordinary-tool-done");
        let harness = AIPerfHarness::new_with(bash_mock(&[&shell])).await;
        let case = root.path().join(format!("case-{index}"));
        fs::create_dir(&case).unwrap();
        let dataset = locked_dataset(&harness, &case, &task);
        let config = write_config(
            &case,
            dataset,
            &harness.mock.url,
            "in_place",
            3,
            240.0,
            10.0,
        );
        let ran = run_case(&harness, &config, &case.join("run"), TASK_ID);
        ran.assert_scored(reward, "in_place");
        assert_eq!(ran.verification["sandbox"]["agent_network"], "public");
        assert_eq!(ran.verification["sandbox"]["verifier_network"], "public");
        ran.assert_grading_inputs("live_environment", content);
        assert_eq!(
            fs::read_to_string(ran.trial_dir.join("verify-0/stdout.txt")).unwrap(),
            format!(
                "verifier graded reward={}\n",
                if reward == 1.0 { 1 } else { 0 }
            )
        );
        assert_eq!(
            fs::read(ran.trial_dir.join("verify-0/stderr.txt")).unwrap(),
            b"verifier diagnostic on stderr\n"
        );
        assert_bash_journey(&harness, &shell, "ordinary-tool-done");
        assert_eq!(
            source_tree(&task),
            before,
            "execution changed immutable source"
        );
        assert!(!ran.stdout.contains("ordinary-tool-done"));
        assert!(!ran.stdout.contains("written-by-tool"));
    }
}

/// FIFO readers cannot all become ready if command lifetimes are serialized.
/// Only the fixture's out-of-band observer releases them, after checking the
/// model-visible pool refusal and poll. No throughput or startup-time bound is
/// used as a concurrency oracle; the attempt wall budget is the failure bound.
#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_live_shell_same_turn_commands_overlap_and_keep_payloads_isolated() {
    use crate::common::MockServer;
    use aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS;
    use axum::{Json, http::header, routing::post};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Proof {
        requests: Vec<Value>,
        poll: String,
        payloads: BTreeMap<String, String>,
        summary_issued: bool,
    }

    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(MAX_PARALLEL_TOOL_CALLS, 4);
    for preset in ["aiperf-shell-v1", "aiperf-shell-editor-v1"] {
        let root = tempfile::tempdir().unwrap();
        let task = root.path().join("ordinary task");
        write_ordinary_task(&task, "public", "shared", None, false);
        let commands: Vec<_> = (0..MAX_PARALLEL_TOOL_CALLS)
            .map(|i| format!(
                "set -eu\nread start ignored < /proc/uptime\nprintf '%s\\n' \"$start\" > /tmp/parallel-start-{i}\nmkfifo /tmp/parallel-gate-{i} /tmp/parallel-done-{i}\nprintf 'READY-{i}:%s\\n' \"$(hostname)\"\nread release < /tmp/parallel-gate-{i}\ntest \"$release\" = release\nread end ignored < /proc/uptime\nprintf '%s\\n' \"$end\" > /tmp/parallel-end-{i}\nprintf 'END-{i}\\n'\nprintf 'done\\n' > /tmp/parallel-done-{i}\n"
            ))
            .collect();
        let proof = Arc::new(Mutex::new(Proof::default()));
        let seen = proof.clone();
        let scripted_commands = commands.clone();
        let mock = MockServer::start_with_router(bash_mock(&[]), move |router, _| {
            router.route("/parallel/v1/chat/completions", post(move |Json(body): Json<Value>| {
                let seen = seen.clone();
                let commands = scripted_commands.clone();
                async move {
                    let mut proof = seen.lock().unwrap();
                    let turn = proof.requests.len();
                    proof.requests.push(body.clone());
                    let tool = body["messages"].as_array().unwrap().iter().rev()
                        .find(|message| message["role"] == "tool");
                    let content = tool.and_then(|message| message["content"].as_str()).unwrap_or("");
                    let next = if turn == 0 {
                        commands.iter().enumerate().map(|(i, command)| {
                            call(i, &format!("parallel-{i}"), "bash", json!({"command": command, "duration": AUTHORED_WINDOW}))
                        }).collect()
                    } else if turn == 1 {
                        vec![call(0, "overflow", "bash", json!({"command": "touch /tmp/parallel-overflow-launched"}))]
                    } else if turn == 2 {
                        assert!(content.contains("The concurrent command limit is reached; the requested command was NOT launched. Use bash_poll to observe the running commands first."), "{content}");
                        vec![call(0, "poll-2", "bash_poll", json!({}))]
                    } else if proof.poll.is_empty() {
                        if (0..MAX_PARALLEL_TOOL_CALLS).all(|i| content.contains(&format!("READY-{i}:"))) {
                            assert_eq!(content.matches("[command ").count(), MAX_PARALLEL_TOOL_CALLS, "{content}");
                            assert!(!content.contains("END-"), "a gate was released early: {content}");
                            let hostname = content.lines().find_map(|line| line.strip_prefix("READY-0:")).unwrap();
                            assert_eq!(hostname.len(), 12);
                            assert!(hostname.bytes().all(|byte| byte.is_ascii_hexdigit()));
                            let identity = docker(&["inspect", "--format", "{{.Id}}", hostname]);
                            let identity = identity.trim();
                            assert_eq!(identity.len(), 64);
                            assert!(identity.starts_with(hostname));
                            // The real container still has every start and NO end.
                            // Capture the staged bytes before releasing any reader.
                            let hashes = docker(&["exec", identity, "/bin/sh", "-ec", "for i in 0 1 2 3; do test -f /tmp/parallel-start-$i; test ! -e /tmp/parallel-end-$i; done; test ! -e /tmp/parallel-overflow-launched; sha256sum /tmp/aiperf-staged-payload-*"]);
                            for line in hashes.lines() {
                                let (hash, path) = line.split_once("  ").unwrap();
                                assert!(proof.payloads.insert(path.to_owned(), hash.to_owned()).is_none());
                            }
                            assert_eq!(proof.payloads.len(), MAX_PARALLEL_TOOL_CALLS);
                            proof.poll = content.to_owned();
                            println!("REAL-CONTAINER {identity}\n{content}\nSTAGED PAYLOADS\n{hashes}");
                            // The acknowledgments establish every end file exists
                            // before the next model turn asks for the final report.
                            docker(&["exec", identity, "/bin/sh", "-ec", "for i in 0 1 2 3; do printf 'release\\n' > /tmp/parallel-gate-$i; done; for i in 0 1 2 3; do read ack < /tmp/parallel-done-$i; test \"$ack\" = done; done"]);
                        }
                        vec![call(0, &format!("poll-{turn}"), "bash_poll", json!({}))]
                    } else if !proof.summary_issued {
                        proof.summary_issued = true;
                        vec![call(0, "summary", "bash", json!({"command": "set -eu; for i in 0 1 2 3; do printf 'INTERVAL-%s ' \"$i\"; tr '\\n' ' ' < /tmp/parallel-start-$i; cat /tmp/parallel-end-$i; done; test ! -e /tmp/parallel-overflow-launched; printf written-by-tool > result.txt", "duration": AUTHORED_WINDOW}))]
                    } else {
                        vec![call(0, &format!("submit-{turn}"), "submit", json!({}))]
                    };
                    ([(header::CONTENT_TYPE, "text/event-stream")], calls_sse(next))
                }
            }))
        });
        let harness = AIPerfHarness {
            mock,
            artifact_dir: tempfile::tempdir().unwrap(),
        };
        let dataset = locked_dataset(&harness, root.path(), &task);
        let config = write_config_with_concurrency(
            root.path(),
            dataset,
            &format!("{}/parallel", harness.mock.url),
            "in_place",
            ConfigNumbers {
                model_calls: 32,
                wall: 240.0,
                command_timeout: 2.0,
                // The overlap proof must author the policy explicitly: the
                // default is one, which is the reference-comparable serial
                // configuration.
                max_parallel_tool_calls: Some(MAX_PARALLEL_TOOL_CALLS as u32),
            },
        );
        let mut authored = read_json(&config);
        authored["agent"]["preset"] = json!(preset);
        fs::write(&config, serde_json::to_vec_pretty(&authored).unwrap()).unwrap();
        let ran = run_case(&harness, &config, &root.path().join("run"), TASK_ID);
        println!(
            "{preset} CLI exit={}\n{}\n{}",
            ran.exit_code, ran.stdout, ran.stderr
        );
        if std::env::var_os("AIPERF_PARALLEL_PROOF_RETAIN").is_some() {
            println!("retained real-Docker artifacts: {}", root.keep().display());
        }
        ran.assert_scored(1.0, "in_place");
        ran.assert_grading_inputs("live_environment", "written-by-tool");
        let proof = proof.lock().unwrap();
        assert!(!proof.poll.is_empty(), "never observed all live commands");
        let messages = proof.requests[1]["messages"].as_array().unwrap();
        let batch = messages
            .iter()
            .find_map(|message| message["tool_calls"].as_array())
            .unwrap();
        assert_eq!(
            batch.len(),
            MAX_PARALLEL_TOOL_CALLS,
            "not ONE assistant turn"
        );
        let trajectory = ran.trajectory();
        for (i, command) in commands.iter().enumerate() {
            let id = format!("parallel-{i}");
            assert_eq!(batch[i]["id"], id);
            let planned: Vec<_> = trajectory
                .iter()
                .filter(|row| row["event"]["tool_call_planned"]["call_id"] == id)
                .collect();
            assert_eq!(planned.len(), 1);
            let path = format!(
                "/tmp/aiperf-staged-payload-{}",
                planned[0]["seq"].as_u64().unwrap()
            );
            assert_eq!(
                proof.payloads.get(&path),
                Some(&format!("{:x}", Sha256::digest(command.as_bytes()))),
                "{path}"
            );
        }
        let overflow: Vec<_> = trajectory
            .iter()
            .filter_map(|row| row["event"].get("tool_call_completed"))
            .filter(|event| event["call_id"] == "overflow")
            .collect();
        assert_eq!(overflow.len(), 1);
        assert_eq!(
            overflow[0]["termination"],
            json!({"denied": {"reason": "command_active"}})
        );
        let summary = proof
            .requests
            .iter()
            .flat_map(|body| body["messages"].as_array().unwrap())
            .find(|message| message["role"] == "tool" && message["tool_call_id"] == "summary")
            .unwrap();
        let content = summary["content"].as_str().unwrap();
        let intervals: Vec<_> = content
            .lines()
            .filter(|line| line.starts_with("INTERVAL-"))
            .map(|line| {
                let fields: Vec<_> = line.split_whitespace().collect();
                (
                    fields[1].parse::<f64>().unwrap(),
                    fields[2].parse::<f64>().unwrap(),
                )
            })
            .collect();
        assert_eq!(intervals.len(), MAX_PARALLEL_TOOL_CALLS, "{content}");
        let latest_start = intervals
            .iter()
            .map(|(start, _)| *start)
            .fold(f64::NEG_INFINITY, f64::max);
        let earliest_end = intervals
            .iter()
            .map(|(_, end)| *end)
            .fold(f64::INFINITY, f64::min);
        assert!(
            latest_start < earliest_end,
            "real command intervals do not intersect: {intervals:?}"
        );
        println!(
            "{preset} REAL OVERLAP: {intervals:?}; common interval [{latest_start}, {earliest_end}]; overflow={}; raw summary={content}",
            overflow[0]["termination"]
        );
    }
}

/// The serial policy is deliberately absent from authoring. A FIFO holds the
/// first command live across the same-turn refusal; the observer proves no
/// refused payload was staged before releasing it. The same script also drives
/// native profile's SandboxToolDispatcher, including an explicit four-way case.
#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_live_shell_serial_default_and_profile_sandbox_policy_proof() {
    use crate::common::{DEFAULT_MODEL, MockServer};
    use aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS;
    use axum::{Json, http::header, routing::post};
    use std::sync::{Arc, Mutex};

    const DENIAL: &str = "The concurrent command limit is reached; the requested command was NOT launched. Use bash_poll to observe the running commands first.";
    const EMPTY: &str = "There is no running command to poll.";

    #[derive(Default)]
    struct Proof {
        requests: Vec<Value>,
        refused: bool,
        released: bool,
        terminal: String,
        empty: String,
        summary: String,
        payloads: BTreeMap<String, String>,
    }

    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for (profile, parallel) in [(false, false), (true, false), (true, true)] {
        for preset in ["aiperf-shell-v1", "aiperf-shell-editor-v1"] {
            let route = if profile {
                "profile/SandboxToolDispatcher"
            } else {
                "eval/TaskToolDispatcher"
            };
            let count = if parallel { MAX_PARALLEL_TOOL_CALLS } else { 1 };
            let commands: Vec<_> = (0..count).map(|i| format!(
                "set -eu\nread start ignored < /proc/uptime\nprintf '%s\\n' \"$start\" > /tmp/policy-start-{i}\nmkfifo /tmp/policy-gate-{i} /tmp/policy-done-{i}\nprintf 'READY-{i}:%s\\n' \"$(hostname)\"\nread release < /tmp/policy-gate-{i}\ntest \"$release\" = release\nread end ignored < /proc/uptime\nprintf '%s\\n' \"$end\" > /tmp/policy-end-{i}\nprintf 'END-{i}\\n'\nprintf 'done\\n' > /tmp/policy-done-{i}\n"
            )).collect();
            let proof = Arc::new(Mutex::new(Proof::default()));
            let seen = proof.clone();
            let scripted_commands = commands.clone();
            let mock = MockServer::start_with_router(bash_mock(&[]), move |router, _| {
                router.route("/policy/v1/chat/completions", post(move |Json(body): Json<Value>| {
                    let seen = seen.clone();
                    let commands = scripted_commands.clone();
                    async move {
                        let mut proof = seen.lock().unwrap();
                        let turn = proof.requests.len();
                        proof.requests.push(body.clone());
                        let messages = body["messages"].as_array().unwrap();
                        let latest = messages.iter().rev().find(|message| message["role"] == "tool");
                        let content = latest.and_then(|message| message["content"].as_str()).unwrap_or("");
                        let id = latest.and_then(|message| message["tool_call_id"].as_str()).unwrap_or("");
                        let refused = || call(if parallel { 0 } else { 1 }, "refused", "bash", json!({"command": "touch /tmp/policy-refused-launched"}));
                        let next = if turn == 0 {
                            let mut batch: Vec<_> = commands.iter().enumerate().map(|(i, command)| {
                                call(i, &format!("held-{i}"), "bash", json!({"command": command, "duration": AUTHORED_WINDOW}))
                            }).collect();
                            if !parallel { batch.push(refused()); }
                            batch
                        } else if parallel && turn == 1 {
                            vec![refused()]
                        } else {
                            if id == "refused" {
                                assert!(content.contains(DENIAL), "{content}");
                                proof.refused = true;
                                println!("{route} {preset} policy={count} REFUSAL\n{content}");
                            }
                            if id.starts_with("poll-") {
                                if !proof.terminal.is_empty() {
                                    assert!(content.contains(EMPTY), "terminal result was not consumed: {content}");
                                    assert!(!content.contains("END-"), "terminal result delivered twice: {content}");
                                    proof.empty = content.to_owned();
                                    println!("{route} {preset} REPEAT POLL\n{content}");
                                } else if proof.released && content.contains("<returncode>0</returncode>") {
                                    for i in 0..count { assert!(content.contains(&format!("END-{i}")), "{content}"); }
                                    proof.terminal = content.to_owned();
                                    println!("{route} {preset} TERMINAL POLL (delivered once)\n{content}");
                                } else if !proof.released && (0..count).all(|i| content.contains(&format!("READY-{i}:"))) {
                                    assert!(!content.contains("END-"), "{content}");
                                    let hostname = content.lines().find_map(|line| line.strip_prefix("READY-0:")).unwrap();
                                    assert_eq!(hostname.len(), 12);
                                    assert!(hostname.bytes().all(|byte| byte.is_ascii_hexdigit()));
                                    let identity = docker(&["inspect", "--format", "{{.Id}}", hostname]);
                                    let identity = identity.trim();
                                    assert_eq!(identity.len(), 64);
                                    assert!(identity.starts_with(hostname));
                                    let indices = (0..count).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
                                    let check = format!("set -eu; for i in {indices}; do test -f /tmp/policy-start-$i; test ! -e /tmp/policy-end-$i; done; test ! -e /tmp/policy-refused-launched; sha256sum /tmp/aiperf-staged-payload-*");
                                    let hashes = docker(&["exec", identity, "/bin/sh", "-ec", &check]);
                                    for line in hashes.lines() {
                                        let (hash, path) = line.split_once("  ").unwrap();
                                        assert!(proof.payloads.insert(path.to_owned(), hash.to_owned()).is_none());
                                    }
                                    assert_eq!(proof.payloads.len(), count, "refused command staged a payload: {hashes}");
                                    println!("{route} {preset} REAL-CONTAINER {identity} policy={count}; all {count} commands live, no end files, refused marker absent\n{content}\nSTAGED PAYLOADS\n{hashes}");
                                    let release = format!("set -eu; for i in {indices}; do printf 'release\\n' > /tmp/policy-gate-$i; done; for i in {indices}; do read ack < /tmp/policy-done-$i; test \"$ack\" = done; done");
                                    docker(&["exec", identity, "/bin/sh", "-ec", &release]);
                                    proof.released = true;
                                }
                            }
                            if id == "summary" {
                                assert!(content.contains("<returncode>0</returncode>"), "{content}");
                                proof.summary = content.to_owned();
                            }
                            if !proof.empty.is_empty() && proof.summary.is_empty() {
                                let indices = (0..count).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
                                vec![call(0, "summary", "bash", json!({"command": format!("set -eu; for i in {indices}; do printf 'INTERVAL-%s ' \"$i\"; tr '\\n' ' ' < /tmp/policy-start-$i; cat /tmp/policy-end-$i; done; test ! -e /tmp/policy-refused-launched; printf written-by-tool > result.txt"), "duration": AUTHORED_WINDOW}))]
                            } else if !proof.summary.is_empty() {
                                vec![call(0, &format!("submit-{turn}"), "submit", json!({}))]
                            } else {
                                vec![call(0, &format!("poll-{turn}"), "bash_poll", json!({}))]
                            }
                        };
                        ([(header::CONTENT_TYPE, "text/event-stream")], calls_sse(next))
                    }
                }))
            });
            let harness = AIPerfHarness {
                mock,
                artifact_dir: tempfile::tempdir().unwrap(),
            };
            let root = tempfile::tempdir().unwrap();
            if profile {
                let tasks = root.path().join("tasks.jsonl");
                fs::write(
                    &tasks,
                    json!({"task_id": TASK_ID, "instruction": "Run the tool calls, then submit."})
                        .to_string(),
                )
                .unwrap();
                let config = root.path().join("profile.json");
                let mut limits = json!({"model_calls": 32, "wall_time_seconds": 240.0, "command_timeout_seconds": 2.0});
                if parallel {
                    limits["max_parallel_tool_calls"] = json!(count);
                }
                fs::write(&config, serde_json::to_vec_pretty(&json!({
                    "schemaVersion": "2.0",
                    "benchmark": {
                        "model": DEFAULT_MODEL,
                        "endpoint": {"url": format!("{}/policy/v1/chat/completions", harness.mock.url), "type": "chat", "streaming": true},
                        "agent": {"kind": "native", "preset": preset, "limits": limits, "sampling": {"temperature": 0.0, "max_output_tokens": 256}, "environment": {"kind": "docker", "allow_docker": true, "image": "alpine:3.20"}},
                        "dataset": {"type": "agent_tasks", "path": tasks},
                        "profiling": {"type": "concurrency", "sessions": 1, "concurrency": 1}
                    },
                    "runtime": {"workers": 1}
                })).unwrap()).unwrap();
                let result = harness.run(&format!(
                    "--config {} --export-level raw --ui simple --tokenizer builtin",
                    config.display()
                ));
                println!(
                    "{route} {preset} policy={count} CLI exit={}\n{}\n{}",
                    result.exit_code, result.stdout, result.stderr
                );
                assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
                let records = result.artifacts.jsonl();
                assert!(!records.is_empty());
                assert!(
                    records.iter().all(|record| record["error"].is_null()),
                    "{records:?}"
                );
            } else {
                let task = root.path().join("ordinary task");
                write_ordinary_task(&task, "public", "shared", None, false);
                let dataset = locked_dataset(&harness, root.path(), &task);
                let config = write_config(
                    root.path(),
                    dataset,
                    &format!("{}/policy", harness.mock.url),
                    "in_place",
                    32,
                    240.0,
                    2.0,
                );
                let mut authored = read_json(&config);
                assert!(
                    authored["agent"]["limits"]
                        .get("max_parallel_tool_calls")
                        .is_none()
                );
                authored["agent"]["preset"] = json!(preset);
                fs::write(&config, serde_json::to_vec_pretty(&authored).unwrap()).unwrap();
                let ran = run_case(&harness, &config, &root.path().join("run"), TASK_ID);
                println!(
                    "{route} {preset} policy={count} CLI exit={}\n{}\n{}",
                    ran.exit_code, ran.stdout, ran.stderr
                );
                ran.assert_scored(1.0, "in_place");
                ran.assert_grading_inputs("live_environment", "written-by-tool");
                let trajectory = ran.trajectory();
                let refused: Vec<_> = trajectory
                    .iter()
                    .filter_map(|row| row["event"].get("tool_call_completed"))
                    .filter(|event| event["call_id"] == "refused")
                    .collect();
                assert_eq!(refused.len(), 1);
                assert_eq!(
                    refused[0]["termination"],
                    json!({"denied": {"reason": "command_active"}})
                );
                println!(
                    "{route} {preset} refused termination={}",
                    refused[0]["termination"]
                );
            }
            let proof = proof.lock().unwrap();
            assert!(
                proof.refused
                    && proof.released
                    && !proof.terminal.is_empty()
                    && !proof.empty.is_empty()
                    && !proof.summary.is_empty()
            );
            let batch = proof.requests[1]["messages"]
                .as_array()
                .unwrap()
                .iter()
                .find_map(|message| message["tool_calls"].as_array())
                .unwrap();
            assert_eq!(
                batch.len(),
                if parallel { count } else { 2 },
                "not ONE assistant turn"
            );
            for command in &commands {
                let digest = format!("{:x}", Sha256::digest(command.as_bytes()));
                assert_eq!(
                    proof
                        .payloads
                        .values()
                        .filter(|hash| **hash == digest)
                        .count(),
                    1
                );
            }
            let intervals: Vec<_> = proof
                .summary
                .lines()
                .filter(|line| line.starts_with("INTERVAL-"))
                .map(|line| {
                    let fields: Vec<_> = line.split_whitespace().collect();
                    (
                        fields[1].parse::<f64>().unwrap(),
                        fields[2].parse::<f64>().unwrap(),
                    )
                })
                .collect();
            assert_eq!(intervals.len(), count, "{}", proof.summary);
            let latest_start = intervals
                .iter()
                .map(|(start, _)| *start)
                .fold(f64::NEG_INFINITY, f64::max);
            let earliest_end = intervals
                .iter()
                .map(|(_, end)| *end)
                .fold(f64::INFINITY, f64::min);
            assert!(latest_start < earliest_end, "{intervals:?}");
            println!(
                "{route} {preset} policy={count} VERIFIED: intervals={intervals:?}; common interval [{latest_start}, {earliest_end}]; refused payload absent; terminal delivered once; repeat poll empty"
            );
            if std::env::var_os("AIPERF_PARALLEL_PROOF_RETAIN").is_some() {
                fs::write(
                    root.path().join("model-requests.json"),
                    serde_json::to_vec_pretty(&proof.requests).unwrap(),
                )
                .unwrap();
                println!(
                    "retained policy-proof inputs: {}; profile exports: {}",
                    root.keep().display(),
                    harness.artifact_dir.keep().display()
                );
            }
        }
    }
}

/// The model authors the observation window, and the window it authors is what
/// the model actually reads back.
///
/// A `bash` call that authors no `duration` takes Harbor's parser default of one
/// second (pin bf991e49, `terminus_xml_plain_parser.py:337`), so a command that
/// outlives it comes back `running` with the command still alive, and
/// `bash_poll` observes it settle. A second call authors `duration: 60` and the
/// same command is waited out and reported with its exit. The other Docker
/// cases author 60 s and therefore cannot distinguish the default window.
#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority, alpine:3.20 and apk build network"]
async fn ordinary_live_shell_authored_window_changes_what_the_model_reads() {
    use crate::common::{DEFAULT_MODEL, MockServer};
    use axum::{Json, http::header, routing::post};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Proof {
        requests: Vec<Value>,
        defaulted: String,
        polled: String,
        authored: String,
    }

    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let proof = Arc::new(Mutex::new(Proof::default()));
    let seen = proof.clone();
    let mock = MockServer::start_with_router(bash_mock(&[]), move |router, _| {
        router.route(
            "/window/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let seen = seen.clone();
                async move {
                    let mut proof = seen.lock().unwrap();
                    let turn = proof.requests.len();
                    proof.requests.push(body.clone());
                    let latest = body["messages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .rev()
                        .find(|message| message["role"] == "tool");
                    let content = latest
                        .and_then(|message| message["content"].as_str())
                        .unwrap_or("");
                    let next = if turn == 0 {
                        // No `duration`: the observation takes the one-second default.
                        vec![call(
                            0,
                            "defaulted",
                            "bash",
                            json!({"command": "sleep 5; printf settled"}),
                        )]
                    } else if turn == 1 {
                        proof.defaulted = content.to_owned();
                        vec![call(0, "poll-1", "bash_poll", json!({}))]
                    } else if turn == 2 {
                        proof.polled = content.to_owned();
                        // An authored window long enough to wait the same command out.
                        vec![call(
                            0,
                            "authored",
                            "bash",
                            json!({"command": "sleep 5; printf authored", "duration": 60}),
                        )]
                    } else if turn == 3 {
                        proof.authored = content.to_owned();
                        vec![call(0, "submit-1", "submit", json!({}))]
                    } else {
                        vec![call(0, &format!("submit-{turn}"), "submit", json!({}))]
                    };
                    (
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        calls_sse(next),
                    )
                }
            }),
        )
    });
    let harness = AIPerfHarness {
        mock,
        artifact_dir: tempfile::tempdir().unwrap(),
    };
    let root = tempfile::tempdir().unwrap();
    let tasks = root.path().join("tasks.jsonl");
    fs::write(
        &tasks,
        json!({"task_id": TASK_ID, "instruction": "Run the tool calls, then submit."}).to_string(),
    )
    .unwrap();
    let config = root.path().join("profile.json");
    fs::write(
        &config,
        serde_json::to_vec_pretty(&json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": DEFAULT_MODEL,
                "endpoint": {"url": format!("{}/window/v1/chat/completions", harness.mock.url), "type": "chat", "streaming": true},
                "agent": {"kind": "native", "preset": "aiperf-shell-v1", "limits": {"model_calls": 32, "wall_time_seconds": 240.0, "command_timeout_seconds": 60.0}, "sampling": {"temperature": 0.0, "max_output_tokens": 256}, "environment": {"kind": "docker", "allow_docker": true, "image": "alpine:3.20"}},
                "dataset": {"type": "agent_tasks", "path": tasks},
                "profiling": {"type": "concurrency", "sessions": 1, "concurrency": 1}
            },
            "runtime": {"workers": 1}
        }))
        .unwrap(),
    )
    .unwrap();
    let result = harness.run(&format!(
        "--config {} --export-level raw --ui simple --tokenizer builtin",
        config.display()
    ));
    println!(
        "authored-window CLI exit={}\n{}\n{}",
        result.exit_code, result.stdout, result.stderr
    );
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    let proof = proof.lock().unwrap();
    // The window the model read back is the one it authored, to the second.
    assert!(
        proof.defaulted.contains("still running after 1 s"),
        "an unauthored duration must return the one-second default: {}",
        proof.defaulted
    );
    assert!(
        !proof.defaulted.contains("settled"),
        "the command must not have finished inside the one-second default: {}",
        proof.defaulted
    );
    assert!(
        proof.polled.contains("settled"),
        "the poll observes the command settle: {}",
        proof.polled
    );
    assert!(
        proof.authored.contains("authored"),
        "an authored 60 s window waits the command out: {}",
        proof.authored
    );
    assert!(
        !proof.authored.contains("still running"),
        "the authored window must report the exit, not a running observation: {}",
        proof.authored
    );
    println!(
        "authored-window VERIFIED: default={:?}; poll={:?}; authored={:?}",
        proof.defaulted, proof.polled, proof.authored
    );
}

#[cfg(target_os = "linux")]
fn docker(args: &[&str]) -> String {
    use wait_timeout::ChildExt;
    let mut child = std::process::Command::new("docker")
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // Bound fixture control IO independently of the product's attempt budget.
    let status = child
        .wait_timeout(std::time::Duration::from_secs(30))
        .unwrap();
    if status.is_none() {
        child.kill().unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        status.is_some(),
        "fixture Docker observer timed out: {args:?}"
    );
    assert!(
        output.status.success(),
        "docker {args:?}: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[cfg(target_os = "linux")]
fn calls_sse(calls: Vec<Value>) -> String {
    let delta = json!({
        "id": "parallel-fixture", "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": calls}}]
    });
    let done = json!({
        "id": "parallel-fixture", "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 8, "total_tokens": 16}
    });
    format!("data: {delta}\n\ndata: {done}\n\ndata: [DONE]\n\n")
}

#[cfg(target_os = "linux")]
fn call(index: usize, id: &str, name: &str, arguments: Value) -> Value {
    json!({"index": index, "id": id, "type": "function", "function": {
        "name": name, "arguments": arguments.to_string()
    }})
}

/// The observation window the scripted models author on a `bash` call.
///
/// These cases gate every command on a FIFO and then assert on output the
/// command prints *before* it blocks, so the window has to outlast the
/// container's start. Harbor's model authors this value (pin bf991e49,
/// terminus_2.py:1310); the preset's default is one second, which would return
/// before every start had printed its READY line.
///
/// Gated like its callers: every use is inside a Linux-only Docker case, so
/// without this the constant is dead on the Windows and macOS test builds and
/// fails them under `-D warnings`.
#[cfg(target_os = "linux")]
const AUTHORED_WINDOW: u64 = 60;

pub(super) fn bash_mock(commands: &[&str]) -> MockServerConfig {
    MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: commands
            .iter()
            .map(|command| (*command).to_owned())
            .collect(),
        request_capture_capacity: 256,
        ..MockServerConfig::default()
    }
}

/// Build an immutable Harbor lock with the production CLI, without external Git access.
#[cfg(target_os = "linux")]
pub(super) fn locked_dataset(harness: &AIPerfHarness, root: &Path, task: &Path) -> Value {
    let repository = root.join("tasks repository");
    fs::create_dir(&repository).unwrap();
    git(&repository, &["init", "--quiet", "--object-format=sha1"]);
    copy_tree(task, &repository.join("tasks").join(TASK_ID));
    let revision = commit_repository(&repository, &["tasks"]);
    let registry = root.join("registry repository");
    fs::create_dir(&registry).unwrap();
    git(&registry, &["init", "--quiet", "--object-format=sha1"]);
    fs::write(registry.join("registry.json"), serde_json::to_vec(&json!([{
        "name": "s5d", "version": "1.0", "description": "Synthetic ordinary live fixture",
        "tasks": [{"name": TASK_ID, "git_url": TASK_URL, "git_commit_id": revision, "path": format!("tasks/{TASK_ID}")}]
    }])).unwrap()).unwrap();
    let registry_revision = commit_repository(&registry, &["registry.json"]);
    let lock = root.join("lock.json");
    let result = harness.run_no_server(&format!(
        "eval dataset lock -o '{}' --repository '{TASK_URL}={}' --max-source-bytes 1048576 --max-source-entries 100 --harbor-dataset s5d@1.0 --registry-repository '{}' --registry-url https://example.invalid/s5d-registry.git --registry-revision {registry_revision}",
        lock.display(), repository.display(), registry.display(),
    ));
    assert!(
        result.success(),
        "lock acquisition: {}\n{}",
        result.stdout,
        result.stderr
    );
    json!({"kind": "harbor", "lock": lock, "repositories": {(TASK_URL): repository}, "tasks": [TASK_ID], "max_source_bytes": 1048576, "max_source_entries": 100})
}

/// The numeric configuration a case authors, bundled so the writer's argument
/// list stays inside Clippy's threshold and the values travel as one thing.
#[derive(Clone, Copy)]
pub(super) struct ConfigNumbers {
    /// Planned model calls.
    pub model_calls: u64,
    /// Wall limit in seconds.
    pub wall: f64,
    /// Per-command observation window in seconds.
    pub command_timeout: f64,
    /// The authored concurrency policy, when the case raises it.
    pub max_parallel_tool_calls: Option<u32>,
}

pub(super) fn write_config(
    root: &Path,
    dataset: Value,
    endpoint: &str,
    verify: &str,
    model_calls: u64,
    wall: f64,
    command_timeout: f64,
) -> PathBuf {
    write_config_with_concurrency(
        root,
        dataset,
        endpoint,
        verify,
        ConfigNumbers {
            model_calls,
            wall,
            command_timeout,
            max_parallel_tool_calls: None,
        },
    )
}

/// The same configuration with an authored concurrency policy. The serial
/// default is the reference-comparable configuration, so only the overlap proof
/// raises it — and it must raise it explicitly, because the default is now one.
pub(super) fn write_config_with_concurrency(
    root: &Path,
    dataset: Value,
    endpoint: &str,
    verify: &str,
    numbers: ConfigNumbers,
) -> PathBuf {
    let ConfigNumbers {
        model_calls,
        wall,
        command_timeout,
        max_parallel_tool_calls,
    } = numbers;
    let config = root.join("eval.yaml");
    let mut limits = json!({
        "model_calls": model_calls,
        "wall_time_seconds": wall,
        "command_timeout_seconds": command_timeout,
    });
    if let Some(parallel) = max_parallel_tool_calls {
        limits["max_parallel_tool_calls"] = json!(parallel);
    }
    fs::write(&config, serde_json::to_vec_pretty(&json!({
        "schema": "aiperf.eval/1", "dataset": dataset,
        "endpoint_profiles": {"m": {"urls": [format!("{endpoint}/v1")], "model": "fixture-model", "streaming": true}},
        "agent": {"kind": "native", "preset": "aiperf-shell-v1", "limits": limits, "sampling": {"temperature": 0.0, "max_output_tokens": 256}},
        "sandbox": {"verify": verify},
        "run": {"seed": 17, "retry": {"max_trials": 1}, "concurrency": {"trials": 1}}
    })).unwrap()).unwrap();
    config
}

/// Raw artifacts from one suite-scheduled trial.
#[cfg(target_os = "linux")]
pub(super) struct RunEvidence {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub summary: Value,
    pub row: Value,
    pub attempt: Value,
    pub verification: Value,
    pub trial_dir: PathBuf,
    pub run_dir: PathBuf,
}

#[cfg(target_os = "linux")]
pub(super) fn read_json(path: &Path) -> Value {
    serde_json::from_slice(
        &fs::read(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display())),
    )
    .unwrap()
}

#[cfg(target_os = "linux")]
pub(super) fn run_case(
    harness: &AIPerfHarness,
    config: &Path,
    run_dir: &Path,
    task: &str,
) -> RunEvidence {
    run_case_env(harness, config, run_dir, task, &[])
}

#[cfg(target_os = "linux")]
pub(super) fn run_case_env(
    harness: &AIPerfHarness,
    config: &Path,
    run_dir: &Path,
    task: &str,
    env: &[(&str, &str)],
) -> RunEvidence {
    let before = fs::read(config).unwrap();
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        env,
    );
    let summary: Value = serde_json::from_str(&result.stdout).unwrap_or_else(|error| {
        panic!(
            "raw stdout is not one JSON: {error}; stdout={} stderr={}",
            result.stdout, result.stderr
        )
    });
    assert_eq!(summary["schema_version"], "aiperf.eval.run-summary/1");
    assert_eq!(summary["scope"], "multi_trial");
    let raw = fs::read_to_string(run_dir.join("results.jsonl")).unwrap();
    let rows: Vec<Value> = raw
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 1);
    let row = rows.into_iter().next().unwrap();
    assert_eq!(row["schema"], "aiperf.eval.result/1");
    assert_eq!(row["task_id"], task);
    assert_eq!(row["endpoint_profile_id"], "m");
    assert_eq!(row["status"], "finished");
    let trial_dir = run_dir.join("trials/m").join(task).join("rep-0/trial-0");
    let attempt = read_json(&trial_dir.join("trial.json"));
    let verification_path = trial_dir.join("verify-0/verification.json");
    let verification = if verification_path.is_file() {
        read_json(&verification_path)
    } else {
        Value::Null
    };
    assert_eq!(
        fs::read(config).unwrap(),
        before,
        "run rewrote authoring config"
    );
    RunEvidence {
        stdout: result.stdout,
        stderr: result.stderr,
        exit_code: result.exit_code,
        summary,
        row,
        attempt,
        verification,
        trial_dir,
        run_dir: run_dir.to_owned(),
    }
}

#[cfg(target_os = "linux")]
impl RunEvidence {
    pub fn assert_scored(&self, reward: f64, apply: &str) {
        assert_eq!(
            self.exit_code, 0,
            "{}\n{}\n{}",
            self.stdout, self.stderr, self.verification
        );
        assert_eq!(self.summary["complete"], true);
        assert_eq!(self.summary["counts"]["scored"], 1);
        assert_eq!(self.row["classification"]["kind"], "scored");
        assert_eq!(self.row["classification"]["authority"], "aiperf_verified");
        assert_eq!(self.row["reward"], json!(reward));
        assert_eq!(self.verification["reward"], self.row["reward"]);
        assert_eq!(
            self.verification["classification"],
            self.row["classification"]
        );
        assert_eq!(self.verification["verification"]["kind"], "verified");
        assert_eq!(self.verification["verification"]["apply"], apply);
        self.assert_blobs();
        assert!(self.trial_dir.join("verify-0/stdout.txt").is_file());
        assert!(self.trial_dir.join("verify-0/stderr.txt").is_file());
        let authority = match apply {
            "in_place" => "live_environment",
            "artifacts" => "declared_artifacts",
            "empty" | "index" | "three_way" | "reject" | "fuzz" => "frozen_patch",
            _ => panic!("unknown expected apply strategy: {apply}"),
        };
        assert_eq!(self.attempt["verification_authority"], authority);
        if authority == "frozen_patch" {
            let patch = fs::read(self.trial_dir.join("patch.diff")).unwrap();
            assert_eq!(self.attempt["patch"]["bytes"], patch.len());
            assert_eq!(
                self.attempt["patch"]["sha256"],
                format!("{:x}", Sha256::digest(&patch))
            );
            assert!(
                self.attempt["base_commit"]
                    .as_str()
                    .is_some_and(|value| !value.is_empty())
            );
        }
        let trajectory = fs::read(self.trial_dir.join("trajectory.jsonl")).unwrap();
        assert_eq!(
            self.attempt["agent"]["trajectory"]["sha256"],
            format!("{:x}", Sha256::digest(&trajectory))
        );
        let rows = self.trajectory();
        assert!(!rows.is_empty());
        assert_eq!(self.attempt["agent"]["trajectory"]["records"], rows.len());
        let records = fs::read_to_string(self.trial_dir.join("records.jsonl")).unwrap();
        let mut projected = String::new();
        for line in records.lines() {
            let mut record: Value = serde_json::from_str(line).unwrap();
            let agent_path = record
                .get("x_correlation_id")
                .cloned()
                .unwrap_or(Value::Null);
            record["task_id"] = self.row["task_id"].clone();
            record["repetition_index"] = self.row["repetition_index"].clone();
            record["trial_index"] = self.attempt["key"]["trial_index"].clone();
            record["agent_path"] = agent_path;
            projected.push_str(&serde_json::to_string(&record).unwrap());
            projected.push('\n');
        }
        assert_eq!(
            projected,
            fs::read_to_string(self.run_dir.join("records/m.jsonl")).unwrap()
        );
        assert!(
            self.attempt["image_id"]
                .as_str()
                .unwrap()
                .starts_with("sha256:")
        );
    }

    /// Proves the stored trajectory and report payloads match their raw blob indexes.
    fn assert_blobs(&self) {
        assert_blob_store(&self.trial_dir);
        let verify_dir = self.trial_dir.join("verify-0");
        assert_blob_store(&verify_dir);
        let index = read_json(&verify_dir.join("blobs.idx"));
        let payload = fs::read(
            verify_dir
                .join("blobs")
                .join(index["sha256"].as_str().unwrap()),
        )
        .unwrap();
        assert_eq!(self.verification["report"]["stored"]["blob_seq"], 0);
        assert_eq!(self.verification["report"]["stored"]["len"], payload.len());
        let report: Value = serde_json::from_slice(&payload).unwrap();
        assert_eq!(report, self.verification["verification"]);
    }

    pub fn assert_scoreless(&self) {
        assert!(self.row["reward"].is_null(), "{}", self.row);
        assert_ne!(self.row["classification"]["kind"], "scored");
        assert!(self.verification["reward"].is_null());
    }

    pub fn patch(&self) -> String {
        fs::read_to_string(self.trial_dir.join("patch.diff")).unwrap()
    }

    pub fn assert_grading_inputs(&self, authority: &str, result: &str) {
        assert_eq!(self.attempt["verification_authority"], authority);
        assert!(self.attempt["base_commit"].is_null());
        assert!(self.attempt["base_tree"].is_null());
        assert!(self.attempt["patch"].is_null());
        assert!(!self.trial_dir.join("patch.diff").exists());
        use aiperf_eval::model::wire::artifact_capture::ArtifactCaptureSeal;
        use aiperf_eval::model::wire::task::protocol::MemberKind;
        use aiperf_eval::runs::trial::{ArtifactOutcome, reload_raw_artifacts};
        use std::io::Read;

        let seal: ArtifactCaptureSeal =
            serde_json::from_value(self.attempt["artifacts"].clone()).unwrap();
        let artifacts = reload_raw_artifacts(&self.trial_dir, &seal).unwrap();
        assert_eq!(seal.artifact_count(), artifacts.len() as u64);
        let artifact = artifacts
            .iter()
            .find(|entry| entry.declaration.source() == "/testbed/result.txt")
            .unwrap();
        assert_eq!(artifact.declaration.service(), "main");
        let ArtifactOutcome::Collected { payload } = &artifact.outcome else {
            panic!("result artifact was not collected: {artifact:?}");
        };
        assert!(!payload.is_directory());
        assert_eq!(payload.len(), 1);
        assert_eq!(payload.path(0).unwrap(), Path::new(""));
        let member = payload.member(0).unwrap();
        assert_eq!(member.kind, MemberKind::File);
        assert_eq!(member.length, result.len() as u64);
        let digest: [u8; 32] = Sha256::digest(result.as_bytes()).into();
        assert_eq!(member.sha256, digest);
        let mut bytes = Vec::new();
        payload
            .member_reader(0)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        assert_eq!(bytes, result.as_bytes());
    }
    pub fn trajectory(&self) -> Vec<Value> {
        fs::read_to_string(self.trial_dir.join("trajectory.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
}

#[cfg(target_os = "linux")]
pub(super) fn assert_bash_journey(harness: &AIPerfHarness, shell: &str, marker: &str) {
    let bodies = chat_bodies(harness);
    // The shell presets' submit double-confirm (Harbor bf991e49 terminus_2
    // parity, `aiperf_engine::kernel::agent::runner`): the first submit is answered with
    // the confirmation observation and only the next turn's submit settles,
    // so the journey is bash + submit + confirming submit.
    assert_eq!(
        bodies.len(),
        3,
        "one bash call, then the submit double-confirm pair, no retry"
    );
    for body in &bodies {
        assert_eq!(body["model"], "fixture-model");
        assert_eq!(body["stream"], true);
        assert_eq!(body["tools"], bodies[0]["tools"]);
    }
    let first = bodies[0]["messages"].as_array().unwrap();
    let second = bodies[1]["messages"].as_array().unwrap();
    assert_eq!(
        &second[..first.len()],
        first.as_slice(),
        "exact wire prefix changed"
    );
    let (index, call) = second
        .iter()
        .enumerate()
        .find_map(|(index, message)| {
            message["tool_calls"]
                .as_array()
                .and_then(|calls| calls.first())
                .map(|call| (index, call))
        })
        .unwrap();
    assert_eq!(call["function"]["name"], "bash");
    let arguments: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments["command"], shell);
    assert_eq!(second[index + 1]["role"], "tool");
    assert_eq!(second[index + 1]["tool_call_id"], call["id"]);
    assert!(
        second[index + 1]["content"]
            .as_str()
            .unwrap()
            .contains(marker)
    );
    // The settling turn replays the first submit turn's wire and carries the
    // confirmation observation before the repeated submit.
    let third = bodies[2]["messages"].as_array().unwrap();
    assert_eq!(
        &third[..second.len()],
        second.as_slice(),
        "confirming submit turn changed the exact wire prefix"
    );
    assert!(
        third.iter().any(|message| message["role"] == "tool"
            && message["content"]
                .as_str()
                .is_some_and(|content| content
                    .contains("Are you sure you want to mark the task as complete?"))),
        "the double-confirm observation is missing from the settling turn: {third:?}"
    );
}

pub(super) fn chat_bodies(harness: &AIPerfHarness) -> Vec<Value> {
    harness
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice(&capture.body).unwrap())
        .collect()
}

#[cfg(target_os = "linux")]
pub(super) fn write_ordinary_task(
    task: &Path,
    network: &str,
    mode: &str,
    reward: Option<&str>,
    private_check: bool,
) {
    fs::create_dir_all(task.join("environment")).unwrap();
    fs::create_dir_all(task.join("tests")).unwrap();
    fs::write(
        task.join("task.toml"),
        format!(
            r#"schema_version = "1.0"
artifacts = ["/testbed/result.txt"]
[task]
name = "synthetic/ordinary-live"
description = "Synthetic file-write verifier, not benchmark corpus content"
[metadata]
fixture = true
[environment]
workdir = "/testbed"
network = "{network}"
storage = "10G"
build_timeout_sec = 1800.0
startup_timeout_sec = 120.0
[agent]
timeout_sec = 240.0
[verifier]
environment_mode = "{mode}"
timeout_sec = 10.0
"#
        ),
    )
    .unwrap();
    fs::write(
        task.join("instruction.md"),
        "Use bash to write written-by-tool to result.txt in /testbed, then submit.\n",
    )
    .unwrap();
    fs::write(task.join("environment/Dockerfile"), DOCKERFILE).unwrap();
    let check = if private_check {
        if mode == "shared" {
            "test -f /tmp/agent-only.txt\n"
        } else {
            "test ! -e /tmp/agent-only.txt\n"
        }
    } else {
        ""
    };
    let write = match reward {
        Some("graded") | None => "if [ \"$content\" = written-by-tool ]; then reward=1; else reward=0; fi\nprintf '{\"reward\":%s}' \"$reward\" > /logs/verifier/reward.json\nprintf 'verifier graded reward=%s\\n' \"$reward\"\n".to_owned(),
        Some("missing") => "printf missing-reward\n".to_owned(),
        Some(value) => format!("printf '%s' '{{\"reward\":{value}}}' > /logs/verifier/reward.json\n"),
    };
    fs::write(task.join("tests/test.sh"), format!("#!/bin/sh\nset -eu\ntest -f /testbed/result.txt\ncontent=$(cat /testbed/result.txt)\n{check}mkdir -p /logs/verifier\n{write}printf 'verifier diagnostic on stderr\\n' >&2\n")).unwrap();
}

#[cfg(target_os = "linux")]
pub(super) fn source_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn visit(root: &Path, directory: &Path, entries: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                visit(root, &path, entries);
            } else {
                assert!(kind.is_file());
                entries.insert(
                    path.strip_prefix(root).unwrap().to_owned(),
                    fs::read(&path).unwrap(),
                );
            }
        }
    }
    let mut entries = BTreeMap::new();
    visit(root, root, &mut entries);
    entries
}

#[cfg(target_os = "linux")]
fn assert_blob_store(directory: &Path) {
    let index = fs::read_to_string(directory.join("blobs.idx")).unwrap();
    assert!(
        !index.is_empty(),
        "successful attempt retains payload blobs"
    );
    for line in index.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        let digest = row["sha256"].as_str().unwrap();
        let bytes = fs::read(directory.join("blobs").join(digest)).unwrap();
        assert_eq!(row["len"], bytes.len());
        assert_eq!(digest, format!("{:x}", Sha256::digest(&bytes)));
    }
}
