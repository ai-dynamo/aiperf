// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `dag_jsonl` under `timing_mode: agentic_replay` runs in the native agentic
//! replay engine, not as a graph concurrency run: requests carry the authored
//! recorded history (`deltas_with_responses` / `message_array_with_responses`),
//! FORK children resend the parent's exact prefix including its cache-bust
//! marker, SPAWN children start fresh, and per-turn tools and extras reach the
//! wire. The live-reply default mode fails closed.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::process::Command;

const OFFLINE_HF_ENDPOINT: &str = "http://127.0.0.1:9";

const TOOLS: &str =
    r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]"#;

fn dag_rows() -> Vec<Value> {
    let tools: Value = serde_json::from_str(TOOLS).unwrap();
    vec![
        json!({"session_id": "root", "context_mode": "deltas_with_responses", "turns": [
            {"messages": [{"role": "system", "content": "root-sys"},
                          {"role": "user", "content": "root-u0"}],
             "tools": tools, "max_tokens": 4, "timestamp": 0,
             "spawns": [{"children": ["sub"], "join_at": 1}]},
            {"messages": [{"role": "assistant", "content": "recorded-a0"},
                          {"role": "user", "content": "root-u1"}],
             "max_tokens": 4, "timestamp": 40, "forks": ["fork"]}
        ]}),
        json!({"session_id": "sub", "context_mode": "message_array_with_responses", "turns": [
            {"messages": [{"role": "system", "content": "sub-sys"},
                          {"role": "user", "content": "sub-u0"}],
             "max_tokens": 4, "timestamp": 10}
        ]}),
        json!({"session_id": "fork", "context_mode": "deltas_with_responses", "turns": [
            {"messages": [{"role": "user", "content": "fork-u0"}],
             "extra": {"temperature": 0.25}, "max_tokens": 4, "timestamp": 60}
        ]}),
    ]
}

fn write_config(dir: &std::path::Path, url: &str, benchmark_extra: Value) -> std::path::PathBuf {
    let dag = dir.join("agentic.dag.jsonl");
    let body: String = dag_rows().iter().map(|row| format!("{row}\n")).collect();
    std::fs::write(&dag, body).unwrap();
    let phase = json!({
        "name": "profiling", "type": "concurrency", "concurrency": 1,
        "requests": 4, "timing_mode": "agentic_replay"
    });
    let mut config = json!({
        "schemaVersion": "2.0",
        "randomSeed": 7,
        "benchmark": {
            "model": DEFAULT_MODEL,
            "endpoint": {"url": url, "type": "chat", "streaming": true},
            "trajectoryStartMinRatio": 0.0,
            "trajectoryStartMaxRatio": 0.0,
            "dataset": {
                "type": "file", "path": dag, "format": "dag_jsonl",
                "cache_bust": {"target": "first_turn_prefix"}
            },
            "phases": [phase],
            "artifacts": {"records": ["jsonl"], "raw": true},
        }
    });
    config["benchmark"]
        .as_object_mut()
        .unwrap()
        .extend(benchmark_extra.as_object().unwrap().clone());
    let path = dir.join("benchmark.json");
    std::fs::write(&path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    path
}

fn contents(record: &Value) -> Vec<String> {
    record["payload"]["messages"]
        .as_array()
        .expect("chat messages")
        .iter()
        .map(|message| message["content"].as_str().unwrap_or_default().to_owned())
        .collect()
}

fn validate(config: &std::path::Path) -> std::process::Output {
    Command::new(exec_binary())
        .args(["config", "validate"])
        .arg(config)
        .output()
        .expect("spawn aiperf config validate")
}

fn last_user(record: &Value) -> String {
    contents(record).last().cloned().unwrap_or_default()
}

fn last_user_without_cache_bust_marker(record: &Value) -> String {
    let text = last_user(record);
    if text.starts_with("[rid:")
        && let Some((_, rest)) = text.split_once("\n\n")
    {
        return rest.to_owned();
    }
    text
}

#[tokio::test]
async fn dag_agentic_full_pass_covers_roots_once_local_and_distributed() {
    for (label, topology) in [
        ("local", "--workers-max 1"),
        ("distributed", "--worker-groups 2 --workers-max 2"),
    ] {
        let h = AIPerfHarness::new().await;
        let config = write_config(h.artifact_path(), &h.mock.url, json!({}));
        let mut document: Value =
            serde_json::from_str(&std::fs::read_to_string(&config).unwrap()).unwrap();
        let phase = &mut document["benchmark"]["phases"][0];
        phase.as_object_mut().unwrap().remove("requests");
        phase["sessions"] = json!("all");
        phase["concurrency"] = json!(2);
        std::fs::write(&config, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
        let dag = h.artifact_path().join("agentic.dag.jsonl");
        let body = (0..5)
            .map(|index| {
                json!({
                    "session_id": format!("r{index}"),
                    "context_mode": "deltas_with_responses",
                    "turns": [{
                        "messages": [{"role": "user", "content": format!("r{index} user")}],
                        "max_tokens": 1,
                        "timestamp": (if index == 1 { 100 } else { index * 10 }),
                    }],
                })
                .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&dag, body + "\n").unwrap();
        let result = h.run_timeout(
            &format!(
                "--config {} --dispatch centralized {topology} --export-level raw \
                 --no-server-metrics --no-gpu-telemetry --ui none",
                config.display()
            ),
            300,
        );
        assert!(result.success(), "{label}: {}", result.output());
        let records = result
            .artifacts
            .raw_records()
            .into_iter()
            .filter(|record| record["metadata"]["phase_kind"] == "profiling")
            .collect::<Vec<_>>();
        assert_eq!(
            records.len(),
            5,
            "{label}: duplicated root records: {records:#?}"
        );
        let sequence = records
            .iter()
            .map(last_user_without_cache_bust_marker)
            .collect::<Vec<_>>();
        let mut unique = sequence.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), sequence.len(), "{label}: {sequence:?}");
        assert_eq!(
            unique,
            (0..5)
                .map(|index| format!("r{index} user"))
                .collect::<Vec<_>>(),
            "{label}: full pass must cover every root exactly once"
        );
    }
}

#[tokio::test]
async fn dag_jsonl_agentic_replay_sends_recorded_history_tools_and_fork_prefixes() {
    let h = AIPerfHarness::new().await;
    let config = write_config(h.artifact_path(), &h.mock.url, json!({}));

    let validated = validate(&config);
    assert!(
        validated.status.success(),
        "config validate refused the run: {}{}",
        String::from_utf8_lossy(&validated.stdout),
        String::from_utf8_lossy(&validated.stderr)
    );

    let result = h.run_timeout(
        &format!(
            "--config {} --dispatch centralized --workers-max 1 --export-level raw \
             --no-server-metrics --no-gpu-telemetry --ui none",
            config.display()
        ),
        300,
    );
    assert!(result.success(), "{}", result.output());
    let records = result.artifacts.raw_records();
    assert!(
        records.iter().all(|record| record["status"] == 200),
        "{records:#?}"
    );
    // Agentic replay prepends a warmup barrier phase; with t* at the recorded
    // origin it primes nothing, and every request is a profiling request.
    assert!(
        records
            .iter()
            .all(|record| record["metadata"]["phase_kind"] == "profiling"),
        "{records:#?}"
    );
    let find = |last: &str| {
        records
            .iter()
            .find(|record| last_user(record).ends_with(last))
            .unwrap_or_else(|| panic!("no request ending in {last:?}: {records:#?}"))
    };
    let root0 = find("root-u0");
    let root1 = find("root-u1");
    let sub = find("sub-u0");
    let fork = find("fork-u0");

    // Cache-bust marker on the root's first user message; one tree, one marker.
    let marked = &contents(root0)[1];
    assert!(
        marked.starts_with("[rid:") && marked.ends_with("root-u0"),
        "{marked}"
    );
    assert_eq!(contents(root0)[0], "root-sys");

    // Recorded history only: the authored assistant turn, never a live reply.
    assert_eq!(
        contents(root1),
        ["root-sys", marked.as_str(), "recorded-a0", "root-u1"]
    );
    // The FORK child resends the parent's exact prefix, marker included.
    assert_eq!(
        contents(fork),
        [
            "root-sys",
            marked.as_str(),
            "recorded-a0",
            "root-u1",
            "fork-u0"
        ]
    );
    assert_eq!(
        root1["payload"]["messages"].as_array().unwrap()[..],
        fork["payload"]["messages"].as_array().unwrap()[..4]
    );
    // The SPAWN child starts fresh: its own system prompt and message only.
    assert_eq!(contents(sub).len(), 2, "{sub:#}");
    assert_eq!(contents(sub)[0], "sub-sys");
    assert!(contents(sub)[1].ends_with("sub-u0"));

    // Tools persist along the history (the fork inherits the parent's), while
    // extras stay on the authoring turn.
    let tools: Value = serde_json::from_str(TOOLS).unwrap();
    for record in [root0, root1, fork] {
        assert_eq!(record["payload"]["tools"], tools, "{record:#}");
    }
    assert!(sub["payload"].get("tools").is_none(), "{sub:#}");
    assert_eq!(fork["payload"]["temperature"], 0.25);
    assert!(root1["payload"].get("temperature").is_none());

    // The SPAWN joins at root turn 1, and the FORK fires after root turn 1.
    let ns = |record: &Value, field: &str| record["metadata"][field].as_u64().unwrap();
    assert!(ns(root1, "credit_issued_ns") >= ns(sub, "request_end_ns"));
    assert!(ns(fork, "credit_issued_ns") >= ns(root1, "request_end_ns"));
    // The request bound admits exactly the four authored requests.
    assert_eq!(records.len(), 4, "{records:#?}");

    // Session-tree identity: one root correlation, the fork parented on root.
    let root_correlation = &root0["metadata"]["root_correlation_id"];
    assert!(root_correlation.is_string(), "{root0:#}");
    for record in [root1, sub, fork] {
        assert_eq!(&record["metadata"]["root_correlation_id"], root_correlation);
    }
    assert_eq!(
        fork["metadata"]["parent_correlation_id"],
        root1["metadata"]["x_correlation_id"]
    );
}

/// `--system-prompt` heads every session's history as the oracle's Chat
/// endpoint renders its conversation-level system message: merged ahead of
/// an authored leading system message, and inherited unchanged by a FORK.
#[tokio::test]
async fn dag_jsonl_agentic_replay_sends_the_run_system_prompt() {
    let h = AIPerfHarness::new().await;
    let config = write_config(h.artifact_path(), &h.mock.url, json!({}));
    let result = h.run_timeout(
        &format!(
            "--config {} --system-prompt RUN-PROMPT --dispatch centralized --workers-max 1 \
             --export-level raw --no-server-metrics --no-gpu-telemetry --ui none",
            config.display()
        ),
        300,
    );
    assert!(result.success(), "{}", result.output());
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 4, "{records:#?}");
    let find = |last: &str| {
        records
            .iter()
            .find(|record| last_user(record).ends_with(last))
            .unwrap_or_else(|| panic!("no request ending in {last:?}: {records:#?}"))
    };
    for (last, head) in [
        ("root-u0", "RUN-PROMPT\n\nroot-sys"),
        ("root-u1", "RUN-PROMPT\n\nroot-sys"),
        ("fork-u0", "RUN-PROMPT\n\nroot-sys"),
        ("sub-u0", "RUN-PROMPT\n\nsub-sys"),
    ] {
        let record = find(last);
        let messages = record["payload"]["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], "system", "{record:#}");
        assert_eq!(messages[0]["content"], head, "{record:#}");
        assert_eq!(
            messages
                .iter()
                .filter(|message| message["role"] == "system")
                .count(),
            1,
            "one system message per request: {record:#}"
        );
    }
    assert_eq!(
        find("root-u1")["payload"]["messages"].as_array().unwrap()[..],
        find("fork-u0")["payload"]["messages"].as_array().unwrap()[..4]
    );
}

/// A non-default cache-bust target passes both `config validate` and
/// preparation: `system_prefix` places the marker at the head of the system
/// prompt (here the merged `--system-prompt`), leaving the first user turn
/// unmarked, and a FORK resends the parent's marked system message.
#[tokio::test]
async fn dag_jsonl_agentic_replay_places_a_system_prefix_cache_bust() {
    let h = AIPerfHarness::new().await;
    let config = write_config(h.artifact_path(), &h.mock.url, json!({}));
    let mut document: Value = serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
    document["benchmark"]["dataset"]["cache_bust"] = json!({"target": "system_prefix"});
    std::fs::write(&config, serde_json::to_vec_pretty(&document).unwrap()).unwrap();

    let validated = validate(&config);
    assert!(
        validated.status.success(),
        "config validate refused the run: {}{}",
        String::from_utf8_lossy(&validated.stdout),
        String::from_utf8_lossy(&validated.stderr)
    );
    let result = h.run_timeout(
        &format!(
            "--config {} --system-prompt RUN-PROMPT --dispatch centralized --workers-max 1 \
             --export-level raw --no-server-metrics --no-gpu-telemetry --ui none",
            config.display()
        ),
        300,
    );
    assert!(result.success(), "{}", result.output());
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 4, "{records:#?}");
    let find = |last: &str| {
        records
            .iter()
            .find(|record| last_user(record).ends_with(last))
            .unwrap_or_else(|| panic!("no request ending in {last:?}: {records:#?}"))
    };
    let root0 = find("root-u0");
    let system = &contents(root0)[0];
    assert_eq!(
        root0["payload"]["messages"][0]["role"], "system",
        "{root0:#}"
    );
    assert!(
        system.starts_with("[rid:") && system.ends_with("RUN-PROMPT\n\nroot-sys"),
        "the marker heads the system prompt: {system}"
    );
    assert_eq!(
        contents(root0)[1],
        "root-u0",
        "the first user turn stays unmarked"
    );
    for last in ["root-u1", "fork-u0"] {
        assert_eq!(&contents(find(last))[0], system, "{last}");
    }
}

#[tokio::test]
async fn dag_jsonl_agentic_replay_refuses_unsupported_combinations_in_validate_and_profile() {
    let h = AIPerfHarness::new().await;
    for (extra, expected) in [
        (
            json!({"ignoreTraceDelays": true}),
            "--ignore-trace-delays is unsupported with dag_jsonl agentic_replay",
        ),
        // Opting a non-loop agentic run into the graph engine is refused, not
        // replayed as a plain graph that drops agentic semantics.
        (
            json!({"replayEngine": "graph"}),
            "--replay-engine graph cannot honor timing_mode agentic_replay on a dag_jsonl dataset",
        ),
    ] {
        let config = write_config(h.artifact_path(), &h.mock.url, extra.clone());
        let validated = validate(&config);
        let diagnostics = format!(
            "{}{}",
            String::from_utf8_lossy(&validated.stdout),
            String::from_utf8_lossy(&validated.stderr)
        );
        assert!(
            !validated.status.success(),
            "{extra}: validate admitted the run"
        );
        assert!(diagnostics.contains(expected), "{extra}: {diagnostics}");

        let result = h.run_timeout(
            &format!(
                "--config {} --dispatch centralized --workers-max 1 \
                 --no-server-metrics --no-gpu-telemetry --ui none",
                config.display()
            ),
            120,
        );
        assert!(!result.success(), "{extra}: profile admitted the run");
        assert!(
            result.output().contains(expected),
            "{extra}: {}",
            result.output()
        );
    }
}

/// A scenario's timing lock applies to the phases the exact, case-sensitive
/// role inference recognises as profiling. Beside a recognised profiling
/// phase, a kindless case-variant `Profiling` phase would still run as
/// profiling without the `agentperf-v2` timing_mode or profiling locks;
/// `config validate` and `profile` both refuse it, naming the phase.
#[tokio::test]
async fn scenario_refuses_an_unrecognised_kindless_profiling_phase_in_validate_and_profile() {
    let h = AIPerfHarness::new().await;
    let config = write_config(
        h.artifact_path(),
        &h.mock.url,
        json!({
            "scenario": "agentperf-v2",
            "phases": [
                {
                    "name": "main", "kind": "profiling", "type": "concurrency",
                    "concurrency": 1, "requests": 4
                },
                {
                    "name": "Profiling", "type": "concurrency", "concurrency": 1,
                    "requests": 4
                }
            ]
        }),
    );
    // Canonical validation rejects this ambiguity before scenario expansion.
    let expected = "Phase 'Profiling': kind is required for non-canonical phase names";
    let validated = validate(&config);
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&validated.stdout),
        String::from_utf8_lossy(&validated.stderr)
    );
    assert!(!validated.status.success(), "validate admitted the run");
    assert!(
        diagnostics.contains(expected) && diagnostics.contains("set kind to 'profiling'"),
        "{diagnostics}"
    );

    let result = h.run_timeout(
        &format!(
            "--config {} --dispatch centralized --workers-max 1 \
             --no-server-metrics --no-gpu-telemetry --ui none",
            config.display()
        ),
        120,
    );
    assert!(!result.success(), "profile admitted the run");
    let output = result.output();
    assert!(
        output.contains(expected) && output.contains("set kind to 'profiling'"),
        "{output}"
    );
    assert!(
        h.mock
            .state
            .request_captures()
            .iter()
            .all(|capture| capture.route == "/health"),
        "ambiguous phases must refuse before benchmark traffic"
    );
}

/// The run system prompt heads every compiled history, so an endpoint
/// without a system role would silently drop it: `config validate` and
/// `profile` both refuse it on the trajectory route before any request.
#[tokio::test]
async fn dag_jsonl_agentic_replay_refuses_a_system_prompt_without_a_system_role() {
    let h = AIPerfHarness::new().await;
    let config = write_config(
        h.artifact_path(),
        &h.mock.url,
        json!({"endpoint": {"url": h.mock.url, "type": "completions", "streaming": true}}),
    );
    // The canonical registry refuses a system prompt on an endpoint without
    // the system-message capability before any route is chosen.
    let expected = "is incompatible with endpoint completions (rule endpoint.system_message.v1)";

    // Completions has no cache-bust capability either; drop the fixture's
    // marker so the system-role refusal is the one under test.
    let mut document: Value = serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
    document["benchmark"]["dataset"]
        .as_object_mut()
        .unwrap()
        .remove("cache_bust");
    std::fs::write(&config, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
    document["benchmark"]["dataset"]["system_prompt"] = json!("RUN-PROMPT");
    let authored = h.artifact_path().join("system-prompt.json");
    std::fs::write(&authored, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
    let validated = validate(&authored);
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&validated.stdout),
        String::from_utf8_lossy(&validated.stderr)
    );
    assert!(!validated.status.success(), "validate admitted the run");
    assert!(diagnostics.contains(expected), "{diagnostics}");

    let result = h.run_timeout(
        &format!(
            "--config {} --system-prompt RUN-PROMPT --dispatch centralized --workers-max 1 \
             --no-server-metrics --no-gpu-telemetry --ui none",
            config.display()
        ),
        120,
    );
    assert!(!result.success(), "profile admitted the run");
    assert!(result.output().contains(expected), "{}", result.output());
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
        "nothing reaches the server"
    );
}

#[tokio::test]
async fn dag_jsonl_agentic_replay_refuses_the_live_reply_default_context_mode() {
    let h = AIPerfHarness::new().await;
    let config = write_config(h.artifact_path(), &h.mock.url, json!({}));
    let dag = h.artifact_path().join("agentic.dag.jsonl");
    std::fs::write(
        &dag,
        "{\"session_id\":\"root\",\"turns\":[{\"messages\":[{\"role\":\"user\",\"content\":\"u\"}],\"timestamp\":0}]}\n",
    )
    .unwrap();
    let result = h.run_timeout(
        &format!(
            "--config {} --dispatch centralized --workers-max 1 \
             --no-server-metrics --no-gpu-telemetry --ui none",
            config.display()
        ),
        120,
    );
    assert!(
        !result.success(),
        "the live-reply default mode was admitted"
    );
    assert!(
        result.output().contains("threads live server replies"),
        "{}",
        result.output()
    );
    // Never a silent graph run: nothing reached the server.
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none()
    );
}

/// `--public-dataset agentperf_v2 --hf-subset <model>/<side>` resolves one hub
/// file through the shared single-file fetch and must reach the same agentic
/// lowering as `--input-file`. The hub cache is warmed and the run is offline,
/// so the gated repository is never contacted. The graph route would refuse
/// these recorded-response conversations, so a successful agentic run (bare
/// authored conversation ids, a cache-bust marker, the FORK prefix) proves the
/// route.
#[tokio::test]
async fn public_agentperf_v2_file_takes_the_agentic_lowering() {
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const SUBSET: &str = "glm-5.3-flash/public";
    let h = AIPerfHarness::new().await;
    let home = tempfile::tempdir().expect("hub cache home");
    // A mirror must not consume the public Hub's cache. Seed the exact
    // authority-scoped root selected by the production loader.
    let repo = aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.path().join("hub"),
        OFFLINE_HF_ENDPOINT,
    )
    .join("datasets--ArtificialAnalysis--agentperf-v2");
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
    let file = repo
        .join("snapshots")
        .join(COMMIT)
        .join(format!("{SUBSET}.dag.jsonl"));
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let body: String = dag_rows().iter().map(|row| format!("{row}\n")).collect();
    std::fs::write(&file, body).unwrap();

    // Phases come from the document; the flags replace its dataset with the
    // public source.
    let config = write_config(h.artifact_path(), &h.mock.url, json!({}));
    // The document's local file is gone: only the hub file can feed the run.
    std::fs::remove_file(h.artifact_path().join("agentic.dag.jsonl")).unwrap();

    let home_path = home.path().to_str().unwrap().to_owned();
    let result = h.run_env_without(
        &format!(
            "--config {} --public-dataset agentperf_v2 --hf-subset {SUBSET} \
             --cache-bust first_turn_prefix --tokenizer builtin --dispatch centralized \
             --workers-max 1 --export-level raw --no-server-metrics --no-gpu-telemetry --ui none",
            config.display()
        ),
        &[
            ("HF_HOME", home_path.as_str()),
            ("HF_HUB_OFFLINE", "1"),
            ("HF_ENDPOINT", OFFLINE_HF_ENDPOINT),
        ],
        &[
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
        ],
    );
    assert!(result.success(), "{}", result.output());
    let records = result.artifacts.raw_records();
    let mut conversations: Vec<_> = records
        .iter()
        .map(|record| record["metadata"]["conversation_id"].as_str().unwrap())
        .collect();
    conversations.sort_unstable();
    assert_eq!(
        conversations,
        ["fork", "root", "root", "sub"],
        "{records:#?}"
    );
    let fork = records
        .iter()
        .find(|record| record["metadata"]["conversation_id"] == "fork")
        .unwrap();
    let fork_contents = contents(fork);
    assert!(fork_contents[1].starts_with("[rid:"), "{fork:#}");
    assert_eq!(fork_contents.last().unwrap(), "fork-u0");
}

// ---------------------------------------------------------------------------
// `--scenario agentperf-v2`: the real loop rules on a fast loop.
//
// The scenario's fixed rules (900 s burn-in, 300 s ramp) are loop-timeline
// quantities. Real time in agentic replay comes only from authored turn
// `delay`s (none here), each lane's start offset from its entry instant (zero:
// every lane enters exactly on a turn timestamp), and the primer ramp (one
// primer fires at `ramp * 0 / 1 = 0`). So the run crosses an hour-long loop
// in as many request round trips as it has turns.
//
// Four one-hour-loop roots, timestamps in loop milliseconds:
//
//   A: 0, 450_000          B: 900_000, 1_350_000
//   C: 1_800_000, 2_250_000  D: 2_500_000, 2_700_000, 3_150_000, 3_600_000
//
// The loop is 3_600_000 ms (the last root's last turn). Lane `i` enters at
// `(i * slice - 900_000) mod loop`: lane 0 at 2_700_000 (inside D, so D-0 is
// its one primer and it resumes at D-1), and at concurrency 2 lane 1 at
// 900_000 (B's start, no primer).
// ---------------------------------------------------------------------------

const LOOP_ROOTS: [(&str, &[u64]); 4] = [
    ("A", &[0, 450_000]),
    ("B", &[900_000, 1_350_000]),
    ("C", &[1_800_000, 2_250_000]),
    ("D", &[2_500_000, 2_700_000, 3_150_000, 3_600_000]),
];

fn loop_rows() -> Vec<Value> {
    LOOP_ROOTS
        .iter()
        .map(|(root, stamps)| {
            let turns: Vec<Value> = stamps
                .iter()
                .enumerate()
                .map(|(index, timestamp)| {
                    let user = json!({"role": "user", "content": format!("loop-{root}-{index}")});
                    let messages = if index == 0 {
                        vec![json!({"role": "system", "content": "loop-sys"}), user]
                    } else {
                        let reply = format!("recorded-{root}-{}", index - 1);
                        vec![json!({"role": "assistant", "content": reply}), user]
                    };
                    json!({"messages": messages, "max_tokens": 4, "timestamp": timestamp})
                })
                .collect();
            json!({"session_id": root, "context_mode": "deltas_with_responses", "turns": turns})
        })
        .collect()
}

fn loop_mock() -> MockServerConfig {
    MockServerConfig {
        workers: 8,
        no_tokenizer: true,
        ttft: 5.0,
        itl: 1.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        request_capture_capacity: 1024,
        ..MockServerConfig::default()
    }
}

/// `loop-D-3` style label of a record's request: its last user message.
fn loop_turn(record: &Value) -> String {
    let last = last_user(record);
    let start = last.find("loop-").unwrap_or_else(|| panic!("{record:#}"));
    last[start + "loop-".len()..].to_owned()
}

fn sorted(mut labels: Vec<String>) -> Vec<String> {
    labels.sort_unstable();
    labels
}

fn labels(names: &[&str]) -> Vec<String> {
    sorted(names.iter().map(|name| (*name).to_owned()).collect())
}

/// Every turn of the [`loop_rows`] loop, each measured exactly once.
const LOOP_TURNS: &[&str] = &[
    "A-0", "A-1", "B-0", "B-1", "C-0", "C-1", "D-0", "D-1", "D-2", "D-3",
];

/// Every loop-run invariant shared by the local-file and public forms.
/// Returns the profiling records in issue order.
fn assert_loop_run(
    result: &RunResult,
    elapsed: std::time::Duration,
    concurrency: usize,
    loop_turns: &[&str],
) -> Vec<Value> {
    assert!(result.success(), "{}", result.output());
    let output = result.output();
    // Ended on its own: every lane passed its slice, well before the default
    // 12-hour limit and without a grace wait.
    assert!(elapsed.as_secs() < 120, "took {elapsed:?}: {output}");
    assert!(
        output.contains(&format!(
            "Loop: 4 of 4 roots, 1.0 hours, {concurrency} lanes"
        )),
        "{output}"
    );
    for lane in 0..concurrency {
        assert!(
            output.contains(&format!("Loop: lane {lane} passed its slice")),
            "lane {lane}: {output}"
        );
    }
    assert!(
        output.contains("Loop: lane ") && output.contains("passed its slice, 0 left"),
        "{output}"
    );
    assert!(!output.contains("slices unfinished"), "{output}");

    let raw = result.artifacts.raw_records();
    assert!(raw.iter().all(|record| record["status"] == 200), "{raw:#?}");

    // One primer: lane 0 enters between D-0 and D-1 and primes D-0's history
    // with a one-token request. No other lane is mid-session at its entry.
    let primers: Vec<&Value> = raw
        .iter()
        .filter(|record| record["metadata"]["benchmark_phase"] == "warmup")
        .collect();
    assert_eq!(primers.len(), 1, "{primers:#?}");
    let primer = primers[0];
    assert_eq!(loop_turn(primer), "D-0", "{primer:#}");
    let budget = primer["payload"]
        .get("max_completion_tokens")
        .or_else(|| primer["payload"].get("max_tokens"));
    assert_eq!(budget, Some(&json!(1)), "{primer:#}");
    assert!(primer["metadata"].get("slice_lane").is_none(), "{primer:#}");

    let mut profiling: Vec<Value> = raw
        .iter()
        .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
        .cloned()
        .collect();
    profiling.sort_by_key(|record| record["metadata"]["credit_issued_ns"].as_u64());
    assert_eq!(profiling.len() + 1, raw.len(), "{raw:#?}");
    // Each profiling request is exactly one of: measured in a lane's slice,
    // or sent for load (burn-in or overrun).
    for record in &profiling {
        let metadata = &record["metadata"];
        let outside = metadata.get("outside_slice") == Some(&json!(true));
        let lane = metadata.get("slice_lane").and_then(Value::as_u64);
        assert!(outside != lane.is_some(), "{record:#}");
        if let Some(lane) = lane {
            assert!((lane as usize) < concurrency, "{record:#}");
        }
    }

    // The records export carries the same slice columns as the raw export.
    let rows = result.artifacts.jsonl();
    let slice_of = |rows: &[Value]| {
        sorted(
            rows.iter()
                .filter(|row| row["metadata"]["benchmark_phase"] == "profiling")
                .map(|row| {
                    format!(
                        "{}|{}|{}",
                        row["metadata"]["x_correlation_id"],
                        row["metadata"]["slice_lane"],
                        row["metadata"]["outside_slice"]
                    )
                })
                .collect(),
        )
    };
    assert_eq!(slice_of(&rows), slice_of(&profiling));

    // Together the slices replay every loop turn exactly once, and the
    // aggregate measures only those.
    let measured: Vec<String> = profiling
        .iter()
        .filter(|record| record["metadata"].get("slice_lane").is_some())
        .map(loop_turn)
        .collect();
    assert_eq!(
        sorted(measured.clone()),
        labels(loop_turns),
        "{profiling:#?}"
    );
    let aggregate = result.artifacts.json();
    assert_eq!(
        aggregate["request_count"]["avg"].as_f64(),
        Some(measured.len() as f64),
        "{aggregate}"
    );
    profiling
}

fn lane_turns(profiling: &[Value], lane: u64) -> Vec<String> {
    sorted(
        profiling
            .iter()
            .filter(|record| record["metadata"]["slice_lane"].as_u64() == Some(lane))
            .map(loop_turn)
            .collect(),
    )
}

fn outside_turns(profiling: &[Value]) -> Vec<String> {
    profiling
        .iter()
        .filter(|record| record["metadata"]["outside_slice"] == true)
        .map(loop_turn)
        .collect()
}

fn run_loop_file(h: &AIPerfHarness, concurrency: usize) -> (RunResult, std::time::Duration) {
    run_loop_file_on(h, concurrency, "--workers-max 1")
}

/// [`run_loop_file`] with the process topology spelled by `topology`.
fn run_loop_file_on(
    h: &AIPerfHarness,
    concurrency: usize,
    topology: &str,
) -> (RunResult, std::time::Duration) {
    let dag = h.artifact_path().join("loop.dag.jsonl");
    let body: String = loop_rows().iter().map(|row| format!("{row}\n")).collect();
    std::fs::write(&dag, body).unwrap();
    let started = std::time::Instant::now();
    let result = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {} --custom-dataset-type dag_jsonl --concurrency {concurrency} \
             --tokenizer builtin --dispatch centralized {topology} --export-level raw \
             --no-server-metrics --no-gpu-telemetry --ui none",
            h.mock.url,
            dag.display()
        ),
        300,
    );
    (result, started.elapsed())
}

/// One lane covers the whole loop: it primes D-0, burns in D-1 and D-2,
/// measures D-3 and, after wrapping to A on lap 1, every turn through D-2;
/// the lap-1 D-3 lies past its slice, so the lane retires and the run ends.
#[tokio::test]
async fn agentperf_v2_loop_one_lane_burns_in_measures_the_loop_and_finishes() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let (result, elapsed) = run_loop_file(&h, 1);
    let profiling = assert_loop_run(&result, elapsed, 1, LOOP_TURNS);
    let issued: Vec<String> = profiling.iter().map(loop_turn).collect();
    assert_eq!(
        issued,
        [
            "D-1", "D-2", "D-3", "A-0", "A-1", "B-0", "B-1", "C-0", "C-1", "D-0", "D-1", "D-2",
            "D-3"
        ],
        "{profiling:#?}"
    );
    // Burn-in (lap 0 D-1, D-2) and the lap-1 D-3 past the slice are load only.
    assert_eq!(outside_turns(&profiling), ["D-1", "D-2", "D-3"]);
    assert_eq!(profiling[0]["metadata"]["outside_slice"], true);
    assert_eq!(profiling[2]["metadata"]["slice_lane"], 0);
    assert_eq!(profiling[12]["metadata"]["outside_slice"], true);
    // The trajectory engine's agentic replay derives `X-Session-Affinity`
    // from the correlation id for AgentPerf v2, matching the oracle fork's
    // default; the AgentX v1.0.12 scenario keeps it off.
    assert_chat_session_affinity_derived(&h.mock.state.request_captures());
}

/// Two lanes split the loop at 30 minutes: lane 0 measures D-3 through B-1
/// after burning in D-1 and D-2, lane 1 measures C-0 through D-2 after
/// burning in B. The lane that finishes first keeps replaying unmeasured
/// until the other passes its slice.
#[tokio::test]
async fn agentperf_v2_loop_two_lanes_split_the_loop_into_slices() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let (result, elapsed) = run_loop_file(&h, 2);
    let profiling = assert_loop_run(&result, elapsed, 2, LOOP_TURNS);
    assert_eq!(
        lane_turns(&profiling, 0),
        labels(&["A-0", "A-1", "B-0", "B-1", "D-3"])
    );
    assert_eq!(
        lane_turns(&profiling, 1),
        labels(&["C-0", "C-1", "D-0", "D-1", "D-2"])
    );
    // Burn-in and the first request past each slice are always sent; overrun
    // requests of the earlier-finishing lane add to them.
    let outside = outside_turns(&profiling);
    for required in ["D-1", "D-2", "C-0", "B-0", "B-1", "D-3"] {
        assert!(
            outside.iter().any(|turn| turn == required),
            "{required}: {outside:?}"
        );
    }
    assert!(outside.len() >= 6, "{outside:?}");
}

/// The loop across two worker groups behind the controller: the controller's
/// one driver places lanes, stamps every node's slice marks and retires lanes
/// from the worker groups' returns; each worker group rebuilds the nodes it is
/// handed and records them with the marks the controller stamped. The run
/// meets every single-process loop invariant (one one-token primer, every loop
/// turn measured exactly once across the slices, `request_count` equal to the
/// slice requests, ending on its own), and both worker groups execute nodes.
#[tokio::test]
async fn agentperf_v2_loop_runs_across_two_worker_groups() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let (result, elapsed) = run_loop_file_on(&h, 2, "--worker-groups 2");
    assert!(
        result
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "two worker groups run behind the controller: {}",
        result.output()
    );
    let profiling = assert_loop_run(&result, elapsed, 2, LOOP_TURNS);
    // The split is the single-process two-lane split: the slice marks are the
    // controller driver's, not a worker group's.
    assert_eq!(
        lane_turns(&profiling, 0),
        labels(&["A-0", "A-1", "B-0", "B-1", "D-3"])
    );
    assert_eq!(
        lane_turns(&profiling, 1),
        labels(&["C-0", "C-1", "D-0", "D-1", "D-2"])
    );
    let outside = outside_turns(&profiling);
    for required in ["D-1", "D-2", "C-0", "B-0", "B-1", "D-3"] {
        assert!(
            outside.iter().any(|turn| turn == required),
            "{required}: {outside:?}"
        );
    }
    // Every request was a controller-routed node, and both worker groups
    // executed nodes, so the marks crossed the wire to each of them rather
    // than surviving on one local path. The controller's issuer reports its
    // placements per worker group id.
    let raw = result.artifacts.raw_records();
    let output = result.output();
    let summary = output
        .lines()
        .find(|line| line.contains("controller-owned agentic routing completed every phase"))
        .unwrap_or_else(|| panic!("no routing summary: {output}"));
    assert!(
        summary.contains(&format!("issued={} ", raw.len()))
            && summary.contains(&format!("normal={} ", raw.len())),
        "{summary}"
    );
    let placements = &summary[summary.find("placements={").expect(summary)..];
    for group in [0, 1] {
        assert!(
            placements.contains(&format!("{{{group}: "))
                || placements.contains(&format!(", {group}: ")),
            "worker group {group} executed no node: {summary}"
        );
    }
    // The run-scoped affinity default reaches every worker group's transport.
    assert_chat_session_affinity_derived(&h.mock.state.request_captures());
}

/// The documented public form: `--scenario agentperf-v2 --public-dataset
/// agentperf_v2 --hf-subset <model>/public`, from an offline hub cache.
#[tokio::test]
async fn agentperf_v2_loop_runs_from_the_public_dataset() {
    const COMMIT: &str = "89abcdef0123456789abcdef0123456789abcdef";
    const SUBSET: &str = "kimi-k3/public";
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let home = tempfile::tempdir().expect("hub cache home");
    // A mirror must not consume the public Hub's cache. Seed the exact
    // authority-scoped root selected by the production loader.
    let repo = aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.path().join("hub"),
        OFFLINE_HF_ENDPOINT,
    )
    .join("datasets--ArtificialAnalysis--agentperf-v2");
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
    let file = repo
        .join("snapshots")
        .join(COMMIT)
        .join(format!("{SUBSET}.dag.jsonl"));
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let body: String = loop_rows().iter().map(|row| format!("{row}\n")).collect();
    std::fs::write(&file, body).unwrap();

    let home_path = home.path().to_str().unwrap().to_owned();
    let started = std::time::Instant::now();
    let result = h.run_env_without(
        &format!(
            "--scenario agentperf-v2 --public-dataset agentperf_v2 --hf-subset {SUBSET} \
             --model {DEFAULT_MODEL} --url {} --endpoint-type chat --concurrency 1 \
             --tokenizer builtin --dispatch centralized --workers-max 1 --export-level raw \
             --no-server-metrics --no-gpu-telemetry --ui none",
            h.mock.url
        ),
        &[
            ("HF_HOME", home_path.as_str()),
            ("HF_HUB_OFFLINE", "1"),
            ("HF_ENDPOINT", OFFLINE_HF_ENDPOINT),
        ],
        &[
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
        ],
    );
    let profiling = assert_loop_run(&result, started.elapsed(), 1, LOOP_TURNS);
    assert_eq!(outside_turns(&profiling), ["D-1", "D-2", "D-3"]);
}

/// The published AgentPerf v2 shape on the real loop: every turn carries a
/// timestamp, later turns a `delay` and tool-call history instead of a user
/// message, tools ride only the first turn, no turn authors `max_tokens`, and
/// B's first turn spawns a title child stamped before it (at 0 ms, as the
/// published titles are). One lane enters inside D (one primer), then wraps
/// through A, B (with its title) and C back into D.
///
/// The primer still caps at one token through the active generation field,
/// while every profiling request sends no cap, as the oracle's chat formatter
/// omits an absent `max_tokens`. The recycled B is not held behind its own
/// title: dag_jsonl trees take no recorded cross-stream predecessors.
#[tokio::test]
async fn agentperf_v2_loop_replays_uncapped_published_shape() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/dag/agentperf_v2_uncapped.dag.jsonl");
    let started = std::time::Instant::now();
    let result = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {} --custom-dataset-type dag_jsonl --concurrency 1 \
             --tokenizer builtin --dispatch centralized --workers-max 1 --export-level raw \
             --no-server-metrics --no-gpu-telemetry --ui none",
            h.mock.url,
            fixture.display()
        ),
        300,
    );
    // The shared loop invariants: one one-token primer outside every slice,
    // records-export slice parity, each loop turn (the title included)
    // measured exactly once, and `request_count` equal to the slice requests.
    let profiling = assert_loop_run(
        &result,
        started.elapsed(),
        1,
        &[
            "A-0", "A-1", "B-0", "B-1", "C-0", "C-1", "D-0", "D-1", "D-2", "D-3", "T-0",
        ],
    );
    let raw = result.artifacts.raw_records();
    let cap = |record: &Value| {
        ["max_tokens", "max_completion_tokens", "max_output_tokens"]
            .into_iter()
            .filter_map(|field| {
                record["payload"]
                    .get(field)
                    .map(|value| (field, value.clone()))
            })
            .collect::<Vec<_>>()
    };
    let primer = raw
        .iter()
        .find(|record| record["metadata"]["phase_kind"] == "warmup")
        .expect("one primer");
    assert_eq!(
        cap(primer),
        [("max_completion_tokens", json!(1))],
        "{primer:#}"
    );
    for record in &profiling {
        assert!(cap(record).is_empty(), "{record:#}");
        // Tools authored on a root's first turn ride its every later request;
        // the spawned title starts a fresh history without them.
        if loop_turn(record) == "T-0" {
            assert!(record["payload"].get("tools").is_none(), "{record:#}");
        } else {
            assert_eq!(
                record["payload"]["tools"][0]["function"]["name"], "bash",
                "{record:#}"
            );
        }
    }
    let issued: Vec<String> = profiling.iter().map(loop_turn).collect();
    assert_eq!(
        issued,
        [
            "D-1", "D-2", "D-3", "A-0", "A-1", "B-0", "T-0", "B-1", "C-0", "C-1", "D-0", "D-1",
            "D-2", "D-3"
        ],
        "{profiling:#?}"
    );
    assert_eq!(outside_turns(&profiling), ["D-1", "D-2", "D-3"]);
}

/// A request payload with its first-turn-prefix cache-bust marker (a leading
/// `[rid:...]` paragraph of a message's text) removed, so the two engines'
/// bodies compare on the recorded content alone.
fn without_marker(payload: &Value) -> Value {
    let mut payload = payload.clone();
    if let Some(messages) = payload["messages"].as_array_mut() {
        for message in messages {
            if let Some(text) = message["content"].as_str()
                && text.starts_with("[rid:")
                && let Some((_, rest)) = text.split_once("\n\n")
            {
                message["content"] = Value::String(rest.to_owned());
            }
        }
    }
    payload
}

#[tokio::test]
async fn agentperf_v2_loop_accepts_authored_tstar_window() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let (result, elapsed) =
        run_loop_file_on(&h, 1, "--trajectory-start-min-ratio 0.25 --workers-max 1");
    assert_loop_run(&result, elapsed, 1, LOOP_TURNS);
}

/// The published AgentPerf v2 shape (`deltas_with_responses`) on the graph
/// engine replays the same loop as the trajectory engine, request for
/// request: the same measured turns, a one-token primer and uncapped
/// profiling requests, and identical bodies for every turn apart from the
/// cache-bust marker. Every assistant message on the wire is a recorded one;
/// the server's live replies are measured and discarded, never threaded back.
#[tokio::test]
async fn agentperf_v2_graph_loop_replays_recorded_replies_like_trajectory() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/dag/agentperf_v2_uncapped.dag.jsonl");
    // Each engine writes its own artifact directory, so neither run's
    // artifacts overwrite the other's.
    let run_with = |engine: &str, extra: &str, name: &str| {
        let started = std::time::Instant::now();
        let result = h.run_timeout_in_artifact_dir(
            &format!(
                "--scenario agentperf-v2 --replay-engine {engine} --model {DEFAULT_MODEL} \
                 --url {} --endpoint-type chat --input-file {} --custom-dataset-type dag_jsonl \
                 --concurrency 1 --tokenizer builtin --dispatch centralized --workers-max 1 \
                 --export-level raw --no-server-metrics --no-gpu-telemetry --ui none {extra}",
                h.mock.url,
                fixture.display()
            ),
            300,
            &h.artifact_path().join(name),
        );
        let elapsed = started.elapsed();
        (result, elapsed)
    };
    let run = |engine: &str| run_with(engine, "", engine);
    let loop_turns = [
        "A-0", "A-1", "B-0", "B-1", "C-0", "C-1", "D-0", "D-1", "D-2", "D-3", "T-0",
    ];
    let (graph, graph_elapsed) = run("graph");
    let graph_profiling = assert_loop_run(&graph, graph_elapsed, 1, &loop_turns);
    let (trajectory, trajectory_elapsed) = run("trajectory");
    let trajectory_profiling = assert_loop_run(&trajectory, trajectory_elapsed, 1, &loop_turns);

    let primer = graph
        .artifacts
        .raw_records()
        .into_iter()
        .find(|record| record["metadata"]["benchmark_phase"] == "warmup")
        .expect("one primer");
    // Priming sends D-0's recorded history and caps its uncapped turn at one
    // token through the endpoint's generation field.
    assert_eq!(
        primer["payload"]["max_completion_tokens"],
        json!(1),
        "{primer:#}"
    );
    for record in &graph_profiling {
        let payload = &record["payload"];
        for field in ["max_tokens", "max_completion_tokens", "max_output_tokens"] {
            assert!(payload.get(field).is_none(), "{record:#}");
        }
        // The recorded replies, never the live ones: every assistant message
        // is a recorded tool call.
        for message in payload["messages"].as_array().expect("messages") {
            if message["role"] == "assistant" {
                assert!(
                    message["tool_calls"][0]["id"]
                        .as_str()
                        .is_some_and(|id| id.starts_with("call-")),
                    "a live reply reached the history: {record:#}"
                );
            }
        }
    }
    // The same turns, measured and sent for load alike, with identical bodies.
    let bodies = |profiling: &[Value]| {
        sorted(
            profiling
                .iter()
                .map(|record| {
                    format!(
                        "{}|{}|{}",
                        loop_turn(record),
                        record["metadata"].get("slice_lane").is_some(),
                        without_marker(&record["payload"])
                    )
                })
                .collect(),
        )
    };
    assert_eq!(bodies(&graph_profiling), bodies(&trajectory_profiling));
    // Each measured request reports its whole recorded prompt, tools
    // included, as its input length, exactly as the trajectory engine does.
    // A simulated (`--dry-run`) run reports the length the lowering stamped,
    // free of the cache-bust marker each run mints differently; a per-turn
    // delta instead of the whole history would fall short of it.
    let input_lengths = |result: &RunResult| {
        let labels: std::collections::BTreeMap<String, String> = result
            .artifacts
            .raw_records()
            .iter()
            .map(|record| {
                (
                    record["metadata"]["x_request_id"]
                        .as_str()
                        .expect("x_request_id")
                        .to_owned(),
                    loop_turn(record),
                )
            })
            .collect();
        result
            .artifacts
            .jsonl()
            .iter()
            .filter(|row| row["metadata"]["slice_lane"].is_u64())
            .map(|row| {
                let request = row["metadata"]["x_request_id"].as_str().unwrap();
                (
                    labels
                        .get(request)
                        .unwrap_or_else(|| panic!("no raw record for {row:#}"))
                        .clone(),
                    row["metrics"]["input_sequence_length"]["value"]
                        .as_i64()
                        .expect("input_sequence_length"),
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let (graph_dry, graph_dry_elapsed) = run_with("graph", "--dry-run", "graph-dry");
    assert_loop_run(&graph_dry, graph_dry_elapsed, 1, &loop_turns);
    let (trajectory_dry, trajectory_dry_elapsed) =
        run_with("trajectory", "--dry-run", "trajectory-dry");
    assert_loop_run(&trajectory_dry, trajectory_dry_elapsed, 1, &loop_turns);
    let graph_lengths = input_lengths(&graph_dry);
    assert_eq!(graph_lengths.len(), loop_turns.len());
    assert_eq!(graph_lengths, input_lengths(&trajectory_dry));
    assert!(
        graph_lengths["A-1"] > graph_lengths["A-0"],
        "{graph_lengths:?}"
    );
    assert!(
        graph_lengths["D-3"] > graph_lengths["D-2"],
        "{graph_lengths:?}"
    );
    let resumed = graph_profiling
        .iter()
        .find(|record| loop_turn(record) == "D-1")
        .expect("lane 0 resumes D at turn 1");
    // Entering D at turn 1 back-fills turn 0 from the dataset.
    assert_eq!(
        contents(resumed)
            .iter()
            .filter(|text| text.contains("loop-D-0"))
            .count(),
        1,
        "{resumed:#}"
    );
}

/// The recorded-response loop on the graph engine across two worker groups
/// (credit protocol v11): the controller drives the lanes, each worker group
/// rebuilds the lane instances it is handed from its own lowering, and the run
/// measures the single-process turns with the single-process bodies.
#[tokio::test]
async fn agentperf_v2_graph_loop_replays_recorded_replies_across_worker_groups() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/dag/agentperf_v2_uncapped.dag.jsonl");
    let run = |name: &str, topology: &str| {
        let started = std::time::Instant::now();
        let result = h.run_timeout_in_artifact_dir(
            &format!(
                "--scenario agentperf-v2 --replay-engine graph --model {DEFAULT_MODEL} \
                 --url {} --endpoint-type chat --input-file {} --custom-dataset-type dag_jsonl \
                 --concurrency 1 --tokenizer builtin --export-level raw --no-server-metrics \
                 --no-gpu-telemetry --ui none {topology}",
                h.mock.url,
                fixture.display()
            ),
            300,
            &h.artifact_path().join(name),
        );
        let elapsed = started.elapsed();
        (result, elapsed)
    };
    let loop_turns = [
        "A-0", "A-1", "B-0", "B-1", "C-0", "C-1", "D-0", "D-1", "D-2", "D-3", "T-0",
    ];
    let (local, local_elapsed) = run("local", "");
    let local_profiling = assert_loop_run(&local, local_elapsed, 1, &loop_turns);
    let (distributed, distributed_elapsed) = run("distributed", "--worker-groups 2");
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "two worker groups run behind the controller: {}",
        distributed.output()
    );
    let distributed_profiling = assert_loop_run(&distributed, distributed_elapsed, 1, &loop_turns);
    let bodies = |profiling: &[Value]| {
        sorted(
            profiling
                .iter()
                .map(|record| {
                    format!(
                        "{}|{}|{}",
                        loop_turn(record),
                        record["metadata"].get("slice_lane").is_some(),
                        without_marker(&record["payload"])
                    )
                })
                .collect(),
        )
    };
    assert_eq!(bodies(&distributed_profiling), bodies(&local_profiling));
}

/// The published uncapped `deltas_with_responses` shape runs unmodified on
/// the Anthropic Messages endpoint on the graph engine. Messages requires a
/// cap: the oracle's formatter sends `authored or 1024` and its worker
/// overrides a primer's cap to one token. So each primer sends `max_tokens: 1`
/// and every other request sends `max_tokens: 1024`, on the dialect's one cap
/// field.
///
/// The trajectory engine refuses this file on `messages` before any request:
/// its recorded source programs compile for Chat only
/// (`message_programs.rs`). Its primer binding is covered by the dataset
/// crate's `messages_default_cap_yields_to_the_primer_limit`.
#[tokio::test]
async fn agentperf_v2_graph_loop_caps_uncapped_primers_on_messages() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/dag/agentperf_v2_uncapped.dag.jsonl");
    let result = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --replay-engine graph --model {DEFAULT_MODEL} \
             --url {} --endpoint-type messages --input-file {} --custom-dataset-type dag_jsonl \
             --concurrency 1 --tokenizer builtin --dispatch centralized --workers-max 1 \
             --export-level raw --no-server-metrics --no-gpu-telemetry --ui none",
            h.mock.url,
            fixture.display()
        ),
        300,
    );
    assert!(result.success(), "{}", result.output());
    let output = result.output();
    assert!(output.contains("passed its slice, 0 left"), "{output}");
    assert!(!output.contains("slices unfinished"), "{output}");

    let raw = result.artifacts.raw_records();
    assert!(raw.iter().all(|record| record["status"] == 200), "{raw:#?}");
    let cap = |record: &Value| {
        ["max_tokens", "max_completion_tokens", "max_output_tokens"]
            .into_iter()
            .filter_map(|field| {
                record["payload"]
                    .get(field)
                    .map(|value| (field, value.clone()))
            })
            .collect::<Vec<_>>()
    };
    // Graph primers run in the synthetic warmup phase, which is excluded from
    // results; the records export marks them with the warmup benchmark phase.
    let primer_ids: Vec<String> = result
        .artifacts
        .jsonl()
        .iter()
        .filter(|row| row["metadata"]["benchmark_phase"] == "warmup")
        .map(|row| row["metadata"]["x_request_id"].as_str().unwrap().to_owned())
        .collect();
    assert!(!primer_ids.is_empty(), "{output}");
    let mut others = 0;
    for record in &raw {
        let id = record["metadata"]["x_request_id"].as_str().unwrap();
        let expected = if primer_ids.iter().any(|primer| primer == id) {
            1
        } else {
            others += 1;
            1024
        };
        assert_eq!(cap(record), [("max_tokens", json!(expected))], "{record:#}");
        assert!(record["payload"]["messages"].is_array(), "{record:#}");
    }
    assert_eq!(primer_ids.len() + others, raw.len());
    assert!(others >= 11, "every loop turn is replayed: {raw:#?}");
}

/// The published recorded-response fixture cannot run Messages on trajectory:
/// preparation rejects its source programs before a primer reaches the server.
#[tokio::test]
async fn agentperf_v2_trajectory_refuses_messages_source_programs_before_priming() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/dag/agentperf_v2_uncapped.dag.jsonl");
    let result = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --replay-engine trajectory --model {DEFAULT_MODEL} \
             --url {} --endpoint-type messages --input-file {} --custom-dataset-type dag_jsonl \
             --concurrency 1 --tokenizer builtin --dispatch centralized --workers-max 1 \
             --export-level raw --no-server-metrics --no-gpu-telemetry --ui none",
            h.mock.url,
            fixture.display()
        ),
        300,
    );
    let diagnostics = result.output();
    assert!(!result.success(), "{diagnostics}");
    assert!(diagnostics.contains("preparation_failed"), "{diagnostics}");
    assert!(
        diagnostics
            .contains("recorded source programs require independently compiled Chat messages"),
        "{diagnostics}"
    );
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
        "the refusal must precede every request: {diagnostics}"
    );
}

/// Completions has no first-turn-prefix cache bust, which AgentPerf v2 requires.
#[tokio::test]
async fn agentperf_v2_refuses_completions_without_cache_bust() {
    let h = AIPerfHarness::new_with(loop_mock()).await;
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/dag/agentperf_v2_uncapped.dag.jsonl");
    let result = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --model {DEFAULT_MODEL} \
             --url {} --endpoint-type completions --input-file {} --custom-dataset-type dag_jsonl \
             --concurrency 1 --tokenizer builtin --dispatch centralized --workers-max 1 \
             --export-level raw --no-server-metrics --no-gpu-telemetry --ui none",
            h.mock.url,
            fixture.display()
        ),
        300,
    );
    let diagnostics = result.output();
    assert!(!result.success(), "{diagnostics}");
    assert!(
        diagnostics.contains("endpoint.cache_bust.v1"),
        "{diagnostics}"
    );
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
        "the refusal must precede every request: {diagnostics}"
    );
}
