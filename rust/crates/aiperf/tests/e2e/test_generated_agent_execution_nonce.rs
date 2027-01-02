// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--agent-execution-nonce <uuid>` on a `generated_agent` run, end to end
//! through `aiperf profile`.
//!
//! The harness wire session IDs derive from the run's execution nonce, which
//! the native parent derives from the resolved benchmark ID. Authoring one
//! replays an earlier run's identity: two runs with the same nonce send identical
//! `x-claude-code-session-id` headers and derive the same default `run` salt
//! (the plan context's `effective_salt`), and the plan-context artifact records
//! the nonce's canonical spelling, marks its origin as authored and labels the
//! run as a replayed identity. A run
//! without the flag is the control: its fresh benchmark ID derives a nonce and
//! sends session IDs neither replayed run sent, so the comparison is not vacuous. Identity
//! derives from the nonce's canonical spelling, so an uppercase `urn:uuid:`
//! copy of the same nonce replays the same session IDs too.

use std::collections::BTreeSet;
use std::path::Path;

use aiperf_workloads::graph::generated_agent::{GeneratorConfig, TreePlanner};
use serde_json::Value;

use crate::common::*;

/// Two trees of three turns: two root sessions, so two wire session IDs.
/// The planner's default behavior adds tool turns, so the request count is
/// read from the plan rather than assumed.
const PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
num_sessions = 2
concurrent_sessions = 1
restart_delay_ms = { kind = "fixed", value = 0 }
[trajectory]
turns = { kind = "fixed", value = 3 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
"#;

/// The profile's planned request count, from the same planner the run loads.
fn planned_requests() -> usize {
    let config = GeneratorConfig::parse(PROFILE).unwrap().resolve().unwrap();
    let planner = TreePlanner::new(config).unwrap();
    let count = planner
        .tree_count()
        .expect("a bounded streams profile has a tree count");
    (0..count)
        .map(|index| planner.plan_tree(index).unwrap().nodes.len())
        .sum()
}

const AUTHORED_NONCE: &str = "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f";

/// The `run` salt [`AUTHORED_NONCE`] derives: its high 64 bits.
const AUTHORED_NONCE_SALT: u64 = 0x6f1c_2d3e_4a5b_4c6d;

/// [`AUTHORED_NONCE`] in a non-canonical spelling `Uuid::parse_str` accepts.
const AUTHORED_NONCE_URN_UPPERCASE: &str = "urn:uuid:6F1C2D3E-4A5B-4C6D-8E7F-9A0B1C2D3E4F";

/// A capturing mock with fixed TTFT and ITL; the run's server-metrics scrapes
/// are captured too, so the ring leaves headroom for them.
fn capturing_mock() -> MockServerConfig {
    let mut config = tuned_mock_config(2.0, 0.1);
    config.request_capture_capacity = planned_requests() + 4_096;
    config
}

/// One Claude Code dialect run on a fresh capturing mock. The harness owns the
/// artifact directory and the captures, so it is returned alongside.
async fn run(profile: &Path, extra: &str) -> (AIPerfHarness, RunResult) {
    let h = AIPerfHarness::new_with(capturing_mock()).await;
    let result = h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --agent-harness-headers claude-code --export-level raw --ui simple {extra}",
        h.mock.url,
        profile.display()
    ));
    assert!(result.success(), "{}", result.output());
    (h, result)
}

/// Every chat request's `x-claude-code-session-id`, in send order.
fn session_ids(h: &AIPerfHarness) -> Vec<String> {
    let ids: Vec<String> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| {
            let value = capture
                .header("x-claude-code-session-id")
                .unwrap_or_else(|| panic!("a Claude Code request names its session"));
            std::str::from_utf8(value)
                .expect("a UTF-8 header value")
                .to_owned()
        })
        .collect();
    assert_eq!(ids.len(), planned_requests(), "the whole plan is sent");
    ids
}

/// Raw prompt content proves the default salt's effect, not just its metadata.
fn wire_messages(h: &AIPerfHarness) -> Vec<Value> {
    h.mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap()["messages"].clone())
        .collect()
}

fn plan_context(result: &RunResult) -> Value {
    result
        .artifacts
        .read_json_file("**/generated_agent_plan_context.json")
}

fn weaker_conditions(context: &Value) -> Vec<&str> {
    context["weaker_conditions"]
        .as_array()
        .unwrap_or_else(|| panic!("the plan context lists weaker conditions: {context}"))
        .iter()
        .map(|label| label.as_str().expect("a label is a string"))
        .collect()
}

#[tokio::test]
async fn an_authored_execution_nonce_replays_the_wire_session_ids() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("agent.toml");
    std::fs::write(&profile, PROFILE).unwrap();

    let flag = format!("--agent-execution-nonce {AUTHORED_NONCE}");
    let (first_harness, first) = run(&profile, &flag).await;
    let (second_harness, second) = run(&profile, &flag).await;
    let (respelled_harness, respelled) = run(
        &profile,
        &format!("--agent-execution-nonce {AUTHORED_NONCE_URN_UPPERCASE}"),
    )
    .await;

    for result in [&first, &second, &respelled] {
        let context = plan_context(result);
        assert_eq!(context["execution_nonce"], AUTHORED_NONCE, "{context}");
        assert_eq!(context["execution_nonce_origin"], "authored", "{context}");
        assert_eq!(context["replayed_identity"], true, "{context}");
        // The default `run` salt is the nonce's high 64 bits, so a replayed
        // nonce, in any spelling, replays the block-label salt too.
        assert_eq!(context["salt"], "run", "{context}");
        assert_eq!(
            context["effective_salt"].as_u64(),
            Some(AUTHORED_NONCE_SALT),
            "{context}"
        );
        assert!(
            weaker_conditions(&context)
                .iter()
                .any(|label| label.starts_with("authored execution_nonce: this run replays")),
            "an authored nonce is labelled a replayed identity: {context}"
        );
    }

    let replayed = session_ids(&first_harness);
    assert_eq!(
        replayed,
        session_ids(&second_harness),
        "the same authored nonce sends the same wire session IDs"
    );
    assert_eq!(
        replayed,
        session_ids(&respelled_harness),
        "another spelling of the same nonce replays the same wire session IDs"
    );
    let replayed_set: BTreeSet<&String> = replayed.iter().collect();
    assert_eq!(replayed_set.len(), 2, "one session ID per planned tree");

    // Control: without the flag the parent mints a fresh nonce, so the run is
    // not a replay and sends none of the replayed session IDs.
    let (minted_harness, minted) = run(&profile, "").await;
    let context = plan_context(&minted);
    assert_derived_provenance(&context);
    let minted_nonce = context["execution_nonce"]
        .as_str()
        .unwrap_or_else(|| panic!("the plan context records the minted nonce: {context}"));
    uuid::Uuid::parse_str(minted_nonce).expect("the minted nonce is a UUID");
    assert_ne!(minted_nonce, AUTHORED_NONCE, "{context}");
    assert_ne!(
        context["effective_salt"].as_u64(),
        Some(AUTHORED_NONCE_SALT),
        "a minted nonce derives a fresh salt: {context}"
    );
    assert!(
        !weaker_conditions(&context)
            .iter()
            .any(|label| label.starts_with("authored execution_nonce")),
        "a minted nonce is not a replayed identity: {context}"
    );
    let fresh = session_ids(&minted_harness);
    assert!(
        fresh.iter().all(|id| !replayed_set.contains(id)),
        "a minted nonce sends fresh session IDs: {fresh:?} vs {replayed:?}"
    );
}

/// The resolved wire does not carry benchmark-ID origin, so the artifact must
/// not claim freshness even for the ordinary fresh-ID control.
fn assert_derived_provenance(context: &Value) {
    assert_eq!(context["execution_nonce_origin"], "minted", "{context}");
    assert!(context["replayed_identity"].is_null(), "{context}");
    assert!(
        weaker_conditions(context).iter().any(|label| {
            label.starts_with("benchmark_id-derived execution_nonce:")
                && label.contains("authored or pinned benchmark_id")
                && label.contains("wire session ids and the default run salt")
                && label.contains("freshness is not established")
        }),
        "derived identity has an explicit conditional replay disclosure: {context}"
    );
}

/// A mounted-run producer can pin a benchmark ID, unlike the public profile
/// CLI. Exercise the real parent's derivation, not a test copy of its hash.
async fn run_pinned(profile: &Path, benchmark_id: &str) -> (AIPerfHarness, RunResult) {
    let h = AIPerfHarness::new_with(capturing_mock()).await;
    let cfg = serde_json::from_value(serde_json::json!({
        "models": {"strategy":"round_robin", "items":[{"name":"generated-model"}]},
        "endpoint": {
            "type":"chat", "urls":[format!("{}/v1/chat/completions", h.mock.url)],
            "url_strategy":"round_robin", "streaming":true,
            "use_legacy_max_tokens":false, "use_server_token_count":true, "per_chunk_usage":false,
            "timeout_seconds":30.0, "connection_reuse":"pooled", "ssl_verify":true,
            "connection_limit":100, "keepalive_timeout":300.0, "download_video_content":false,
            "polling_interval_seconds":0.1, "extra":{}, "headers":{}, "http2":false,
            "wait_for_model_timeout":0.0, "wait_for_model_interval":5.0,
            "wait_for_model_mode":"inference", "proxy_from_env":false
        },
        "datasets": [{"type":"file", "format":"generated_agent", "path":profile,
            "sampling":"sequential", "options":{"harness_headers":"claude-code"}}],
        "tokenizer": {"name":"builtin", "revision":"main", "trust_remote_code":false, "apply_chat_template":false},
        "phases": [{"name":"profiling", "type":"source_paced",
            "exclude_from_results":false, "seamless":false}],
        "runtime": {"workers":1, "workers_min":null, "worker_groups":1, "ui":"none"},
        "transport": {"type":"http"}, "metrics":{"slos":{}, "steady_state":{"enabled":false}},
        "artifacts": {"trace":false, "inputs_path":"inputs.json", "records_path":"profile_export.jsonl",
            "raw_path":"profile_export.raw.jsonl"},
        "export": {
            "visibility":{"dev_mode":false,"show_internal_metrics":false,"show_experimental_metrics":false},
            "genai_perf":{"enabled":false,"json":false,"csv":false},
            "console_txt":{"enabled":false,"width":140,"title":"AIPerf","metrics":{},"model_names":[],
                "usage_diff_threshold_pct":10.0,"osl_mismatch_threshold_pct":5.0,"osl_mismatch_max_tokens":50.0},
            "server_metrics":{"json":false,"csv":false}, "plugin_exporters":[]
        },
        "gpu_telemetry":{"enabled":false,"collector":"dcgm","mode":"summary","metrics_file":null,"urls":[]},
        "server_metrics":{"enabled":false,"formats":["json"],"urls":[],"discovery":{"mode":"auto","namespace":null,"label_selector":null}},
        "network_latency":{"enabled":false,"mean_ms":null,"ping_interval":1.0},
        "trajectory_start_min_ratio":0.0, "trajectory_start_max_ratio":0.0
    })).unwrap();
    let run = aiperf_core::config::model::BenchmarkRun {
        benchmark_id: benchmark_id.to_owned(),
        artifact_dir: h.artifact_path().to_path_buf(),
        cfg,
        cli_command: None,
        label: "pinned generated-agent identity".to_owned(),
        random_seed: None,
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    };
    let mount = tempfile::tempdir().unwrap();
    let path = mount.path().join("run.json");
    std::fs::write(&path, serde_json::to_vec(&run).unwrap()).unwrap();
    // The role requires a concrete API port. Reserve an available loopback
    // port, then release it immediately before starting this sequential role.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    drop(listener);
    let result = h.run_no_server_env(
        &format!("controller --benchmark-run {}", path.display()),
        &[(
            aiperf_core::kubernetes_contracts::vocabulary::ports::API_SERVICE_PORT_ENV,
            &port,
        )],
    );
    assert!(result.success(), "{}", result.output());
    (h, result)
}

#[tokio::test]
async fn a_reused_mounted_benchmark_id_replays_wire_sessions_and_salt_with_honest_provenance() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("agent.toml");
    std::fs::write(&profile, PROFILE).unwrap();
    let (first_harness, first) = run_pinned(&profile, "authored-pinned-agent-id").await;
    let (second_harness, second) = run_pinned(&profile, "authored-pinned-agent-id").await;
    let first_context = plan_context(&first);
    let second_context = plan_context(&second);
    for context in [&first_context, &second_context] {
        assert_derived_provenance(context);
        assert_eq!(context["salt"], "run", "{context}");
        let nonce = uuid::Uuid::parse_str(context["execution_nonce"].as_str().unwrap()).unwrap();
        assert_eq!(nonce.get_version_num(), 8);
        assert_eq!(
            context["effective_salt"].as_u64(),
            Some(nonce.as_u64_pair().0)
        );
    }
    assert_eq!(
        first_context["execution_nonce"],
        second_context["execution_nonce"]
    );
    assert_eq!(
        first_context["effective_salt"],
        second_context["effective_salt"]
    );
    let first_messages = wire_messages(&first_harness);
    assert_eq!(
        first_messages,
        wire_messages(&second_harness),
        "a replayed default salt sends identical prompt content"
    );
    let first_ids = session_ids(&first_harness);
    assert_eq!(first_ids.iter().collect::<BTreeSet<_>>().len(), 2);
    assert_eq!(
        first_ids,
        session_ids(&second_harness),
        "a pinned mounted-run retry preserves its wire sessions"
    );

    // Two ordinary public invocations have no authored benchmark ID and still
    // get distinct wire sessions and default salts. Conservative provenance
    // changes no execution behavior.
    let (fresh_harness, fresh) = run(&profile, "").await;
    let (other_harness, other) = run(&profile, "").await;
    let fresh_context = plan_context(&fresh);
    let other_context = plan_context(&other);
    assert_derived_provenance(&fresh_context);
    assert_derived_provenance(&other_context);
    assert_ne!(
        fresh_context["execution_nonce"],
        other_context["execution_nonce"]
    );
    assert_ne!(
        fresh_context["effective_salt"],
        other_context["effective_salt"]
    );
    assert_ne!(wire_messages(&fresh_harness), wire_messages(&other_harness));
    assert_ne!(first_messages, wire_messages(&fresh_harness));
    let fresh_ids = session_ids(&fresh_harness);
    let other_ids = session_ids(&other_harness);
    assert!(
        fresh_ids
            .iter()
            .all(|id| !other_ids.contains(id) && !first_ids.contains(id))
    );
    assert!(other_ids.iter().all(|id| !first_ids.contains(id)));
}
