// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resolved AgentX environment defaults reach the real native engine child
//! without mutating the public profile parent's process environment.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const DATASET: &str = "AIPERF_DATASET_CONFIGURATION_TIMEOUT";
const SERVICE: &str = "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT";
const UI: &str = "AIPERF_UI_REALTIME_METRICS_ENABLED";
const HTTP: &str = "AIPERF_HTTP_TCP_USER_TIMEOUT";

fn trace() -> Value {
    json!({
        "id": "environment-defaults",
        "models": ["test-model"],
        "block_size": 64,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": [{
            "t": 0.0,
            "type": "n",
            "model": "test-model",
            "in": 64,
            "out": 8,
            "hash_ids": [1],
            "input_types": ["text"],
            "output_types": ["text"],
            "stop": "end_turn",
            "api_time": 0.05,
            "think_time": 0.0,
        }],
    })
}

fn environment_value(pid: u32, name: &str) -> Option<String> {
    let bytes = std::fs::read(format!("/proc/{pid}/environ")).ok()?;
    bytes.split(|byte| *byte == 0).find_map(|entry| {
        let entry = String::from_utf8_lossy(entry);
        entry
            .strip_prefix(name)
            .and_then(|suffix| suffix.strip_prefix('='))
            .map(str::to_owned)
    })
}

fn engine_child(parent: u32) -> Option<u32> {
    let children =
        std::fs::read_to_string(format!("/proc/{parent}/task/{parent}/children")).ok()?;
    children.split_whitespace().find_map(|pid| {
        let pid = pid.parse::<u32>().ok()?;
        let command = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
        let command = String::from_utf8_lossy(&command);
        command.contains("--execute-v2").then_some(pid)
    })
}

fn wait_for_engine(profile: &mut RunningProfile) -> u32 {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(child) = engine_child(profile.id()) {
            return child;
        }
        assert!(
            profile.try_wait().expect("poll public profile").is_none(),
            "public profile exited before spawning its engine child"
        );
        assert!(
            Instant::now() < deadline,
            "timed out waiting for the public profile's engine child"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn assert_run(
    harness: &AIPerfHarness,
    arguments: &str,
    extra_env: &[(&str, &str)],
    expected_http: &str,
    expected_ui: Option<&str>,
) {
    let mut profile =
        harness.spawn_env_without(arguments, extra_env, &[DATASET, SERVICE, UI, HTTP]);
    let engine = wait_for_engine(&mut profile);

    // `/proc/<pid>/environ` is authoritative for this exec-time child overlay.
    // Direct in-process resolver tests, not this proc read, prove that the
    // already-running parent was never mutated.
    assert_eq!(
        environment_value(engine, HTTP).as_deref(),
        Some(expected_http)
    );
    if let Some(expected_ui) = expected_ui {
        assert_eq!(
            environment_value(engine, DATASET).as_deref(),
            Some("1800.0")
        );
        assert_eq!(
            environment_value(engine, SERVICE).as_deref(),
            Some("1800.0")
        );
        assert_eq!(environment_value(engine, UI).as_deref(), Some(expected_ui));
    } else {
        for name in [DATASET, SERVICE, UI] {
            assert_eq!(
                environment_value(engine, name),
                None,
                "overridden AgentX defaults reached the engine: {name}"
            );
        }
    }

    let result = profile.finish();
    assert!(
        result.success(),
        "public scenario profile must complete successfully; stdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(
        result.stdout.contains("[realtime "),
        expected_ui == Some("True"),
        "parent UI must honor the resolved scenario/default or explicit setting without a global environment write; stdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
}

fn common_arguments_without_stop(harness: &AIPerfHarness, trace_path: &std::path::Path) -> String {
    format!(
        "--model test-model --url {} --endpoint-type chat --tokenizer cl100k_base \
         --concurrency 1 --workers-max 1 --stats-interval 1 \
         --warmup-requests-per-lane 1 --trajectory-start-min-ratio 0 \
         --trajectory-start-max-ratio 0 --dispatch centralized --random-seed 7 \
         --unsafe-override --export-level raw --no-server-metrics --no-auto-plot --ui simple \
         --input-file {} --custom-dataset-type weka_trace",
        harness.mock.url,
        trace_path.display()
    )
}

fn common_arguments(harness: &AIPerfHarness, trace_path: &std::path::Path) -> String {
    format!(
        "--benchmark-duration 8 {}",
        common_arguments_without_stop(harness, trace_path)
    )
}

fn profiling_phase(config: &Value) -> &Value {
    config["phases"]
        .as_array()
        .expect("phases is an array")
        .iter()
        .find(|phase| phase["name"] == "profiling")
        .expect("a profiling phase exists")
}

#[tokio::test]
async fn cli_scenario_defaults_reach_public_parent_ui_and_engine_child() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let path = write_text(
        harness.artifact_path(),
        "environment-cli.jsonl",
        &format!("{}\n", trace()),
    );
    assert_run(
        &harness,
        &format!("--scenario agentx {}", common_arguments(&harness, &path)),
        &[(HTTP, "450000")],
        "450000",
        Some("True"),
    );
}

#[tokio::test]
async fn config_scenario_defaults_reach_public_parent_ui_and_engine_child() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let trace_path = write_text(
        harness.artifact_path(),
        "environment-config.jsonl",
        &format!("{}\n", trace()),
    );
    let config = format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: test-model\n  endpoint:\n    url: {}\n    type: chat\n    streaming: true\n  dataset:\n    type: file\n    path: {}\n    format: weka_trace\n  scenario: agentx\n  phases:\n    type: concurrency\n    concurrency: 1\n    duration: 8\n",
        harness.mock.url,
        trace_path.display()
    );
    let config_path = write_text(harness.artifact_path(), "agentx-environment.yaml", &config);
    assert_run(
        &harness,
        &format!(
            "--config {} {}",
            config_path.display(),
            common_arguments(&harness, &trace_path)
        ),
        &[(UI, "false")],
        "900000",
        Some("false"),
    );
}

#[tokio::test]
async fn cli_scenario_override_drops_document_environment_defaults() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let trace_path = write_text(
        harness.artifact_path(),
        "environment-override.jsonl",
        &format!("{}\n", trace()),
    );
    let config = format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: test-model\n  endpoint:\n    url: {}\n    type: chat\n    streaming: true\n  dataset:\n    type: file\n    path: {}\n    format: weka_trace\n  scenario: agentx\n  phases:\n    type: concurrency\n    concurrency: 1\n    duration: 8\n",
        harness.mock.url,
        trace_path.display()
    );
    let config_path = write_text(harness.artifact_path(), "agentx-override.yaml", &config);
    assert_run(
        &harness,
        &format!(
            "--config {} --scenario inferencex-agentx-mvp {}",
            config_path.display(),
            common_arguments(&harness, &trace_path)
        ),
        &[(HTTP, "450000")],
        "450000",
        None,
    );
}

#[tokio::test]
async fn mvp_without_stop_flag_exports_duration_and_no_request_budget() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let trace_path = write_text(
        harness.artifact_path(),
        "environment-mvp.jsonl",
        &format!("{}\n", trace()),
    );
    let mut profile = harness.spawn_env_without(
        &format!(
            "--scenario inferencex-agentx-mvp {}",
            common_arguments_without_stop(&harness, &trace_path)
        ),
        &[],
        &[DATASET, SERVICE, UI, HTTP],
    );
    wait_for_engine(&mut profile);
    let deadline = Instant::now() + Duration::from_secs(30);
    // With one lane and one warmup request, arrival of the third request
    // proves a profiling request has already settled. Final record artifacts
    // may be buffered/merged only on shutdown, so they are not a live barrier.
    loop {
        if harness
            .mock
            .state
            .request_captures()
            .iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .count()
            >= 3
        {
            break;
        }
        assert!(
            profile.try_wait().expect("poll no-stop MVP").is_none(),
            "no-stop MVP exited before settling a profiling request"
        );
        assert!(
            Instant::now() < deadline,
            "timed out waiting for the no-stop MVP to settle a profiling request"
        );
        std::thread::sleep(Duration::from_millis(50));
    }

    // Do not wait 1800 seconds: the native cancellation report carries the
    // same resolved run that was sent to the real engine child.
    let result = profile.interrupt();
    assert_eq!(
        result.exit_code, 0,
        "the public no-stop MVP did not shut down from SIGINT; stdout:\n{}\nstderr:\n{}",
        result.stdout, result.stderr
    );
    let records = result.artifacts.jsonl();
    assert!(
        records.iter().any(|record| {
            record["metadata"]["benchmark_phase"] == "profiling" && record["error"].is_null()
        }),
        "cancelled run must export a settled profiling record"
    );
    let exported = result.artifacts.json();
    let profiling = profiling_phase(&exported["input_config"]);
    assert_eq!(profiling["duration"], 1800.0, "{profiling}");
    assert!(
        profiling["requests"].is_null(),
        "the scenario duration must suppress a request budget: {profiling}"
    );
}

#[tokio::test]
async fn invalid_scenario_environment_precedes_model_discovery() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let trace_path = write_text(
        harness.artifact_path(),
        "environment-invalid.jsonl",
        &format!("{}\n", trace()),
    );
    let arguments = common_arguments_without_stop(&harness, &trace_path)
        .replace("--model test-model", "--model auto");
    let result = harness.run_env_without(
        &format!("--scenario agentx {arguments}"),
        &[(SERVICE, "bad")],
        &[DATASET, UI, HTTP],
    );
    assert!(
        !result.success(),
        "invalid scenario environment unexpectedly succeeded; stdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert!(
        result.stderr.contains(SERVICE) && result.stderr.contains("rejected"),
        "the validation error must name the invalid setting: {}",
        result.stderr
    );
    let captures = harness.mock.state.request_captures();
    assert!(
        captures.iter().all(|capture| capture.route == "/health"),
        "invalid environment reached model discovery or benchmark traffic: {captures:?}"
    );
    assert!(
        result.artifacts.find_file("**/*aiperf-v2.json").is_none(),
        "an engine execution artifact exists after the pre-discovery refusal"
    );

    // Positive control: the same automatic-model invocation with valid
    // settings must reach and record model discovery. `--show-env` keeps this
    // control from starting the 3600-second benchmark after discovery.
    let discovered = harness.run_env_without(
        &format!("--scenario agentx --show-env {arguments}"),
        &[],
        &[DATASET, SERVICE, UI, HTTP],
    );
    assert!(
        discovered.success(),
        "valid automatic model discovery failed: {}",
        discovered.stderr
    );
    assert!(
        harness
            .mock
            .state
            .request_captures()
            .iter()
            .any(|capture| capture.route == "/v1/models"),
        "the positive control did not record model discovery"
    );
}

#[tokio::test]
async fn preview_and_kubernetes_projection_exclude_runtime_environment_defaults() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let trace_path = write_text(
        harness.artifact_path(),
        "environment-preview.jsonl",
        &format!("{}\n", trace()),
    );
    let config = format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: test-model\n  endpoint:\n    url: {}\n    type: chat\n    streaming: true\n  dataset:\n    type: file\n    path: {}\n    format: weka_trace\n  scenario: agentx\n  phases:\n    type: concurrency\n    concurrency: 1\n    duration: 8\n",
        harness.mock.url,
        trace_path.display()
    );
    let config_path = write_text(harness.artifact_path(), "agentx-preview.yaml", &config);
    let preview = harness.run_env_without(
        &format!(
            "--config {} --show-env {}",
            config_path.display(),
            common_arguments(&harness, &trace_path)
        ),
        &[(SERVICE, "bad")],
        &[DATASET, UI, HTTP],
    );
    assert!(
        preview.success(),
        "show-env must bypass execution-only validation: {}",
        preview.stderr
    );
    assert!(
        preview
            .stdout
            .contains("# Config-v2 environment overlay fields (cli > env > yaml > default)")
            && preview.stdout.contains("random_seed = 7"),
        "show-env did not emit the ordinary resolved overlay output: {}",
        preview.stdout
    );
    for (name, forbidden) in [
        (DATASET, "1800.0"),
        (SERVICE, "1800.0"),
        (UI, "True"),
        (HTTP, "900000"),
    ] {
        let rows: Vec<_> = preview
            .stdout
            .lines()
            .filter(|line| line.contains(name))
            .collect();
        assert!(
            rows.iter().all(|line| !line.contains(forbidden)),
            "runtime-only {name} default leaked into show-env: {rows:?}"
        );
    }

    let manifest = harness.run_no_server_env_without(
        &format!(
            "kube profile --config {} --manifest-dry-run -n bench",
            config_path.display()
        ),
        &[(SERVICE, "bad")],
        &[DATASET, UI, HTTP],
    );
    assert!(
        manifest.success(),
        "Kubernetes projection must bypass execution-only validation: {}",
        manifest.stderr
    );
    let document: Value = serde_json::from_str(&manifest.stdout)
        .unwrap_or_else(|error| panic!("manifest is not JSON: {error}\n{}", manifest.stdout));
    assert_eq!(document["kind"], "AIPerfJob", "{document}");
    assert_eq!(
        document["spec"]["benchmark"]["scenario"], "agentx",
        "the manifest did not carry the resolved AgentX scenario: {document}"
    );
    let rendered = document.to_string();
    for name in [DATASET, SERVICE, UI, HTTP] {
        assert!(
            !rendered.contains(name),
            "runtime-only environment setting {name} leaked into the Kubernetes manifest: {rendered}"
        );
    }
}
