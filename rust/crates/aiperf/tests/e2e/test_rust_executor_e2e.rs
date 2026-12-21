// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;
use std::collections::HashMap;

/// The oracle advances one URL sampler across the fleet. A sharded issuer must
/// not restart at URL zero on every worker's first session.
#[tokio::test]
async fn test_sharded_url_selection_spreads_first_sessions_across_endpoints() {
    let config = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(config.clone()).await;
    let second = MockServer::start_with(config);
    let config_path = h.artifact_path().join("multi_url.yaml");
    std::fs::write(
        &config_path,
        format!(
            r#"schemaVersion: "2.0"
benchmark:
  model: mock-model
  endpoint:
    urls: ["{}", "{}"]
    type: chat
    streaming: true
  dataset:
    type: synthetic
    entries: 4
    prompts:
      isl: 8
      osl: 2
  phases:
    - name: profiling
      type: concurrency
      concurrency: 2
      requests: 4
"#,
            h.mock.url, second.url
        ),
    )
    .expect("write multi-URL config");
    let run = h.run(&format!(
        "--config {} --workers-max 2 --dispatch independent --tokenizer builtin \
         --export-level raw --ui none",
        config_path.display()
    ));
    assert_eq!(run.exit_code, 0, "stderr: {}", run.stderr);
    assert_eq!(run.artifacts.native_json()["run"]["executed_workers"], 2);
    let raw = run.artifacts.raw_records();
    assert_eq!(raw.len(), 4, "one raw row per request");

    let mut endpoints_by_request = HashMap::new();
    for (index, server) in [&h.mock, &second].into_iter().enumerate() {
        for request in server.state.request_captures() {
            if request.route != "/v1/chat/completions" {
                continue;
            }
            let request_id = request.header("x-request-id").expect("request id header");
            endpoints_by_request.insert(String::from_utf8_lossy(request_id).to_string(), index);
        }
    }
    assert_eq!(
        endpoints_by_request.len(),
        4,
        "both live URLs saw the run's requests"
    );

    let mut first_by_worker = HashMap::new();
    let mut endpoints_per_worker: HashMap<String, Vec<usize>> = HashMap::new();
    for row in &raw {
        let metadata = &row["metadata"];
        let request_id = metadata["x_request_id"].as_str().expect("raw request id");
        let worker = metadata["worker_id"].as_str().expect("raw worker id");
        let ordinal = metadata["global_dispatch_index"]
            .as_u64()
            .expect("raw global dispatch index");
        let endpoint = *endpoints_by_request
            .get(request_id)
            .unwrap_or_else(|| panic!("missing on-wire request {request_id}"));
        endpoints_per_worker
            .entry(worker.to_string())
            .or_default()
            .push(endpoint);
        first_by_worker
            .entry(worker.to_string())
            .and_modify(|first: &mut (u64, usize)| {
                if ordinal < first.0 {
                    *first = (ordinal, endpoint);
                }
            })
            .or_insert((ordinal, endpoint));
    }
    assert_eq!(first_by_worker.len(), 2, "two workers must issue requests");
    for endpoints in endpoints_per_worker.values_mut() {
        endpoints.sort_unstable();
        assert_eq!(
            endpoints,
            &[0, 1],
            "each worker must reach both URLs: {raw:#?}"
        );
    }
    let mut first_endpoints: Vec<_> = first_by_worker
        .values()
        .map(|(_, endpoint)| *endpoint)
        .collect();
    first_endpoints.sort_unstable();
    assert_eq!(
        first_endpoints,
        [0, 1],
        "first sessions must not hotspot URL zero: {raw:#?}"
    );
}

#[derive(Debug)]
struct DistributedUrlRow {
    phase: String,
    ordinal: u64,
    group: usize,
    endpoint: usize,
}

async fn distributed_url_rows(dispatch: &str, workers: u32) -> Vec<DistributedUrlRow> {
    let config = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(config.clone()).await;
    let second = MockServer::start_with(config.clone());
    let third = MockServer::start_with(config);
    let config_path = h.artifact_path().join("distributed_multi_url.yaml");
    std::fs::write(
        &config_path,
        format!(
            r#"schemaVersion: "2.0"
benchmark:
  model: mock-model
  endpoint:
    urls: ["{}", "{}", "{}"]
    type: chat
    streaming: true
  dataset:
    type: synthetic
    entries: 8
    prompts:
      isl: 8
      osl: 2
  phases:
    - name: warmup
      type: concurrency
      concurrency: 2
      requests: 2
    - name: profiling
      type: concurrency
      concurrency: 2
      requests: 4
runtime:
  workers: {workers}
  worker_groups: 2
  dispatch: {dispatch}
  ui: none
"#,
            h.mock.url, second.url, third.url
        ),
    )
    .expect("write distributed multi-URL config");
    // Least-loaded routing has no per-phase group quota: a fast group may
    // finish profiling before its peer becomes dispatchable. This single-turn
    // cursor fixture needs both groups in both phases, not default-placement
    // performance, so use the existing explicitly opted-in snake placement.
    let placement_env: &[(&str, &str)] = if dispatch == "centralized" {
        &[
            ("AIPERF_E2E_FAULTS", "1"),
            ("AIPERF_E2E_MODULO_CREDIT_PLACEMENT", "1"),
        ]
    } else {
        &[]
    };
    let run = h.run_env_timeout_in_artifact_dir(
        &format!(
            "--config {} --random-seed 42 --tokenizer builtin --export-level raw",
            config_path.display()
        ),
        placement_env,
        240,
        h.artifact_path(),
    );
    assert_eq!(run.exit_code, 0, "{dispatch} stderr: {}", run.stderr);
    if dispatch == "centralized" {
        assert!(
            run.stdout
                .contains("controller-owned routing: this controller issues every credit"),
            "controller-owned routing must be active: {}",
            run.stdout
        );
        let log = std::fs::read_to_string(run.artifacts.dir.join("logs/aiperf.log"))
            .expect("controller run log");
        assert!(
            log.contains("trusted e2e modulo credit placement enabled"),
            "both groups must receive credits in each phase through explicit fixture placement: {log}"
        );
    }

    let raw = run.artifacts.raw_records();
    assert_eq!(raw.len(), 6, "warmup and profiling raw rows: {raw:#?}");
    let mut endpoints_by_request = HashMap::new();
    for (index, server) in [&h.mock, &second, &third].into_iter().enumerate() {
        for request in server.state.request_captures() {
            if request.route != "/v1/chat/completions" {
                continue;
            }
            let request_id = request.header("x-request-id").expect("wire request id");
            endpoints_by_request.insert(String::from_utf8_lossy(request_id).to_string(), index);
        }
    }
    assert_eq!(endpoints_by_request.len(), 6, "six on-wire requests");
    let mut rows = raw
        .iter()
        .map(|record| {
            let metadata = &record["metadata"];
            let ordinal = metadata["global_dispatch_index"]
                .as_u64()
                .expect("raw global ordinal");
            let worker = metadata["worker_id"].as_str().expect("raw worker label");
            let group = if dispatch == "centralized" {
                worker
                    .strip_prefix("rust-")
                    .expect("worker prefix")
                    .parse::<usize>()
                    .expect("worker index")
                    % 2
            } else {
                // The single-worker arm's raw label is rust-0 in every process;
                // its autonomous global ordinal still carries group parity.
                ordinal as usize % 2
            };
            let request_id = metadata["x_request_id"].as_str().expect("raw request id");
            DistributedUrlRow {
                phase: metadata["phase_name"]
                    .as_str()
                    .expect("phase name")
                    .to_string(),
                ordinal,
                group,
                endpoint: *endpoints_by_request
                    .get(request_id)
                    .unwrap_or_else(|| panic!("no on-wire request {request_id}")),
            }
        })
        .collect::<Vec<_>>();
    rows.sort_by_key(|row| row.ordinal);
    rows
}

#[tokio::test]
async fn test_distributed_single_worker_groups_spread_first_urls() {
    let rows = distributed_url_rows("independent", 2).await;
    for group in 0..2 {
        let first = rows
            .iter()
            .find(|row| row.phase == "warmup" && row.group == group)
            .unwrap_or_else(|| panic!("group {group} has no warmup raw row: {rows:#?}"));
        assert_eq!(
            first.endpoint, group,
            "group {group} restarted URL zero: {rows:#?}"
        );
    }
}

/// Native-contract group-seeded URL cursors continue across phases. The
/// pinned oracle retains one sampler across phases, not these group seeds;
/// this fixture does not establish oracle routing parity.
#[tokio::test]
async fn test_controller_credits_keep_url_cursor_across_phases() {
    let rows = distributed_url_rows("centralized", 4).await;
    assert_eq!(
        rows.iter().map(|row| row.ordinal).collect::<Vec<_>>(),
        (0..6).collect::<Vec<_>>(),
        "every issued credit must survive the phase boundary exactly once: {rows:#?}"
    );
    assert_eq!(
        rows.iter()
            .map(|row| (row.phase.as_str(), row.group))
            .collect::<Vec<_>>(),
        [
            ("warmup", 0),
            ("warmup", 1),
            ("profiling", 0),
            ("profiling", 1),
            ("profiling", 1),
            ("profiling", 0),
        ],
        "the fixture must exercise both groups in both phases, in phase-local snake order"
    );
    for group in 0..2 {
        for (index, row) in rows.iter().filter(|row| row.group == group).enumerate() {
            assert_eq!(
                row.endpoint,
                (group + index) % 3,
                "every credit must advance only its group's run-scoped URL cursor: {rows:#?}"
            );
        }
        let warmup = rows
            .iter()
            .filter(|row| row.phase == "warmup" && row.group == group)
            .collect::<Vec<_>>();
        let first_warmup = warmup
            .first()
            .unwrap_or_else(|| panic!("group {group} has no warmup credit: {rows:#?}"));
        assert_eq!(first_warmup.endpoint, group, "wrong group seed: {rows:#?}");
        let first_profile = rows
            .iter()
            .find(|row| row.phase == "profiling" && row.group == group)
            .unwrap_or_else(|| panic!("group {group} has no profiling credit: {rows:#?}"));
        assert_eq!(
            first_profile.endpoint,
            (group + warmup.len()) % 3,
            "controller credits must continue the group cursor after warmup: {rows:#?}"
        );
    }
}

/// Every profiled request reaches the endpoint on the wire as an OpenAI chat
/// completion carrying the requested stream flag. The run's own artifact count
/// cannot prove this: it would be equally satisfied by a client that counted
/// requests it never sent, so the assertion reads the mock server's
/// request-recording output instead.
#[tokio::test]
async fn test_request_capture_records_every_streamed_chat_completion_on_the_wire() {
    let config = MockServerConfig {
        request_capture_capacity: 64,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(config).await;
    let r = h.run(&format!(
        "--model mock-model --url {}/v1/chat/completions --streaming \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 1 \
         --tokenizer builtin --request-count 4 --concurrency 2 --ui none",
        h.mock.url
    ));
    assert!(r.success(), "stderr: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 4);

    let wire: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.method == "POST" && capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(wire.len(), 4, "one wire request per profiled request");
    for capture in &wire {
        let body: serde_json::Value =
            serde_json::from_slice(&capture.body).expect("chat completion body is JSON");
        assert_eq!(body["model"], "mock-model", "{body}");
        assert_eq!(body["stream"], true, "{body}");
        assert!(
            body["messages"].as_array().is_some_and(|m| !m.is_empty()),
            "{body}"
        );
    }
}

/// `--request-timeout-seconds` shorter than the server's TTFT errors every request.
///
/// Paired with [`test_requests_without_timeout_succeed_at_same_ttft`], which runs the
/// identical workload against the identical server with the flag removed. Both halves
/// are needed: asserting only that requests error would also pass if the fixture were
/// broken (an unreachable port errors just as thoroughly).
#[tokio::test]
async fn test_request_timeout_errors_requests_past_the_deadline() {
    // TTFT well above the deadline, but low enough that the control run passes
    // comfortably. Jitter off so the margin is not probabilistic.
    let h = AIPerfHarness::new_with(tuned_mock_config(TIMEOUT_TTFT_MS, TIMEOUT_ITL_MS)).await;
    let r = h.run(&timeout_probe_args(&h, "--request-timeout-seconds 0.5"));

    // Every request timing out means no successful responses were collected, which the
    // engine reports as a failed run (exit 1). The all-failed export guard suppresses
    // the oracle summary but still persists the native per-request outcome report.
    assert_eq!(r.exit_code, 1, "stderr: {}", r.stderr);
    assert!(
        r.stdout.contains("All 2 inference request(s) failed"),
        "expected the all-requests-failed diagnostic on stdout: {}",
        r.stdout
    );
    let export = r.artifacts.native_json();
    assert_eq!(
        export["metrics"]["error_request_count"]["series"][0]["stats"]["total"].as_f64(),
        Some(f64::from(TIMEOUT_PROBE_REQUESTS)),
        "every request should have exceeded the deadline; export: {export:#}"
    );
    assert!(
        export["metrics"]["request_count"].is_null(),
        "no request should have succeeded, got request_count: {}",
        export["metrics"]["request_count"]
    );
}

/// The control for [`test_request_timeout_errors_requests_past_the_deadline`].
#[tokio::test]
async fn test_requests_without_timeout_succeed_at_same_ttft() {
    let h = AIPerfHarness::new_with(tuned_mock_config(TIMEOUT_TTFT_MS, TIMEOUT_ITL_MS)).await;
    let r = h.run(&timeout_probe_args(&h, ""));

    assert_eq!(r.exit_code, 0, "stderr: {}", r.stderr);
    let export = r.artifacts.json();
    assert_eq!(
        export["request_count"]["avg"].as_f64(),
        Some(f64::from(TIMEOUT_PROBE_REQUESTS)),
        "the same workload must succeed without a deadline; export: {export:#}"
    );
    assert!(
        export["error_request_count"].is_null(),
        "unexpected errors without a deadline: {}",
        export["error_request_count"]
    );
}

const TIMEOUT_TTFT_MS: f64 = 1500.0;
const TIMEOUT_ITL_MS: f64 = 5.0;
const TIMEOUT_PROBE_REQUESTS: u32 = 2;

/// The workload shared by the timeout pair; `extra` is the only difference.
fn timeout_probe_args(h: &AIPerfHarness, extra: &str) -> String {
    format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 2 \
         --request-count {TIMEOUT_PROBE_REQUESTS} --concurrency 1 {extra} --ui none",
        h.mock.url
    )
}
