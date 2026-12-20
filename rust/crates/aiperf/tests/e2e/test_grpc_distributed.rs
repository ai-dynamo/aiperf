// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end coverage for distributed (multi-process) mode over the **gRPC**
//! transport via `--worker-groups N`.
//!
//! gRPC and HTTP distributed runs share ONE executor: the coordinator selects a
//! different `RequestExecutorFactory` (`GrpcExecutionFactory` vs the
//! HTTP one), but the worker-group-issuer injection (`DistributedAutonomousIssuer`) and the
//! records shipper (`WorkerGroupRecordsShipper`) live in the shared `execute_native_inner`
//! loop above the transport — so a gRPC worker group ships its partition exactly as an HTTP
//! worker group does, and the controller merges them identically. The test runs
//! `aiperf profile --config <grpc> --worker-groups N` against the mock's KServe OIP v2
//! gRPC target across N worker groups and reproduces the single-worker-group run's
//! dataset-deterministic metrics byte-for-byte.
//!
//! Requires the launched `aiperf` to include the `distributed` worker group transport
//! (default build), and the mock to serve its gRPC listener.

use crate::common;
use common::*;

const REQUEST_COUNT: u32 = 24;
const CONCURRENCY: u32 = 6;
const WORKER_GROUPS: u32 = 3;

/// The dataset-deterministic metrics a distributed merge must reproduce exactly: they
/// depend only on the seeded synthetic dataset (input tokens) and the deterministic
/// mock's response (output tokens), not on wall-clock timing.
const DETERMINISTIC_METRICS: &[&str] = &["input_sequence_length", "output_sequence_length"];

/// A Config-v2 YAML selecting the native gRPC KServe transport against `grpc_url`.
/// The harness appends `--artifact-dir` and `--tokenizer`, which override the
/// corresponding config fields; `--worker-groups`/`--random-seed` are added per run.
fn grpc_config(grpc_url: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{grpc_url}\"]\n\
        \x20   type: kserve_v2_infer\n\
        \x20   streaming: false\n\
        \x20   waitForModelTimeout: 0.0\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {REQUEST_COUNT}\n\
        \x20   prompts:\n\
        \x20     isl: 32\n\
        \x20     osl: 16\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUEST_COUNT}\n\
        \x20     concurrency: {CONCURRENCY}\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 transport:\n\
        \x20   type: grpc\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    )
}

/// `aiperf profile --config <grpc> --worker-groups 3` runs end-to-end over gRPC and reports
/// the full request budget, via the multi-worker-group controller.
#[tokio::test]
async fn test_grpc_distributed_run() {
    let h = AIPerfHarness::new_with_grpc().await;
    let grpc_url = h
        .mock
        .grpc_url
        .clone()
        .expect("mock started with grpc listener");
    let tmp = tempfile::TempDir::new().unwrap();
    let cfg_file = tmp.path().join("grpc_distributed.yaml");
    std::fs::write(&cfg_file, grpc_config(&grpc_url)).unwrap();

    let r = h.run(&format!(
        "--config {} --worker-groups {WORKER_GROUPS} --random-seed 42",
        cfg_file.display()
    ));
    assert!(
        r.success(),
        "grpc distributed run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(
        r.artifacts.request_count() as u32,
        REQUEST_COUNT,
        "merged gRPC distributed report must carry every worker group's records"
    );
    // Only the controller writes the heartbeat after aggregating worker group heartbeats.
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "gRPC distributed run must emit the controller's distributed-heartbeat.json sidecar; \
         its absence means --worker-groups did not reach the runner (single-process run)"
    );
}

/// A 3-worker-group gRPC run reproduces the 1-worker-group gRPC run's dataset-deterministic metrics
/// exactly. Same seed → same instance space; the 3-worker-group run partitions it across
/// worker groups and the controller merges, so the input/output sequence-length
/// distributions must be byte-identical. Wall-clock metrics are intentionally not
/// compared.
#[tokio::test]
async fn test_grpc_distributed_matches_single_worker_group() {
    let run = |worker_groups: u32| async move {
        let h = AIPerfHarness::new_with_grpc().await;
        let grpc_url = h
            .mock
            .grpc_url
            .clone()
            .expect("mock started with grpc listener");
        let tmp = tempfile::TempDir::new().unwrap();
        let cfg_file = tmp.path().join("grpc_distributed.yaml");
        std::fs::write(&cfg_file, grpc_config(&grpc_url)).unwrap();
        let r = h.run(&format!(
            "--config {} --worker-groups {worker_groups} --random-seed 42",
            cfg_file.display()
        ));
        assert!(
            r.success(),
            "{worker_groups}-worker-group gRPC run failed (exit {}):\nstderr:\n{}",
            r.exit_code,
            r.stderr
        );
        // Keep the harness alive until the caller finishes reading (its TempDir owns
        // the artifacts); return the run result to read its report + sidecars.
        (h, r)
    };

    let (_h1, baseline) = run(1).await;
    let (_h3, distributed) = run(WORKER_GROUPS).await;

    // Only the multi-worker-group controller emits the sidecar.
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "the 3-worker-group gRPC run must go multi-worker-group (controller sidecar present)"
    );

    let baseline_json = baseline.artifacts.json();
    let distributed_json = distributed.artifacts.json();
    for metric in DETERMINISTIC_METRICS {
        let single = &baseline_json[metric];
        let multi = &distributed_json[metric];
        assert!(
            !single.is_null(),
            "baseline gRPC report missing deterministic metric {metric}"
        );
        assert_eq!(
            single, multi,
            "gRPC {metric} must be byte-identical between the 1-worker-group and {WORKER_GROUPS}-worker-group \
             runs (same seed → same instance space → same merged distribution)"
        );
    }
}
