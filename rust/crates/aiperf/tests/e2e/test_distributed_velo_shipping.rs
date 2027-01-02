// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A distributed run ships its per-record artifacts between real processes over the
//! **velo streaming plane** (`AIPERF_ARTIFACT_TRANSPORT=velo`) — the shared distributed
//! velo endpoint, NOT a second HTTP port — and the controller reassembles them
//! byte-for-byte, matching both a single-worker-group baseline and the HTTP shipping path.
//!
//! This mirrors `test_distributed_http_shipping.rs` (the HTTP+zstd proof) but
//! flips the transport: `AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE` drives the cross-host path
//! on same-host loopback, and `AIPERF_ARTIFACT_TRANSPORT=velo` routes the per-record
//! artifact bytes over velo's native ordered/backpressured stream primitive (zstd
//! chunks) rather than the raw-hyper HTTP server. The controller's velo receiver logs
//! `received artifact stream over velo … transport="velo"` per worker group × file.
//!
//! Parity keys on `conversation_id` + dataset-deterministic metrics and now also asserts
//! on `session_num`: it is the run-wide dense dispatch ordinal issued by
//! `IssuanceAuthority`, not a per-worker-group-local restart-at-zero counter, so
//! under deterministic round-robin dispatch it lands on the identical value across
//! topologies compared here.

use crate::common;
use common::*;
use serde_json::{Value, json};

/// Full coverage: every synthetic conversation dispatches exactly once.
const ENTRIES: u32 = 18;
/// Fixed seed so baseline and distributed synthesize the identical dataset.
const SEED: u32 = 20260716;
/// Worker groups the forced multi-process run partitions across (uneven round-robin).
const WORKER_GROUPS: u32 = 3;
/// Concurrency cap (>= WORKER_GROUPS so it splits per worker group without flooring to 1).
const CONCURRENCY: u32 = 6;

/// A single-turn synthetic config with every per-record artifact this suite compares
/// (records jsonl + raw + outputs) enabled, seeded, partitioned across `worker_groups`.
fn config(url: &str, worker_groups: u32) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         \n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   url: {url}/v1/chat/completions\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {ENTRIES}\n\
        \x20   random_seed: {SEED}\n\
        \x20   prompts:\n\
        \x20     isl: 32\n\
        \x20     osl: 16\n\
        \x20 phases:\n\
        \x20   type: concurrency\n\
        \x20   requests: {ENTRIES}\n\
        \x20   concurrency: {CONCURRENCY}\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20   raw: true\n\
        \x20   export_outputs_json: true\n\
         \n\
         runtime:\n\
        \x20 worker_groups: {worker_groups}\n"
    )
}

/// Deterministic, run-independent projection of one `profile_export.jsonl` record.
/// Excludes wall-clock timing and per-request UUIDs; includes `session_num`, the run-wide
/// dense dispatch ordinal, which is expected to match across the topologies compared here.
fn record_projection(r: &Value) -> String {
    let m = &r["metadata"];
    let met = &r["metrics"];
    json!({
        "conversation_id": m["conversation_id"],
        "turn_index": m["turn_index"],
        "benchmark_phase": m["benchmark_phase"],
        "input_sequence_length": met["input_sequence_length"],
        "output_sequence_length": met["output_sequence_length"],
        "error": r["error"],
        "session_num": m["session_num"],
    })
    .to_string()
}

/// Deterministic projection of one `outputs.json` row. Includes `session_num`
/// (see [`record_projection`] for why it is now included rather than excluded).
fn output_projection(row: &Value) -> String {
    json!({
        "conversation_id": row["conversation_id"],
        "turn_index": row["turn_index"],
        "response_text": row["response_text"],
        "reasoning_text": row["reasoning_text"],
        "session_num": row["session_num"],
    })
    .to_string()
}

fn sorted<T, F: Fn(&T) -> String>(items: &[T], f: F) -> Vec<String> {
    let mut v: Vec<String> = items.iter().map(f).collect();
    v.sort();
    v
}

fn outputs(r: &RunResult) -> Vec<Value> {
    let p = r
        .artifacts
        .find_file("**/outputs.json")
        .expect("outputs.json");
    let v: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
    v["data"].as_array().cloned().unwrap_or_default()
}

fn aiperf_log(r: &RunResult) -> String {
    let path = r
        .artifacts
        .find_file("**/aiperf.log")
        .expect("logs/aiperf.log should exist");
    std::fs::read_to_string(&path).unwrap_or_default()
}

/// The velo artifact-stream observable lines: one per received worker group × file.
fn velo_observables(r: &RunResult) -> Vec<String> {
    aiperf_log(r)
        .lines()
        .filter(|l| {
            l.contains("received artifact stream over velo")
                || l.contains("received artifact pull over velo")
        })
        .map(str::to_string)
        .collect()
}

/// Run the config against `h`'s mock at `worker_groups` worker groups. When `velo`, additionally set
/// the force seam + the velo transport toggle + the `info`-level artifact observable
/// filter, so a multi-worker-group run ships its artifacts over the velo plane. When
/// `fanout`, the dataset fan-out plane is enabled too (`AIPERF_DISTRIBUTED_DATASET_FANOUT`);
/// the run hub and phaser are always on, so there is no hub toggle. When `exact_metrics`,
/// `AIPERF_METRICS_SKETCH=0` selects the sorted-array reducer so dataset-deterministic metric
/// values can be compared exactly between runs.
fn run_modes(
    h: &AIPerfHarness,
    worker_groups: u32,
    velo: bool,
    fanout: bool,
    exact_metrics: bool,
) -> RunResult {
    let tmp = tempfile::TempDir::new().unwrap();
    let cfg = tmp.path().join("velo_coverage.yaml");
    std::fs::write(&cfg, config(&h.mock.url, worker_groups)).unwrap();
    // The controller forwards each velo receiver line under the `aiperf` binary target,
    // so `aiperf=info` (not a per-target `aiperf_distributed_artifact=info` directive, which
    // only matches the un-forwarded target) reliably surfaces the `received artifact
    // stream over velo` observable into `logs/aiperf.log`.
    let mut env: Vec<(&str, &str)> = vec![("AIPERF_LOG", "warn,aiperf=info")];
    if velo {
        env.push(("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"));
        env.push(("AIPERF_ARTIFACT_TRANSPORT", "velo"));
    }
    if fanout {
        // Fan-out rides the always-on phaser's availability interlock (ShardsAvailable per chunk).
        env.push(("AIPERF_DISTRIBUTED_DATASET_FANOUT", "1"));
    }
    if exact_metrics {
        env.push(("AIPERF_METRICS_SKETCH", "0"));
    }
    // Pin `--random-seed`, which sets `run.random_seed`. Cross-topology byte parity
    // (1-worker-group baseline vs N-worker-group distributed) is contractually keyed to `run.random_seed`:
    // every worker group inherits it verbatim, whereas a seedless distributed run auto-derives a
    // shared seed from the per-run `benchmark_id` (see `resolve_distributed_seed` in
    // the `aiperf_engine` distributed controller), which differs between two independent harness runs and
    // yields divergent run-seed-governed sampling. The config's `dataset.random_seed`
    // deterministically pins only the dataset sampler and is deliberately kept separate
    // from the run seed, so it alone cannot make the baseline and distributed runs
    // byte-identical.
    h.run_env(
        &format!(
            "--config {} --ui simple --random-seed {SEED}",
            cfg.display()
        ),
        &env,
    )
}

/// Run the config against `h`'s mock at `worker_groups` worker groups (standalone-plane path).
fn run(h: &AIPerfHarness, worker_groups: u32, velo: bool) -> RunResult {
    run_modes(h, worker_groups, velo, false, false)
}

/// A same-host multi-process `--worker-groups N` run with `AIPERF_ARTIFACT_TRANSPORT=velo`
/// ships every per-record artifact over the velo stream plane between real worker group
/// subprocesses and the controller, and the merged result matches a single-worker-group
/// exact-fold baseline.
#[tokio::test]
async fn test_distributed_velo_shipping_matches_single_worker_group() {
    // Flaky on macOS CI like the other artifact e2es; skip there.
    if cfg!(target_os = "macos") {
        return;
    }

    let h_base = AIPerfHarness::new().await;
    let baseline = run(&h_base, 1, false);
    assert!(
        baseline.success(),
        "1-worker-group baseline run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        baseline.exit_code,
        baseline.stdout,
        baseline.stderr
    );

    let h_worker_group = AIPerfHarness::new().await;
    let distributed = run(&h_worker_group, WORKER_GROUPS, true);
    assert!(
        distributed.success(),
        "velo {WORKER_GROUPS}-worker-group run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        distributed.exit_code,
        distributed.stdout,
        distributed.stderr
    );

    // The multi-worker-group run must have gone through the controller.
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "{WORKER_GROUPS}-worker-group run must go through the controller (distributed-heartbeat.json sidecar)"
    );

    // The bytes really crossed the velo plane (not HTTP, not shared-FS): one observable
    // per worker group × file, each tagged transport="velo".
    let observables = velo_observables(&distributed);
    assert!(
        !observables.is_empty(),
        "no velo artifact-stream observable in logs/aiperf.log — the bytes did not go \
         over velo (or the toggle did not engage). Log tail:\n{}",
        aiperf_log(&distributed)
            .lines()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        velo_observables(&baseline).is_empty(),
        "single-process baseline must not ship artifacts over velo, but observed: {:?}",
        velo_observables(&baseline)
    );
    for line in &observables {
        assert!(
            line.contains("transport=\"velo\"") || line.contains("transport=velo"),
            "artifact-stream observable is not tagged velo: {line}"
        );
    }
    for worker_group_id in 0..WORKER_GROUPS {
        let worker_group_lines: Vec<&String> = observables
            .iter()
            .filter(|l| l.contains(&format!("worker_group_id={worker_group_id}")))
            .collect();
        assert!(
            !worker_group_lines.is_empty(),
            "worker group {worker_group_id} streamed no artifacts over velo; observables:\n{}",
            observables.join("\n")
        );
        assert!(
            worker_group_lines.iter().any(|l| l.contains("inputs.json")),
            "worker group {worker_group_id} did not stream inputs.json over velo; its streams:\n{}",
            worker_group_lines
                .iter()
                .map(|l| l.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    eprintln!(
        "velo shipping observed: {} artifact streams across {} worker groups:\n{}",
        observables.len(),
        WORKER_GROUPS,
        observables.join("\n")
    );

    // inputs.json must be byte-identical (seeded, timing-free).
    let inputs_base = std::fs::read(
        baseline
            .artifacts
            .find_file("**/inputs.json")
            .expect("baseline inputs.json"),
    )
    .unwrap();
    let inputs_worker_group = std::fs::read(
        distributed
            .artifacts
            .find_file("**/inputs.json")
            .expect("distributed inputs.json"),
    )
    .unwrap();
    assert_eq!(
        inputs_base, inputs_worker_group,
        "inputs.json must be byte-identical between the baseline and the velo-shipped \
         distributed run"
    );

    // records.jsonl deterministic row set.
    let recs_base = baseline.artifacts.jsonl();
    let recs_worker_group = distributed.artifacts.jsonl();
    assert_eq!(
        recs_base.len(),
        ENTRIES as usize,
        "full-coverage baseline must emit one record per conversation"
    );
    assert_eq!(
        recs_base.len(),
        recs_worker_group.len(),
        "baseline and velo-shipped distributed must emit the same records.jsonl count"
    );
    assert_eq!(
        sorted(&recs_base, record_projection),
        sorted(&recs_worker_group, record_projection),
        "records.jsonl deterministic row SET diverged after velo shipping"
    );

    let mut session_nums: Vec<i64> = recs_worker_group
        .iter()
        .map(|r| {
            r["metadata"]["session_num"]
                .as_i64()
                .expect("session_num is an integer")
        })
        .collect();
    session_nums.sort_unstable();
    assert_eq!(
        session_nums,
        (0..ENTRIES as i64).collect::<Vec<_>>(),
        "session_num must be a dense, collision-free 0..{ENTRIES} run-wide sequence across \
         {WORKER_GROUPS} worker groups, got: {session_nums:?}"
    );

    // raw.jsonl request-payload set.
    let raw_base = baseline.artifacts.raw_records();
    let raw_worker_group = distributed.artifacts.raw_records();
    let raw_key = |r: &Value| r["payload"]["messages"].to_string();
    assert_eq!(
        sorted(&raw_base, raw_key),
        sorted(&raw_worker_group, raw_key),
        "raw.jsonl request-payload SET diverged after velo shipping"
    );

    // outputs.json deterministic text set.
    let ob = outputs(&baseline);
    let oc = outputs(&distributed);
    assert_eq!(ob.len(), oc.len(), "outputs.json row count diverged");
    assert_eq!(
        sorted(&ob, output_projection),
        sorted(&oc, output_projection),
        "outputs.json deterministic (text) SET diverged after velo shipping"
    );
}

/// Assert a velo-shipping distributed run streamed every worker group's artifacts over the velo
/// plane (one `transport="velo"` observable per worker group), and return its records + outputs.
fn assert_velo_run(label: &str, r: &RunResult) {
    assert!(
        r.success(),
        "{label} velo {WORKER_GROUPS}-worker-group run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "{label} {WORKER_GROUPS}-worker-group run must go through the controller (distributed-heartbeat.json)"
    );
    let observables = velo_observables(r);
    assert!(
        !observables.is_empty(),
        "{label}: no velo artifact-stream observable — the bytes did not go over velo. \
         Log tail:\n{}",
        aiperf_log(r)
            .lines()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .join("\n")
    );
    for worker_group_id in 0..WORKER_GROUPS {
        assert!(
            observables.iter().any(
                |l| l.contains(&format!("worker_group_id={worker_group_id}"))
                    && (l.contains("transport=\"velo\"") || l.contains("transport=velo"))
            ),
            "{label}: worker group {worker_group_id} streamed no artifacts over velo; observables:\n{}",
            observables.join("\n")
        );
    }
}

/// Structural equality where numbers may differ by float summation-order rounding.
fn json_equal_up_to_float_rounding(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(x), Some(y)) => x == y || (x - y).abs() <= 1e-12 * x.abs().max(y.abs()),
            _ => x == y,
        },
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(x, y)| json_equal_up_to_float_rounding(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter().all(|(key, x)| {
                    y.get(key)
                        .is_some_and(|y| json_equal_up_to_float_rounding(x, y))
                })
        }
        _ => a == b,
    }
}

/// Dataset-deterministic report metrics: they depend only on the seeded synthetic dataset
/// and the deterministic mock, not on wall-clock timing.
const DETERMINISTIC_METRICS: &[&str] = &["input_sequence_length", "output_sequence_length"];

/// Assert a velo-shipped N-worker-group `candidate` run reproduces the single-process
/// `reference` run's artifacts and exact dataset-deterministic metric values. The reference
/// never goes through the controller, hub or phaser, so this is not a same-path comparison.
fn assert_matches_single_process_reference(
    label: &str,
    reference: &RunResult,
    candidate: &RunResult,
) {
    assert!(
        reference.success(),
        "{label}: single-process reference failed (exit {}):\nstderr:\n{}",
        reference.exit_code,
        reference.stderr
    );
    assert!(
        reference
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "{label}: the reference must be single-process (no distributed sidecar)"
    );
    assert_velo_run(label, candidate);

    let inputs_reference = std::fs::read(
        reference
            .artifacts
            .find_file("**/inputs.json")
            .expect("reference inputs.json"),
    )
    .unwrap();
    let inputs_candidate = std::fs::read(
        candidate
            .artifacts
            .find_file("**/inputs.json")
            .expect("candidate inputs.json"),
    )
    .unwrap();
    assert_eq!(
        inputs_reference, inputs_candidate,
        "{label}: inputs.json must be byte-identical to the single-process reference"
    );

    let recs_reference = reference.artifacts.jsonl();
    let recs_candidate = candidate.artifacts.jsonl();
    assert_eq!(
        recs_reference.len(),
        ENTRIES as usize,
        "{label}: the reference must emit one record per conversation"
    );
    assert_eq!(
        recs_reference.len(),
        recs_candidate.len(),
        "{label}: records.jsonl count diverged from the reference"
    );
    assert_eq!(
        sorted(&recs_reference, record_projection),
        sorted(&recs_candidate, record_projection),
        "{label}: records.jsonl deterministic row SET diverged from the reference"
    );
    let mut session_nums: Vec<i64> = recs_candidate
        .iter()
        .map(|r| {
            r["metadata"]["session_num"]
                .as_i64()
                .expect("session_num is an integer")
        })
        .collect();
    session_nums.sort_unstable();
    assert_eq!(
        session_nums,
        (0..ENTRIES as i64).collect::<Vec<_>>(),
        "{label}: session_num must be a dense run-wide 0..{ENTRIES} sequence across \
         {WORKER_GROUPS} worker groups, got: {session_nums:?}"
    );

    // raw.jsonl: absolute count plus the request-payload set.
    let raw_reference = reference.artifacts.raw_records();
    let raw_candidate = candidate.artifacts.raw_records();
    assert_eq!(
        raw_candidate.len(),
        ENTRIES as usize,
        "{label}: raw.jsonl must carry one record per conversation"
    );
    let raw_key = |r: &Value| r["payload"]["messages"].to_string();
    assert_eq!(
        sorted(&raw_reference, raw_key),
        sorted(&raw_candidate, raw_key),
        "{label}: raw.jsonl request-payload SET diverged from the reference"
    );

    let outputs_reference = outputs(reference);
    let outputs_candidate = outputs(candidate);
    assert_eq!(
        outputs_reference.len(),
        outputs_candidate.len(),
        "{label}: outputs.json row count diverged from the reference"
    );
    assert_eq!(
        sorted(&outputs_reference, output_projection),
        sorted(&outputs_candidate, output_projection),
        "{label}: outputs.json deterministic (text) SET diverged from the reference"
    );

    // Exact reducer (AIPERF_METRICS_SKETCH=0 on both runs): the report's deterministic
    // metric values must match the single-process reference.
    let report_reference = reference.artifacts.json();
    let report_candidate = candidate.artifacts.json();
    for metric in DETERMINISTIC_METRICS {
        let expected = &report_reference[metric];
        assert!(
            !expected.is_null(),
            "{label}: reference report missing metric {metric}"
        );
        assert!(
            json_equal_up_to_float_rounding(expected, &report_candidate[metric]),
            "{label}: {metric} diverged from the single-process reference: \
             reference={expected}  candidate={}",
            report_candidate[metric]
        );
    }
}

/// The run hub (worker-group↔controller, `/artifact`, discovery, `/phaser` on ONE velo anchor)
/// is always on, so a velo-shipped 3-worker-group run is checked against the independent
/// single-process baseline rather than against another run of the same path: every worker
/// group ships over velo, and the merged inputs/records/raw/outputs (including `session_num`)
/// and the exact deterministic metric values match the baseline.
#[tokio::test]
async fn test_distributed_hub_velo_run_matches_single_process_reference() {
    // Flaky on macOS CI like the other artifact e2es; skip there.
    if cfg!(target_os = "macos") {
        return;
    }

    let h_reference = AIPerfHarness::new().await;
    let reference = run_modes(&h_reference, 1, false, false, true);
    let h_candidate = AIPerfHarness::new().await;
    let candidate = run_modes(&h_candidate, WORKER_GROUPS, true, false, true);
    assert_matches_single_process_reference("hub", &reference, &candidate);

    eprintln!(
        "hub-mode reference parity confirmed: {} velo artifact streams across {} worker groups",
        velo_observables(&candidate).len(),
        WORKER_GROUPS
    );
}

/// The dataset fan-out plane on the always-on hub and phaser: the controller generates the
/// request-ids once and broadcasts them, the phaser gates chunk availability, and each worker
/// group dispatches its owned slice. Fan-out is additive verification, so the run is
/// checked against the independent single-process baseline (same seed and config) with the
/// same artifact and exact-metric comparisons.
#[tokio::test]
async fn test_distributed_hub_dataset_fanout_and_phaser_matches_single_process_reference() {
    // Flaky on macOS CI like the other artifact e2es; skip there.
    if cfg!(target_os = "macos") {
        return;
    }

    let h_reference = AIPerfHarness::new().await;
    let reference = run_modes(&h_reference, 1, false, false, true);
    let h_candidate = AIPerfHarness::new().await;
    let candidate = run_modes(&h_candidate, WORKER_GROUPS, true, true, true);
    assert_matches_single_process_reference("hub-fanout", &reference, &candidate);

    eprintln!(
        "hub-mode dataset+phaser reference parity confirmed: {} velo artifact streams across {} worker groups",
        velo_observables(&candidate).len(),
        WORKER_GROUPS
    );
}

/// Both flagged pull planes preserve the independent single-process artifacts
/// through real worker processes under each supported trust policy.
#[tokio::test]
async fn test_distributed_rendezvous_pull_matches_single_process_token_and_mac() {
    if cfg!(target_os = "macos") {
        return;
    }
    let h_reference = AIPerfHarness::new().await;
    let reference = run_modes(&h_reference, 1, false, false, true);
    for trust in ["token", "mac"] {
        let h = AIPerfHarness::new().await;
        let tmp = tempfile::TempDir::new().unwrap();
        let cfg = tmp.path().join("pull.yaml");
        std::fs::write(&cfg, config(&h.mock.url, WORKER_GROUPS)).unwrap();
        let candidate = h.run_env(
            &format!(
                "--config {} --ui simple --random-seed {SEED}",
                cfg.display()
            ),
            &[
                ("AIPERF_LOG", "warn,aiperf=info"),
                ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"),
                ("AIPERF_ARTIFACT_TRANSPORT", "rendezvous-pull"),
                ("AIPERF_DISTRIBUTED_DATASET_FANOUT", "pull"),
                (
                    aiperf_core::protocol::controller::join::DISTRIBUTED_TRUST_ENV,
                    trust,
                ),
                ("AIPERF_METRICS_SKETCH", "0"),
            ],
        );
        assert_matches_single_process_reference(trust, &reference, &candidate);
        let log = aiperf_log(&candidate);
        for worker_group_id in 0..WORKER_GROUPS {
            for observable in [
                "received artifact pull over velo",
                "received dataset shard over velo",
            ] {
                assert!(
                    log.lines().any(|line| {
                        line.contains(observable)
                            && line.contains(&format!("worker_group_id={worker_group_id}"))
                            && line.contains("rendezvous-pull")
                    }),
                    "{trust}: worker group {worker_group_id} missing {observable}"
                );
            }
        }
        assert!(
            !log.contains("received artifact stream over velo"),
            "{trust}: pull mode must not silently use the stream plane"
        );
    }
}
