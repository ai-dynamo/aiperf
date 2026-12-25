// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A distributed run over a non-synthetic `file`/`path` dataset ships the
//! dataset source from controller to worker groups over HTTP with streaming zstd, and each worker group
//! recompiles it deterministically.
//!
//! A synthetic distributed run regenerates the identical dataset in every worker group from
//! the shared seed, so nothing needs shipping. A `file`/`path` dataset cannot be
//! regenerated and its path is controller-local (unreachable by a k8s worker group), so the
//! controller serves the source over the same HTTP+zstd plane as per-record
//! artifact uploads, and the worker group downloads and recompiles it before
//! `build_file_dataset` runs.
//!
//! [`AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE`] exercises the transport over loopback: the
//! controller binds its artifact server on loopback, registers the dataset source,
//! injects the authority into each locally-launched worker group, and the worker groups `GET
//! /dataset/{name}` it back over real TCP + zstd.
//!
//! The controller logs
//! `served dataset source over TLS/authenticated transfer … content_encoding=zstd`
//! for the transfer. The merged records must match the single-worker-group dataset-deterministic
//! conversation set.

use crate::common;
use common::*;
use serde_json::{Value, json};

/// One single-turn conversation per row; a full-coverage `request-count` dispatches
/// each exactly once (baseline == distributed record count).
const ROWS: u32 = 18;
/// Fixed seed so the baseline and distributed runs compile the identical dataset.
const SEED: u32 = 20260715;
/// Worker groups the forced multi-process run partitions across (>= 2; 3 exercises an uneven
/// round-robin split). `ROWS`/`CONCURRENCY` are both >= this so every phase budget and
/// concurrency cap slices cleanly (distributed requires `>= worker_group_count`).
const WORKER_GROUPS: u32 = 3;
/// Concurrency cap (>= `WORKER_GROUPS` so it splits per worker group without flooring to 1).
const CONCURRENCY: u32 = 6;

/// Write a single-turn dataset file: `ROWS` deterministic `{"text", "output_length"}`
/// rows, one conversation each.
fn write_single_turn_file(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("prompts.jsonl");
    let mut body = String::new();
    for row in 0..ROWS {
        body.push_str(
            &json!({"text": format!("Stage G prompt number {row} over a file dataset"),
                    "output_length": 16})
            .to_string(),
        );
        body.push('\n');
    }
    std::fs::write(&path, body).unwrap();
    path
}

/// Run the single-turn file dataset against `h`'s mock at `worker_groups` worker groups. When
/// `force_http`, additionally set the HTTP-force seam + the explicitly raised `debug`-level artifact
/// filter so a multi-worker-group run ships the dataset over loopback HTTP+zstd and logs the
/// serve observable.
fn run_file_dataset(
    h: &AIPerfHarness,
    file: &std::path::Path,
    worker_groups: u32,
    force_http: bool,
    explicit: bool,
) -> RunResult {
    // The serve event fires in the `--execute` child; the parent re-emits every forwarded
    // child line under target `aiperf` (`cli/src/execute.rs`), and only the parent owns
    // `logs/aiperf.log`. So `aiperf=info` is required for the observable to reach the file
    // at all — the artifact target is explicitly raised to `debug` for this observable.
    let mut env: Vec<(&str, &str)> = vec![(
        "AIPERF_LOG",
        "warn,aiperf=info,aiperf_distributed_artifact=debug",
    )];
    if force_http {
        env.push(("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"));
    }
    let format = if explicit {
        "--custom-dataset-type single_turn"
    } else {
        ""
    };
    h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {} {format} --tokenizer cl100k_base \
             --concurrency {CONCURRENCY} --request-count {ROWS} \
             --random-seed {SEED} --worker-groups {worker_groups} --ui simple",
            h.mock.url,
            file.display(),
        ),
        &env,
    )
}

/// Deterministic, run-independent projection of one `profile_export.jsonl` record:
/// the GLOBAL dataset identity + the two dataset-deterministic metrics + error.
fn record_projection(r: &Value) -> String {
    let m = &r["metadata"];
    let met = &r["metrics"];
    json!({
        "conversation_id": m["conversation_id"],
        "turn_index": m["turn_index"],
        "input_sequence_length": met["input_sequence_length"],
        "output_sequence_length": met["output_sequence_length"],
        "error": r["error"],
    })
    .to_string()
}

fn sorted<T, F: Fn(&T) -> String>(items: &[T], f: F) -> Vec<String> {
    let mut v: Vec<String> = items.iter().map(f).collect();
    v.sort();
    v
}

fn aiperf_log(r: &RunResult) -> String {
    let path = r
        .artifacts
        .find_file("**/aiperf.log")
        .expect("logs/aiperf.log should exist");
    std::fs::read_to_string(&path).unwrap_or_default()
}

/// The HTTP+zstd dataset-serve observable lines: one per served source, naming the
/// dataset and encoding.
fn dataset_serve_observables(r: &RunResult) -> Vec<String> {
    aiperf_log(r)
        .lines()
        .filter(|l| l.contains("served dataset source over TLS/authenticated transfer"))
        .map(str::to_string)
        .collect()
}

/// An untyped corpus that fails detection BEFORE admission
/// (corpus preparation reads it first) refuses with the explicit-format
/// remedy — the admission resolver never sees it, so the shared detection
/// seam must carry the remedy itself.
#[tokio::test]
async fn untyped_distributed_ambiguous_corpus_fails_with_the_named_remedy() {
    if cfg!(target_os = "macos") {
        return;
    }
    let tmp = tempfile::TempDir::new().unwrap();
    // Matches both mooncake_trace and raw_payload probes (the
    // dataset-public-formats ambiguity fixture shape).
    let file = tmp.path().join("overlap.jsonl");
    std::fs::write(
        &file,
        "{\"question_id\":\"short\",\"category\":\"coding\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}\n",
    )
    .unwrap();
    let h = AIPerfHarness::new().await;
    let result = run_file_dataset(&h, &file, WORKER_GROUPS, true, false);
    assert!(!result.success());
    assert!(
        result.stdout.contains("multiple dataset loaders recognize")
            && result.stdout.contains("--custom-dataset-type"),
        "ambiguity refusal must name the explicit-format remedy:\n{}",
        result.stdout
    );
}

/// An untyped file dataset is a supported authored state. Admission resolves the omitted
/// format through the
/// loader registry's structural detection, so the untyped distributed run
/// admits and merges exactly like the untyped single-process baseline.
///
/// Path-backed file admission follows the pinned oracle's omitted-format
/// semantics (config default single_turn, default-vs-picked via
/// `model_fields_set`, structural inference for file-backed sources, pinned at
/// 62510dc2b).
#[tokio::test]
async fn untyped_distributed_admission_detects_and_matches_single_worker_group() {
    if cfg!(target_os = "macos") {
        return;
    }
    let tmp = tempfile::TempDir::new().unwrap();
    let file = write_single_turn_file(tmp.path());

    // Untyped single-process baseline: the engine auto-detects the format.
    let h_base = AIPerfHarness::new().await;
    let baseline = run_file_dataset(&h_base, &file, 1, false, false);
    assert!(
        baseline.success(),
        "untyped 1-worker-group baseline failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        baseline.exit_code,
        baseline.stdout,
        baseline.stderr
    );

    // The untyped forced-multi-process run (admission accepts it rather than
    // refusing with "got format None") detects single_turn and ships + merges.
    let h_worker_group = AIPerfHarness::new().await;
    let distributed = run_file_dataset(&h_worker_group, &file, WORKER_GROUPS, true, false);
    assert!(
        distributed.success(),
        "untyped forced-HTTP {WORKER_GROUPS}-worker-group run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        distributed.exit_code,
        distributed.stdout,
        distributed.stderr
    );
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "untyped {WORKER_GROUPS}-worker-group run must go through the controller"
    );
    assert!(
        !dataset_serve_observables(&distributed).is_empty(),
        "the untyped distributed run must still ship the source over HTTP+zstd"
    );

    let recs_base = baseline.artifacts.jsonl();
    let recs_worker_group = distributed.artifacts.jsonl();
    assert_eq!(
        recs_base.len(),
        ROWS as usize,
        "untyped baseline must emit one record per conversation"
    );
    assert_eq!(
        sorted(&recs_base, record_projection),
        sorted(&recs_worker_group, record_projection),
        "untyped distributed records diverged from the untyped baseline"
    );
}

#[tokio::test]
async fn test_distributed_dataset_shipping_matches_single_worker_group() {
    // Flaky on macOS CI like the other artifact e2es; skip there.
    if cfg!(target_os = "macos") {
        return;
    }

    let tmp = tempfile::TempDir::new().unwrap();
    let file = write_single_turn_file(tmp.path());

    let h_base = AIPerfHarness::new().await;
    let baseline = run_file_dataset(&h_base, &file, 1, false, true);
    assert!(
        baseline.success(),
        "1-worker-group baseline run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        baseline.exit_code,
        baseline.stdout,
        baseline.stderr
    );

    // Forced multi-process HTTP shipping: N worker group subprocesses GET the dataset source
    // from the controller's loopback server over zstd, then recompile it.
    let h_worker_group = AIPerfHarness::new().await;
    let distributed = run_file_dataset(&h_worker_group, &file, WORKER_GROUPS, true, true);
    assert!(
        distributed.success(),
        "forced-HTTP {WORKER_GROUPS}-worker-group file-dataset run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        distributed.exit_code,
        distributed.stdout,
        distributed.stderr
    );

    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "{WORKER_GROUPS}-worker-group run must go through the controller (distributed-heartbeat.json sidecar)"
    );
    assert!(
        baseline
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "1-worker-group baseline must be single-process (no distributed sidecar)"
    );

    let observables = dataset_serve_observables(&distributed);
    assert!(
        !observables.is_empty(),
        "no dataset-serve observable found in logs/aiperf.log — the source did not go \
         over HTTP (or the force seam did not engage). Log tail:\n{}",
        aiperf_log(&distributed)
            .lines()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .join("\n")
    );
    for line in &observables {
        assert!(
            line.contains("content_encoding=\"zstd\"") || line.contains("content_encoding=zstd"),
            "dataset-serve observable is not zstd-encoded: {line}"
        );
    }
    // The baseline (single-process, no controller) must NOT have served any dataset.
    assert!(
        dataset_serve_observables(&baseline).is_empty(),
        "single-process baseline must not serve a dataset over HTTP, but observed: {:?}",
        dataset_serve_observables(&baseline)
    );
    eprintln!(
        "HTTP+zstd dataset shipping observed: {} serve(s):\n{}",
        observables.len(),
        observables.join("\n")
    );

    let recs_base = baseline.artifacts.jsonl();
    let recs_worker_group = distributed.artifacts.jsonl();
    assert_eq!(
        recs_base.len(),
        ROWS as usize,
        "full-coverage baseline must emit one record per conversation"
    );
    assert_eq!(
        recs_base.len(),
        recs_worker_group.len(),
        "baseline and HTTP-shipped distributed must emit the same records.jsonl count"
    );
    assert_eq!(
        sorted(&recs_base, record_projection),
        sorted(&recs_worker_group, record_projection),
        "records.jsonl deterministic row SET diverged after dataset shipping"
    );
}
