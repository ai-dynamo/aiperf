// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end coverage for distributed multi-process execution via `--worker-groups N`.
//!
//! `--worker-groups N` sets `runtime.worker_groups` in the projected protocol-v2 envelope; the
//! launched `aiperf` becomes a controller that (via the `LocalLauncher`)
//! spawns `N` `aiperf --worker-group` subprocesses over a `(worker_group_id, worker_group_count)`
//! partition of the request budget. Worker groups fetch their sliced envelope over the
//! **velo** transport, await the controller's synchronized START, run their slice,
//! ship their records over velo, and the controller merges them into one report.
//! These tests require an `N`-worker-group run to reproduce the single-worker-group run's
//! dataset-deterministic metrics byte-for-byte through the full presentation
//! pipeline.
//!
//! Requires the launched `aiperf` to include the `distributed` worker group transport — it
//! is in the default build, so a default `cargo test` run drives it; a lean
//! `--no-default-features` build fails closed.
//!
//! Hierarchical-aggregation security refusal wording is a native contract;
//! its profile stdout ownership does not establish literal oracle parity.

use std::collections::{BTreeMap, BTreeSet};

use sha2::Digest as _;

use crate::common;
use common::*;

/// Exact virtual companion to the live worker-loss / natural-exit controls:
/// cancellation suppresses false worker loss only inside its resolved drain
/// window; completion suppresses it permanently, not until a wall-time guess.
#[test]
fn simclock_cancellation_drain_expires_exactly_but_terminal_teardown_does_not() {
    use aiperf_workloads::routing::transitions::StaleSweepSkipped;
    use aiperf_workloads::timing::phase::{
        DEFAULT_CANCEL_DRAIN_TIMEOUT_NS, cancel_drain_timeout_override_ns,
    };

    let (clock, mut router, _) =
        super::test_distributed_centralized_routing::virtual_credit_topology();
    let drain_ns = cancel_drain_timeout_override_ns()
        .unwrap()
        .unwrap_or(DEFAULT_CANCEL_DRAIN_TIMEOUT_NS);
    let cancellation_at = clock.now_ns();
    assert_eq!(router.cancel_all().unwrap().len(), 2);
    let deadline = cancellation_at + drain_ns;
    clock.advance_to(deadline - 1);
    let draining = router.sweep_stale_worker_groups(1, 1);
    assert_eq!(draining.skipped, Some(StaleSweepSkipped::Teardown));
    assert!(draining.evicted.is_empty());
    clock.advance_to(deadline);
    let expired = router.sweep_stale_worker_groups(1, 1);
    assert_eq!(expired.skipped, None);
    assert_eq!(expired.suspected.len(), 2);
    assert!(
        expired.evicted.is_empty(),
        "the first observation is not an eviction"
    );
    clock.advance_to(deadline + 1);
    let confirmed = router.sweep_stale_worker_groups(1, 1);
    assert_eq!(confirmed.evicted.len(), 2);
    assert!(
        confirmed
            .evicted
            .iter()
            .all(|loss| loss.anomalous && loss.terminal_returns.len() == 1)
    );
    assert_eq!(router.registered_worker_groups(), 0);

    let (clock, mut completed, commands) =
        super::test_distributed_centralized_routing::virtual_credit_topology();
    use aiperf_engine::distributed::credit::protocol::{
        ControllerCreditCommand, WorkerGroupCreditEvent, WorkerGroupCreditFrame,
        worker_group_worker_id,
    };
    use aiperf_workloads::routing::events::{
        CompletionEvidence, CreditReturnEvent, CreditReturnKind,
    };
    use aiperf_workloads::routing::ids::Tick;
    for command in commands {
        let ControllerCreditCommand::Credit(dispatch) = command.command else {
            unreachable!()
        };
        completed
            .apply_event(&WorkerGroupCreditFrame::new(
                command.worker_group_id,
                1,
                WorkerGroupCreditEvent::Return(CreditReturnEvent {
                    worker: worker_group_worker_id(command.worker_group_id),
                    credit: dispatch.credit,
                    kind: CreditReturnKind::Normal,
                    at: Tick(1),
                    context_overflow: false,
                    completion_error: CompletionEvidence::Unreported,
                    end_conversation_on_truncation: false,
                }),
            ))
            .unwrap();
        assert_eq!(
            completed.active_credits(command.worker_group_id).unwrap(),
            0
        );
    }
    completed.mark_credits_complete();
    for now in [
        deadline - 1,
        deadline,
        deadline + 1,
        deadline + 300_000_000_000,
    ] {
        clock.advance_to(now);
        let teardown = completed.sweep_stale_worker_groups(1, 1);
        assert_eq!(teardown.skipped, Some(StaleSweepSkipped::Teardown));
        assert!(teardown.evicted.is_empty());
        assert_eq!(completed.registered_worker_groups(), 2);
    }
}

/// The dataset-deterministic metrics a distributed merge must reproduce exactly: they
/// depend only on the seeded synthetic dataset (input tokens) and the deterministic
/// mock's response (output tokens), not on wall-clock timing.
const DETERMINISTIC_METRICS: &[&str] = &["input_sequence_length", "output_sequence_length"];

/// Structural equality where numbers may differ by float summation-order
/// rounding (a few ULPs): the fan-out run merges the same samples in a
/// different association order, so a derived statistic such as `std` can differ
/// in its last digit while every count, extremum and percentile stays exact.
fn json_equal_up_to_float_rounding(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value;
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

/// Deliberately nonlexical authored session IDs. Distributed merging must restore this
/// resident insertion order rather than sorting by session identifier.
const RESIDENT_INPUT_SESSION_IDS: [&str; 7] = ["z-2", "a-9", "m-1", "x-0", "b-7", "q-3", "c-4"];

fn resident_input_payload(position: usize, session_id: &str) -> String {
    format!(
        r#"{{"model" : "{DEFAULT_MODEL}", "messages" : [ {{"role" : "user", "content" : "resident raw {session_id}"}} ], "max_tokens" : 7, "source_position" : {position}}}"#
    )
}

/// Write an `inputs_json` dataset by hand so the final distributed artifact must
/// preserve each opaque raw request body without `serde_json::Value` reserialization.
fn write_resident_inputs_dataset(dir: &std::path::Path) -> std::path::PathBuf {
    let sessions = RESIDENT_INPUT_SESSION_IDS
        .iter()
        .enumerate()
        .map(|(position, session_id)| {
            format!(
                r#"{{"session_id":"{session_id}","payloads":[{}]}}"#,
                resident_input_payload(position, session_id)
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let path = dir.join("resident_inputs.json");
    std::fs::write(&path, format!(r#"{{"data":[{sessions}]}}"#)).unwrap();
    path
}

fn resident_inputs_config(url: &str, file: &std::path::Path, worker_groups: u32) -> String {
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
        \x20   type: file\n\
        \x20   format: inputs_json\n\
        \x20   path: {}\n\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   sessions: {}\n\
        \x20   concurrency: 3\n\
         \n\
         runtime:\n\
        \x20 workers: {worker_groups}\n\
        \x20 worker_groups: {worker_groups}\n",
        file.display(),
        RESIDENT_INPUT_SESSION_IDS.len(),
    )
}

fn run_resident_inputs(
    harness: &AIPerfHarness,
    dataset: &std::path::Path,
    worker_groups: u32,
) -> RunResult {
    let config_dir = tempfile::TempDir::new().unwrap();
    let config = config_dir.path().join("resident_inputs.yaml");
    std::fs::write(
        &config,
        resident_inputs_config(&harness.mock.url, dataset, worker_groups),
    )
    .unwrap();
    harness.run(&format!(
        "--config {} --export-level raw --ui simple",
        config.display()
    ))
}

/// One `profile_export_raw.jsonl` line decoded with the request body kept as
/// verbatim source text: `RawValue` retains the exact dispatched bytes, which
/// for a zero-copy `inputs_json` dataset are the hand-authored payload bytes.
#[derive(serde::Deserialize)]
struct ResidentRawRecord {
    metadata: ResidentRawMetadata,
    payload: Option<Box<serde_json::value::RawValue>>,
}

#[derive(serde::Deserialize)]
struct ResidentRawMetadata {
    session_num: u64,
    conversation_id: Option<String>,
}

/// Collect one resident-inputs run's `conversation_id -> verbatim request body`
/// bindings from its raw record stream, asserting the record-body contract that
/// the omitted `inputs.json` sidecar would carry:
///
///   * the zero-copy resident-dataset contract
///     writes NO
///     `inputs.json` for `format: inputs_json`;
///   * every authored session dispatches exactly once, at its authored resident
///     position — `session_num` is the dense global dispatch ordinal, which for
///     this sequentially sampled resident dataset IS the source position, not a
///     sort of the nonlexical session IDs;
///   * the request body on the wire is the hand-authored payload byte-for-byte
///     (whitespace and key order intact), bound to the session that authored it.
///
/// Records complete out of order, so the returned bindings are an ORDER-FREE map;
/// the ordering property above is asserted per record through `session_num`.
fn resident_raw_bindings(r: &RunResult) -> BTreeMap<String, String> {
    assert!(
        r.artifacts.find_file("**/inputs.json").is_none(),
        "inputs_json resident datasets omit inputs.json under the zero-copy contract"
    );
    let path = r
        .artifacts
        .find_file("**/*profile_export_raw.jsonl")
        .expect("raw per-record artifact");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut bindings = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        let record: ResidentRawRecord = serde_json::from_str(line).expect("raw record line parses");
        let conversation_id = record
            .metadata
            .conversation_id
            .expect("resident record carries its authored session id");
        let position = usize::try_from(record.metadata.session_num).unwrap();
        let authored_session = RESIDENT_INPUT_SESSION_IDS.get(position).unwrap_or_else(|| {
            panic!("record {index}: session_num {position} is outside the resident session set")
        });
        assert_eq!(
            conversation_id, *authored_session,
            "record {index}: resident dispatch order must follow authored source order, \
             not a sort of the session IDs"
        );
        let payload = record
            .payload
            .expect("raw record carries the dispatched request body")
            .get()
            .to_owned();
        assert_eq!(
            payload,
            resident_input_payload(position, &conversation_id),
            "record {index}: the wire body must be the authored payload byte-for-byte"
        );
        assert!(
            bindings.insert(conversation_id, payload).is_none(),
            "record {index}: session dispatched more than once"
        );
    }
    assert_eq!(
        bindings.len(),
        RESIDENT_INPUT_SESSION_IDS.len(),
        "every authored session must dispatch exactly once"
    );
    bindings
}

/// One distributed raw record with its dispatched body preserved verbatim.
#[derive(serde::Deserialize)]
struct DistributedRawRecord {
    metadata: DistributedRawMetadata,
    payload: Option<Box<serde_json::value::RawValue>>,
}

#[derive(serde::Deserialize)]
struct DistributedRawMetadata {
    global_dispatch_index: u64,
}

/// Return `global_dispatch_index -> exact request body` bindings from the real
/// merged raw-record artifact, rejecting duplicate ordinals and empty evidence.
fn distributed_raw_payload_bindings(r: &RunResult) -> BTreeMap<u64, String> {
    let path = r
        .artifacts
        .find_file("**/*profile_export_raw.jsonl")
        .expect("distributed raw per-record artifact");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut bindings = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        let record: DistributedRawRecord =
            serde_json::from_str(line).expect("distributed raw record line parses");
        let ordinal = record.metadata.global_dispatch_index;
        let payload = record
            .payload
            .expect("distributed raw record carries the dispatched request body")
            .get()
            .to_owned();
        assert!(
            bindings.insert(ordinal, payload).is_none(),
            "record {index}: dispatch ordinal {ordinal} was emitted more than once"
        );
    }
    assert!(
        !bindings.is_empty(),
        "distributed payload comparison requires raw records"
    );
    bindings
}

/// Graph raw records bind exact request bodies to session/turn identity; the
/// scheduled-only global dispatch ordinal is optional on this artifact path.
fn distributed_graph_raw_payload_bindings(r: &RunResult) -> BTreeMap<(String, u32), String> {
    #[derive(serde::Deserialize)]
    struct GraphRecord {
        metadata: GraphMetadata,
        payload: Box<serde_json::value::RawValue>,
    }
    #[derive(serde::Deserialize)]
    struct GraphMetadata {
        conversation_id: String,
        turn_index: u32,
    }
    let path = r
        .artifacts
        .find_file("**/*profile_export_raw.jsonl")
        .expect("distributed graph raw artifact");
    let text = std::fs::read_to_string(path).unwrap();
    let mut bindings = BTreeMap::new();
    for line in text.lines() {
        let record: GraphRecord = serde_json::from_str(line).expect("graph raw record");
        let identity = (record.metadata.conversation_id, record.metadata.turn_index);
        assert!(
            bindings
                .insert(identity, record.payload.get().to_owned())
                .is_none(),
            "graph session/turn identity must be unique"
        );
    }
    assert!(
        !bindings.is_empty(),
        "graph payload evidence must not be empty"
    );
    bindings
}

/// `aiperf profile --worker-groups 3` runs end-to-end and reports the full request budget.
///
#[tokio::test]
async fn test_distributed_run() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 60 --concurrency 6 --worker-groups 3 --random-seed 42 \
         --synthetic-input-tokens-mean 256 --synthetic-input-tokens-stddev 64 \
         --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "distributed run failed: {}", r.stderr);
    assert_eq!(
        r.artifacts.request_count() as u32,
        60,
        "merged distributed report must carry every worker group's records"
    );
    // Only the controller writes the distributed heartbeat after merging worker group heartbeats.
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "distributed run must emit the controller's distributed-heartbeat.json sidecar; \
         its absence means --worker-groups did not reach the runner (single-process run)"
    );
}

/// Controller-materialized remote input is consumed by two same-host workers
/// online and from the verified cache offline, with a named endpoint credential.
/// Omitted formats work with both direct-read and prepared-corpus delivery.
#[tokio::test]
async fn test_distributed_remote_dataset_online_and_offline() {
    use std::io::{Read as _, Write as _};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };

    const NAMED_CREDENTIAL: &str = "named-endpoint-credential";
    const DATASET_CREDENTIAL: &str = "named-dataset-credential";
    let body = concat!(
        "{\"session_id\":\"r0\",\"text\":\"record zero\"}\n",
        "{\"session_id\":\"r1\",\"text\":\"record one\"}\n",
        "{\"session_id\":\"r2\",\"text\":\"record two\"}\n",
        "{\"session_id\":\"r3\",\"text\":\"record three\"}\n"
    );
    let digest = format!("{:x}", sha2::Sha256::digest(body.as_bytes()));
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("dataset origin");
    listener.set_nonblocking(true).expect("nonblocking origin");
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let server = {
        let requests = Arc::clone(&requests);
        let stop = Arc::clone(&stop);
        let body = body.to_owned();
        std::thread::spawn(move || {
            loop {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let mut buffer = [0_u8; 8192];
                        let count = stream.read(&mut buffer).expect("read origin request");
                        let request = String::from_utf8_lossy(&buffer[..count]).into_owned();
                        let request_line = request.lines().next().unwrap_or_default().to_owned();
                        requests.lock().unwrap().push(request_line);
                        let (status, response_body) = if request.contains(".aiperf.json") {
                            ("404 Not Found", "")
                        } else {
                            ("200 OK", body.as_str())
                        };
                        write!(
                        stream,
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{response_body}",
                        response_body.len(),
                    )
                    .expect("write origin response");
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        std::thread::yield_now();
                    }
                    Err(error) => panic!("origin accept failed: {error}"),
                }
            }
        })
    };

    let mut mock_config = tuned_mock_config(0.0, 0.0);
    mock_config.api_key = Some(NAMED_CREDENTIAL.to_owned());
    let h = AIPerfHarness::new_with(mock_config).await;
    let dataset_url =
        format!("{origin}/data.jsonl?X-Amz-Signature={DATASET_CREDENTIAL}#sha256={digest}");
    let config_dir = tempfile::TempDir::new().expect("config directory");
    let config = config_dir.path().join("remote.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
            \x20 model: {DEFAULT_MODEL}\n\
            \x20 tokenizer: {{name: builtin}}\n\
            \x20 endpoint:\n\
            \x20   urls: [\"{}/v1/chat/completions\"]\n\
            \x20   type: chat\n\
            \x20   streaming: true\n\
            \x20   api_key: {NAMED_CREDENTIAL}\n\
            \x20 dataset:\n\
            \x20   type: file\n\
            \x20   format: single_turn\n\
            \x20   sampling: sequential\n\
            \x20   path: {dataset_url}\n\
            \x20 phases:\n\
            \x20   - name: profiling\n\
            \x20     type: concurrency\n\
            \x20     requests: 4\n\
            \x20     concurrency: 2\n\
             runtime:\n\
            \x20 workers: 2\n\
            \x20 worker_groups: 2\n\
            \x20 ui: none\n",
            h.mock.url,
        ),
    )
    .expect("write remote config");
    let cache = tempfile::TempDir::new().expect("shared remote cache");
    let cache_env = (
        "AIPERF_DATASET_REMOTE_CACHE_DIR",
        cache.path().to_str().unwrap(),
    );
    let online_env = [
        cache_env,
        ("HF_HUB_OFFLINE", "0"),
        ("AIPERF_DATASET_REMOTE_OFFLINE", "0"),
    ];
    let online = h.run_env_in_artifact_dir(
        &format!("--config {} --export-level raw", config.display()),
        &online_env,
        h.artifact_path().join("online").as_path(),
    );
    assert!(
        online.success(),
        "online distributed run failed: {}",
        online.stderr
    );
    assert_eq!(online.artifacts.request_count() as u32, 4);
    assert_eq!(online.artifacts.raw_records().len(), 4);
    assert!(
        online
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some()
    );
    let online_origin = requests.lock().unwrap().clone();
    assert!(
        !online_origin.is_empty(),
        "controller must materialize the origin"
    );
    assert!(
        online_origin.iter().any(|line| {
            line.starts_with("GET /data.jsonl?X-Amz-Signature=named-dataset-credential")
        }),
        "origin must receive the exact signed query: {online_origin:?}"
    );

    let offline = h.run_env_in_artifact_dir(
        &format!("--config {} --export-level raw", config.display()),
        &[
            cache_env,
            ("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
            ("HF_HUB_OFFLINE", "1"),
        ],
        h.artifact_path().join("offline").as_path(),
    );
    assert!(
        offline.success(),
        "offline distributed run failed: {}",
        offline.stderr
    );
    assert_eq!(offline.artifacts.request_count() as u32, 4);
    assert_eq!(offline.artifacts.raw_records().len(), 4);
    assert!(
        offline
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some()
    );
    assert_eq!(
        requests.lock().unwrap().len(),
        online_origin.len(),
        "offline workers must reuse verified bytes without another origin request"
    );

    // Without a prepared archive, controller admission must use the landed
    // source for every format probe, never reopen the authored remote URL.
    let omitted_config = config_dir.path().join("remote-omitted-format.yaml");
    let omitted_config_text = std::fs::read_to_string(&config)
        .expect("read typed remote config")
        .lines()
        .filter(|line| line.trim() != "format: single_turn")
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&omitted_config, &omitted_config_text).expect("write omitted-format config");
    let omitted_cache = tempfile::TempDir::new().expect("omitted-format remote cache");
    let before_omitted = requests.lock().unwrap().len();
    let omitted = h.run_env_in_artifact_dir(
        &format!("--config {} --export-level raw", omitted_config.display()),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                omitted_cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "0"),
        ],
        h.artifact_path().join("omitted-format").as_path(),
    );
    assert!(
        omitted.success(),
        "non-prepared omitted-format distributed run failed: {}",
        omitted.stderr
    );
    assert_eq!(omitted.artifacts.request_count() as u32, 4);
    assert_eq!(omitted.artifacts.raw_records().len(), 4);
    assert!(
        omitted
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some()
    );
    let omitted_origin = requests.lock().unwrap().clone();
    assert_eq!(
        omitted_origin[before_omitted..]
            .iter()
            .filter(|line| {
                line.starts_with("GET /data.jsonl?X-Amz-Signature=named-dataset-credential")
            })
            .count(),
        1,
        "non-prepared omitted-format input must be materialized exactly once: {omitted_origin:?}"
    );

    // Omitted scheduled formats are resolved for admission, but the prepared
    // archive and every worker must retain the authored corpus fingerprint.
    let prepared_port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("prepared-corpus port")
        .local_addr()
        .expect("prepared-corpus address")
        .port();
    let prepared_config = config_dir.path().join("remote-prepared.yaml");
    std::fs::write(
        &prepared_config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
            \x20 model: {DEFAULT_MODEL}\n\
            \x20 tokenizer: {{name: builtin}}\n\
            \x20 endpoint:\n\
            \x20   urls: [\"{}/v1/chat/completions\"]\n\
            \x20   type: chat\n\
            \x20   streaming: true\n\
            \x20   api_key: {NAMED_CREDENTIAL}\n\
            \x20 dataset:\n\
            \x20   type: file\n\
            \x20   sampling: sequential\n\
            \x20   path: {dataset_url}\n\
            \x20 phases:\n\
            \x20   - name: profiling\n\
            \x20     type: concurrency\n\
            \x20     requests: 4\n\
            \x20     concurrency: 2\n\
             runtime:\n\
            \x20 workers: 2\n\
            \x20 worker_groups: 2\n\
            \x20 prepared_corpus_base_url: http://127.0.0.1:{prepared_port}/dataset\n\
            \x20 ui: none\n",
            h.mock.url,
        ),
    )
    .expect("write prepared remote config");
    let prepared_cache = tempfile::TempDir::new().expect("prepared remote cache");
    let prepared_env = [
        (
            "AIPERF_DATASET_REMOTE_CACHE_DIR",
            prepared_cache.path().to_str().unwrap(),
        ),
        ("HF_HUB_OFFLINE", "0"),
        ("AIPERF_DATASET_REMOTE_OFFLINE", "0"),
    ];
    let before_prepared = requests.lock().unwrap().len();
    let prepared = h.run_env_in_artifact_dir(
        &format!("--config {} --export-level raw", prepared_config.display()),
        &prepared_env,
        h.artifact_path().join("prepared").as_path(),
    );
    assert!(
        prepared.success(),
        "prepared omitted-format distributed run failed: {}",
        prepared.stderr
    );
    assert_eq!(prepared.artifacts.request_count() as u32, 4);
    assert_eq!(prepared.artifacts.raw_records().len(), 4);
    assert!(
        prepared
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some()
    );
    let prepared_origin = requests.lock().unwrap().clone();
    assert_eq!(
        prepared_origin[before_prepared..]
            .iter()
            .filter(|line| {
                line.starts_with("GET /data.jsonl?X-Amz-Signature=named-dataset-credential")
            })
            .count(),
        1,
        "prepared remote input must be materialized exactly once: {prepared_origin:?}"
    );
    let expected_payloads = distributed_raw_payload_bindings(&online);
    let offline_payloads = distributed_raw_payload_bindings(&offline);
    let omitted_payloads = distributed_raw_payload_bindings(&omitted);
    let prepared_payloads = distributed_raw_payload_bindings(&prepared);
    assert_eq!(
        &omitted_payloads, &expected_payloads,
        "non-prepared omitted-format requests must equal the typed online reference byte-for-byte"
    );
    assert_eq!(
        &offline_payloads, &expected_payloads,
        "offline scheduled requests must equal the non-prepared online reference byte-for-byte"
    );
    assert_eq!(
        &prepared_payloads, &expected_payloads,
        "prepared scheduled requests must equal the non-prepared online reference byte-for-byte"
    );
    stop.store(true, Ordering::Relaxed);
    server.join().expect("origin server");
}

/// Typed remote WEKA inputs restore one prepared corpus in graph and
/// trajectory-agentic workers without recomputing a different request fingerprint.
#[tokio::test]
async fn test_distributed_typed_remote_graph_prepared_corpus_restores() {
    use std::io::{Read as _, Write as _};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };

    let body = format!(
        concat!(
            "{{\"id\":\"remote-weka\",\"models\":[\"{DEFAULT_MODEL}\"],",
            "\"block_size\":8,\"hash_id_scope\":\"local\",\"tool_tokens\":0,\"system_tokens\":0,",
            "\"requests\":[",
            "{{\"t\":0.0,\"type\":\"n\",\"model\":\"{DEFAULT_MODEL}\",\"in\":16,",
            "\"out\":1,\"hash_ids\":[1,2],\"input_types\":[\"text\"],",
            "\"output_types\":[\"text\"],\"stop\":\"end_turn\",\"api_time\":0.001,",
            "\"think_time\":0.0}},",
            "{{\"t\":1.0,\"type\":\"n\",\"model\":\"{DEFAULT_MODEL}\",\"in\":24,",
            "\"out\":1,\"hash_ids\":[1,2,3],\"input_types\":[\"text\"],",
            "\"output_types\":[\"text\"],\"stop\":\"end_turn\",\"api_time\":0.001,",
            "\"think_time\":0.0}}]}}\n"
        ),
        DEFAULT_MODEL = DEFAULT_MODEL
    );
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("dataset origin");
    listener.set_nonblocking(true).expect("nonblocking origin");
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let server = {
        let requests = Arc::clone(&requests);
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            loop {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let mut buffer = [0_u8; 8192];
                        let count = stream.read(&mut buffer).expect("read origin request");
                        let request = String::from_utf8_lossy(&buffer[..count]);
                        let request_line = request.lines().next().unwrap_or_default().to_owned();
                        requests.lock().unwrap().push(request_line);
                        let (status, response_body) = if request.contains(".aiperf.json") {
                            (
                                "200 OK",
                                if request.contains("formatless") {
                                    "{\"aiperf_manifest_version\":1,\"block_size\":2}"
                                } else {
                                    "{\"aiperf_manifest_version\":1,\"format\":\"weka_trace\",\"block_size\":2}"
                                },
                            )
                        } else {
                            ("200 OK", body.as_str())
                        };
                        let wire_body = if request.starts_with("HEAD ") {
                            ""
                        } else {
                            response_body
                        };
                        write!(
                            stream,
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{wire_body}",
                            response_body.len(),
                        )
                        .expect("write origin response");
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        std::thread::yield_now();
                    }
                    Err(error) => panic!("origin accept failed: {error}"),
                }
            }
        })
    };

    let h = AIPerfHarness::new().await;
    let config_dir = tempfile::TempDir::new().expect("config directory");
    // Start at turn zero and disable random RID markers so byte equality isolates
    // corpus restoration, not snapshot/cache policy. Two instances of one trace
    // opt into dataset wrapping explicitly.
    let replay_controls = "--random-seed 42 --trajectory-start-min-ratio 0 --trajectory-start-max-ratio 0 --cache-bust none --allow-dataset-wrap";
    for (label, replay_engine, dispatch, manifest_format, profiling_requests) in [
        ("graph", "graph", "independent", true, 4_usize),
        ("trajectory-agentic", "trajectory", "centralized", true, 4),
        ("formatless-graph", "graph", "independent", false, 4),
    ] {
        let data_path = if manifest_format {
            "trace.jsonl"
        } else {
            "formatless.json"
        };
        let format_line = if manifest_format {
            "    format: weka_trace\n"
        } else {
            ""
        };
        let prepared_port = std::net::TcpListener::bind("127.0.0.1:0")
            .expect("prepared-corpus port")
            .local_addr()
            .expect("prepared-corpus address")
            .port();
        let config = config_dir.path().join(format!("remote-{label}.yaml"));
        let config_text = format!(
            "schemaVersion: \"2.0\"\n\
                 benchmark:\n\
                \x20 model: {DEFAULT_MODEL}\n\
                \x20 tokenizer: {{name: builtin}}\n\
                \x20 endpoint:\n\
                \x20   url: {}/v1/chat/completions\n\
                \x20   type: chat\n\
                \x20   streaming: true\n\
                \x20 replay_engine: {replay_engine}\n\
                \x20 dataset:\n\
                \x20   type: file\n\
                {format_line}\
                \x20   sampling: sequential\n\
                \x20   path: {origin}/{data_path}\n\
                \x20 phases:\n\
                \x20   - name: profiling\n\
                \x20     type: concurrency\n\
                \x20     sessions: 2\n\
                \x20     concurrency: 2\n\
                 runtime:\n\
                \x20 workers: 2\n\
                \x20 worker_groups: 2\n\
                \x20 dispatch: {dispatch}\n\
                \x20 prepared_corpus_base_url: http://127.0.0.1:{prepared_port}/dataset\n\
                \x20 ui: none\n",
            h.mock.url,
        );
        std::fs::write(&config, &config_text).expect("write prepared remote graph config");
        let cache = tempfile::TempDir::new().expect("remote cache");
        let before = requests.lock().unwrap().len();
        let result = h.run_env_in_artifact_dir(
            &format!(
                "--config {} --export-level raw {replay_controls}",
                config.display()
            ),
            &[
                (
                    "AIPERF_DATASET_REMOTE_CACHE_DIR",
                    cache.path().to_str().unwrap(),
                ),
                ("HF_HUB_OFFLINE", "0"),
                ("AIPERF_DATASET_REMOTE_OFFLINE", "0"),
                ("NO_PROXY", "127.0.0.1,localhost"),
                ("no_proxy", "127.0.0.1,localhost"),
            ],
            h.artifact_path()
                .join(format!("prepared-{label}"))
                .as_path(),
        );
        assert!(
            result.success(),
            "{label} prepared remote graph run failed:\nstdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        // Both engines now measure both leaves of each of the two instances.
        assert_eq!(
            result.artifacts.request_count(),
            profiling_requests as f64,
            "{label}"
        );
        let raw = result.artifacts.raw_records();
        assert_eq!(
            raw.iter()
                .filter(|record| record["metadata"]["phase_kind"] == "profiling")
                .count(),
            profiling_requests,
            "{label}"
        );
        let unique_records = if replay_engine == "trajectory" {
            distributed_raw_payload_bindings(&result).len()
        } else {
            distributed_graph_raw_payload_bindings(&result).len()
        };
        assert_eq!(
            unique_records,
            raw.len(),
            "{label} unique restored requests, including warmup"
        );
        assert!(
            result
                .artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_some(),
            "{label} must execute through the distributed controller"
        );
        let log_path = result
            .artifacts
            .find_file("**/aiperf.log")
            .expect("distributed run log");
        let log = std::fs::read_to_string(log_path).expect("read distributed run log");
        assert_eq!(
            log.matches("worker graph corpus restored and bound")
                .count(),
            2,
            "{label} must restore and bind the prepared graph in each worker: {log}"
        );
        let artifacts = result.artifacts.json();
        assert_eq!(
            artifacts["input_config"]["datasets"][0]["format"], "weka_trace",
            "{label} manifest format default"
        );
        let exported_dataset = &artifacts["input_config"]["datasets"][0];
        assert!(
            exported_dataset.get("options").is_none_or(|options| {
                options.is_null()
                    || options
                        .as_object()
                        .is_some_and(|options| options.is_empty())
            }),
            "{label} must not export sidecar loader options"
        );
        assert!(
            ["block_size", "blockSize"]
                .iter()
                .all(|key| exported_dataset
                    .get(*key)
                    .is_none_or(serde_json::Value::is_null)),
            "{label} must retain per-trace block_size=8, not project sidecar block_size=2"
        );
        let origin_requests = requests.lock().unwrap();
        assert_eq!(
            origin_requests[before..]
                .iter()
                .filter(|line| line.starts_with(&format!("GET /{data_path} ")))
                .count(),
            1,
            "{label} workers must restore the prepared corpus instead of downloading it again: {:?}",
            &origin_requests[before..]
        );
        drop(origin_requests);

        let reference_config = config_dir
            .path()
            .join(format!("remote-reference-{label}.yaml"));
        let reference_text = config_text
            .lines()
            .filter(|line| !line.contains("prepared_corpus_base_url"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&reference_config, reference_text)
            .expect("write non-prepared remote graph reference config");
        let reference_cache = tempfile::TempDir::new().expect("reference remote cache");
        let reference = h.run_env_in_artifact_dir(
            &format!(
                "--config {} --export-level raw {replay_controls}",
                reference_config.display()
            ),
            &[
                (
                    "AIPERF_DATASET_REMOTE_CACHE_DIR",
                    reference_cache.path().to_str().unwrap(),
                ),
                ("HF_HUB_OFFLINE", "0"),
                ("AIPERF_DATASET_REMOTE_OFFLINE", "0"),
                ("NO_PROXY", "127.0.0.1,localhost"),
                ("no_proxy", "127.0.0.1,localhost"),
            ],
            h.artifact_path()
                .join(format!("reference-{label}"))
                .as_path(),
        );
        assert!(
            reference.success(),
            "{label} non-prepared remote graph reference failed:\nstdout:\n{}\nstderr:\n{}",
            reference.stdout,
            reference.stderr
        );
        assert_eq!(
            reference.artifacts.request_count(),
            profiling_requests as f64,
            "{label}"
        );
        assert_eq!(
            reference
                .artifacts
                .raw_records()
                .iter()
                .filter(|record| record["metadata"]["phase_kind"] == "profiling")
                .count(),
            profiling_requests,
            "{label}"
        );
        assert!(
            reference
                .artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_some(),
            "{label} reference must also execute through the distributed controller"
        );
        if replay_engine == "trajectory" {
            assert_eq!(
                distributed_raw_payload_bindings(&result),
                distributed_raw_payload_bindings(&reference),
                "{label} all prepared request bodies must equal the same-mode reference byte-for-byte"
            );
        } else {
            assert_eq!(
                distributed_graph_raw_payload_bindings(&result),
                distributed_graph_raw_payload_bindings(&reference),
                "{label} all prepared request bodies must equal the same-mode reference byte-for-byte"
            );
        }
    }
    stop.store(true, Ordering::Relaxed);
    server.join().expect("origin server");
}

/// An explicit total cannot silently create extra workers to fill groups.
#[tokio::test]
async fn test_distributed_refuses_fewer_workers_than_groups() {
    let h = AIPerfHarness::new().await;
    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 6 --concurrency 3 --worker-groups 3 --workers-max 1 --ui none",
        h.mock.url
    ));
    assert!(
        !result.success(),
        "undersized explicit worker total must fail"
    );
    // `aiperf profile` reports the refusal through its console log and exit
    // error panel on stdout; stderr carries only the oracle-format pre-handoff
    // log lines, so read both streams (`RunResult::output`).
    let output = result.output();
    assert!(
        output.contains("must be at least the worker group count"),
        "expected topology refusal, got: {output}"
    );
}

/// One authored series/config for the virtual pacing proof and the live CLI control.
fn outer_group_rate_config(root: &std::path::Path, url: &str) -> std::path::PathBuf {
    let series = root.join("outer-group-rate.json");
    std::fs::write(
        &series,
        r#"[{"time_s":0,"qps":4},{"time_s":2,"qps":4},{"time_s":2.01,"qps":8},{"time_s":10,"qps":8}]"#,
    )
    .unwrap();
    let config = root.join("outer-group-rate.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
            \x20 model: {DEFAULT_MODEL}\n\
            \x20 endpoint:\n\
            \x20   url: {}/v1/chat/completions\n\
            \x20   type: chat\n\
            \x20   streaming: true\n\
            \x20 dataset:\n\
            \x20   type: synthetic\n\
            \x20   entries: 32\n\
            \x20   prompts:\n\
            \x20     isl: 32\n\
            \x20     osl: 4\n\
            \x20 tokenizer: {{name: builtin}}\n\
            \x20 profiling:\n\
            \x20   type: constant\n\
            \x20   requests: 24\n\
            \x20   concurrency: 4\n\
            \x20   rateSeries: {}\n\
             runtime:\n\
            \x20 workers: 2\n\
            \x20 worker_groups: 2\n\
            \x20 dispatch: independent\n",
            url,
            series.display(),
        ),
    )
    .unwrap();
    config
}

/// Run each production-partitioned member through the native phase consumer on
/// its SimClock dry-run transport. The actual emitted issuance timeline, not a
/// separately constructed interval generator, owns the exact pacing contract.
#[test]
fn simclock_outer_group_rate_series_applies_exact_partitioned_plateaus() {
    use aiperf_core::config::model::BenchmarkRun;
    use aiperf_core::config::model::transport::{DryRunConfig, Transport};
    use aiperf_core::protocol::runner_v2::RunRequestV2;
    use aiperf_engine::distributed::controller::{WorkerGroupPlan, build_worker_group_run};

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::simclock_outer_group_rate_series_applies_exact_partitioned_plateaus"
        ),
        &[("AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL", Some("0.1"))],
    ) {
        return;
    }
    let fixture = tempfile::tempdir().unwrap();
    let config = outer_group_rate_config(fixture.path(), "http://127.0.0.1:1234");
    let request = aiperf::profile::compile_config_v2_for_option_surface_gate(&config).unwrap();
    let run: BenchmarkRun = serde_json::from_value(request["run"].clone()).unwrap();
    for group in 0..2 {
        let mut member = build_worker_group_run(
            &run,
            WorkerGroupPlan {
                worker_group_id: group,
                worker_group_count: 2,
                artifact_dir: fixture.path().join(format!("group-{group}")),
                injected_seed: Some(42),
                planned_replay_traces: BTreeSet::new(),
                controller_owned: false,
            },
        )
        .unwrap();
        let phases = member.cfg.phases.as_ref().unwrap();
        assert_eq!(phases.len(), 1);
        assert_eq!(phases[0].common.requests, Some(12));
        let points = &phases[0].common.rate_series.as_ref().unwrap().points;
        assert_eq!(
            points
                .iter()
                .map(|point| (point.time_s, point.qps))
                .collect::<Vec<_>>(),
            [(0.0, 2.0), (2.0, 2.0), (2.01, 4.0), (10.0, 4.0)]
        );
        // Standalone --execute-v2 has initial-request authority and prepares
        // fresh synthetic inputs, not the controller's published corpus. Drop
        // only that controller-envelope provenance; keep strict admission and
        // all partitioned phase/rate/worker/dispatch settings unchanged.
        assert!(member.authored_corpus_bounds.take().is_some());
        // Replace the leaf transport/clock and enable record capture. The
        // native phase consumer still builds and executes the actual schedule.
        member.cfg.transport = Some(Transport::DryRun(Box::new(DryRunConfig {
            clock: Some("sim".into()),
            ttft_ms: Some(1.0),
            itl_ms: Some(0.0),
            ttft_jitter_cv: Some(0.0),
            itl_jitter_cv: Some(0.0),
            ..Default::default()
        })));
        let artifacts = member.cfg.artifacts.as_mut().unwrap();
        artifacts.records_path = Some("profile_export.jsonl".into());
        artifacts.raw_path = Some("profile_export_raw.jsonl".into());
        artifacts.auto_plot = false;
        let result = common::run_execute_v2_request(
            &RunRequestV2 {
                protocol_version: 2,
                run: member,
            },
            None,
            &[],
            &[],
            60,
        );
        assert!(result.success(), "group {group}: {}", result.output());
        let records = result.artifacts.raw_records();
        assert_eq!(records.len(), 12, "group {group}: {records:#?}");
        let mut issued = records
            .iter()
            .map(|record| {
                assert!(record["error"].is_null(), "{record}");
                record["metadata"]["credit_issued_monotonic_ns"]
                    .as_i64()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        issued.sort_unstable();
        // Raw stamps are run-origin-relative, unlike lifecycle timestamps.
        // Compare exact within-member spacing without inventing a clock-domain
        // conversion or claiming anything about the initial setup/phase delay.
        let gaps: Vec<_> = issued.windows(2).map(|pair| pair[1] - pair[0]).collect();
        // 2QPS → one pending arrival retargeted by the 100ms series cadence
        // → 4QPS. Ignored updates or any additional scaling fail this trace.
        assert_eq!(
            gaps,
            [
                500_000_000,
                500_000_000,
                500_000_000,
                350_000_000,
                250_000_000,
                250_000_000,
                250_000_000,
                250_000_000,
                250_000_000,
                250_000_000,
                250_000_000
            ],
            "group {group}: native phase consumption must apply both partitioned plateaus; issued={issued:?}"
        );
    }
}

/// A two-group CLI configuration preserves the merged request budget and
/// dense ordinals. Residues check ordinal arithmetic, not independent emitter
/// provenance; exact per-member phase consumption belongs to the SimClock proof.
#[tokio::test]
async fn test_distributed_outer_group_rate_series() {
    let h = AIPerfHarness::new_with(tuned_mock_config(5.0, 0.0)).await;
    let config = outer_group_rate_config(h.artifact_dir.path(), &h.mock.url);
    let r = h.run(&format!(
        "--config {} --tokenizer builtin --random-seed 42 --export-level raw --ui simple",
        config.display(),
    ));
    assert!(r.success(), "distributed series failed: {}", r.stderr);
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some()
    );
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 24);
    let mut by_residue = BTreeMap::<u64, Vec<u64>>::new();
    let mut ordinals = Vec::new();
    for record in raw {
        let ordinal = record["metadata"]["global_dispatch_index"]
            .as_u64()
            .unwrap();
        ordinals.push(ordinal);
        // This classification is derived from ordinals, not a worker identity.
        by_residue.entry(ordinal % 2).or_default().push(ordinal);
    }
    ordinals.sort_unstable();
    assert_eq!(ordinals, (0..24).collect::<Vec<u64>>());
    assert_eq!(by_residue.len(), 2, "both ordinal residues must be present");
    for (residue, mut owned) in by_residue {
        owned.sort_unstable();
        assert_eq!(owned.len(), 12);
        assert_eq!(owned, (residue..24).step_by(2).collect::<Vec<_>>());
    }
}

/// The distributed controller publishes the end-of-run console summary itself
/// (the distributed controller's `console_summary` arm, after the
/// merged export plane): a `--worker-groups N` run must print the same
/// summary a single-process run prints — tables, trailer, and announced
/// exports — proving that publication path end to end.
#[tokio::test]
async fn test_distributed_prints_exit_summary() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 12 --concurrency 3 --worker-groups 2 --random-seed 42 \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 4 --output-tokens-stddev 0 --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "distributed run failed: {}", r.stderr);
    // The run really was distributed (the controller's sidecar exists), so
    // this summary can only have come from the controller's publication.
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "expected a distributed controller run"
    );
    for marker in [
        "LLM Metrics",
        "CLI Command:",
        "Benchmark Duration",
        "CSV Export:",
        "JSON Export:",
        "Log File:",
    ] {
        assert!(
            r.stdout.contains(marker),
            "missing {marker:?} from the distributed run's summary:\n{}",
            r.stdout
        );
    }
}

/// A post-commit controller failure retains the already-authoritative native report.
///
/// Pre-seeding the sidecar path as a directory leaves `aiperf-v2.json` writable,
/// then deterministically makes the later heartbeat publication fail. This proves
/// that a reporting-stage failure cannot hide or replace the committed report.
#[tokio::test]
async fn test_distributed_heartbeat_failure_retains_native_report() {
    let h = AIPerfHarness::new().await;
    let heartbeat_path = h.artifact_path().join("distributed-heartbeat.json");
    std::fs::create_dir(&heartbeat_path).expect("reserve heartbeat sidecar path as directory");

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 12 --concurrency 3 --worker-groups 3 --random-seed 42 \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 4 --output-tokens-stddev 0 --ui simple",
        h.mock.url
    ));

    assert!(
        !r.success(),
        "a directory blocking the heartbeat sidecar must fail the run; stdout={} stderr={}",
        r.stdout,
        r.stderr
    );
    assert!(
        r.stdout.contains("distributed-heartbeat.json"),
        "the reporting failure must identify the blocked post-commit sidecar; stdout={}",
        r.stdout
    );
    assert!(
        r.artifacts.native_json().is_object(),
        "the committed native report remains readable after the later failure"
    );
}

/// Assert the parent-level terminal-failure contract for an injected primary
/// exporter failure: nonzero exit, the exporter diagnostic on stderr, no
/// success announcement on stdout, the committed native report retained, and
/// a partial-ready marker naming the failed exporter.
fn assert_primary_exporter_failure_run(r: &RunResult, marker_path: &std::path::Path) {
    assert!(
        !r.success(),
        "an injected primary exporter failure must fail the run; stdout={} stderr={}",
        r.stdout,
        r.stderr
    );
    assert_eq!(
        r.exit_code, 1,
        "export-plane failure is an ordinary failure exit, not an internal error"
    );
    assert!(
        r.stdout.contains("export_failed"),
        "stdout must carry the export_failed diagnostic code; stdout={}",
        r.stdout
    );
    assert!(
        r.stdout.contains("test_injected_primary_failure"),
        "stdout must retain the failed exporter's identity; stdout={}",
        r.stdout
    );
    assert!(
        !r.stdout.contains("AIPerf run completed"),
        "a failed run must not print the success announcement; stdout={}",
        r.stdout
    );
    assert!(
        r.artifacts.native_json().is_object(),
        "the committed native report remains readable after the export failure"
    );
    let marker: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(marker_path)
            .expect("partial results-ready marker must exist in the artifact dir"),
    )
    .expect("marker parses");
    assert_eq!(marker["ready"], true);
    assert_eq!(marker["partial"], true);
    assert_eq!(marker["was_cancelled"], false);
    assert_eq!(
        marker["failed_exporters"],
        serde_json::json!(["test_injected_primary_failure"])
    );
}

/// With the controller publishing the partial-ready
/// marker itself (the normal failure state), the parent CLI must still fail
/// the run — the marker only tells artifact readers partial results exist.
#[tokio::test]
async fn test_distributed_primary_exporter_failure_fails_run() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --request-count 12 --concurrency 3 --worker-groups 2 --random-seed 42 \
             --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 4 --output-tokens-stddev 0 --ui simple",
            h.mock.url
        ),
        &[("AIPERF_TEST_FAIL_PRIMARY_EXPORTER", "1")],
    );
    assert_primary_exporter_failure_run(&r, &h.artifact_path().join(".aiperf_results_ready.json"));
}

/// The publication-pending half of the same contract: with controller-side
/// marker publication withheld, the parent CLI's fallback publishes the
/// partial-ready marker before failing the run identically.
#[tokio::test]
async fn test_distributed_primary_exporter_failure_publishes_pending_marker() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --request-count 12 --concurrency 3 --worker-groups 2 --random-seed 42 \
             --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 4 --output-tokens-stddev 0 --ui simple",
            h.mock.url
        ),
        &[
            ("AIPERF_TEST_FAIL_PRIMARY_EXPORTER", "1"),
            ("AIPERF_TEST_SKIP_PARTIAL_READY_MARKER", "1"),
        ],
    );
    assert_primary_exporter_failure_run(&r, &h.artifact_path().join(".aiperf_results_ready.json"));
}

/// Wait for causal evidence, rather than assuming a worker send has arrived at
/// the controller or that a broadcast has already cancelled a parked worker.
#[cfg(debug_assertions)]
async fn wait_for_terminal_gate_markers(
    profile: &mut RunningProfile,
    gate: &std::path::Path,
    markers: &[(&str, &str)],
) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let observed: Vec<_> = markers
            .iter()
            .map(|(name, _)| std::fs::read_to_string(gate.join(name)).ok())
            .collect();
        if observed
            .iter()
            .zip(markers)
            .all(|(actual, (_, expected))| actual.as_deref() == Some(*expected))
        {
            return;
        }
        assert!(
            profile
                .try_wait()
                .expect("check profile liveness")
                .is_none(),
            "profile exited before terminal evidence {markers:?}: {observed:?}"
        );
        assert!(
            std::time::Instant::now() < deadline,
            "terminal evidence did not arrive {markers:?}: {observed:?}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

/// The merged measurements survive a later worker-tail failure. The report
/// records the run's cancellation snapshot, not a retroactive request failure.
#[cfg(debug_assertions)]
fn assert_post_partition_worker_failure_artifacts(result: &RunResult, was_cancelled: bool) {
    let report = result.artifacts.native_json();
    assert_eq!(
        report["metrics"]["request_count"]["series"][0]["stats"]["total"].as_f64(),
        Some(12.0),
        "the native merged report must retain all completed requests: {report}"
    );
    assert_eq!(report["summary"]["was_cancelled"], was_cancelled);
    let records = result.artifacts.raw_records();
    assert_eq!(
        records.len(),
        12,
        "merged raw output lost completed requests"
    );
    let mut request_ids = BTreeSet::new();
    for record in &records {
        let request_id = record["metadata"]["x_request_id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .expect("raw record has a request identity");
        assert!(
            request_ids.insert(request_id),
            "duplicate raw request: {request_id}"
        );
        assert_eq!(
            record["status"], 200,
            "request completed successfully: {record}"
        );
        assert!(
            record.get("error").is_none_or(serde_json::Value::is_null),
            "a terminal worker failure must not invent a request failure: {record}"
        );
        assert_eq!(
            record["metadata"]["was_cancelled"], false,
            "all requests completed before the terminal gate: {record}"
        );
        assert!(
            record["metadata"]["request_end_ns"].as_i64().is_some(),
            "every retained request must have a terminal timestamp: {record}"
        );
    }
    assert!(
        !result
            .artifacts
            .dir
            .join(".aiperf_results_ready.json")
            .exists(),
        "a run failed by a worker verdict must not publish a results-ready marker"
    );
}

/// A worker that shipped a valid partition can still fail its own terminal
/// report/export tail. That later failure must fail the whole run rather than
/// letting the controller present the surviving merged data as a complete success.
#[cfg(debug_assertions)]
#[tokio::test]
async fn test_distributed_worker_failure_after_partition_fails_run() {
    assert_post_partition_terminal_outcome(true, false).await;
}

/// An exportable merged outcome gate cannot turn a failed worker tail into
/// complete Failed readiness or hide the authenticated worker diagnostic.
#[cfg(debug_assertions)]
#[tokio::test]
async fn test_distributed_worker_failure_vetoes_request_tally_readiness() {
    assert_post_partition_terminal_outcome(true, true).await;
}

/// Healthy worker tails still allow complete Failed readiness for an exportable
/// merged outcome gate; the finalization veto must not suppress valid results.
#[cfg(debug_assertions)]
#[tokio::test]
async fn test_distributed_request_tally_readiness_with_successful_worker_finalization() {
    assert_post_partition_terminal_outcome(false, true).await;
}

#[cfg(debug_assertions)]
async fn assert_post_partition_terminal_outcome(worker_failed: bool, merged_tally_failed: bool) {
    let h = AIPerfHarness::new().await;
    let gate = tempfile::tempdir().expect("create terminal failure gates");
    let mut profile = h.spawn_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --request-count 12 --concurrency 3 --worker-groups 2 --random-seed 42 \
             --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 4 --output-tokens-stddev 0 --export-level raw --ui simple",
            h.mock.url
        ),
        &[
            ("AIPERF_E2E_FAULTS", "1"),
            (
                "AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME",
                if merged_tally_failed {
                    "tally"
                } else {
                    "timeout"
                },
            ),
            (
                "AIPERF_E2E_WORKER_TERMINAL_GATE",
                gate.path().to_str().expect("terminal gate path is UTF-8"),
            ),
            (
                "AIPERF_E2E_FAIL_AFTER_TERMINAL_WRITE_ID",
                if worker_failed { "1" } else { "none" },
            ),
        ],
    );
    struct ReleaseGates(std::path::PathBuf);
    impl Drop for ReleaseGates {
        fn drop(&mut self) {
            let _ = std::fs::write(self.0.join("release"), b"release");
            let _ = std::fs::write(self.0.join("controller-release"), b"release");
        }
    }
    // Dropped before `profile` on every unwind, so a failed assertion cannot
    // strand the controller or either worker behind its test gate.
    let _release = ReleaseGates(gate.path().to_path_buf());

    let ready = [
        gate.path().join("controller-ready"),
        gate.path().join("ready-0"),
        gate.path().join("ready-1"),
    ];
    let startup_deadline =
        std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(180));
    let mut hold_deadline = None;
    loop {
        let observed = ready.each_ref().map(|path| path.is_file());
        let now = std::time::Instant::now();
        if observed.iter().any(|ready| *ready) && hold_deadline.is_none() {
            // The production terminal-write gate holds for 60 seconds.
            hold_deadline = Some(now + std::time::Duration::from_secs(45));
        }
        let deadline = hold_deadline.map_or(startup_deadline, |hold| hold.min(startup_deadline));
        assert!(now < deadline, "terminal gates did not arm together");
        if profile
            .try_wait()
            .expect("check controller liveness")
            .is_some()
        {
            let result = profile.finish();
            panic!(
                "controller exited before the coordinated post-partition failure: {}",
                result.output()
            );
        }
        if observed.iter().all(|ready| *ready) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // Collection has stopped and every worker finished its artifact writes.
    // Only now release worker 1 into its selected result; an injected failure
    // cannot win the earlier partition-watcher race even by timing accident.
    std::fs::write(gate.path().join("release"), b"release").expect("release workers");
    wait_for_terminal_gate_markers(
        &mut profile,
        gate.path(),
        &[
            ("finalized-0", "0"),
            ("finalized-1", if worker_failed { "1" } else { "0" }),
        ],
    )
    .await;
    assert!(
        profile
            .try_wait()
            .expect("check held controller liveness")
            .is_none(),
        "the controller must remain held after receiving both worker verdicts"
    );
    std::fs::write(gate.path().join("controller-release"), b"release")
        .expect("release controller merge and finalization");

    let result = profile.finish();
    let output = result.output();
    assert_eq!(
        result.exit_code, 1,
        "a worker's post-partition failure must not report a successful run: {output}"
    );
    assert_eq!(
        output.contains("finalized with unsuccessful exit code 1"),
        worker_failed,
        "the controller must preserve the authenticated worker outcome: {output}"
    );
    if merged_tally_failed {
        assert!(
            output.contains("injected merged request-tally failure"),
            "the merged outcome fault must actually be reached: {output}"
        );
    }
    assert!(
        !output.contains("AIPerf run completed"),
        "a failed worker must not produce a success announcement: {output}"
    );
    assert!(
        !output.contains("retaining controller sources after incomplete worker group teardown"),
        "a fully finalized worker failure must release controller scratch: {output}"
    );
    if worker_failed {
        assert_post_partition_worker_failure_artifacts(&result, false);
    } else {
        assert_eq!(result.artifacts.raw_records().len(), 12);
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(result.artifacts.dir.join(".aiperf_results_ready.json"))
                .expect("healthy finalization permits tally readiness"),
        )
        .expect("readiness JSON");
        assert_eq!(marker["ready"], true, "{marker}");
        assert_eq!(marker["partial"], false, "{marker}");
        assert_eq!(marker["terminal_phase"], "Failed", "{marker}");
        assert!(
            marker["terminal_error"]
                .as_str()
                .is_some_and(|message| message.contains("injected merged request-tally failure")),
            "the marker must attest the tally failure: {marker}"
        );
    }
}

/// A worker that already finalized a post-partition failure stays a failure
/// when the operator cancels the run afterwards: the later cancellation latch
/// must not mask the authenticated worker exit code as an ordinary cancel.
#[cfg(all(unix, debug_assertions))]
#[tokio::test]
async fn test_distributed_worker_failure_survives_later_cancellation() {
    assert_worker_failure_survives_later_cancellation(false).await;
}

/// Controller exporter diagnostics remain visible without laundering the worker
/// failure into the cancellation exit code.
#[cfg(all(unix, debug_assertions))]
#[tokio::test]
async fn test_distributed_worker_failure_survives_later_cancellation_and_exporter_failure() {
    assert_worker_failure_survives_later_cancellation(true).await;
}

#[cfg(all(unix, debug_assertions))]
async fn assert_worker_failure_survives_later_cancellation(exporter_failed: bool) {
    let h = AIPerfHarness::new().await;
    let gate = tempfile::tempdir().expect("create terminal failure gates");
    let mut env = vec![
        ("AIPERF_E2E_FAULTS", "1"),
        ("AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME", "timeout"),
        (
            "AIPERF_E2E_WORKER_TERMINAL_GATE",
            gate.path().to_str().expect("terminal gate path is UTF-8"),
        ),
        ("AIPERF_E2E_FAIL_AFTER_TERMINAL_WRITE_ID", "1"),
    ];
    if exporter_failed {
        env.push(("AIPERF_TEST_FAIL_PRIMARY_EXPORTER", "1"));
    }
    let mut profile = h.spawn_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --request-count 12 --concurrency 3 --worker-groups 2 --random-seed 42 \
             --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 4 --output-tokens-stddev 0 \
             --export-level raw --log-level debug --ui simple",
            h.mock.url
        ),
        &env,
    );
    struct ReleaseGates(std::path::PathBuf);
    impl Drop for ReleaseGates {
        fn drop(&mut self) {
            let _ = std::fs::write(self.0.join("release"), b"release");
            let _ = std::fs::write(self.0.join("controller-release"), b"release");
        }
    }
    let _release = ReleaseGates(gate.path().to_path_buf());

    let ready = [
        gate.path().join("controller-ready"),
        gate.path().join("ready-0"),
        gate.path().join("ready-1"),
    ];
    let startup_deadline =
        std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(180));
    let mut hold_deadline = None;
    loop {
        let observed = ready.each_ref().map(|path| path.is_file());
        let now = std::time::Instant::now();
        if observed.iter().any(|ready| *ready) && hold_deadline.is_none() {
            // The production terminal-write gate holds for 60 seconds.
            hold_deadline = Some(now + std::time::Duration::from_secs(45));
        }
        let deadline = hold_deadline.map_or(startup_deadline, |hold| hold.min(startup_deadline));
        assert!(now < deadline, "terminal gates did not arm together");
        if profile
            .try_wait()
            .expect("check controller liveness")
            .is_some()
        {
            let result = profile.finish();
            panic!(
                "controller exited before the coordinated post-partition failure: {}",
                result.output()
            );
        }
        if observed.iter().all(|ready| *ready) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // Worker 1 fails after its partition and artifact writes. Wait for the
    // controller's judged receipt, not the worker's pre-send failure marker,
    // while the controller is still held before its report commit.
    std::fs::write(gate.path().join("release"), b"release").expect("release workers");
    wait_for_terminal_gate_markers(
        &mut profile,
        gate.path(),
        &[("finalized-0", "0"), ("finalized-1", "1")],
    )
    .await;
    assert!(
        profile
            .try_wait()
            .expect("check held controller liveness")
            .is_none(),
        "the controller must remain held after receiving both worker verdicts"
    );

    // Only now cancel. Keep the report gate held until the surviving worker
    // observes the controller's native cancel push, proving the controller
    // latched cancellation after judging worker 1 and before report commit.
    let mut phase_drains = profile.phase_drain_observer();
    assert!(
        phase_drains.borrow().is_empty(),
        "no worker was cancelled yet"
    );
    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(profile.id() as i32),
        nix::sys::signal::Signal::SIGINT,
    )
    .expect("interrupt the public profile process");
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        while !phase_drains.borrow().contains(&0) {
            phase_drains
                .changed()
                .await
                .expect("cancel drain observer remains open");
        }
    })
    .await
    .expect("surviving worker observes controller cancellation before report release");
    assert!(
        profile
            .try_wait()
            .expect("check cancelled controller liveness")
            .is_none(),
        "controller must still be held before the cancelled report commit"
    );
    std::fs::write(gate.path().join("controller-release"), b"release")
        .expect("release cancelled controller merge and finalization");
    let result = profile.finish();
    let output = result.output();
    assert_eq!(
        result.exit_code, 1,
        "a finalized worker failure is an ordinary failure exit, not a cancellation: {output}"
    );
    assert!(
        output.contains("worker group 1 finalized with unsuccessful exit code 1"),
        "a later cancellation must not mask the finalized worker failure: {output}"
    );
    assert!(
        !output.contains("AIPerf run completed"),
        "a failed worker must not produce a success announcement: {output}"
    );
    assert!(
        !output.contains("retaining controller sources after incomplete worker group teardown"),
        "a fully finalized worker failure must release controller scratch: {output}"
    );
    if exporter_failed {
        assert!(
            output.contains("export_failed"),
            "named exporter diagnostic lost: {output}"
        );
        assert!(
            output.contains("test_injected_primary_failure"),
            "exporter identity lost: {output}"
        );
    }
    assert_post_partition_worker_failure_artifacts(&result, true);
}

/// A controller failure cancels workers that are still in their terminal tail.
/// Their cancellation exit 130 is not a second worker failure and
/// must not retain scratch after the original controller error.
#[cfg(debug_assertions)]
#[tokio::test]
async fn test_distributed_controller_failure_does_not_misclassify_worker_cancellation() {
    let h = AIPerfHarness::new().await;
    let gate = tempfile::tempdir().expect("create controller failure gates");
    let mut profile = h.spawn_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --request-count 12 --concurrency 3 --worker-groups 2 --random-seed 42 \
             --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 4 --output-tokens-stddev 0 --ui simple",
            h.mock.url
        ),
        &[
            ("AIPERF_E2E_FAULTS", "1"),
            ("AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME", "error"),
            (
                "AIPERF_E2E_WORKER_TERMINAL_GATE",
                gate.path().to_str().expect("terminal gate path is UTF-8"),
            ),
        ],
    );
    struct ReleaseGates(std::path::PathBuf);
    impl Drop for ReleaseGates {
        fn drop(&mut self) {
            let _ = std::fs::write(self.0.join("release"), b"release");
            let _ = std::fs::write(self.0.join("controller-release"), b"release");
        }
    }
    let _release = ReleaseGates(gate.path().to_path_buf());

    let ready = [
        gate.path().join("controller-ready"),
        gate.path().join("ready-0"),
        gate.path().join("ready-1"),
    ];
    let startup_deadline =
        std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(180));
    let mut hold_deadline = None;
    loop {
        let observed = ready.each_ref().map(|path| path.is_file());
        let now = std::time::Instant::now();
        if observed.iter().any(|ready| *ready) && hold_deadline.is_none() {
            // Observe all gates before any 60-second terminal hold can expire.
            hold_deadline = Some(now + std::time::Duration::from_secs(45));
        }
        let deadline = hold_deadline.map_or(startup_deadline, |hold| hold.min(startup_deadline));
        assert!(now < deadline, "terminal gates did not arm together");
        if profile
            .try_wait()
            .expect("check controller liveness")
            .is_some()
        {
            let result = profile.finish();
            panic!(
                "controller exited before the coordinated failure: {}",
                result.output()
            );
        }
        if observed.iter().all(|ready| *ready) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // The controller fails first. Prove its native cancel push reached each
    // worker's actual cancellation token while the pre-snapshot gates hold.
    // Waiting for profile exit would instead deadlock finalization until the
    // controller's teardown deadline, and could only observe a timeout path.
    std::fs::write(gate.path().join("controller-release"), b"release")
        .expect("release controller failure");
    wait_for_terminal_gate_markers(
        &mut profile,
        gate.path(),
        &[("cancelled-0", "cancelled"), ("cancelled-1", "cancelled")],
    )
    .await;
    assert!(
        profile
            .try_wait()
            .expect("check cancelling controller liveness")
            .is_none(),
        "release the cancelled workers while the controller can still receive finalization"
    );
    std::fs::write(gate.path().join("release"), b"release").expect("release workers");
    wait_for_terminal_gate_markers(
        &mut profile,
        gate.path(),
        &[("finalized-0", "130"), ("finalized-1", "130")],
    )
    .await;
    let result = profile.finish();
    let output = result.output();
    assert_eq!(result.exit_code, 1, "{output}");
    assert!(
        output.contains("injected controller post-partition failure"),
        "the original controller error must remain authoritative: {output}"
    );
    assert!(
        !output.contains("finalized with unsuccessful exit code")
            && !output.contains("worker group failure is not the run outcome"),
        "controller-induced worker cancellation (exit 130) is not a worker failure: {output}"
    );
    assert!(
        !output.contains("retaining controller sources after incomplete worker group teardown"),
        "fully finalized cancellation must release scratch: {output}"
    );
}

/// A seedless `--worker-groups N` run derives one shared seed for all worker groups.
#[tokio::test]
async fn test_distributed_autoderives_seed_when_absent() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 30 --concurrency 6 --worker-groups 3 \
         --synthetic-input-tokens-mean 64 --output-tokens-mean 4 --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "seedless distributed run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 30);
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "a seedless distributed run must still go multi-worker-group (auto-derived shared seed), \
         not fall back to single-process"
    );
}

/// A 3-worker-group run reproduces the 1-worker-group run's dataset-deterministic metrics exactly.
///
/// Same seed → same instance space; the 3-worker-group run partitions it across worker groups and
/// merges in global dispatch order, so the input/output sequence-length
/// distributions in the presented report must be byte-identical to the single-worker-group
/// run. Wall-clock metrics (throughput/latency) are intentionally not compared.
#[tokio::test]
async fn test_distributed_matches_single_worker_group() {
    let args = |worker_groups: u32, url: &str| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --request-count 60 --concurrency 6 --worker-groups {worker_groups} --random-seed 42 \
             --synthetic-input-tokens-mean 256 --synthetic-input-tokens-stddev 64 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple"
        )
    };

    let h1 = AIPerfHarness::new().await;
    let baseline = h1.run(&args(1, &h1.mock.url));
    assert!(
        baseline.success(),
        "1-worker-group run failed: {}",
        baseline.stderr
    );

    let h3 = AIPerfHarness::new().await;
    let distributed = h3.run(&args(3, &h3.mock.url));
    assert!(
        distributed.success(),
        "3-worker-group run failed: {}",
        distributed.stderr
    );

    // The heartbeat distinguishes controller execution from the single-process run.
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "3-worker-group run must go through the controller (distributed-heartbeat.json sidecar)"
    );
    assert!(
        baseline
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "1-worker-group baseline must be single-process (no distributed sidecar)"
    );

    let base_json = baseline.artifacts.json();
    let worker_group_json = distributed.artifacts.json();

    assert_eq!(
        baseline.artifacts.request_count() as u32,
        distributed.artifacts.request_count() as u32,
        "1-worker-group and 3-worker-group must dispatch the same request count"
    );

    for metric in DETERMINISTIC_METRICS {
        let base = &base_json[metric];
        let worker_group = &worker_group_json[metric];
        assert!(
            !base.is_null(),
            "baseline report missing dataset-deterministic metric {metric}"
        );
        assert!(
            json_equal_up_to_float_rounding(base, worker_group),
            "distributed {metric} diverged from the single-worker-group run: \
             1-worker-group={base}  3-worker-group={worker_group}"
        );
    }
}

/// Omitting `--worker-groups` entirely is the identical single-process path as passing
/// `--worker-groups 1` explicitly: the flag's absence is not a distinct third topology.
#[tokio::test]
async fn test_distributed_omitted_flag_matches_explicit_worker_groups_one() {
    let args = |worker_groups_flag: &str, url: &str| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --request-count 12 --concurrency 3 --random-seed 42 \
             --synthetic-input-tokens-mean 128 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple{worker_groups_flag}"
        )
    };

    let h_omitted = AIPerfHarness::new().await;
    let omitted = h_omitted.run(&args("", &h_omitted.mock.url));
    assert!(
        omitted.success(),
        "omitted-flag run failed: {}",
        omitted.stderr
    );

    let h_explicit = AIPerfHarness::new().await;
    let explicit = h_explicit.run(&args(" --worker-groups 1", &h_explicit.mock.url));
    assert!(
        explicit.success(),
        "explicit --worker-groups 1 run failed: {}",
        explicit.stderr
    );

    assert!(
        omitted
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "omitting --worker-groups must stay single-process (no distributed sidecar)"
    );
    assert!(
        explicit
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "--worker-groups 1 must stay single-process, matching the omitted-flag path"
    );

    assert_eq!(
        omitted.artifacts.request_count() as u32,
        explicit.artifacts.request_count() as u32,
        "omitted and explicit --worker-groups 1 must dispatch the same request count"
    );

    let omitted_json = omitted.artifacts.json();
    let explicit_json = explicit.artifacts.json();
    for metric in DETERMINISTIC_METRICS {
        assert!(
            json_equal_up_to_float_rounding(&omitted_json[metric], &explicit_json[metric]),
            "omitted --worker-groups diverged from explicit --worker-groups 1 for {metric}"
        );
    }
}

/// A run-total of six workers tiles to two per group across three worker groups:
/// the full two-dimensional partition still
/// reproduces the single-worker, single-worker-group baseline's dataset-deterministic
/// metrics exactly.
#[tokio::test]
async fn test_distributed_two_dimensional_fan_out_matches_single_worker_single_worker_group() {
    fn config(url: &str, workers: u32, worker_groups: u32) -> String {
        format!(
            "schemaVersion: \"2.0\"\n\
             \n\
             benchmark:\n\
            \x20 model: {DEFAULT_MODEL}\n\
            \x20 endpoint:\n\
            \x20   url: {url}/v1/chat/completions\n\
            \x20   type: chat\n\
            \x20 dataset:\n\
            \x20   type: synthetic\n\
            \x20   entries: 24\n\
            \x20   random_seed: 42\n\
            \x20   prompts:\n\
            \x20     isl: 128\n\
            \x20     osl: 8\n\
            \x20 phases:\n\
            \x20   type: concurrency\n\
            \x20   requests: 24\n\
            \x20   concurrency: 6\n\
             \n\
             runtime:\n\
            \x20 workers: {workers}\n\
            \x20 worker_groups: {worker_groups}\n"
        )
    }

    fn run_config(h: &AIPerfHarness, workers: u32, worker_groups: u32) -> RunResult {
        let tmp = tempfile::TempDir::new().unwrap();
        let cfg = tmp.path().join("fan_out.yaml");
        std::fs::write(&cfg, config(&h.mock.url, workers, worker_groups)).unwrap();
        h.run(&format!("--config {} --ui simple", cfg.display()))
    }

    let h_base = AIPerfHarness::new().await;
    let baseline = run_config(&h_base, 1, 1);
    assert!(
        baseline.success(),
        "1-worker x 1-worker-group baseline failed: {}",
        baseline.stderr
    );

    let h_grid = AIPerfHarness::new().await;
    let grid = run_config(&h_grid, 6, 3);
    assert!(
        grid.success(),
        "2-worker x 3-worker-group run failed: {}",
        grid.stderr
    );

    assert!(
        grid.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "the worker_groups > 1 fan-out run must go through the controller"
    );
    assert_eq!(
        baseline.artifacts.request_count() as u32,
        grid.artifacts.request_count() as u32,
        "1x1 baseline and the 2-worker x 3-worker-group fan-out must dispatch the same request count"
    );

    let base_json = baseline.artifacts.json();
    let grid_json = grid.artifacts.json();
    for metric in DETERMINISTIC_METRICS {
        assert!(
            json_equal_up_to_float_rounding(&base_json[metric], &grid_json[metric]),
            "2-worker x 3-worker-group fan-out diverged from the 1x1 baseline for {metric}"
        );
    }
}

/// The sorted multiset of each profiling record's dataset-deterministic
/// `(input_sequence_length, output_sequence_length)` projection, read from
/// `profile_export.jsonl`. Wall-clock fields (timing) differ run to run, but this
/// projection depends only on the seeded dataset + the deterministic mock, so it is a
/// stable per-record key for a row-SET comparison across topologies.
fn record_isl_osl_multiset(r: &RunResult) -> Vec<(i64, i64)> {
    let metric = |record: &serde_json::Value, tag: &str| -> i64 {
        record["metrics"][tag]["value"].as_f64().unwrap_or(f64::NAN) as i64
    };
    let mut rows: Vec<(i64, i64)> = r
        .artifacts
        .jsonl()
        .iter()
        .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
        .map(|record| {
            (
                metric(record, "input_sequence_length"),
                metric(record, "output_sequence_length"),
            )
        })
        .collect();
    rows.sort_unstable();
    rows
}

/// A `--worker-groups N` run emits merged per-record files matching the single-worker-group row set.
///
/// Each worker group runs its ordinary execute path with a controller-local `temp_root/worker-group-{id}`
/// dir as its artifact_dir, so it writes its own `profile_export.jsonl` / `_raw.jsonl`
/// there (streaming lane under the default exact-fold path); the controller concatenates
/// them into the real artifact dir at finalize. Completion order is accepted, so the row
/// SET — not byte order — is compared, exactly as the in-process sharded concat is
/// (`shard_artifacts::per_shard_concat_matches_batch_over_union`).
#[tokio::test]
async fn test_distributed_emits_per_record_artifacts_matching_single_worker_group() {
    let args = |worker_groups: u32, url: &str| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --request-count 60 --concurrency 6 --worker-groups {worker_groups} --random-seed 42 \
             --synthetic-input-tokens-mean 256 --synthetic-input-tokens-stddev 64 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --export-level raw --ui simple"
        )
    };

    let h1 = AIPerfHarness::new().await;
    let baseline = h1.run(&args(1, &h1.mock.url));
    assert!(
        baseline.success(),
        "1-worker-group run failed: {}",
        baseline.stderr
    );

    let h3 = AIPerfHarness::new().await;
    let distributed = h3.run(&args(3, &h3.mock.url));
    assert!(
        distributed.success(),
        "3-worker-group run failed: {}",
        distributed.stderr
    );

    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "3-worker-group run must go through the controller (distributed-heartbeat.json sidecar)"
    );
    assert!(
        baseline
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "1-worker-group baseline must be single-process (no distributed sidecar)"
    );

    assert!(
        distributed
            .artifacts
            .find_file("**/profile_export.jsonl")
            .is_some(),
        "3-worker-group run must emit the merged profile_export.jsonl"
    );
    assert!(
        distributed
            .artifacts
            .find_file("**/profile_export_raw.jsonl")
            .is_some(),
        "3-worker-group run must emit the merged profile_export_raw.jsonl"
    );

    let base_records = record_isl_osl_multiset(&baseline);
    let worker_group_records = record_isl_osl_multiset(&distributed);
    assert!(
        !base_records.is_empty(),
        "1-worker-group baseline must emit per-record rows"
    );
    assert_eq!(
        base_records.len(),
        worker_group_records.len(),
        "1-worker-group and 3-worker-group must emit the same number of per-record rows"
    );
    assert_eq!(
        base_records, worker_group_records,
        "3-worker-group merged per-record row SET must equal the single-worker-group run's for the same seed"
    );

    assert_eq!(
        baseline.artifacts.raw_records().len(),
        distributed.artifacts.raw_records().len(),
        "1-worker-group and 3-worker-group must emit the same number of raw per-record rows"
    );

    // Every worker group generates the same full-dataset inputs document from the shared seed.
    let base_inputs = baseline.artifacts.inputs();
    let worker_group_inputs = distributed.artifacts.inputs();
    assert!(
        !base_inputs.is_null(),
        "1-worker-group baseline must emit inputs.json"
    );
    assert!(
        !worker_group_inputs.is_null(),
        "3-worker-group run must emit inputs.json"
    );
    assert_eq!(
        base_inputs, worker_group_inputs,
        "3-worker-group inputs.json must equal the single-worker-group run's (identical full-dataset doc)"
    );
}

/// A distributed `inputs_json` run re-interleaves nonlexical session IDs into
/// source order and retains each hand-authored raw request body byte-for-byte.
///
/// `format: inputs_json` deliberately omits the `inputs.json` sidecar under the
/// zero-copy resident-dataset contract, so the property is
/// pinned on the raw record stream: per-run `conversation_id -> verbatim body`
/// bindings (with the resident source order asserted through each record's
/// dispatch ordinal), then byte parity of the two binding sets across the
/// single-worker-group and three-worker-group runs.
#[tokio::test]
async fn test_distributed_inputs_preserve_resident_source_order_and_raw_bodies() {
    if cfg!(target_os = "macos") {
        return;
    }

    let files = tempfile::TempDir::new().unwrap();
    let dataset = write_resident_inputs_dataset(files.path());

    let baseline_harness = AIPerfHarness::new().await;
    let baseline = run_resident_inputs(&baseline_harness, &dataset, 1);
    assert!(
        baseline.success(),
        "single-worker-group inputs_json run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        baseline.exit_code,
        baseline.stdout,
        baseline.stderr
    );

    let distributed_harness = AIPerfHarness::new().await;
    let distributed = run_resident_inputs(&distributed_harness, &dataset, 3);
    assert!(
        distributed.success(),
        "three-worker-group inputs_json run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        distributed.exit_code,
        distributed.stdout,
        distributed.stderr
    );
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "three-worker-group run must use the distributed controller"
    );

    let baseline_bindings = resident_raw_bindings(&baseline);
    let distributed_bindings = resident_raw_bindings(&distributed);
    assert_eq!(
        baseline_bindings, distributed_bindings,
        "three-worker-group raw request bodies must exactly match the single-worker-group run's"
    );
}

/// A `--worker-groups N` metrics-only run with exact folding (each worker group
/// folds its records into its own EXACT store and ships that folded store to the
/// controller, which appends them) reproduces retained-record distributed execution
/// (`AIPERF_RUNTIME_EXACT_FOLD=0`, worker groups ship raw record `Vec`s merged in
/// global dispatch order) for the dataset-deterministic metrics.
///
/// Both runs go through the controller (multi-worker-group), differing ONLY in whether the
/// worker groups shipped a folded store or a record `Vec`. The compared metrics are the
/// INTEGER input/output sequence lengths, whose summary stats (avg/percentiles/min/max/
/// std) are all order-independent (integer sums are exact regardless of summation
/// order; std is computed over sorted values), so the concatenated store-merge is
/// byte-identical to the global-order record-merge for them — while float metrics
/// (throughput/latency, intentionally not compared) may drift a few ULPs.
#[tokio::test]
async fn test_distributed_exact_fold_matches_retain() {
    let args = |url: &str| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --request-count 60 --concurrency 6 --worker-groups 3 --random-seed 42 \
             --synthetic-input-tokens-mean 256 --synthetic-input-tokens-stddev 64 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple"
        )
    };

    let h_fold = AIPerfHarness::new().await;
    let folded = h_fold.run(&args(&h_fold.mock.url));
    assert!(
        folded.success(),
        "exact-fold distributed run failed: {}",
        folded.stderr
    );

    let h_retain = AIPerfHarness::new().await;
    let retained = h_retain.run_env(
        &args(&h_retain.mock.url),
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
    );
    assert!(
        retained.success(),
        "retain distributed run failed: {}",
        retained.stderr
    );

    for (label, run) in [("exact-fold", &folded), ("retain", &retained)] {
        assert!(
            run.artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_some(),
            "{label} 3-worker-group run must go through the controller (distributed-heartbeat.json sidecar)"
        );
    }

    assert_eq!(
        folded.artifacts.request_count() as u32,
        retained.artifacts.request_count() as u32,
        "exact-fold and retain distributed runs must dispatch the same request count"
    );

    let fold_json = folded.artifacts.json();
    let retain_json = retained.artifacts.json();
    for metric in DETERMINISTIC_METRICS {
        let fold = &fold_json[metric];
        let retain = &retain_json[metric];
        assert!(
            !retain.is_null(),
            "retain report missing dataset-deterministic metric {metric}"
        );
        assert!(
            json_equal_up_to_float_rounding(fold, retain),
            "distributed exact-fold {metric} diverged from the retain path: \
             fold={fold}  retain={retain}"
        );
    }
}

/// A `--worker-groups N` run with sketch metric
/// storage (`AIPERF_METRICS_SKETCH=1`) reproduces the single-worker-group sketch run's EXACT
/// aggregates. Each worker group folds its records into a per-`(phase, tag)` t-digest store
/// that retains no rows and ships that folded store (`WorkerGroupMessage::StorePartition`,
/// the same wire form exact-fold uses); the controller merges the sketches in pinned
/// worker-group order (`merge_store_partitions` sorts by worker-group id). Counts,
/// sums, and extrema stay exact across the merge (exact Welford aggregates + anchored
/// min/max), so `request_count` and the INTEGER ISL/OSL `avg`/`min`/`max` match the
/// single-worker-group run exactly. Percentiles are t-digest-approximate (a merged digest
/// differs slightly from a single-ingestion digest) and are intentionally NOT compared
/// for equality; the contract covers exact aggregates.
///
#[tokio::test]
async fn test_distributed_sketch_matches_single_worker_group() {
    let args = |worker_groups: u32, url: &str| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --request-count 60 --concurrency 6 --worker-groups {worker_groups} --random-seed 42 \
             --synthetic-input-tokens-mean 256 --synthetic-input-tokens-stddev 64 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple"
        )
    };
    let sketch_env = [("AIPERF_METRICS_SKETCH", "1")];

    let h1 = AIPerfHarness::new().await;
    let baseline = h1.run_env(&args(1, &h1.mock.url), &sketch_env);
    assert!(
        baseline.success(),
        "1-worker-group sketch run failed: {}",
        baseline.stderr
    );

    let h3 = AIPerfHarness::new().await;
    let distributed = h3.run_env(&args(3, &h3.mock.url), &sketch_env);
    assert!(
        distributed.success(),
        "3-worker-group sketch run failed: {}",
        distributed.stderr
    );

    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "3-worker-group sketch run must go through the controller (distributed-heartbeat.json sidecar)"
    );
    assert!(
        baseline
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "1-worker-group baseline must be single-process (no distributed sidecar)"
    );

    // The store carries the record total even though a sketch store retains no rows.
    assert_eq!(
        baseline.artifacts.request_count() as u32,
        distributed.artifacts.request_count() as u32,
        "request_count must be exact across the distributed sketch merge"
    );

    // Exact aggregates: the INTEGER ISL/OSL avg/min/max are order-independent, so a
    // merged sketch reproduces the single-worker-group sketch exactly (percentiles are not).
    let base = baseline.artifacts.json();
    let worker_group = distributed.artifacts.json();
    // The controller windows the merged store on the profiling lifecycle; the
    // window bounds the rate duration and must not empty a sketch summary.
    for (label, summary) in [("1-worker-group", &base), ("3-worker-group", &worker_group)] {
        let throughput = summary["request_throughput"]["avg"].as_f64();
        assert!(
            throughput.is_some_and(|value| value.is_finite() && value > 0.0),
            "{label} sketch summary lost its lifecycle-windowed throughput: {summary:#}"
        );
    }
    for metric in DETERMINISTIC_METRICS {
        for field in ["avg", "min", "max"] {
            let b = &base[metric][field];
            let c = &worker_group[metric][field];
            assert!(
                !b.is_null(),
                "1-worker-group sketch report missing {metric}.{field}"
            );
            assert_eq!(
                b, c,
                "distributed sketch {metric}.{field} diverged from the single-worker-group sketch: \
                 base={b}  worker_group={c}"
            );
        }
    }
}

/// `AIPERF_DISTRIBUTED_BARRIER_FREE=1` makes the
/// controller skip only the explicit all-registrations wait; START still waits for
/// every worker group's replay preflight report, so the O(N) fan-in survives. Start timing does
/// not affect the selected dataset-deterministic metrics. This fixture compares
/// complete JSON objects of those metrics in exact mode, not whole reports or
/// sketch-mode barrier equivalence.
#[tokio::test]
async fn test_distributed_barrier_free_matches_synchronized() {
    let args = |url: &str| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --request-count 48 --concurrency 6 --worker-groups 4 --random-seed 42 \
             --synthetic-input-tokens-mean 256 --synthetic-input-tokens-stddev 64 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple"
        )
    };
    // Use the sorted-array reducer for the selected metric objects. Disabling
    // env-enabled sketch mode suffices for this fixture's unauthored metrics
    // policy; it does not override an explicitly sketch-enabled plan. Sketch
    // Welford variance is completion-order-sensitive even for token counts.
    let exact = ("AIPERF_METRICS_SKETCH", "0");

    let h_sync = AIPerfHarness::new().await;
    let sync = h_sync.run_env(&args(&h_sync.mock.url), &[exact]);
    assert!(
        sync.success(),
        "synchronized-start run failed: {}",
        sync.stderr
    );

    let h_bf = AIPerfHarness::new().await;
    let bf = h_bf.run_env(
        &args(&h_bf.mock.url),
        &[exact, ("AIPERF_DISTRIBUTED_BARRIER_FREE", "1")],
    );
    assert!(bf.success(), "barrier-free run failed: {}", bf.stderr);

    for (label, run) in [("synchronized", &sync), ("barrier-free", &bf)] {
        assert!(
            run.artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_some(),
            "{label} run must go through the controller (distributed-heartbeat.json sidecar)"
        );
    }
    assert_eq!(
        sync.artifacts.request_count() as u32,
        bf.artifacts.request_count() as u32,
        "barrier-free must dispatch the same request count as synchronized start"
    );
    let sync_json = sync.artifacts.json();
    let bf_json = bf.artifacts.json();
    for metric in DETERMINISTIC_METRICS {
        let a = &sync_json[metric];
        let b = &bf_json[metric];
        assert!(!a.is_null(), "synchronized report missing metric {metric}");
        assert!(
            json_equal_up_to_float_rounding(a, b),
            "barrier-free {metric} diverged from synchronized start: \
             sync={a}  barrier-free={b}"
        );
    }
}

/// The run hub always binds the distributed phaser: the controller advances
/// generation 1 = `Started` and worker groups subscribe with `PhaserClient` and
/// await it, so there is no separate START mode to compare against. The
/// independent reference is the single-process `--worker-groups 1` run (no
/// controller, no phaser): the 4-group phaser-START run must dispatch exactly
/// the requested count and reproduce its dataset-deterministic metric values.
#[tokio::test]
async fn test_distributed_phaser_start_matches_single_process_reference() {
    let args = |url: &str, worker_groups: u32| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --dispatch independent --request-count 40 --concurrency 6 --worker-groups {worker_groups} --random-seed 42 \
             --synthetic-input-tokens-mean 220 --synthetic-input-tokens-stddev 40 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple"
        )
    };

    let h_ref = AIPerfHarness::new().await;
    let exact = ("AIPERF_METRICS_SKETCH", "0");
    let reference = h_ref.run_env(&args(&h_ref.mock.url, 1), &[exact]);
    assert!(
        reference.success(),
        "single-process reference run failed: {}",
        reference.stderr
    );
    assert!(
        reference
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "the reference must be single-process (no distributed sidecar)"
    );

    let h_phaser = AIPerfHarness::new().await;
    let phaser = h_phaser.run_env(&args(&h_phaser.mock.url, 4), &[exact]);
    assert!(
        phaser.success(),
        "phaser-START run failed: {}",
        phaser.stderr
    );
    assert!(
        phaser
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "run must go through the controller (distributed-heartbeat.json sidecar)"
    );
    assert_eq!(phaser.artifacts.request_count() as u32, 40);
    assert_eq!(
        reference.artifacts.request_count() as u32,
        phaser.artifacts.request_count() as u32,
        "phaser-START must dispatch the same request count as the single-process reference"
    );
    let reference_json = reference.artifacts.json();
    let phaser_json = phaser.artifacts.json();
    for metric in DETERMINISTIC_METRICS {
        let expected = &reference_json[metric];
        let actual = &phaser_json[metric];
        assert!(
            !expected.is_null(),
            "reference report missing metric {metric}"
        );
        assert!(
            json_equal_up_to_float_rounding(expected, actual),
            "phaser-START {metric} diverged from the single-process reference: \
             reference={expected}  phaser={actual}"
        );
    }
}

/// With
/// `AIPERF_DISTRIBUTED_DATASET_FANOUT=1` the controller generates the dataset's request-ids once
/// and broadcasts them (advancing the phaser `ShardsAvailable` per chunk); each worker group
/// subscribes over velo, builds its owned index (round-robin owned-filter → O(1/N) RAM),
/// and runs the dispatch state machine over its owned slice (exactly-once, counted
/// `DistributionMiss`). The fan-out is additive verification — it does not change the
/// benchmark, so an enabled run reproduces the disabled run's deterministic metrics.
#[tokio::test]
async fn test_distributed_dataset_fanout_matches_baseline() {
    let args = |url: &str| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --dispatch independent --request-count 48 --concurrency 6 --worker-groups 4 --random-seed 42 \
             --synthetic-input-tokens-mean 220 --synthetic-input-tokens-stddev 40 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple"
        )
    };
    let sketch = ("AIPERF_METRICS_SKETCH", "1");

    let h_off = AIPerfHarness::new().await;
    let off = h_off.run_env(&args(&h_off.mock.url), &[sketch]);
    assert!(off.success(), "baseline run failed: {}", off.stderr);

    // Fan-out ON (the always-on phaser provides the availability interlock). The worker group fails closed on any
    // distribution miss, so success == every owned shard delivered completely.
    let h_on = AIPerfHarness::new().await;
    let on = h_on.run_env(
        &args(&h_on.mock.url),
        &[sketch, ("AIPERF_DISTRIBUTED_DATASET_FANOUT", "1")],
    );
    assert!(on.success(), "dataset fan-out run failed: {}", on.stderr);

    assert_eq!(
        off.artifacts.request_count() as u32,
        on.artifacts.request_count() as u32,
        "dataset fan-out must not change the dispatched request count"
    );
    let off_json = off.artifacts.json();
    let on_json = on.artifacts.json();
    for metric in DETERMINISTIC_METRICS {
        let a = &off_json[metric];
        let b = &on_json[metric];
        assert!(!a.is_null(), "baseline report missing metric {metric}");
        assert!(
            json_equal_up_to_float_rounding(a, b),
            "dataset-fanout {metric} diverged from baseline: off={a}  on={b}"
        );
    }
}

/// A loopback port for the content server, probed free then released for the
/// run's primary worker group to bind (same pattern as the e2e_mock harness).
fn content_server_port() -> u16 {
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .expect("bind ephemeral port")
        .local_addr()
        .expect("local addr")
        .port()
}

/// Open one tagged HTTP/1 transfer against the primary and leave its body
/// unread until the distributed profile exits. The profile liveness check and
/// read cap make setup bounded; `RunningProfile` still owns process cleanup.
fn open_distributed_stalled_content_request(
    content_port: u16,
    profile: &mut RunningProfile,
) -> std::net::TcpStream {
    use std::io::{Read, Write};

    let deadline =
        std::time::Instant::now() + common::scaled_deadline(std::time::Duration::from_secs(30));
    loop {
        if let Ok(Some(status)) = profile.try_wait() {
            panic!("distributed profile exited before content-server bind: {status}");
        }
        if std::net::TcpListener::bind(("127.0.0.1", content_port)).is_err() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "distributed content server never bound port {content_port}"
        );
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    let stream = std::net::TcpStream::connect(("127.0.0.1", content_port))
        .expect("connect to distributed content server");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    (&stream)
        .write_all(
            b"GET /content/stalled.bin?rid=stall-distributed&mi=0&td=0 HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
        )
        .unwrap();
    let mut head = Vec::new();
    let mut chunk = [0_u8; 4096];
    while !head.windows(4).any(|window| window == b"\r\n\r\n") {
        let read = (&stream).read(&mut chunk).unwrap();
        assert!(read > 0, "content server closed before its headers");
        head.extend_from_slice(&chunk[..read]);
        assert!(head.len() <= 64 * 1024, "response headers grew unbounded");
    }
    assert!(
        head.starts_with(b"HTTP/1.1 200 OK"),
        "stalled distributed file must be served: {}",
        String::from_utf8_lossy(&head)
    );
    stream
}

/// Distributed synthetic-media publication: every worker group
/// composes the identical corpus and mints the identical content-server URLs,
/// the primary group alone persists and serves the bytes, and the reserved
/// publication gate holds first dispatch until every group is ready and the
/// primary listens — so a multi-group run is URL-uniform with zero failed
/// fetches and publishes exactly the single-group corpus byte-for-byte.
#[tokio::test]
#[cfg_attr(
    target_os = "macos",
    ignore = "existing macOS distributed e2e exclusion; platform proof pending"
)]
async fn test_distributed_content_server_uniform_url_publication() {
    let config_for = |url: &str,
                      artifact_dir: &std::path::Path,
                      worker_groups: u32,
                      workers: u32,
                      seed: Option<u64>| {
        let content_dir = artifact_dir.join("published");
        std::fs::create_dir(&content_dir).expect("create content directory");
        let config = artifact_dir.join("bench-content-server.yaml");
        let content_port = content_server_port();
        let seed_line = seed.map_or(String::new(), |seed| format!("randomSeed: {seed}\n"));
        std::fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\n\
                 {seed_line}\
                 benchmark:\n\
                \x20 model: {DEFAULT_MODEL}\n\
                \x20 endpoint:\n\
                \x20   url: {url}/v1/chat/completions\n\
                \x20   type: chat\n\
                \x20   streaming: true\n\
                \x20 dataset:\n\
                \x20   type: synthetic\n\
                \x20   entries: 4\n\
                \x20   prompts: {{isl: 128, osl: 8}}\n\
                \x20   images: {{batchSize: 1, width: 64, height: 64, format: png}}\n\
                \x20 gpu_telemetry: {{enabled: false}}\n\
                \x20 server_metrics: {{enabled: false}}\n\
                \x20 contentServer:\n\
                \x20   host: 127.0.0.1\n\
                \x20   port: {}\n\
                \x20   contentDir: {}\n\
                \x20 profiling:\n\
                \x20   type: concurrency\n\
                \x20   requests: 4\n\
                \x20   concurrency: 2\n\
                 runtime:\n\
                \x20 workers: {workers}\n\
                \x20 worker_groups: {worker_groups}\n",
                content_port,
                content_dir.display(),
            ),
        )
        .expect("write config");
        (config, content_port)
    };

    let mut published_by_arm: Vec<BTreeMap<String, Vec<u8>>> = Vec::new();
    // Arms: single-group baseline; two-group (drain/readiness gates on the
    // single-thread arm); unseeded two-group (shared derived seed); and
    // two-group with two workers per group (the sharded arm, which must
    // report the same group drain before shipping). The retained-record arms
    // pin exact-fold off explicitly (raw export streams records and is NOT a
    // disqualifier); the exact-fold arms pin it on — so the merged counters
    // prove out across BOTH terminal partition kinds.
    for (worker_groups, seed, workers, export_raw, with_stalled_fetch) in [
        (1u32, Some(7u64), 1u32, true, false),
        (2, Some(7), 2, true, true),
        (2, None, 2, true, false),
        (2, Some(7), 4, true, false),
        (1, Some(7), 1, false, false),
        (2, Some(7), 2, false, true),
    ] {
        // Every assertion names its arm and stage so a failure identifies the
        // exact step that regressed; artifact-stage failures add the exit
        // status and the artifact tree the run actually left behind.
        let arm = format!(
            "arm worker_groups={worker_groups} seed={seed:?} workers={workers} export_raw={export_raw} stalled={with_stalled_fetch}"
        );
        let harness = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
            fetch_content_urls: true,
            no_tokenizer: true,
            ..Default::default()
        })
        .await;
        let (config, content_port) = config_for(
            &harness.mock.url,
            harness.artifact_path(),
            worker_groups,
            workers,
            seed,
        );
        const STALLED_BYTES: usize = 16 * 1024 * 1024;
        if with_stalled_fetch {
            std::fs::write(
                harness.artifact_path().join("published/stalled.bin"),
                vec![0x5a; STALLED_BYTES],
            )
            .expect("write distributed stalled content");
        }
        // Raw export streams records and does NOT disqualify exact-fold, so
        // each arm pins its retention decision explicitly via the env switch.
        let retention_env: &[(&str, &str)] = if export_raw {
            &[("AIPERF_RUNTIME_EXACT_FOLD", "0")]
        } else {
            &[("AIPERF_RUNTIME_EXACT_FOLD", "1")]
        };
        let export_args = if export_raw { "--export-level raw" } else { "" };
        let mut request_worker_groups = BTreeMap::<String, u32>::new();
        let mut stalled = None;
        let result = if worker_groups > 1 {
            struct ReleaseTerminalGate(std::path::PathBuf);
            impl Drop for ReleaseTerminalGate {
                fn drop(&mut self) {
                    let _ = std::fs::write(self.0.join("release"), b"release");
                }
            }

            assert_eq!(
                worker_groups, 2,
                "{arm}: participation fixture expects two groups"
            );
            let gate = tempfile::tempdir().expect("create terminal gate");
            let scratch = harness.artifact_path().join("worker-scratch");
            std::fs::create_dir(&scratch).expect("create owned worker scratch");
            let scratch = std::fs::canonicalize(scratch).expect("resolve owned worker scratch");
            let mut env = retention_env.to_vec();
            env.extend([
                ("AIPERF_E2E_FAULTS", "1"),
                (
                    "AIPERF_E2E_WORKER_TERMINAL_GATE",
                    gate.path().to_str().expect("terminal gate path is UTF-8"),
                ),
                (
                    "TMPDIR",
                    scratch.to_str().expect("worker scratch path is UTF-8"),
                ),
            ]);
            let mut args = vec![
                "profile".to_owned(),
                "--config".to_owned(),
                config.display().to_string(),
                "--ui".to_owned(),
                "simple".to_owned(),
                "--log-level".to_owned(),
                "debug".to_owned(),
                "--artifact-dir".to_owned(),
                harness.artifact_path().display().to_string(),
                "--tokenizer".to_owned(),
                default_tokenizer(),
            ];
            if export_raw {
                args.extend(["--export-level".to_owned(), "raw".to_owned()]);
            }
            let startup_deadline =
                std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(180));
            let mut profile = common::spawn_child_with_binary(
                std::path::Path::new(&exec_binary()),
                args,
                &env,
                &["AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME"],
                180,
                harness.artifact_path(),
                None,
            );
            // Declared after the child so unwind releases workers before reaping it.
            let release = ReleaseTerminalGate(gate.path().to_path_buf());
            if with_stalled_fetch {
                stalled = Some(open_distributed_stalled_content_request(
                    content_port,
                    &mut profile,
                ));
            }
            let participation = async {
                let ready = [gate.path().join("ready-0"), gate.path().join("ready-1")];
                let mut hold_deadline = None;
                let deadline = loop {
                    let observed = ready.each_ref().map(|path| path.is_file());
                    let now = std::time::Instant::now();
                    if observed.iter().any(|ready| *ready) && hold_deadline.is_none() {
                        // The production gate's 60s hold does not scale with CI startup.
                        hold_deadline = Some(now + std::time::Duration::from_secs(45));
                    }
                    let deadline =
                        hold_deadline.map_or(startup_deadline, |hold| hold.min(startup_deadline));
                    if now >= deadline {
                        return Err("terminal readiness exceeded startup/hold budget".to_owned());
                    }
                    if profile
                        .try_wait()
                        .map_err(|error| format!("check native profile liveness: {error}"))?
                        .is_some()
                    {
                        return Err("native profile exited before terminal inspection".to_owned());
                    }
                    if observed.iter().all(|ready| *ready) {
                        break deadline;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                };
                let mut worker_dirs = BTreeSet::new();
                for (group, ready) in ready.iter().enumerate() {
                    if std::time::Instant::now() >= deadline {
                        return Err(
                            "terminal hold budget expired before record inspection".to_owned()
                        );
                    }
                    let worker_dir =
                        std::fs::canonicalize(std::fs::read_to_string(ready).map_err(|error| {
                            format!("read group {group} artifact directory: {error}")
                        })?)
                        .map_err(|error| {
                            format!("resolve group {group} artifact directory: {error}")
                        })?;
                    if !worker_dir.starts_with(&scratch) || !worker_dirs.insert(worker_dir.clone())
                    {
                        return Err(format!(
                            "group {group} must name a distinct directory in owned scratch: \
                             {worker_dir:?}"
                        ));
                    }
                    let records = std::fs::read_to_string(worker_dir.join("profile_export.jsonl"))
                        .map_err(|error| {
                            format!("read group {group} records before release: {error}")
                        })?;
                    let mut completed = 0usize;
                    for line in records.lines() {
                        let record: serde_json::Value = serde_json::from_str(line)
                            .map_err(|error| format!("group {group} record JSON: {error}"))?;
                        if !record.get("error").is_none_or(serde_json::Value::is_null)
                            || record["metadata"]["was_cancelled"] != false
                            || record["metadata"]["request_end_ns"].as_i64().is_none()
                        {
                            return Err(format!(
                                "group {group} must supply a completed successful record: {line}"
                            ));
                        }
                        let rid = record["metadata"]["x_request_id"]
                            .as_str()
                            .filter(|rid| !rid.is_empty())
                            .ok_or_else(|| {
                                format!("group {group} record lacks exported request RID")
                            })?;
                        if request_worker_groups
                            .insert(rid.to_owned(), group as u32)
                            .is_some()
                        {
                            return Err(format!(
                                "request RID belongs to more than one worker record: {rid}"
                            ));
                        }
                        completed += 1;
                    }
                    if completed == 0 {
                        return Err(format!("group {group} must complete real HTTP work"));
                    }
                    eprintln!("{arm}: worker_group_id={group} completed={completed}");
                }
                if request_worker_groups.len() != 4 {
                    return Err(format!(
                        "expected four actual worker completions: {request_worker_groups:?}"
                    ));
                }
                if std::time::Instant::now() >= deadline {
                    return Err("terminal hold budget expired before release".to_owned());
                }
                Ok(())
            }
            .await;
            let released = std::fs::write(gate.path().join("release"), b"release")
                .map_err(|error| format!("release terminal gates: {error}"));
            drop(release);
            let result = profile.finish();
            if let Err(error) = participation.and(released) {
                panic!(
                    "{arm}: {error}; exit code {}; artifact tree: {}\noutput: {}",
                    result.exit_code,
                    artifact_inventory(&result.artifacts.dir),
                    result.output()
                );
            }
            result
        } else {
            harness.run_env_timeout_in_artifact_dir(
                &format!(
                    "--config {} {export_args} --ui simple --log-level debug",
                    config.display()
                ),
                retention_env,
                180,
                harness.artifact_path(),
            )
        };
        drop(stalled);
        // `aiperf profile` logs on stdout after the console handoff
        // (cli/logging/console.rs `logs_to_stdout`), so the failure report
        // reads the combined output and the exit status (a harness signal
        // kill reads as exit code -1, distinct from a natural nonzero exit).
        assert!(
            result.success(),
            "{arm}: content-server run failed (exit code {}): {}",
            result.exit_code,
            result.output()
        );
        let artifact_tree = |result: &RunResult| artifact_inventory(&result.artifacts.dir);

        // Every worker group's retention decision is logged and must match
        // the arm's explicit env pin (retain = exact_fold off, fold = on).
        // This is what proves the counter carriage across both terminal
        // partition kinds rather than one silently never shipping.
        let expected_fold = if export_raw { "false" } else { "true" };
        let marker_lines: Vec<&str> = result
            .stdout
            .lines()
            .filter(|line| line.contains("record retention path selected"))
            .collect();
        assert_eq!(
            marker_lines.len(),
            worker_groups as usize,
            "{arm}: one retention-decision line per worker group: {marker_lines:?}"
        );
        let expected_marker = format!("exact_fold={expected_fold}");
        assert!(
            marker_lines
                .iter()
                .all(|line| line.contains(&expected_marker)),
            "{arm}: every worker group must have resolved {expected_marker}: {marker_lines:?}"
        );

        // The report carries the primary's exact observed drain counters on
        // every arm — for multi-group arms this is the controller's merged
        // report, whose counter field rode the primary's terminal partition.
        // Distributions adopt the same primary's finalized observations.
        let report = result.artifacts.native_json();
        let expected_total = 4 + usize::from(with_stalled_fetch);
        assert_eq!(
            report["media_counters"],
            serde_json::json!({
                "total_fetches": expected_total,
                "completed_fetches": 4,
                "incomplete_fetches": usize::from(with_stalled_fetch),
                "unmatched": 0,
                "negative_ttmf": 0
            }),
            "{arm}: the controller preserves mixed completed/incomplete primary drain counters"
        );

        // Every dispatched request body references the published URL; nothing
        // falls back to inline data URLs in any worker group. Raw per-record
        // bodies exist only on the retained (raw-export) arms.
        if export_raw {
            let raw_path = result
                .artifacts
                .find_file("**/*profile_export_raw.jsonl")
                .unwrap_or_else(|| {
                    panic!(
                        "{arm}: raw per-record artifact missing after a successful run \
                         (exit code {}); artifact tree: {}",
                        result.exit_code,
                        artifact_tree(&result)
                    )
                });
            let raw_text = std::fs::read_to_string(&raw_path).unwrap();
            let mut url_requests = 0usize;
            for line in raw_text.lines() {
                let record: serde_json::Value =
                    serde_json::from_str(line).expect("raw record parses");
                assert!(
                    record.get("error").is_none_or(serde_json::Value::is_null),
                    "{arm}: no failed request may appear against the gated server: {line}"
                );
                let payload = record["payload"].to_string();
                assert!(
                    payload.contains("/content/images/img_"),
                    "{arm}: request body references the published URL: {payload}"
                );
                assert!(
                    !payload.contains("data:image"),
                    "{arm}: request body must not inline media under publication: {payload}"
                );
                url_requests += 1;
            }
            assert_eq!(
                url_requests, 4,
                "{arm}: every authored request published a URL"
            );
        }

        // Every fetch the mock made against the primary's server succeeded and
        // joined to its originating request.
        let records_path = result
            .artifacts
            .find_file("**/media_records.jsonl")
            .unwrap_or_else(|| {
                panic!(
                    "{arm}: media_records.jsonl missing after a successful run \
                     (exit code {}) under the 4-request URL-profiling quota; \
                     artifact tree: {}\noutput: {}",
                    result.exit_code,
                    artifact_tree(&result),
                    result.output()
                )
            });
        let records = std::fs::read_to_string(&records_path).unwrap();
        let media_rows: Vec<serde_json::Value> = records
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        crate::media_metrics::assert_media_metrics(&report, &media_rows);
        let mut fetched = 0usize;
        let mut stalled_rows = 0usize;
        let mut fetched_by_group = BTreeMap::new();
        let mut fetched_rids = BTreeSet::new();
        for line in records.lines() {
            let record: serde_json::Value = serde_json::from_str(line).expect("media record JSON");
            assert_eq!(
                record["status"], 200,
                "{arm}: no 404 against the gate: {line}"
            );
            if record["rid"] == "stall-distributed" {
                assert!(with_stalled_fetch, "{arm}: unexpected stalled row: {line}");
                assert!(!record["completed"].as_bool().unwrap(), "{line}");
                assert_eq!(record["expected_body_bytes"], STALLED_BYTES as u64);
                assert!(record["bytes"].as_u64().unwrap() < STALLED_BYTES as u64);
                assert!(
                    record["error"]
                        .as_str()
                        .is_some_and(|error| error.contains("dropped before completion")),
                    "{arm}: stalled shipped row must name its terminal failure: {line}"
                );
                stalled_rows += 1;
                continue;
            }
            assert!(
                record["completed"].as_bool().unwrap(),
                "{arm}: mock-completed fetch must be marked complete: {line}"
            );
            let rid = record["rid"]
                .as_str()
                .filter(|rid| !rid.is_empty())
                .expect("media fetch carries originating request RID");
            if worker_groups > 1 {
                let group = *request_worker_groups.get(rid).unwrap_or_else(|| {
                    panic!("{arm}: media RID has no actual worker completion: {rid}")
                });
                assert!(
                    fetched_rids.insert(rid.to_owned()),
                    "{arm}: each completed request must have exactly one media fetch: {rid}"
                );
                *fetched_by_group.entry(group).or_insert(0usize) += 1;
            }
            fetched += 1;
        }
        assert_eq!(
            fetched, 4,
            "{arm}: every request's fetch joined at status 200 through the primary's server"
        );
        assert_eq!(
            stalled_rows,
            usize::from(with_stalled_fetch),
            "{arm}: shipped JSONL retains exactly the authored incomplete transfer"
        );
        if worker_groups > 1 {
            assert_eq!(
                fetched_by_group.keys().copied().collect::<Vec<_>>(),
                vec![0, 1],
                "{arm}: both actual worker groups must supply successful media fetches"
            );
            assert_eq!(
                fetched_rids.len(),
                request_worker_groups.len(),
                "{arm}: every actual worker completion must join one media fetch"
            );
        }

        // The published corpus: names and bytes per arm.
        let mut files = BTreeMap::new();
        for entry in std::fs::read_dir(harness.artifact_path().join("published/images"))
            .unwrap_or_else(|error| panic!("{arm}: published images directory: {error}"))
        {
            let entry = entry.unwrap();
            files.insert(
                entry.file_name().to_string_lossy().into_owned(),
                std::fs::read(entry.path()).unwrap(),
            );
        }
        // Publication materializes the whole composed corpus before dispatch:
        // the authored 4-entry corpus publishes exactly 4 images, independent
        // of the 4-request profiling quota that fetches from them.
        assert_eq!(
            files.len(),
            4,
            "{arm}: one published image per corpus entry"
        );
        published_by_arm.push(files);
    }

    assert_eq!(
        published_by_arm[0], published_by_arm[1],
        "the two-group run publishes exactly the single-group corpus"
    );
    assert_eq!(
        published_by_arm[0], published_by_arm[3],
        "the sharded (workers=4 total) two-group run publishes exactly the same corpus"
    );
    assert_eq!(
        published_by_arm[0], published_by_arm[4],
        "the single-group exact-fold run publishes exactly the same corpus"
    );
    assert_eq!(
        published_by_arm[0], published_by_arm[5],
        "the two-group exact-fold run publishes exactly the same corpus"
    );
}

/// A primary group that cannot bind the content-server listener never reports
/// publication Ready; the controller's failure funnel must cancel the
/// nonprimary group parked on the publication gate so the run fails ON ITS
/// OWN, promptly and with a real exit code. The harness's SIGINT/SIGKILL
/// timeout escalation also yields a nonzero status, so a bare `!success()`
/// would accept a parked run killed by the harness — this test polls the
/// spawned child itself and requires a natural exit well inside the harness
/// deadline, the listener diagnostic, and the funnel's cancel marker.
#[tokio::test]
#[cfg_attr(
    target_os = "macos",
    ignore = "existing macOS distributed e2e exclusion; platform proof pending"
)]
async fn test_distributed_content_server_primary_listen_failure_aborts_bounded() {
    // Author two total workers for two groups below so topology admission
    // succeeds normally: this test must reach the real listener bind, never
    // bypass admission or mistake a worker-budget refusal for a bind failure.
    // Occupy the content-server port so the primary's bind fails.
    let blocker = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("hold the content port");
    let port = blocker.local_addr().expect("local addr").port();

    let harness = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
        fetch_content_urls: true,
        no_tokenizer: true,
        ..Default::default()
    })
    .await;
    let content_dir = harness.artifact_path().join("published");
    std::fs::create_dir(&content_dir).expect("create content directory");
    let config = harness
        .artifact_path()
        .join("bench-content-server-blocked.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             randomSeed: 7\n\
             benchmark:\n\
            \x20 model: {DEFAULT_MODEL}\n\
            \x20 endpoint:\n\
            \x20   url: {}/v1/chat/completions\n\
            \x20   type: chat\n\
            \x20   streaming: true\n\
            \x20 dataset:\n\
            \x20   type: synthetic\n\
            \x20   prompts: {{isl: 128, osl: 8}}\n\
            \x20   images: {{batchSize: 1, width: 64, height: 64, format: png}}\n\
            \x20 gpu_telemetry: {{enabled: false}}\n\
            \x20 server_metrics: {{enabled: false}}\n\
            \x20 contentServer:\n\
            \x20   host: 127.0.0.1\n\
            \x20   port: {port}\n\
            \x20   contentDir: {}\n\
            \x20 profiling:\n\
            \x20   type: concurrency\n\
            \x20   requests: 4\n\
            \x20   concurrency: 2\n\
             runtime:\n\
            \x20 workers: 2\n\
            \x20 worker_groups: 2\n",
            harness.mock.url,
            content_dir.display(),
        ),
    )
    .expect("write config");
    // The builtin tokenizer keeps the run independent of a warm Hub cache:
    // without it, preparation resolves `DEFAULT_MODEL` and fails on a cold
    // host before the content-server bind this test exists to exercise.
    let mut profile = harness.spawn(&format!(
        "--config {} --tokenizer builtin --export-level raw --ui simple",
        config.display()
    ));
    // Poll the child itself: the run must exit on its own, far inside the
    // harness's 300s escalation deadline. A parked nonprimary group (the
    // defect this test exists to reject) trips this bound and fails the test
    // explicitly instead of being SIGINT/SIGKILLed into a false nonzero pass.
    let natural_exit_budget = std::time::Duration::from_secs(120);
    let started = std::time::Instant::now();
    let status = loop {
        if let Some(status) = profile.try_wait().expect("try_wait on aiperf child") {
            break status;
        }
        assert!(
            started.elapsed() < natural_exit_budget,
            "run did not exit on its own within {natural_exit_budget:?}: the waiting group is still parked"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    let result = profile.finish();
    drop(blocker);
    assert!(
        status.code().is_some_and(|code| code != 0),
        "a primary that cannot serve must fail the run with a natural nonzero exit, not a harness signal kill: {status}"
    );
    // `aiperf profile` logs on stdout after the console handoff
    // (cli/logging/console.rs `logs_to_stdout`), so diagnostic assertions
    // read the combined output, not stderr alone.
    let output = result.output();
    assert!(
        output.contains("binding content server"),
        "the primary's listener failure is the reported cause: {output}"
    );
    assert!(
        output.contains("cancelling surviving worker groups"),
        "the failure funnel cancelled the parked nonprimary group: {output}"
    );
    // A primary that never served ships no terminal, so the run persists no
    // report and no counters at all: the failed run stays absent, never
    // a synthetic zero.
    assert!(
        !harness.artifact_path().join("aiperf-v2.json").exists(),
        "a run whose primary never served commits no merged report"
    );
}

/// A wired-but-never-tagged run (a dataset with no media) drains a real
/// observed empty result: the merged report carries zero counters rather than
/// omitting the field. A run with no content server wires nothing and omits
/// it. Both journeys ride the real producer finalize/attach/ship/controller
/// path.
#[tokio::test]
async fn test_distributed_content_server_wired_empty_vs_unwired_counters() {
    let config_for = |url: &str, artifact_dir: &std::path::Path, with_server: bool| {
        let server_section = if with_server {
            let content_dir = artifact_dir.join("published");
            std::fs::create_dir(&content_dir).expect("create content directory");
            format!(
                "\x20 contentServer:\n\
                \x20   host: 127.0.0.1\n\
                \x20   port: {}\n\
                \x20   contentDir: {}\n",
                content_server_port(),
                content_dir.display(),
            )
        } else {
            String::new()
        };
        let config = artifact_dir.join("bench-content-server-empty.yaml");
        std::fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\n\
                 randomSeed: 7\n\
                 benchmark:\n\
                \x20 model: {DEFAULT_MODEL}\n\
                \x20 endpoint:\n\
                \x20   url: {url}/v1/chat/completions\n\
                \x20   type: chat\n\
                \x20   streaming: true\n\
                \x20 dataset:\n\
                \x20   type: synthetic\n\
                \x20   entries: 4\n\
                \x20   prompts: {{isl: 128, osl: 8}}\n\
                \x20 gpu_telemetry: {{enabled: false}}\n\
                \x20 server_metrics: {{enabled: false}}\n\
                {server_section}\
                \x20 profiling:\n\
                \x20   type: concurrency\n\
                \x20   requests: 4\n\
                \x20   concurrency: 2\n\
                 runtime:\n\
                \x20 workers: 2\n\
                \x20 worker_groups: 2\n",
            ),
        )
        .expect("write config");
        config
    };

    for with_server in [true, false] {
        let arm = format!("arm with_server={with_server}");
        let harness = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
            fetch_content_urls: true,
            no_tokenizer: true,
            ..Default::default()
        })
        .await;
        let config = config_for(&harness.mock.url, harness.artifact_path(), with_server);
        let result =
            harness.run_timeout(&format!("--config {} --ui simple", config.display()), 180);
        assert!(
            result.success(),
            "{arm}: run failed (exit code {}): {}",
            result.exit_code,
            result.output()
        );
        let report = result.artifacts.native_json();
        crate::media_metrics::assert_media_metrics(&report, &[]);
        if with_server {
            assert_eq!(
                report["media_counters"],
                serde_json::json!({"total_fetches": 0, "completed_fetches": 0, "incomplete_fetches": 0, "unmatched": 0, "negative_ttmf": 0}),
                "{arm}: a wired empty drain persists as zero counters"
            );
        } else {
            assert!(
                report.get("media_counters").is_none(),
                "{arm}: an unwired run omits the field"
            );
        }
    }
}

/// A saved phase-export error on a publishing run fails the run and produces
/// NO report: the media drain completed first, so the published
/// `media_records.jsonl` is fully flushed while its counters reach no report
/// (the exporters record's saved-error path).
#[tokio::test]
async fn test_content_server_saved_phase_error_builds_no_report() {
    let harness = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
        fetch_content_urls: true,
        no_tokenizer: true,
        ..Default::default()
    })
    .await;
    // A file where the warmup phase's artifact directory belongs blocks the
    // phase export; the local path defers that failure until per-record
    // artifacts finish (`defer_local_phase_export_outcome`).
    std::fs::create_dir(harness.artifact_path().join("phases")).expect("phases dir");
    std::fs::write(
        harness.artifact_path().join("phases/warmup"),
        "blocks export",
    )
    .expect("block the warmup phase directory");
    let content_dir = harness.artifact_path().join("published");
    std::fs::create_dir(&content_dir).expect("create content directory");
    let config = harness
        .artifact_path()
        .join("bench-content-server-phase-fault.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             randomSeed: 7\n\
             benchmark:\n\
            \x20 model: {DEFAULT_MODEL}\n\
            \x20 endpoint:\n\
            \x20   url: {}/v1/chat/completions\n\
            \x20   type: chat\n\
            \x20   streaming: true\n\
            \x20 dataset:\n\
            \x20   type: synthetic\n\
            \x20   entries: 4\n\
            \x20   prompts: {{isl: 128, osl: 8}}\n\
            \x20   images: {{batchSize: 1, width: 64, height: 64, format: png}}\n\
            \x20 gpu_telemetry: {{enabled: false}}\n\
            \x20 server_metrics: {{enabled: false}}\n\
            \x20 contentServer:\n\
            \x20   host: 127.0.0.1\n\
            \x20   port: {}\n\
            \x20   contentDir: {}\n\
            \x20 phases:\n\
            \x20 - name: warmup\n\
            \x20   type: concurrency\n\
            \x20   concurrency: 1\n\
            \x20   requests: 1\n\
            \x20 - name: profiling\n\
            \x20   type: concurrency\n\
            \x20   concurrency: 1\n\
            \x20   requests: 4\n",
            harness.mock.url,
            content_server_port(),
            content_dir.display(),
        ),
    )
    .expect("write config");
    // Poll the child itself: the saved phase-export fault must fail the run
    // with a NATURAL exit, far inside the harness's escalation deadline — a
    // hang after an early media row must trip this bound, not pass as the
    // expected fault through a signal kill.
    let mut profile = harness.spawn(&format!(
        "--config {} --export-level raw --ui simple",
        config.display()
    ));
    let natural_exit_budget = std::time::Duration::from_secs(120);
    let started = std::time::Instant::now();
    let status = loop {
        if let Some(status) = profile.try_wait().expect("try_wait on aiperf child") {
            break status;
        }
        assert!(
            started.elapsed() < natural_exit_budget,
            "run did not exit on its own within {natural_exit_budget:?}: the saved-error path is parked"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    let result = profile.finish();
    let output = result.output();
    // The deferred-failure diagnostics contract (shared with the dry-run
    // suite): natural exit 1, the terminal disposition, the failed phase, the
    // export failure, and the deferral warning.
    assert_eq!(
        status.code(),
        Some(1),
        "the saved phase-export fault fails the run with a natural exit 1, not a signal kill: {output}"
    );
    assert!(output.contains("execution_failed"), "{output}");
    assert!(output.contains("phase artifact export failed"), "{output}");
    assert!(
        output.contains("warmup"),
        "the deferred phase fault names the failed phase: {output}"
    );
    assert!(
        output.contains("deferring local failure"),
        "the local deferral was warned before the saved error returned: {output}"
    );
    // The media drain completed before the saved error returned: exactly the
    // completed requests' fetches (1 warmup + 4 profiling, one image each)
    // are flushed to the artifact even though no report exists.
    let records_path = result
        .artifacts
        .find_file("**/media_records.jsonl")
        .expect("media_records.jsonl is flushed despite the saved phase error");
    let records = std::fs::read_to_string(&records_path).unwrap();
    let mut fetched = 0usize;
    for line in records.lines() {
        let record: serde_json::Value = serde_json::from_str(line).expect("media record JSON");
        assert_eq!(
            record["status"], 200,
            "every drained fetch succeeded: {line}"
        );
        fetched += 1;
    }
    assert_eq!(
        fetched, 5,
        "exactly the 1 warmup + 4 profiling requests' fetches were flushed"
    );
    assert!(
        !result.artifacts.dir.join("aiperf-v2.json").exists(),
        "the saved-error path produces no native-v2 report for the counters"
    );
}

// The public controller refuses dry-run transport before worker startup. Engine
// tests cover worker preflight and native mixed-origin admission separately.
fn assert_distributed_dry_run_refusal_has_no_artifacts(result: &RunResult) {
    let output = result.output();
    assert!(
        !result.success(),
        "distributed dry-run execution unexpectedly succeeded: {output}"
    );
    assert!(
        output.contains(
            "distributed is wired for transport.type=\"http\" or \"grpc\"; got \"dry_run\""
        ),
        "the controller must report its unsupported distributed transport: {output}"
    );
    let unexpected = std::fs::read_dir(result.artifacts.dir.as_path())
        .expect("read distributed dry-run artifact root")
        .collect::<Result<Vec<_>, _>>()
        .expect("enumerate distributed dry-run artifacts")
        .into_iter()
        .filter(|entry| {
            let name = entry.file_name();
            name != "logs" && name != ".aiperf-run.lock"
        })
        .collect::<Vec<_>>();
    assert!(
        unexpected.is_empty(),
        "distributed dry-run refusal left benchmark artifacts {unexpected:?}: {output}"
    );
}

#[tokio::test]
async fn test_distributed_dry_run_rejected_before_artifacts() {
    let h = AIPerfHarness::new().await;
    let result = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --dry-run --endpoint-type chat \
             --request-count 4 --concurrency 1 --worker-groups 2 --workers-max 2 \
             --tokenizer builtin --no-server-metrics --no-gpu-telemetry --ui none"
        ),
        &[("AIPERF_DISTRIBUTED_SHARED_ORIGIN", "1")],
    );
    assert_distributed_dry_run_refusal_has_no_artifacts(&result);
}

/// The smallest `metadata.request_start_ns` across a run's raw records — the first
/// request's start on the run's timing origin. Panics if the run emitted no raw
/// records (wrong `--export-level`, or the run failed).
fn min_request_start_ns(run: &RunResult) -> i64 {
    let records = run.artifacts.raw_records();
    assert!(
        !records.is_empty(),
        "expected raw records (did the run pass --export-level raw and succeed?)"
    );
    records
        .iter()
        .filter_map(|r| {
            r.get("metadata")?
                .get("request_start_monotonic_ns")?
                .as_i64()
        })
        .min()
        .expect("at least one record carries metadata.request_start_ns")
}

/// `AIPERF_DISTRIBUTED_SHARED_ORIGIN=1` zeroes every worker group's record timeline at the shared
/// velo START barrier instead of at each worker group's own post-setup local run start.
///
/// Absolute timestamps move with the origin, while duration metrics and
/// dataset-deterministic metrics remain unchanged. The first request timestamp
/// includes per-worker-group setup when measured from the shared barrier.
#[tokio::test]
async fn test_distributed_shared_origin_zeroes_at_the_barrier() {
    let args = |url: &str| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --request-count 60 --concurrency 6 --random-seed 42 \
             --synthetic-input-tokens-mean 256 --synthetic-input-tokens-stddev 64 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple --export-level raw"
        )
    };

    let h_base = AIPerfHarness::new().await;
    let base = h_base.run(&format!("{} --worker-groups 1", args(&h_base.mock.url)));
    assert!(base.success(), "baseline run failed: {}", base.stderr);

    let h_off = AIPerfHarness::new().await;
    let off = h_off.run(&format!("{} --worker-groups 3", args(&h_off.mock.url)));
    assert!(
        off.success(),
        "flag-off distributed run failed: {}",
        off.stderr
    );

    let h_on = AIPerfHarness::new().await;
    let on = h_on.run_env(
        &format!("{} --worker-groups 3", args(&h_on.mock.url)),
        &[("AIPERF_DISTRIBUTED_SHARED_ORIGIN", "1")],
    );
    assert!(
        on.success(),
        "shared-origin distributed run failed: {}",
        on.stderr
    );

    // Both distributed runs went through the controller.
    for (label, run) in [("off", &off), ("on", &on)] {
        assert!(
            run.artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_some(),
            "{label} run must go through the controller (distributed-heartbeat.json sidecar)"
        );
    }
    assert_eq!(on.artifacts.request_count() as u32, 60);

    let base_json = base.artifacts.json();
    let on_json = on.artifacts.json();
    for metric in DETERMINISTIC_METRICS {
        let a = &base_json[metric];
        let b = &on_json[metric];
        assert!(!a.is_null(), "baseline report missing metric {metric}");
        assert!(
            json_equal_up_to_float_rounding(a, b),
            "shared-origin {metric} diverged from the single-worker-group baseline: base={a}  on={b}"
        );
    }

    // Setup includes tokenizer loading, so the origin shift must exceed 50 ms.
    let off_min = min_request_start_ns(&off);
    let on_min = min_request_start_ns(&on);
    assert!(
        off_min > 0 && on_min > 0,
        "request_start_ns must be positive on both runs (off={off_min}, on={on_min})"
    );
    assert!(
        on_min > off_min + 50_000_000,
        "shared-origin run must measure the first request from the START barrier, so its \
         min request_start_ns ({on_min} ns) must exceed the flag-off run's ({off_min} ns) by \
         the per-worker-group setup span (>50ms); diff={} ns",
        on_min - off_min
    );
}

/// Every regular file under `root`, with its path, for private-material scans.
fn artifact_files_with_bytes(root: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut pending = vec![root.to_path_buf()];
    let mut files = Vec::new();
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(directory).expect("read artifact directory") {
            let path = entry.expect("read artifact entry").path();
            if path.is_dir() {
                pending.push(path);
            } else if path.is_file() {
                let bytes = std::fs::read(&path).expect("read artifact file");
                files.push((path, bytes));
            }
        }
    }
    files
}

/// A real local `aiperf profile` with two worker groups mints its own private bootstrap
/// automatically (no manual material) under each trust mode. Per mode, the controller records
/// only public policy in `distributed-trust.json` (schema_version 1, the selected mode,
/// `application_frame_mac` true only for MAC, `encrypted` false), the run succeeds with the same
/// record count and exact deterministic metric values as an independent single-process
/// reference, streaming arrival metrics are finite, and no private bootstrap magic or bootstrap
/// file reaches the artifact tree or the child output.
#[tokio::test]
async fn test_distributed_local_profile_records_public_trust_policy_for_token_and_mac() {
    let args = |url: &str, worker_groups: u32| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat --streaming \
             --request-count 2 --concurrency 2 --worker-groups {worker_groups} --random-seed 42 \
             --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --export-level raw --ui simple"
        )
    };
    let exact = ("AIPERF_METRICS_SKETCH", "0");

    let h_reference = AIPerfHarness::new().await;
    let reference = h_reference.run_env(&args(&h_reference.mock.url, 1), &[exact]);
    assert!(
        reference.success(),
        "single-process reference failed: {}",
        reference.stderr
    );
    assert!(
        reference
            .artifacts
            .find_file("**/distributed-trust.json")
            .is_none(),
        "the single-process reference must not write a distributed trust artifact"
    );
    let reference_json = reference.artifacts.json();

    for (mode, is_mac) in [("token", false), ("mac", true)] {
        let harness = AIPerfHarness::new().await;
        let run = harness.run_env(
            &args(&harness.mock.url, 2),
            &[
                exact,
                (
                    aiperf_core::protocol::controller::join::DISTRIBUTED_TRUST_ENV,
                    mode,
                ),
            ],
        );
        assert!(run.success(), "{mode} 2-group run failed: {}", run.stderr);
        assert!(
            run.artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_some(),
            "{mode} run must go through the controller"
        );

        let trust = run.artifacts.read_json_file("**/distributed-trust.json");
        assert_eq!(
            trust,
            serde_json::json!({
                "schema_version": 1,
                "trust_mode": mode,
                "application_frame_mac": is_mac,
                "encrypted": false,
            }),
            "{mode}: distributed-trust.json must record exactly the public policy"
        );

        assert_eq!(
            run.artifacts.request_count() as u32,
            reference.artifacts.request_count() as u32,
            "{mode}: request count must match the single-process reference"
        );
        assert_eq!(run.artifacts.request_count() as u32, 2);
        assert_eq!(
            run.artifacts.raw_records().len(),
            reference.artifacts.raw_records().len(),
            "{mode}: raw record count must match the single-process reference"
        );
        let run_json = run.artifacts.json();
        for metric in DETERMINISTIC_METRICS {
            assert!(
                json_equal_up_to_float_rounding(&reference_json[metric], &run_json[metric]),
                "{mode}: {metric} diverged from the single-process reference: \
                 reference={}  run={}",
                reference_json[metric],
                run_json[metric]
            );
        }
        assert_streaming_arrival_metrics_present(&run.artifacts);

        // No private material: neither the AIPRFJ01 bootstrap magic (raw or base64
        // `QUlQUkZKMDE`), nor a bootstrap file, nor a stand-in for either.
        let magic = b"AIPRFJ01";
        let magic_base64 = "QUlQUkZKMDE";
        for (path, bytes) in artifact_files_with_bytes(&run.artifacts.dir) {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            assert!(
                !name.ends_with(".bootstrap") && name != "controller.bin" && name != "workers.bin",
                "{mode}: private bootstrap file {name} reached the artifact tree"
            );
            assert!(
                !bytes.windows(magic.len()).any(|window| window == magic)
                    && !String::from_utf8_lossy(&bytes).contains(magic_base64),
                "{mode}: private bootstrap bytes leaked into {}",
                path.display()
            );
        }
        for (label, text) in [("stdout", &run.stdout), ("stderr", &run.stderr)] {
            assert!(
                !text.contains("AIPRFJ01") && !text.contains(magic_base64),
                "{mode}: private bootstrap bytes leaked to {label}"
            );
        }
    }
}

/// The two-phase distributed config used by the phase-bundle witnesses: a
/// measured warmup and a measured profiling phase over two worker groups.
fn two_phase_distributed_config(url: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         randomSeed: 7\n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   url: {url}\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: 4\n\
        \x20   prompts: {{isl: 64, osl: 4}}\n\
        \x20 gpu_telemetry: {{enabled: false}}\n\
        \x20 server_metrics: {{enabled: false}}\n\
        \x20 phases:\n\
        \x20 - name: warmup\n\
        \x20   type: concurrency\n\
        \x20   concurrency: 1\n\
        \x20   requests: 2\n\
        \x20 - name: profiling\n\
        \x20   type: concurrency\n\
        \x20   concurrency: 2\n\
        \x20   requests: 4\n\
         \n\
         runtime:\n\
        \x20 worker_groups: 2\n\
        \x20 ui: none\n"
    )
}

/// A healthy distributed run with two measured phases writes the
/// controller-owned bundle from the accepted members' measured lifecycle —
/// manifest entries in configured order with measured wall bounds and real
/// counts, and per-phase rates consistent with those windows.
#[tokio::test]
async fn test_distributed_phase_bundle_from_measured_lifecycle() {
    let h = AIPerfHarness::new().await;
    let config = h.artifact_path().join("bench-phase-bundle.yaml");
    std::fs::write(&config, two_phase_distributed_config(&h.mock.url)).expect("write config");
    let r = h.run(&format!("--config {} --ui simple", config.display()));
    assert!(
        r.success(),
        "distributed two-phase run failed: {}",
        r.stderr
    );
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "the run must go through the controller"
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(h.artifact_path().join("phase_manifest.json"))
            .expect("two measured phases must produce a controller-owned manifest"),
    )
    .expect("manifest parses");
    let phases = manifest["phases"].as_array().expect("phases");
    assert_eq!(phases.len(), 2, "exactly the measured phases: {manifest}");
    assert_eq!(phases[0]["phase_name"], "warmup");
    assert_eq!(phases[1]["phase_name"], "profiling");
    for phase in phases {
        let start = phase["start_ns"].as_i64().expect("measured start");
        let end = phase["end_ns"].as_i64().expect("measured drain end");
        assert!(start < end, "measured window is ordered: {phase}");
    }
    // Per-member ordering under the merge's min/max: each member's own warmup
    // precedes its profiling, so the merged minima/maxima preserve it. No
    // cross-member barrier exists (a member starts profiling on its own
    // PhaseComplete receipt), so warmup's max end vs profiling's min start is
    // NOT ordered and is not asserted.
    assert!(
        phases[0]["start_ns"].as_i64() <= phases[1]["start_ns"].as_i64(),
        "warmup starts no later than profiling: {manifest}"
    );
    assert!(
        phases[0]["end_ns"].as_i64() <= phases[1]["end_ns"].as_i64(),
        "warmup ends no later than profiling ends: {manifest}"
    );
    assert_eq!(phases[0]["successful_request_count"], serde_json::json!(2));
    assert_eq!(phases[1]["successful_request_count"], serde_json::json!(4));
    assert_eq!(phases[0]["profiling_index"], serde_json::Value::Null);
    assert_eq!(phases[1]["profiling_index"], serde_json::json!(0));
    let phase_json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            h.artifact_path()
                .join("phases/profiling/profile_export_aiperf.json"),
        )
        .expect("the profiling phase export"),
    )
    .expect("phase export parses");
    let window_s = (phases[1]["end_ns"].as_i64().unwrap() - phases[1]["start_ns"].as_i64().unwrap())
        as f64
        / 1_000_000_000.0;
    assert_eq!(phase_json["request_count"]["avg"].as_f64(), Some(4.0));
    let expected_throughput = 4.0 / window_s;
    let actual_throughput = phase_json["request_throughput"]["avg"]
        .as_f64()
        .expect("profiling throughput");
    assert!(
        (actual_throughput - expected_throughput).abs() <= expected_throughput * 1e-9,
        "the per-phase rate divides by the measured lifecycle window \
         (expected {expected_throughput}, actual {actual_throughput})"
    );
    for name in ["warmup", "profiling"] {
        for extension in ["json", "csv"] {
            assert!(
                h.artifact_path()
                    .join(format!("phases/{name}/profile_export_aiperf.{extension}"))
                    .is_file(),
                "phases/{name}/profile_export_aiperf.{extension} must exist"
            );
        }
    }
}

/// A controller-owned phase bundle failure lands AFTER the
/// authoritative root commit: the committed report is retained, the run fails
/// through the export plane (never a complete marker), the sibling phase and
/// the manifest were still attempted, and the partial-ready marker names the
/// bundle failure.
#[tokio::test]
async fn test_distributed_phase_bundle_failure_fails_run_after_root_commit() {
    let h = AIPerfHarness::new().await;
    // The bundle's phases/profiling directory is blocked by a plain file: the
    // failure is at the controller's artifact path, after the root report
    // commit.
    std::fs::create_dir(h.artifact_path().join("phases")).expect("phases dir");
    std::fs::write(
        h.artifact_path().join("phases/profiling"),
        "blocks the bundle",
    )
    .expect("block the profiling phase directory");
    let config = h.artifact_path().join("bench-phase-bundle-fault.yaml");
    std::fs::write(&config, two_phase_distributed_config(&h.mock.url)).expect("write config");
    let r = h.run(&format!("--config {} --ui simple", config.display()));
    assert!(
        !r.success(),
        "a failed phase bundle must fail the run: {}",
        r.stdout
    );
    assert_eq!(
        r.exit_code, 1,
        "export-plane failure is an ordinary failure exit, not an internal error"
    );
    assert!(
        r.stdout.contains("export_failed"),
        "stdout must carry the export_failed diagnostic code: {}",
        r.stdout
    );
    assert!(
        r.stdout.contains("distributed_phase_bundle"),
        "stdout must retain the failed bundle's identity: {}",
        r.stdout
    );
    assert!(
        !r.stdout.contains("AIPerf run completed"),
        "a failed run must not print the success announcement: {}",
        r.stdout
    );
    assert!(
        r.artifacts.native_json().is_object(),
        "the committed root report is retained after the bundle failure"
    );
    let marker: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(h.artifact_path().join(".aiperf_results_ready.json"))
            .expect("partial results-ready marker must exist in the artifact dir"),
    )
    .expect("marker parses");
    assert_eq!(marker["ready"], true);
    assert_eq!(marker["partial"], true);
    assert_eq!(marker["was_cancelled"], false);
    assert_eq!(
        marker["failed_exporters"],
        serde_json::json!(["distributed_phase_bundle"])
    );
    // Best-effort WITHIN the bundle: the warmup sibling and the manifest were
    // still attempted; the manifest lists only successful paths.
    assert!(
        h.artifact_path()
            .join("phases/warmup/profile_export_aiperf.json")
            .is_file(),
        "the sibling phase export was still written"
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(h.artifact_path().join("phase_manifest.json")).expect("manifest"),
    )
    .expect("manifest parses");
    let phases = manifest["phases"].as_array().expect("phases");
    assert_eq!(phases.len(), 2);
    assert!(
        phases[0].get("metrics_json").is_some(),
        "warmup's write succeeded"
    );
    assert!(
        phases[1].get("metrics_json").is_none(),
        "the failed phase lists no artifact paths but keeps its entry: {phases:?}"
    );
    assert!(phases[1]["successful_request_count"].as_u64().is_some());
}

/// Write two local-scope WEKA traces, so each of two worker groups replays one.
fn write_agentx_coverage_traces(directory: &std::path::Path) {
    for index in 0..2_u64 {
        let turn = |t: f64, hashes: &[u64]| {
            serde_json::json!({
                "t": t, "type": "s", "model": "m", "in": 16, "out": 4,
                "hash_ids": hashes, "api_time": 0.05, "ttft": 0.02
            })
        };
        let base = 10 * index;
        let trace = serde_json::json!({
            "id": format!("coverage-{index}"),
            "models": ["m"],
            "block_size": 16,
            "hash_id_scope": "local",
            "requests": [
                turn(0.0, &[base + 1]),
                turn(0.5, &[base + 1, base + 2]),
                turn(1.0, &[base + 1, base + 2, base + 3]),
            ],
        });
        std::fs::write(
            directory.join(format!("trace-{index:03}.json")),
            serde_json::to_vec(&trace).expect("serialize weka trace"),
        )
        .expect("write weka trace");
    }
}

/// Run the AgentX scenario over the coverage traces with `worker_groups`
/// groups and a nominal profiling `duration`, returning the result and the
/// committed root `aiperf-v2.json` when one was written.
async fn run_agentx_coverage(
    traces: &std::path::Path,
    worker_groups: u32,
    duration: u32,
) -> (RunResult, std::time::Duration, Option<serde_json::Value>) {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let probe = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .expect("results API probe port");
    let port = probe
        .local_addr()
        .expect("results API probe address")
        .port();
    drop(probe);
    let started = std::time::Instant::now();
    let mut run = h.spawn_env(
        &format!(
            "--model test-model --url {} --endpoint-type chat --streaming --input-file {} \
             --custom-dataset-type weka_trace --replay-engine graph --tokenizer builtin \
             --scenario inferencex-agentx-mvp --unsafe-override --random-seed 7 \
             --num-conversations 2 --benchmark-duration {duration} --concurrency 2 \
             --worker-groups {worker_groups} --ui simple --api-port {port}",
            h.mock.url,
            traces.display()
        ),
        &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", "5")],
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .expect("coverage results client");
    let deadline = started + std::time::Duration::from_secs(120);
    let mut evidence = false;
    while std::time::Instant::now() < deadline {
        if matches!(run.try_wait(), Ok(Some(_))) {
            break;
        }
        if let Ok(response) = client
            .get(format!("http://127.0.0.1:{port}/api/results"))
            .send()
            .await
            && response.status() == reqwest::StatusCode::OK
            && let Ok(status) = response.json::<serde_json::Value>().await
            && status["status"] == "complete"
        {
            if duration == 900 {
                assert!(
                    status["results"]["fatal_errors"]
                        .as_array()
                        .is_some_and(|errors| errors.iter().any(|error| {
                            error["type"] == "ProfileMetricCoverageError"
                                && error["message"].as_str().is_some_and(|message| {
                                    message.contains("Profiling metric coverage")
                                })
                        })),
                    "committed fatal diagnostics remain downloadable: {status}"
                );
            }
            let listing: serde_json::Value = client
                .get(format!("http://127.0.0.1:{port}/api/results/list"))
                .send()
                .await
                .expect("coverage listing route")
                .json()
                .await
                .expect("coverage listing JSON");
            assert_eq!(listing["ready"], true, "{listing}");
            assert_eq!(listing["partial"], false, "{listing}");
            let downloaded = client
                .get(format!(
                    "http://127.0.0.1:{port}/api/results/files/profile_export_aiperf.json"
                ))
                .send()
                .await
                .expect("coverage report download")
                .bytes()
                .await
                .expect("coverage report bytes");
            let on_disk = std::fs::read(h.artifact_path().join("profile_export_aiperf.json"))
                .expect("committed profile export");
            assert_eq!(downloaded.as_ref(), on_disk.as_slice());
            evidence = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let result = run.finish();
    let elapsed = started.elapsed();
    assert!(
        evidence,
        "no committed coverage results observed over HTTP: {}",
        result.output()
    );
    assert!(
        !result.output().contains("results_ready_marker_failed"),
        "coverage must not be masked by duplicate readiness: {}",
        result.output()
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(h.artifact_path().join(".aiperf_results_ready.json"))
            .expect("exactly one nonpartial coverage ready marker"),
    )
    .expect("coverage ready marker parses");
    assert_eq!(marker["ready"], true, "{marker}");
    assert_eq!(marker["partial"], false, "{marker}");
    assert!(marker["failed_exporters"].is_null(), "{marker}");

    let report = std::fs::read(h.artifact_path().join("aiperf-v2.json"))
        .ok()
        .map(|bytes| serde_json::from_slice(&bytes).expect("aiperf-v2.json parses"));
    (result, elapsed, report)
}

/// The AgentX profile-metric coverage gate is judged over the whole run, not
/// per worker group, and fails a distributed run exactly like the single
/// process.
///
/// The `inferencex-agentx-mvp` scenario requires 95% TTFT/ITL coverage of the
/// profiling phase's nominal duration, here its 900 s minimum, while
/// `--num-conversations 2` (a session bound, which distributed graph runs
/// partition) ends the phase after a few seconds of replay. The single process
/// is the control: the same command must fail the same gate there, or the
/// distributed assertion proves nothing. Worker groups defer the gate (each
/// covers only its share), so the controller evaluates the merged tally and
/// fails with `insufficient_profile_metric_coverage`, exit 1, and the same
/// per-phase coverage in the committed root report.
///
/// A deferring group exits 0 and holds its Velo host for the controller's
/// terminal seal, so the run still ends promptly and that last push lands on
/// a live listener.
#[tokio::test]
async fn test_distributed_post_report_gate_failure_exits_promptly_with_the_seal_delivered() {
    let directory = tempfile::tempdir().expect("weka fixture tempdir");
    write_agentx_coverage_traces(directory.path());
    let mut runs = Vec::new();
    for groups in [1_u32, 2] {
        let (result, elapsed, report) = run_agentx_coverage(directory.path(), groups, 900).await;
        runs.push((groups, result.exit_code, elapsed, result.output(), report));
    }
    let summary: Vec<String> = runs
        .iter()
        .map(|(groups, code, elapsed, output, _)| {
            format!(
                "groups={groups} exit={code} elapsed={elapsed:?} coverage_gate={}",
                output.contains("insufficient_profile_metric_coverage")
            )
        })
        .collect();
    let mut coverages = Vec::new();
    for (groups, code, elapsed, output, report) in &runs {
        assert_eq!(*code, 1, "groups={groups} ({summary:?}): {output}");
        assert!(
            output.contains("insufficient_profile_metric_coverage"),
            "groups={groups} fails with the post-report gate's outcome ({summary:?}): {output}"
        );
        assert!(
            output.contains("Profiling metric coverage below the required 95.0% for phase"),
            "groups={groups} carries the per-phase coverage message ({summary:?}): {output}"
        );
        // Generous against the run's few seconds of replay, and far under the
        // 300 s a group holds for a seal that never arrives.
        assert!(
            *elapsed < std::time::Duration::from_secs(120),
            "groups={groups} took {elapsed:?}: {output}"
        );
        let lowered = output.to_ascii_lowercase();
        for needle in ["connection refused", "refused connection", "dead port"] {
            assert!(
                !lowered.contains(needle),
                "groups={groups}: the controller's terminal seal reached live worker-group \
                 listeners: {output}"
            );
        }
        let report = report
            .as_ref()
            .unwrap_or_else(|| panic!("groups={groups} commits aiperf-v2.json: {output}"));
        let coverage = report["profile_metric_coverage"]
            .as_array()
            .unwrap_or_else(|| panic!("groups={groups} reports coverage: {report}"));
        assert_eq!(coverage.len(), 1, "groups={groups}: {coverage:?}");
        assert_eq!(coverage[0]["phase_name"], "profiling", "groups={groups}");
        assert_eq!(coverage[0]["required_ratio"], 0.95, "groups={groups}");
        assert_eq!(
            coverage[0]["expected_duration_seconds"], 900.0,
            "groups={groups}"
        );
        let ttft_ratio = coverage[0]["ttft_ratio"].as_f64().expect("ttft ratio");
        assert!(
            ttft_ratio > 0.0 && ttft_ratio < 0.95,
            "groups={groups} covers a few seconds of the phase: {ttft_ratio}"
        );
        coverages.push(ttft_ratio);
    }
    // Both runs replay the same two traces; the merged tally covers the same
    // few seconds of the 900 s phase as the single process, not one group's
    // share. Real-time replay jitters, so compare within a coarse band.
    assert!(
        (coverages[0] - coverages[1]).abs() < 0.01,
        "merged coverage tracks the single process: {coverages:?}"
    );
}

/// The control for the distributed coverage gate: below the scenario's 900 s
/// minimum duration the gate does not apply, so the same distributed command
/// succeeds and its root report carries no coverage verdict. This proves the
/// controller's verdict above comes from the coverage gate rather than from
/// some other failure of a short distributed AgentX run. (A run long enough to
/// pass the gate takes over 855 s of replay; the controller's passing merged
/// verdict is proven by `merged_profile_metric_coverage_judges_the_whole_run`.)
#[tokio::test]
async fn test_distributed_agentx_coverage_gate_skips_below_the_scenario_minimum() {
    let directory = tempfile::tempdir().expect("weka fixture tempdir");
    write_agentx_coverage_traces(directory.path());
    let (result, _, report) = run_agentx_coverage(directory.path(), 2, 899).await;
    let output = result.output();
    assert_eq!(result.exit_code, 0, "{output}");
    assert!(
        !output.contains("insufficient_profile_metric_coverage"),
        "{output}"
    );
    let report = report.expect("the distributed run commits aiperf-v2.json");
    assert!(
        report.get("profile_metric_coverage").is_none(),
        "no coverage verdict below the scenario minimum: {report}"
    );
}

/// Distributed sketch percentiles are approximate, not bit-identical: the
/// controller folds worker-group digests in ascending worker-group order and the
/// K1 cluster boundaries depend on the shard sizes already merged, so a different
/// shard topology (1, 2 or 3 worker groups over the same seeded dataset) can move
/// a percentile slightly. This is the tolerated approximation, NOT a claim of
/// universal associativity or bit parity; count, minimum and maximum stay exact.
///
/// `test_distributed_sketch_matches_single_worker_group` deliberately does not
/// compare percentiles; this closes that gap with an actual assertion: every
/// percentile of the seeded (hence dataset-deterministic) ISL distribution is
/// present, finite, inside `[min, max]`, monotone, and within the declared digest
/// bound (`DIGEST_QUANTILE_REL_EPSILON`, 10%) of the single-worker-group sketch.
#[tokio::test]
async fn test_distributed_sketch_percentiles_stay_within_the_declared_tolerance() {
    const PERCENTILES: [&str; 9] = ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"];
    // Mirrors `aiperf_results::metrics::fold::DIGEST_QUANTILE_REL_EPSILON`.
    const RELATIVE_TOLERANCE: f64 = 1e-1;

    let args = |worker_groups: u32, url: &str| {
        format!(
            "--model {DEFAULT_MODEL} --url {url} --endpoint-type chat \
             --request-count 120 --concurrency 6 --worker-groups {worker_groups} --random-seed 42 \
             --synthetic-input-tokens-mean 256 --synthetic-input-tokens-stddev 64 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --ui simple"
        )
    };
    let sketch_env = [("AIPERF_METRICS_SKETCH", "1")];

    let mut reports = Vec::new();
    for worker_groups in [1u32, 2, 3] {
        let h = AIPerfHarness::new().await;
        let run = h.run_env(&args(worker_groups, &h.mock.url), &sketch_env);
        assert!(
            run.success(),
            "{worker_groups}-worker-group sketch run failed: {}",
            run.stderr
        );
        reports.push((worker_groups, run.artifacts.json()));
    }

    let stat = |report: &serde_json::Value, field: &str| -> f64 {
        report["input_sequence_length"][field]
            .as_f64()
            .filter(|value| value.is_finite())
            .unwrap_or_else(|| panic!("input_sequence_length.{field} missing or non-finite"))
    };
    let (_, baseline) = &reports[0];
    for (worker_groups, report) in &reports[1..] {
        assert_eq!(
            report["request_count"]["avg"], baseline["request_count"]["avg"],
            "{worker_groups} worker groups: the request count must stay exact"
        );
        for field in ["min", "max"] {
            assert_eq!(
                stat(report, field),
                stat(baseline, field),
                "{worker_groups} worker groups: ISL {field} must stay exact across shard topologies"
            );
        }
        let (min, max) = (stat(report, "min"), stat(report, "max"));
        let mut previous = min;
        for name in PERCENTILES {
            let value = stat(report, name);
            let reference = stat(baseline, name);
            assert!(
                (min..=max).contains(&value) && value >= previous,
                "{worker_groups} worker groups: ISL {name}={value} must be monotone and inside \
                 [{min}, {max}]"
            );
            previous = value;
            let scale = value.abs().max(reference.abs());
            let relative = if scale == 0.0 {
                0.0
            } else {
                (value - reference).abs() / scale
            };
            assert!(
                relative <= RELATIVE_TOLERANCE,
                "{worker_groups} worker groups: ISL {name} {value} deviates {relative:e} from the \
                 single-worker-group sketch {reference}, beyond the declared digest tolerance"
            );
        }
    }
}
