// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product-path coverage for the native `exgentic_v2` public dataset:
//! the pinned-revision HF trace replay normalized into chat
//! requests, run by the real native binary against the in-process mock.
//!
//! Offline by construction, following the `test_h_cua_perf` fixture-cache
//! pattern: the revision-metadata response is seeded into the dataset
//! fetcher cache (`AIPERF_DATASET_CACHE_DIR`, blake3-keyed) and the data
//! file into a fixture HF hub cache (`HF_HOME` + `HF_HUB_OFFLINE=1`), so no
//! network is touched. The mock records raw request bodies; the replayed
//! messages, the `max_tokens` fallback to the recorded output count, and the
//! per-session request shape are asserted on the wire.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::io::Write as _;
use std::path::Path;

/// The oracle-pinned dataset revision (the loader refuses any other).
const REVISION: &str = "4b8ad4ab198438e5a170f9171c19c6a2cf7c1814";
/// Fixture snapshot commit the seeded revision metadata points at.
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const DATA_FILE: &str = "data/train-00000-of-00001.jsonl";
/// A tokenizer that resolves without any Hub IO.
const TOKENIZER: &str = "cl100k_base";

fn trace_row(session: &str, text: &str, input_tokens: u64, output_tokens: u64) -> Value {
    json!({
        "harness": "claude_code",
        "session_id": session,
        "models": ["Kimi-K2.5"],
        "benchmark": "swebench",
        "spans": [{
            "type": "llm_call",
            "start_time": "2026-01-01T00:00:00Z",
            "end_time": "2026-01-01T00:00:01Z",
            "status": {"code": 1},
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": json!([{
                    "role": "user",
                    "parts": [{"type": "text", "content": text}],
                }])
                .to_string(),
                "gen_ai.usage.input_tokens": input_tokens,
                "gen_ai.usage.output_tokens": output_tokens,
            }
        }]
    })
}

/// Seed the two offline caches the pinned-revision load path reads: the
/// revision metadata document in the dataset fetcher cache, and the data
/// file in the HF hub cache the streaming reader pulls from.
fn write_fixture_caches(hf_home: &Path, dataset_cache: &Path, rows: &[Value]) {
    let repo_dir = hf_home
        .join("hub")
        .join("datasets--Exgentic--agent-llm-traces-v2");
    let snapshot = repo_dir.join("snapshots").join(COMMIT);
    std::fs::create_dir_all(snapshot.join("data")).unwrap();
    // hf-hub's offline cache lookup resolves the revision through
    // `refs/<revision>` even when the revision is already a commit hash
    // (hf-hub 0.5.0 `CacheRepo::get`), so the ref file must exist.
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::write(repo_dir.join("refs").join(COMMIT), COMMIT).unwrap();
    let mut body = Vec::new();
    for row in rows {
        writeln!(body, "{}", serde_json::to_string(row).unwrap()).unwrap();
    }
    std::fs::write(snapshot.join(DATA_FILE), &body).unwrap();

    let revision_info = json!({
        "sha": COMMIT,
        "siblings": [{"rfilename": DATA_FILE}],
    });
    // Derive the key from its owner so a payload-shape change in the HF loader
    // cannot leave this seed on a stale name (a silent cache miss that would
    // send the run to the network).
    let key = aiperf_workloads::dataset::huggingface::revision_cache_key(
        "https://huggingface.co",
        "Exgentic/agent-llm-traces-v2",
        REVISION,
    )
    .expect("fixture revision is a 40-hex commit");
    aiperf_workloads::dataset::fetch::HttpDatasetFetcher::new(dataset_cache.to_path_buf())
        .seed_cache_entry(&key, &serde_json::to_vec(&revision_info).unwrap())
        .unwrap();
}

fn chat_bodies(h: &AIPerfHarness) -> Vec<Value> {
    h.mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap())
        .collect()
}

/// Two recorded sessions replay as two chat requests carrying the
/// normalized message snapshots and the recorded output caps.
#[tokio::test]
async fn exgentic_v2_replays_recorded_sessions_onto_the_wire() {
    let rows = vec![
        trace_row("sess-a", "hello from sess-a", 11, 7),
        trace_row("sess-b", "hello from sess-b", 12, 9),
    ];
    let temp = tempfile::tempdir().unwrap();
    let hf_home = temp.path().join("hf");
    let dataset_cache = temp.path().join("dataset-cache");
    write_fixture_caches(&hf_home, &dataset_cache, &rows);

    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        request_capture_capacity: 32,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} \
             --endpoint-type chat \
             --public-dataset exgentic_v2 \
             --request-count 2 --concurrency 1 \
             --tokenizer {TOKENIZER} --ui simple",
            h.mock.url
        ),
        &[
            ("HF_HOME", hf_home.to_string_lossy().as_ref()),
            ("HF_HUB_OFFLINE", "1"),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.to_string_lossy().as_ref(),
            ),
        ],
    );
    assert!(r.success(), "exgentic_v2 run failed: {}", r.stderr);

    let mut bodies = chat_bodies(&h);
    assert_eq!(bodies.len(), 2, "one request per recorded session");
    // The chat endpoint's default policy writes the cap as
    // `max_completion_tokens` (`max_tokens` is opt-in).
    bodies.sort_by_key(|body| body["max_completion_tokens"].as_u64().unwrap());
    let first = &bodies[0];
    assert_eq!(
        first["messages"],
        json!([{"role": "user", "content": "hello from sess-a"}])
    );
    assert_eq!(
        first["max_completion_tokens"], 7,
        "recorded output count caps the turn"
    );
    assert!(first.get("max_tokens").is_none());
    assert_eq!(first["model"], DEFAULT_MODEL);
    let second = &bodies[1];
    assert_eq!(
        second["messages"],
        json!([{"role": "user", "content": "hello from sess-b"}])
    );
    assert_eq!(second["max_completion_tokens"], 9);
}
