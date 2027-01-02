// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product-level coverage for the native `h_cua_perf` public dataset
//! (oracle ai-dynamo/aiperf#1449 @ a8e3dc7c; oracle
//! ai-dynamo/aiperf#1482 @ 9747baed).
//!
//! A fixture Hugging Face cache (`refs/main` -> snapshot commit, manifest +
//! zstd trace) serves the corpus offline; the profile child inherits
//! `HF_HOME`/`HF_HUB_OFFLINE`, so no network is touched. The mock server
//! records raw request bodies, so the windowed image parts, `tools`,
//! `max_tokens == output_length`, `extra` merge, uuid references, and
//! recorded inter-turn delays are asserted on the wire. Selection and
//! integrity diagnostic wording is a native contract, not literal oracle text.

use crate::common;
use common::*;

use serde_json::{Value, json};
use sha2::Digest;
use std::io::Write as _;
use std::path::Path;

/// A tokenizer that resolves without any Hub IO (a repo id would call the
/// Hub's model-info endpoint even under HF_HUB_OFFLINE).
const TOKENIZER: &str = "cl100k_base";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// One record of the fixture corpus: session `sid`'s turn `step`, shaped like
/// the published dataset (text history + one screenshot per observation +
/// tools + output_length + tool_choice; turns after the first carry the
/// agent's recorded 2000 ms think time).
fn observation(sid: &str, slot: u64, with_image: bool) -> Value {
    if with_image {
        json!([
            {"type": "text", "text": format!("obs {slot} before")},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{sid}-{slot}")}, "uuid": format!("{slot:016x}")},
            {"type": "text", "text": format!("obs {slot} after")},
        ])
    } else {
        // The published corpus keeps only the latest screenshot; earlier
        // observations carry the placeholder, which a wider window restores.
        json!([
            {"type": "text", "text": format!("obs {slot} before")},
            {"type": "text", "text": "\n\n[Image omitted by context cleaning]\n\n\n\n"},
            {"type": "text", "text": format!("obs {slot} after")},
        ])
    }
}

fn record(sid: &str, step: u64) -> Value {
    let mut messages = vec![
        json!({"role": "system", "content": "You are a computer-use agent."}),
        json!({
            "role": "user",
            "content": observation(sid, 0, step == 0),
        }),
    ];
    for slot in 1..=step {
        messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": format!("call_{slot}"),
                "type": "function",
                "function": {"name": "shell", "arguments": "{\"cmd\": \"ls\"}"},
            }],
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("call_{slot}"),
            "content": observation(sid, slot, slot == step),
        }));
    }
    let mut out = json!({
        "session_id": sid,
        "messages": messages,
        "tools": [{
            "type": "function",
            "function": {
                "name": "shell",
                "description": "Run a shell command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            },
        }],
        "output_length": 10 + step,
        "extra": {"tool_choice": "auto"},
    });
    if step > 0 {
        out["delay"] = json!(2000);
    }
    out
}

/// Write the fixture repository as `$hf_home/hub/datasets--Hcompany--
/// h_cua_perf/{refs/main,snapshots/<commit>/{h_cua.meta.json,h_cua.jsonl.zst}}`
/// — the layout hf-hub's cache-first `get` resolves offline.
fn write_fixture_repo(hf_home: &Path, sessions: &[(&str, u64)]) {
    let records: Vec<Value> = sessions
        .iter()
        .flat_map(|(sid, steps)| (0..*steps).map(|step| record(sid, step)))
        .collect();
    write_fixture_repo_from_records(hf_home, sessions, records);
}

/// The same fixture repository from an explicit record list, for tests whose
/// corpus differs from `record`'s published shape (e.g. guided-decoding keys
/// in `extra`).
fn write_fixture_repo_from_records(hf_home: &Path, sessions: &[(&str, u64)], records: Vec<Value>) {
    let repo_dir = hf_home.join("hub").join("datasets--Hcompany--h_cua_perf");
    let snapshot = repo_dir.join("snapshots").join(COMMIT);
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::write(repo_dir.join("refs").join("main"), COMMIT).unwrap();

    let mut plain = Vec::new();
    for record in &records {
        writeln!(plain, "{}", serde_json::to_string(record).unwrap()).unwrap();
    }
    let compressed = zstd::stream::encode_all(std::io::Cursor::new(&plain), 0).unwrap();
    std::fs::write(snapshot.join("h_cua.jsonl.zst"), &compressed).unwrap();
    let manifest = json!({
        "session_turns": sessions.iter().map(|(sid, n)| ((*sid).to_owned(), json!(n))).collect::<serde_json::Map<String, Value>>(),
        "sha256": {"h_cua.jsonl.zst": format!("{:x}", sha2::Sha256::digest(&compressed))},
        "size_mb": 0.001,
        "num_turns": records.len(),
    });
    std::fs::write(
        snapshot.join("h_cua.meta.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
}

/// A mock that retains raw request captures (capture is opt-in;
/// `MockServerConfig::default` disables it). The ring must outlast the run's
/// server-metrics scrape traffic, which interleaves with chat captures and
/// would evict them from a small ring.
async fn capturing_harness() -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        request_capture_capacity: 128,
        ..MockServerConfig::default()
    })
    .await
}

/// Run the profile against the offline fixture; returns the RunResult.
fn run_fixture(h: &AIPerfHarness, hf_home: &Path, profile_args: &str) -> RunResult {
    let home = hf_home.to_string_lossy().into_owned();
    h.run_env(
        profile_args,
        &[("HF_HOME", home.as_str()), ("HF_HUB_OFFLINE", "1")],
    )
}

/// Raw chat-completion bodies, in arrival order.
fn chat_bodies(h: &AIPerfHarness) -> Vec<Value> {
    h.mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap())
        .collect()
}

/// Selection + windowing + wire fidelity (the disposition's e2e acceptance):
/// raw request bodies carry the windowed image parts, the tools, the merged
/// `extra`, `max_tokens == output_length`, and the recorded delays replay.
#[tokio::test]
async fn test_h_cua_perf_wire_fidelity_and_windowing() {
    let h = capturing_harness().await;
    let hf_home = h.artifact_path().join("hfhome");
    write_fixture_repo(&hf_home, &[("traj-a", 3), ("traj-b", 1), ("traj-c", 2)]);

    let r = run_fixture(
        &h,
        &hf_home,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --public-dataset h_cua_perf --tokenizer {TOKENIZER} \
             --dataset-filter n_screenshots=2 --dataset-filter max_trace_length=2 \
             --num-dataset-entries 1 --num-conversations 1 --concurrency 1 \
             --workers-max 1 --ui simple",
            h.mock.url,
        ),
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count(), 2.0);
    assert!(
        r.stdout.contains("Selected 1/3 trajectories"),
        "the explicit entry count selects the first session: {}",
        r.stdout
    );

    let bodies = chat_bodies(&h);
    assert_eq!(bodies.len(), 2, "traj-a's two kept turns");
    let [first, second] = &bodies[..] else {
        panic!("two chat bodies")
    };

    // Turn 0: the published single screenshot, tools, merged extra, and
    // max_tokens from the recorded output_length.
    let first_text = first.to_string();
    assert!(first_text.contains("data:image/png;base64,traj-a-0"));
    assert!(!first_text.contains("traj-a-1"), "{first_text}");
    assert_eq!(first["max_completion_tokens"], json!(10));
    assert_eq!(first["tool_choice"], json!("auto"));
    assert_eq!(first["tools"][0]["function"]["name"], json!("shell"));

    // Turn 1: the n_screenshots=2 window restored the earlier placeholder to
    // the recorded image, alongside the turn's own latest screenshot.
    let second_text = second.to_string();
    assert!(
        second_text.contains("data:image/png;base64,traj-a-0"),
        "the windowed earlier screenshot is restored: {second_text}"
    );
    assert!(second_text.contains("data:image/png;base64,traj-a-1"));
    assert!(
        !second_text.contains("Image omitted by context cleaning"),
        "no placeholder survives inside the window: {second_text}"
    );
    assert_eq!(second["max_completion_tokens"], json!(11));

    // The recorded 2000 ms think time separates the turns on the wire.
    let captures: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    let gap = captures[1].received_at - captures[0].received_at;
    assert!(
        gap >= std::time::Duration::from_millis(1500),
        "the recorded 2000 ms inter-turn delay replays (got {gap:?})"
    );
}

/// The request-shaping knobs on the wire (oracle
/// `TestRequestShaping` at the product level): with `n_screenshots=2`,
/// `uuid_cache=true`, and `disable_structured_output=true`, the first request
/// carrying a screenshot sends it in full, later requests of the session
/// reference it by `uuid` with `"image_url": null`, the guided-decoding keys
/// leave the merged extra body, and `tool_choice` survives.
#[tokio::test]
async fn test_h_cua_perf_request_shaping_on_the_wire() {
    let h = capturing_harness().await;
    let hf_home = h.artifact_path().join("hfhome");
    // The published corpus carries no response format; give every turn one
    // so the strip is observable on the wire.
    let sessions = [("traj-a", 3)];
    let records: Vec<Value> = (0..3)
        .map(|step| {
            let mut record = record("traj-a", step);
            record["extra"] = json!({
                "response_format": {"type": "json_object"},
                "structured_outputs": {"json": {"type": "object"}},
                "tool_choice": "auto",
            });
            record
        })
        .collect();
    write_fixture_repo_from_records(&hf_home, &sessions, records);

    let r = run_fixture(
        &h,
        &hf_home,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --public-dataset h_cua_perf --tokenizer {TOKENIZER} \
             --dataset-filter n_screenshots=2 --dataset-filter uuid_cache=true \
             --dataset-filter disable_structured_output=true \
             --num-dataset-entries 1 --num-conversations 1 --concurrency 1 \
             --workers-max 1 --ui simple",
            h.mock.url,
        ),
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count(), 3.0);

    /// Every `image_url` content part of the body, in message order.
    fn image_parts(body: &Value) -> Vec<&Value> {
        body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|message| message["content"].as_array())
            .flatten()
            .filter(|part| part["type"] == "image_url")
            .collect()
    }

    let bodies = chat_bodies(&h);
    assert_eq!(bodies.len(), 3, "traj-a's three turns");
    // (carries its data, uuid) per image part: turn 0 sends slot 0 in full;
    // the window restores slot 0 into turn 1, where the uuid cache turns it
    // into a reference while slot 1 goes out in full; turn 2 references
    // slot 1 and sends slot 2 in full.
    let expected: [&[(bool, &str)]; 3] = [
        &[(true, "0000000000000000")],
        &[(false, "0000000000000000"), (true, "0000000000000001")],
        &[(false, "0000000000000001"), (true, "0000000000000002")],
    ];
    for (body, want) in bodies.iter().zip(expected) {
        let parts = image_parts(body);
        assert_eq!(parts.len(), want.len(), "image part count: {body}");
        for (part, &(full, uuid)) in parts.iter().zip(want) {
            assert_eq!(
                part["uuid"].as_str().unwrap(),
                uuid,
                "uuid on the wire: {body}"
            );
            // `part["image_url"]` is Null for a MISSING key too, so prove the
            // reference's key is present with a null value.
            let image_url = part.get("image_url");
            if full {
                assert!(
                    image_url.is_some_and(|v| !v.is_null()),
                    "the first occurrence carries the full payload: {body}"
                );
            } else {
                assert_eq!(
                    image_url,
                    Some(&Value::Null),
                    "the reference keeps image_url present and null: {body}"
                );
            }
        }
        assert!(
            body.get("response_format").is_none(),
            "response_format stripped from the merged extra: {body}"
        );
        assert!(
            body.get("structured_outputs").is_none(),
            "structured_outputs stripped from the merged extra: {body}"
        );
        assert_eq!(body["tool_choice"], json!("auto"), "tool_choice kept");
    }
    // Full payloads ride only the first occurrence of each uuid; the
    // references carry no data URL.
    let text: Vec<String> = bodies.iter().map(Value::to_string).collect();
    assert!(text[0].contains("data:image/png;base64,traj-a-0"));
    assert!(text[1].contains("data:image/png;base64,traj-a-1"));
    assert!(
        !text[1].contains("traj-a-0"),
        "turn 1 references slot 0 by uuid only: {}",
        text[1]
    );
    assert!(text[2].contains("data:image/png;base64,traj-a-2"));
    assert!(
        !text[2].contains("traj-a-1"),
        "turn 2 references slot 1 by uuid only: {}",
        text[2]
    );
}

/// The tutorial's back-to-back mode: `--inter-turn-delay-cap-seconds 0` is
/// admitted for h_cua_perf at the CLI gate, rides the options bag past the
/// loader's filter check, and the mooncake composer clamps the recorded
/// 2000 ms think times to zero — the turns leave back to back, and the
/// tracker's capped summary logs once (oracle `DelayCapTracker.log_summary`).
#[tokio::test]
async fn test_h_cua_perf_delay_cap_zero_replays_back_to_back() {
    let h = capturing_harness().await;
    let hf_home = h.artifact_path().join("hfhome");
    write_fixture_repo(&hf_home, &[("traj-a", 3)]);

    let r = run_fixture(
        &h,
        &hf_home,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --public-dataset h_cua_perf --tokenizer {TOKENIZER} \
             --inter-turn-delay-cap-seconds 0 \
             --num-dataset-entries 1 --num-conversations 1 --concurrency 1 \
             --workers-max 1 --ui simple",
            h.mock.url,
        ),
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count(), 3.0);
    assert!(
        r.stdout
            .contains("Capped 2 inter-turn delays exceeding 0.0s (max observed: 2,000.0 ms)"),
        "the tracker logs its capped summary: {}",
        r.stdout
    );

    let captures: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(captures.len(), 3, "traj-a's three turns");
    for pair in captures.windows(2) {
        let gap = pair[1].received_at - pair[0].received_at;
        assert!(
            gap < std::time::Duration::from_millis(1500),
            "cap 0 sends the recorded 2000 ms turns back to back (got {gap:?})"
        );
    }
}

/// The `--num-conversations`/`--request-count` backfill never caps the
/// corpus: without an explicit `--num-dataset-entries`, all trajectories load
/// (oracle `test_request_count_fallback_does_not_cap_trajectories`).
#[tokio::test]
async fn test_h_cua_perf_backfilled_request_count_does_not_cap_sessions() {
    let h = AIPerfHarness::new().await;
    let hf_home = h.artifact_path().join("hfhome");
    write_fixture_repo(&hf_home, &[("traj-a", 3), ("traj-b", 1), ("traj-c", 2)]);

    let r = run_fixture(
        &h,
        &hf_home,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --public-dataset h_cua_perf --tokenizer {TOKENIZER} \
             --num-conversations 2 --concurrency 1 --workers-max 1 --ui simple",
            h.mock.url,
        ),
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count(), 4.0);
    assert!(
        r.stdout.contains("Selected 3/3 trajectories (6 requests)"),
        "the request-count backfill must not cap the selection: {}",
        r.stdout
    );
}

/// `--num-dataset-entries` is the only entry-count cap, and it selects whole
/// sessions from the front of the corpus.
#[tokio::test]
async fn test_h_cua_perf_explicit_entries_select_first_sessions() {
    let h = capturing_harness().await;
    let hf_home = h.artifact_path().join("hfhome");
    write_fixture_repo(&hf_home, &[("traj-a", 3), ("traj-b", 1), ("traj-c", 2)]);

    let r = run_fixture(
        &h,
        &hf_home,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --public-dataset h_cua_perf --tokenizer {TOKENIZER} \
             --num-dataset-entries 2 --num-conversations 2 --concurrency 2 \
             --workers-max 1 --ui simple",
            h.mock.url,
        ),
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    assert!(
        r.stdout.contains("Selected 2/3 trajectories"),
        "the explicit count selects the first two sessions: {}",
        r.stdout
    );
    let bodies = chat_bodies(&h);
    assert_eq!(bodies.len(), 4, "traj-a (3) + traj-b (1) requests");
    for body in &bodies {
        let text = body.to_string();
        assert!(!text.contains("traj-c-"), "traj-c was not selected: {text}");
    }
}

/// HF snapshot traces are naturally symlinks to cache blobs. The h_cua_perf
/// auto probe must not block their explicit local-build replay.
#[cfg(unix)]
#[tokio::test]
async fn test_h_cua_perf_symlinked_local_build_replays_without_auto_fixed_schedule() {
    let h = capturing_harness().await;
    let directory = tempfile::tempdir().unwrap();
    write_fixture_repo(directory.path(), &[("traj-a", 1)]);
    let snapshot = directory
        .path()
        .join("hub/datasets--Hcompany--h_cua_perf/snapshots")
        .join(COMMIT);
    let trace = snapshot.join("h_cua.jsonl.zst");
    let blob = directory.path().join("cache-blob");
    std::fs::rename(&trace, &blob).unwrap();
    std::os::unix::fs::symlink(&blob, &trace).unwrap();
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type h_cua_perf --tokenizer {TOKENIZER} \
         --request-count 1 --concurrency 1 --workers-max 1 --ui simple",
        h.mock.url,
        trace.display(),
    ));
    assert!(r.success(), "symlink replay failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count(), 1.0);
    let bodies = chat_bodies(&h);
    assert_eq!(bodies.len(), 1);
    assert!(
        bodies[0]
            .to_string()
            .contains("data:image/png;base64,traj-a-0")
    );
    assert_eq!(bodies[0]["tools"][0]["function"]["name"], "shell");
    assert_eq!(bodies[0]["tool_choice"], "auto");
}

/// Replay a derived build without the Hub, inspecting both wire requests and
/// the complete loaded input artifact independently of the profiling budget.
#[tokio::test]
async fn test_h_cua_perf_local_build_wire_fidelity_and_request_count_load_cap() {
    let h = capturing_harness().await;
    let directory = tempfile::tempdir().unwrap();
    write_fixture_repo(directory.path(), &[("traj-a", 3), ("traj-b", 1)]);
    let snapshot = directory
        .path()
        .join("hub/datasets--Hcompany--h_cua_perf/snapshots")
        .join(COMMIT);
    let trace = snapshot.join("h_cua.jsonl.zst");
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type h_cua_perf --tokenizer {TOKENIZER} \
         --request-count 2 --concurrency 1 --workers-max 1 --ui simple \
         --extra-inputs ignore_eos:true",
        h.mock.url,
        trace.display(),
    ));
    assert!(r.success(), "local replay failed: {}", r.stderr);
    let bodies = chat_bodies(&h);
    assert_eq!(bodies.len(), 2, "profiling still obeys its request budget");
    for (step, body) in bodies.iter().enumerate() {
        assert!(
            body.to_string()
                .contains(&format!("data:image/png;base64,traj-a-{step}"))
        );
        assert_eq!(body["max_completion_tokens"], json!(10 + step));
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["tools"][0]["function"]["name"], "shell");
        assert_eq!(
            body["ignore_eos"], true,
            "CLI extra merges with recorded extra"
        );
    }
    assert!(
        bodies[1]
            .to_string()
            .contains("Image omitted by context cleaning"),
        "file replay must not reshape the build's screenshot window"
    );
    let captures: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert!(
        captures[1].received_at - captures[0].received_at >= std::time::Duration::from_millis(1500)
    );
    let inputs = r.artifacts.inputs();
    let sessions = inputs["data"].as_array().expect("loaded sessions");
    assert_eq!(
        sessions.len(),
        2,
        "request-count backfill must not cut loaded sessions"
    );
    let lengths: Vec<_> = sessions
        .iter()
        .map(|session| session["payloads"].as_array().unwrap().len())
        .collect();
    assert_eq!(
        lengths,
        [3, 1],
        "traj-a's third turn remains loaded despite request-count 2"
    );
}

/// A trace file whose bytes do not match the manifest sha256 is refused
/// (oracle `_verify_trace`).
#[tokio::test]
async fn test_h_cua_perf_rejects_a_trace_mismatching_the_manifest() {
    let h = AIPerfHarness::new().await;
    let hf_home = h.artifact_path().join("hfhome");
    write_fixture_repo(&hf_home, &[("traj-a", 1)]);
    // Corrupt the cached trace after the manifest pinned its digest.
    let trace = hf_home
        .join("hub/datasets--Hcompany--h_cua_perf/snapshots")
        .join(COMMIT)
        .join("h_cua.jsonl.zst");
    let mut bytes = std::fs::read(&trace).unwrap();
    bytes.truncate(bytes.len() / 2);
    std::fs::write(&trace, bytes).unwrap();

    let r = run_fixture(
        &h,
        &hf_home,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --public-dataset h_cua_perf --tokenizer {TOKENIZER} \
             --request-count 1 --concurrency 1 --workers-max 1 --ui simple",
            h.mock.url,
        ),
    );
    assert!(!r.success(), "a tampered trace must fail the run");
    assert!(
        r.stdout.contains("does not match the manifest"),
        "stdout carries the integrity rejection: {}",
        r.stdout
    );
}
