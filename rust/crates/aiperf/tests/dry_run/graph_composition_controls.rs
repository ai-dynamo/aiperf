// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dry-run authoring proof for composition-only controls
//! (`context_mode`, `prefetch_media_urls`) on built-in graph replay formats
//! with a known format are refused at config validation, while scheduled and
//! control-free graph inputs keep working.
//!
//! A verbatim `system_prompt` is NOT a composition control: the oracle injects
//! it onto every conversation and the native graph executor carries it as the
//! endpoint-level system message. The inferred-DAG acceptance test proves it
//! reaches the raw Chat request body.
//!
//! The explicit-format CLI file fixtures allow path canonicalization/stat and
//! prove named-control refusal before corpus content loading. The explicit-format
//! native missing-file and loopback-URL fixtures prove refusal before source
//! loading/fetching. The omitted-format native pair separately checks successful
//! inference without controls and fail-closed admission naming an authored
//! control, without prescribing its validation stage or claiming zero probe I/O.

use serde_json::{Value, json};

use crate::common;

use common::assert_request_count;

/// Minimal one-trace WEKA corpus: one root request over one hash block.
const WEKA_CORPUS: &str = concat!(
    "{\"id\":\"t\",\"models\":[\"m\"],\"block_size\":16,\"hash_id_scope\":\"local\",",
    "\"tool_tokens\":0,\"system_tokens\":0,",
    "\"requests\":[{\"t\":0.0,\"type\":\"n\",\"model\":\"m\",\"in\":16,\"out\":4,",
    "\"hash_ids\":[1],\"input_types\":[\"text\"],\"output_types\":[\"text\"],",
    "\"stop\":\"end_turn\",\"api_time\":0.05,\"think_time\":0.0}]}\n"
);

/// One authored DAG turn with no per-record output limit.
const DAG_CORPUS_WITHOUT_OUTPUT_LIMIT: &str = concat!(
    "{\"session_id\":\"root\",\"turns\":[{\"messages\":[",
    "{\"role\":\"user\",\"content\":\"hello\"}]}]}\n"
);

/// Write [`WEKA_CORPUS`] into a temporary directory for the file routes.
fn weka_corpus() -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("corpus tempdir");
    let path = dir.path().join("corpus.jsonl");
    std::fs::write(&path, WEKA_CORPUS).expect("write corpus");
    (dir, path.display().to_string())
}

/// An existing file whose contents are not a valid graph corpus: the CLI
/// file route canonicalizes the authored path before validation
/// (`canonical_options/dataset.rs`, `resolve input dataset …`), so only an
/// existing source reaches the validator, and the named-control refusal then
/// proves validation precedes the content load.
fn invalid_corpus() -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("corpus tempdir");
    let path = dir.path().join("invalid-corpus.jsonl");
    std::fs::write(&path, "{\"unexpected\":\"not a graph corpus\"}\n").expect("write corpus");
    (dir, path.display().to_string())
}

/// A strict native public `weka_trace` request whose source is `source_url`,
/// with `system_prompt` authored iff `with_control`.
fn public_graph_request(
    source_url: &str,
    artifact_dir: &std::path::Path,
    with_control: bool,
) -> Value {
    let mut dataset = json!({
        "type": "public",
        "name": "weka-public",
        "format": "weka_trace",
        "sampling": "sequential",
        "options": {},
        "source": {"type": "url", "url": source_url}
    });
    if with_control {
        dataset["context_mode"] = json!("deltas_with_responses");
    }
    let mut request = common::graph_request(dataset, artifact_dir, "f006-public-graph");
    // The WEKA default is trajectory, which refuses public
    // url-sourced datasets; this route exercises the graph engine.
    request["run"]["cfg"]["replay_engine"] = json!("graph");
    request
}

/// A file graph input authored with `system_prompt` is accepted at validation
/// and the prompt reaches the raw Chat request body. The corpus is valid, so a
/// successful replay proves the control is accepted.
#[test]
fn file_graph_system_prompt_reaches_the_raw_chat_body() {
    let (_guard, path) = weka_corpus();
    // File/trace datasets reject the harness's default synthetic ISL flags
    // (see `run_without_synthetic_input_tokens` in common.rs).
    let run = common::run_without_synthetic_input_tokens(&[
        "--input-file",
        path.as_str(),
        "--custom-dataset-type",
        "weka_trace",
        "--replay-engine",
        "graph",
        "--system-prompt",
        "host policy",
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
        "--export-level",
        "raw",
    ]);
    run.assert_success();
    let raw = run.artifacts.raw_jsonl();
    assert!(!raw.is_empty(), "the graph replay executes a request");
    let messages = raw[0]["payload"]["messages"]
        .as_array()
        .expect("the chat payload carries a messages array");
    assert!(
        messages
            .iter()
            .any(|message| message["role"] == "system" && message["content"] == "host policy"),
        "the system prompt reaches the graph request payload as a system message: {}",
        raw[0]["payload"]
    );
}

/// A real CLI invocation carries the cap flag through the overlay and engine
/// boundary, then refuses it on stderr rather than silently dropping it.
#[test]
fn conditional_graph_cli_refuses_the_inter_turn_delay_cap() {
    let run = common::run_without_synthetic_input_tokens(&[
        "--input-file",
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/e2e/fixtures/conditional/conditional_shopping.yaml"
        ),
        "--custom-dataset-type",
        "conditional_graph",
        "--inter-turn-delay-cap-seconds",
        "0.5",
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
    ]);
    assert!(!run.success(), "conditional_graph cannot apply the cap");
    let stderr = run.diagnostics();
    for expected in [
        "conditional_graph graph input does not support option",
        "inter_turn_delay_cap_seconds",
        "--inter-turn-delay-cap-seconds",
        "dag_jsonl-only",
        "Remove the cap",
        "conditional_graph edge anchors",
    ] {
        assert!(
            stderr.contains(expected),
            "stderr must name {expected:?}: {}",
            run.diagnostics()
        );
    }
}

/// Replay one authored DAG root under three sessions and two concurrent lanes,
/// so a disabled wrap permission cannot pass as a bounded one-pass corpus.
fn authored_dag_wrap_run(extra: &[&str]) -> common::Run {
    let dir = tempfile::tempdir().expect("authored DAG tempdir");
    let path = dir.path().join("one-root.dag.jsonl");
    let record = json!({
        "session_id": "root",
        "turns": [{"messages": [{"role": "user", "content": "hello"}]}]
    });
    std::fs::write(&path, format!("{record}\n")).expect("write authored DAG");
    let path = path.to_str().expect("authored DAG path is UTF-8");
    let mut args = vec![
        "--input-file",
        path,
        "--custom-dataset-type",
        "dag_jsonl",
        "--num-conversations",
        "3",
        "--concurrency",
        "2",
    ];
    args.extend_from_slice(extra);
    common::run_without_synthetic_input_tokens(&args)
}

/// The public negative flag must survive CLI lowering, graph preparation and
/// phase admission; inspecting stderr pins the actual user-facing refusal.
///
/// The cache-bust remedy is asserted as recorded-replay-only on purpose: an
/// authored graph adapter hard-codes `CacheBustTarget::None`, so offering it
/// here as a remedy would send the user down a path that cannot exist.
#[test]
fn authored_dag_cli_no_allow_dataset_wrap_refuses_oversubscription() {
    let run = authored_dag_wrap_run(&["--no-allow-dataset-wrap"]);
    assert!(
        !run.success(),
        "two lanes cannot wrap a disabled one-root pool"
    );
    let stderr = run.diagnostics();
    for expected in [
        "concurrency 2 exceeds the 1 distinct loaded traces",
        "dataset wrapping is disabled",
        "reduce concurrency to at most 1",
        "bound sessions within the loaded corpus",
        "dataset.synthesis.allow_dataset_wrap=true",
        "Recorded replay inputs can instead enable a cache-bust target",
    ] {
        assert!(
            stderr.contains(expected),
            "stderr must name {expected:?}: {}",
            run.diagnostics()
        );
    }
}

/// Neither the existing authored default nor an explicit true may be changed
/// to repair the negative path: both replay all three sessions over one root.
#[test]
fn authored_dag_cli_default_and_explicit_wrap_still_replay() {
    for extra in [&[][..], &["--allow-dataset-wrap"][..]] {
        let run = authored_dag_wrap_run(extra);
        run.assert_success();
        assert_request_count(&run, 3, "authored wrapping replays all three sessions")
            .expect("default and explicit wrap permissions remain enabled");
    }
}

/// The `--graph-format` route refuses `prefetch_media_urls` the same way —
/// again against an existing-but-invalid corpus, so the named control proves
/// validation precedes the content load.
#[test]
fn graph_format_route_refuses_prefetch_media_urls_before_source_load() {
    let (_guard, path) = invalid_corpus();
    let run = common::run_without_synthetic_input_tokens(&[
        "--graph-format",
        "otel_genai",
        "--input-file",
        path.as_str(),
        "--prefetch-media-urls",
    ]);
    assert!(
        !run.success(),
        "a graph input with prefetch_media_urls must fail at authoring"
    );
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains("prefetch_media_urls is not supported by graph replay format"),
        "refusal must name the control before the corpus content is loaded:\n{diagnostics}"
    );
}

/// A public graph dataset (Config v2 document route) with `context_mode` is
/// refused at validation, naming the control. The catalog resolves offline,
/// so this proves the named diagnostic on the document route only; the
/// zero-network ordering proof is the strict-native loopback test below.
#[test]
fn public_graph_context_mode_is_refused_before_fetch() {
    let run = common::run_config(
        r#"
schemaVersion: "2.0"
benchmark:
  model: m
  tokenizer:
    name: cl100k_base
  endpoint:
    url: http://127.0.0.1:9
    type: chat
    streaming: true
  transport:
    type: dry_run
    clock: sim
  dataset:
    type: public
    dataset: semianalysis_cc_traces_weka_062126
    context_mode: deltas_with_responses
  phases:
    - {name: profiling, type: concurrency, requests: 2, concurrency: 1}
  artifacts:
    dir: $ARTIFACT_DIR
"#,
    );
    assert!(
        !run.success(),
        "a public graph dataset with context_mode must fail at authoring"
    );
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains("context_mode is not supported by graph replay format"),
        "refusal must name the control before any fetch:\n{diagnostics}"
    );
}

/// The strict native execution boundary refuses the control before any source
/// fetch: a public `weka_trace` dataset pointing at a live loopback URL fails
/// naming the control and the listener never accepts a connection.
#[test]
fn strict_native_public_graph_control_is_refused_before_any_fetch() {
    let listener = common::LoopbackFetchCounter::start(WEKA_CORPUS);
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let request = public_graph_request(&listener.url, scratch.path(), true);
    let output = common::run_execute_v2(&request);
    assert!(
        !output.status.success(),
        "a public graph dataset with context_mode must fail static validation: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        diagnostics.contains("context_mode is not supported by graph replay format"),
        "the refusal names the control:\n{diagnostics}"
    );
    assert_eq!(
        listener.hits(),
        0,
        "config validation precedes any source fetch on the strict native path"
    );
}

/// The same strict native route without any authored control is not refused:
/// validation passes, the loopback source is actually fetched, and the
/// dry-run run completes.
#[test]
fn strict_native_public_graph_without_controls_fetches_and_runs() {
    let listener = common::LoopbackFetchCounter::start(WEKA_CORPUS);
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let request = public_graph_request(&listener.url, scratch.path(), false);
    let output = common::run_execute_v2(&request);
    assert!(
        output.status.success(),
        "the control-free public graph run exits successfully: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let terminal = common::terminal_envelope(&output);
    assert_eq!(terminal["event"], "run_terminal", "{terminal}");
    assert_eq!(
        terminal["success"],
        true,
        "the control-free public graph run succeeds: {terminal} stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        listener.hits() >= 1,
        "the control-free run actually fetches the loopback source, so the \
         zero-fetch assertion above observes a live route"
    );
}

/// A public DAG row without an output limit receives the authored dataset
/// fallback in the actual Chat request body's generation slot, not only
/// in the dry-run fabrication and `requested_output_length`.
#[test]
fn strict_native_public_dag_uses_authored_osl_in_raw_request() {
    let listener = common::LoopbackFetchCounter::start(DAG_CORPUS_WITHOUT_OUTPUT_LIMIT);
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let dataset = json!({
        "type": "public",
        "name": "dag-public",
        "format": "dag_jsonl",
        "sampling": "sequential",
        "options": {},
        "source": {"type": "url", "url": listener.url.as_str()},
        "osl": {"value": 7}
    });
    let mut request = common::graph_request(dataset, scratch.path(), "public-dag-osl");
    request["run"]["cfg"]["models"]["items"][0]["name"] = json!("test-chat-model");
    request["run"]["cfg"]["artifacts"] = json!({
        "trace": false,
        "inputs_path": "inputs.json",
        "records_path": "profile_export.jsonl",
        "raw_path": "profile_export_raw.jsonl"
    });

    let output = common::run_execute_v2(&request);
    assert!(
        output.status.success(),
        "the public DAG run succeeds: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(listener.hits() >= 1, "the public source was fetched");
    let raw = common::Artifacts {
        dir: scratch.path().to_path_buf(),
    }
    .raw_jsonl();
    assert_eq!(raw.len(), 1, "the one-turn DAG emits one raw request");
    assert_eq!(raw[0]["payload"]["max_completion_tokens"], 7);
}

/// A strict native file `weka_trace` request whose `path` does not exist,
/// with `system_prompt` authored iff `with_control`. Unlike the CLI file
/// route, this boundary validates the closed run before prepare touches the
/// filesystem, so a missing source proves validator-before-any-load here.
fn file_graph_request(
    missing_path: &std::path::Path,
    artifact_dir: &std::path::Path,
    with_control: bool,
) -> Value {
    let mut dataset = json!({
        "type": "file",
        "format": "weka_trace",
        "sampling": "sequential",
        "options": {},
        "path": missing_path
    });
    if with_control {
        dataset["context_mode"] = json!("deltas_with_responses");
    }
    common::graph_request(dataset, artifact_dir, "f006-file-graph")
}

/// The strict native execution boundary refuses the control before any source
/// load: a file `weka_trace` dataset whose path does not exist fails naming
/// the control — reaching the loader would produce a read error instead.
#[test]
fn strict_native_file_graph_control_is_refused_before_any_load() {
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let missing = scratch.path().join("absent-corpus.jsonl");
    let request = file_graph_request(&missing, scratch.path(), true);
    let output = common::run_execute_v2(&request);
    assert!(
        !output.status.success(),
        "a file graph dataset with context_mode must fail static validation: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        diagnostics.contains("context_mode is not supported by graph replay format"),
        "the refusal names the control:\n{diagnostics}"
    );
    assert!(
        !diagnostics.contains("absent-corpus.jsonl"),
        "validation precedes any source access, so the missing path is never read:\n{diagnostics}"
    );
}

/// The same strict native file route without any authored control is not
/// refused: validation passes and prepare actually trials the load, which
/// fails on the missing path — proving the refusal above ran first on a live
/// load route rather than the route being unreachable.
#[test]
fn strict_native_file_graph_without_controls_attempts_the_load() {
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let missing = scratch.path().join("absent-corpus.jsonl");
    let request = file_graph_request(&missing, scratch.path(), false);
    let output = common::run_execute_v2(&request);
    assert!(
        !output.status.success(),
        "a missing source cannot load: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        diagnostics.contains("absent-corpus.jsonl"),
        "the control-free run reaches the loader, which reports the missing path:\n{diagnostics}"
    );
    assert!(
        !diagnostics.contains("is not supported by graph replay format"),
        "no control is authored, so no composition refusal fires:\n{diagnostics}"
    );
}

/// A complete native request with no authored file format. The existing DAG
/// positive fixture has forks, so detection observes graph structure rather
/// than relying on a filename or an explicit dataset format token.
fn inferred_file_graph_request(artifact_dir: &std::path::Path, with_control: bool) -> Value {
    let mut dataset = json!({
        "type": "file",
        "path": concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dag/multi_root_single_turn.dag.jsonl"
        ),
        "sampling": "sequential",
        "options": {}
    });
    if with_control {
        dataset["system_prompt"] = json!("host policy");
    }
    let mut request = common::graph_request(dataset, artifact_dir, "f006-inferred-file-graph");
    request["run"]["cfg"]["models"]["items"][0]["name"] = json!("test-chat-model");
    // Closed native runs opt in to per-record JSONL, as in the TraceLab proof.
    request["run"]["cfg"]["artifacts"] = json!({
        "trace": false,
        "inputs_path": "inputs.json",
        "records_path": "profile_export.jsonl",
        "raw_path": "profile_export_raw.jsonl"
    });
    assert!(
        request["run"]["cfg"]["datasets"][0].get("format").is_none(),
        "the native fixture must leave format resolution to the consumer"
    );
    request
}

/// Omitted-format native input is a live graph route: the control-free request
/// must infer the local DAG, complete successfully and export successful records.
#[test]
fn strict_native_inferred_file_graph_without_controls_replays() {
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let request = inferred_file_graph_request(scratch.path(), false);
    let output = common::run_execute_v2(&request);
    assert!(
        output.status.success(),
        "the inferred control-free graph run exits successfully: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let terminal = common::terminal_envelope(&output);
    assert_eq!(terminal["success"], true, "{terminal}");
    let records = common::Artifacts {
        dir: scratch.path().to_path_buf(),
    }
    .jsonl();
    assert!(
        !records.is_empty(),
        "the inferred graph must execute requests"
    );
    for record in records {
        assert!(record["error"].is_null(), "{record}");
        assert_eq!(
            record["metadata"]["benchmark_phase"], "profiling",
            "{record}"
        );
        assert_eq!(record["metadata"]["was_cancelled"], false, "{record}");
    }
}

/// The paired omitted-format request carries the authored `system_prompt`
/// through graph preparation into the raw Chat body instead of silently
/// dropping it.
#[test]
fn strict_native_inferred_file_graph_carries_the_system_prompt() {
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let request = inferred_file_graph_request(scratch.path(), true);
    let output = common::run_execute_v2(&request);
    assert!(
        output.status.success(),
        "an inferred graph must carry system_prompt: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let terminal = common::terminal_envelope(&output);
    assert_eq!(terminal["success"], true, "{terminal}");
    let raw = common::Artifacts {
        dir: scratch.path().to_path_buf(),
    }
    .raw_jsonl();
    assert!(!raw.is_empty(), "the inferred graph executes a request");
    let messages = raw[0]["payload"]["messages"]
        .as_array()
        .expect("the chat payload carries a messages array");
    let system = messages
        .iter()
        .find(|message| message["role"] == "system")
        .expect("the graph request carries a system message");
    assert!(
        system["content"]
            .as_str()
            .is_some_and(|content| content.contains("host policy")),
        "the authored system prompt reaches the graph request body: {}",
        raw[0]["payload"]
    );
}

/// The Responses dialect carries the verbatim prompt in its own `instructions`
/// field, not as a duplicate `system` input item.
#[test]
fn strict_native_inferred_file_graph_carries_the_system_prompt_on_responses() {
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let mut request = inferred_file_graph_request(scratch.path(), true);
    request["run"]["cfg"]["endpoint"]["type"] = json!("responses");
    let output = common::run_execute_v2(&request);
    assert!(
        output.status.success(),
        "a Responses graph must carry system_prompt: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let raw = common::Artifacts {
        dir: scratch.path().to_path_buf(),
    }
    .raw_jsonl();
    assert!(!raw.is_empty(), "the inferred graph executes a request");
    let payload = &raw[0]["payload"];
    assert_eq!(
        payload["instructions"], "host policy",
        "the Responses envelope carries the prompt in instructions: {payload}"
    );
    let input = payload["input"]
        .as_array()
        .expect("the Responses payload carries an input array");
    assert!(
        !input.iter().any(|item| item["role"] == "system"),
        "the prompt is not duplicated into the input array: {payload}"
    );
}

/// The Messages dialect carries the verbatim prompt in its own `system` field.
#[test]
fn strict_native_inferred_file_graph_carries_the_system_prompt_on_messages() {
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let mut request = inferred_file_graph_request(scratch.path(), true);
    request["run"]["cfg"]["endpoint"]["type"] = json!("messages");
    let output = common::run_execute_v2(&request);
    assert!(
        output.status.success(),
        "a Messages graph must carry system_prompt: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let raw = common::Artifacts {
        dir: scratch.path().to_path_buf(),
    }
    .raw_jsonl();
    assert!(!raw.is_empty(), "the inferred graph executes a request");
    let payload = &raw[0]["payload"];
    assert_eq!(
        payload["system"], "host policy",
        "the Messages envelope carries the prompt in its system field: {payload}"
    );
    let messages = payload["messages"]
        .as_array()
        .expect("the Messages payload carries a messages array");
    assert!(
        !messages.iter().any(|message| message["role"] == "system"),
        "the prompt is not duplicated into the message array: {payload}"
    );
}

/// A graph file input with no authored composition control is not refused:
/// the corpus replays to completion.
#[test]
fn graph_file_without_controls_still_replays() {
    let (_guard, path) = weka_corpus();
    let run = common::run_without_synthetic_input_tokens(&[
        "--input-file",
        path.as_str(),
        "--custom-dataset-type",
        "weka_trace",
        "--replay-engine",
        "graph",
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
    ]);
    run.assert_success();
    assert_request_count(&run, 1, "the corpus's one recorded request")
        .expect("the control-free graph input replays");
}

/// The refusal is scoped to graph replay formats: the scheduled route keeps
/// `system_prompt`, and it reaches the request payload of a successful
/// dry-run request.
#[test]
fn scheduled_system_prompt_still_reaches_the_request() {
    let run = common::run(&["--system-prompt", "host policy", "--export-level", "raw"]);
    run.assert_success();
    let raw = run.artifacts.raw_jsonl();
    assert!(!raw.is_empty(), "the scheduled profiling run executes");
    assert_eq!(
        raw[0]["status"], 200,
        "the scheduled request succeeds in the raw export: {}",
        raw[0]
    );
    let messages = raw[0]["payload"]["messages"]
        .as_array()
        .expect("the chat payload carries a messages array");
    assert!(
        messages
            .iter()
            .any(|message| message["role"] == "system" && message["content"] == "host policy"),
        "the system prompt reaches the scheduled request payload as a system message: {}",
        raw[0]["payload"]
    );
}
