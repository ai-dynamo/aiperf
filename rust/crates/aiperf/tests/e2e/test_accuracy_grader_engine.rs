// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Grader-engine e2e coverage.
//!
//! The `python` grading engine is the per-grader default for every grader not
//! proven equivalent to the oracle: it
//! runs the vendored oracle grader modules
//! in the grade/v1 helper pool: a fixed sibling interpreter of the running
//! `aiperf` executable launched `-s -P -m aiperf.grader_shim` with a cleared
//! environment, gated on a validated identity handshake before any request is
//! dispatched, and latched fail-closed on any fault with no partial scoring.
//!
//! The positive test needs an installed layout — a Python environment whose
//! `bin/` holds both an interpreter with the `accuracy` extra and the `aiperf`
//! package — so it is gated on `AIPERF_E2E_GRADER_VENV` pointing at that
//! environment's root and skips with a message when unset. The fail-closed
//! gates and the raised-population test install scripted sibling `python`
//! fixtures beside a copy of the binary (the planner fixture pattern), so they
//! run everywhere.
//!
//! Every fail-closed test points `--url` at a counting fixture server and
//! asserts the counter stayed at zero: a refused grading environment must
//! surface before any request reaches the system under test.

#![cfg(unix)]

use crate::common;
use common::*;

use aiperf_mock_server::accuracy::AccuracyFormat;
use aiperf_mock_server::config::MockServerConfig;
use aiperf_results::accuracy::grade_protocol::ORACLE_REVISION;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Environment gate for the positive installed-layout test: the root of a
/// Python environment carrying the `accuracy` extra and the `aiperf` package
/// (the maturin production layout puts `python` and `aiperf` in its `bin/`).
const GRADER_VENV_ENV: &str = "AIPERF_E2E_GRADER_VENV";

// ── datasets and mock ────────────────────────────────────────────────────────

/// GSM8K cache snapshot: four problems whose gold answers carry reasoning
/// before the `####` marker (the oracle grader normalizes both sides through
/// the marker).
fn write_gsm8k_cached_dataset(dir: &Path) {
    let rows: Vec<Value> = vec![
        json!({"question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with four. She sells the remainder for $2 each. How much does she make daily?",
               "answer": "Nine eggs remain; at $2 each that is $18.\n#### 18"}),
        json!({"question": "A robe takes 2 bolts of blue fiber and half a bolt of white fiber. How many bolts in total?",
               "answer": "Two plus half a bolt.\n#### 2.5"}),
        json!({"question": "Josh has 8 fingers. If 3 fingers get chopped off, how many does he have left?",
               "answer": "Eight minus three.\n#### 5"}),
        json!({"question": "Every day a tree drops 7 leaves. How many leaves does it drop in August?",
               "answer": "Seven leaves for 31 days.\n#### 217"}),
    ];
    let gsm8k_dir = dir.join("gsm8k");
    let path = gsm8k_dir.join("main/test-00000-of-00001.parquet");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&rows).unwrap()).unwrap();
    let manifest = json!({
        "repository": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "subset": "main",
        "evaluation_splits": ["test"],
        "files": [{
            "split": "test",
            "path": "main/test-00000-of-00001.parquet",
            "format": "parquet",
            "config": null,
        }],
    });
    std::fs::write(
        gsm8k_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// Mock accuracy dataset keyed on the GSM8K prompt text.
fn write_gsm8k_mock_dataset(dir: &Path) -> PathBuf {
    let records: Vec<Value> = vec![
        json!({"prompt": "Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with four. She sells the remainder for $2 each. How much does she make daily?\nAnswer:",
               "ground_truth": "18"}),
        json!({"prompt": "Question: A robe takes 2 bolts of blue fiber and half a bolt of white fiber. How many bolts in total?\nAnswer:",
               "ground_truth": "2.5"}),
        json!({"prompt": "Question: Josh has 8 fingers. If 3 fingers get chopped off, how many does he have left?\nAnswer:",
               "ground_truth": "5"}),
        json!({"prompt": "Question: Every day a tree drops 7 leaves. How many leaves does it drop in August?\nAnswer:",
               "ground_truth": "217"}),
    ];
    write_jsonl(dir, "gsm8k_mock.jsonl", &records)
}

fn gsm8k_mock_config(dataset: &Path) -> MockServerConfig {
    MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::Gsm8k,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    }
}

/// AIME24 cache snapshot: one problem with a numeric gold. AIME24's default
/// grader is `lighteval_expr` (the Lighteval expression grader).
fn write_aime24_cached_dataset(dir: &Path) {
    let aime_dir = dir.join("aime24");
    let path = aime_dir.join("data/train-00000-of-00001.parquet");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&json!([{
            "problem": "What is 6 times 7?",
            "answer": "42",
        }]))
        .unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "repository": "HuggingFaceH4/aime_2024",
        "revision": "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        "subset": null,
        "evaluation_splits": ["train"],
        "files": [{
            "split": "train",
            "path": "data/train-00000-of-00001.parquet",
            "format": "parquet",
            "config": null,
        }],
    });
    std::fs::write(
        aime_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// Mock accuracy dataset keyed on the AIME24 prompt text.
fn write_aime24_mock_dataset(dir: &Path) -> PathBuf {
    write_jsonl(
        dir,
        "aime24_mock.jsonl",
        &[json!({"prompt": "What is 6 times 7?", "ground_truth": "42"})],
    )
}

fn aime24_mock_config(dataset: &Path) -> MockServerConfig {
    MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::Math,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    }
}

/// One symbolic MATH-500 pair captured from the oracle: Python's
/// Lighteval/SymPy grader credits `(x+1)^2` against `x^2+2x+1`, while the
/// bounded native grader abstains and scores it incorrect.
fn write_symbolic_math500_cached_dataset(dir: &Path) {
    let math500_dir = dir.join("math-500");
    std::fs::create_dir_all(&math500_dir).unwrap();
    std::fs::write(
        math500_dir.join("test.jsonl"),
        serde_json::to_string_pretty(&json!([{
            "unique_id": "test/algebra/symbolic-parity",
            "problem": "Expand $(x+1)^2$.",
            "solution": "$x^2+2x+1$",
            "subject": "algebra",
            "level": "Level 1"
        }]))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        math500_dir.join("manifest.json"),
        serde_json::to_string_pretty(&json!({
            "repository": "HuggingFaceH4/MATH-500",
            "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
            "subset": null,
            "evaluation_splits": ["test"],
            "files": [{
                "split": "test", "path": "test.jsonl", "format": "jsonl", "config": null
            }],
        }))
        .unwrap(),
    )
    .unwrap();
}

fn write_symbolic_math500_mock_dataset(dir: &Path) -> PathBuf {
    write_jsonl(
        dir,
        "math500_symbolic_mock.jsonl",
        &[json!({"prompt": "Expand $(x+1)^2$.", "ground_truth": "(x+1)^2"})],
    )
}

/// A chat-completions fixture server that only counts hits: fail-closed runs
/// must never reach it.
struct CountingServer {
    address: std::net::SocketAddr,
    hits: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl CountingServer {
    async fn start() -> Self {
        let hits = Arc::new(AtomicUsize::new(0));
        let counted = hits.clone();
        let router = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || {
                let counted = counted.clone();
                async move {
                    counted.fetch_add(1, Ordering::Relaxed);
                    axum::Json(json!({
                        "id": "counting-fixture", "object": "chat.completion", "model": "gpt-4",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "#### 42"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        Self {
            address,
            hits,
            task,
        }
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed)
    }

    async fn stop(self) {
        self.task.abort();
        let _ = self.task.await;
    }
}

// ── grade/v1 sibling fixtures ────────────────────────────────────────────────

/// A valid pool identity: every field the Rust handshake re-verifies. Tests
/// drift individual fields to exercise one gate at a time.
fn valid_identity() -> Value {
    json!({
        "build_identity": "aiperf-grader-shim/1",
        "oracle_revision": ORACLE_REVISION,
        "grader_source_sha256": "0".repeat(64),
        "python": {
            "implementation": "cpython",
            "version": "3.13.12",
            "unicode_version": "15.1.0",
        },
        "packages": {
            "antlr4-python3-runtime": "4.13.2",
            "latex2sympy2-extended": "1.0.6",
            "lighteval": "0.13.0",
            "sympy": "1.14.0",
        },
        "optional_dependency_mode": "full",
        "graders": [
            "exact_match", "lighteval_expr", "lighteval_gpqa", "lighteval_gsm8k",
            "lighteval_latex", "math", "mmlu_pro", "multiple_choice",
        ],
        "hash_seed": "0",
        "lock_sha256": null,
        "reference_environment": true,
    })
}

/// A plain wheel install: the interpreter runs, but no accuracy pin is
/// installed, so the member reports an empty package map and is not the
/// reference environment. A grader that requires no pins must accept it.
fn bare_identity() -> Value {
    let mut identity = valid_identity();
    identity["packages"] = json!({});
    identity["reference_environment"] = json!(false);
    identity
}

/// The fixture server loop: hello answers `ready` with the identity from
/// `identity.json` (the caller bakes any drift into that file), grade answers
/// per-item graded entries, shutdown acknowledges and exits.
const FIXTURE_LOOP: &str = r#"
import json, sys
from pathlib import Path

HERE = Path(sys.argv[0]).resolve().parent
identity = json.loads((HERE / "identity.json").read_text())
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        print(json.dumps({"protocol_version": 1, "op": "ready", "request_id": rid, "identity": identity}), flush=True)
    elif op == "grade":
        print(json.dumps({"protocol_version": 1, "op": "grades", "request_id": rid, "items": [
            {"index": item["index"], "outcome": "graded", "correct": True, "unparsed": False,
             "confidence": 1.0, "reasoning": "fixture grade", "extracted_answer": "42",
             "ground_truth": item["ground_truth"], "elapsed_ms": 0.5}
            for item in request["items"]]}), flush=True)
    elif op == "shutdown":
        print(json.dumps({"protocol_version": 1, "op": "acknowledged", "request_id": rid}), flush=True)
        break
"#;

/// The raised-path variant: the item whose index equals `RAISE_INDEX` leaves
/// the population with an exception-type label instead of a grade.
const FIXTURE_RAISE_LOOP: &str = r#"
import json, sys
from pathlib import Path

HERE = Path(sys.argv[0]).resolve().parent
identity = json.loads((HERE / "identity.json").read_text())
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        print(json.dumps({"protocol_version": 1, "op": "ready", "request_id": rid, "identity": identity}), flush=True)
    elif op == "grade":
        items = []
        for item in request["items"]:
            if item["index"] == 3:
                items.append({"index": item["index"], "outcome": "raised", "exception_type": "ValueError"})
            else:
                items.append({"index": item["index"], "outcome": "graded", "correct": True, "unparsed": False,
                              "confidence": 1.0, "reasoning": "fixture grade", "extracted_answer": "42",
                              "ground_truth": item["ground_truth"], "elapsed_ms": 0.5})
        print(json.dumps({"protocol_version": 1, "op": "grades", "request_id": rid, "items": items}), flush=True)
    elif op == "shutdown":
        print(json.dumps({"protocol_version": 1, "op": "acknowledged", "request_id": rid}), flush=True)
        break
"#;

/// Every item leaves the accuracy population while the requests themselves
/// still complete, producing an all-zero summary over the loaded task universe.
const FIXTURE_RAISE_ALL_LOOP: &str = r#"
import json, sys
from pathlib import Path

HERE = Path(sys.argv[0]).resolve().parent
identity = json.loads((HERE / "identity.json").read_text())
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        print(json.dumps({"protocol_version": 1, "op": "ready", "request_id": rid, "identity": identity}), flush=True)
    elif op == "grade":
        print(json.dumps({"protocol_version": 1, "op": "grades", "request_id": rid, "items": [
            {"index": item["index"], "outcome": "raised", "exception_type": "ValueError"}
            for item in request["items"]]}), flush=True)
    elif op == "shutdown":
        print(json.dumps({"protocol_version": 1, "op": "acknowledged", "request_id": rid}), flush=True)
        break
"#;

/// The grader-id witness variant: every `grade` request's closed grader id is
/// appended to `grader-log.txt` beside the fixture, so the test can prove
/// which oracle grader the native binary routed onto the grade/v1 wire.
const FIXTURE_GRADER_LOG_LOOP: &str = r#"
import json, sys
from pathlib import Path

HERE = Path(sys.argv[0]).resolve().parent
identity = json.loads((HERE / "identity.json").read_text())
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        print(json.dumps({"protocol_version": 1, "op": "ready", "request_id": rid, "identity": identity}), flush=True)
    elif op == "grade":
        with (HERE / "grader-log.txt").open("a") as log:
            log.write(request["grader"] + "\n")
        print(json.dumps({"protocol_version": 1, "op": "grades", "request_id": rid, "items": [
            {"index": item["index"], "outcome": "graded", "correct": True, "unparsed": False,
             "confidence": 1.0, "reasoning": "fixture grade", "extracted_answer": "42",
             "ground_truth": item["ground_truth"], "elapsed_ms": 0.5}
            for item in request["items"]]}), flush=True)
    elif op == "shutdown":
        print(json.dumps({"protocol_version": 1, "op": "acknowledged", "request_id": rid}), flush=True)
        break
"#;

/// The handshake-expectation witness: every `hello` request's `expected`
/// object is appended to `hello-expected.jsonl` beside the fixture, so a test
/// can prove exactly which pins the native parent demanded before dispatch.
/// The identity is the bare one from `identity.json` (no packages), which the
/// Rust side accepts only when the expected pin set is empty.
const FIXTURE_PIN_SET_LOOP: &str = r#"
import json, sys
from pathlib import Path

HERE = Path(sys.argv[0]).resolve().parent
identity = json.loads((HERE / "identity.json").read_text())
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        with (HERE / "hello-expected.jsonl").open("a") as log:
            log.write(json.dumps(request["expected"]) + "\n")
        print(json.dumps({"protocol_version": 1, "op": "ready", "request_id": rid, "identity": identity}), flush=True)
    elif op == "grade":
        with (HERE / "grader-log.txt").open("a") as log:
            log.write(request["grader"] + "\n")
        print(json.dumps({"protocol_version": 1, "op": "grades", "request_id": rid, "items": [
            {"index": item["index"], "outcome": "graded", "correct": True, "unparsed": False,
             "confidence": 1.0, "reasoning": "fixture grade", "extracted_answer": "B",
             "ground_truth": item["ground_truth"], "elapsed_ms": 0.5}
            for item in request["items"]]}), flush=True)
    elif op == "shutdown":
        print(json.dumps({"protocol_version": 1, "op": "acknowledged", "request_id": rid}), flush=True)
        break
"#;

/// Records each symbolic grading request and replays the oracle-captured
/// correct result for `(x+1)^2` against `x^2+2x+1`.
const FIXTURE_SYMBOLIC_ORACLE_LOOP: &str = r#"
import json, sys
from pathlib import Path

HERE = Path(sys.argv[0]).resolve().parent
identity = json.loads((HERE / "identity.json").read_text())
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        print(json.dumps({"protocol_version": 1, "op": "ready", "request_id": rid, "identity": identity}), flush=True)
    elif op == "grade":
        with (HERE / "symbolic-requests.jsonl").open("a") as log:
            log.write(json.dumps(request) + "\n")
        print(json.dumps({"protocol_version": 1, "op": "grades", "request_id": rid, "items": [
            {"index": item["index"], "outcome": "graded", "correct": True, "unparsed": False,
             "confidence": 1.0, "reasoning": "lighteval LightevalLatexGrader: score=1.0 (threshold 0.5)",
             "extracted_answer": item["response"], "ground_truth": item["ground_truth"], "elapsed_ms": 0.5}
            for item in request["items"]]}), flush=True)
    elif op == "shutdown":
        print(json.dumps({"protocol_version": 1, "op": "acknowledged", "request_id": rid}), flush=True)
        break
"#;

/// Install a grade/v1 fixture rig: a copy of the Cargo-built binary beside a
/// sibling `python` wrapper running `script`, plus `identity.json`. Returns
/// the tempdir (kept alive by the caller) and the binary path to spawn.
fn install_grader_fixture(script: &str, identity: &Value) -> (tempfile::TempDir, PathBuf) {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().expect("create grader fixture directory");
    let binary = directory.path().join("aiperf");
    std::fs::copy(
        crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf")),
        &binary,
    )
    .expect("copy native binary beside fixture python");
    let helper = directory.path().join("grader_fixture.py");
    std::fs::write(&helper, script).expect("write grader fixture script");
    std::fs::write(
        directory.path().join("identity.json"),
        serde_json::to_string(identity).unwrap(),
    )
    .expect("write fixture identity");
    let python = directory.path().join("python");
    std::fs::write(
        &python,
        format!("#!/bin/sh\nexec /usr/bin/python3 '{}'\n", helper.display()),
    )
    .expect("write sibling Python wrapper");
    std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755))
        .expect("make sibling Python wrapper executable");
    (directory, binary)
}

/// Shared arguments for the fixture-backed runs: the counting server stands
/// in for the system under test so a zero hit count proves pre-dispatch
/// refusal. Every run in this file selects the `python` engine explicitly so
/// the refusal cases do not depend on the omission default.
fn gsm8k_args(url: &str) -> String {
    format!(
        "--accuracy-benchmark gsm8k --accuracy-grader-engine python --model gpt-4 \
         --url {url}/v1/chat/completions --endpoint-type chat --concurrency 1 \
         --request-count 4 --random-seed 7 --tokenizer builtin --export-level raw \
         --ui simple"
    )
}

/// Run the python-engine profile against the counting fixture and assert the
/// run refused before dispatch with the named gate in its output.
async fn assert_refused_before_dispatch(
    binary: &Path,
    cache_root: &str,
    server: &CountingServer,
    gate: &str,
) {
    let args = gsm8k_args(&format!("http://{}", server.address));
    assert_refused_before_dispatch_with(binary, cache_root, server, gate, &args).await;
}

/// [`assert_refused_before_dispatch`] with explicit profile arguments.
async fn assert_refused_before_dispatch_with(
    binary: &Path,
    cache_root: &str,
    server: &CountingServer,
    gate: &str,
    args: &str,
) {
    let h = AIPerfHarness::new().await;
    let r = h.run_env_with_binary(
        binary,
        args,
        &[("AIPERF_ACCURACY_DATASET_DIR", cache_root)],
        120,
    );
    assert!(
        !r.success(),
        "the {gate} gate must fail the run\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains(gate),
        "the run must name the {gate} gate:\n{output}"
    );
    assert_eq!(
        server.hits(),
        0,
        "{gate}: a refused grading environment must fail before any request \
         reaches the system under test"
    );
}

// ── tests ────────────────────────────────────────────────────────────────────

/// The `python` engine grades through the oracle pool and labels every
/// artifact surface with the engine identity. (The omission default is also
/// `python`; the explicit flag keeps this test independent of that default.)
#[tokio::test(flavor = "multi_thread")]
async fn python_engine_opt_in_labels_every_surface() {
    let Ok(venv) = std::env::var(GRADER_VENV_ENV) else {
        eprintln!(
            "skipping: {GRADER_VENV_ENV} is not set (no installed-layout \
             grading environment on this host)"
        );
        return;
    };
    let venv_bin = Path::new(&venv).join("bin");
    assert!(
        venv_bin.join("python").is_file(),
        "{GRADER_VENV_ENV} must point at an environment root with bin/python: {venv}"
    );

    // The installed-helper launch resolves the sibling interpreter of the
    // running executable, so the binary under test runs from the
    // environment's bin/ next to its python.
    let binary = venv_bin.join("aiperf-e2e-under-test");
    std::fs::copy(
        crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf")),
        &binary,
    )
    .expect("copy native binary beside the environment's python");

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;

    // The explicit flag selects the pool (the omission default is also
    // `python`; the flag keeps this test independent of it).
    let r = h.run_env_with_binary(
        &binary,
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine python --model gpt-4 \
             --url {}/v1/chat/completions --endpoint-type chat --concurrency 1 \
             --request-count 4 --random-seed 7 --tokenizer builtin --export-level raw \
             --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        600,
    );
    assert!(r.success(), "python-engine run failed: {}", r.stderr);

    let report = r.artifacts.native_json();
    let overall = &report["accuracy"]["summary"]["overall"];
    assert_eq!(overall["n"].as_u64(), Some(4), "graded population");
    assert_eq!(overall["correct_count"].as_u64(), Some(4), "all correct");

    // The evaluator block carries the closed engine object with the validated
    // pool identity.
    let evaluator = &report["evaluator"];
    let engine = &evaluator["grader_engine"];
    assert_eq!(engine["engine"].as_str(), Some("python"));
    assert!(engine.get("native").is_none(), "no native block");
    let pool = &engine["python_pool"];
    assert_eq!(
        pool["build_identity"].as_str(),
        Some("aiperf-grader-shim/1")
    );
    assert_eq!(pool["oracle_revision"].as_str(), Some(ORACLE_REVISION));
    assert_eq!(pool["packages"]["sympy"].as_str(), Some("1.14.0"));
    assert_eq!(pool["packages"]["lighteval"].as_str(), Some("0.13.0"));
    assert_eq!(
        pool["packages"]["latex2sympy2-extended"].as_str(),
        Some("1.0.6")
    );
    assert_eq!(
        pool["packages"]["antlr4-python3-runtime"].as_str(),
        Some("4.13.2")
    );
    assert!(
        pool["pool_size"].as_u64().unwrap() >= 1,
        "pool size recorded"
    );
    assert_eq!(pool["raised"].as_u64(), Some(0), "no raised items");
    assert!(
        pool["python_version"].as_str().unwrap().starts_with("3."),
        "the real interpreter version is recorded"
    );
    assert_ne!(
        evaluator["python_version"].as_str(),
        Some("none"),
        "a pool-graded run must not claim a Python-free evaluator"
    );

    // Per-record JSONL: engine and the grader's plugin registry id on every
    // row (the oracle record processor writes the registry id, never the
    // grader class name).
    let jsonl = std::fs::read_to_string(h.artifact_path().join("accuracy_export.jsonl"))
        .expect("accuracy JSONL emitted");
    let rows: Vec<Value> = jsonl
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 4, "every graded record exported");
    for row in &rows {
        assert_eq!(row["grader_engine"].as_str(), Some("python"), "{row:#?}");
        assert_eq!(
            row["grader_name"].as_str(),
            Some("lighteval_gsm8k"),
            "{row:#?}"
        );
        assert_eq!(row["passed"].as_bool(), Some(true), "{row:#?}");
        // The per-item oracle grading wall time exports on every row.
        assert!(
            row["grader_elapsed_ms"]
                .as_f64()
                .is_some_and(|ms| ms.is_finite() && ms >= 0.0),
            "{row:#?}"
        );
    }

    // CSV: the header-region engine row, no disclosure (that label belongs to
    // `native`), then the oracle's five-column contract unchanged.
    let csv =
        std::fs::read(r.artifacts.dir.join("accuracy_results.csv")).expect("accuracy CSV emitted");
    assert_eq!(
        csv,
        b"# grader_engine: python\r\n\
          task,correct,total,unparsed,accuracy\r\n\
          OVERALL,4,4,0,1.0000\r\n\
          gsm8k,4,4,0,1.0000\r\n"
    );

    // Console: the engine line, without the native-only disclosure.
    let console = std::fs::read_to_string(r.artifacts.dir.join("profile_export_console.txt"))
        .expect("console.txt written");
    assert!(
        console.contains("Grading engine: python"),
        "console must name the engine:\n{console}"
    );
    assert!(
        !console.contains("not comparable with Python AIPerf"),
        "the comparability disclosure labels only the native engine:\n{console}"
    );

    // The v1 summary JSON's accuracy block leads with the engine label and
    // carries no disclosure on the oracle-backed engine.
    let summary = r.artifacts.json();
    let accuracy = &summary["accuracy"];
    assert_eq!(
        accuracy["grader_engine"].as_str(),
        Some("python"),
        "{accuracy:#?}"
    );
    assert!(
        accuracy.get("grader_engine_disclosure").is_none(),
        "no comparability disclosure on the python engine: {accuracy:#?}"
    );
}

/// No sibling interpreter next to the running binary: the opt-in engine
/// refuses at load, before any request is dispatched.
#[tokio::test(flavor = "multi_thread")]
async fn python_engine_missing_sibling_interpreter_fails_closed() {
    let binary = crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
    let sibling = Path::new(&binary)
        .parent()
        .expect("binary has a parent directory")
        .join("python");
    if sibling.exists() {
        eprintln!(
            "skipping: {} exists, so the missing-sibling gate is not reachable \
             from this build directory",
            sibling.display()
        );
        return;
    }
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let server = CountingServer::start().await;
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &gsm8k_args(&format!("http://{}", server.address)),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    assert!(
        !r.success(),
        "a missing grader interpreter must fail the run\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains("grader_interpreter_unavailable"),
        "the run must name the interpreter gate:\n{output}"
    );
    assert_eq!(
        server.hits(),
        0,
        "the run failed before dispatch only if the server saw no request"
    );
    server.stop().await;
}

/// A pinned package at the wrong version: the handshake's pin gate refuses
/// before any request is dispatched. The run selects the `math` grader, which
/// requires the SymPy pin (the default `gsm8k` grader is pure-regex and
/// requires none).
#[tokio::test(flavor = "multi_thread")]
async fn python_engine_pin_mismatch_fails_closed() {
    let mut identity = valid_identity();
    identity["packages"]["sympy"] = json!("1.13.0");
    identity["reference_environment"] = json!(false);
    let (_rig, binary) = install_grader_fixture(FIXTURE_LOOP, &identity);

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let server = CountingServer::start().await;
    let args = format!(
        "{} --accuracy-grader math",
        gsm8k_args(&format!("http://{}", server.address))
    );
    assert_refused_before_dispatch_with(
        &binary,
        &cache_root,
        &server,
        "grader_pin_mismatch",
        &args,
    )
    .await;
    server.stop().await;
}

/// A grader whose optional dependency failed to import must not grade with
/// degraded semantics: the shim's degraded-mode refusal fails the run before
/// any request is dispatched.
#[tokio::test(flavor = "multi_thread")]
async fn python_engine_degraded_mode_fails_closed() {
    let script = r#"
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    rid = request.get("request_id", "")
    if request.get("op") == "hello":
        print(json.dumps({"protocol_version": 1, "op": "error", "request_id": rid,
                          "code": "degraded_mode",
                          "message": "optional grader dependencies unavailable: math._HAS_SYMPY"}), flush=True)
    elif request.get("op") == "shutdown":
        print(json.dumps({"protocol_version": 1, "op": "acknowledged", "request_id": rid}), flush=True)
        break
"#;
    let (_rig, binary) = install_grader_fixture(script, &valid_identity());

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let server = CountingServer::start().await;
    assert_refused_before_dispatch(&binary, &cache_root, &server, "grader_degraded_mode").await;
    server.stop().await;
}

/// A non-CPython interpreter is outside the supported implementation gate and
/// refuses before any request is dispatched.
#[tokio::test(flavor = "multi_thread")]
async fn python_engine_unsupported_interpreter_fails_closed() {
    let mut identity = valid_identity();
    identity["python"]["implementation"] = json!("pypy");
    identity["reference_environment"] = json!(false);
    let (_rig, binary) = install_grader_fixture(FIXTURE_LOOP, &identity);

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let server = CountingServer::start().await;
    assert_refused_before_dispatch(
        &binary,
        &cache_root,
        &server,
        "grader_interpreter_unsupported",
    )
    .await;
    server.stop().await;
}

/// Pool members that disagree on identity never grade: the cross-member gate
/// refuses before any request is dispatched. The first member reports the
/// valid identity; every later member reports a different grader-source
/// digest (each identity individually valid, so only the pool-consistency
/// gate can catch it).
#[tokio::test(flavor = "multi_thread")]
async fn python_engine_inconsistent_pool_identity_fails_closed() {
    if std::thread::available_parallelism()
        .map(|width| width.get())
        .unwrap_or(1)
        < 2
    {
        eprintln!("skipping: single-core host runs a one-member pool");
        return;
    }
    let script = r#"
import fcntl, json, sys
from pathlib import Path

HERE = Path(sys.argv[0]).resolve().parent
lock = (HERE / "counter.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX)
try:
    counter = HERE / "counter"
    number = int(counter.read_text()) + 1 if counter.exists() else 1
    counter.write_text(str(number))
finally:
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
identity = json.loads((HERE / "identity.json").read_text())
if number > 1:
    identity["grader_source_sha256"] = "f" * 64
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    rid = request.get("request_id", "")
    if op == "hello":
        print(json.dumps({"protocol_version": 1, "op": "ready", "request_id": rid, "identity": identity}), flush=True)
    elif op == "shutdown":
        print(json.dumps({"protocol_version": 1, "op": "acknowledged", "request_id": rid}), flush=True)
        break
"#;
    let (_rig, binary) = install_grader_fixture(script, &valid_identity());

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let server = CountingServer::start().await;
    assert_refused_before_dispatch(
        &binary,
        &cache_root,
        &server,
        "grader_identity_inconsistent",
    )
    .await;
    server.stop().await;
}

/// A grader that raises on one item drops that item from the accuracy
/// population (the oracle record processor's semantics) and discloses the
/// count, rather than scoring it or failing the run.
#[tokio::test(flavor = "multi_thread")]
async fn python_engine_raised_items_leave_the_accuracy_population() {
    let (_rig, binary) = install_grader_fixture(FIXTURE_RAISE_LOOP, &valid_identity());

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;

    let r = h.run_env_with_binary(
        &binary,
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine python --model gpt-4 \
             --url {}/v1/chat/completions --endpoint-type chat --concurrency 1 \
             --request-count 4 --random-seed 7 --tokenizer builtin --export-level raw \
             --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        300,
    );
    assert!(
        r.success(),
        "the raised-path run must succeed: {}",
        r.stderr
    );

    // Every request still completed; the raised item left only the accuracy
    // population.
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 4, "all four requests produced raw records");

    let report = r.artifacts.native_json();
    let overall = &report["accuracy"]["summary"]["overall"];
    assert_eq!(
        overall["n"].as_u64(),
        Some(3),
        "the raised item left the population"
    );
    assert_eq!(overall["correct_count"].as_u64(), Some(3));
    let records = report["accuracy_records"]
        .as_array()
        .expect("accuracy_records present");
    assert_eq!(records.len(), 3, "the raised item is not in the records");

    let engine = &report["evaluator"]["grader_engine"];
    assert_eq!(engine["engine"].as_str(), Some("python"));
    assert_eq!(
        engine["python_pool"]["raised"].as_u64(),
        Some(1),
        "the run discloses the removed item"
    );

    let jsonl = std::fs::read_to_string(h.artifact_path().join("accuracy_export.jsonl"))
        .expect("accuracy JSONL emitted");
    let rows: Vec<Value> = jsonl
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        rows.len(),
        3,
        "the export carries only the graded population"
    );
    for row in &rows {
        assert_eq!(row["grader_engine"].as_str(), Some("python"));
    }
}

/// When every grader item is raised, all transport requests still complete but
/// the accuracy population is zero. Every summary surface must retain OVERALL
/// and the loaded task rows without inventing a zero rate.
#[tokio::test(flavor = "multi_thread")]
async fn python_engine_all_raised_items_keep_zero_filled_overall_on_every_surface() {
    let (_rig, binary) = install_grader_fixture(FIXTURE_RAISE_ALL_LOOP, &valid_identity());

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;

    let r = h.run_env_with_binary(
        &binary,
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine python --model gpt-4 \
             --url {}/v1/chat/completions --endpoint-type chat --concurrency 1 \
             --request-count 4 --random-seed 7 --tokenizer builtin --export-level raw \
             --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        300,
    );
    assert!(r.success(), "all-raised run must succeed: {}", r.stderr);
    assert_eq!(r.artifacts.raw_records().len(), 4);

    let report = r.artifacts.native_json();
    let summary = &report["accuracy"]["summary"];
    assert_eq!(summary["overall"]["n"], 0);
    assert_eq!(summary["overall"]["correct_count"], 0);
    assert_eq!(summary["overall"]["unparsed_count"], 0);
    assert!(summary["overall"]["accuracy"].is_null());
    assert!(
        report.get("accuracy_records").is_none(),
        "native-v2 omits an empty accuracy_records list"
    );
    assert_eq!(
        report["evaluator"]["grader_engine"]["python_pool"]["raised"],
        4
    );
    let per_task = summary["per_task"].as_object().unwrap();
    assert_eq!(per_task.len(), 1, "{per_task:#?}");
    let task = per_task.keys().next().unwrap();
    for rollup in per_task.values() {
        assert_eq!(rollup["n"], 0);
        assert_eq!(rollup["correct_count"], 0);
        assert_eq!(rollup["unparsed_count"], 0);
        assert!(rollup["accuracy"].is_null());
    }

    let v1 = r.artifacts.json();
    for tag in [
        "accuracy.overall".to_owned(),
        "accuracy.unparsed".to_owned(),
        format!("accuracy.task.{task}"),
        format!("accuracy.unparsed.task.{task}"),
    ] {
        assert_eq!(v1[&tag]["count"], 0, "{tag}.count");
        assert_eq!(v1[&tag]["sum"], 0, "{tag}.sum");
        assert!(v1[&tag].get("avg").is_none(), "{tag} invented a rate");
    }

    let csv = std::fs::read_to_string(r.artifacts.dir.join("accuracy_results.csv"))
        .expect("all-zero accuracy CSV");
    let rows: Vec<&str> = csv.lines().filter(|line| !line.starts_with('#')).collect();
    assert_eq!(rows.len(), 3, "{csv}");
    assert_eq!(rows[0], "task,correct,total,unparsed,accuracy");
    assert_eq!(rows[1], "OVERALL,0,0,0,");
    assert_eq!(rows[2], format!("{task},0,0,0,"));

    let summary_csv = std::fs::read_to_string(r.artifacts.dir.join("profile_export_aiperf.csv"))
        .expect("all-zero summary CSV");
    for header in [
        "Accuracy (Overall) (ratio),".to_owned(),
        "Accuracy Unparsed (Overall) (ratio),".to_owned(),
        format!("Accuracy ({task}) (ratio),"),
        format!("Accuracy Unparsed ({task}) (ratio),"),
    ] {
        assert!(
            summary_csv.lines().any(|line| line == header),
            "missing {header:?}: {summary_csv}"
        );
    }

    let console = std::fs::read_to_string(r.artifacts.dir.join("profile_export_console.txt"))
        .expect("all-zero accuracy console");
    let accuracy_pos = console
        .find("Accuracy Benchmark Results")
        .expect("all-zero accuracy table");
    for name in [task.as_str(), "OVERALL"] {
        let line = console[accuracy_pos..]
            .lines()
            .find(|line| line.contains(name))
            .unwrap_or_else(|| panic!("all-zero console {name} row: {console}"));
        let cells: Vec<&str> = line
            .split(['│', '┃'])
            .map(str::trim)
            .filter(|cell| !cell.is_empty())
            .collect();
        assert_eq!(cells, [name, "0", "0", "0", "N/A"], "{line}");
    }
    assert!(!console.contains("every accuracy response was unparsed"));
}

/// The native binary routes AIME24 grading through the grade/v1
/// pool under the closed oracle grader id `lighteval_expr` (the Lighteval
/// expression grader), and every per-record export row carries that registry
/// id. AIME24's default grader is the expression grader (oracle
/// `plugins.yaml` `lighteval_expr`; native `export_name()` on
/// `ExpressionGrader`), so no `--accuracy-grader`
/// override is passed. The scripted fixture proves the routing and labeling on
/// every host; oracle verdict equality itself is the differential harness's
/// gate.
#[tokio::test(flavor = "multi_thread")]
async fn python_engine_aime24_routes_lighteval_expr_grading() {
    let (rig, binary) = install_grader_fixture(FIXTURE_GRADER_LOG_LOOP, &valid_identity());

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_aime24_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_aime24_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(aime24_mock_config(&mock_dataset)).await;

    let r = h.run_env_with_binary(
        &binary,
        &format!(
            "--accuracy-benchmark aime24 --accuracy-grader-engine python --model gpt-4 \
             --url {}/v1/chat/completions --endpoint-type chat --concurrency 1 \
             --request-count 4 --random-seed 7 --tokenizer builtin --export-level raw \
             --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        300,
    );
    assert!(r.success(), "aime24 python-engine run failed: {}", r.stderr);

    // The evaluator block records the pool engine.
    let report = r.artifacts.native_json();
    let engine = &report["evaluator"]["grader_engine"];
    assert_eq!(engine["engine"].as_str(), Some("python"), "{engine:#?}");
    assert_eq!(
        engine["python_pool"]["oracle_revision"].as_str(),
        Some(ORACLE_REVISION)
    );

    // Every grade request on the wire named the closed expression-grader id.
    let log = std::fs::read_to_string(rig.path().join("grader-log.txt"))
        .expect("the pool must have graded through grade/v1");
    let requested: Vec<&str> = log.lines().collect();
    assert!(!requested.is_empty(), "at least one grade request");
    assert!(
        requested.iter().all(|id| *id == "lighteval_expr"),
        "every grade request must route lighteval_expr: {requested:?}"
    );

    // Per-record JSONL: the oracle plugin registry id on every row (
    // `grader_name` is the registry id, never the grader class name).
    let jsonl = std::fs::read_to_string(h.artifact_path().join("accuracy_export.jsonl"))
        .expect("accuracy JSONL emitted");
    let rows: Vec<Value> = jsonl
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 4, "every graded record exported");
    for row in &rows {
        assert_eq!(row["grader_engine"].as_str(), Some("python"), "{row:#?}");
        assert_eq!(
            row["grader_name"].as_str(),
            Some("lighteval_expr"),
            "{row:#?}"
        );
        assert_eq!(row["passed"].as_bool(), Some(true), "{row:#?}");
    }
}

/// Omitting `--accuracy-grader-engine` must select the oracle-backed pool.
/// This is the scoring witness: the real response/gold pair below is
/// correct under Python's Lighteval/SymPy grader and incorrect under the
/// bounded native grader, so a native default fails this test.
#[tokio::test(flavor = "multi_thread")]
async fn default_engine_uses_oracle_for_symbolic_latex_equivalence() {
    let (rig, binary) = install_grader_fixture(FIXTURE_SYMBOLIC_ORACLE_LOOP, &valid_identity());
    let cache_dir = tempfile::TempDir::new().unwrap();
    write_symbolic_math500_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_symbolic_math500_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(aime24_mock_config(&mock_dataset)).await;

    let r = h.run_env_with_binary(
        &binary,
        &format!(
            "--accuracy-benchmark math-500 --model gpt-4 \
             --url {}/v1/chat/completions --endpoint-type chat --concurrency 1 \
             --request-count 1 --random-seed 7 --tokenizer builtin --export-level raw \
             --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        300,
    );
    assert!(r.success(), "default-engine run failed: {}", r.stderr);

    let report = r.artifacts.native_json();
    let engine = &report["evaluator"]["grader_engine"];
    assert_eq!(engine["engine"].as_str(), Some("python"), "{engine:#?}");
    let overall = &report["accuracy"]["summary"]["overall"];
    assert_eq!(overall["n"].as_u64(), Some(1));
    assert_eq!(overall["correct_count"].as_u64(), Some(1));

    let requests: Vec<Value> = std::fs::read_to_string(rig.path().join("symbolic-requests.jsonl"))
        .expect("the default engine must send the pair to the oracle pool")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(requests.len(), 1, "one symbolic grade request");
    assert_eq!(requests[0]["grader"], "lighteval_latex");
    assert_eq!(requests[0]["items"].as_array().unwrap().len(), 1);
    assert_eq!(requests[0]["items"][0]["response"], "\\boxed{(x+1)^2}");
    assert_eq!(requests[0]["items"][0]["ground_truth"], "$x^2+2x+1$");

    let jsonl = std::fs::read_to_string(h.artifact_path().join("accuracy_export.jsonl"))
        .expect("accuracy JSONL emitted");
    let row: Value = serde_json::from_str(jsonl.trim()).unwrap();
    assert_eq!(row["grader_engine"], "python");
    assert_eq!(row["grader_name"], "lighteval_latex");
    assert_eq!(row["passed"], true);
}

// ── the default (omitted-engine) mmlu journey needs no accuracy extra ────────

/// MMLU subjects exercised by the plain-wheel journey.
const MMLU_SUBJECTS: [&str; 2] = ["abstract_algebra", "anatomy"];

fn mmlu_dev_rows() -> Vec<Value> {
    (0..3)
        .map(|i| {
            json!({
                "question": format!("Dev question {i}?"),
                "choices": ["zero", "one", "two", "three"],
                "answer": i % 4,
            })
        })
        .collect()
}

fn mmlu_test_rows() -> Vec<Value> {
    (0..2)
        .map(|i| {
            json!({
                "question": format!("Test question {i}: which option is correct?"),
                "choices": ["alpha", "beta", "gamma", "delta"],
                "answer": 1,
            })
        })
        .collect()
}

/// Cached `lighteval/mmlu` snapshot: all 57 subjects in the manifest inventory
/// (the cache layer validates the full manifest), real rows only for the two
/// exercised subjects.
fn write_mmlu_cached_dataset(dir: &Path) {
    let mmlu_dir = dir.join("mmlu");
    let mut files = Vec::new();
    for split in ["dev", "test"] {
        for subject in aiperf_workloads::accuracy::benchmarks::MMLU_SUBJECTS {
            let rows = if MMLU_SUBJECTS.contains(subject) {
                if split == "dev" {
                    mmlu_dev_rows()
                } else {
                    mmlu_test_rows()
                }
            } else {
                Vec::new()
            };
            let subject_dir = mmlu_dir.join(subject);
            std::fs::create_dir_all(&subject_dir).unwrap();
            std::fs::write(
                subject_dir.join(format!("{split}-00000-of-00001.parquet")),
                serde_json::to_string_pretty(&Value::Array(rows)).unwrap(),
            )
            .unwrap();
            files.push(json!({
                "split": split,
                "path": format!("{subject}/{split}-00000-of-00001.parquet"),
                "format": "parquet",
                "config": subject,
            }));
        }
    }
    let manifest = json!({
        "repository": "lighteval/mmlu",
        "revision": "31d46ab06e6934bb0d95f6918668716d1db6f921",
        "subset": null,
        "evaluation_splits": ["dev", "test"],
        "files": files,
    });
    std::fs::write(
        mmlu_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// The exact zero-shot prompt the native loader composes for a test row.
fn mmlu_expected_prompt(subject: &str, question: &str) -> String {
    format!(
        "The following are multiple choice questions (with answers) about {}.\n\n\
         Question: {question}\nA. alpha\nB. beta\nC. gamma\nD. delta\nAnswer:",
        subject.replace('_', " ")
    )
}

fn write_mmlu_mock_dataset(dir: &Path) -> PathBuf {
    let mut records = Vec::new();
    for subject in MMLU_SUBJECTS {
        for i in 0..2 {
            records.push(json!({
                "prompt": mmlu_expected_prompt(
                    subject,
                    &format!("Test question {i}: which option is correct?")
                ),
                "ground_truth": "B",
            }));
        }
    }
    write_jsonl(dir, "mmlu_mock.jsonl", &records)
}

/// The default (omitted-engine) `mmlu` journey on a plain wheel install.
///
/// `mmlu`'s default grader is `multiple_choice`, which uses none of the
/// accuracy pins, so the handshake must carry an empty `expected.packages`.
/// The fixture records the hello expectation and answers with a bare identity
/// (no packages installed); Rust accepts it only when the expected set is
/// empty, so this test fails if the pool ever demands the `[accuracy]` extra
/// for a grader that does not use it. The run then grades through the pool and
/// completes, proving the default journey is not refused before dispatch.
#[tokio::test(flavor = "multi_thread")]
async fn default_engine_mmlu_needs_no_accuracy_extra() {
    let (rig, binary) = install_grader_fixture(FIXTURE_PIN_SET_LOOP, &bare_identity());

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_mmlu_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_mmlu_mock_dataset(mock_dir.path());
    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        accuracy_dataset: Some(mock_dataset.to_string_lossy().into_owned()),
        accuracy_format: AccuracyFormat::Mmlu,
        accuracy_correct_rate: 1.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;

    // No `--accuracy-grader-engine`: the per-grader default must select the
    // oracle pool for `multiple_choice`.
    let r = h.run_env_with_binary(
        &binary,
        &format!(
            "--accuracy-benchmark mmlu --accuracy-tasks abstract_algebra,anatomy \
             --accuracy-n-shots 0 --model gpt-4 --url {}/v1/chat/completions \
             --endpoint-type chat --concurrency 1 --request-count 4 --random-seed 7 \
             --tokenizer builtin --export-level raw --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        300,
    );
    assert!(
        r.success(),
        "a default mmlu run must not require the accuracy extra: {}",
        r.stderr
    );

    // Every pool member's hello demanded zero pins.
    let expectations: Vec<Value> = std::fs::read_to_string(rig.path().join("hello-expected.jsonl"))
        .expect("the default journey must start the pool")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(!expectations.is_empty(), "at least one pool member");
    for expected in &expectations {
        assert_eq!(
            expected["packages"],
            json!({}),
            "a multiple_choice handshake must demand no accuracy pin: {expected:#?}"
        );
        assert_eq!(expected["implementation"], "cpython");
    }

    // The pool accepted the bare identity and graded.
    let report = r.artifacts.native_json();
    let engine = &report["evaluator"]["grader_engine"];
    assert_eq!(engine["engine"].as_str(), Some("python"), "{engine:#?}");
    assert_eq!(
        engine["python_pool"]["packages"],
        json!({}),
        "the bare install reports no installed pin"
    );
    assert_eq!(
        engine["python_pool"]["reference_environment"],
        json!(false),
        "a bare install is not the reference environment"
    );
    let overall = &report["accuracy"]["summary"]["overall"];
    assert_eq!(overall["n"].as_u64(), Some(4), "graded population");
    assert_eq!(overall["correct_count"].as_u64(), Some(4));

    // The default route is the oracle's multiple-choice grader.
    let log = std::fs::read_to_string(rig.path().join("grader-log.txt"))
        .expect("the pool must have graded through grade/v1");
    let requested: Vec<&str> = log.lines().collect();
    assert!(!requested.is_empty(), "at least one grade request");
    assert!(
        requested.iter().all(|id| *id == "multiple_choice"),
        "every grade request must route multiple_choice: {requested:?}"
    );
}

/// The default (omitted-engine) `gsm8k` journey on a plain wheel install.
///
/// `gsm8k`'s default grader is `lighteval_gsm8k`, whose oracle class is
/// pure-regex despite its plugin id, so the pool handshake must demand no
/// accuracy pin. The fixture answers with a bare identity, which Rust accepts
/// only when the expected set is empty.
#[tokio::test(flavor = "multi_thread")]
async fn default_engine_gsm8k_needs_no_accuracy_extra() {
    let (rig, binary) = install_grader_fixture(FIXTURE_PIN_SET_LOOP, &bare_identity());

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;

    let r = h.run_env_with_binary(
        &binary,
        &format!(
            "--accuracy-benchmark gsm8k --model gpt-4 --url {}/v1/chat/completions \
             --endpoint-type chat --concurrency 1 --request-count 4 --random-seed 7 \
             --tokenizer builtin --export-level raw --ui simple",
            h.mock.url
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
        300,
    );
    assert!(
        r.success(),
        "a default gsm8k run must not require the accuracy extra: {}",
        r.stderr
    );

    let expectations: Vec<Value> = std::fs::read_to_string(rig.path().join("hello-expected.jsonl"))
        .expect("the default journey must start the pool")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(!expectations.is_empty(), "at least one pool member");
    for expected in &expectations {
        assert_eq!(
            expected["packages"],
            json!({}),
            "a lighteval_gsm8k handshake must demand no accuracy pin: {expected:#?}"
        );
    }

    let report = r.artifacts.native_json();
    let engine = &report["evaluator"]["grader_engine"];
    assert_eq!(engine["engine"].as_str(), Some("python"), "{engine:#?}");
    assert_eq!(engine["python_pool"]["packages"], json!({}));
    let log = std::fs::read_to_string(rig.path().join("grader-log.txt"))
        .expect("the pool must have graded through grade/v1");
    let requested: Vec<&str> = log.lines().collect();
    assert!(!requested.is_empty(), "at least one grade request");
    assert!(
        requested.iter().all(|id| *id == "lighteval_gsm8k"),
        "every grade request must route lighteval_gsm8k: {requested:?}"
    );
}

/// Compute a relative path without resolving the target interpreter's links.
fn relative_from(cwd: &Path, target: &Path) -> PathBuf {
    let cwd_parts: Vec<_> = cwd.components().collect();
    let target_parts: Vec<_> = target.components().collect();
    let shared = cwd_parts
        .iter()
        .zip(&target_parts)
        .take_while(|(left, right)| left == right)
        .count();
    let mut relative = PathBuf::new();
    for _ in shared..cwd_parts.len() {
        relative.push("..");
    }
    for component in &target_parts[shared..] {
        relative.push(component.as_os_str());
    }
    relative
}

/// An explicit relative interpreter is inherited by two worker groups and must
/// remain launchable after every pool member enters its fresh private workdir.
#[tokio::test(flavor = "multi_thread")]
async fn default_engine_gsm8k_relative_interpreter_survives_distributed_private_workdirs() {
    let (rig, binary) = install_grader_fixture(FIXTURE_PIN_SET_LOOP, &bare_identity());
    let invoking_cwd = std::env::current_dir().expect("invoking process cwd");
    let override_python = rig.path().join("override-python");
    std::fs::rename(rig.path().join("python"), &override_python)
        .expect("move the valid override away from the default sibling");
    let launch_witness = rig.path().join("launch-witness.tsv");
    std::fs::write(
        &override_python,
        format!(
            "#!/bin/sh\nrole=other\nif /bin/ps -p \"$PPID\" -o command= | /usr/bin/grep -q -- '--worker-group'; then role=worker-group; fi\nprintf '%s\\t%s\\t%s\\n' \"$0\" \"$(pwd -P)\" \"$role\" >> '{}'\nexec /usr/bin/python3 '{}'\n",
            launch_witness.display(),
            rig.path().join("grader_fixture.py").display(),
        ),
    )
    .expect("record each group's exact interpreter and private launch CWD");
    assert!(
        !rig.path().join("python").exists(),
        "the default sibling must be unusable in both worker groups"
    );
    let relative_override = relative_from(&invoking_cwd, &override_python)
        .to_string_lossy()
        .into_owned();
    assert!(Path::new(&relative_override).is_relative());
    let expected_interpreter = invoking_cwd.join(&relative_override);

    let cache_dir = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_dataset(cache_dir.path());
    let cache_root = cache_dir.path().to_string_lossy().into_owned();
    let mock_dir = tempfile::TempDir::new().unwrap();
    let mock_dataset = write_gsm8k_mock_dataset(mock_dir.path());
    let h = AIPerfHarness::new_with(gsm8k_mock_config(&mock_dataset)).await;
    let config = cache_dir.path().join("relative-interpreter.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  models: [gpt-4]\n  endpoint:\n    urls: [\"{}\"]\n    type: chat\n    streaming: true\n  dataset:\n    type: synthetic\n    entries: 4\n    prompts:\n      isl: 8\n      osl: 8\n  accuracy:\n    benchmark: gsm8k\n  phases:\n    - name: profiling\n      type: concurrency\n      requests: 4\n      concurrency: 2\nruntime:\n  workers: 2\n  workers_min: 1\n  worker_groups: 2\n  dispatch: centralized\n  ui: none\n",
            h.mock.url,
        ),
    )
    .unwrap();

    let r = h.run_env_with_binary(
        &binary,
        &format!(
            "--config {} --random-seed 7 --tokenizer builtin --export-level raw",
            config.display()
        ),
        &[
            ("AIPERF_ACCURACY_DATASET_DIR", cache_root.as_str()),
            ("AIPERF_ACCURACY_PYTHON", relative_override.as_str()),
        ],
        600,
    );
    assert!(
        r.success(),
        "relative interpreter failed through distributed private workdirs:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 4, "distributed inference record custody");
    let ordinals: std::collections::BTreeSet<_> = records
        .iter()
        .map(|record| {
            record["metadata"]["global_dispatch_index"]
                .as_u64()
                .unwrap()
        })
        .collect();
    assert_eq!(ordinals, (0..4).collect(), "unique global credits");
    let report = r.artifacts.native_json();
    assert_eq!(
        report["evaluator"]["python_executable"].as_str(),
        expected_interpreter.to_str(),
        "the merged evaluator must retain the exact rebased override spelling"
    );
    let engine = &report["evaluator"]["grader_engine"];
    assert_eq!(engine["engine"].as_str(), Some("python"), "{engine:#?}");
    assert_eq!(engine["python_pool"]["packages"], json!({}));
    assert_eq!(report["accuracy"]["summary"]["overall"]["n"], 4);
    assert_eq!(report["accuracy"]["summary"]["overall"]["correct_count"], 4);

    // The merged evaluator identity intentionally keeps one group's executable
    // spelling, so it cannot prove what either group actually launched. The
    // wrapper records the real argv[0], private CWD, and a sanitized parent-role
    // witness before exec. Parent preparation may start a pool too, so role
    // selection uses the parent's --worker-group argv rather than assuming every
    // pool-owning PID is a worker. This does not alter the helper's cleared env.
    // PrivateWorkdir names every member directory `aiperf-grader-PID-ordinal`.
    let launches = std::fs::read_to_string(&launch_witness)
        .expect("both worker groups must leave launch witnesses");
    let mut groups = std::collections::BTreeMap::<u32, Vec<(String, String)>>::new();
    let mut unique_cwds = std::collections::BTreeSet::new();
    for (line, row) in launches.lines().enumerate() {
        let fields: Vec<_> = row.split('\t').collect();
        let [interpreter, cwd, role] = fields.as_slice() else {
            panic!(
                "launch row {} lacks interpreter/CWD/role: {row:?}",
                line + 1
            );
        };
        assert!(
            matches!(*role, "worker-group" | "other"),
            "unknown parent role in launch row: {row:?}"
        );
        assert_eq!(
            Path::new(interpreter),
            expected_interpreter,
            "worker launch used a fallback instead of the exact rebased override: {row:?}"
        );
        assert!(
            unique_cwds.insert(cwd.to_owned()),
            "each pool member must enter a fresh private workdir: {row:?}"
        );
        let directory = Path::new(cwd)
            .file_name()
            .and_then(|name| name.to_str())
            .expect("private grader CWD name");
        let (pid, ordinal) = directory
            .strip_prefix("aiperf-grader-")
            .and_then(|suffix| suffix.split_once('-'))
            .unwrap_or_else(|| panic!("launch CWD is not a private grader workdir: {cwd}"));
        let pid = pid.parse::<u32>().expect("worker-group PID in grader CWD");
        assert_ne!(pid, std::process::id(), "pool must run in a worker child");
        assert!(ordinal.parse::<u64>().is_ok(), "member ordinal: {cwd}");
        if *role == "worker-group" {
            groups
                .entry(pid)
                .or_default()
                .push((interpreter.to_string(), cwd.to_string()));
        }
    }
    assert_eq!(
        groups.len(),
        2,
        "both worker-group processes must launch their own override pool: {groups:#?}"
    );
    assert!(groups.values().all(|group| !group.is_empty()));
    assert_eq!(
        groups.values().map(Vec::len).sum::<usize>() as u64,
        engine["python_pool"]["pool_size"]
            .as_u64()
            .expect("summed distributed pool size"),
        "worker-group launch witnesses must account for every merged pool slot"
    );

    let exported = std::fs::read_to_string(r.artifacts.dir.join("accuracy_export.jsonl"))
        .expect("accuracy JSONL emitted");
    let rows: Vec<Value> = exported
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|row| row["grader_engine"] == "python"));
    assert!(rows.iter().all(|row| row["passed"] == true));

    let expectations = std::fs::read_to_string(rig.path().join("hello-expected.jsonl"))
        .expect("the inherited relative override must start the pool");
    assert!(!expectations.is_empty());
    for expected in expectations
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
    {
        assert_eq!(expected["packages"], json!({}));
    }
    let log = std::fs::read_to_string(rig.path().join("grader-log.txt"))
        .expect("the pool must grade through private workdirs");
    assert!(!log.is_empty());
    assert!(log.lines().all(|id| id == "lighteval_gsm8k"), "{log}");
}
