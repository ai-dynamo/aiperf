// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary end-to-end coverage of the GSM8K benchmark with its
//! `gsm8k` grader (the lighteval `quasi_exact_match_gsm8k` port).
//!
//! The Python oracle (`aiperf.accuracy.benchmarks.gsm8k:GSM8KBenchmark` and
//! `aiperf.accuracy.graders.gsm8k_grader:LightevalGSM8KGrader`, the `gsm8k`
//! benchmark's default grader `lighteval_gsm8k` in
//! `src/aiperf/plugin/plugins.yaml`, pinned revision
//! `62510dc2b2d86a2d7a07be1a4eacdefb03369f89`) loads `openai/gsm8k` (`main`,
//! test split), prompts `Question: {question}\nAnswer:`, keeps the raw
//! `answer` field (ending `#### <number>`) as gold, and grades with
//! marker-first gold extraction, marker-then-last-number prediction extraction
//! (flagging the fallback `unparsed`), and numeric compare at abs_tol 1e-6 with
//! a string-equality fallback.
//!
//! The native engine is a bounded approximation that never claims oracle
//! comparability; the `python` engine runs the oracle grader verbatim. These
//! tests pin, through the native binary, the cases where the native
//! `Gsm8kGrader` agrees field-for-field with the oracle's recorded
//! `GradingResult`s, the
//! registry wiring (`gsm8k` default grader `gsm8k`, exported under the oracle
//! plugin id `lighteval_gsm8k`), the per-record export surfaces, and the
//! adjudicated overflow divergence: the pinned oracle's
//! `math.isclose(+inf, +inf)` credits two distinct 400-digit answers
//! (re-captured at the pin for this record), while the native grader compares
//! canonical decimal text on float overflow and scores them unequal.
//!
//! Library-level full-field agreement over the pinned nine-case gsm8k corpus
//! lives in
//! the `aiperf-results` accuracy-grader integration suite (`oracle_adversarial.rs`)
//! (`matches_pinned_python_adversarial_results`); pool-wire parity is the
//! differential harness.
//! Pipeline-level native coverage (all-correct mock runs, sharded merge,
//! seeded splits, the `lighteval_gsm8k` alias override, verbose reporting) is
//! in `test_accuracy_native.rs`. The ninth pinned case,
//! `gsm8k-empty`, is graded at the library level only: an all-empty run fails
//! under the recorded terminal policy (its export custody is pinned by
//! `test_accuracy_native.rs::native_accuracy_jsonl_mixed_empty_error_and_cancelled_channels`),
//! so it cannot ride the single-request success harness below.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::path::Path;

// Capture provenance, independent of the live grader protocol identity.
const FIXTURE_CAPTURE_REVISION: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";

/// GSM8K cache snapshot: `<root>/gsm8k/manifest.json` plus the decoded test
/// rows, matching the source manifest of `openai/gsm8k`
/// (`aiperf_workloads::accuracy::dataset`). Gold answers go in the
/// `answer` field, exactly as the real dataset carries them (reasoning text
/// before the `####` marker).
fn write_gsm8k_cached_rows(dir: &Path, rows: &[Value]) {
    let gsm8k_dir = dir.join("gsm8k");
    let path = gsm8k_dir.join("main/test-00000-of-00001.parquet");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(rows).unwrap()).unwrap();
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

/// One cached GSM8K problem whose `answer` is the case's gold text.
fn gsm8k_row(gold: &str) -> Value {
    json!({
        "question": "What is the answer?",
        "answer": gold,
    })
}

/// Serve `response` byte-for-byte for every chat completion, then grade the
/// single captured record natively on the cached one-problem GSM8K dataset.
/// `grader_arg` adds an explicit `--accuracy-grader` override when set.
///
/// The harness is returned alongside the result: it owns the artifact
/// `TempDir`, so dropping it at the end of this helper would delete the
/// artifacts the caller is about to read.
async fn run_gsm8k_case(
    id: &str,
    response: &str,
    gold: &str,
    grader_arg: Option<&str>,
) -> (RunResult, AIPerfHarness) {
    let cache = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_rows(cache.path(), &[gsm8k_row(gold)]);
    let cache_root = cache.path().to_string_lossy().into_owned();
    // Serve the oracle bytes directly so the response reaches the native
    // transport and grader unchanged.
    let response = response.to_owned();
    let router = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let response = response.clone();
            async move {
                axum::Json(json!({
                    "id": "oracle-grading-response",
                    "object": "chat.completion",
                    "model": "gpt-4",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": response}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let h = AIPerfHarness::new().await;
    let grader_flag = grader_arg
        .map(|grader| format!("--accuracy-grader {grader} "))
        .unwrap_or_default();
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k {grader_flag}--accuracy-grader-engine native --accuracy-verbose \
             --model gpt-4 --url http://{address}/v1/chat/completions --endpoint-type chat --concurrency 1 \
             --request-count 1 --random-seed 7 --tokenizer builtin --export-level raw --export-outputs-json --ui simple",
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    server.abort();
    if let Err(error) = server.await {
        assert!(
            error.is_cancelled(),
            "{id}: HTTP fixture task failed: {error}"
        );
    }
    assert!(r.success(), "{id}: stderr={}", r.stderr);
    // Fail with the run's own output when the report is missing; the bare
    // artifact-read panic hides the subprocess's diagnostics.
    let report_path = r.artifacts.dir.join("aiperf-v2.json");
    if !report_path.exists() {
        let entries: Vec<String> = std::fs::read_dir(&r.artifacts.dir)
            .map(|dir| {
                dir.filter_map(|entry| entry.ok())
                    .map(|entry| entry.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        panic!(
            "{id}: missing aiperf-v2.json after a successful run\nstdout:\n{}\nstderr:\n{}\nartifact entries: {entries:?}",
            r.stdout, r.stderr
        );
    }
    (r, h)
}

/// Full-field record/export assertions for one graded case whose oracle
/// `result` is pinned in the fixture.
fn assert_gsm8k_case(r: &RunResult, id: &str, response: &str, expected: &Value) {
    let report = r.artifacts.native_json();
    let records = report["accuracy_records"].as_array().unwrap();
    assert_eq!(records.len(), 1, "{id}");
    let mut expected_result = expected.clone();
    // The dedicated gold field is omitted from the report record; the export
    // row carries it as `expected` (checked below).
    expected_result
        .as_object_mut()
        .unwrap()
        .remove("ground_truth");
    assert_eq!(records[0]["result"], expected_result, "{id}");
    assert_eq!(records[0]["task"], "gsm8k", "{id}");
    // The native engine identity never claims an oracle environment.
    assert_eq!(report["evaluator"]["python_version"], "none", "{id}");
    assert_eq!(
        report["evaluator"]["grader_engine"]["engine"].as_str(),
        Some("native"),
        "{id}"
    );

    let jsonl = std::fs::read_to_string(r.artifacts.dir.join("accuracy_export.jsonl"))
        .unwrap_or_else(|error| panic!("{id}: missing accuracy JSONL: {error}"));
    let exported: Vec<Value> = jsonl
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(exported.len(), 1, "{id}");
    let row = &exported[0];
    assert_eq!(row["expected"], expected["ground_truth"], "{id}");
    assert_eq!(row["actual"], expected["extracted"], "{id}");
    assert_eq!(row["explanation"], expected_result["reasoning"], "{id}");
    assert_eq!(row["passed"], expected["correct"], "{id}");
    assert_eq!(row["unparsed"], expected["unparsed"], "{id}");
    assert_eq!(row["confidence"], expected["confidence"], "{id}");
    assert_eq!(row["model_output"], response, "{id}");
    // The export names the oracle plugin registry id, never the native grader
    // name or the class name.
    assert_eq!(row["grader_name"], "lighteval_gsm8k", "{id}");
    assert_eq!(row["grader_engine"], "native", "{id}");
    assert_eq!(row["task"], "gsm8k", "{id}");

    // The CSV header region carries the fixed not-comparable-with-Python-AIPerf
    // disclosure.
    let csv = std::fs::read_to_string(r.artifacts.dir.join("accuracy_results.csv"))
        .unwrap_or_else(|error| panic!("{id}: accuracy CSV must be emitted: {error}"));
    let correct = expected["correct"].as_bool().unwrap();
    assert_eq!(
        csv,
        format!(
            "# grader_engine: native\r\n\
             # graded by native engine; not comparable with Python AIPerf\r\n\
             task,correct,total,unparsed,accuracy\r\n\
             OVERALL,{correct},{n},{unparsed},{accuracy:.4}\r\n\
             gsm8k,{correct},{n},{unparsed},{accuracy:.4}\r\n",
            correct = usize::from(correct),
            n = 1,
            unparsed = usize::from(expected["unparsed"].as_bool().unwrap()),
            accuracy = if correct { 1.0 } else { 0.0 },
        ),
        "{id}"
    );
}

/// The GSM8K default-grader wiring (`gsm8k`, the native `Gsm8kGrader`, exported
/// as the oracle plugin id `lighteval_gsm8k`) reproduces the pinned oracle
/// `GradingResult` field-for-field through the native binary: report record,
/// per-record JSONL, and the disclosed CSV. Cases span the extraction
/// priorities (canonical `####` marker, comma-stripped thousands, chat
/// last-number fallback, marker-less gold) and the comparison modes (numeric
/// tolerance, non-numeric string equality, float-saturating identical
/// infinities, opposite-sign infinities) in the pinned nine-case gsm8k corpus
/// (the ninth, `gsm8k-empty`, is library-pinned; see the module header) —
/// every row re-derived live against the pinned oracle during adjudication and
/// matching the fixture byte-for-byte.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_gsm8k_grader_oracle_results() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../results/tests/accuracy_graders/gold/oracle_adversarial.json"
    ))
    .unwrap();
    assert_eq!(fixture["oracle_revision"], FIXTURE_CAPTURE_REVISION);
    for id in [
        "gsm8k-canonical",         // #### 24.0 == #### 24
        "gsm8k-comma",             // #### 1,234 == #### 1234
        "gsm8k-fallback",          // "The answer is 24." == #### 24 (unparsed)
        "gsm8k-gold-invalid",      // marker-less gold -> [invalid] gold, not correct
        "gsm8k-string-fallback",   // #### 1.2.3 == #### 1.2.3 (string equality)
        "gsm8k-tolerance",         // #### 0.0000001 == #### 0 (abs_tol 1e-6)
        "gsm8k-infinity",          // identical 400-digit answers, both +inf
        "gsm8k-opposite-infinity", // +inf pred vs -inf gold
    ] {
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["id"] == id)
            .unwrap();
        assert_eq!(case["grader"], "gsm8k", "{id}");
        let response = case["response"].as_str().unwrap();
        let gold = case["ground_truth"].as_str().unwrap();
        // The benchmark's default grader (no --accuracy-grader override) must
        // be the gsm8k grader for gsm8k.
        let (r, _harness) = run_gsm8k_case(id, response, gold, None).await;
        assert_gsm8k_case(&r, id, response, &case["result"]);
    }
}

/// Adjudicated divergence, pinned through the native binary: the
/// oracle's `math.isclose(float(gold), float(pred), abs_tol=1e-6)` saturates
/// both 400-digit answers to `+inf` and credits them (oracle verdict
/// `correct=true`, re-captured from the pinned oracle), while the
/// native grader compares canonical decimal text on float overflow and scores
/// the distinct answers false. The same-value control (leading zeros and a
/// trailing `.00`) must stay correct on both sides: canonical decimal
/// comparison ignores only leading integer and trailing fraction zeros.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_gsm8k_distinct_overflow_divergence() {
    let gold = format!("#### {}", "1".repeat(400));
    // Oracle: correct=true (the isclose(+inf, +inf) false positive).
    // Native must not credit a different 400-digit number.
    let different = format!("#### {}", "2".repeat(400));
    let (r, _harness) = run_gsm8k_case("gsm8k-distinct-overflow", &different, &gold, None).await;
    let report = r.artifacts.native_json();
    let records = report["accuracy_records"].as_array().unwrap();
    assert_eq!(records.len(), 1, "gsm8k-distinct-overflow");
    assert_eq!(
        records[0]["result"]["correct"], false,
        "gsm8k-distinct-overflow: distinct overflowed answers are not equal \
         (the pinned oracle credits them)"
    );
    assert_eq!(records[0]["result"]["unparsed"], false);
    assert_eq!(records[0]["result"]["confidence"], 0.0);

    // Control: the same value with leading zeros and a trailing fraction must
    // remain correct — the overflow path is not a blanket mismatch.
    let same_value = format!("#### 00{}.00", "1".repeat(400));
    let (r, _harness) = run_gsm8k_case("gsm8k-overflow-same-value", &same_value, &gold, None).await;
    let report = r.artifacts.native_json();
    let records = report["accuracy_records"].as_array().unwrap();
    assert_eq!(records.len(), 1, "gsm8k-overflow-same-value");
    assert_eq!(
        records[0]["result"]["correct"], true,
        "gsm8k-overflow-same-value: canonical decimal equality holds"
    );
    assert_eq!(records[0]["result"]["unparsed"], false);
}

/// An explicit `--accuracy-grader gsm8k` selection names the native registry
/// id, exports the oracle plugin registry id `lighteval_gsm8k`, and produces
/// the identical pinned result as the benchmark default wiring. (The
/// `lighteval_gsm8k` alias override is pinned by
/// `test_accuracy_native.rs::native_accuracy_gsm8k_explicit_grader`.)
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_gsm8k_explicit_grader_matches_default() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../results/tests/accuracy_graders/gold/oracle_adversarial.json"
    ))
    .unwrap();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["id"] == "gsm8k-comma")
        .unwrap();
    let response = case["response"].as_str().unwrap();
    let gold = case["ground_truth"].as_str().unwrap();
    let (r, _harness) =
        run_gsm8k_case("gsm8k-explicit-selection", response, gold, Some("gsm8k")).await;
    assert_gsm8k_case(&r, "gsm8k-explicit-selection", response, &case["result"]);
}

/// The gsm8k request wire carries no `stop` sequences, matching the
/// pinned oracle (62510dc2b: it sets only `metadata["generation_size"]`, and
/// `stop` is emitted only from that metadata). The grading fixtures above
/// accept no request body, so this test uses a body-recording fixture to pin
/// the exact request fields the native transport sends.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_gsm8k_wire_sends_no_stop_sequences() {
    let cache = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_rows(cache.path(), &[gsm8k_row("Forty-two.\n#### 42")]);
    let cache_root = cache.path().to_string_lossy().into_owned();

    // Record every request body the run sends, then answer with a correct
    // gsm8k-shaped completion so the run succeeds end to end.
    let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let recorded = std::sync::Arc::clone(&bodies);
    let router = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |axum::Json(request): axum::Json<Value>| {
            let recorded = std::sync::Arc::clone(&recorded);
            async move {
                recorded.lock().unwrap().push(request);
                axum::Json(json!({
                    "id": "wire-observation-response",
                    "object": "chat.completion",
                    "model": "gpt-4",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Forty-two.\n#### 42"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native \
             --model gpt-4 --url http://{address}/v1/chat/completions --endpoint-type chat \
             --concurrency 1 --request-count 1 --random-seed 7 --tokenizer builtin \
             --export-level raw --ui simple",
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    server.abort();
    assert!(r.success(), "stderr: {}", r.stderr);

    let bodies = bodies.lock().unwrap();
    assert_eq!(
        bodies.len(),
        1,
        "request-count 1 must produce exactly one inference request"
    );
    let request = &bodies[0];
    assert!(
        request.get("stop").is_none(),
        "the gsm8k wire carries no stop sequences (oracle parity):\n{request}"
    );
    assert_eq!(
        request["messages"][0]["content"].as_str().unwrap(),
        "Question: What is the answer?\nAnswer:",
        "the gsm8k prompt shape on the wire"
    );
}
