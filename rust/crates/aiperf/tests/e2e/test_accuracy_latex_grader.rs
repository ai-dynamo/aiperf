// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary end-to-end coverage of the `lighteval_latex` grader
//! (the MATH-500 `latex_gold_metric` configuration of Lighteval's extractive
//! match).
//!
//! The Python oracle (`aiperf.accuracy.graders.lighteval_grader:LightevalLatexGrader`,
//! pinned revision `62510dc2b2d86a2d7a07be1a4eacdefb03369f89`) grades with
//! Lighteval 0.13.0 `MultilingualExtractiveMatchMetric`: gold extracted with
//! `LatexExtractionConfig()`, prediction with `(ExprExtractionConfig(),
//! LatexExtractionConfig(boxed_match_priority=0))`, `aggregation_function=max`,
//! and a 0.5 correctness threshold on the returned score.
//!
//! The native engine is a bounded approximation that never claims oracle
//! comparability; the `python` engine runs the oracle grader verbatim. These
//! tests pin, through the native binary, the cases where the native
//! `LatexGrader` is proven equal to the oracle's recorded verdicts, plus the
//! registry wiring (`math-500` default grader `latex`, alias
//! `lighteval_latex`) and the per-record export surfaces.
//!
//! Library-level coverage of the full pinned corpora (29 full-field
//! LaTeX rows in the shared math-grading oracle fixture, 19 rows, 1,068
//! MATH-500 rows, the realistic-shape and adjudicated-witness corpora) lives in
//! the `aiperf_results` accuracy-grader integration suite; the two
//! witnessed oracle-true/native-false full-field divergences of the contracts
//! fixture (`latex-delimited`, `control-latex-symbolic-residual`) are
//! adjudicated there and are not re-asserted here. The verdict corpora carry
//! their own per-suite adjudication lists, and the adjudicated
//! witness corpus asserts the adjudicated verdict rather than the oracle's.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::path::Path;

// Capture provenance, independent of the live grader protocol identity.
const FIXTURE_CAPTURE_REVISION: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";

/// MATH-500 cache snapshot: `<root>/math-500/manifest.json` plus the decoded
/// `test.jsonl` rows, matching the source manifest of `HuggingFaceH4/MATH-500`
/// (the `aiperf_workloads` accuracy dataset source manifest). Gold answers go in the
/// `solution` field, exactly as the real dataset carries them; the
/// `lighteval_latex` grader extracts the boxed answer at grade time.
fn write_math500_cached_rows(dir: &Path, rows: &[Value]) {
    let math_dir = dir.join("math-500");
    std::fs::create_dir_all(&math_dir).unwrap();
    std::fs::write(
        math_dir.join("test.jsonl"),
        serde_json::to_string_pretty(rows).unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "repository": "HuggingFaceH4/MATH-500",
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "subset": null,
        "evaluation_splits": ["test"],
        "files": [{
            "split": "test",
            "path": "test.jsonl",
            "format": "jsonl",
            "config": null,
        }],
    });
    std::fs::write(
        math_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

/// One cached MATH-500 problem whose `solution` is the case's gold text.
fn math500_row(gold: &str) -> Value {
    json!({
        "problem": "What is the answer?",
        "solution": gold,
    })
}

/// Serve `response` byte-for-byte for every chat completion, then grade the
/// single captured record natively on the cached one-problem MATH-500 dataset.
/// `grader_arg` adds an explicit `--accuracy-grader` override when set.
///
/// Returns the harness with the result: the artifact root lives in the
/// harness's temporary directory, so the caller must hold the harness alive
/// while reading report/export artifacts.
async fn run_latex_case(
    id: &str,
    response: &str,
    gold: &str,
    grader_arg: Option<&str>,
) -> (AIPerfHarness, RunResult) {
    let cache = tempfile::TempDir::new().unwrap();
    write_math500_cached_rows(cache.path(), &[math500_row(gold)]);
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
            "--accuracy-benchmark math-500 {grader_flag}--accuracy-grader-engine native --accuracy-verbose \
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
    (h, r)
}

/// Full-field record/export assertions for one graded case whose oracle
/// `result` is pinned in the fixture.
fn assert_latex_case(r: &RunResult, id: &str, response: &str, expected: &Value) {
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
    assert_eq!(records[0]["task"], "math_500", "{id}");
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
    assert_eq!(row["explanation"], expected["reasoning"], "{id}");
    assert_eq!(row["passed"], expected["correct"], "{id}");
    assert_eq!(row["unparsed"], expected["unparsed"], "{id}");
    assert_eq!(row["confidence"], expected["confidence"], "{id}");
    assert_eq!(row["model_output"], response, "{id}");
    // The export names the oracle plugin registry id, never the class name.
    assert_eq!(row["grader_name"], "lighteval_latex", "{id}");
    assert_eq!(row["grader_engine"], "native", "{id}");
    assert_eq!(row["task"], "math_500", "{id}");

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
             math_500,{correct},{n},{unparsed},{accuracy:.4}\r\n",
            correct = usize::from(correct),
            n = 1,
            unparsed = usize::from(expected["unparsed"].as_bool().unwrap()),
            accuracy = if correct { 1.0 } else { 0.0 },
        ),
        "{id}"
    );
}

/// The MATH-500 default-grader wiring (`latex`, the native `LatexGrader`)
/// reproduces the pinned oracle `GradingResult` field-for-field through the
/// native binary: report record, per-record JSONL (oracle plugin id
/// `lighteval_latex`), and the disclosed CSV.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_math500_latex_grader_oracle_results() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../contracts/math_grading_oracle.json"
    ))
    .unwrap();
    assert_eq!(fixture["oracle_revision"], FIXTURE_CAPTURE_REVISION);
    // Full-field equality cases from the pinned contracts fixture. The two
    // witnessed oracle-true/native-false divergences of the LaTeX grader
    // (`latex-delimited`, `control-latex-symbolic-residual`) are adjudicated
    // in the `aiperf_results` accuracy-grader integration suite and
    // are deliberately not asserted as equal here.
    for id in [
        "latex-root3",                    // \sqrt[3]{8} == 2
        "latex-scalar-control",           // 42 == 42
        "latex-delimiter-control",        // [1,2] vs [1,2] (bare-list gold)
        "control-latex-addition",         // 2+3 == 5
        "control-latex-rational",         // 1/3 == 2/6
        "control-latex-explicit-percent", // 42% == 0.42
        "control-latex-interval-control", // [1,2] == $[1,2]$
        "latex-percent-alias",            // 0.42 != gold 42
        "control-latex-empty",            // \boxed{} vs $$
        "control-latex-malformed",        // \boxed{\frac{1}{} unparseable
    ] {
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["id"] == id)
            .unwrap();
        assert_eq!(case["grader"], "latex", "{id}");
        let response = case["response"].as_str().unwrap();
        let gold = case["ground_truth"].as_str().unwrap();
        // The benchmark's default grader (no --accuracy-grader override) must
        // be the latex grader for math-500.
        let (_h, r) = run_latex_case(id, response, gold, None).await;
        assert_latex_case(&r, id, response, &case["result"]);
    }
}

/// Real MATH-500 solution texts as gold: the grader extracts the boxed answer
/// above trailing LaTeX environments and matches the pinned oracle verdict
/// through the native binary (`gold/oracle_math500.json.zst`, 1,068-row corpus at
/// the library level).
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_math500_real_solution_verdicts() {
    let fixture: Value = serde_json::from_str(&crate::fixture_archive::decode_str(include_bytes!(
        "../../../results/tests/accuracy_graders/gold/oracle_math500.json.zst"
    )))
    .unwrap();
    assert_eq!(fixture["oracle_revision"], FIXTURE_CAPTURE_REVISION);
    assert_eq!(fixture["cases"].as_array().unwrap().len(), 1068);
    for id in ["m500-exact-0", "m500-wrong-0"] {
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["id"] == id)
            .unwrap();
        assert_eq!(case["grader"], "latex", "{id}");
        let response = case["response"].as_str().unwrap();
        let gold = case["ground_truth"].as_str().unwrap();
        let (_h, r) = run_latex_case(id, response, gold, None).await;
        let report = r.artifacts.native_json();
        let records = report["accuracy_records"].as_array().unwrap();
        assert_eq!(records.len(), 1, "{id}");
        assert_eq!(records[0]["result"]["correct"], case["correct"], "{id}");
        assert_eq!(records[0]["result"]["unparsed"], false, "{id}");
        let jsonl = std::fs::read_to_string(r.artifacts.dir.join("accuracy_export.jsonl"))
            .unwrap_or_else(|error| panic!("{id}: missing accuracy JSONL: {error}"));
        let exported: Vec<Value> = jsonl
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(exported.len(), 1, "{id}");
        assert_eq!(exported[0]["passed"], case["correct"], "{id}");
        assert_eq!(exported[0]["expected"], gold, "{id}");
        assert_eq!(exported[0]["grader_name"], "lighteval_latex", "{id}");
    }
}

/// The oracle plugin registry id `lighteval_latex`
/// (in the Python oracle's plugin registry) resolves through the native registry as
/// an alias of the `latex` grader
/// (the `aiperf_engine` accuracy registry).
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_latex_grader_accepts_oracle_plugin_alias() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../contracts/math_grading_oracle.json"
    ))
    .unwrap();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["id"] == "control-latex-rational")
        .unwrap();
    let response = case["response"].as_str().unwrap();
    let gold = case["ground_truth"].as_str().unwrap();
    let (_h, r) = run_latex_case(
        "lighteval_latex-alias",
        response,
        gold,
        Some("lighteval_latex"),
    )
    .await;
    assert_latex_case(&r, "lighteval_latex-alias", response, &case["result"]);
}
