// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary end-to-end coverage of the `math` grader (the
//! trt-llm/Hendrycks-style answer extraction and equivalence pipeline).
//!
//! The Python oracle (`aiperf.accuracy.graders.math:MathGrader`, registered as
//! grader id `math` in `src/aiperf/plugin/plugins.yaml` and the default grader
//! of the `aime` benchmark, pinned revision
//! `62510dc2b2d86a2d7a07be1a4eacdefb03369f89`) extracts the last `\boxed{}`,
//! then the last "the answer is X" phrase, then the last number; it normalizes
//! both sides with `strip_string` and compares with `math_equal` (lowercase
//! equality, choice-prefix unwrap, comma-list compare, terminal numeric
//! percent variants, brace/paren strip, equation rewrites, then SymPy +
//! latex2sympy2-extended symbolic equivalence at abs_tol 1e-4).
//!
//! The native engine is a bounded approximation that never claims oracle
//! comparability; the `python` engine runs the oracle grader verbatim. These
//! tests pin, through the native binary, the cases where the native
//! `MathGrader` is proven equal to the oracle's recorded `GradingResult`s, the
//! registry wiring (`aime` default grader `math`, the oracle plugin id), the
//! per-record export surfaces, and the adjudicated native grading divergences: each pinned
//! divergence asserts the native verdict and
//! restates the recorded oracle verdict so the disagreement is deliberate.
//!
//! Library-level parity over the full pinned corpora (74 full-field math rows
//! in the contracts fixture `math_grading_oracle.json`, the 78-row adversarial corpus, the
//! 131-row corpus, 2,797 realistic-shape rows, and 7,600 adjudicated
//! witnesses) lives in the results crate's gold `oracle_adversarial.json` fixture.
//! One witnessed oracle-true/native-false contracts-fixture divergence is
//! recorded there and not re-asserted here: `control-math-empty` is the
//! *pending* empty-normalization decision — pinned as observed native
//! policy, not adjudicated. `control-math-symbolic-residual` is not a
//! divergence: the bounded exact algebraic fragment proves it natively, so it
//! is asserted in the equality loop below.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::path::Path;

// Capture provenance, independent of the live grader protocol identity.
const FIXTURE_CAPTURE_REVISION: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";

/// AIME cache snapshot: `<root>/aime/manifest.json` plus the decoded train
/// rows, matching the source manifest of `Maxwell-Jia/AIME_2024`
/// (the workloads crate's accuracy dataset source manifest). Gold answers go in the
/// `Answer` field, exactly as the real dataset carries them.
fn write_aime_cached_rows(dir: &Path, rows: &[Value]) {
    let aime_dir = dir.join("aime");
    std::fs::create_dir_all(&aime_dir).unwrap();
    std::fs::write(
        aime_dir.join("aime_2024_problems.parquet"),
        serde_json::to_string_pretty(rows).unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "repository": "Maxwell-Jia/AIME_2024",
        "revision": "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
        "subset": null,
        "evaluation_splits": ["train"],
        "files": [{
            "split": "train",
            "path": "aime_2024_problems.parquet",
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

/// One cached AIME problem whose `Answer` is the case's gold text.
fn aime_row(gold: &str) -> Value {
    json!({
        "Problem": "What is the answer?",
        "Answer": gold,
    })
}

/// Serve `response` byte-for-byte for every chat completion, then grade the
/// single captured record natively on the cached one-problem AIME dataset.
/// `grader_arg` adds an explicit `--accuracy-grader` override when set.
///
/// The harness is returned alongside the result: it owns the artifact
/// `TempDir`, so dropping it at the end of this helper would delete the
/// artifacts the caller is about to read.
async fn run_math_case(
    id: &str,
    response: &str,
    gold: &str,
    grader_arg: Option<&str>,
) -> (RunResult, AIPerfHarness) {
    let cache = tempfile::TempDir::new().unwrap();
    write_aime_cached_rows(cache.path(), &[aime_row(gold)]);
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
            "--accuracy-benchmark aime --accuracy-n-shots 0 {grader_flag}--accuracy-grader-engine native --accuracy-verbose \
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

/// Stdlib-mode fixture rows record the oracle's
/// "stdlib-fallback" routing label; the bounded native repair routes those
/// same inputs through `math_equal`. Project the deliberately changed label
/// exactly as the library-level adversarial suite does
/// (the results crate's gold `oracle_adversarial.json`); every other field
/// stays pinned byte-for-byte.
fn project_math_mode_label(expected: &mut Value, actual: &Value) {
    if actual["reasoning"]
        .as_str()
        .is_some_and(|reason| reason.contains("compared via math_equal;"))
        && let Some(reason) = expected["reasoning"].as_str()
    {
        expected["reasoning"] = Value::String(
            reason.replace("compared via stdlib-fallback;", "compared via math_equal;"),
        );
    }
}

/// Full-field record/export assertions for one graded case whose oracle
/// `result` is pinned in the fixture.
fn assert_math_case(r: &RunResult, id: &str, response: &str, expected: &Value) {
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
    project_math_mode_label(&mut expected_result, &records[0]["result"]);
    assert_eq!(records[0]["result"], expected_result, "{id}");
    assert_eq!(records[0]["task"], "aime", "{id}");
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
    // The export names the oracle plugin registry id, never the class name.
    assert_eq!(row["grader_name"], "math", "{id}");
    assert_eq!(row["grader_engine"], "native", "{id}");
    assert_eq!(row["task"], "aime", "{id}");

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
             aime,{correct},{n},{unparsed},{accuracy:.4}\r\n",
            correct = usize::from(correct),
            n = 1,
            unparsed = usize::from(expected["unparsed"].as_bool().unwrap()),
            accuracy = if correct { 1.0 } else { 0.0 },
        ),
        "{id}"
    );
}

/// The AIME default-grader wiring (`math`, the native `MathGrader`)
/// reproduces the pinned oracle `GradingResult` field-for-field through the
/// native binary: report record, per-record JSONL (oracle plugin id `math`),
/// and the disclosed CSV. Cases span the extraction priorities (boxed,
/// answer-phrase, malformed boxed fallback) and the equivalence strategies
/// (exact roots, arithmetic, Unicode digits, equation left sides, ratios,
/// unit stripping, percent variants, interval-vs-tuple separation) in the
/// oracle's full `math_equal` mode.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_aime_math_grader_oracle_results() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../contracts/math_grading_oracle.json"
    ))
    .unwrap();
    assert_eq!(fixture["oracle_revision"], FIXTURE_CAPTURE_REVISION);
    // Full-field equality cases from the pinned contracts fixture. The
    // remaining witnessed oracle-true/native-false divergence of the math
    // grader is recorded in the results crate's gold `oracle_adversarial.json`
    // and is deliberately not asserted as equal here:
    // `control-math-empty` is the *pending* empty-normalization
    // decision — pinned as observed native policy, not adjudicated.
    // `control-math-symbolic-residual` is asserted: the bounded exact
    // algebraic fragment proves `(x+1)^2 == x^2+2x+1` natively.
    for id in [
        "math-square-root",               // \sqrt{4} == 2
        "math-arithmetic",                // 2+3 == 5
        "full-arabic-int",                // Arabic-Indic ٤٢ == 42 (boxed)
        "full-arabic-tail",               // answer-phrase: "The answer is ٣.٥" == 3.5 (unparsed)
        "full-equation-θβ",               // θβ=5 names 5 (non-ASCII lhs)
        "full-ratio-19",                  // 1_0/2 == 5
        "full-unit-mark",                 // 5 t<combining acute> == 5<combining acute>
        "control-math-addition-wrong",    // 2+3 != 3
        "control-math-rational",          // 1/3 == 2/6
        "control-math-explicit-percent",  // 42% == 0.42
        "control-math-interval-control",  // [1,2] == [1,2]
        "control-math-interval-tuple",    // [1,2] != (1,2)
        "control-math-malformed",         // \boxed{\frac{1}{} -> "1", unparsed
        "control-math-symbolic-residual", // (x+1)^2 == x^2+2x+1
    ] {
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["id"] == id)
            .unwrap();
        assert_eq!(case["grader"], "math", "{id}");
        let response = case["response"].as_str().unwrap();
        let gold = case["ground_truth"].as_str().unwrap();
        // The benchmark's default grader (no --accuracy-grader override) must
        // be the math grader for aime.
        let (r, _harness) = run_math_case(id, response, gold, None).await;
        assert_math_case(&r, id, response, &case["result"]);
    }
}

/// Corpus rows whose native and oracle verdicts agree, graded through
/// the native binary: braced powers, multifactorials, the adopted
/// SymPy-argument-order `root(x, n)` convention, and Unicode-15 final-sigma
/// case mapping. Verdict-level here; the full 131-row corpus with
/// adjudications is pinned in
/// the results crate's gold `oracle_adversarial.json` fixture.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_aime_math_gate4_agreeing_verdicts() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../results/tests/accuracy_graders/gold/oracle_gate4b.json"
    ))
    .unwrap();
    assert_eq!(fixture["oracle_revision"], FIXTURE_CAPTURE_REVISION);
    for id in [
        "math-pow-braced-2^{3}-vs-8", // 2^{3} == 8
        "math-pow-gold-2^5-vs-32",    // 32 != gold 2^5 (native reads the gold's power)
        "math-fact-3!!-3",            // 3!! == 3 (multifactorial)
        "math-fact-3!!-720",          // 3!! != 720
        "math-root-collision-8-3",    // root(8,3) == 2
        "math-root-collision-3-8",    // root(3,8) != 2
        "math-sigma-final-control",   // ΑΣ == ας (final sigma)
        "math-sigma-final",           // ΑΣ != ασ
    ] {
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["id"] == id)
            .unwrap();
        assert_eq!(case["grader"], "math", "{id}");
        let response = case["response"].as_str().unwrap();
        let gold = case["ground_truth"].as_str().unwrap();
        let (r, _harness) = run_math_case(id, response, gold, None).await;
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
        assert_eq!(exported[0]["grader_name"], "math", "{id}");
    }
}

/// Adjudicated divergences recorded in the adjudication corpus, pinned
/// through the native binary: the recorded oracle verdict is `true` for every
/// row, and the native grader deliberately scores `false`. Each row names its
/// adjudication class; the native engine never claims oracle comparability, so
/// these rows are part of the explicit non-parity disposition of the math
/// grader.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_aime_math_adjudicated_divergences() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../results/tests/accuracy_graders/gold/oracle_gate4b.json"
    ))
    .unwrap();
    assert_eq!(fixture["oracle_revision"], FIXTURE_CAPTURE_REVISION);
    for (id, class) in [
        // Oracle reads `^` between integers as XOR and credits 2^3 == 1.
        ("math-pow-2^3-vs-1", "oracle-wrong: integer caret as XOR"),
        // The oracle's f64 tolerance credits 10^{30}+1 == 10^{30}.
        (
            "math-big-near-equal",
            "oracle-wrong: unequal exact integers",
        ),
        // -2^2 is -4, but math mode abstains on every integer caret.
        ("math-pow-neg", "native-abstains: caret in math mode"),
        // The oracle credits \pi == 3.14159 through its numerical fallback
        // (isclose(float(N(a)), float(N(b)), abs_tol=1e-4) — oracle
        // numerical fallback at the pin); native abstains because \pi is outside
        // its bounded value model.
        (
            "math-pi-rational",
            "convention: numerical-tolerance proximity to pi abstains",
        ),
    ] {
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["id"] == id)
            .unwrap();
        assert_eq!(case["grader"], "math", "{id}");
        // The fixture records the oracle verdict; every row here is an
        // oracle-true divergence.
        assert_eq!(case["correct"], true, "{id}: {class}");
        let response = case["response"].as_str().unwrap();
        let gold = case["ground_truth"].as_str().unwrap();
        let (r, _harness) = run_math_case(id, response, gold, None).await;
        let report = r.artifacts.native_json();
        let records = report["accuracy_records"].as_array().unwrap();
        assert_eq!(records.len(), 1, "{id}");
        assert_eq!(
            records[0]["result"]["correct"], false,
            "{id}: {class} — native must not credit this answer"
        );
        assert_eq!(records[0]["result"]["confidence"], 0.0, "{id}");
        let jsonl = std::fs::read_to_string(r.artifacts.dir.join("accuracy_export.jsonl"))
            .unwrap_or_else(|error| panic!("{id}: missing accuracy JSONL: {error}"));
        let exported: Vec<Value> = jsonl
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(exported.len(), 1, "{id}");
        assert_eq!(exported[0]["passed"], false, "{id}");
        assert_eq!(exported[0]["grader_name"], "math", "{id}");
    }
}

/// An explicit `--accuracy-grader math` selection names the same oracle
/// plugin registry id and produces the identical pinned result as the
/// benchmark default wiring.
#[tokio::test(flavor = "multi_thread")]
async fn native_accuracy_math_grader_explicit_selection_matches_default() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../contracts/math_grading_oracle.json"
    ))
    .unwrap();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["id"] == "control-math-rational")
        .unwrap();
    let response = case["response"].as_str().unwrap();
    let gold = case["ground_truth"].as_str().unwrap();
    let (r, _harness) =
        run_math_case("math-explicit-selection", response, gold, Some("math")).await;
    assert_math_case(&r, "math-explicit-selection", response, &case["result"]);
}
