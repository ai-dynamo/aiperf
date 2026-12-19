// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accuracy mode suppresses the OSL-mismatch family and advises when
//! `temperature` is not pinned to zero.
//!
//! The pinned oracle's `BaseMetricsProcessor._setup_metrics` adds
//! `MetricFlags.DISABLE_ON_ACCURACY` to the run's disallowed flags whenever
//! `cfg.accuracy.enabled`, so `osl_mismatch_diff_pct` / `osl_mismatch_count`
//! are never computed: they are absent from the summary, the summary CSV and
//! the per-record JSON, not merely hidden at one exporter. Its system
//! controller constructor also logs
//! `Running accuracy benchmark without temperature=0 in --extra-inputs.` when
//! the run enables accuracy and `--extra-inputs` does not pin `temperature` to
//! `0`.
//!
//! Both are user-visible, so these tests pin the raw artifacts and the raw
//! console streams of a real `aiperf profile` accuracy run. The control case
//! (a non-accuracy run that authors `--osl`) proves the metrics exist when the
//! mode is off, so the accuracy absence is a suppression and not a vacuous
//! absence.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::path::Path;

/// One cached GSM8K problem whose `answer` carries the case's gold text.
fn gsm8k_row(gold: &str) -> Value {
    json!({"question": "What is the answer?", "answer": gold})
}

/// Cached `openai/gsm8k` snapshot for the single-problem run below, matching
/// the manifest shape the native source loader validates.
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

/// Serve `response` byte-for-byte for every chat completion, then grade the
/// single captured record natively on the cached one-problem GSM8K dataset.
///
/// The harness is returned alongside the result because it owns the artifact
/// `TempDir`; dropping it inside the helper would delete the artifacts the
/// caller is about to read.
async fn run_gsm8k_accuracy(response: &str, extra_args: &str) -> (RunResult, AIPerfHarness) {
    let cache = tempfile::TempDir::new().unwrap();
    write_gsm8k_cached_rows(cache.path(), &[gsm8k_row("#### 42")]);
    let cache_root = cache.path().to_string_lossy().into_owned();
    let response = response.to_owned();
    let router = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let response = response.clone();
            async move {
                axum::Json(json!({
                    "id": "accuracy-suppression-response",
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
    let r = h.run_env(
        &format!(
            "--accuracy-benchmark gsm8k --accuracy-grader-engine native {extra_args}\
             --model gpt-4 --url http://{address}/v1/chat/completions --endpoint-type chat \
             --concurrency 1 --request-count 1 --random-seed 7 --tokenizer builtin \
             --export-level raw --ui simple",
        ),
        &[("AIPERF_ACCURACY_DATASET_DIR", &cache_root)],
    );
    server.abort();
    if let Err(error) = server.await {
        assert!(error.is_cancelled(), "HTTP fixture task failed: {error}");
    }
    assert!(r.success(), "stderr={}", r.stderr);
    (r, h)
}

/// The console streams, in the order the oracle emits them (pre-handoff lines
/// reach both stdout and stderr).
fn console(r: &RunResult) -> String {
    format!("{}{}", r.stdout, r.stderr)
}

const TEMPERATURE_ADVISORY: &str =
    "Running accuracy benchmark without temperature=0 in --extra-inputs.";

/// The oracle's per-record mismatch warning, emitted from the same computation
/// the accuracy flag removes.
const OSL_MISMATCH_WARNING: &str = "OSL mismatch: got";

#[tokio::test(flavor = "multi_thread")]
async fn accuracy_run_suppresses_the_osl_mismatch_family() {
    let (r, _h) = run_gsm8k_accuracy("The answer is 42.", "").await;

    // The authoritative native report is the surface a user reads first.
    let report = r.artifacts.native_json();
    let metrics = report
        .get("metrics")
        .unwrap_or_else(|| panic!("aiperf-v2.json missing 'metrics': {report:#?}"));
    assert!(
        metrics.get("osl_mismatch_diff_pct").is_none(),
        "accuracy mode must not report osl_mismatch_diff_pct: {metrics:#?}"
    );
    assert!(
        metrics.get("osl_mismatch_count").is_none(),
        "accuracy mode must not report osl_mismatch_count: {metrics:#?}"
    );

    let summary = r.artifacts.json();
    assert!(
        summary.get("osl_mismatch_diff_pct").is_none(),
        "accuracy mode must not report osl_mismatch_diff_pct: {summary:#?}"
    );
    assert!(
        summary.get("osl_mismatch_count").is_none(),
        "accuracy mode must not report osl_mismatch_count: {summary:#?}"
    );
    let console = console(&r);
    assert!(
        !console.contains(OSL_MISMATCH_WARNING),
        "accuracy mode must not emit the per-record mismatch warning:\n{console}"
    );
    let csv = r.artifacts.csv();
    let header = csv.lines().next().unwrap_or_default();
    assert!(
        !header.contains("osl_mismatch"),
        "the summary CSV must not carry an OSL-mismatch column: {header}"
    );

    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 1, "expected one record: {records:#?}");
    for record in &records {
        assert!(
            record["metrics"]["osl_mismatch_diff_pct"].is_null(),
            "per-record output must not carry osl_mismatch_diff_pct: {record:#?}"
        );
        assert!(
            record["metrics"]["osl_mismatch_count"].is_null(),
            "per-record output must not carry osl_mismatch_count: {record:#?}"
        );
        // The record still carries the observed OSL. The requested OSL the
        // suppressed metrics would have read is `MetricFlags::INTERNAL` and is
        // never exported per record at default visibility, so it cannot be
        // asserted here; non-vacuity comes from the non-accuracy control test
        // below, which reports both metrics on the same surfaces.
        assert!(
            record["metrics"]["output_sequence_length"]["value"]
                .as_f64()
                .is_some_and(|value| value > 0.0),
            "the record still carries the observed OSL: {record:#?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn accuracy_run_without_temperature_zero_advises() {
    let (r, _h) = run_gsm8k_accuracy("The answer is 42.", "").await;
    // The oracle's pre-handoff echo puts the advisory on both streams, so each
    // is asserted separately: a concatenation would pass if one stream lost it.
    assert!(
        r.stdout.contains(TEMPERATURE_ADVISORY),
        "the advisory must reach stdout:\n{}",
        r.stdout
    );
    assert!(
        r.stderr.contains(TEMPERATURE_ADVISORY),
        "the advisory must reach stderr:\n{}",
        r.stderr
    );
    let console = console(&r);
    assert!(
        console.contains("For reproducible results matching lighteval, add:"),
        "the advisory keeps the oracle's full text:\n{console}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn accuracy_run_with_temperature_zero_does_not_advise() {
    let (r, _h) = run_gsm8k_accuracy("The answer is 42.", "--extra-inputs temperature:0 ").await;
    let console = console(&r);
    assert!(
        !console.contains(TEMPERATURE_ADVISORY),
        "a pinned temperature=0 must not advise:\n{console}"
    );
}

/// Control: the same metrics appear when accuracy mode is off and the run
/// authors an `--osl`, so their absence above is suppression rather than a
/// pipeline that never computes them. The per-record `OSL mismatch:` warning
/// rides the same computation, so it is pinned here and in the accuracy case.
#[tokio::test(flavor = "multi_thread")]
async fn non_accuracy_run_still_reports_the_osl_mismatch_family() {
    let h = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
        fast: true,
        workers: 1,
        // 8 produced against an authored 64: a counted mismatch under the
        // default 5% / 50-token thresholds.
        fixed_output_tokens: Some(8),
        ..Default::default()
    })
    .await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --request-count 1 --concurrency 1 --random-seed 7 --osl 64 \
         --tokenizer builtin --ui simple",
        h.mock.url,
    ));
    assert!(r.success(), "stderr={}", r.stderr);

    let summary = r.artifacts.json();
    assert!(
        summary.get("osl_mismatch_diff_pct").is_some(),
        "a non-accuracy run that authors --osl reports it: {summary:#?}"
    );
    assert!(
        summary.get("osl_mismatch_count").is_some(),
        "a non-accuracy run that authors --osl reports it: {summary:#?}"
    );
    let report = r.artifacts.native_json();
    let metrics = report
        .get("metrics")
        .unwrap_or_else(|| panic!("aiperf-v2.json missing 'metrics': {report:#?}"));
    assert!(
        metrics.get("osl_mismatch_diff_pct").is_some(),
        "the native report reports it outside accuracy mode: {metrics:#?}"
    );
    let console = console(&r);
    assert!(
        console.contains(OSL_MISMATCH_WARNING),
        "the per-record mismatch warning is emitted outside accuracy mode:\n{console}"
    );
    assert!(
        !console.contains(TEMPERATURE_ADVISORY),
        "the advisory is accuracy-mode only"
    );
}
