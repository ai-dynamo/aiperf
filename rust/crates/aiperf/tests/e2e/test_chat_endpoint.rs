// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linked native-binary e2e coverage for the OpenAI Chat endpoint
//! parity disposition.

use crate::common;
use chrono::TimeZone;
use common::*;

const WORKERS_MAX: u32 = 1;
const CONCURRENCY: u32 = 2;
const REQUEST_COUNT: u32 = 10;
const UI: &str = "simple";

#[tokio::test]
async fn test_basic_chat() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model microsoft/phi-4 --url {} --endpoint-type chat \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max {WORKERS_MAX} --ui {UI} --tokenizer builtin",
        h.mock.url
    ));
    assert!(r.success(), "chat run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, REQUEST_COUNT);
}

#[tokio::test]
async fn summary_json_preserves_distribution_sum_and_wall_clock_run_times() {
    let h = AIPerfHarness::new().await;
    // Python dates `start_time`/`end_time` with naive local
    // `datetime.fromtimestamp(...).isoformat()`; compare in the same form.
    let local_now = || chrono::Local::now().naive_local();
    let wall_before = local_now();
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --request-count 3 --concurrency 1 --workers-max 1 --ui none \
         --tokenizer builtin --synthetic-input-tokens-mean 16 --output-tokens-mean 8 \
         --export-level raw --export-outputs-json",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    let summary = r.artifacts.json();
    assert_eq!(summary["schema_version"], "1.7");
    assert_eq!(
        summary["runtime_submission_invalid_reasons"],
        serde_json::json!([])
    );
    assert_eq!(summary["is_complete"], true);
    let keys = summary
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let position = |key: &str| keys.iter().position(|candidate| *candidate == key).unwrap();
    let cancelled = position("was_cancelled");
    let reasons = position("runtime_submission_invalid_reasons");
    let complete = position("is_complete");
    assert_eq!(reasons, cancelled + 1, "raw CLI root keys: {keys:?}");
    assert_eq!(complete, reasons + 1, "raw CLI root keys: {keys:?}");
    assert!(summary.get("incomplete_reason").is_none());
    assert!(summary.get("branch_stats").is_none());
    // Schema 1.7's truncation counters are absent — not `0` — on a run that
    // never enabled `end_conversation_on_truncation`, the oracle's
    // `exclude_none` projection of an unset `ProfileResults` field. This is the
    // end-to-end proof of the summary construction site's off path.
    assert!(summary.get("conversations_ended_on_truncation").is_none());
    assert!(summary.get("turns_skipped_on_truncation").is_none());
    let latency = &summary["request_latency"];
    assert_eq!(latency["count"], 3);
    let sum = latency["sum"]
        .as_f64()
        .expect("distribution sum in raw JSON");
    let avg = latency["avg"].as_f64().expect("distribution average");
    assert!((sum - avg * 3.0).abs() < 1e-6, "sum={sum}, avg={avg}");
    let wall_after = local_now();
    // The run UTC anchor tolerates up to one second of read-bracket uncertainty.
    let slack = chrono::Duration::seconds(1);
    let parse = |key: &str| {
        let raw = summary[key]
            .as_str()
            .unwrap_or_else(|| panic!("{key} missing from raw summary JSON"));
        chrono::NaiveDateTime::parse_from_str(raw, "%Y-%m-%dT%H:%M:%S%.f")
            .unwrap_or_else(|error| panic!("{key}={raw:?} is not isoformat: {error}"))
    };
    let (start, end) = (parse("start_time"), parse("end_time"));
    assert!(start <= end, "start={start} end={end}");
    assert!(
        start >= wall_before - slack && end <= wall_after + slack,
        "run times {start}..{end} outside the observed wall window \
         {wall_before}..{wall_after}"
    );

    // The summary and outputs.json share the run's single UTC anchor: every
    // outputs row projects the same run-origin UTC instant, and dating the
    // native report's run-relative start/end from that origin reproduces the
    // summary strings within CPython's microsecond rounding.
    let outputs = r.artifacts.read_json_file("**/outputs.json");
    let rows = outputs["data"].as_array().expect("outputs data rows");
    assert_eq!(rows.len(), 3);
    let origins: std::collections::BTreeSet<i64> = rows
        .iter()
        .map(|row| {
            row["request_start_ns"].as_i64().expect("wall-clock start")
                - row["request_start_monotonic_ns"]
                    .as_i64()
                    .expect("run-relative start")
        })
        .collect();
    assert_eq!(
        origins.len(),
        1,
        "outputs rows disagree on the run origin: {origins:?}"
    );
    let origin_utc_ns = *origins.first().unwrap();
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), rows.len());
    for row in rows {
        let wire = raw
            .iter()
            .find(|wire| wire["metadata"]["x_request_id"] == row["x_request_id"])
            .expect("matching raw request");
        let start = row["request_start_monotonic_ns"].as_i64().unwrap();
        let end = row["request_end_monotonic_ns"].as_i64().unwrap();
        assert_eq!(wire["metadata"]["request_start_monotonic_ns"], start);
        assert_eq!(wire["metadata"]["request_end_monotonic_ns"], end);
        // The epoch end dates the last retained response, while the separate
        // monotonic end remains transport closure. Check both, not two origins.
        let last_response = wire["responses"].as_array().unwrap().last().unwrap();
        let response_offset =
            last_response["perf_ns"].as_i64().unwrap() - wire["start_perf_ns"].as_i64().unwrap();
        assert!((0..=end - start).contains(&response_offset));
        assert_eq!(
            row["request_end_ns"].as_i64().unwrap(),
            origin_utc_ns + start + response_offset,
            "outputs response end uses the same UTC anchor"
        );
    }
    let native = r.artifacts.native_json();
    for (key, parsed) in [("start_time", start), ("end_time", end)] {
        let relative = native["summary"][key]
            .as_i64()
            .expect("native run-relative time");
        let expected = chrono::Local
            .timestamp_nanos(origin_utc_ns + relative)
            .naive_local();
        let drift = (parsed - expected).num_nanoseconds().unwrap().abs();
        assert!(
            drift <= 1_000,
            "{key}={parsed} disagrees with the outputs.json origin projection {expected}"
        );
    }
}

#[tokio::test]
async fn test_streaming_chat() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model Qwen/Qwen2.5-32B-Instruct --url {} --endpoint-type chat --streaming \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max {WORKERS_MAX} --ui {UI} --tokenizer builtin",
        h.mock.url
    ));
    assert!(r.success(), "chat run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, REQUEST_COUNT);
    assert_streaming_arrival_metrics_present(&r.artifacts);
}

/// A non-streaming chat run must not report metrics that describe incremental
/// token arrival.
///
/// The whole response arrives at once, so there is
/// no first token distinct from the last, no gap between chunks, and no decode
/// interval. The catalog's `applies:` gate keeps these metrics off a
/// non-streaming endpoint.
#[tokio::test]
async fn non_streaming_chat_omits_the_streaming_arrival_metrics() {
    let h = AIPerfHarness::new().await;
    let base = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --concurrency {CONCURRENCY} --request-count {REQUEST_COUNT} \
         --workers-max {WORKERS_MAX} --random-seed 42 \
         --synthetic-input-tokens-mean 16 --output-tokens-mean 8 \
         --ui {UI} --tokenizer builtin",
        h.mock.url
    );

    let streaming_artifacts = tempfile::tempdir().expect("streaming artifact directory");
    let streaming =
        h.run_in_artifact_dir(&format!("{base} --streaming"), streaming_artifacts.path());
    assert!(
        streaming.success(),
        "streaming run failed:\n{}",
        streaming.stderr
    );
    assert_streaming_arrival_metrics_present(&streaming.artifacts);

    let plain_artifacts = tempfile::tempdir().expect("non-streaming artifact directory");
    let plain = h.run_in_artifact_dir(&base, plain_artifacts.path());
    assert!(
        plain.success(),
        "non-streaming run failed:\n{}",
        plain.stderr
    );
    assert_streaming_arrival_metrics_absent(&plain.artifacts);

    // The same run still reports everything that does not depend on arrival
    // order, so this is a scoped omission and not a dead pipeline.
    assert_eq!(plain.artifacts.request_count(), f64::from(REQUEST_COUNT));
    for key in [
        "request_latency",
        "output_sequence_length",
        "input_sequence_length",
    ] {
        assert!(
            plain.artifacts.json().get(key).is_some(),
            "non-streaming run lost {key}"
        );
    }
}

fn sweep_boundary_harness() -> AIPerfHarness {
    use axum::{
        Json,
        body::Body,
        http::{StatusCode, header},
        routing::post,
    };
    use futures::StreamExt;
    use serde_json::{Value, json};
    let mock = MockServer::start_with_router(
        MockServerConfig {
            no_tokenizer: true,
            ..Default::default()
        },
        |router, _| {
            router.route("/sweep-boundary", post(|Json(payload): Json<Value>| async move {
            if payload["stream"] == false {
                return (StatusCode::OK, [(header::CONTENT_TYPE, "application/json")], Body::from(json!({
                    "id":"sweep-boundary", "object":"chat.completion", "model":"test-model",
                    "choices":[{"index":0,"message":{"role":"assistant","content":"X"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":8,"completion_tokens":4,"total_tokens":12}
                }).to_string()));
            }
            assert_eq!(payload["stream"], true);
            // One content chunk means there is no ICL series to approximate.
            // Sleeps only separate wire events; no assertion uses their duration.
            let frames = vec![
                format!("data: {}\n\n", json!({"id":"sweep-boundary","object":"chat.completion.chunk","model":"test-model","choices":[{"index":0,"delta":{"content":"X"}}]})),
                format!("data: {}\n\n", json!({"id":"sweep-boundary","object":"chat.completion.chunk","model":"test-model","choices":[],"usage":{"prompt_tokens":8,"completion_tokens":4,"total_tokens":12}})),
                "data: [DONE]\n\n".to_owned(),
                String::new(),
            ];
            let body = futures::stream::iter(frames.into_iter().enumerate()).then(|(index, frame)| async move {
                tokio::time::sleep(std::time::Duration::from_millis(if index == 3 {80} else {20})).await;
                Ok::<_, std::io::Error>(frame)
            });
            (StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")], Body::from_stream(body))
        }))
        },
    );
    AIPerfHarness {
        mock,
        artifact_dir: tempfile::tempdir().unwrap(),
    }
}

/// Real HTTP/CLI evidence uses observed event identities, never a configured
/// delay as a timing oracle. A coalesced/non-discriminating capture fails.
#[tokio::test]
async fn real_cli_sweeps_use_admitted_ttft_and_retained_response_end() {
    use aiperf_core::model::report::units::Unit;
    use serde_json::{Value, json};
    // Display conversion multiplies by the owning unit's factor ratio; dividing
    // by 1_000_000.0 can differ by an ULP despite identical nanosecond facts.
    let display_ms = |value_ns: f64| {
        let value = Unit::Nanosecond
            .convert_value(value_ns, Unit::Millisecond)
            .unwrap();
        assert!(value.is_finite());
        value
    };
    let h = sweep_boundary_harness();
    for streaming in [false, true] {
        let result = h.run_in(
            &format!(
                "--model test-model --url {} --endpoint /sweep-boundary --endpoint-type chat {} \
             --request-count 1 --concurrency 1 --workers-max 1 --random-seed 42 \
             --synthetic-input-tokens-mean 8 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 4 --output-tokens-stddev 0 --use-server-token-count \
             --tokenizer builtin --no-gpu-telemetry --export-level raw --ui none",
                h.mock.url,
                if streaming { "--streaming" } else { "" }
            ),
            if streaming {
                "sweep-streaming"
            } else {
                "sweep-nonstreaming"
            },
        );
        assert!(result.success(), "{}", result.output());
        let raw = result.artifacts.raw_records();
        let rows = result.artifacts.jsonl();
        assert_eq!(raw.len(), 1);
        assert_eq!(rows.len(), 1);
        let wire = &raw[0];
        let row = rows
            .iter()
            .find(|row| row["metadata"]["x_request_id"] == wire["metadata"]["x_request_id"])
            .unwrap();
        assert_eq!(wire["payload"]["stream"], streaming);
        assert_eq!(wire["status"], 200);
        assert!(row.get("error").is_none());
        let metadata = &row["metadata"];
        let start = metadata["request_start_monotonic_ns"].as_i64().unwrap();
        let terminal = metadata["request_end_monotonic_ns"].as_i64().unwrap();
        let first = metadata["first_token_monotonic_ns"]
            .as_i64()
            .expect("raw observation survives endpoint eligibility gate");
        let raw_start = wire["start_perf_ns"].as_i64().unwrap();
        let relative = |at: i64| start + (at - raw_start);
        let responses = wire["responses"].as_array().unwrap();
        let response_end = relative(responses.last().unwrap()["perf_ns"].as_i64().unwrap());
        let origin = metadata["request_start_ns"].as_i64().unwrap() - start;
        assert_eq!(
            metadata["request_end_ns"].as_i64(),
            Some(origin + response_end)
        );
        assert!(first >= start && response_end <= terminal);
        let metric = |tag: &str| row["metrics"][tag]["value"].as_f64().unwrap();
        assert_eq!(metric("input_sequence_length"), 8.0);
        assert_eq!(metric("output_sequence_length"), 4.0);
        let summary = result.artifacts.json();
        assert_eq!(summary["request_count"]["avg"].as_f64(), Some(1.0));
        if !streaming {
            for tag in [
                "time_to_first_token",
                "decode_duration",
                "full_decode_duration",
            ] {
                assert!(row["metrics"].get(tag).is_none(), "{tag}: {row}");
            }
            // Admitted token counts establish these sweeps, but absent TTFT
            // gives no generation interval: the empty curve's extrema are zero.
            for tag in [
                "active_decode_throughput",
                "active_prefill_throughput",
                "effective_decode_concurrency",
                "tokens_in_flight",
            ] {
                assert_eq!(summary[tag]["max"].as_f64(), Some(0.0), "{tag}: {summary}");
            }
            println!(
                "SWEEP_CLI_RESPONSE_END_TABLE {}",
                json!({"streaming":false,"uuid":metadata["x_request_id"],"start":start,"raw_first":first,"response_end":response_end,"terminal":terminal,"admitted_ttft":null})
            );
            continue;
        }
        let mut content = None;
        let mut usage = None;
        let mut done = None;
        for response in responses {
            let at = relative(response["perf_ns"].as_i64().unwrap());
            for packet in response["packets"].as_array().unwrap() {
                if packet["name"] != "data" {
                    continue;
                }
                let data = packet["value"].as_str().unwrap();
                if data == "[DONE]" {
                    done = Some(at);
                    continue;
                }
                let chunk: Value = serde_json::from_str(data).unwrap();
                if chunk.pointer("/choices/0/delta/content").is_some() {
                    assert!(content.replace(at).is_none());
                }
                if chunk["usage"].is_object() {
                    assert!(usage.replace(at).is_none());
                }
            }
        }
        let (content, usage, done) = (content.unwrap(), usage.unwrap(), done.unwrap());
        println!(
            "SWEEP_CLI_RESPONSE_END_TABLE {}",
            json!({"streaming":true,"uuid":metadata["x_request_id"],"start":start,"raw_first":first,"content":content,"usage":usage,"done":done,"response_end":response_end,"terminal":terminal})
        );
        assert_eq!(first, content);
        assert!(start < first && content < usage && usage <= done);
        assert_eq!(response_end, done);
        assert!(
            response_end < terminal,
            "capture did not distinguish retained DONE from transport closure"
        );
        let latency_ns = (content - start) as f64;
        let ttft_ns = (first - start) as f64;
        // Match raw-ns kernel order, not subtraction of displayed milliseconds.
        let wall_ns = terminal as f64 - start as f64;
        let generation_start_ns = start as f64 + ttft_ns;
        assert_eq!(metric("time_to_first_token"), display_ms(ttft_ns));
        assert_eq!(metric("request_latency"), display_ms(latency_ns));
        assert_eq!(metric("decode_duration"), display_ms(latency_ns - ttft_ns));
        assert_eq!(
            metric("full_decode_duration"),
            display_ms(wall_ns - ttft_ns)
        );
        // One content frame and no ICL: inspect extrema, not weighted-average
        // rounding or a second implementation of curve reduction.
        let decode_max = ((metric("output_sequence_length") - 1.0)
            / (response_end as f64 - generation_start_ns))
            * 1_000_000_000.0;
        let prefill_max = (metric("input_sequence_length") / (generation_start_ns - start as f64))
            * 1_000_000_000.0;
        assert_eq!(
            summary["active_decode_throughput"]["max"].as_f64(),
            Some(decode_max)
        );
        assert_eq!(
            summary["active_prefill_throughput"]["max"].as_f64(),
            Some(prefill_max)
        );
        assert_ne!(
            decode_max,
            ((metric("output_sequence_length") - 1.0) / (terminal as f64 - generation_start_ns))
                * 1_000_000_000.0
        );
    }
}

/// End-to-end proof of the truncation-counter bridge: a multi-turn run whose
/// every turn is truncated at the output-token cap ends its conversations
/// early, the counters reach `ReportSummary`, the console notice renders, and
/// the schema-1.7 JSON carries both keys. With the option off the same run
/// leaves both keys absent.
///
/// The mock reports `finish_reason: "length"` whenever the sampled output count
/// reaches the request's `max_tokens`; a long prompt with a small per-turn
/// `output_length` pins the floor at the cap, so every turn truncates
/// deterministically.
#[tokio::test]
async fn truncation_counters_reach_the_summary_and_console_end_to_end() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("conversations.jsonl");
    let long_prompt = "word ".repeat(400);
    let mut dataset = String::new();
    for session in 0..2 {
        let turns: Vec<serde_json::Value> = (0..3)
            .map(|turn| {
                serde_json::json!({
                    "text": format!("{long_prompt}turn {turn}"),
                    "output_length": 8,
                })
            })
            .collect();
        dataset.push_str(
            &serde_json::json!({
                "session_id": format!("truncation-{session}"),
                "turns": turns,
            })
            .to_string(),
        );
        dataset.push('\n');
    }
    std::fs::write(&dataset_path, dataset).unwrap();

    let config = |end_on_truncation: bool| {
        let path = dir
            .path()
            .join(format!("truncation-{end_on_truncation}.yaml"));
        std::fs::write(
            &path,
            format!(
                r#"schemaVersion: "2.0"
randomSeed: 7
runtime:
  workers: 1
  ui: none
benchmark:
  model: gpt-4
  tokenizer: {{name: cl100k_base}}
  endpoint:
    type: chat
    url: {}
    streaming: true
  dataset:
    type: file
    format: multi_turn
    path: {}
    end_conversation_on_truncation: {end_on_truncation}
  phases:
    - name: profiling
      type: constant
      rate: 4
      requests: 2
  artifacts:
    raw: true
"#,
                h.mock.url,
                dataset_path.display(),
            ),
        )
        .unwrap();
        path
    };

    let on = h.run(&format!(
        "--config {} --export-level raw",
        config(true).display()
    ));
    assert!(on.success(), "option-on run failed: {}", on.stderr);
    let summary = on.artifacts.json();
    assert_eq!(summary["schema_version"], "1.7");
    let ended = summary["conversations_ended_on_truncation"]
        .as_u64()
        .unwrap_or_else(|| panic!("option-on summary must carry the counter: {summary}"));
    let skipped = summary["turns_skipped_on_truncation"]
        .as_u64()
        .unwrap_or_else(|| panic!("option-on summary must carry the counter: {summary}"));
    assert!(
        ended >= 1,
        "at least one conversation ends on its first truncated turn: {summary}"
    );
    assert!(
        skipped >= 1,
        "an ended conversation skips its remaining turns: {summary}"
    );
    assert!(
        on.stdout.contains("Conversations Ended on Truncation"),
        "the console notice must render: {}",
        on.stdout
    );

    let off = h.run(&format!(
        "--config {} --export-level raw",
        config(false).display()
    ));
    assert!(off.success(), "option-off run failed: {}", off.stderr);
    let summary = off.artifacts.json();
    assert!(summary.get("conversations_ended_on_truncation").is_none());
    assert!(summary.get("turns_skipped_on_truncation").is_none());
    assert!(!off.stdout.contains("Conversations Ended on Truncation"));
}
