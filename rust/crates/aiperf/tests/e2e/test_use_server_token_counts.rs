// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

fn metric(json: &serde_json::Value, metric: &str, key: &str) -> f64 {
    json[metric][key]
        .as_f64()
        .unwrap_or_else(|| panic!("missing numeric {metric}.{key} in aiperf.json: {json}"))
}

async fn run_server_token_counts_case(streaming: bool, extra_inputs: &str) {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        ..Default::default()
    })
    .await;

    let streaming_flag = if streaming { "--streaming" } else { "" };

    let r = h.run(&format!(
        "--model openai/gpt-oss-120b \
            --url {} \
            --endpoint-type chat \
            {streaming_flag} \
            {extra_inputs} \
            --use-server-token-count \
            --request-count {DEFAULT_REQUEST_COUNT} \
            --concurrency {DEFAULT_CONCURRENCY} \
            --ui simple",
        h.mock.url
    ));

    assert!(r.success(), "aiperf profile failed: {}", r.stderr);

    let json = r.artifacts.json();

    for key in ["avg", "min", "max", "p50", "p75", "p90", "p95", "p99"] {
        let isl = metric(&json, "input_sequence_length", key);
        let prompt = metric(&json, "usage_prompt_tokens", key);
        assert!(
            (isl - prompt).abs() < 1e-6,
            "input_sequence_length.{key} ({isl}) should match usage_prompt_tokens.{key} ({prompt})"
        );

        let completion = metric(&json, "usage_completion_tokens", key);
        let reasoning = metric(&json, "usage_reasoning_tokens", key);
        match json["output_token_count"][key].as_f64() {
            Some(otc) => assert!(
                (otc - (completion - reasoning)).abs() < 1e-6,
                "output_token_count.{key} ({otc}) should match usage_completion - usage_reasoning ({})",
                completion - reasoning
            ),
            None => assert!(
                (completion - reasoning).abs() < 1e-6,
                "output_token_count.{key} may be absent only when visible output is zero; completion={completion}, reasoning={reasoning}"
            ),
        }

        let rtc = metric(&json, "reasoning_token_count", key);
        assert!(
            (rtc - reasoning).abs() < 1e-6,
            "reasoning_token_count.{key} ({rtc}) should match usage_reasoning_tokens.{key} ({reasoning})"
        );
    }

    assert!(
        json.get("usage_prompt_tokens_diff_pct").is_none(),
        "usage_prompt_tokens_diff_pct should not be present"
    );
    assert!(
        json.get("usage_completion_tokens_diff_pct").is_none(),
        "usage_completion_tokens_diff_pct should not be present"
    );
    assert!(
        json.get("usage_reasoning_tokens_diff_pct").is_none(),
        "usage_reasoning_tokens_diff_pct should not be present"
    );
    assert!(
        json.get("usage_discrepancy_count").is_none(),
        "usage_discrepancy_count should not be present"
    );
}

#[tokio::test]
async fn test_sglang_replay_preserves_server_usage_on_the_second_turn() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        ..Default::default()
    })
    .await;
    let input = write_jsonl(
        h.artifact_path(),
        "sglang server usage.jsonl",
        &[serde_json::json!({
            "session_id": "sglang-server-usage",
            "turns": [
                {"raw_token_ids": [11, 12]},
                {"raw_token_ids": [21]}
            ]
        })],
    );
    let result = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type sglang_generate \
             --endpoint-path /sglang/generate --streaming --input-file \"{}\" \
             --custom-dataset-type multi_turn --num-conversations 1 --concurrency 1 \
             --output-tokens-mean 2 --output-tokens-stddev 0 --export-level raw \
             --use-server-token-count --ui simple --tokenizer builtin",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(
        result.success(),
        "SGLang replay failed: {}",
        result.output()
    );
    let mut raw = result.artifacts.raw_records();
    raw.sort_by_key(|record| record["metadata"]["turn_index"].as_u64());
    assert_eq!(raw.len(), 2);
    assert_eq!(raw[0]["payload"]["input_ids"], serde_json::json!([11, 12]));
    assert_eq!(
        raw[1]["payload"]["input_ids"],
        serde_json::json!([11, 12, 11, 12, 21])
    );
    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), 2);
    for (wire, prompt) in raw.iter().zip([2, 5]) {
        assert_eq!(wire["status"].as_u64(), Some(200));
        assert!(wire.get("error").is_none_or(serde_json::Value::is_null));
        let usage = wire["responses"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|response| response["packets"].as_array().unwrap())
            .filter(|packet| packet["name"] == "data")
            .filter_map(|packet| {
                serde_json::from_str::<serde_json::Value>(packet["value"].as_str().unwrap()).ok()
            })
            .filter_map(|frame| frame.get("meta_info").cloned())
            .next_back()
            .expect("terminal wire usage");
        assert_eq!(usage["prompt_tokens"].as_u64(), Some(prompt));
        assert_eq!(usage["completion_tokens"].as_u64(), Some(2));
        let record = records
            .iter()
            .find(|record| record["metadata"]["x_request_id"] == wire["metadata"]["x_request_id"])
            .expect("metric record matching raw request ID");
        for (name, expected) in [
            ("usage_prompt_tokens", prompt),
            ("usage_completion_tokens", 2),
            ("usage_total_tokens", prompt + 2),
            ("input_sequence_length", prompt),
        ] {
            assert_eq!(
                record["metrics"][name]["value"].as_f64(),
                Some(expected as f64)
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_sglang_replay_missing_usage_counts_exact_sent_ids_only_in_client_mode() {
    use axum::{
        Json, Router,
        http::{HeaderMap, header},
        routing::post,
    };

    for server_counts in [false, true] {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
        let app = Router::new().route("/sglang/generate", post(move |headers: HeaderMap, Json(body): Json<serde_json::Value>| {
            let sender = sender.clone();
            async move {
                let id = headers.get("x-request-id").expect("request ID").to_str().expect("text request ID").to_owned();
                sender.try_send((id, body)).expect("exactly two fixture requests");
                ([(header::CONTENT_TYPE, "text/event-stream")], "data: {\"output_ids\":[11,12],\"meta_info\":{\"finish_reason\":\"length\"}}\n\n")
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind replay fixture");
        let url = format!("http://{}", listener.local_addr().expect("fixture address"));
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("serve replay fixture")
        });
        let h = AIPerfHarness::new().await;
        let input = write_jsonl(
            h.artifact_path(),
            "missing-provider replay.jsonl",
            &[serde_json::json!({
                "session_id": "missing-provider-replay",
                "turns": [{"raw_token_ids": [11, 12]}, {"raw_token_ids": [21]}]
            })],
        );
        let mode = if server_counts {
            "--use-server-token-count"
        } else {
            ""
        };
        let result = h.run_timeout(
            &format!(
                "--model {DEFAULT_MODEL} --url {url} --endpoint-type sglang_generate \
             --endpoint-path /sglang/generate --streaming --input-file \"{}\" \
             --custom-dataset-type multi_turn --num-conversations 1 --concurrency 1 \
             --workers-max 1 --output-tokens-mean 2 --output-tokens-stddev 0 \
             --wait-for-model-timeout 0 --export-level raw --ui simple --tokenizer builtin {mode}",
                input.display()
            ),
            300,
        );
        server.abort();
        let stopped = server.await.expect_err("owned fixture task aborted");
        assert!(stopped.is_cancelled());
        assert!(result.success(), "replay failed: {}", result.output());
        let mut raw = result.artifacts.raw_records();
        raw.sort_by_key(|record| record["metadata"]["turn_index"].as_u64());
        assert_eq!(raw.len(), 2);
        assert_eq!(
            raw.iter()
                .map(|record| record["metadata"]["turn_index"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(raw[0]["payload"]["input_ids"], serde_json::json!([11, 12]));
        assert_eq!(
            raw[1]["payload"]["input_ids"],
            serde_json::json!([11, 12, 11, 12, 21])
        );
        let witnesses = [
            receiver.try_recv().expect("first request witness"),
            receiver.try_recv().expect("second request witness"),
        ];
        assert!(receiver.try_recv().is_err(), "no extra request witnesses");
        let records = result.artifacts.jsonl();
        assert_eq!(records.len(), 2);
        for (wire, prompt) in raw.iter().zip([2, 5]) {
            assert_eq!(wire["status"], 200);
            assert!(wire.get("error").is_none_or(serde_json::Value::is_null));
            let request_id = wire["metadata"]["x_request_id"]
                .as_str()
                .expect("raw request ID");
            let witness = witnesses
                .iter()
                .find(|(id, _)| id == request_id)
                .expect("server request matching raw ID");
            assert_eq!(witness.1, wire["payload"]);
            let record = records
                .iter()
                .find(|record| {
                    record["metadata"]["x_request_id"] == wire["metadata"]["x_request_id"]
                })
                .expect("matching metric record");
            for (name, expected) in [
                ("usage_prompt_tokens", prompt),
                ("usage_completion_tokens", 2),
                ("usage_total_tokens", prompt + 2),
            ] {
                if server_counts {
                    assert!(
                        record["metrics"].get(name).is_none(),
                        "server mode must not synthesize {name}: {record}"
                    );
                } else {
                    assert_eq!(
                        record["metrics"][name]["value"].as_f64(),
                        Some(expected as f64),
                        "{name}: {record}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn test_server_token_counts_match_primary_metrics_non_streaming() {
    run_server_token_counts_case(false, "").await;
}

#[tokio::test]
async fn test_server_token_counts_match_primary_metrics_streaming() {
    run_server_token_counts_case(
        true,
        r#"--extra-inputs '{"stream_options": {"include_usage": true}}'"#,
    )
    .await;
}
