// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pinned chat vectors and assertions shared by default pure and native transport replay.

use super::*;
use serde_json::Map;

const GOLDEN: &str = include_str!("../goldens/chat_command_oracle.json");
// Capture provenance, independent of the live grader protocol identity.
const FIXTURE_CAPTURE_REVISION: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";

/// Cases whose recorded oracle outcome intentionally differs from native
/// (exact-set equality with the golden's declared cases is asserted).
///
/// No usage case belongs on this list: chat reads usage through
/// `aiperf_core::model::exchange::usage::UsageView`, the shared owner, so
/// every usage case matches the oracle exactly.
///
/// A divergence the golden cannot carry, recorded so a regeneration does not
/// silently lose it: `url-query-path-order`. None of the 16 `url_cases` carries
/// a query string, so the replay below never exercises this. The pinned oracle's
/// `_chat_completions_url` (`chat.py`) appends the
/// endpoint suffix to the *whole* URL, so `http://h/openai?api-version=X`
/// resolves to `http://h/openai?api-version=X/v1/chat/completions` and the
/// request target on the wire is
/// `POST /openai?api-version=X/v1/chat/completions` — the path segment is buried
/// inside the query. That is a malformed request target, a **suspected oracle
/// defect**, so native `chat_completions_url` splits the query off first and
/// sends `POST /openai/v1/chat/completions?api-version=X` instead, a recorded
/// divergence rather than a silent match. If a query-bearing `url_cases` entry is ever added, the
/// `url_cases` loop must first learn native-block handling — it matches only on
/// `expect.status`/`expect.url` today and never reads a `native` block, and the
/// `url_cases` name list is checked as an exact set, so such an entry currently
/// fails loudly as an unlisted name or a URL mismatch rather than being
/// silently ignored.
const DIVERGENCES: &[&str] = &["nonstring-content", "huge"];

pub(super) fn golden() -> Value {
    let golden: Value = serde_json::from_str(GOLDEN).expect("golden parses");
    assert_eq!(golden["oracle_revision"], FIXTURE_CAPTURE_REVISION);
    assert!(golden["python_version"].as_str().unwrap().starts_with("3."));
    golden
}

pub(super) fn check_native_block(name: &str, native: &Value) {
    assert!(DIVERGENCES.contains(&name), "{name} unlisted divergence");
    assert_eq!(
        native["declared"].as_bool(),
        Some(true),
        "{name} native block must carry the declared marker"
    );
    assert!(
        native["reference"]
            .as_str()
            .is_some_and(|reference| !reference.is_empty()),
        "{name} native block must carry a disposition reference"
    );
}

/// Assert the group's case inventory exactly (uniqueness + set equality).
fn assert_exact_names(group: &str, cases: &[Value], key: &str, expected: &[&str]) {
    let mut names: Vec<&str> = cases
        .iter()
        .map(|case| case[key].as_str().unwrap())
        .collect();
    let total = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), total, "{group}: duplicate case keys");
    let mut expected_sorted: Vec<&str> = expected.to_vec();
    expected_sorted.sort_unstable();
    assert_eq!(names, expected_sorted, "{group}: case inventory changed");
}

/// The metric map the oracle pipeline produces, derived from production
/// stream outputs. Presence rules mirror the oracle: the map is empty for a
/// content-less record; ITL exists for >= 2 output tokens with a positive
/// span; ISL/cache tags exist when the usage extraction finds them.
pub(super) fn derive_metrics(
    first_perf: Option<u128>,
    last_perf: Option<u128>,
    osl: Option<usize>,
    isl: Option<i64>,
    cache_read: Option<i64>,
) -> Map<String, Value> {
    let mut metrics = Map::new();
    if first_perf.is_none() {
        return metrics;
    }
    if let Some(isl) = isl {
        metrics.insert("input_sequence_length".to_string(), Value::from(isl));
    }
    if let Some(cache) = cache_read
        && isl.is_some()
    {
        metrics.insert(
            "usage_prompt_cache_read_tokens".to_string(),
            Value::from(cache),
        );
    }
    if let (Some(first), Some(last)) = (first_perf, last_perf) {
        metrics.insert("time_to_first_token".to_string(), Value::from(first as u64));
        metrics.insert("request_latency".to_string(), Value::from(last as u64));
    }
    if let Some(osl) = osl
        && osl > 0
    {
        metrics.insert(
            "output_sequence_length".to_string(),
            Value::from(osl as u64),
        );
        if let (Some(first), Some(last)) = (first_perf, last_perf)
            && osl >= 2
            && last > first
        {
            let itl = (last - first) as f64 / (osl - 1) as f64;
            metrics.insert("inter_token_latency".to_string(), Value::from(itl));
        }
    }
    metrics
}

fn compare_metric_maps(
    failures: &mut Vec<String>,
    name: &str,
    expected: &Value,
    actual: &Map<String, Value>,
    isl_override: Option<Value>,
    cache_override: Option<Value>,
) {
    let mut expected_map = expected.as_object().unwrap().clone();
    if let Some(isl) = isl_override {
        if isl.is_null() {
            expected_map.remove("input_sequence_length");
        } else {
            expected_map.insert("input_sequence_length".to_string(), isl);
        }
    }
    if let Some(cache) = cache_override {
        if cache.is_null() {
            expected_map.remove("usage_prompt_cache_read_tokens");
        } else {
            expected_map.insert("usage_prompt_cache_read_tokens".to_string(), cache);
        }
    }
    let actual_value = Value::Object(actual.clone());
    let expected_value = Value::Object(expected_map);
    if actual_value != expected_value {
        failures.push(format!(
            "{name}: metrics differ:\nnative: {actual_value}\nexpected: {expected_value}"
        ));
    }
}

pub(super) fn check_pure_cases<'a>(
    golden: &'a Value,
    failures: &mut Vec<String>,
    seen_divergences: &mut Vec<&'a str>,
) {
    // URL resolution.
    assert_exact_names(
        "url_cases",
        golden["url_cases"].as_array().unwrap(),
        "input",
        &[
            "localhost:8000",
            "http://localhost:8000",
            "http://localhost:8000/",
            "http://localhost:8000/v1",
            "http://localhost:8000/v1/",
            "http://localhost:8000/v1/chat/completions",
            "http://localhost:8000/v1/chat/completions/",
            "https://api.example.com",
            "http://localhost:8000/openai",
            "http://localhost:8000/openai/v1",
            // Foreign schemes must resolve with the scheme intact (never
            // rewritten to `http://…`), matching the oracle's
            // `normalize_http_url`.
            "data:8000",
            "ws:8000",
            "wss:8000",
            "mailto:user@example.test",
            "ftp://h:8000",
            "ws://h:8000",
        ],
    );
    for case in golden["url_cases"].as_array().unwrap() {
        let input = case["input"].as_str().unwrap();
        let expect = &case["expect"];
        match (expect["status"].as_str().unwrap(), expect["url"].as_str()) {
            ("ok", Some(expected)) => {
                let actual = chat_completions_url(input);
                if actual != expected {
                    failures.push(format!("url {input}: {actual} != {expected}"));
                }
            }
            ("error", _) => failures.push(format!("url {input}: oracle errored (unanticipated)")),
            _ => {}
        }
    }
    // Message assembly.
    assert_exact_names(
        "message_cases",
        golden["message_cases"].as_array().unwrap(),
        "name",
        &[
            "no-system-empty-history",
            "system-and-history",
            "no-system-with-history",
        ],
    );
    for case in golden["message_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let system: Vec<Value> = case["system"]
            .as_str()
            .map(|prompt| vec![json!({"role": "system", "content": prompt})])
            .unwrap_or_default();
        let history: Vec<Value> = case["history"].as_array().unwrap().clone();
        let user = case["user"].as_str().unwrap();
        let expected = &case["expect"]["messages"];
        let actual = build_messages(&system, &history, user);
        if &actual != expected {
            failures.push(format!("{name}: messages {actual} != {expected}"));
        }
    }
    // Delta splitting: content/reasoning strings, the record decision, and
    // the response-data kind.
    assert_exact_names(
        "delta_cases",
        golden["delta_cases"].as_array().unwrap(),
        "name",
        &[
            "content-only",
            "reasoning-content",
            "reasoning-legacy-key",
            "falsy-null-reasoning-content",
            "falsy-empty-reasoning-content",
            "both-content-and-reasoning",
            "empty-content",
            "empty-delta",
            "null-content",
            "nonstring-content",
            "empty-role-delta",
        ],
    );
    for case in golden["delta_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let expect = &case["expect"];
        let (content, reasoning) = split_delta(&case["delta"]);
        let records = !content.is_empty() || !reasoning.is_empty();
        if let Some(native) = case.get("native") {
            check_native_block(name, native);
            seen_divergences.push(name);
            let declared = &native["expect"];
            let actual = json!({
                "content": content,
                "reasoning": reasoning,
                "records": records,
            });
            let mut expected = declared.clone();
            expected.as_object_mut().unwrap().remove("status");
            if actual != expected {
                failures.push(format!("{name}: native {actual} != declared {expected}"));
            }
            continue;
        }
        let kind = if !reasoning.is_empty() {
            Some("ReasoningResponseData")
        } else if !content.is_empty() {
            Some("TextResponseData")
        } else {
            None
        };
        let expected_kind = expect["response"]
            .as_object()
            .map(|response| response["kind"].as_str().unwrap());
        let actual = json!({
            "content": content,
            "reasoning": reasoning,
            "records": records,
            "kind": kind,
        });
        let expected = json!({
            "content": expect["content"].as_str().unwrap_or(""),
            "reasoning": expect["reasoning"].as_str().unwrap_or(""),
            "records": !expect["response"].is_null(),
            "kind": expected_kind,
        });
        if actual != expected {
            failures.push(format!("{name}: native {actual} != oracle {expected}"));
        }
    }

    // Timeout env parsing, isolated from ambient environment: each case
    // clears or sets BOTH knobs (the authored value or the default), then
    // restores. Error cases pin the named-variable message shape.
    assert_exact_names(
        "timeout_cases",
        golden["timeout_cases"].as_array().unwrap(),
        "name",
        &[
            "defaults",
            "fractional",
            "invalid-string",
            "zero",
            "negative",
            "huge",
        ],
    );
    {
        // The test-level guard (acquired at the top) already serializes env
        // mutation; a second lock of the non-reentrant mutex self-deadlocks.
        for case in golden["timeout_cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let env = case["env"].as_object().unwrap();
            let _guards = [
                ChatEnvRestore::set(
                    CHAT_CONNECT_TIMEOUT_ENV,
                    env.get("AIPERF_CHAT_CONNECT_TIMEOUT")
                        .and_then(Value::as_str)
                        .unwrap_or("10.0"),
                ),
                ChatEnvRestore::set(
                    CHAT_READ_TIMEOUT_ENV,
                    env.get("AIPERF_CHAT_READ_TIMEOUT")
                        .and_then(Value::as_str)
                        .unwrap_or("300.0"),
                ),
            ];
            let connect = chat_timeout(CHAT_CONNECT_TIMEOUT_ENV, 10.0);
            let read = chat_timeout(CHAT_READ_TIMEOUT_ENV, 300.0);
            let expect = &case["expect"];
            let expect_error = match case.get("native") {
                Some(native) => {
                    check_native_block(name, native);
                    seen_divergences.push(name);
                    native["expect"]["status"] == "error"
                }
                None => expect["status"] == "error",
            };
            let actual_ok = connect.is_ok() && read.is_ok();
            if actual_ok == expect_error {
                failures.push(format!(
                    "{name}: native ok={actual_ok} != expected error={expect_error}"
                ));
            }
            if expect_error && let Some(var) = env.keys().next().cloned() {
                let message = connect
                    .as_ref()
                    .err()
                    .or(read.as_ref().err())
                    .map(|error| error.to_string())
                    .unwrap_or_default();
                if !message.contains(var.as_str()) {
                    failures.push(format!(
                        "{name}: native error does not name {var}: {message}"
                    ));
                }
            }
            if !expect_error && let (Ok(connect), Ok(read)) = (&connect, &read) {
                let expected_connect = expect["connect_s"].as_f64().unwrap();
                let expected_read = expect["read_s"].as_f64().unwrap();
                if connect.as_secs_f64() != expected_connect || read.as_secs_f64() != expected_read
                {
                    failures.push(format!(
                        "{name}: native ({}, {}) != oracle ({expected_connect}, {expected_read})",
                        connect.as_secs_f64(),
                        read.as_secs_f64()
                    ));
                }
            }
        }
    }
}

pub(super) fn assert_stats_inventory(golden: &Value) {
    // Supplementary stats replay: production stream_turn output through the
    // production combine_osl/format_stats helpers.
    assert_exact_names(
        "stats_cases",
        golden["stats_cases"].as_array().unwrap(),
        "name",
        &[
            "basic-three-chunks",
            "reasoning-then-content",
            "reasoning-only-reply",
            "empty-deltas-skipped",
            "single-token-no-itl",
            "no-tokens-received",
            "usage-openai-cached",
            "usage-gemini-camel",
            "usage-bedrock",
            "usage-watsonx",
            "usage-openai-flat-cache-key",
            "usage-anthropic-flat-cache-key",
            "usage-cohere-v2",
            "trailing-usage-gap",
            "zero-osl-all-empty",
        ],
    );
}

pub(super) struct StatsObservation {
    pub(super) actual_metrics: Map<String, Value>,
    pub(super) actual_counts: Value,
    pub(super) block: String,
    pub(super) assistant_text: String,
    pub(super) isl: Option<i64>,
    pub(super) cache_read: Option<i64>,
}

pub(super) fn check_stats_case<'a>(
    case: &'a Value,
    actual: StatsObservation,
    failures: &mut Vec<String>,
    seen_divergences: &mut Vec<&'a str>,
) {
    let name = case["name"].as_str().unwrap();
    let expect = &case["expect"];
    let StatsObservation {
        actual_metrics,
        actual_counts,
        block,
        assistant_text,
        isl,
        cache_read,
    } = actual;
    let expected_counts = json!({
        "output_tokens": expect["output_tokens"],
        "reasoning_tokens": expect["reasoning_tokens"],
    });
    if actual_counts != expected_counts {
        failures.push(format!(
            "{name}: native counts {actual_counts} != oracle {expected_counts}"
        ));
    }
    if let Some(native) = case.get("native") {
        check_native_block(name, native);
        seen_divergences.push(name);
        let declared = &native["expect"];
        let expected_block = declared["block"].as_str().unwrap();
        if block != expected_block {
            failures.push(format!(
                "{name}:\nnative:\n{block}\ndeclared:\n{expected_block}"
            ));
        }
        if let Some(declared_isl) = declared.get("isl") {
            let actual_isl = isl.map(Value::from).unwrap_or(Value::Null);
            if &actual_isl != declared_isl {
                failures.push(format!(
                    "{name}: native isl {actual_isl} != declared {declared_isl}"
                ));
            }
        }
        // Raw extraction is asserted independently of whether the Cache
        // line renders (the Gemini case must not lose recognition of
        // cachedContentTokenCount).
        let declared_cache = declared
            .get("cache_extract")
            .cloned()
            .unwrap_or(Value::Null);
        let actual_cache = cache_read.map(Value::from).unwrap_or(Value::Null);
        if actual_cache != declared_cache {
            failures.push(format!(
                "{name}: native raw cache extraction {actual_cache} != declared {declared_cache}"
            ));
        }
        // Non-overridden shared fields still compare against the oracle
        // (assistant_text comes from the production shared computation).
        let expected_text = match declared.get("assistant_text") {
            Some(value) => value.as_str().unwrap(),
            None => expect["assistant_text"].as_str().unwrap(),
        };
        if assistant_text != expected_text {
            failures.push(format!(
                "{name}: native assistant {assistant_text:?} != expected {expected_text:?}"
            ));
        }
        let isl_override = declared.get("isl").cloned();
        let cache_override = declared.get("block").map(|block| {
            if block
                .as_str()
                .unwrap()
                .lines()
                .any(|l| l.starts_with("Cache:"))
            {
                Value::from(25)
            } else {
                Value::Null
            }
        });
        compare_metric_maps(
            failures,
            name,
            &expect["metrics"],
            &actual_metrics,
            isl_override,
            cache_override,
        );
        return;
    }
    let expected_block = expect["block"].as_str().unwrap();
    if block != expected_block {
        failures.push(format!(
            "{name}:\nnative:\n{block}\noracle:\n{expected_block}"
        ));
    }
    compare_metric_maps(
        failures,
        name,
        &expect["metrics"],
        &actual_metrics,
        None,
        None,
    );
}

pub(super) fn finish_assertions(mut seen_divergences: Vec<&str>, failures: Vec<String>) {
    let mut expected_divergences: Vec<&str> = DIVERGENCES.to_vec();
    expected_divergences.sort_unstable();
    seen_divergences.sort_unstable();
    assert_eq!(
        seen_divergences, expected_divergences,
        "DIVERGENCES must exactly match the golden's declared cases"
    );
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
