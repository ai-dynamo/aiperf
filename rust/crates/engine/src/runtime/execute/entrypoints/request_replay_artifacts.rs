// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-only replay artifacts joined from graph records.
//!
//! A Hermès/EXO request-only replay runs on the graph runtime with one
//! single-call trace per recorded call. Each call's static facts (recorded
//! trace, cap, history, recorded reply, source provenance, exclusion) ride on
//! its graph node; every terminal record of the run is joined with them here
//! into `request-replay/{requests,results,provenance}.jsonl`, sorted by call
//! index, redacted, and bounded per fact and in aggregate with explicit
//! truncation markers. Artifacts are written on success and on a deferred
//! execution failure alike.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use aiperf_core::model::graph::input::{
    GraphInputBundle, REQUEST_REPLAY_EXCLUSION_METADATA, REQUEST_REPLAY_NODE_METADATA,
};
use aiperf_core::model::graph::model::ExecutableGraphNode;
use aiperf_core::model::metrics::captured::{CapturedModelOutput, CapturedRecord};
use aiperf_results::report::io::artifact::ArtifactAccess;
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use url::Url;

use aiperf_core::model::exchange::redact::SENSITIVE_HEADER_NAMES;
use aiperf_core::model::exchange::redact::is_sensitive_header_name;
use aiperf_core::model::exchange::redact::redact_diagnostic;

const REQUESTS_ARTIFACT: &str = "request-replay/requests.jsonl";
const RESULTS_ARTIFACT: &str = "request-replay/results.jsonl";
const PROVENANCE_ARTIFACT: &str = "request-replay/provenance.jsonl";
const ARTIFACT_STREAM_COUNT: usize = 3;
const REDACTED_ARTIFACT_VALUE: &str = "<redacted>";

/// Hard output budgets for request-replay JSONL artifacts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RequestReplayArtifactLimits {
    /// Maximum encoded bytes for one JSONL fact, including its newline.
    pub(crate) max_fact_bytes: usize,
    /// Maximum aggregate encoded bytes across all three JSONL artifacts.
    pub(crate) max_total_bytes: usize,
}

impl Default for RequestReplayArtifactLimits {
    fn default() -> Self {
        Self {
            max_fact_bytes: 64 * 1024,
            max_total_bytes: 16 * 1024 * 1024,
        }
    }
}

/// Static facts of one lowered request-only call.
struct RequestReplayCallFacts<'a> {
    facts: &'a Value,
    exclusion: Option<&'a str>,
}

/// Redacted, bounded facts written by one request-only replay.
#[derive(Clone, Debug, Default)]
pub(crate) struct RequestReplayArtifacts {
    /// Request JSON facts retained in call order.
    pub(crate) requests: Vec<Value>,
    /// Result JSON facts retained in call order.
    pub(crate) results: Vec<Value>,
    /// Source-provenance JSON facts retained in call order.
    pub(crate) provenance: Vec<Value>,
}

/// Run-owned join of every request-only call record with its lowered facts.
pub(crate) struct RequestReplayArtifactLog {
    calls: BTreeMap<u64, (Value, Option<String>)>,
    limits: RequestReplayArtifactLimits,
    log: ExecutionLog,
    /// First record that could not be joined; reported when writing.
    join_failure: Option<String>,
}

impl RequestReplayArtifactLog {
    /// Collect the lowered call facts of a request-only replay bundle, or
    /// `None` when the bundle is not a request-only replay.
    pub(crate) fn from_bundle(bundle: &GraphInputBundle) -> Result<Option<Self>> {
        if !bundle.is_request_replay() {
            return Ok(None);
        }
        let mut calls = BTreeMap::new();
        for program in &bundle.programs {
            for node in program.profiling.graph.nodes.values() {
                let ExecutableGraphNode::Llm(llm) = node else {
                    continue;
                };
                let Some(facts) = llm.metadata.get(REQUEST_REPLAY_NODE_METADATA) else {
                    continue;
                };
                let call = RequestReplayCallFacts {
                    facts,
                    exclusion: llm
                        .metadata
                        .get(REQUEST_REPLAY_EXCLUSION_METADATA)
                        .and_then(Value::as_str),
                };
                let call_index = call
                    .facts
                    .get("call_index")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| anyhow!("request replay node facts lack a call index"))?;
                ensure!(
                    calls
                        .insert(
                            call_index,
                            (call.facts.clone(), call.exclusion.map(str::to_owned))
                        )
                        .is_none(),
                    "request replay call index {call_index} is lowered twice"
                );
            }
        }
        Ok(Some(Self {
            calls,
            limits: RequestReplayArtifactLimits::default(),
            log: ExecutionLog::default(),
            join_failure: None,
        }))
    }

    /// Join one terminal record of the run with its call's lowered facts.
    ///
    /// The record's `turn_index` is the global call index the lowering
    /// stamped; it survives even when per-record dimensions are blanked. A
    /// record that names no lowered call is latched and fails the write.
    pub(crate) fn observe(&mut self, record: &CapturedRecord) {
        let ingest = &record.ingest;
        let call_index = u64::from(ingest.turn_index);
        let Some((facts, exclusion)) = self.calls.get(&call_index) else {
            self.join_failure.get_or_insert_with(|| {
                format!("request replay record names unknown call index {call_index}")
            });
            return;
        };
        let trace_identity = facts.get("trace_identity").cloned().unwrap_or(Value::Null);
        // Record timestamps are already relative to the run origin, so the
        // admission stamp is the call's observed scheduling offset.
        let admitted_ns = ingest.admit_ns.unwrap_or(ingest.start_ns);
        self.log.requests.push(json!({
            "call_index": call_index,
            "session_index": ingest.session_num,
            "trace_identity": trace_identity,
            "scheduled_offset_ns": admitted_ns,
            "started_ns": ingest.start_ns,
            "max_output_tokens": facts.get("max_output_tokens"),
            "exclusion": exclusion,
            "messages": facts.get("messages"),
        }));
        self.log.provenance.push(json!({
            "call_index": call_index,
            "trace_identity": trace_identity,
            "recorded_response": facts.get("recorded_response"),
            "source": facts.get("source"),
        }));
        let elapsed_ns = ingest.end_ns.saturating_sub(ingest.start_ns);
        let result = if ingest.canceled {
            json!({
                "call_index": call_index,
                "trace_identity": trace_identity,
                "started_ns": ingest.start_ns,
                "completed_ns": ingest.end_ns,
                "elapsed_ns": elapsed_ns,
                "exclusion": exclusion,
                "cancelled": true,
                "error": "request replay cancelled before transport completion",
            })
        } else if ingest.errored {
            json!({
                "call_index": call_index,
                "trace_identity": trace_identity,
                "started_ns": ingest.start_ns,
                "completed_ns": ingest.end_ns,
                "elapsed_ns": elapsed_ns,
                "exclusion": exclusion,
                "error": redact_diagnostic(
                    ingest
                        .error_details
                        .as_ref()
                        .map_or("request replay call failed", |details| details.message.as_str()),
                ),
            })
        } else {
            let reply = record.output.replay_reply.as_deref();
            let response_text = replay_response_text(&record.output);
            let assistant_message = reply
                .and_then(|reply| reply.assistant_message.clone())
                .or_else(|| {
                    (!response_text.is_empty()).then(|| {
                        json!({
                            "role": "assistant",
                            "content": response_text,
                        })
                    })
                });
            json!({
                "call_index": call_index,
                "trace_identity": trace_identity,
                "started_ns": ingest.start_ns,
                "completed_ns": ingest.end_ns,
                "elapsed_ns": elapsed_ns,
                "exclusion": exclusion,
                "assistant_message": assistant_message,
                "response": {
                    "assistant_message": assistant_message,
                    "response_text": response_text,
                    "finish_reason": reply.and_then(|reply| reply.finish_reason.clone()),
                    "response_id": reply.and_then(|reply| reply.response_id.clone()),
                },
                "completion_tokens": ingest.tokens.output,
            })
        };
        self.log.results.push(result);
    }

    /// Redact, bound and write the three artifacts under `access`, then
    /// report any record that could not be joined.
    pub(crate) fn write(&self, access: &dyn ArtifactAccess) -> Result<RequestReplayArtifacts> {
        let artifacts = materialize_artifacts(&self.log, self.limits)?;
        write_artifacts(access, &artifacts)?;
        if let Some(failure) = &self.join_failure {
            return Err(anyhow!("{failure}"));
        }
        Ok(artifacts)
    }
}

/// Text recorded as a request-replay result's `response_text`: the reply's
/// reasoning-free content split (answer and tool-call text), never the
/// reasoning-inclusive outputs join.
///
/// A reply's split `content_text` wins, including an empty one (a
/// reasoning-only reply). Without a split, whether the producer reported none
/// or no reply was retained, the flat text is used only when no reasoning was
/// captured, because it is then exactly the reasoning-free text; otherwise
/// nothing is recorded rather than let reasoning re-enter the artifact.
fn replay_response_text(output: &CapturedModelOutput) -> &str {
    let split = output
        .replay_reply
        .as_deref()
        .and_then(|reply| reply.content_text.as_deref());
    match split {
        Some(visible) => visible,
        None if output.reasoning_text.is_none() => {
            output.response_text.as_deref().unwrap_or_default()
        }
        None => "",
    }
}

#[derive(Default)]
struct ExecutionLog {
    requests: Vec<Value>,
    results: Vec<Value>,
    provenance: Vec<Value>,
}

fn materialize_artifacts(
    log: &ExecutionLog,
    limits: RequestReplayArtifactLimits,
) -> Result<RequestReplayArtifacts> {
    let mut requests = log.requests.clone();
    let mut results = log.results.clone();
    let mut provenance = log.provenance.clone();
    sort_by_call_index(&mut requests);
    sort_by_call_index(&mut results);
    sort_by_call_index(&mut provenance);

    let stream_budget = limits.max_total_bytes / ARTIFACT_STREAM_COUNT;
    let extra_bytes = limits.max_total_bytes % ARTIFACT_STREAM_COUNT;
    let requests = bound_facts(
        "request",
        requests,
        limits.max_fact_bytes,
        stream_budget + usize::from(extra_bytes > 0),
    )?;
    let results = bound_facts(
        "result",
        results,
        limits.max_fact_bytes,
        stream_budget + usize::from(extra_bytes > 1),
    )?;
    let provenance = bound_facts(
        "provenance",
        provenance,
        limits.max_fact_bytes,
        stream_budget,
    )?;
    Ok(RequestReplayArtifacts {
        requests,
        results,
        provenance,
    })
}

fn sort_by_call_index(facts: &mut [Value]) {
    facts.sort_by_key(|fact| fact.get("call_index").and_then(Value::as_u64));
}

fn bound_facts(
    fact_kind: &str,
    facts: Vec<Value>,
    max_fact_bytes: usize,
    stream_budget: usize,
) -> Result<Vec<Value>> {
    let mut prepared = Vec::with_capacity(facts.len());
    for fact in facts {
        let call_index = fact.get("call_index").and_then(Value::as_u64);
        let mut redacted = redact_value(&fact);
        let mut encoded = encode_jsonl(&redacted)?;
        if encoded.len() > max_fact_bytes {
            redacted = json!({
                "call_index": call_index,
                "fact_kind": fact_kind,
                "omitted": "<redacted>",
                "reason": "fact exceeded configured byte limit",
            });
            encoded = encode_jsonl(&redacted)?;
        }
        ensure!(
            encoded.len() <= max_fact_bytes,
            "request replay bounded {fact_kind} marker exceeds max_fact_bytes"
        );
        prepared.push((redacted, encoded.len()));
    }

    let mut bounded = Vec::new();
    let mut remaining = stream_budget;
    for index in 0..prepared.len() {
        if prepared[index..]
            .iter()
            .try_fold(0usize, |total, (_, encoded_len)| {
                total.checked_add(*encoded_len)
            })
            .is_some_and(|suffix_bytes| suffix_bytes <= remaining)
        {
            bounded.extend(prepared[index..].iter().map(|(fact, _)| fact.clone()));
            break;
        }

        let (fact, encoded_len) = &prepared[index];
        let omitted_after = truncation_marker(fact_kind, &prepared[index + 1..]);
        let omitted_after_len = encode_jsonl(&omitted_after)?.len();
        if encoded_len
            .checked_add(omitted_after_len)
            .is_some_and(|needed| needed <= remaining)
        {
            remaining -= *encoded_len;
            bounded.push(fact.clone());
            continue;
        }

        let omitted = truncation_marker(fact_kind, &prepared[index..]);
        let omitted_len = encode_jsonl(&omitted)?.len();
        ensure!(
            omitted_len <= max_fact_bytes && omitted_len <= remaining,
            "request replay {fact_kind} truncation marker exceeds its reserved budget"
        );
        bounded.push(omitted);
        break;
    }
    Ok(bounded)
}

fn truncation_marker(fact_kind: &str, omitted: &[(Value, usize)]) -> Value {
    let first_call_index = omitted
        .iter()
        .find_map(|(fact, _)| fact.get("call_index").and_then(Value::as_u64));
    let last_call_index = omitted
        .iter()
        .rev()
        .find_map(|(fact, _)| fact.get("call_index").and_then(Value::as_u64));
    json!({
        "fact_kind": fact_kind,
        "truncated": true,
        "omitted_count": omitted.len(),
        "first_omitted_call_index": first_call_index,
        "last_omitted_call_index": last_call_index,
    })
}

fn redact_value(value: &Value) -> Value {
    let mut redacted = value.clone();
    redact_value_in_place(&mut redacted, false);
    redacted
}

fn redact_value_in_place(value: &mut Value, is_header_map: bool) {
    match value {
        Value::Object(fields) => {
            for (name, child) in fields {
                if is_sensitive_field_name(name)
                    || (is_header_map && is_replay_header_name_sensitive(name))
                {
                    *child = Value::String(REDACTED_ARTIFACT_VALUE.to_owned());
                } else {
                    redact_value_in_place(child, name.eq_ignore_ascii_case("headers"));
                }
            }
        }
        Value::Array(values) => {
            for child in values {
                redact_value_in_place(child, is_header_map);
            }
        }
        Value::String(text) if string_contains_credential(text) => {
            *text = REDACTED_ARTIFACT_VALUE.to_owned();
        }
        _ => {}
    }
}

fn is_sensitive_field_name(name: &str) -> bool {
    matches!(
        normalize_credential_name(name).as_str(),
        "apikey"
            | "xapikey"
            | "accesstoken"
            | "authtoken"
            | "bearertoken"
            | "token"
            | "secret"
            | "password"
            | "authorization"
            | "proxyauthorization"
            | "ocpapimsubscriptionkey"
            | "xgoogapikey"
            | "xfunctionskey"
            | "aegsaskey"
            | "xamzsecuritytoken"
    )
}

/// The canonical header gate, plus punctuation-insensitive spellings of the
/// canonical exact names (`X.Api.Key`, `x_goog_api_key`).
fn is_replay_header_name_sensitive(name: &str) -> bool {
    if is_sensitive_header_name(name) {
        return true;
    }
    NORMALIZED_SENSITIVE_HEADER_NAMES.contains(&normalize_credential_name(name))
}

/// [`SENSITIVE_HEADER_NAMES`] normalized once.
static NORMALIZED_SENSITIVE_HEADER_NAMES: LazyLock<Vec<String>> = LazyLock::new(|| {
    SENSITIVE_HEADER_NAMES
        .iter()
        .map(|canonical| normalize_credential_name(canonical))
        .collect()
});

fn normalize_credential_name(name: &str) -> String {
    name.chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn string_contains_credential(text: &str) -> bool {
    if let Ok(parsed) = serde_json::from_str::<Value>(text) {
        let mut redacted = parsed.clone();
        redact_value_in_place(&mut redacted, false);
        if redacted != parsed {
            return true;
        }
    }
    if Url::parse(text).is_ok_and(|url| !url.username().is_empty() || url.password().is_some()) {
        return true;
    }

    // Keep free-form artifact detection aligned with the repository diagnostic
    // redactor. This covers every sensitive header spelling, including values
    // that contain whitespace or punctuation after the credential marker.
    redact_diagnostic(text) != text
}

fn encode_jsonl(value: &Value) -> Result<Vec<u8>> {
    let mut encoded = serde_json::to_vec(value)?;
    encoded.push(b'\n');
    Ok(encoded)
}

fn write_artifacts(access: &dyn ArtifactAccess, artifacts: &RequestReplayArtifacts) -> Result<()> {
    for (path, facts) in [
        (REQUESTS_ARTIFACT, &artifacts.requests),
        (RESULTS_ARTIFACT, &artifacts.results),
        (PROVENANCE_ARTIFACT, &artifacts.provenance),
    ] {
        let mut bytes = Vec::new();
        for fact in facts {
            bytes.extend_from_slice(&encode_jsonl(fact)?);
        }
        access
            .create(path, &bytes)
            .map_err(|error| anyhow!("writing request replay artifact {path}: {error}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `headers` map is walked with the header gate, so names only that
    /// list carries are redacted while an ordinary header is kept. `Cookie`
    /// normalizes to `cookie` and `X-Auth-Token` to `xauthtoken`, neither of
    /// which the field-name list carries, so this pins the header gate itself
    /// rather than the field-name path.
    #[test]
    fn header_maps_redact_names_only_the_header_gate_carries() {
        let value = json!({
            "headers": {
                "Cookie": "session=abc",
                "X-Auth-Token": "tok",
                "Content-Type": "application/json",
            }
        });
        assert_eq!(
            redact_value(&value),
            json!({
                "headers": {
                    "Cookie": "<redacted>",
                    "X-Auth-Token": "<redacted>",
                    "Content-Type": "application/json",
                }
            })
        );
    }

    fn fact(call_index: u64, padding: usize) -> Value {
        json!({"call_index": call_index, "padding": "x".repeat(padding)})
    }

    /// Every stream is sorted by call index regardless of completion order,
    /// and a credential anywhere in a fact is redacted before it is written.
    #[test]
    fn artifacts_sort_by_call_index_and_redact_credentials() {
        let log = ExecutionLog {
            requests: vec![fact(2, 0), json!({"call_index": 0, "api_key": "secret"})],
            results: vec![fact(1, 0), fact(0, 0)],
            provenance: vec![fact(0, 0)],
        };
        let artifacts =
            materialize_artifacts(&log, RequestReplayArtifactLimits::default()).unwrap();
        assert_eq!(artifacts.requests[0]["call_index"], 0);
        assert_eq!(artifacts.requests[0]["api_key"], REDACTED_ARTIFACT_VALUE);
        assert_eq!(artifacts.requests[1]["call_index"], 2);
        assert_eq!(artifacts.results[0]["call_index"], 0);
    }

    /// Free-form credential spellings in a sent history, structural credential
    /// fields and header names in provenance, and URL user-info are redacted,
    /// while ordinary headers and text survive.
    #[test]
    fn artifacts_redact_free_form_structural_and_url_credentials() {
        let log = ExecutionLog {
            requests: vec![json!({
                "call_index": 0,
                "messages": [{
                    "role": "user",
                    "content": "Authorization: Bearer request secret with spaces; x-goog-api-key: goog secret"
                }, {"role": "user", "content": "plain request"}],
            })],
            results: vec![json!({
                "call_index": 0,
                "response": {"response_text": "https://user:pass@example.invalid/path"},
            })],
            provenance: vec![json!({
                "call_index": 0,
                "source": {
                    "api_key": "provenance secret",
                    "headers": {
                        "X-Goog-Api-Key": "goog-structural-secret",
                        "X-Amz-Security-Token": "amz-structural-secret",
                        "X-Custom-Tracking": "provenance-safe",
                    },
                },
            })],
        };
        let artifacts =
            materialize_artifacts(&log, RequestReplayArtifactLimits::default()).unwrap();
        let messages = &artifacts.requests[0]["messages"];
        assert_eq!(messages[0]["content"], REDACTED_ARTIFACT_VALUE);
        assert_eq!(messages[1]["content"], "plain request");
        assert_eq!(
            artifacts.results[0]["response"]["response_text"],
            REDACTED_ARTIFACT_VALUE
        );
        let source = &artifacts.provenance[0]["source"];
        assert_eq!(source["api_key"], REDACTED_ARTIFACT_VALUE);
        assert_eq!(source["headers"]["X-Goog-Api-Key"], REDACTED_ARTIFACT_VALUE);
        assert_eq!(
            source["headers"]["X-Amz-Security-Token"],
            REDACTED_ARTIFACT_VALUE
        );
        assert_eq!(source["headers"]["X-Custom-Tracking"], "provenance-safe");
    }

    /// An oversized fact becomes an omission marker naming its call, and a
    /// stream over its share of the aggregate budget ends with an explicit
    /// truncation marker instead of silently dropping facts.
    #[test]
    fn artifacts_are_bounded_per_fact_and_in_aggregate_with_markers() {
        let limits = RequestReplayArtifactLimits {
            max_fact_bytes: 256,
            max_total_bytes: 3 * 600,
        };
        let log = ExecutionLog {
            requests: vec![fact(0, 1_000)],
            results: (0..10).map(|index| fact(index, 100)).collect(),
            provenance: Vec::new(),
        };
        let artifacts = materialize_artifacts(&log, limits).unwrap();
        assert_eq!(artifacts.requests.len(), 1);
        assert_eq!(artifacts.requests[0]["call_index"], 0);
        assert_eq!(artifacts.requests[0]["omitted"], REDACTED_ARTIFACT_VALUE);
        let marker = artifacts.results.last().unwrap();
        assert_eq!(marker["truncated"], true);
        assert_eq!(marker["fact_kind"], "result");
        assert_eq!(marker["last_omitted_call_index"], 9);
        let retained = artifacts.results.len() - 1;
        assert_eq!(
            marker["omitted_count"].as_u64().unwrap() as usize + retained,
            10
        );
        for stream in [&artifacts.requests, &artifacts.results] {
            let bytes: usize = stream
                .iter()
                .map(|fact| encode_jsonl(fact).unwrap().len())
                .sum();
            assert!(bytes <= 600, "stream exceeds its budget: {bytes}");
        }
    }

    fn replay_output(
        flat: &str,
        reasoning: Option<&str>,
        content_text: Option<&str>,
    ) -> CapturedModelOutput {
        let mut output = CapturedModelOutput::from_parts(flat, reasoning);
        output.replay_reply = Some(Box::new(
            aiperf_core::model::metrics::captured::CapturedReplayReply {
                content_text: content_text.map(str::to_owned),
                ..Default::default()
            },
        ));
        output
    }

    /// A replay reply's visible content wins over the reasoning-inclusive
    /// flat join, and a reply whose producer reported no content split falls
    /// back to the flat text only when no reasoning was captured.
    #[test]
    fn replay_response_text_prefers_visible_content_and_falls_back_to_flat_text() {
        assert_eq!(
            replay_response_text(&replay_output("hiddenok", Some("hidden"), Some("ok"))),
            "ok"
        );
        assert_eq!(
            replay_response_text(&replay_output("lookup{\"q\":1}", None, None)),
            "lookup{\"q\":1}"
        );
        assert_eq!(
            replay_response_text(&CapturedModelOutput::from_parts("flat", None)),
            "flat"
        );
        assert_eq!(replay_response_text(&replay_output("", None, None)), "");
    }

    /// Reasoning never re-enters a replay result: a reasoning-only reply
    /// (empty split content), a reply with reasoning but no split, and a
    /// record with reasoning but no retained reply all record empty text,
    /// not the reasoning-inclusive flat join.
    #[test]
    fn replay_response_text_never_falls_back_to_reasoning() {
        assert_eq!(
            replay_response_text(&replay_output("hidden", Some("hidden"), Some(""))),
            ""
        );
        assert_eq!(
            replay_response_text(&replay_output("hidden", Some("hidden"), None)),
            ""
        );
        assert_eq!(
            replay_response_text(&CapturedModelOutput::from_parts("hiddenok", Some("hidden"))),
            ""
        );
    }

    /// The header gate applies only under `headers`; the same name elsewhere in
    /// an artifact is not a header and must not be redacted by it.
    #[test]
    fn the_header_gate_does_not_reach_outside_a_headers_map() {
        let value = json!({ "note": { "Cookie": "session=abc" } });
        assert_eq!(redact_value(&value), value);
    }

    /// A completed call whose output was never counted writes
    /// `completion_tokens: null`, never a synthesized `0`. That covers an empty
    /// frame log with no tokenizer or server count, which the observer reports
    /// as absent. A measured count, including a measured zero, is kept verbatim.
    #[test]
    fn completed_results_keep_an_unmeasured_completion_count_null() {
        use aiperf_core::model::metrics::{Phase, RecordIngest};

        let mut log = RequestReplayArtifactLog {
            calls: (0..3_u64)
                .map(|index| {
                    (
                        index,
                        (json!({ "trace_identity": format!("trace-{index}") }), None),
                    )
                })
                .collect(),
            limits: RequestReplayArtifactLimits::default(),
            log: ExecutionLog::default(),
            join_failure: None,
        };
        for (turn_index, output) in [(0_u32, None), (1, Some(0_u64)), (2, Some(3))] {
            let mut ingest = RecordIngest::minimal(1_000, 2_000, Phase::Profiling);
            ingest.turn_index = turn_index;
            ingest.tokens.output = output;
            log.observe(&CapturedRecord {
                uuid: uuid::Uuid::from_u128(u128::from(turn_index)),
                x_correlation_id: String::new(),
                output: CapturedModelOutput::from_parts("ok", None),
                raw: None,
                ingest,
            });
        }

        assert_eq!(log.join_failure, None);
        let counts: Vec<&Value> = log
            .log
            .results
            .iter()
            .map(|result| &result["completion_tokens"])
            .collect();
        assert_eq!(counts, [&Value::Null, &json!(0), &json!(3)]);
        assert!(
            log.log
                .results
                .iter()
                .all(|result| result.get("error").is_none() && result.get("cancelled").is_none()),
            "every call must take the completed-result branch: {:?}",
            log.log.results
        );
    }
}
