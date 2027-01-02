// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Replay the pinned-oracle audio-transcription contract corpus
//! (`fixtures/audio_transcription_contract.json`, generated from
//! the pinned oracle, ai-dynamo/aiperf @ 62510dc2b) through the
//! native endpoint. Cases carrying declared divergences must be listed in
//! DIVERGENCES with their native disposition.

use aiperf_core::endpoints::models::{Media, Turn};
use aiperf_core::endpoints::{EndpointRegistry, PreparedRequest, RawEndpointConfig};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint_models::ParsedResponse;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use aiperf_core::registry::EndpointId;
use serde::Deserialize;
use serde_json::{Map, Value, json};

const PIN: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";
const FIXTURE: &str = include_str!("../fixtures/audio_transcription_contract.json");

/// Cases whose native outcome deliberately differs from the oracle's; each
/// has a recorded disposition and its expected native
/// outcome in `native_expected` below. Empty audio parts now match the
/// oracle and an explicitly empty transcript is dropped to
/// no-content on both sides, so no case diverges.
const DIVERGENCES: &[&str] = &[];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Corpus {
    version: u32,
    native_expectations_kind: String,
    oracle: Oracle,
    observables: Vec<String>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Oracle {
    repo: String,
    revision: String,
    runner: String,
    runtime: Value,
    source_tree_sha256: String,
    source_sha256: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    operation: String,
    input: Input,
    expect: Value,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Input {
    config: Config,
    turns: Vec<TurnSpec>,
    wire: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    extra: Map<String, Value>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct TurnSpec {
    texts: Vec<String>,
    audios: Vec<Vec<String>>,
    model: Option<String>,
    extra_body: Option<Map<String, Value>>,
}

/// The declared native outcomes for DIVERGENCES (see the dispositions above).
/// No case diverges today, so any call is a corpus change that must add its
/// disposition here first.
fn native_expected(name: &str) -> Value {
    panic!("{name} is not a declared divergence")
}

fn normalized(parsed: Option<ParsedResponse>) -> Value {
    parsed.map_or(Value::Null, |parsed| {
        let data = parsed.data.map(|data| match data {
            ResponseData::Text { text } => json!({"type": "TextResponseData", "text": text}),
            other => panic!("audio transcription produced non-text data: {other:?}"),
        });
        json!({"perf_ns": parsed.perf_ns, "data": data, "usage": parsed.usage})
    })
}

fn response(wire: &str, perf_ns: u64) -> ServerResponse {
    ServerResponse {
        perf_ns,
        json: serde_json::from_str(wire).ok(),
        raw: Some(wire.to_owned()),
    }
}

fn run_case(registry: &EndpointRegistry, case: &Case) -> Result<Value, String> {
    let endpoint = registry
        .prepare(
            &EndpointId::new("audio_transcription").unwrap(),
            RawEndpointConfig {
                urls: vec!["http://localhost:8000".into()],
                extra: (!case.input.config.extra.is_empty())
                    .then(|| case.input.config.extra.clone()),
                ..Default::default()
            },
        )
        .map_err(|error| error.to_string())?;
    match case.operation.as_str() {
        "request" => {
            let turns: Vec<_> = case
                .input
                .turns
                .iter()
                .map(|turn| Turn {
                    texts: if turn.texts.is_empty() {
                        Vec::new()
                    } else {
                        vec![Media::new(turn.texts.clone())]
                    },
                    audios: turn
                        .audios
                        .iter()
                        .map(|contents| Media::new(contents.clone()))
                        .collect(),
                    model: turn.model.clone(),
                    extra_body: turn.extra_body.clone(),
                    ..Default::default()
                })
                .collect();
            let before = turns.clone();
            let request = PreparedRequest::new(
                "fixture-model",
                &turns,
                None,
                None,
                CreditPhase::Profiling,
                Some("fixture-request"),
                Some("fixture-session"),
                Some("fixture-conversation"),
            );
            let wire = endpoint
                .format_payload(&request)
                .map_err(|error| error.to_string())?
                .materialize_standalone()
                .map_err(|error| error.to_string())?;
            let repeated = endpoint
                .format_payload(&request)
                .map_err(|error| error.to_string())?
                .materialize_standalone()
                .map_err(|error| error.to_string())?;
            assert_eq!(wire, repeated, "{} repeat dispatch", case.name);
            assert_eq!(turns, before, "{} input mutation", case.name);
            Ok(json!({"status": "ok", "wire": String::from_utf8(wire.to_vec()).unwrap()}))
        }
        "parse" => {
            let parsed = endpoint
                .parse_response(&response(case.input.wire.as_deref().unwrap(), 100))
                .map_err(|error| error.to_string())?;
            Ok(json!({"status": "ok", "parsed": normalized(parsed)}))
        }
        other => panic!("unknown operation {other}"),
    }
}

#[test]
fn audio_transcription_matches_pinned_oracle_vectors() {
    let corpus: Corpus = serde_json::from_str(FIXTURE).unwrap();
    assert_eq!(corpus.version, 1);
    assert_eq!(corpus.oracle.repo, "ai-dynamo/aiperf");
    assert_eq!(corpus.oracle.revision, PIN);
    assert_eq!(corpus.oracle.runner, "oracle-python-full");
    assert!(
        corpus
            .native_expectations_kind
            .contains("not oracle measurements")
    );
    assert!(corpus.oracle.runtime["python"].is_string());
    assert_eq!(corpus.oracle.source_tree_sha256.len(), 64);
    assert!(!corpus.oracle.source_sha256.is_empty());
    assert!(!corpus.observables.is_empty());
    let registry = EndpointRegistry::builtin().unwrap();
    let mut observed_divergences = Vec::new();
    let mut failures = Vec::new();
    for case in &corpus.cases {
        let actual = run_case(&registry, case).unwrap_or_else(|error| {
            eprintln!("{} native error: {error}", case.name);
            json!({"status": "error"})
        });
        // Oracle-exact comparison for EVERY case (the request wire compares
        // as parsed JSON — the captured dict is the multipart field spec and
        // key order is not contractual; parse outcomes compare exactly; error
        // cases compare failure-versus-failure). The observed difference set
        // must equal the declared DIVERGENCES.
        let oracle_match = if case.expect["status"] == "error" {
            actual["status"] == "error"
        } else if case.operation == "request" {
            // An error-status actual has no wire; only a parsed-JSON-equal
            // wire matches the oracle's ok expectation.
            match (actual["wire"].as_str(), case.expect["wire"].as_str()) {
                (Some(actual_wire), Some(expected_wire)) => {
                    serde_json::from_str::<Value>(actual_wire).unwrap()
                        == serde_json::from_str::<Value>(expected_wire).unwrap()
                }
                _ => false,
            }
        } else {
            actual == case.expect
        };
        if !oracle_match {
            observed_divergences.push(case.name.as_str());
        }
        // Declared divergences additionally pin the exact native outcome.
        if DIVERGENCES.contains(&case.name.as_str()) {
            let expected = native_expected(&case.name);
            let matched = if expected["status"] == "error" {
                actual["status"] == "error"
            } else {
                actual == expected
            };
            if !matched {
                failures.push(format!(
                    "{} (declared)\nexpected native: {expected}\nactual: {actual}",
                    case.name
                ));
            }
        } else if !oracle_match {
            failures.push(format!(
                "{} (undeclared)\nexpected: {}\nactual: {actual}",
                case.name, case.expect
            ));
        }
    }
    assert_eq!(
        observed_divergences, DIVERGENCES,
        "observed oracle/native difference set changed"
    );
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
