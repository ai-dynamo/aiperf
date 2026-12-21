// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Raw/template decoded response contracts, separate from public CLI artifact proof.

use aiperf_core::endpoints::{
    Endpoint, EndpointConfig, EndpointRegistry, EndpointType, RawEndpoint, RawEndpointConfig,
    TemplateEndpoint,
};
use aiperf_core::model::exchange::endpoint_models::ParsedResponse;
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use aiperf_core::registry::EndpointId;
use serde_json::{Value, json};

const VECTORS: &str = include_str!("../fixtures/raw_template_response_vectors.json");

fn normalized(parsed: Option<ParsedResponse>) -> Value {
    parsed.map_or(Value::Null, |parsed| {
        serde_json::to_value(parsed.data).unwrap()
    })
}

fn check_contract(endpoint: &str, direct: &dyn Endpoint) {
    let registry = EndpointRegistry::builtin().unwrap();
    let prepared = registry
        .prepare(
            &EndpointId::new(endpoint).unwrap(),
            RawEndpointConfig {
                urls: vec!["http://127.0.0.1:8000".into()],
                template: (endpoint == "template").then(|| r#"{"prompt":"fixture"}"#.into()),
                ..Default::default()
            },
        )
        .unwrap();
    let corpus: Value = serde_json::from_str(VECTORS).unwrap();
    for case in corpus["cases"].as_array().unwrap() {
        let response = ServerResponse {
            perf_ns: 123,
            json: Some(case["response"].clone()),
            raw: Some(case["response"].to_string()),
        };
        for (path, parsed) in [
            ("direct", direct.parse_response(&response).unwrap()),
            ("prepared", prepared.parse_response(&response).unwrap()),
        ] {
            assert_eq!(
                normalized(parsed),
                case["expected_data"],
                "{endpoint}/{path}/{}",
                case["name"]
            );
        }
    }
}

fn check_configured_contract(
    endpoint: &str,
    selector: Option<&str>,
    value: Value,
    expected: Value,
) {
    let (endpoint_type, direct): (_, &dyn Endpoint) = match endpoint {
        "raw" => (EndpointType::Raw, &RawEndpoint),
        "template" => (EndpointType::Template, &TemplateEndpoint),
        _ => panic!("unknown contract endpoint {endpoint}"),
    };
    let raw_config = RawEndpointConfig {
        urls: vec!["http://127.0.0.1:8000".into()],
        template: (endpoint == "template").then(|| r#"{"prompt":"fixture"}"#.into()),
        response_field: selector.map(str::to_owned),
        ..Default::default()
    };
    let config = EndpointConfig::from_raw(endpoint_type, raw_config.clone());
    let prepared = EndpointRegistry::builtin()
        .unwrap()
        .prepare(&EndpointId::new(endpoint).unwrap(), raw_config)
        .unwrap();
    let response = ServerResponse {
        perf_ns: 123,
        raw: Some(value.to_string()),
        json: Some(value),
    };
    let actual = [
        normalized(
            direct
                .parse_response_with_config(&response, &config)
                .unwrap(),
        ),
        normalized(prepared.parse_response(&response).unwrap()),
    ];
    assert_eq!(
        actual,
        [expected.clone(), expected],
        "{endpoint}/{selector:?}: configured direct, prepared"
    );
}

#[test]
fn template_nonstring_payload_template_is_invalid_config_but_raw_is_unchanged() {
    let registry = EndpointRegistry::builtin().unwrap();
    for (value, kind) in [
        (json!(42), "number"),
        (json!(false), "boolean"),
        (Value::Null, "null"),
        (json!([]), "array"),
        (json!({"secret": "never echo"}), "object"),
    ] {
        for template in [None, Some(r#"{"prompt":"fixture"}"#.to_owned())] {
            let config = RawEndpointConfig {
                urls: vec!["http://127.0.0.1:8000".into()],
                template,
                extra: Some(
                    [("payload_template".into(), value.clone())]
                        .into_iter()
                        .collect(),
                ),
                ..Default::default()
            };
            let error = registry
                .prepare(&EndpointId::new("template").unwrap(), config.clone())
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("payload_template must be a string"),
                "{error}"
            );
            assert!(error.contains(&format!("got {kind};")), "{error}");
            assert!(!error.contains("never echo"), "{error}");
            let error = registry
                .validate_legacy_config(EndpointConfig::from_raw(
                    EndpointType::Template,
                    config.clone(),
                ))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("payload_template must be a string"),
                "{error}"
            );
            assert!(error.contains(&format!("got {kind};")), "{error}");
            assert!(!error.contains("never echo"), "{error}");
            assert!(
                registry
                    .prepare(&EndpointId::new("raw").unwrap(), config)
                    .is_ok()
            );
        }
    }
    for template in ["nv-embedqa", r#"{"prompt":"fixture"}"#] {
        let config = RawEndpointConfig {
            urls: vec!["http://127.0.0.1:8000".into()],
            extra: Some(
                [("payload_template".into(), json!(template))]
                    .into_iter()
                    .collect(),
            ),
            ..Default::default()
        };
        assert!(
            registry
                .prepare(&EndpointId::new("template").unwrap(), config)
                .is_ok()
        );
    }
}

#[test]
fn template_nonstring_response_field_is_invalid_config_but_raw_keeps_fallback() {
    let registry = EndpointRegistry::builtin().unwrap();
    let response = ServerResponse {
        perf_ns: 123,
        json: Some(json!({"text": "fixture answer"})),
        raw: None,
    };
    for value in [
        json!(42),
        json!(false),
        Value::Null,
        json!([]),
        json!({"secret": "never echo"}),
    ] {
        let config = RawEndpointConfig {
            urls: vec!["http://127.0.0.1:8000".into()],
            template: Some(r#"{"prompt":"fixture"}"#.into()),
            extra: Some([("response_field".into(), value)].into_iter().collect()),
            ..Default::default()
        };
        let error = registry
            .prepare(&EndpointId::new("template").unwrap(), config.clone())
            .unwrap_err()
            .to_string();
        assert!(error.contains("response_field must be a string"), "{error}");
        assert!(!error.contains("never echo"), "{error}");
        let error = registry
            .validate_legacy_config(EndpointConfig::from_raw(
                EndpointType::Template,
                config.clone(),
            ))
            .unwrap_err()
            .to_string();
        assert!(error.contains("response_field must be a string"), "{error}");
        let raw = registry
            .prepare(&EndpointId::new("raw").unwrap(), config)
            .unwrap();
        assert_eq!(
            normalized(raw.parse_response(&response).unwrap()),
            json!({"type": "text", "text": "fixture answer"}),
        );
    }
    for selector in ["text", "nested.answer", "invalid["] {
        let config = RawEndpointConfig {
            urls: vec!["http://127.0.0.1:8000".into()],
            template: Some(r#"{"prompt":"fixture"}"#.into()),
            extra: Some(
                [("response_field".into(), json!(selector))]
                    .into_iter()
                    .collect(),
            ),
            ..Default::default()
        };
        assert!(
            registry
                .prepare(&EndpointId::new("template").unwrap(), config)
                .is_ok()
        );
    }
}

fn malformed_choice_chains() -> Vec<Value> {
    vec![
        json!({"choices": [{"text": "", "message": {"content": 5}, "delta": {"content": "fixture answer"}}]}),
        json!({"choices": [{"text": "", "message": {"content": [{"type": "text", "text": "x"}]}, "delta": {"content": "fixture answer"}}]}),
        json!({"choices": [{"text": 5, "message": {"content": "fixture answer"}}]}),
        json!({"choices": [{"message": "oops", "delta": {"content": "fixture answer"}}]}),
        json!({"choices": [{"text": "", "message": "oops", "delta": {"content": "fixture answer"}}]}),
        json!({"choices": [{"message": {"content": ""}, "delta": {"content": 7}}]}),
    ]
}

#[test]
fn raw_truthy_malformed_choice_fields_are_not_skipped() {
    for body in malformed_choice_chains() {
        check_configured_contract("raw", None, body, Value::Null);
    }
}

#[test]
fn template_truthy_malformed_choice_fields_are_not_skipped() {
    for body in malformed_choice_chains() {
        check_configured_contract("template", None, body, Value::Null);
    }
}

#[test]
fn raw_and_template_falsy_choice_fields_preserve_lazy_precedence() {
    for endpoint in ["raw", "template"] {
        let expected = json!({"type": "text", "text": "fixture answer"});
        for value in [
            Value::Null,
            json!(false),
            json!(0),
            json!(""),
            json!([]),
            json!({}),
        ] {
            for body in [
                json!({"choices": [{"text": value, "message": {"content": "fixture answer"}, "delta": 5}]}),
                json!({"choices": [{"message": value, "delta": {"content": "fixture answer"}}]}),
                json!({"choices": [{"text": "", "message": {"content": value}, "delta": {"content": "fixture answer"}}]}),
            ] {
                check_configured_contract(endpoint, None, body, expected.clone());
            }
        }
        for body in [
            json!({"choices": [{"text": "fixture answer", "message": "oops", "delta": 5}]}),
            json!({"choices": [{"message": {"content": "fixture answer"}, "delta": "oops"}]}),
        ] {
            check_configured_contract(endpoint, None, body, expected.clone());
        }
    }
}

#[test]
fn raw_expression_reference_results_retry_original_body() {
    for selector in ["&text", "not_null(&text)", "[&text][0]", "text.&foo"] {
        check_configured_contract(
            "raw",
            Some(selector),
            json!({"text": "fixture answer"}),
            json!({"type": "text", "text": "fixture answer"}),
        );
    }
}

#[test]
fn template_expression_reference_results_remain_misses() {
    for selector in ["&text", "not_null(&text)", "[&text][0]", "text.&foo"] {
        check_configured_contract(
            "template",
            Some(selector),
            json!({"text": "fixture answer"}),
            Value::Null,
        );
    }
}

#[test]
fn raw_and_template_do_not_reject_server_text_resembling_expression_debug() {
    for endpoint in ["raw", "template"] {
        check_configured_contract(
            endpoint,
            Some("text"),
            json!({"text": "<expression: legitimate server text>"}),
            json!({"type": "text", "text": "<expression: legitimate server text>"}),
        );
    }
}

#[test]
fn raw_strict_selected_array_misses_retry_text_but_template_does_not() {
    for selected in [
        json!([0.25, "a"]),
        json!([true, false]),
        json!([{"a": 1}, 5]),
        json!([[1], []]),
    ] {
        for endpoint in ["raw", "template"] {
            check_configured_contract(
                endpoint,
                Some("selected"),
                json!({"selected": selected, "text": "fixture answer"}),
                if endpoint == "raw" {
                    json!({"type": "text", "text": "fixture answer"})
                } else {
                    Value::Null
                },
            );
        }
    }
}

#[test]
fn raw_matched_unconvertible_selectors_retry_original_body() {
    for (selector, response, expected) in [
        (
            "results[0].score",
            json!({"results": [{"index": 0, "score": 0.9}]}),
            json!({"type": "rankings", "rankings": [{"index": 0, "score": 0.9}]}),
        ),
        (
            "choices[0].message",
            json!({"choices": [{"message": {"content": "fixture answer"}}]}),
            json!({"type": "text", "text": "fixture answer"}),
        ),
    ] {
        check_configured_contract("raw", Some(selector), response, expected);
    }
}

#[test]
fn template_matched_unconvertible_selectors_remain_misses() {
    for (selector, response) in [
        (
            "results[0].score",
            json!({"results": [{"index": 0, "score": 0.9}]}),
        ),
        (
            "choices[0].message",
            json!({"choices": [{"message": {"content": "fixture answer"}}]}),
        ),
    ] {
        check_configured_contract("template", Some(selector), response, Value::Null);
    }
}

#[test]
fn raw_runtime_selector_errors_retry_original_body() {
    check_configured_contract(
        "raw",
        Some("abs(text)"),
        json!({"text": "fixture answer"}),
        json!({"type": "text", "text": "fixture answer"}),
    );
}

#[test]
fn template_runtime_selector_errors_remain_misses() {
    check_configured_contract(
        "template",
        Some("abs(text)"),
        json!({"text": "fixture answer"}),
        Value::Null,
    );
}

#[test]
fn raw_and_template_compile_invalid_selectors_remain_soft() {
    for endpoint in ["raw", "template"] {
        check_configured_contract(
            endpoint,
            Some("results["),
            json!({"text": "fixture answer"}),
            json!({"type": "text", "text": "fixture answer"}),
        );
    }
}

#[test]
fn raw_and_template_configured_selector_controls_preserve_policy() {
    for endpoint in ["raw", "template"] {
        let text = json!({"type": "text", "text": "fixture answer"});
        check_configured_contract(
            endpoint,
            Some("nested.answer"),
            json!({"nested": {"answer": "fixture answer"}, "text": "must not win"}),
            text.clone(),
        );
        for selected in [
            Value::Null,
            json!(false),
            json!(0),
            json!(""),
            json!([]),
            json!({}),
        ] {
            check_configured_contract(
                endpoint,
                Some("selected"),
                json!({"selected": selected, "text": "fixture answer"}),
                if endpoint == "raw" {
                    text.clone()
                } else {
                    Value::Null
                },
            );
        }
        check_configured_contract(
            endpoint,
            Some("missing"),
            json!({"text": "fixture answer"}),
            if endpoint == "raw" {
                text.clone()
            } else {
                Value::Null
            },
        );
        for selector in [None, Some("text")] {
            check_configured_contract(
                endpoint,
                selector,
                json!({"text": "fixture answer"}),
                text.clone(),
            );
        }
        check_configured_contract(
            endpoint,
            None,
            json!({"choices": [{"text": "", "message": {"content": ""}, "delta": {"content": ""}}]}),
            Value::Null,
        );
    }
}

#[test]
fn raw_direct_and_prepared_preserve_valid_response_shapes() {
    check_contract("raw", &RawEndpoint);
}

#[test]
fn template_direct_and_prepared_preserve_valid_response_shapes() {
    check_contract("template", &TemplateEndpoint);
}

/// Documented divergence: the oracle's
/// `if not json_obj:` guard (`template_endpoint.py:166-171`,
/// `response_mixin.py:90-96`) is a *truthiness* test, so it turns a body that
/// parses to a falsy JSON value into that body's literal text. `{}` -> `"{}"`
/// and `[]` -> `"[]"` have captured CLI witnesses; the remaining values
/// (`null` -> `"null"`, `0` -> `"0"`, `0.0` -> `"0.0"`, `false` -> `"false"`,
/// `""` -> `"\"\""`) are inferred from that guard's source rather than
/// measured, and no fixture in the tree backs them. Native treats the same
/// bytes as present JSON, finds no supported content and admits nothing. This
/// pins the native side so the split stays inspectable; it is not a parity
/// claim.
#[test]
fn raw_and_template_reject_a_falsy_json_body_where_the_oracle_returns_its_text() {
    for endpoint in ["raw", "template"] {
        for body in [
            json!({}),
            json!([]),
            Value::Null,
            json!(0),
            json!(0.0),
            json!(false),
            json!(""),
        ] {
            check_configured_contract(endpoint, None, body, Value::Null);
        }
    }
}

/// A body that does not parse as JSON at all is the response text (the pinned
/// oracle @ 62510dc2b corpus case `non_json_text`). Both the direct and the prepared parser must
/// agree.
#[test]
fn raw_and_template_fall_back_to_a_non_json_body_as_text() {
    let registry = EndpointRegistry::builtin().unwrap();
    for (endpoint, direct) in [
        ("raw", &RawEndpoint as &dyn Endpoint),
        ("template", &TemplateEndpoint as &dyn Endpoint),
    ] {
        let prepared = registry
            .prepare(
                &EndpointId::new(endpoint).unwrap(),
                RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:8000".into()],
                    template: (endpoint == "template").then(|| r#"{"prompt":"fixture"}"#.into()),
                    ..Default::default()
                },
            )
            .unwrap();
        let response = ServerResponse {
            perf_ns: 123,
            json: None,
            raw: Some("plain text body".to_owned()),
        };
        let expected = json!({"type": "text", "text": "plain text body"});
        assert_eq!(
            normalized(direct.parse_response(&response).unwrap()),
            expected,
            "{endpoint}/direct"
        );
        assert_eq!(
            normalized(prepared.parse_response(&response).unwrap()),
            expected,
            "{endpoint}/prepared"
        );
    }
}

/// An empty body has no text to fall back to: the oracle returns `None`
/// (corpus case `empty_body`, captured at pin `62510dc2b`).
#[test]
fn raw_and_template_return_no_data_for_an_empty_body() {
    let registry = EndpointRegistry::builtin().unwrap();
    for (endpoint, direct) in [
        ("raw", &RawEndpoint as &dyn Endpoint),
        ("template", &TemplateEndpoint as &dyn Endpoint),
    ] {
        let prepared = registry
            .prepare(
                &EndpointId::new(endpoint).unwrap(),
                RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:8000".into()],
                    template: (endpoint == "template").then(|| r#"{"prompt":"fixture"}"#.into()),
                    ..Default::default()
                },
            )
            .unwrap();
        let response = ServerResponse {
            perf_ns: 123,
            json: None,
            raw: Some(String::new()),
        };
        assert!(
            direct.parse_response(&response).unwrap().is_none(),
            "{endpoint}/direct"
        );
        assert!(
            prepared.parse_response(&response).unwrap().is_none(),
            "{endpoint}/prepared"
        );
    }
}

#[test]
fn raw_and_template_do_not_coerce_malformed_coordinates() {
    let registry = EndpointRegistry::builtin().unwrap();
    for (endpoint, direct) in [
        ("raw", &RawEndpoint as &dyn Endpoint),
        ("template", &TemplateEndpoint as &dyn Endpoint),
    ] {
        let prepared = registry
            .prepare(
                &EndpointId::new(endpoint).unwrap(),
                RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:8000".into()],
                    template: (endpoint == "template").then(|| r#"{"prompt":"fixture"}"#.into()),
                    ..Default::default()
                },
            )
            .unwrap();
        for value in [
            json!([0.25, "a"]),
            json!([[0.25, "a"]]),
            json!({"data": [{"object": "embedding", "embedding": [0.25, "a"]}]}),
        ] {
            let response = ServerResponse {
                perf_ns: 123,
                raw: Some(value.to_string()),
                json: Some(value),
            };
            assert!(direct.parse_response(&response).unwrap().is_none());
            assert!(prepared.parse_response(&response).unwrap().is_none());
        }
    }
}

/// The shared raw/template auto-detection probes `rankings` then `results` for a
/// non-empty array, after embeddings and before text, on both the direct and the
/// prepared path. Only these two endpoints reach *this* generic probe; the
/// three ranking dialects parse their own provider-specific envelopes, and the
/// native-only KServe auto-detect has a separate copy that does not filter an
/// empty array, so this test does not pin KServe's behavior.
#[test]
fn raw_and_template_auto_detect_generic_rankings() {
    let ranking = || json!({"index": 0, "score": 0.9});
    for (response, expected) in [
        // `rankings` and `results` are both accepted probe fields.
        (
            json!({"rankings": [ranking()]}),
            json!({"type": "rankings", "rankings": [ranking()]}),
        ),
        (
            json!({"results": [ranking()]}),
            json!({"type": "rankings", "rankings": [ranking()]}),
        ),
        // `rankings` is probed first and wins when both fields carry a list.
        (
            json!({"rankings": [{"index": 0}], "results": [{"index": 1}]}),
            json!({"type": "rankings", "rankings": [{"index": 0}]}),
        ),
        // A non-list `rankings` value falls through to `results`.
        (
            json!({"rankings": "not-a-list", "results": [{"index": 1}]}),
            json!({"type": "rankings", "rankings": [{"index": 1}]}),
        ),
        // Entries are carried verbatim, including non-object members.
        (
            json!({"rankings": [{"index": 0}, 5]}),
            json!({"type": "rankings", "rankings": [{"index": 0}, 5]}),
        ),
        // Embeddings outrank rankings, rankings outrank text.
        (
            json!({"embeddings": [[0.25]], "rankings": [ranking()]}),
            json!({"type": "embeddings", "embeddings": [[0.25]]}),
        ),
        (
            json!({"rankings": [ranking()], "text": "fixture answer"}),
            json!({"type": "rankings", "rankings": [ranking()]}),
        ),
        // A top-level array of ranking objects is a ranking response.
        (
            json!([ranking()]),
            json!({"type": "rankings", "rankings": [ranking()]}),
        ),
        // Empty ranking collections stay rejected (class c, native retained):
        // the oracle admits `[]` and reports an empty ranking collection, while
        // native filters it and finds no content.
        (json!({"rankings": []}), Value::Null),
        (json!({"results": []}), Value::Null),
        // An empty `rankings` field shadows a populated `results` field in the
        // oracle, which returns on the first list it finds; native skips the
        // empty one and reports the populated collection. Both sides succeed,
        // so this one changes parsed content without changing success totals.
        (
            json!({"rankings": [], "results": [{"index": 1}]}),
            json!({"type": "rankings", "rankings": [{"index": 1}]}),
        ),
        // A mixed object/scalar array is not a ranking array: native requires
        // every member to be an object where the oracle checks only the first.
        (json!([{"index": 0}, 5]), Value::Null),
        // The same first-element check reads a scalar-led mixed array as an
        // embedding batch in the oracle; native declines it on both counts.
        (json!([5, {"index": 0}]), Value::Null),
    ] {
        for endpoint in ["raw", "template"] {
            check_configured_contract(endpoint, None, response.clone(), expected.clone());
        }
    }
}
