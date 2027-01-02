// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Preflight over real HTTP, thread and filesystem boundaries.

use crate::capture::run_config::EndpointProfileConfig;
use aiperf_core::clock::Clock;
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
use aiperf_core::model::agent::spec::AgentPresetId;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_eval::runs::preflight::integration_support::{
    MAX_BODY_BYTES, MAX_ERROR_BYTES, PROBE_BACKSTOP_NS, PROBE_READ_IDLE_NS, display_name,
    probe_prepared, sanitized,
};
use aiperf_eval::runs::preflight::{PreflightError, PreflightReport, probe_endpoint};
use serde_json::{Value, json};
use std::rc::Rc;

struct Reply {
    status: u16,
    mime: &'static str,
    body: String,
}
impl Reply {
    fn models() -> Self {
        Self {
            status: 200,
            mime: "application/json",
            body: r#"{"data":[{"id":"m"}]}"#.into(),
        }
    }
    fn stream() -> Self {
        Self { status: 200, mime: "text/event-stream; charset=utf-8", body: concat!(
        "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\"}}]},\"finish_reason\":null}]}\n\n",
        "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"printf preflight\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: {\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3}}\n\n",
        "data: [DONE]\n\n").into() }
    }
}

fn read_request(socket: &mut std::net::TcpStream) -> Vec<u8> {
    use std::io::Read;
    socket
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let mut request = Vec::new();
    let mut block = [0; 4096];
    let header_end = loop {
        let count = socket.read(&mut block).unwrap();
        assert!(count > 0);
        request.extend_from_slice(&block[..count]);
        if let Some(end) = request.windows(4).position(|part| part == b"\r\n\r\n") {
            break end + 4;
        }
    };
    let header = String::from_utf8_lossy(&request[..header_end]);
    let length = header
        .lines()
        .find_map(|line| {
            line.split_once(':')
                .filter(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .map(|(_, value)| value.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    while request.len() < header_end + length {
        let count = socket.read(&mut block).unwrap();
        assert!(count > 0);
        request.extend_from_slice(&block[..count]);
    }
    request
}

// A real loopback wire peer, not a mocked transport. Only test-owned
// threads use blocking I/O; the production path stays Clock-injected.
fn endpoint(
    replies: Vec<Reply>,
) -> (
    PreparedEndpointProfile,
    std::thread::JoinHandle<Vec<Vec<u8>>>,
) {
    use std::io::Write;
    use std::thread::sleep;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let thread = std::thread::spawn(move || {
        let mut requests = Vec::new();
        for reply in replies {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let mut socket = loop {
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "expected preflight request did not arrive"
                        );
                        sleep(std::time::Duration::from_millis(1));
                    }
                    Err(error) => panic!("preflight fixture accept failed: {error}"),
                }
            };
            socket.set_nonblocking(false).unwrap();
            socket
                .set_write_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            requests.push(read_request(&mut socket));
            let mime_header = if reply.mime.is_empty() {
                String::new()
            } else {
                format!("Content-Type: {}\r\n", reply.mime)
            };
            let header = format!(
                "HTTP/1.1 {} Test\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n",
                reply.status,
                mime_header,
                reply.body.len()
            );
            if socket.write_all(header.as_bytes()).is_ok() {
                let _ = socket.write_all(reply.body.as_bytes());
            }
        }
        requests
    });
    let profile: EndpointProfileConfig = serde_json::from_value(
        json!({"type":"chat","urls":[format!("http://{address}/v1")],"model":"m","streaming":true}),
    )
    .unwrap();
    (
        crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap(),
        thread,
    )
}

#[test]
fn ordinary_chat_json_preflight_uses_authored_framing_and_tool_semantics() {
    let reply = Reply {
        status: 200,
        mime: "application/json",
        body: json!({
            "model":"m","choices":[{"message":{
                "content":null,"tool_calls":[{"id":"probe","type":"function",
                "function":{"name":"bash","arguments":"{\"command\":\"printf preflight\"}"}}]},
                "finish_reason":"tool_calls"}],"usage":{"prompt_tokens":2,"completion_tokens":3}
        })
        .to_string(),
    };
    let (mut prepared, server) = endpoint(vec![Reply::models(), reply]);
    prepared.profile.config.streaming = false;
    prepared
        .profile
        .config
        .extra
        .get_or_insert_default()
        .insert(
            "stream_options".into(),
            json!({"include_usage":true,"continuous_usage_stats":true}),
        );
    let report = execute(&prepared, None).unwrap();
    assert!(!report.streamed_for_probe());
    assert!(report.has_valid_tool_arguments() && report.has_usage());
    let requests = server.join().unwrap();
    let offset = requests[1]
        .windows(4)
        .position(|part| part == b"\r\n\r\n")
        .unwrap()
        + 4;
    let body: Value = serde_json::from_slice(&requests[1][offset..]).unwrap();
    assert_eq!(body["stream"], false);
    assert!(body.get("stream_options").is_none());
}

#[test]
fn ordinary_chat_json_failures_never_claim_an_sse_stream() {
    for body in [
        "x".repeat(MAX_BODY_BYTES + 1),
        json!({"choices":[{"message":{},"finish_reason":"tool_calls"}]}).to_string(),
    ] {
        let (mut prepared, server) = endpoint(vec![
            Reply::models(),
            Reply {
                status: 200,
                mime: "application/json",
                body,
            },
        ]);
        prepared.profile.config.streaming = false;
        let error = execute(&prepared, None).unwrap_err();
        assert!(error.to_string().contains("JSON"), "{error}");
        assert!(!error.to_string().contains("SSE"), "{error}");
        assert_eq!(server.join().unwrap().len(), 2);
    }
}

/// Irrelevant wire metadata carries no byte ceiling: a body far beyond a
/// whole-body probe bound projects a valid tool reply and usage.
#[test]
fn ordinary_chat_json_preflight_ignores_metadata_beyond_a_whole_body_ceiling() {
    let reply = Reply {
        status: 200,
        mime: "application/json",
        body: json!({
            "provider_metadata": {"blob": "x".repeat(2 * MAX_BODY_BYTES)},
            "choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"probe","type":"function",
                "function":{"name":"bash","arguments":"{\"command\":\"printf preflight\"}"}}]},
                "finish_reason":"tool_calls"}],
            "usage":{"prompt_tokens":2,"completion_tokens":3}
        })
        .to_string(),
    };
    assert!(reply.body.len() > MAX_BODY_BYTES);
    let (mut prepared, server) = endpoint(vec![Reply::models(), reply]);
    prepared.profile.config.streaming = false;
    let report = execute(&prepared, None).unwrap();
    assert!(!report.streamed_for_probe());
    assert!(report.has_valid_tool_arguments() && report.has_usage());
    assert_eq!(server.join().unwrap().len(), 2);
}

/// Only the preflight-added ceiling is lifted: a user-authored client body
/// cap stays authoritative for the probe, so over-cap metadata still fails.
#[test]
fn ordinary_chat_json_preflight_respects_an_authored_client_body_cap() {
    let reply = Reply {
        status: 200,
        mime: "application/json",
        body: json!({
            "provider_metadata": {"blob": "x".repeat(8192)},
            "choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":2,"completion_tokens":3}
        })
        .to_string(),
    };
    let (mut prepared, server) = endpoint(vec![Reply::models(), reply]);
    prepared.profile.config.streaming = false;
    prepared.profile.client.max_response_body_bytes = Some(4096);
    let error = execute(&prepared, None).unwrap_err();
    assert!(error.to_string().contains("JSON"), "{error}");
    assert!(!error.to_string().contains("SSE"), "{error}");
    assert_eq!(server.join().unwrap().len(), 2);
}

/// Modeled response content stays bounded by the semantic envelope even
/// though the wire body itself is not capped.
#[test]
fn ordinary_chat_json_preflight_enforces_the_semantic_envelope_on_modeled_content() {
    let reply = Reply {
        status: 200,
        mime: "application/json",
        body: json!({
            "choices":[{"message":{"role":"assistant",
                "content":"x".repeat(MAX_BODY_BYTES + 1024)},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":2,"completion_tokens":3}
        })
        .to_string(),
    };
    let (mut prepared, server) = endpoint(vec![Reply::models(), reply]);
    prepared.profile.config.streaming = false;
    let error = execute(&prepared, None).unwrap_err();
    assert!(error.to_string().contains("JSON"), "{error}");
    assert!(!error.to_string().contains("SSE"), "{error}");
    assert_eq!(server.join().unwrap().len(), 2);
}

/// Ignored fields are still syntax-checked: malformed metadata fails the
/// probe as Chat JSON, matching the full-parse consumer contract.
#[test]
fn ordinary_chat_json_preflight_rejects_malformed_ignored_metadata() {
    let mut body = json!({
        "choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":2,"completion_tokens":3}
    })
    .to_string();
    assert_eq!(body.pop(), Some('}'));
    body.push_str(",\"unused\":[0,]}");
    let (mut prepared, server) = endpoint(vec![
        Reply::models(),
        Reply {
            status: 200,
            mime: "application/json",
            body,
        },
    ]);
    prepared.profile.config.streaming = false;
    let error = execute(&prepared, None).unwrap_err();
    assert!(error.to_string().contains("JSON"), "{error}");
    assert!(!error.to_string().contains("SSE"), "{error}");
    assert_eq!(server.join().unwrap().len(), 2);
}

#[test]
fn provider_preflight_uses_one_real_stream_without_a_guessed_models_route() {
    for (dialect, body, path) in [
        (
            "responses",
            concat!(
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"héllo\"}\n\n",
                "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":3,\"output_tokens\":2}}}\n\n"
            ),
            "/v1/responses",
        ),
        (
            "messages",
            concat!(
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n",
                "event: ping\ndata: {\"type\":\"ping\"}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"héllo\"}}\n\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
            ),
            "/v1/messages",
        ),
    ] {
        let (original, server) = endpoint(vec![Reply {
            status: 200,
            mime: "text/event-stream",
            body: body.into(),
        }]);
        let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":dialect,
            "urls":original.profile.config.urls,"model":"m","streaming":true}))
        .unwrap();
        let prepared =
            crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
        let report = execute(&prepared, None).unwrap();
        assert!(!report.models_checked_for_probe());
        assert_eq!(
            report.models_check_reason_for_probe(),
            Some("endpoint_has_no_models_readiness_contract")
        );
        assert!(report.streamed_for_probe() && report.has_usage());
        let requests = server.join().unwrap();
        assert_eq!(requests.len(), 1);
        assert!(String::from_utf8_lossy(&requests[0]).starts_with(&format!("POST {path} ")));
        if dialect == "messages" {
            assert!(
                String::from_utf8_lossy(&requests[0])
                    .to_ascii_lowercase()
                    .contains("anthropic-version: 2023-06-01")
            );
        }
    }
}

#[test]
fn responses_missing_mime_requires_valid_terminal_stream() {
    let delta = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n";
    let terminal = "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":3,\"output_tokens\":2}}}\n\n";
    for (mime, body, admitted) in [
        ("", format!("{delta}{terminal}"), true),
        ("", delta.to_owned(), false),
        ("", "{}".to_owned(), false),
        ("application/json", format!("{delta}{terminal}"), false),
    ] {
        let (original, server) = endpoint(vec![Reply {
            status: 200,
            mime,
            body,
        }]);
        let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"responses","urls":original.profile.config.urls,"model":"m","streaming":true})).unwrap();
        let prepared =
            crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
        let result = execute(&prepared, None);
        if admitted {
            let report = result.unwrap();
            assert!(report.streamed_for_probe() && report.has_usage());
            assert_eq!(report.probe_frame_count_for_probe(), Some(2));
            assert_eq!(report.probe_content_type_for_probe(), Some("missing"));
            // The missing content type is recorded as a labelled warning,
            // not silently accepted.
            assert!(report.inconclusive_reasons().contains(
                &"the endpoint answered the streaming probe without an SSE content type; the body still carried a valid stream"
            ));
        } else {
            let error = result.unwrap_err();
            assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-STREAM"));
            assert_eq!(error.report().probe_status_for_probe(), Some(200));
        }
        server.join().unwrap();
    }
}

#[test]
fn messages_length_probe_requires_clean_provider_terminal() {
    let prefix = concat!(
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":256}}\n\n"
    );
    for suffix in ["", "data: {\"type\":\"message_stop\"}\n\n"] {
        let (original, server) = endpoint(vec![Reply {
            status: 200,
            mime: "text/event-stream",
            body: format!("{prefix}{suffix}"),
        }]);
        let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"messages","urls":original.profile.config.urls,"model":"m","streaming":true})).unwrap();
        let prepared =
            crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
        let result = execute(&prepared, None);
        if suffix.is_empty() {
            assert_eq!(
                result.unwrap_err().report().error_code_for_probe(),
                Some("E-PRE-STREAM")
            );
        } else {
            assert!(result.unwrap().is_probe_truncated());
        }
        server.join().unwrap();
    }
}

#[test]
fn responses_probe_reports_the_effective_explicit_cap() {
    let body = concat!(
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n"
    );
    let (original, server) = endpoint(vec![Reply {
        status: 200,
        mime: "text/event-stream",
        body: body.into(),
    }]);
    let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"responses","urls":original.profile.config.urls,"model":"m","streaming":true,"extra":{"max_output_tokens":128}})).unwrap();
    let prepared = crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
    assert_eq!(
        execute(&prepared, None)
            .unwrap()
            .probe_max_output_tokens_for_probe(),
        Some(128)
    );
    let requests = server.join().unwrap();
    let start = requests[0]
        .windows(4)
        .position(|bytes| bytes == b"\r\n\r\n")
        .unwrap()
        + 4;
    let payload: Value = serde_json::from_slice(&requests[0][start..]).unwrap();
    assert_eq!(payload["max_output_tokens"], 128);
}

#[test]
fn env_header_provenance_mime_echo_is_omitted_at_error_boundary() {
    let secret = "header-env-opaque-canary";
    for dialect in ["responses", "messages"] {
        let (original, server) = endpoint(vec![Reply {
            status: 200,
            mime: "header-env-opaque-canary",
            body: "not SSE".into(),
        }]);
        let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":dialect,"urls":original.profile.config.urls,"model":"m","streaming":true})).unwrap();
        let mut prepared =
            crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
        prepared
            .profile
            .config
            .headers
            .insert("x-ordinary-name".into(), secret.into());
        prepared
            .profile
            .config
            .sensitive_header_names
            .insert("x-ordinary-name".into());
        let error = execute(&prepared, None).unwrap_err();
        assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-STREAM"));
        assert!(!error.to_string().contains(secret));
        assert_eq!(error.to_string(), "the endpoint did not stream (got other)");
        assert_eq!(error.report().probe_content_type_for_probe(), Some("other"));
        assert!(!format!("{error:?}").contains(secret));
        assert_eq!(server.join().unwrap().len(), 1);
    }
}

#[test]
fn provider_preflight_status_errors_are_content_free_and_dialect_appropriate() {
    for dialect in ["responses", "messages"] {
        for (status, code) in [
            (400, "E-PRE-TOOLS"),
            (403, "E-PRE-AUTH"),
            (404, "E-PRE-HTTP"),
        ] {
            let (original, server) = endpoint(vec![Reply {
                status,
                mime: "application/json",
                body: "account-canary-never-display".into(),
            }]);
            let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":dialect,
                "urls":original.profile.config.urls,"model":"m","streaming":true}))
            .unwrap();
            let prepared =
                crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
            let error = execute(&prepared, None).unwrap_err();
            assert_eq!(error.report().error_code_for_probe(), Some(code));
            assert!(!error.to_string().contains("account-canary"));
            assert!(!error.to_string().contains("vLLM"));
            assert!(!error.to_string().contains("after model listing"));
            assert_eq!(server.join().unwrap().len(), 1);
        }
    }
}

#[test]
fn preflight_e2e_unreadable_models_listing_is_a_labelled_warning() {
    for mime in ["", "application/octet-stream"] {
        let (prepared, server) = endpoint(vec![
            Reply {
                mime,
                ..Reply::models()
            },
            Reply::stream(),
        ]);
        let report = execute(&prepared, None).unwrap();
        assert_eq!(server.join().unwrap().len(), 2);
        assert!(!report.models_checked_for_probe());
        assert_eq!(
            report.models_check_reason_for_probe(),
            Some("models_listing_unreadable")
        );
        assert!(report.probe_attempted_for_probe() && report.has_valid_tool_arguments());
    }
    // Non-JSON text and non-`data[].id` shapes are equally inconclusive.
    for body in [
        "not json".to_owned(),
        json!({"data":[{"no-id":1}]}).to_string(),
    ] {
        let (prepared, server) = endpoint(vec![
            Reply {
                status: 200,
                mime: "application/json",
                body,
            },
            Reply::stream(),
        ]);
        let report = execute(&prepared, None).unwrap();
        assert_eq!(server.join().unwrap().len(), 2);
        assert_eq!(
            report.models_check_reason_for_probe(),
            Some("models_listing_unreadable")
        );
    }
    let (prepared, server) = endpoint(vec![Reply::models(), Reply::stream()]);
    assert!(execute(&prepared, None).unwrap().models_checked_for_probe());
    assert_eq!(server.join().unwrap().len(), 2);
}

#[test]
fn preflight_fixture_missing_request_is_bounded() {
    let (prepared, server) = endpoint(vec![Reply::models()]);
    drop(prepared);
    assert!(server.join().is_err());
}

fn execute(
    prepared: &PreparedEndpointProfile,
    key: Option<&str>,
) -> Result<PreflightReport, PreflightError> {
    super::preflight::run_with_large_stack(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(probe_prepared(
            prepared,
            key,
            AgentPresetId::AiperfShellV1,
            aiperf_core::clock::RealClock::new(),
        )))
    })
}

fn golden_error(replies: Vec<Reply>, expected: &str) {
    let (prepared, server) = endpoint(replies);
    let error = execute(&prepared, Some("MY_KEY")).unwrap_err();
    server.join().unwrap();
    assert_eq!(error.to_string(), expected);
    let directory = tempfile::tempdir().unwrap();
    error.report().write(directory.path()).unwrap();
    let report: Value =
        serde_json::from_slice(&std::fs::read(directory.path().join("preflight.json")).unwrap())
            .unwrap();
    assert_eq!(report["non_scoring"], true);
    assert!(report["error_code"].as_str().unwrap().starts_with("E-"));
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
}

#[test]
fn preflight_e2e_auth_401() {
    golden_error(
        vec![Reply {
            status: 401,
            mime: "application/json",
            body: "never retained".into(),
        }],
        "the endpoint refused the credential from $MY_KEY (HTTP 401)",
    );
    golden_error(
        vec![
            Reply::models(),
            Reply {
                status: 401,
                mime: "application/json",
                body: "never retained".into(),
            },
        ],
        "the endpoint refused the credential from $MY_KEY (HTTP 401)",
    );
}

#[test]
fn preflight_e2e_models_listing_http_error_is_a_labelled_warning() {
    // A gateway may refuse or omit the listing route while completions
    // still work: any non-200, non-auth listing status is a labelled
    // warning, and the inference probe remains the readiness signal.
    for status in [400, 404, 500] {
        let (prepared, server) = endpoint(vec![
            Reply {
                status,
                mime: "application/json",
                body: "missing".into(),
            },
            Reply::stream(),
        ]);
        let report = execute(&prepared, None).unwrap();
        assert_eq!(server.join().unwrap().len(), 2);
        assert!(!report.models_checked_for_probe());
        assert_eq!(
            report.models_check_reason_for_probe(),
            Some("models_listing_http_error")
        );
        assert!(report.probe_attempted_for_probe());
        assert!(report.has_valid_tool_arguments());
        assert!(report.inconclusive_reasons().contains(
            &"the models listing returned an HTTP error, so served-model readiness is unverified"
        ));
    }
}

#[test]
fn preflight_e2e_model_missing() {
    // A gateway may filter or paginate the listing: an absent requested
    // model is a labelled warning, and the probe still runs. The served
    // IDs are provider text and stay out of the Protected report.
    let (prepared, server) = endpoint(vec![
        Reply {
            status: 200,
            mime: "application/json",
            body: r#"{"data":[{"id":"other"},{"id":"m-suffix"}]}"#.into(),
        },
        Reply::stream(),
    ]);
    let report = execute(&prepared, None).unwrap();
    assert_eq!(server.join().unwrap().len(), 2);
    assert!(!report.models_checked_for_probe());
    assert_eq!(
        report.models_check_reason_for_probe(),
        Some("model_absent_from_served_listing")
    );
    assert!(report.probe_attempted_for_probe() && report.has_valid_tool_arguments());
    assert!(report.inconclusive_reasons().contains(
        &"the requested model was absent from the models listing (a filtered or paginated listing is inconclusive)"
    ));
    let directory = tempfile::tempdir().unwrap();
    report.write(directory.path()).unwrap();
    let artifact = std::fs::read_to_string(directory.path().join("preflight.json")).unwrap();
    assert!(!artifact.contains("m-suffix"));
}

#[test]
fn preflight_e2e_tools_400() {
    golden_error(
        vec![
            Reply::models(),
            Reply {
                status: 400,
                mime: "application/json",
                body: "tool parser unavailable".into(),
            },
        ],
        "the endpoint rejected a tool-calling request (HTTP 400: tool parser unavailable); native SWE agents need OpenAI tool calling — on vLLM start with --enable-auto-tool-choice --tool-call-parser <parser>",
    );
}

#[test]
fn preflight_e2e_non_sse() {
    golden_error(
        vec![
            Reply::models(),
            Reply {
                status: 200,
                mime: "application/json",
                body: "{}".into(),
            },
        ],
        "the endpoint did not stream (got other)",
    );
}

#[test]
fn preflight_e2e_missing_stream_content_type_is_a_labelled_warning() {
    // A gateway or buffering proxy may drop the content-type header while
    // the body still carries a valid stream: admit with a labelled warning
    // instead of refusing a working endpoint.
    let (prepared, server) = endpoint(vec![
        Reply::models(),
        Reply {
            mime: "",
            ..Reply::stream()
        },
    ]);
    let report = execute(&prepared, None).unwrap();
    server.join().unwrap();
    assert!(report.streamed_for_probe());
    assert_eq!(report.probe_content_type_for_probe(), Some("missing"));
    assert!(report.has_valid_tool_arguments() && report.has_usage());
    assert!(report.inconclusive_reasons().contains(
        &"the endpoint answered the streaming probe without an SSE content type; the body still carried a valid stream"
    ));
    // A missing content type whose body is not a valid stream still
    // refuses: the probe genuinely could not interpret the response.
    let (prepared, server) = endpoint(vec![
        Reply::models(),
        Reply {
            status: 200,
            mime: "",
            body: "{}".into(),
        },
    ]);
    let error = execute(&prepared, None).unwrap_err();
    server.join().unwrap();
    assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-STREAM"));
    assert_eq!(
        error.to_string(),
        "the endpoint did not stream (got missing)"
    );
}

#[test]
fn preflight_e2e_auth_403_listing_is_a_hard_refusal() {
    let (prepared, server) = endpoint(vec![Reply {
        status: 403,
        mime: "application/json",
        body: "forbidden".into(),
    }]);
    let error = execute(&prepared, None).unwrap_err();
    assert_eq!(server.join().unwrap().len(), 1);
    assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-AUTH"));
    assert_eq!(
        error.to_string(),
        "the provider refused the credential or account authority (HTTP 403)"
    );
    assert!(!error.report().probe_attempted_for_probe());
}

#[test]
fn preflight_e2e_tool_call_and_usage_are_non_scoring() {
    let (mut prepared, server) = endpoint(vec![Reply::models(), Reply::stream()]);
    prepared.profile.config.api_key = Some("preflight-canary-123".into());
    let report = execute(&prepared, Some("MY_KEY")).unwrap();
    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        let header_end = request
            .windows(4)
            .position(|part| part == b"\r\n\r\n")
            .unwrap();
        let headers = String::from_utf8_lossy(&request[..header_end]);
        assert!(headers.lines().any(|line| {
            line.eq_ignore_ascii_case("Authorization: Bearer preflight-canary-123")
        }));
    }
    assert!(requests[0].starts_with(b"GET /v1/models "));
    assert!(requests[1].starts_with(b"POST /v1/chat/completions "));
    let end = requests[1]
        .windows(4)
        .position(|part| part == b"\r\n\r\n")
        .unwrap()
        + 4;
    let body: Value = serde_json::from_slice(&requests[1][end..]).unwrap();
    assert_eq!(body["model"], "m");
    assert_eq!(body["stream"], true);
    assert_eq!(body["max_completion_tokens"], 256);
    assert!(body.get("temperature").is_none());
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert_eq!(body["tools"][0]["function"]["name"], "bash");
    let spec =
        aiperf_workloads::agent::presets::resolve(AgentPresetId::AiperfShellV1, 1, "probe", false)
            .unwrap();
    let AgentProgram::ToolLoop(program) = &spec.program;
    let expected: Value = serde_json::from_slice(
        &aiperf_core::model::agent::request_wire::tools_wire(&program.tools).unwrap(),
    )
    .unwrap();
    assert_eq!(body["tools"], expected);
    assert!(report.has_tool_call());
    assert!(report.has_valid_tool_arguments());
    assert!(!report.is_probe_truncated());
    assert!(report.has_usage());
    let directory = tempfile::tempdir().unwrap();
    report.write(directory.path()).unwrap();
    let artifact = std::fs::read_to_string(directory.path().join("preflight.json")).unwrap();
    assert!(!artifact.contains("preflight-canary-123"));
    assert!(!artifact.contains("127.0.0.1"));
    assert!(report.write(directory.path()).is_err());
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(directory.path().join("preflight.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
}

#[test]
fn preflight_e2e_echoed_credential_is_redacted() {
    let secret = "canary-private-value";
    let (mut prepared, server) = endpoint(vec![
        Reply::models(),
        Reply {
            status: 400,
            mime: "application/json",
            body: format!("error: {secret}\nAuthorization: Bearer unknown-key"),
        },
    ]);
    prepared.profile.config.api_key = Some(secret.into());
    let error = execute(&prepared, Some("MY_KEY")).unwrap_err();
    server.join().unwrap();
    assert!(!error.to_string().contains(secret));
    assert!(!format!("{error:?}").contains(secret));
    assert!(!error.to_string().contains("unknown-key"));
    assert!(error.to_string().contains("<redacted provider diagnostic>"));
    let directory = tempfile::tempdir().unwrap();
    error.report().write(directory.path()).unwrap();
    assert!(
        !std::fs::read_to_string(directory.path().join("preflight.json"))
            .unwrap()
            .contains(secret)
    );
}

#[test]
fn preflight_e2e_missing_tools_and_usage_warn() {
    let stream = Reply { status:200, mime:"text/event-stream", body:"data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".into() };
    let (prepared, server) = endpoint(vec![Reply::models(), stream]);
    let report = execute(&prepared, None).unwrap();
    server.join().unwrap();
    assert!(!report.has_tool_call());
    assert!(!report.has_usage());
    assert_eq!(report.error_code_for_probe(), None);
}

#[test]
fn preflight_e2e_malformed_stream_refuses() {
    golden_error(vec![Reply::models(), Reply { status:200, mime:"text/event-stream", body:"data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"unfinished\"},\"finish_reason\":null}]}\n\n".into() }], "the endpoint returned an incomplete, malformed, or oversized SSE stream");
}

/// A stream that closes cleanly with `[DONE]` but never carries a finish
/// reason is still an incomplete reply.
///
/// `[DONE]` is transport framing, not a provider terminal: the Chat dialect's
/// terminal is the finish chunk. Every other observation here is well formed
/// (reasoning content, a complete tool-call fragment, and the usage trailer),
/// so the missing finish reason is the only defect — and it must make the
/// probe refuse rather than read the exchange as conclusive. It must also not
/// reach the length-truncation branch, which would label a reply with no
/// ceiling signal as an exhausted ceiling.
#[test]
fn preflight_e2e_done_without_a_finish_reason_refuses() {
    golden_error(
        vec![
            Reply::models(),
            stream_frames(vec![
                json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"reasoning"},"finish_reason":null}]}),
                json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"printf preflight\"}"}}]},"finish_reason":null}]}),
                json!({"object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3}}),
            ]),
        ],
        "the endpoint returned an incomplete, malformed, or oversized SSE stream",
    );
}

#[test]
fn preflight_e2e_models_and_error_bodies_are_bounded() {
    let (prepared, server) = endpoint(vec![
        Reply {
            status: 200,
            mime: "application/json",
            body: "x".repeat(MAX_BODY_BYTES + 1),
        },
        Reply::stream(),
    ]);
    let report = execute(&prepared, None).unwrap();
    assert_eq!(server.join().unwrap().len(), 2);
    assert!(!report.models_checked_for_probe());
    assert_eq!(
        report.models_check_reason_for_probe(),
        Some("models_listing_unreadable")
    );
    let (prepared, server) = endpoint(vec![
        Reply::models(),
        Reply {
            status: 400,
            mime: "application/json",
            body: "x".repeat(MAX_ERROR_BYTES as usize + 1),
        },
    ]);
    let error = execute(&prepared, None).unwrap_err();
    server.join().unwrap();
    assert!(
        error
            .to_string()
            .contains("response body unavailable or exceeded the preflight bound")
    );
}

fn stream_frames(frames: Vec<Value>) -> Reply {
    let mut body = frames
        .into_iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect::<String>();
    body.push_str("data: [DONE]\n\n");
    Reply {
        status: 200,
        mime: "text/event-stream",
        body,
    }
}

fn chunk(delta: Value, finish: &str) -> Value {
    json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
}

#[test]
fn preflight_e2e_optional_object_matches_native_capture() {
    let mut reply = Reply::stream();
    reply.body = reply
        .body
        .replace("\"object\":\"chat.completion.chunk\",", "");
    let (prepared, server) = endpoint(vec![Reply::models(), reply]);
    let report = execute(&prepared, None).unwrap();
    let requests = server.join().unwrap();
    for request in requests {
        let headers = String::from_utf8_lossy(&request);
        assert!(!headers.to_ascii_lowercase().contains("authorization:"));
    }
    assert!(report.has_tool_call());
    assert!(report.has_valid_tool_arguments());
}

#[test]
fn preflight_e2e_nonstreamed_message_inside_sse_refuses() {
    golden_error(
        vec![
            Reply::models(),
            stream_frames(vec![
                json!({"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"printf preflight\"}"}}]},"finish_reason":"tool_calls"}]}),
            ]),
        ],
        "the endpoint returned an incomplete, malformed, or oversized SSE stream",
    );
}

// The gateway-echoed usage trailer observed on OpenRouter's
// deepseek/deepseek-v4.1-flash upstreams: the finish reason repeats on the
// usage chunk (also as `native_finish_reason`) with an empty assistant
// delta. The accepted behavior tolerates terminal-field echoes that carry no payload.
#[test]
fn preflight_e2e_accepts_gateway_echoed_usage_trailer() {
    let (prepared, server) = endpoint(vec![
        Reply::models(),
        stream_frames(vec![
            json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"bash","arguments":""}}]},"finish_reason":null}]}),
            json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"command\":\"printf preflight\"}"}}]},"finish_reason":"tool_calls"}]}),
            json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"","role":"assistant"},"finish_reason":"tool_calls","native_finish_reason":"tool_calls"}],"usage":{"prompt_tokens":328,"completion_tokens":57,"total_tokens":385}}),
        ]),
    ]);
    let report = execute(&prepared, None).unwrap();
    server.join().unwrap();
    assert!(report.has_tool_call());
    assert!(report.has_valid_tool_arguments());
    assert_eq!(report.usage_reported_for_probe(), Some(true));
}

#[test]
fn preflight_e2e_length_is_inconclusive_not_malformed() {
    let (prepared, server) = endpoint(vec![
        Reply::models(),
        stream_frames(vec![
            chunk(json!({"reasoning_content":"reasoning"}), "length"),
            json!({"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":256}}),
        ]),
    ]);
    let report = execute(&prepared, None).unwrap();
    server.join().unwrap();
    assert!(report.is_probe_truncated());
    assert!(report.has_usage());
    assert!(!report.has_tool_call());
    assert_eq!(report.tool_arguments_valid_for_probe(), None);
    assert_eq!(report.error_code_for_probe(), None);
}

#[test]
fn preflight_e2e_schema_invalid_tool_is_distinct_warning() {
    for arguments in ["{}", "{\"command\":7}"] {
        let (prepared, server) = endpoint(vec![
            Reply::models(),
            stream_frames(vec![chunk(
                json!({"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"bash","arguments":arguments}}]}),
                "tool_calls",
            )]),
        ]);
        let report = execute(&prepared, None).unwrap();
        server.join().unwrap();
        assert!(report.has_tool_call());
        assert!(!report.has_valid_tool_arguments());
        assert_eq!(report.tool_arguments_valid_for_probe(), Some(false));
        assert_eq!(report.error_code_for_probe(), None);
    }
}

#[test]
fn preflight_e2e_safe_token_parameter_diagnostic_survives() {
    golden_error(
        vec![
            Reply::models(),
            Reply {
                status: 400,
                mime: "application/json",
                body: "max_completion_tokens is unsupported; use max_tokens".into(),
            },
        ],
        "the endpoint rejected a tool-calling request (HTTP 400: max_completion_tokens is unsupported; use max_tokens); native SWE agents need OpenAI tool calling — on vLLM start with --enable-auto-tool-choice --tool-call-parser <parser>",
    );
}

#[test]
fn preflight_e2e_keyless_401_is_actionable() {
    let (prepared, server) = endpoint(vec![Reply {
        status: 401,
        mime: "application/json",
        body: "auth required".into(),
    }]);
    let error = execute(&prepared, None).unwrap_err();
    server.join().unwrap();
    assert_eq!(
        error.to_string(),
        "the endpoint requires authentication (HTTP 401); export a key and pass --api-key-env VAR"
    );
}

#[test]
fn preflight_e2e_success_sse_frame_and_total_body_are_bounded() {
    let frame = chunk(json!({"content":"x".repeat(65_536)}), "stop");
    golden_error(
        vec![Reply::models(), stream_frames(vec![frame])],
        "the endpoint returned an incomplete, malformed, or oversized SSE stream",
    );
    let mut reply = stream_frames(vec![chunk(json!({}), "stop")]);
    reply.body = reply.body.trim_end_matches("data: [DONE]\n\n").to_owned();
    reply
        .body
        .push_str(&format!(": {}\n\n", "x".repeat(512)).repeat(2048));
    reply.body.push_str("data: [DONE]\n\n");
    golden_error(
        vec![Reply::models(), reply],
        "the endpoint returned an incomplete, malformed, or oversized SSE stream",
    );
}

#[test]
fn preflight_e2e_deadline_uses_injected_clock() {
    super::preflight::run_with_large_stack(deadline_uses_injected_clock);
}

fn deadline_uses_injected_clock() {
    struct ImmediateDeadline(std::cell::RefCell<Vec<i64>>);
    impl Clock for ImmediateDeadline {
        fn now_ns(&self) -> i64 {
            0
        }
        fn sleep(
            self: Rc<Self>,
            duration_ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            self.0.borrow_mut().push(duration_ns);
            Box::pin(async {})
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"chat","urls":[format!("http://{}/v1",listener.local_addr().unwrap())],"model":"m","streaming":true})).unwrap();
    let prepared = crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
    let clock = Rc::new(ImmediateDeadline(std::cell::RefCell::new(Vec::new())));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let error = runtime
        .block_on(tokio::task::LocalSet::new().run_until(probe_prepared(
            &prepared,
            None,
            AgentPresetId::AiperfShellV1,
            clock.clone(),
        )))
        .unwrap_err();
    assert_eq!(
        error.report().error_code_for_probe(),
        Some("E-PRE-TRANSPORT")
    );
    assert!(clock.0.borrow().contains(&60_000_000_000));
    assert!(!error.report().probe_attempted_for_probe());
}

/// Records every requested sleep; only the selected duration's timer
/// resolves, so one chosen deadline fires and every other wait pends.
struct SelectiveClock {
    slept_ns: std::cell::RefCell<Vec<i64>>,
    fires_ns: i64,
    /// Injected instant. A firing wait advances it by the waited duration so a
    /// deadline that re-checks elapsed time (the read-idle expiry) observes
    /// the bound as elapsed instead of re-arming an instantly-ready wait
    /// forever against a frozen instant.
    now_ns: std::cell::Cell<i64>,
}

impl Clock for SelectiveClock {
    fn now_ns(&self) -> i64 {
        self.now_ns.get()
    }
    fn sleep(
        self: Rc<Self>,
        duration_ns: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
        self.slept_ns.borrow_mut().push(duration_ns);
        let fires = duration_ns == self.fires_ns;
        Box::pin(async move {
            if fires {
                self.now_ns
                    .set(self.now_ns.get().saturating_add(duration_ns));
            } else {
                std::future::pending::<()>().await;
            }
        })
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

/// A responses-dialect peer that opens the SSE stream and never delivers
/// an event. Only the test-owned thread uses blocking I/O.
fn silent_stream_endpoint() -> (PreparedEndpointProfile, std::thread::JoinHandle<()>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        read_request(&mut socket);
        socket
            .write_all(
                b"HTTP/1.1 200 Test\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            )
            .unwrap();
        // Hold the stream open until the client gives up and disconnects;
        // the read deadline keeps a broken test from hanging the harness.
        socket
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        let mut block = [0; 1024];
        let _ = socket.read(&mut block);
    });
    let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"responses","urls":[format!("http://{address}/v1")],"model":"m","streaming":true})).unwrap();
    (
        crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap(),
        server,
    )
}

fn probe_with_clock(
    prepared: &PreparedEndpointProfile,
    clock: Rc<SelectiveClock>,
) -> Result<PreflightReport, PreflightError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(tokio::task::LocalSet::new().run_until(probe_prepared(
        prepared,
        None,
        AgentPresetId::AiperfShellV1,
        clock,
    )))
}

#[test]
fn preflight_e2e_a_silent_stream_stalls_at_the_read_idle_bound() {
    super::preflight::run_with_large_stack(silent_stream_stalls_at_read_idle_bound);
}

fn silent_stream_stalls_at_read_idle_bound() {
    let (prepared, server) = silent_stream_endpoint();
    let clock = Rc::new(SelectiveClock {
        slept_ns: std::cell::RefCell::new(Vec::new()),
        fires_ns: PROBE_READ_IDLE_NS,
        now_ns: std::cell::Cell::new(0),
    });
    let error = probe_with_clock(&prepared, clock.clone()).unwrap_err();
    server.join().unwrap();
    assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-STREAM"));
    assert!(
        error
            .to_string()
            .contains("endpoint preflight stream stalled after"),
        "{error}"
    );
    assert!(
        error.to_string().contains("30 s read-idle bound"),
        "{error}"
    );
    assert!(error.report().probe_attempted_for_probe());
    assert_eq!(clock.now_ns(), PROBE_READ_IDLE_NS);
    assert_eq!(
        clock
            .slept_ns
            .borrow()
            .iter()
            .filter(|&&duration_ns| duration_ns == PROBE_READ_IDLE_NS)
            .count(),
        1,
        "the selected read-idle sleep advanced time once without zero-time re-arming: {:?}",
        clock.slept_ns.borrow()
    );
}

#[test]
fn preflight_e2e_a_stall_below_the_client_deadlines_hits_the_probe_backstop() {
    super::preflight::run_with_large_stack(stall_below_client_deadlines_hits_backstop);
}

fn stall_below_client_deadlines_hits_backstop() {
    // The listener never answers the probe request, and only the backstop
    // timer resolves: every inner client deadline pends forever, so the
    // whole-probe backstop is the only bound that can fire.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"responses","urls":[format!("http://{}/v1",listener.local_addr().unwrap())],"model":"m","streaming":true})).unwrap();
    let prepared = crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
    let clock = Rc::new(SelectiveClock {
        slept_ns: std::cell::RefCell::new(Vec::new()),
        fires_ns: PROBE_BACKSTOP_NS,
        now_ns: std::cell::Cell::new(0),
    });
    let error = probe_with_clock(&prepared, clock.clone()).unwrap_err();
    assert_eq!(
        error.report().error_code_for_probe(),
        Some("E-PRE-TRANSPORT")
    );
    assert!(
        error.to_string().contains(
            "did not finish within its 150 s backstop while awaiting the inference probe response"
        ),
        "{error}"
    );
    assert!(error.report().probe_attempted_for_probe());
    assert!(clock.slept_ns.borrow().contains(&PROBE_BACKSTOP_NS));
}

#[test]
fn the_backstop_preserves_the_completed_models_listing_observation() {
    super::preflight::run_with_large_stack(backstop_preserves_completed_models_listing);
}

fn backstop_preserves_completed_models_listing() {
    // A chat peer that answers the models listing, then accepts the
    // inference probe and never replies: the whole-probe backstop fires
    // during the probe leg, and the error report keeps the completed
    // listing observation instead of resetting to a default report. The
    // clock holds the backstop timer until the server observes the probe
    // request, so the listing round-trip completes on real I/O first; a
    // bounded spin turns a broken client into a failed assertion, never
    // a hang.
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    struct GatedBackstopClock {
        probe_seen: Arc<AtomicBool>,
    }
    impl Clock for GatedBackstopClock {
        fn now_ns(&self) -> i64 {
            0
        }
        fn sleep(
            self: Rc<Self>,
            duration_ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            let gate = self.probe_seen.clone();
            let is_backstop = duration_ns == PROBE_BACKSTOP_NS;
            Box::pin(async move {
                if !is_backstop {
                    return std::future::pending::<()>().await;
                }
                for _ in 0..100_000 {
                    if gate.load(Ordering::SeqCst) {
                        return;
                    }
                    tokio::task::yield_now().await;
                }
            })
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }
    let probe_seen = Arc::new(AtomicBool::new(false));
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn({
        let probe_seen = probe_seen.clone();
        move || {
            use std::io::Write;
            let (mut socket, _) = listener.accept().unwrap();
            read_request(&mut socket);
            let body = br#"{"data":[{"id":"m"}]}"#;
            socket
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .as_bytes(),
                )
                .unwrap();
            socket.write_all(body).unwrap();
            drop(socket);
            // The probe connection: record the request, answer nothing,
            // and hold it open until the client gives up. The accept
            // deadline keeps a broken client from hanging the harness.
            listener.set_nonblocking(true).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let mut socket = loop {
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        if std::time::Instant::now() >= deadline {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(error) => panic!("preflight fixture accept failed: {error}"),
                }
            };
            socket.set_nonblocking(false).unwrap();
            socket
                .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                .unwrap();
            let mut block = [0; 4096];
            let header_end = loop {
                let mut request = Vec::new();
                match std::io::Read::read(&mut socket, &mut block) {
                    Ok(0) | Err(_) => break false,
                    Ok(count) => {
                        request.extend_from_slice(&block[..count]);
                        if request.windows(4).any(|part| part == b"\r\n\r\n") {
                            break true;
                        }
                    }
                }
            };
            probe_seen.store(header_end, Ordering::SeqCst);
            let _ = std::io::Read::read(&mut socket, &mut block);
        }
    });
    let profile: EndpointProfileConfig = serde_json::from_value(
        json!({"type":"chat","urls":[format!("http://{address}/v1")],"model":"m","streaming":true}),
    )
    .unwrap();
    let prepared = crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
    let clock = Rc::new(GatedBackstopClock {
        probe_seen: probe_seen.clone(),
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let error = runtime
        .block_on(tokio::task::LocalSet::new().run_until(probe_prepared(
            &prepared,
            None,
            AgentPresetId::AiperfShellV1,
            clock,
        )))
        .unwrap_err();
    server.join().unwrap();
    assert_eq!(
        error.report().error_code_for_probe(),
        Some("E-PRE-TRANSPORT")
    );
    assert!(
        error.to_string().contains(
            "did not finish within its 150 s backstop while awaiting the inference probe response"
        ),
        "{error}"
    );
    assert!(error.report().probe_attempted_for_probe());
    assert!(
        error.report().models_checked_for_probe(),
        "the completed listing survives the backstop: {:?}",
        error.report()
    );
    assert_eq!(error.report().models_check_reason_for_probe(), None);
}

#[test]
#[ignore = "invoked by the isolated public-entrypoint test"]
fn preflight_env_child() {
    super::preflight::run_with_large_stack(preflight_env_child_body);
}

fn preflight_env_child_body() {
    assert_eq!(std::env::var("AIPERF_TEST_HS4_CHILD").as_deref(), Ok("1"));
    let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"chat","urls":[std::env::var("AIPERF_TEST_HS4_URL").unwrap()],"model":"m","streaming":true,"api_key_env":"AIPERF_TEST_HS4_KEY"})).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let report = runtime
        .block_on(tokio::task::LocalSet::new().run_until(probe_endpoint(
            &profile,
            AgentPresetId::AiperfShellV1,
            aiperf_core::clock::RealClock::new(),
        )))
        .unwrap();
    assert!(report.has_valid_tool_arguments());
}

#[test]
fn preflight_e2e_public_named_env_forwards_only_explicit_key() {
    let (prepared, server) = endpoint(vec![Reply::models(), Reply::stream()]);
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            &format!(
                "{}::preflight_env_child",
                module_path!().split_once("::").unwrap().1
            ),
            "--ignored",
            "--nocapture",
        ])
        .env("AIPERF_TEST_HS4_CHILD", "1")
        .env("AIPERF_TEST_HS4_URL", &prepared.profile.config.urls[0])
        .env("AIPERF_TEST_HS4_KEY", "public-env-canary")
        .env("OPENAI_API_KEY", "ambient-key-must-not-leave")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    assert!(!String::from_utf8_lossy(&output.stdout).contains("public-env-canary"));
    for request in server.join().unwrap() {
        let end = request
            .windows(4)
            .position(|part| part == b"\r\n\r\n")
            .unwrap();
        let headers = String::from_utf8_lossy(&request[..end]);
        assert!(
            headers
                .lines()
                .any(|line| line.eq_ignore_ascii_case("Authorization: Bearer public-env-canary"))
        );
        assert!(!headers.contains("ambient-key-must-not-leave"));
    }
}

#[test]
fn preflight_e2e_redirects_never_replay_get_or_post() {
    use std::io::Write;
    for is_post in [false, true] {
        for status in [307, 308] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();
            let (stop, stopped) = std::sync::mpsc::channel();
            let peer = std::thread::spawn(move || {
                let mut requests = Vec::new();
                loop {
                    match listener.accept() {
                        Ok((mut socket, _)) => {
                            requests.push(read_request(&mut socket));
                            let index = requests.len();
                            let (code, mime, location, body) =
                                if index == if is_post { 2 } else { 1 } {
                                    (
                                        status,
                                        "application/json",
                                        "Location: /replayed\r\n",
                                        String::new(),
                                    )
                                } else {
                                    let reply = if is_post {
                                        if index == 1 {
                                            Reply::models()
                                        } else {
                                            Reply::stream()
                                        }
                                    } else {
                                        Reply::models()
                                    };
                                    (reply.status, reply.mime, "", reply.body)
                                };
                            let header = format!(
                                "HTTP/1.1 {code} Test\r\n{location}Content-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            socket.write_all(header.as_bytes()).unwrap();
                            let _ = socket.write_all(body.as_bytes());
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            if stopped
                                .recv_timeout(std::time::Duration::from_millis(2))
                                .is_ok()
                            {
                                break;
                            }
                        }
                        Err(error) => panic!("{error}"),
                    }
                }
                requests
            });
            let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"chat","urls":[format!("http://{address}/v1")],"model":"m","streaming":true})).unwrap();
            let result = execute(
                &crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap(),
                None,
            );
            stop.send(()).unwrap();
            let requests = peer.join().unwrap();
            let error = result.unwrap_err();
            if is_post {
                // The probe's POST redirect is a hard refusal and is never
                // replayed.
                assert_eq!(requests.len(), 2);
                assert_eq!(
                    error.to_string(),
                    format!("endpoint preflight failed (HTTP {status})")
                );
                assert!(error.report().probe_attempted_for_probe());
            } else {
                // A listing redirect is never followed; it is an
                // inconclusive listing (labelled warning), so the probe
                // still runs — and here meets the peer's non-stream JSON,
                // which the probe cannot interpret as the dialect's
                // stream.
                assert_eq!(requests.len(), 2);
                assert_eq!(error.to_string(), "the endpoint did not stream (got other)");
                assert!(error.report().probe_attempted_for_probe());
            }
            assert!(
                requests
                    .iter()
                    .all(|request| !request.starts_with(b"GET /replayed "))
            );
        }
    }
}

#[test]
fn preflight_e2e_post_connect_failure_records_attempt_not_send() {
    let (prepared, peer) = endpoint(vec![Reply::models()]);
    let error = execute(&prepared, None).unwrap_err();
    assert_eq!(peer.join().unwrap().len(), 1);
    assert!(error.report().probe_attempted_for_probe());
    let artifact = serde_json::to_value(error.report()).unwrap();
    assert!(artifact.get("probe_sent").is_none());
}

#[test]
fn preflight_e2e_unknown_tool_is_distinct_warning() {
    let (prepared, server) = endpoint(vec![
        Reply::models(),
        stream_frames(vec![chunk(
            json!({"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"python","arguments":"{\"code\":\"print(1)\"}"}}]}),
            "tool_calls",
        )]),
    ]);
    let report = execute(&prepared, None).unwrap();
    assert_eq!(server.join().unwrap().len(), 2);
    assert!(report.has_tool_call());
    assert!(!report.has_catalog_tool_names());
    assert_eq!(report.tool_names_in_catalog_for_probe(), Some(false));
    assert_eq!(report.tool_arguments_valid_for_probe(), Some(false));
    assert_eq!(report.error_code_for_probe(), None);
}

#[test]
fn preflight_e2e_full_chat_path_normalizes_models_wire() {
    for prefix in ["", "/proxy"] {
        for trailing in ["", "/"] {
            let (mut prepared, server) = endpoint(vec![Reply::models(), Reply::stream()]);
            let base = prepared.profile.config.urls[0].trim_end_matches("/v1");
            prepared.profile.config.urls =
                vec![format!("{base}{prefix}/v1/chat/completions{trailing}")];
            let report = execute(&prepared, None).unwrap();
            let requests = server.join().unwrap();
            assert_eq!(requests.len(), 2);
            assert!(requests[0].starts_with(format!("GET {prefix}/v1/models ").as_bytes()));
            assert!(
                requests[1].starts_with(format!("POST {prefix}/v1/chat/completions ").as_bytes())
            );
            assert!(report.has_valid_tool_arguments());
        }
    }
}

#[test]
fn preflight_e2e_user_names_are_not_provider_diagnostics() {
    let (mut prepared, server) = endpoint(vec![Reply::models(), Reply::stream()]);
    prepared.model = "org/task-coder".into();
    let report = execute(&prepared, None).unwrap();
    server.join().unwrap();
    assert!(!report.models_checked_for_probe());
    assert_eq!(
        report.models_check_reason_for_probe(),
        Some("model_absent_from_served_listing")
    );
    assert_eq!(display_name("task-host", None), "task-host");
    assert_eq!(
        display_name("secret-model", Some("secret-model")),
        "<redacted>"
    );
}

#[test]
fn preflight_e2e_post_404_is_route_error_not_missing_model() {
    let (prepared, server) = endpoint(vec![
        Reply::models(),
        Reply {
            status: 404,
            mime: "application/json",
            body: "no route".into(),
        },
    ]);
    let error = execute(&prepared, None).unwrap_err();
    assert_eq!(server.join().unwrap().len(), 2);
    assert_eq!(
        error.to_string(),
        "chat completions returned HTTP 404 at 127.0.0.1 after model listing; check the endpoint route"
    );
    assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-HTTP"));
    assert!(error.report().models_checked_for_probe());
    assert!(error.report().probe_attempted_for_probe());
}

#[test]
fn preflight_e2e_excerpt_strips_controls_and_bounds_display() {
    let body = format!("\u{1b}[31mbad request {}", "y".repeat(400));
    let (prepared, server) = endpoint(vec![
        Reply::models(),
        Reply {
            status: 400,
            mime: "application/json",
            body,
        },
    ]);
    let error = execute(&prepared, None).unwrap_err();
    server.join().unwrap();
    let message = error.to_string();
    assert!(!message.contains('\u{1b}'));
    let excerpt = message
        .split("(HTTP 400: ")
        .nth(1)
        .unwrap()
        .split("); native SWE")
        .next()
        .unwrap();
    assert!(excerpt.starts_with("[31mbad request "));
    assert_eq!(excerpt.chars().count(), 200);
}

#[test]
fn preflight_e2e_bare_raw_and_escaped_secret_echo_is_redacted() {
    for secret in ["canary-private-value", "canary\"value\\ending"] {
        let quoted = serde_json::to_string(secret).unwrap();
        for echo in [secret, &quoted[1..quoted.len() - 1]] {
            let (mut prepared, server) = endpoint(vec![
                Reply::models(),
                Reply {
                    status: 400,
                    mime: "application/json",
                    body: format!("rejected header value {echo}"),
                },
            ]);
            prepared.profile.config.api_key = Some(secret.into());
            let error = execute(&prepared, Some("MY_KEY")).unwrap_err();
            server.join().unwrap();
            assert!(
                error
                    .to_string()
                    .contains("rejected header value <redacted>")
            );
            assert!(!error.to_string().contains(secret));
            let escaped_echo = format!("{echo:?}");
            assert!(!format!("{error:?}").contains(&escaped_echo[1..escaped_echo.len() - 1]));
            let directory = tempfile::tempdir().unwrap();
            error.report().write(directory.path()).unwrap();
            let artifact =
                std::fs::read_to_string(directory.path().join("preflight.json")).unwrap();
            assert!(!artifact.contains(secret));
            assert!(!artifact.contains(echo));
        }
    }
}

fn assert_redacted_key_echo(secret: &str, echo: &str) {
    let (mut prepared, server) = endpoint(vec![
        Reply::models(),
        Reply {
            status: 400,
            mime: "application/json",
            body: format!("rejected header value {echo}"),
        },
    ]);
    prepared.profile.config.api_key = Some(secret.into());
    let error = execute(&prepared, Some("MY_KEY")).unwrap_err();
    server.join().unwrap();
    let message = error.to_string();
    assert!(!message.contains(secret));
    assert!(message.contains("rejected header value <redacted>"));
    let debug = format!("{error:?}");
    assert!(!debug.contains(secret));
    let escaped = format!("{secret:?}");
    assert!(!debug.contains(&escaped[1..escaped.len() - 1]));
    let escaped_echo = format!("{echo:?}");
    assert!(!debug.contains(&escaped_echo[1..escaped_echo.len() - 1]));
    let directory = tempfile::tempdir().unwrap();
    error.report().write(directory.path()).unwrap();
    assert!(
        !std::fs::read_to_string(directory.path().join("preflight.json"))
            .unwrap()
            .contains(secret)
    );
}

#[test]
fn preflight_e2e_raw_key_echo_independent_pin() {
    let secret = "canary\"value\\ending";
    assert_redacted_key_echo(secret, secret);
}

#[test]
fn preflight_e2e_json_key_echo_independent_pin() {
    let secret = "canary\"value\\ending";
    let quoted = serde_json::to_string(secret).unwrap();
    assert_redacted_key_echo(secret, &quoted[1..quoted.len() - 1]);
}

#[test]
fn preflight_e2e_control_split_key_is_redacted_before_display() {
    let secret = "canary-private-value";
    for separator in ['\u{1}', '\n', '\u{200b}', '\u{202e}'] {
        let echo = format!("canary-{separator}private-value");
        assert_redacted_key_echo(secret, &echo);
        assert_eq!(
            display_name(&echo, Some(secret)),
            "<redacted> (control/hidden characters removed)"
        );
    }
}

#[test]
fn preflight_e2e_normalized_known_key_is_redacted() {
    let secret = "canary-\u{200b}private-value";
    assert_redacted_key_echo(secret, secret);
    assert_eq!(sanitized(secret, Some(secret)), "<redacted>");
}

#[test]
fn preflight_e2e_tab_key_json_echo_is_redacted() {
    let secret = "canary\tprivate-value";
    assert_redacted_key_echo(secret, "canary\\tprivate-value");
}

#[test]
fn preflight_e2e_split_keyword_unknown_key_is_suppressed() {
    let (prepared, server) = endpoint(vec![
        Reply::models(),
        Reply {
            status: 400,
            mime: "application/json",
            body: "rejected be\u{1}arer zz-unknown-zz".to_owned(),
        },
    ]);
    let error = execute(&prepared, None).unwrap_err();
    server.join().unwrap();
    assert!(error.to_string().contains("<redacted provider diagnostic>"));
    assert!(!error.to_string().contains("zz-unknown-zz"));
    assert!(!format!("{error:?}").contains("zz-unknown-zz"));
}

#[test]
fn preflight_e2e_hidden_model_mismatch_warns_without_provider_text() {
    for (requested, served) in [("m", "m\u{200b}"), ("m\u{200b}", "m")] {
        let (mut prepared, server) = endpoint(vec![
            Reply {
                status: 200,
                mime: "application/json",
                body: json!({"data":[{"id":served}]}).to_string(),
            },
            Reply::stream(),
        ]);
        prepared.model = requested.to_owned();
        let report = execute(&prepared, None).unwrap();
        server.join().unwrap();
        assert!(!report.models_checked_for_probe());
        assert_eq!(
            report.models_check_reason_for_probe(),
            Some("model_absent_from_served_listing")
        );
        let directory = tempfile::tempdir().unwrap();
        report.write(directory.path()).unwrap();
        let artifact = std::fs::read_to_string(directory.path().join("preflight.json")).unwrap();
        assert!(!artifact.contains('\u{200b}'));
    }
    assert_eq!(
        display_name("m\u{200b}", None),
        "m (control/hidden characters removed)"
    );
}

#[test]
fn preflight_e2e_bidi_and_zero_width_display_is_inert() {
    let (prepared, server) = endpoint(vec![
        Reply {
            status: 200,
            mime: "application/json",
            body: json!({"data":[{"id":"evil\u{202e}gnp.exe\u{200b}"}]}).to_string(),
        },
        Reply::stream(),
    ]);
    let report = execute(&prepared, None).unwrap();
    server.join().unwrap();
    assert_eq!(
        report.models_check_reason_for_probe(),
        Some("model_absent_from_served_listing")
    );
    let directory = tempfile::tempdir().unwrap();
    report.write(directory.path()).unwrap();
    let artifact = std::fs::read_to_string(directory.path().join("preflight.json")).unwrap();
    assert!(!artifact.contains('\u{202e}'));
    assert!(!artifact.contains('\u{200b}'));
    assert!(!artifact.contains("evilgnp.exe"));
    for character in ['\u{061c}', '\u{200d}', '\u{2066}', '\u{feff}', '\u{e0001}'] {
        assert!(!display_name(&format!("x{character}y"), None).contains(character));
    }
}

#[test]
fn preflight_e2e_model_absent_warning_covers_empty_and_long_listings() {
    for ids in [
        Vec::new(),
        (0..10)
            .map(|i| json!({"id":format!("model-{i}")}))
            .collect(),
    ] {
        let (prepared, server) = endpoint(vec![
            Reply {
                status: 200,
                mime: "application/json",
                body: json!({"data":ids}).to_string(),
            },
            Reply::stream(),
        ]);
        let report = execute(&prepared, None).unwrap();
        assert_eq!(server.join().unwrap().len(), 2);
        assert!(!report.models_checked_for_probe());
        assert_eq!(
            report.models_check_reason_for_probe(),
            Some("model_absent_from_served_listing")
        );
    }
}

#[test]
fn preflight_url_credentials_query_and_fragment_refuse_before_requests() {
    for url in [
        "http://user:pw@127.0.0.1:9/v1",
        "http://127.0.0.1:9/v1?key=abc",
        "http://127.0.0.1:9/v1#frag",
    ] {
        let profile: EndpointProfileConfig = serde_json::from_value(
            json!({"type":"chat","urls":[url],"model":"m","streaming":true}),
        )
        .unwrap();
        let prepared =
            crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
        let error = execute(&prepared, None).unwrap_err();
        assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-CONFIG"));
        assert!(!error.report().models_checked_for_probe());
        assert!(!error.report().probe_attempted_for_probe());
        assert!(!error.to_string().contains(url));
    }
}

#[test]
fn preflight_e2e_protected_success_artifact_whole_golden() {
    let (prepared, server) = endpoint(vec![Reply::models(), Reply::stream()]);
    let report = execute(&prepared, None).unwrap();
    server.join().unwrap();
    let directory = tempfile::tempdir().unwrap();
    report.write(directory.path()).unwrap();
    let persisted: Value =
        serde_json::from_slice(&std::fs::read(directory.path().join("preflight.json")).unwrap())
            .unwrap();
    assert_eq!(
        persisted,
        json!({"schema":"aiperf.eval.preflight/1","non_scoring":true,"probe_max_output_tokens":256,"models_checked":true,"probe_attempted":true,"probe_status":200,"probe_content_type":"text/event-stream","probe_frame_count":3,"streamed":true,"tool_call_received":true,"tool_names_in_catalog":true,"tool_arguments_valid":true,"probe_truncated":false,"usage_reported":true,"error_code":null})
    );
}

#[test]
fn preflight_e2e_partial_usage_remains_unknown() {
    for usage in [
        json!({}),
        json!({"prompt_tokens":5}),
        json!({"completion_tokens":3}),
    ] {
        let (prepared, server) = endpoint(vec![
            Reply::models(),
            stream_frames(vec![
                chunk(json!({"content":"hi"}), "stop"),
                json!({"choices":[],"usage":usage}),
            ]),
        ]);
        let report = execute(&prepared, None).unwrap();
        server.join().unwrap();
        assert_eq!(report.usage_reported_for_probe(), Some(false));
        assert!(!report.has_usage());
    }
}

#[test]
fn preflight_e2e_reserved_overrides_refuse_before_post() {
    for (key, value) in [
        ("messages", json!([])),
        ("tools", json!([])),
        ("model", json!("other")),
        ("stream", json!(false)),
        ("max_tokens", json!(5)),
        ("max_completion_tokens", json!(5)),
    ] {
        let (mut prepared, server) = endpoint(vec![Reply::models()]);
        prepared
            .profile
            .config
            .extra
            .get_or_insert_default()
            .insert(key.into(), value);
        let error = execute(&prepared, None).unwrap_err();
        assert_eq!(server.join().unwrap().len(), 1);
        assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-CONFIG"));
        assert_eq!(
            error.to_string(),
            format!("reserved preflight field override: {key}")
        );
        assert!(!error.report().probe_attempted_for_probe());
    }
}

#[test]
fn preflight_multiple_urls_refuse_before_request() {
    let profile: EndpointProfileConfig = serde_json::from_value(json!({"type":"chat","urls":["http://127.0.0.1:9/v1","http://127.0.0.1:9/v2"],"model":"m","streaming":true})).unwrap();
    let prepared = crate::capture::endpoint_profile::prepare_endpoint_profile(&profile).unwrap();
    let error = execute(&prepared, None).unwrap_err();
    assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-CONFIG"));
    assert!(!error.report().models_checked_for_probe());
    assert!(!error.report().probe_attempted_for_probe());
}

#[test]
fn preflight_e2e_post_404_after_inconclusive_listing_names_route_and_model() {
    let (prepared, server) = endpoint(vec![
        Reply {
            status: 404,
            mime: "application/json",
            body: "no listing route".into(),
        },
        Reply {
            status: 404,
            mime: "application/json",
            body: "no route".into(),
        },
    ]);
    let error = execute(&prepared, None).unwrap_err();
    assert_eq!(server.join().unwrap().len(), 2);
    assert_eq!(error.report().error_code_for_probe(), Some("E-PRE-HTTP"));
    assert!(!error.report().models_checked_for_probe());
    assert_eq!(
        error.to_string(),
        "chat completions returned HTTP 404 at 127.0.0.1; check the endpoint route and model \"m\""
    );
}
