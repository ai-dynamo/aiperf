// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Env-backed Messages bearer preparation uses the shared endpoint and redaction seams.

use crate::capture::endpoint_profile::prepare_endpoint_profile;
use crate::capture::run_config::EndpointProfileConfig;
use serde_json::json;

const ENV: &str = "AIPERF_TEST_MESSAGES_BEARER";
const TOKEN: &str = "opaque-messages-bearer-canary";

#[test]
fn messages_bearer_env_headers_and_provenance() {
    if std::env::var(ENV).as_deref() != Ok(TOKEN) {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::messages_bearer_env_headers_and_provenance",
                    module_path!().split_once("::").unwrap().1
                ),
                "--nocapture",
            ])
            .env(ENV, TOKEN)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
            "child did not run exactly one passing test: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        return;
    }
    let profile: EndpointProfileConfig = serde_json::from_value(json!({
        "type":"messages", "urls":["http://127.0.0.1:1/v1"], "model":"test",
        "streaming":true, "auth_type":"bearer", "bearer_token_env":ENV
    }))
    .unwrap();
    let prepared = prepare_endpoint_profile(&profile).unwrap();
    let headers =
        aiperf_core::endpoints::auth_headers_for_endpoint("messages", &prepared.profile.config);
    assert_eq!(
        headers.get("authorization").map(String::as_str),
        Some(format!("Bearer {TOKEN}").as_str())
    );
    assert!(!headers.contains_key("x-api-key"));
    assert_eq!(
        headers.get("anthropic-version").map(String::as_str),
        Some("2023-06-01")
    );
    assert!(
        prepared
            .profile
            .config
            .sensitive_header_names
            .contains("authorization")
    );
    let secrets = prepared.profile.config.secret_values();
    for echo in [
        TOKEN.to_owned(),
        format!("Bearer {TOKEN}"),
        serde_json::to_string(TOKEN).unwrap(),
    ] {
        let redacted = secrets.redact_text(&echo);
        assert!(!redacted.contains(TOKEN));
        assert!(redacted.contains(aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE));
    }
    let authored = serde_json::to_string(&profile).unwrap();
    assert!(!authored.contains(TOKEN));
    assert!(authored.contains(ENV));
}

#[test]
fn bearer_refuses_non_messages_profiles() {
    for dialect in ["chat", "responses"] {
        let profile: EndpointProfileConfig = serde_json::from_value(json!({
            "type":dialect, "urls":["http://127.0.0.1:1/v1"], "model":"test",
            "streaming":true, "auth_type":"bearer", "bearer_token_env":"UNSET_BEARER"
        }))
        .unwrap();
        let error = prepare_endpoint_profile(&profile)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("requires a messages profile"), "{error}");
    }
}

#[test]
fn bearer_preflight_validates_ambiguity_before_env_resolution() {
    super::preflight::run_with_large_stack(bearer_preflight_validates_ambiguity);
}

fn bearer_preflight_validates_ambiguity() {
    let profile: EndpointProfileConfig = serde_json::from_value(json!({
        "type":"messages", "urls":["http://127.0.0.1:1/v1"], "model":"test",
        "streaming":true, "auth_type":"bearer", "bearer_token_env":"UNSET_BEARER",
        "api_key_env":"UNSET_KEY"
    }))
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let error = runtime
        .block_on(tokio::task::LocalSet::new().run_until(
            aiperf_eval::runs::preflight::probe_endpoint(
                &profile,
                aiperf_core::model::agent::spec::AgentPresetId::AiperfShellV1,
                aiperf_core::clock::RealClock::new(),
            ),
        ))
        .unwrap_err();
    assert!(error.to_string().contains("both set"));
    assert!(!error.to_string().contains("UNSET_"));
}

#[test]
fn bearer_preflight_mime_diagnostic_is_category_only() {
    super::preflight::run_with_large_stack(bearer_preflight_mime_diagnostic);
}

fn bearer_preflight_mime_diagnostic() {
    use std::io::{Read, Write};
    if std::env::var(ENV).as_deref() != Ok(TOKEN) {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::bearer_preflight_mime_diagnostic_is_category_only",
                    module_path!().split_once("::").unwrap().1
                ),
                "--nocapture",
            ])
            .env(ENV, TOKEN)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
            "child did not run exactly one passing test: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        return;
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        let mut request = [0; 65536];
        let _ = stream.read(&mut request).unwrap();
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json; note=opaque-private-data; echoed={TOKEN}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}").unwrap();
    });
    let profile: EndpointProfileConfig = serde_json::from_value(json!({
        "type":"messages", "urls":[format!("http://{address}/v1")], "model":"test",
        "streaming":true, "auth_type":"bearer", "bearer_token_env":ENV
    }))
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let error = runtime
        .block_on(tokio::task::LocalSet::new().run_until(
            aiperf_eval::runs::preflight::probe_endpoint(
                &profile,
                aiperf_core::model::agent::spec::AgentPresetId::AiperfShellV1,
                aiperf_core::clock::RealClock::new(),
            ),
        ))
        .unwrap_err();
    server.join().unwrap();
    assert_eq!(error.to_string(), "the endpoint did not stream (got other)");
    assert_eq!(
        serde_json::to_value(error.report()).unwrap()["probe_content_type"],
        "other"
    );
    for artifact in [
        error.to_string(),
        format!("{error:?}"),
        serde_json::to_string(error.report()).unwrap(),
    ] {
        assert!(!artifact.contains(TOKEN), "diagnostic leaked the token");
        assert!(
            !artifact.contains("opaque-private-data"),
            "diagnostic leaked MIME parameters"
        );
        assert!(
            !artifact.contains("application/json"),
            "diagnostic exposed full MIME metadata"
        );
        assert!(!artifact.is_empty());
    }
}

#[test]
fn messages_bearer_both_set_fails_before_environment_resolution() {
    let profile: EndpointProfileConfig = serde_json::from_value(json!({
        "type":"messages", "urls":["http://127.0.0.1:1/v1"], "model":"test",
        "streaming":true, "auth_type":"bearer", "bearer_token_env":"UNSET_BEARER",
        "api_key_env":"UNSET_KEY"
    }))
    .unwrap();
    let error = prepare_endpoint_profile(&profile)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("both set"), "{error}");
    assert!(!error.contains("UNSET_"));
}
