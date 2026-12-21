// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

/// Oracle parity: `--extra-inputs payload_template:...` with no
/// authored endpoint type selects the template endpoint — the oracle converter
/// lifts the extra into `endpoint.template` and the type auto-detect fires.
#[tokio::test]
async fn test_payload_template_extra_auto_detects_template_endpoint() {
    let h = AIPerfHarness::new().await;
    let template = r#"{
        "text": {{ texts|tojson }},
        "model_id": {{ model|tojson }}
    }"#;
    let template_file = write_text(h.artifact_path(), "auto-detect-template.json", template);
    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {}/v1/custom-multimodal \
         --extra-inputs payload_template:{} \
         --synthetic-input-tokens-mean 12 \
         --request-count 1 --concurrency 1 --workers-max 1 --ui none",
        h.mock.url,
        template_file.display(),
    ));
    assert!(result.success(), "run failed: {}", result.stderr);
    let inputs = result.artifacts.inputs();
    let payload = &inputs["data"][0]["payloads"][0];
    assert!(
        payload.get("text").is_some(),
        "expected the template-shaped payload, got: {payload}"
    );
    assert_eq!(
        payload.get("model_id").and_then(|value| value.as_str()),
        Some(DEFAULT_MODEL)
    );
    assert!(
        payload.get("payload_template").is_none(),
        "payload_template must not leak into the request body: {payload}"
    );
    assert!(
        payload.get("messages").is_none(),
        "the payload must be template-shaped, not a chat request: {payload}"
    );
}

/// Oracle parity: under an explicit non-template `--endpoint-type`
/// the converter pops a CLI `payload_template` extra (and the `response_field`
/// riding with it) into an inert template block, so neither key reaches the
/// request body. Sibling
/// extra keys still merge.
#[tokio::test]
async fn test_payload_template_extra_popped_under_explicit_chat_type() {
    let h = AIPerfHarness::new().await;
    let template_file = write_text(
        h.artifact_path(),
        "explicit-chat-template.json",
        r#"{ "text": {{ texts|tojson }} }"#,
    );
    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --extra-inputs payload_template:{} \
         --extra-inputs response_field:text \
         --extra-inputs temperature:0.5 \
         --synthetic-input-tokens-mean 12 \
         --request-count 1 --concurrency 1 --workers-max 1 --ui none",
        h.mock.url,
        template_file.display(),
    ));
    assert!(result.success(), "run failed: {}", result.stderr);
    let inputs = result.artifacts.inputs();
    let payload = &inputs["data"][0]["payloads"][0];
    assert!(
        payload.get("messages").is_some(),
        "the payload must be a chat request: {payload}"
    );
    assert!(
        payload.get("payload_template").is_none(),
        "payload_template must be popped under an explicit non-template type: {payload}"
    );
    assert!(
        payload.get("response_field").is_none(),
        "response_field rides with payload_template into the inert template block: {payload}"
    );
    assert_eq!(
        payload.get("temperature").and_then(|value| value.as_f64()),
        Some(0.5),
        "sibling extra keys still merge into the request body: {payload}"
    );
}

/// Decided precedence: when the config authors a typed
/// `endpoint.template` and the CLI also passes `--extra-inputs
/// payload_template:...`, the CLI value overrides the typed template at plan
/// compile — the oracle converter lift's semantics, which the oracle's resolver
/// drops under `--config` (oracle-side). The lifted keys leave the
/// CLI extras, so neither reaches the request body.
#[tokio::test]
async fn test_cli_payload_template_overrides_config_typed_template() {
    let h = AIPerfHarness::new().await;
    let config_file = write_text(
        h.artifact_path(),
        "template-precedence.yaml",
        &format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}/v1/custom-multimodal\n    template:\n      body: '{{\"origin\": \"config\", \"text\": {{{{ texts|tojson }}}}}}'\n  dataset:\n    type: synthetic\n    entries: 1\n    prompts: {{isl: 8, osl: 4}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
            h.mock.url
        ),
    );
    let template_file = write_text(
        h.artifact_path(),
        "cli-override-template.json",
        r#"{ "origin": "cli", "text": {{ texts|tojson }} }"#,
    );
    let result = h.run(&format!(
        "--config {} \
         --extra-inputs payload_template:{} \
         --workers-max 1 --ui none",
        config_file.display(),
        template_file.display(),
    ));
    assert!(result.success(), "run failed: {}", result.stderr);
    let inputs = result.artifacts.inputs();
    let payload = &inputs["data"][0]["payloads"][0];
    assert_eq!(
        payload.get("origin").and_then(|value| value.as_str()),
        Some("cli"),
        "the CLI payload_template overrides the config-authored typed template: {payload}"
    );
    assert!(
        payload.get("text").is_some(),
        "the overriding template still renders: {payload}"
    );
    assert!(
        payload.get("payload_template").is_none(),
        "the lifted payload_template must not leak into the request body: {payload}"
    );
    assert!(
        payload.get("response_field").is_none(),
        "response_field must not leak into the request body: {payload}"
    );
}

/// Oracle-side: the oracle's resolver drops the CLI
/// `payload_template`/`response_field` lift when `--config` is supplied
/// (`build_cli_overrides` copies CLI extras raw), so its
/// template validation rejects the run; the native engine consumes
/// `extra.payload_template` at prepare regardless of config source. This pins
/// the issue's exact repro — a config that authors endpoint fields but no
/// type/template, plus CLI `--endpoint-type template` and both template
/// extras — and asserts it resolves to the same valid template endpoint as
/// the CLI-only invocation.
///
/// The run targets the mock's TGI `/generate` route, whose response body is
/// `{"generated_text": ...}` with no top-level `text`: if `response_field`
/// were lost and the endpoint fell back to its `"text"` default, response
/// extraction would hard-miss and the run would fail. A passing run therefore
/// proves both extras survived the `--config` merge path.
#[tokio::test]
async fn test_config_plus_cli_template_flags_resolve_like_cli_only() {
    let h = AIPerfHarness::new().await;
    let template_file = write_text(
        h.artifact_path(),
        "auto-detect-template.json",
        r#"{ "inputs": {{ text|tojson }}, "model": {{ model|tojson }} }"#,
    );
    let selector = "generated_text";

    let cli_only = h.run_in(
        &format!(
            "--model {DEFAULT_MODEL} --url {}/generate \
             --endpoint-type template \
             --extra-inputs payload_template:{} \
             --extra-inputs response_field:{selector} \
             --synthetic-input-tokens-mean 8 \
             --request-count 1 --concurrency 1 --workers-max 1 --ui none",
            h.mock.url,
            template_file.display(),
        ),
        "cli-only",
    );
    assert!(
        cli_only.success(),
        "CLI-only run failed: {}",
        cli_only.stderr
    );

    let config_file = write_text(
        h.artifact_path(),
        "auto-detect-config.yaml",
        &format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}/generate\n  dataset:\n    type: synthetic\n    entries: 1\n    prompts: {{isl: 8, osl: 4}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
            h.mock.url
        ),
    );
    let with_config = h.run_in(
        &format!(
            "--config {} \
             --endpoint-type template \
             --extra-inputs payload_template:{} \
             --extra-inputs response_field:{selector} \
             --workers-max 1 --ui none",
            config_file.display(),
            template_file.display(),
        ),
        "with-config",
    );
    assert!(
        with_config.success(),
        "--config run failed (the oracle rejects this invocation): {}",
        with_config.stderr
    );

    let cli_payload = &cli_only.artifacts.inputs()["data"][0]["payloads"][0];
    let config_payload = &with_config.artifacts.inputs()["data"][0]["payloads"][0];
    for (name, payload) in [("cli-only", cli_payload), ("with-config", config_payload)] {
        assert!(
            payload.get("inputs").is_some(),
            "{name}: the payload must be template-shaped, got: {payload}"
        );
        assert_eq!(
            payload.get("model").and_then(|value| value.as_str()),
            Some(DEFAULT_MODEL),
            "{name}: the template rendered the model variable"
        );
        assert!(
            payload.get("payload_template").is_none(),
            "{name}: payload_template must not leak into the request body: {payload}"
        );
        assert!(
            payload.get("response_field").is_none(),
            "{name}: response_field must not leak into the request body: {payload}"
        );
    }
    let shape = |payload: &serde_json::Value| {
        payload
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(
        shape(cli_payload),
        shape(config_payload),
        "the --config path must produce the same valid config as CLI-only: \
         {cli_payload} vs {config_payload}"
    );
}
