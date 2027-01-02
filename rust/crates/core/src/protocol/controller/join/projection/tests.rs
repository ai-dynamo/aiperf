// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use crate::config::model::artifacts::{Artifacts, UserFile};
use crate::config::model::export::{ConsoleTxt, Export, GenaiPerf};
use crate::config::model::telemetry::{GpuTelemetryConfig, NetworkLatencyConfig};
use crate::config::model::{BenchmarkConfig, endpoint::Endpoint};
use serde_json::json;

use super::*;

fn run() -> BenchmarkRun {
    BenchmarkRun {
        benchmark_id: "projection".into(),
        artifact_dir: "/tmp/artifacts".into(),
        cfg: BenchmarkConfig {
            endpoint: Some(Endpoint::materialized(
                "chat",
                vec!["https://one.test/v1".into()],
            )),
            ..Default::default()
        },
        cli_command: None,
        label: String::new(),
        random_seed: Some(42),
        planned_replay_traces: BTreeSet::new(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    }
}

#[test]
fn public_operational_variables_round_trip_all_projection_carriers() {
    for public in [
        json!("builtin"),
        json!({"name": "builtin", "max_tokens": 8}),
    ] {
        for (variables, values) in [
            (json!({"tokenizer": public}), json!({})),
            (json!({}), json!({"variables.tokenizer": public})),
            (json!({}), json!({"variables": {"tokenizer": public}})),
        ] {
            let mut source = run();
            source.variables = serde_json::from_value(variables).unwrap();
            source.variation = Some(
                serde_json::from_value(json!({
                    "index": 0, "label": "public", "values": values
                }))
                .unwrap(),
            );
            source.cfg.endpoint.as_mut().unwrap().api_key = Some("private-endpoint-canary".into());
            let before = serde_json::to_value(&source).unwrap();
            let (projection, local) = SecretFreeRun::extract_platform(&source).unwrap();
            assert_eq!(projection.secret_slots().len(), 1);
            assert_eq!(projection.secret_slots()[0].path(), "/cfg/endpoint/api_key");
            let decoded = SecretFreeRun::decode(&projection.encode().unwrap()).unwrap();
            assert_eq!(
                serde_json::to_value(decoded.restore(&local).unwrap()).unwrap(),
                before
            );
        }
    }
}

#[test]
fn operational_variable_names_do_not_exempt_nested_or_independent_credentials() {
    let mut source = run();
    source
        .variables
        .insert("tokenizer".into(), json!({"api_key": "nested-canary"}));
    let (projection, local) = SecretFreeRun::extract_platform(&source).unwrap();
    assert!(
        projection
            .secret_slots()
            .iter()
            .any(|slot| slot.path() == "/variables/tokenizer/api_key")
    );
    assert_eq!(
        projection.restore(&local).unwrap().variables["tokenizer"]["api_key"],
        "nested-canary"
    );

    source
        .variables
        .insert("tokenizer".into(), json!({"name": "supplied-canary"}));
    let inventory = SecretValues::new(["supplied-canary".to_owned()]);
    let (projection, local) =
        SecretFreeRun::extract_platform_with_inventory(&source, &inventory, &BTreeSet::new())
            .unwrap();
    assert!(
        projection
            .secret_slots()
            .iter()
            .any(|slot| slot.path() == "/variables/tokenizer/name")
    );
    assert_eq!(
        projection.restore(&local).unwrap().variables["tokenizer"]["name"],
        "supplied-canary"
    );

    source.variables.clear();
    source
        .cfg
        .endpoint
        .as_mut()
        .unwrap()
        .extra
        .insert("tokenizer".into(), json!("vendor-canary"));
    let (projection, _) = SecretFreeRun::extract_platform(&source).unwrap();
    assert!(
        projection
            .secret_slots()
            .iter()
            .any(|slot| slot.path() == "/cfg/endpoint/extra/tokenizer")
    );

    let (projection, _) = SecretFreeRun::extract_platform(&run()).unwrap();
    let mut wire: serde_json::Value =
        serde_json::from_slice(&projection.encode().unwrap()).unwrap();
    wire["run"]["variables"] = json!({"tokenizer": {"api_key": "undeclared-canary"}});
    assert!(SecretFreeRun::decode(&serde_json::to_vec(&wire).unwrap()).is_err());
}

#[test]
fn operational_variable_names_still_capture_open_bag_heuristic_keys_below_them() {
    let mut source = run();
    source
        .variables
        .insert("tokenizer".into(), json!({"x-acme-token": "acme-canary"}));
    let (projection, local) = SecretFreeRun::extract_platform(&source).unwrap();
    assert!(
        projection
            .secret_slots()
            .iter()
            .any(|slot| slot.path() == "/variables/tokenizer/x-acme-token")
    );
    assert_eq!(
        projection.restore(&local).unwrap().variables["tokenizer"]["x-acme-token"],
        "acme-canary"
    );
}

#[test]
fn credential_value_detection_preserves_generation_limits() {
    let secret = json!({"nested": {"client_secret": "planted"}});
    assert!(contains_credential_value(&secret, true));
    let generation = json!({
        "max_tokens": 8,
        "max_completion_tokens": 16,
        "max_output_tokens": 32,
        "max_new_tokens": 64,
        "stop": ["done"]
    });
    assert!(!contains_credential_value(&generation, true));
    assert!(!contains_credential_value(
        &json!({"session_id": null}),
        true
    ));
    assert!(!contains_credential_value(
        &json!({"session_id": "abc"}),
        true
    ));
    assert!(!contains_credential_value(
        &json!({"skip_special_tokens": false}),
        true
    ));
    let url = json!({"image": "https://bucket.test/x?X-Amz-Signature=planted"});
    assert!(contains_credential_value(&url, true));
    assert!(contains_credential_value(
        &json!({"headers": {"Authorization": "Bearer planted"}}),
        true
    ));
}

#[test]
fn endpoint_template_policy_preserves_opaque_templates_and_rejects_duplicate_keys() {
    for benign in [
        "nv-embedqa",
        "/tmp/request-template.jinja",
        "{\"text\": {{ texts|tojson }}}",
        "{\"token\": {{ token|tojson }}}",
        "{\"api_key\": \"{{ key }}\"}",
        "{\"Authorization\": \"Bearer {{ token }}\"}",
        "{\"api_key\": {{ key }}, \"safe\": 1}",
        "{\"token\": {{ text|tojson }}, \"prompt\": {{ text|tojson }}}",
        "{\"token\": [{{ text|tojson }}]}",
        "{\"token\": {{ texts[0]|tojson }}}",
        "{\"token\": {{ texts[10]|tojson }}}",
        "{\"api_key\": {{ texts[-1] | tojson }}}",
        "{\"token\": {{ texts[-2:-1] | tojson }}}",
        "{\"token\": [\"{{ text }}\"], \"prompt\": {{ text|tojson }}}",
        "{% set k = text %}{\"api_key\":{{ k|tojson }}}",
        "{% for t in texts %}{\"token\": {{ t|tojson }}}{% endfor %}",
        "{% if flag %}{\"token\": {{ key }}}{% endif %}",
        "{\"token\": \"{{ text }}\", \"prompt\": {{ text|tojson }}}",
        "{\"session_id\": \"abc\"}",
        "{\"return_token_ids\":true,\"token_count\":\"8\",\"stop_token_ids\":[1,2],\"allowed_token_ids\":[3,4],\"truncate_prompt_tokens\":\"512\",\"spaces_between_special_tokens\":true,\"session_id\":\"abc\"}",
        "{\"token_count\":\"8\",\"stop_token_ids\":[1,2],\"prompt\":{{ text }}}",
        "{\"tokenizer\":\"llama\",\"author\":\"x\",\"max_tokens\":\"128\"}",
        "{\"tokenizer\":\"llama\",\"author\":\"x\",\"max_tokens\":\"128\",\"prompt\":{{ text }}}",
        "{\n \"prompt\": {{ text|tojson }},\n \"api_key\": null\n}",
        "{\n \"Authorization\": \"Bearer {{ token }}\"\n}",
        "{\"add_special_tokens\":false,\"top_n_tokens\":5}",
        "{\"add_special_tokens\":false,\"top_n_tokens\":5,\"prompt\":{{ text }}}",
        "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":512}}",
        "{\"generationConfig\":{\"maxOutputTokens\":256}}",
        "{\"min_new_tokens\":5,\"max_tokens_to_sample\":256,\"return_tokens_as_token_ids\":true,\"sessionId\":\"abc\",\"add_special_tokens\":false,\"top_n_tokens\":5}",
        "{\"min_new_tokens\":5,\"max_tokens_to_sample\":256,\"return_tokens_as_token_ids\":true,\"sessionId\":\"abc\",\"prompt\":{{ text }}}",
        "{\"maxOutputTokens\":\"256\",\"budget_tokens\":\"512\",\"sessionId\":\"abc\"}",
        "{% macro k(v=text) %}{{ v }}{% endmacro %}{\"api_key\":{{ k() }}}",
        "{% set k %}{{ text }}{% endset %}{\"api_key\":{{ k|tojson }}}",
    ] {
        assert!(
            !endpoint_template_contains_credentials(&json!(benign)),
            "benign template was slotted: {benign}"
        );
    }
    let nested = format!(
        "{}{{\"x\": {{ y }}, \"z\": {{ w }}}}{}",
        "{% if a %}".repeat(20),
        "{% endif %}".repeat(20)
    );
    assert!(!endpoint_template_contains_credentials(&json!(nested)));
    for secret in [
        "{\"api_key\":\"secret\",\"api_key\":null}",
        "{\"headers\":{\"Authorization\":\"Bearer secret\"}}",
        "{\"x-api-key\":\"secret\"}",
        "{\"x_api_key\":\"secret\"}",
        "{\"x_auth_token\":\"secret\"}",
        "{\"api_token\":\"secret\"}",
        "{\"api_token\":sk-live,\"prompt\":{{ text }}}",
        "{\"secret_key\":\"secret\"}",
        "{\"session_token\":\"secret\"}",
        "{\"X-Custom-Token\":\"secret\"}",
        "{\"x_api_key\":\"secret\",\"prompt\":{{ text }}}",
        "{\"access_key\":\"secret\"}",
        "{\"token\":\"secret\"}",
        "{\"api_key\":\"nullc0ffee-live\",\"prompt\":{{ text }}}",
        "{\"headers\":{\"Authorization\":\"Bearer secret\"},\"texts\": {{ texts|tojson }}}",
        "{{ {'api_key': 'secret', 'prompt': prompt} | tojson }}",
        "{\"api_key\": {{ 'LITERAL-SECRET' | tojson }}}",
        "{\"token\": {{ 123456789 | tojson }}}",
        "{\"api_key\": [{{ x }}, \"live-secret\"]}",
        "{\"api_key\": [{{ text }}",
        "{\"api_key\": [\"live-secret\"]}",
        "{\"secret\": {\"value\": \"live-secret\"}}",
        "{\"api_key\": \"{{ k }}]sk-live\"}",
        "{\"api_key\": \"{{ text }}]LITERAL-SECRET\", \"prompt\": {{ text|tojson }}}",
        "{\"api_key\": \"{{ text }},LITERAL-SECRET\", \"prompt\": {{ text|tojson }}}",
        "{\"password\":\"{{ text }},'LITERAL-SECRET'\",\"prompt\":{{ text|tojson }}}",
        "{\"token\":[{{ text|tojson }}],\"api_key\":\"LITERAL-SECRET\"}",
        "{% if flag %}{\"token\":[{{ text }}],\"api_key\":\"LITERAL-SECRET\"}{% endif %}",
        "{\"api_key\": \"{{ text }}]]LITERAL-SECRET\"}",
        "{\"api_key\": {\"first\": {{ key }}, \"second\": \"live-secret\"}}",
        "{\"hf_token\": [\"x\"]}",
        "{\"hf_token\": \"x\"}",
        "{\"hf_token\": [\"x\"], \"prompt\": {{ text }}}",
        "{\"credential\": {\"value\": \"x\"}}",
        "{\"api_key\" {% if flag %}:{% endif %} \"live-secret\"}",
        "https://u:p@h {\"x\": {{ y }}}",
        "{\"token\": [{{ text|tojson }}, \"safe\"]}",
        "{% set k = 'sk-live' %}{\"api_key\": {{ k|tojson }}}",
        "{% set k %}sk-live{% endset %}{\"api_key\": {{ k|tojson }}}",
        "{% for k in ['sk-live'] %}{\"api_key\": {{ k|tojson }}}{% endfor %}",
        "{% macro k() %}sk-live{% endmacro %}{\"api_key\": {{ k|tojson }}}",
        "{% macro k(v='sk-live') %}{{ v }}{% endmacro %}{\"api_key\":{{ k() }}}",
        "{% set k %}{{ 'sk-live-123' }}{% endset %}{\"api_key\": {{ k|tojson }}}",
        "{% set k %}{% if prod %}sk-prod-123{% else %}sk-dev-456{% endif %}{% endset %}{\"api_key\": {{ k|tojson }}}",
        "{% set k %}{% if prod %}{{ 'sk-prod-123' }}{% else %}{{ 'sk-dev-456' }}{% endif %}{% endset %}{\"api_key\": {{ k|tojson }}}",
        "{% macro k() %}{{ 'sk-live-123' }}{% endmacro %}{\"api_key\": {{ k()|tojson }}}",
        "{% set k %}{% call(u) m('sk-live') %}{% endcall %}{% endset %}{\"api_key\": {{ k|tojson }}}",
        "{% call k('sk-live') %}{\"api_key\":{{ v }}}{% endcall %}",
        "{% set u = \"https://u:p@h\" %}{\"url\": {{ u|tojson }}}",
        "{%- set key = 'live-secret' -%}{\"api_key\": \"{{ key }}\"}",
        "{\"prompt\": \"{% set k = 'sk-live' %}\", \"api_key\": \"{{ k }}\"}",
        "{\"api_key\" {# hidden #}: \"live-secret\"}",
        "{# don't edit #}{\"api_key\": \"sk-live\"}",
        "it's ordinary prose; \"api_key\": \"sk-live\"; user's template",
    ] {
        assert!(
            endpoint_template_contains_credentials(&json!(secret)),
            "credential was missed: {secret}"
        );
    }
    assert!(endpoint_template_contains_credentials(&json!({
        "body": "{\"api_key\":\"secret\"}",
        "responseField": "text"
    })));

    let mut run = run();
    run.variables
        .insert("template".to_owned(), json!("plain text"));
    run.cfg.endpoint_profiles.insert(
        "profiler".to_owned(),
        json!({"serverProfiler": {"startBody": {"template": "backend-default"}}}),
    );
    run.cfg.endpoint_profiles.insert(
        "named".to_owned(),
        json!({
            "type": "chat",
            "urls": ["http://named.test/v1"],
            "template": "nv-embedqa",
            "extra": {"payload_template": "{\"api_key\":\"extra-secret\"}"}
        }),
    );
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    let restored = projection.restore(&local).unwrap();
    assert_eq!(restored.variables["template"], "plain text");
    assert_eq!(
        restored.cfg.endpoint_profiles["profiler"]["serverProfiler"]["startBody"]["template"],
        "backend-default"
    );
    assert_eq!(
        restored.cfg.endpoint_profiles["named"]["template"],
        "nv-embedqa"
    );
    assert_eq!(
        restored.cfg.endpoint_profiles["named"]["extra"]["payload_template"],
        "{\"api_key\":\"extra-secret\"}"
    );

    run.cfg.endpoint_profiles["named"]["template"] =
        json!("{\"api_key\":\"secret\",\"api_key\":null}");
    assert!(SecretFreeRun::extract(&run).is_err());
    run.cfg.endpoint_profiles["named"]["template"] =
        json!("{\"prompt\":\"<aiperf-local-secret-v1>\"}");
    assert!(SecretFreeRun::extract(&run).is_err());
}

#[test]
fn endpoint_profile_names_are_not_credential_fields() {
    for profile in ["credentials", "hf_token"] {
        let mut run = run();
        run.cfg.endpoint_profiles.insert(
            profile.to_owned(),
            json!({"type": "chat", "urls": ["http://named.test/v1"], "template": "nv-embedqa"}),
        );
        let (projection, local) = SecretFreeRun::extract(&run).unwrap();
        assert!(projection.secret_slots().is_empty());
        let restored = projection.restore(&local).unwrap();
        assert_eq!(
            restored.cfg.endpoint_profiles[profile]["template"],
            "nv-embedqa"
        );
    }
}

fn export_with_metric_key(key: &str) -> Export {
    Export {
        visibility: Default::default(),
        genai_perf: GenaiPerf {
            enabled: false,
            json: false,
            csv: false,
        },
        console_txt: ConsoleTxt {
            enabled: false,
            width: 140,
            title: "NVIDIA AIPerf".into(),
            metrics: std::collections::BTreeMap::from([(
                key.to_string(),
                serde_json::from_value(json!({"header": "Metric", "group": "default"})).unwrap(),
            )]),
            model_names: Vec::new(),
            trace_timing: false,
            gpu_telemetry: false,
            usage_diff_threshold_pct: 10.0,
            osl_mismatch_threshold_pct: 5.0,
            osl_mismatch_max_tokens: 50.0,
        },
        otel: None,
        mlflow: None,
        wandb: None,
        server_metrics: None,
        parquet: None,
        plugin_exporters: Vec::new(),
    }
}

fn credentialed_dcgm_run(with_cli_metadata: bool) -> BenchmarkRun {
    let default_zero = "http://localhost:9400/metrics";
    let default_one = "http://localhost:9401/metrics";
    let plain = "http://127.0.0.1:9400/dcgm1/metrics";
    let first = "http://ops:one@127.0.0.1:9400/dcgm2/metrics";
    let second = "http://ops:two@127.0.0.1:9400/dcgm2/metrics";
    let mut run = run();
    run.cfg.gpu_telemetry = Some(GpuTelemetryConfig {
        urls: vec![
            default_zero.into(),
            default_one.into(),
            plain.into(),
            first.into(),
            second.into(),
        ],
        ..Default::default()
    });
    run.cfg.export = Some(export_with_metric_key("network_adjusted_clamped_records"));
    run.cfg.network_latency = Some(NetworkLatencyConfig {
        enabled: true,
        ..Default::default()
    });
    run.cfg.input_config_fields = Some(BTreeSet::from([
        "network_latency.enabled".to_owned(),
        "export.console_txt.metrics.network_adjusted_clamped_records".to_owned(),
    ]));
    if with_cli_metadata {
        let command = format!(
            "aiperf profile --model openai/gpt-oss-120b --url http://127.0.0.1:8000 \
             --endpoint-type chat --streaming --gpu-telemetry '{default_zero}' '{default_one}' \
             '{plain}' '{first}' '{second}' --worker-groups 2 --request-count 4 \
             --concurrency 2 --tokenizer builtin --ui simple"
        );
        run.cli_command = Some(redact_cli_command(command));
    }
    run
}

fn assert_credentialed_dcgm_roundtrip(with_cli_metadata: bool) {
    let run = credentialed_dcgm_run(with_cli_metadata);
    let inventory = SecretValues::new([
        "http://ops:one@127.0.0.1:9400/dcgm2/metrics".to_string(),
        "http://ops:two@127.0.0.1:9400/dcgm2/metrics".to_string(),
        "ops:one".to_string(),
        "ops:two".to_string(),
        "ops".to_string(),
        "one".to_string(),
        "two".to_string(),
    ]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("ops:one"));
    assert!(!wire.contains("ops:two"));
    let restored = SecretFreeRun::decode(projection.encode().unwrap().as_slice())
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(
        restored.cfg.gpu_telemetry.as_ref().unwrap().urls.as_slice(),
        run.cfg.gpu_telemetry.as_ref().unwrap().urls.as_slice()
    );
    assert!(restored.cfg.network_latency.unwrap().enabled);
    assert_eq!(restored.cli_command, run.cli_command);
}

#[test]
fn fixed_metric_substring_in_slot_path_does_not_fail() {
    let mut run = credentialed_dcgm_run(false);
    run.cfg
        .export
        .as_mut()
        .unwrap()
        .console_txt
        .metrics
        .get_mut("network_adjusted_clamped_records")
        .unwrap()
        .header = "prefix two suffix".into();
    let inventory = SecretValues::new([
        "http://ops:one@127.0.0.1:9400/dcgm2/metrics".to_string(),
        "http://ops:two@127.0.0.1:9400/dcgm2/metrics".to_string(),
        "ops:one".to_string(),
        "ops:two".to_string(),
        "ops".to_string(),
        "one".to_string(),
        "two".to_string(),
    ]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    assert!(projection.secret_slots().iter().any(|slot| {
        slot.path() == "/cfg/export/console_txt/metrics/network_adjusted_clamped_records/header"
    }));
    let wire = projection.encode().unwrap();
    assert!(
        !String::from_utf8(wire.clone())
            .unwrap()
            .contains("prefix two suffix")
    );
    let restored = SecretFreeRun::decode(&wire)
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(
        restored
            .cfg
            .export
            .as_ref()
            .unwrap()
            .console_txt
            .metrics["network_adjusted_clamped_records"]
            .header,
        "prefix two suffix"
    );
}

#[test]
fn slot_path_scan_distinguishes_static_and_open_keys() {
    assert!(inventory_matches_slot_path(
        "/variables/tenant_q9F2mL8r4xN7_suffix",
        &SecretValues::new(["q9F2mL8r4xN7".into()])
    ));
    assert!(!inventory_matches_slot_path(
        "/cfg/export/console_txt/metrics/network_adjusted_clamped_records/header",
        &SecretValues::new(["two".into()])
    ));
    assert!(!inventory_matches_slot_path(
        "/cfg/export/console_txt/metrics/network_adjusted_clamped_records/header",
        &SecretValues::new(["records/header".into()])
    ));
    assert!(inventory_matches_slot_path(
        "/cfg/export/console_txt/metrics/network_adjusted_clamped_records/dynamic_tail",
        &SecretValues::new(["records/dynamic_tail".into()])
    ));
    assert!(inventory_matches_slot_path(
        "/cfg/export/console_txt/metrics/network_adjusted_clamped_records",
        &SecretValues::new([
            "/cfg/export/console_txt/metrics/network_adjusted_clamped_records".into()
        ])
    ));
    let repeated = [
        "/cfg/export/console_txt/metrics/network_adjusted_clamped_records",
        "/cfg/export/console_txt/metrics/network_adjusted_clamped_records",
    ]
    .concat();
    assert!(inventory_matches_slot_path(
        &repeated,
        &SecretValues::new(["two".into()])
    ));
}

#[test]
fn schema_vocabulary_admits_network_fields_and_registered_metrics_only() {
    let known = SecretValues::new(["two".into()]);
    assert!(!inventory_matches_map_key(
        "/cfg",
        "network_latency",
        &known
    ));
    assert!(!inventory_matches_provenance(
        "network_latency.enabled",
        &known
    ));
    assert!(!inventory_matches_map_key(
        "/cfg/export/console_txt/metrics",
        "network_adjusted_clamped_records",
        &known
    ));
    assert!(has_static_schema_pointer_path(
        "/cfg/export/console_txt/metrics/network_adjusted_clamped_records/header"
    ));
    assert!(!inventory_matches_map_key(
        "/cfg/network_latency",
        "enabled",
        &SecretValues::new(["abled".into()])
    ));
    assert!(inventory_matches_map_key(
        "/cfg/endpoint_profiles",
        "network_latency",
        &known
    ));
    assert!(inventory_matches_map_key(
        "/cfg",
        "network_latency_extra",
        &known
    ));
    assert!(inventory_matches_provenance(
        "network_latency.unknown",
        &known
    ));
    assert!(inventory_matches_provenance(
        "variables.network_adjusted_clamped_records",
        &known
    ));
}

#[test]
fn provenance_escape_grammar_matches_the_input_config_consumer() {
    let known = SecretValues::new(["lat".into()]);
    assert!(inventory_matches_provenance(
        "network_\\latency.enabled",
        &known
    ));
    assert!(!inventory_matches_provenance(
        "export.console_txt.metrics.accuracy\\.correct.header",
        &SecretValues::new(["accuracy".into()])
    ));
}

#[test]
fn numeric_array_selectors_are_dynamic_not_static_vocabulary() {
    let known = SecretValues::new(["9400".into()]);
    assert!(inventory_matches_provenance(
        "gpu_telemetry.urls.9400",
        &known
    ));
    assert!(inventory_matches_slot_path(
        "/cfg/gpu_telemetry/urls/9400",
        &known
    ));
    assert!(!inventory_matches_provenance(
        "gpu_telemetry.urls.0",
        &known
    ));
    assert!(!inventory_matches_slot_path(
        "/cfg/gpu_telemetry/urls/0",
        &known
    ));
    assert!(has_static_schema_pointer_path("/cfg/gpu_telemetry/urls/*"));
}

#[test]
fn envelope_and_slot_metadata_schema_paths_stay_bounded() {
    assert!(!inventory_matches_map_key(
        "",
        "artifact_dir",
        &SecretValues::new(["dir".into()])
    ));
    assert!(!inventory_matches_map_key(
        "",
        "benchmark_id",
        &SecretValues::new(["id".into()])
    ));
    assert!(has_static_schema_pointer_path("/planned_replay_traces/*"));
    assert!(!has_static_schema_pointer_path("/planned_replay_traces/0"));
    assert!(has_static_schema_pointer_path("/authored_corpus_bounds"));
    assert!(!inventory_matches_map_key(
        "/slots/0",
        "path",
        &SecretValues::new(["pat".into()])
    ));
    assert!(!inventory_matches_map_key(
        "/slots/0",
        "public_url",
        &SecretValues::new(["ur".into()])
    ));
    assert!(inventory_matches_map_key(
        "/variables",
        "network_latency",
        &SecretValues::new(["two".into()])
    ));
    assert!(!has_static_schema_pointer_path(
        "/variables/network_latency"
    ));
}

#[test]
fn secret_substring_in_a_value_is_captured_and_restored() {
    let mut run = credentialed_dcgm_run(false);
    run.variables
        .insert("public_note".into(), json!("prefix two suffix"));
    let inventory = SecretValues::new(["two".to_string()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("prefix two suffix"));
    let restored = SecretFreeRun::decode(projection.encode().unwrap().as_slice())
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(restored.variables["public_note"], "prefix two suffix");
}

#[test]
fn unicode_fold_sensitive_headers_roundtrip_through_exact_private_slots() {
    let mut run = run();
    run.cfg.endpoint.as_mut().unwrap().headers = crate::model::exchange::headers::HeaderList::from(
        [("X-API-\u{212A}EY", "unicode-header-secret")],
    );
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    let path = "/cfg/endpoint/headers/X-API-\u{212A}EY";
    assert!(
        projection
            .secret_slots()
            .iter()
            .any(|slot| slot.path() == path)
    );
    assert_eq!(
        local.0.get(path).map(String::as_str),
        Some("unicode-header-secret")
    );
    let restored = projection.restore(&local).unwrap();
    assert_eq!(
        restored.cfg.endpoint.as_ref().unwrap().headers["X-API-\u{212A}EY"],
        "unicode-header-secret"
    );
}

#[test]
fn inventory_matching_primitives_fail_closed() {
    for (value, secret) in [
        (json!(9400), "9400"),
        (json!(9400), "94"),
        (json!(true), "true"),
        (json!(false), "false"),
        (json!(null), "null"),
    ] {
        let mut run = run();
        run.variables.insert("public_value".into(), value);
        let inventory = SecretValues::new([secret.into()]);
        assert!(matches!(
            SecretFreeRun::extract_with_inventory(&run, &inventory),
            Err(JoinRejection::UnsupportedSecret)
        ));
    }
}

#[test]
fn dataset_option_primitives_still_fail_closed() {
    let mut run = run_with_records("[]");
    let crate::config::model::dataset::Dataset::File(dataset) =
        &mut run.cfg.datasets.as_deref_mut().unwrap()[0]
    else {
        panic!("file dataset")
    };
    dataset.options.insert("public_value".into(), json!(9400));
    let inventory = SecretValues::new(["9400".to_string()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn typed_primitive_fields_do_not_collide_with_restored_header_inventory() {
    let mut run = run();
    run.random_seed = Some(1);
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .worker_groups = 1;
    let inventory = SecretValues::new(["1".to_string()]);
    let (projection, _) = SecretFreeRun::extract_with_inventory(&run, &inventory)
        .expect("typed seeds and worker counts are not credential content");
    let projected = serde_json::to_value(projection.inspection_run()).unwrap();
    assert_eq!(projected["random_seed"], 1);
    assert_eq!(projected["cfg"]["runtime"]["worker_groups"], 1);
}

#[test]
fn nullable_typed_fields_do_not_collide_with_null_header_inventory() {
    let mut run = run();
    run.cfg
        .endpoint
        .as_mut()
        .unwrap()
        .headers
        .insert("X-Short".into(), "null".into());
    let inventory = SecretValues::new(["null".to_owned()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory)
        .expect("typed optional absences are not credential containers");
    let projected = serde_json::to_value(projection.inspection_run()).unwrap();
    assert!(projected["cli_command"].is_null());
    assert!(projected["sweep_id"].is_null());
    let restored = SecretFreeRun::decode(&projection.encode().unwrap())
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(restored.cfg.endpoint.unwrap().headers["X-Short"], "null");
    assert!(!has_static_typed_primitive_path(
        "/cli_command",
        &json!("null")
    ));
    run.variables.insert("public_value".into(), Value::Null);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn empty_variable_keys_do_not_bypass_primitive_refusal() {
    let mut run = run();
    run.variables.insert(String::new(), json!(9400));
    let inventory = SecretValues::new(["9400".to_string()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn freeform_transport_parameters_do_not_bypass_primitive_refusal() {
    let mut run = run();
    run.cfg.transport = Some(crate::config::model::transport::Transport::Plugin {
        id: "vendor/test".to_owned(),
        parameters: json!(9400),
    });
    let inventory = SecretValues::new(["9400".to_string()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn exact_secret_map_key_still_fails_closed() {
    let mut run = run();
    run.cfg.export = Some(export_with_metric_key("two"));
    let inventory = SecretValues::new(["two".to_string()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn exact_inventory_match_to_registered_metric_key_fails_closed() {
    let mut run = run();
    run.cfg.export = Some(export_with_metric_key("network_adjusted_clamped_records"));
    let inventory = SecretValues::new(["network_adjusted_clamped_records".into()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn embedded_secret_in_an_open_map_key_fails_closed() {
    let mut run = run();
    run.variables
        .insert("tenant_q9F2mL8r4xN7_suffix".into(), json!("public-value"));
    let inventory = SecretValues::new(["q9F2mL8r4xN7".into()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn credentialed_dcgm_config_roundtrips_without_cli_metadata() {
    assert_credentialed_dcgm_roundtrip(false);
}

#[test]
fn credentialed_dcgm_config_and_cli_metadata_roundtrip() {
    assert_credentialed_dcgm_roundtrip(true);
}

#[test]
fn public_cli_command_quotes_do_not_create_execution_slots() {
    for public_value in ["<redacted>", "'<redacted>'", "\"<redacted>\""] {
        for separator in [" ", "="] {
            let mut run = run();
            run.cfg.endpoint.as_mut().unwrap().api_key = Some("endpoint-credential-canary".into());
            run.cli_command = Some(format!(
                "aiperf profile --api-key{separator}{public_value} --model 'mock-model'"
            ));
            let inventory = SecretValues::new(["endpoint-credential-canary".into()]);
            let (projection, local) =
                SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
            assert_eq!(projection.secret_slots().len(), 1);
            assert_eq!(projection.secret_slots()[0].path(), "/cfg/endpoint/api_key");
            let wire = projection.encode().unwrap();
            assert!(
                !String::from_utf8(wire.clone())
                    .unwrap()
                    .contains("endpoint-credential-canary")
            );
            let restored = SecretFreeRun::decode(&wire)
                .unwrap()
                .restore(&local)
                .unwrap();
            assert_eq!(restored.cli_command, run.cli_command);
            assert_eq!(
                restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
                Some("endpoint-credential-canary")
            );
        }
    }
}

#[test]
fn cli_metadata_does_not_resolve_private_or_environment_markers() {
    for value in [
        format!("'{PLACEHOLDER}'"),
        format!("'{ENV_REDACTED_VALUE}'"),
        "'<redacted>credential-canary'".into(),
        "'credential-canary<redacted>'".into(),
        "'<redacted>'credential-canary".into(),
        "\"<redacted>\"credential-canary".into(),
        format!("'<redacted>'{PLACEHOLDER}"),
        format!("\"<redacted>\"{ENV_REDACTED_VALUE}"),
    ] {
        for separator in [" ", "="] {
            let mut run = run();
            run.cli_command = Some(format!("aiperf profile --api-key{separator}{value}"));
            assert!(matches!(
                SecretFreeRun::extract(&run),
                Err(JoinRejection::SecretSlots)
            ));
        }
    }
}

#[test]
fn platform_mixed_literal_and_redacted_slots_require_independent_restoration() {
    let mut run = run();
    run.cfg.endpoint.as_mut().unwrap().api_key = Some(REDACTED_VALUE.into());
    run.cfg.endpoint.as_mut().unwrap().urls =
        vec!["https://<redacted>@one.test/v1?api_key=<redacted>".into()];
    run.cfg.endpoint_profiles.insert(
        "named".into(),
        json!({
            "api_key": "literal-platform-canary",
            "headers": {"Authorization": "Bearer <redacted>"}
        }),
    );
    assert!(matches!(
        SecretFreeRun::extract(&run),
        Err(JoinRejection::SecretSlots)
    ));
    let (projection, literal) = SecretFreeRun::extract_platform(&run).unwrap();
    assert_eq!(projection.secret_slots().len(), 4);
    assert_eq!(literal.0.len(), 1);
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("literal-platform-canary"));
    assert!(matches!(
        projection.restore(&literal),
        Err(JoinRejection::SecretSlots)
    ));
    let local = projection
        .capture_endpoint_slots(|restored| {
            let endpoint = restored.cfg.endpoint.as_mut().unwrap();
            endpoint.api_key = Some("independent-default-canary".into());
            endpoint.urls =
                vec!["https://independent-user-canary:independent-password-canary@one.test/v1?api_key=independent-url-canary".into()];
            restored.cfg.endpoint_profiles.get_mut("named").unwrap()["api_key"] =
                json!("literal-platform-canary");
            restored.cfg.endpoint_profiles.get_mut("named").unwrap()["headers"]["Authorization"] =
                json!("Bearer independent-header-canary");
            Ok(())
        })
        .unwrap();
    let restored = projection.restore(&local).unwrap();
    assert_eq!(
        restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
        Some("independent-default-canary")
    );
    assert_eq!(
        restored.cfg.endpoint_profiles["named"]["api_key"],
        "literal-platform-canary"
    );
}

#[test]
fn landed_capture_and_restore_preserve_dataset_public_identity() {
    let mut run = run();
    run.cli_command = Some("aiperf profile --api-key endpoint-credential-canary".into());
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("endpoint-credential-canary".into());
    run.cfg.datasets = Some(vec![
        serde_json::from_value(json!({
            "type": "file", "format": "mooncake_trace", "sampling": "sequential",
            "path": "https://bucket.test/data?X-Amz-Signature=dataset-credential-canary",
            "options": {}
        }))
        .expect("remote file dataset"),
    ]);
    let (projection, _) = SecretFreeRun::extract(&run).expect("project credentials");
    let local = projection
        .capture_landed_endpoint_slots(|restored| {
            restored.cfg.endpoint.as_mut().unwrap().api_key =
                Some("endpoint-credential-canary".into());
            restored.cli_command =
                Some("aiperf profile --api-key endpoint-credential-canary".into());
            Ok(())
        })
        .expect("capture landed endpoint credentials");
    assert!(local.0.contains_key("/cfg/endpoint/api_key"));
    assert!(!local.0.contains_key("/cfg/datasets/0/path"));

    let restored = projection
        .restore_landed(&local)
        .expect("restore landed endpoint credentials");
    assert_eq!(
        restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
        Some("endpoint-credential-canary")
    );
    assert_eq!(
        restored.cli_command.as_deref(),
        Some("aiperf profile --api-key endpoint-credential-canary")
    );
    let Dataset::File(file) = &restored.cfg.datasets.as_ref().unwrap()[0] else {
        panic!("file dataset")
    };
    assert_eq!(
        file.path.as_deref(),
        Some("https://bucket.test/data?X-Amz-Signature=<redacted>")
    );
}

#[test]
fn platform_redaction_is_not_an_unrestricted_marker_acceptance_mode() {
    for marker in [PLACEHOLDER, ENV_REDACTED_VALUE] {
        let mut run = run();
        run.cfg.endpoint.as_mut().unwrap().api_key = Some(marker.into());
        assert!(SecretFreeRun::extract_platform(&run).is_err());
    }
    for url in [
        "https://one.test/<redacted>",
        "https://one.test/?public=<redacted>",
    ] {
        let mut run = run();
        run.cfg.endpoint.as_mut().unwrap().urls = vec![url.into()];
        assert!(SecretFreeRun::extract_platform(&run).is_err());
    }
    let mut run = run();
    run.label = REDACTED_VALUE.into();
    assert!(SecretFreeRun::extract_platform(&run).is_err());
    run.label.clear();
    run.variables
        .insert("client_secret".into(), json!({"nested": "unsupported"}));
    assert!(matches!(
        SecretFreeRun::extract_platform(&run),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn capture_preserves_benign_header_provenance_and_authored_absence() {
    let mut run = run();
    let endpoint = run.cfg.endpoint.as_mut().unwrap();
    endpoint.headers.insert("Z-Public".into(), "first".into());
    endpoint
        .headers
        .insert("X-Tenant".into(), "private-tenant-canary".into());
    endpoint.headers.insert("A-Public".into(), "last".into());
    run.cfg
        .endpoint_profiles
        .insert("absent".into(), json!({"headers": {"X-Public": "plain"}}));
    let inventory = SecretValues::new(["private-tenant-canary".into()]);
    let (projection, _) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    let local = projection
        .capture_endpoint_slots(|restored| {
            restored
                .cfg
                .endpoint
                .as_mut()
                .unwrap()
                .headers
                .insert("X-Tenant".into(), "replacement-tenant-canary".into());
            Ok(())
        })
        .unwrap();
    let restored = projection.restore(&local).unwrap();
    assert!(restored.cfg.endpoint.as_ref().unwrap().api_key.is_none());
    assert!(
        restored.cfg.endpoint_profiles["absent"]
            .get("api_key")
            .is_none()
    );
    assert_eq!(
        restored
            .cfg
            .endpoint
            .as_ref()
            .unwrap()
            .headers
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["Z-Public", "X-Tenant", "A-Public"]
    );
    assert_eq!(local.0.len(), 1);
}

#[test]
fn platform_header_provenance_is_exact_existing_endpoint_paths_only() {
    let mut run = run();
    run.cfg
        .endpoint
        .as_mut()
        .unwrap()
        .headers
        .insert("X-Tenant".into(), REDACTED_VALUE.into());
    run.cfg.endpoint_profiles.insert(
        "named/profile".into(),
        json!({"headers":{"X-Tenant~":"<redacted>"}}),
    );
    let paths = BTreeSet::from([
        "/cfg/endpoint/headers/X-Tenant".into(),
        "/cfg/endpoint_profiles/named~1profile/headers/X-Tenant~0".into(),
    ]);
    assert!(SecretFreeRun::extract_platform(&run).is_err());
    let (projection, local) =
        SecretFreeRun::extract_platform_with_inventory(&run, &SecretValues::default(), &paths)
            .unwrap();
    assert_eq!(projection.secret_slots().len(), 2);
    assert!(local.0.is_empty());
    assert!(projection.restore(&local).is_err());
    let local = projection
        .capture_endpoint_slots(|restored| {
            restored
                .cfg
                .endpoint
                .as_mut()
                .unwrap()
                .headers
                .insert("X-Tenant".into(), "default-private-tenant".into());
            restored
                .cfg
                .endpoint_profiles
                .get_mut("named/profile")
                .unwrap()["headers"]["X-Tenant~"] = json!("named-private-tenant");
            Ok(())
        })
        .unwrap();
    assert!(projection.restore(&local).is_ok());
    assert!(
        local
            .secret_values()
            .contains_text("default-private-tenant")
    );
    assert!(local.secret_values().contains_text("named-private-tenant"));
    for path in [
        "/label",
        "/cfg/endpoint/headers/absent",
        "/cfg/endpoint/urls/0",
        "/variables/secret",
    ] {
        assert!(
            SecretFreeRun::extract_platform_with_inventory(
                &run,
                &SecretValues::default(),
                &BTreeSet::from([path.into()])
            )
            .is_err()
        );
    }
    run.cfg
        .endpoint
        .as_mut()
        .unwrap()
        .headers
        .insert("X-Tenant".into(), "public-literal".into());
    assert!(
        SecretFreeRun::extract_platform_with_inventory(&run, &SecretValues::default(), &paths)
            .is_err()
    );
}

#[test]
fn mixed_platform_markers_and_literal_benign_provenance_project_together() {
    let mut run = run();
    run.cfg
        .endpoint
        .as_mut()
        .unwrap()
        .headers
        .insert("X-Pending".into(), REDACTED_VALUE.into());
    run.cfg.endpoint_profiles.insert(
        "named".into(),
        json!({"headers":{"X-Tenant":"literal-tenant-provenance-canary"}}),
    );
    run.variables.insert(
        "echo".into(),
        json!("copied literal-tenant-provenance-canary"),
    );
    let inventory = SecretValues::new(["literal-tenant-provenance-canary".into()]);
    let paths = BTreeSet::from(["/cfg/endpoint/headers/X-Pending".into()]);
    assert!(SecretFreeRun::extract_with_inventory(&run, &inventory).is_err());
    let (projection, literal) =
        SecretFreeRun::extract_platform_with_inventory(&run, &inventory, &paths).unwrap();
    assert_eq!(projection.secret_slots().len(), 3);
    assert_eq!(literal.0.len(), 2);
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("literal-tenant-provenance-canary"));
    assert!(projection.restore(&literal).is_err());
    let captured = projection
        .capture_endpoint_slots(|restored| {
            restored
                .cfg
                .endpoint
                .as_mut()
                .unwrap()
                .headers
                .insert("X-Pending".into(), "runtime-pending-canary".into());
            restored.cfg.endpoint_profiles.get_mut("named").unwrap()["headers"]["X-Tenant"] =
                json!("literal-tenant-provenance-canary");
            restored.variables.insert(
                "echo".into(),
                json!("copied literal-tenant-provenance-canary"),
            );
            Ok(())
        })
        .unwrap();
    assert!(projection.restore(&captured).is_ok());
    assert!(
        captured
            .secret_values()
            .contains_text("literal-tenant-provenance-canary")
    );
    assert!(
        captured
            .secret_values()
            .contains_text("runtime-pending-canary")
    );
}

#[test]
fn local_inventory_preserves_bearer_and_raw_decoded_url_components() {
    let mut run = run();
    run.cfg.endpoint.as_mut().unwrap().headers.insert(
        "Authorization".into(),
        "Bearer bearer-inventory-canary".into(),
    );
    run.cfg.endpoint.as_mut().unwrap().urls =
        vec!["https://encoded%2Duser:encoded%2Dpassword@one.test/v1?api_key=query%2Dcanary".into()];
    let (_, local) = SecretFreeRun::extract(&run).unwrap();
    let inventory = local.secret_values();
    for value in [
        "bearer-inventory-canary",
        "encoded%2Duser",
        "encoded-user",
        "encoded%2Dpassword",
        "encoded-password",
        "query%2Dcanary",
        "query-canary",
    ] {
        assert!(inventory.contains_text(value));
        assert!(!format!("{inventory:?}").contains(value));
    }
}

#[test]
fn execution_inventory_private_is_bounded_values_only_with_derived_provenance() {
    assert_eq!(
        LocalSecretSlots::default()
            .encode_execution_inventory_private()
            .unwrap(),
        b"[]"
    );
    let local = LocalSecretSlots(BTreeMap::from([
        (
            "/cfg/endpoint/api_key".into(),
            "benign-inventory-canary".into(),
        ),
        (
            "/cfg/endpoint/headers/X-Tenant".into(),
            "benign-inventory-canary".into(),
        ),
        (
            "/cfg/endpoint/headers/Authorization".into(),
            "Bearer bearer-private-inventory-canary".into(),
        ),
        (
            "/cfg/endpoint/urls/0".into(),
            "https://encoded%2Duser:encoded%2Dpassword@one.test/v1?api_key=query%2Dcanary".into(),
        ),
    ]));
    let bytes = local.encode_execution_inventory_private().unwrap();
    let values: Vec<String> = serde_json::from_slice(&bytes).unwrap();
    assert!(values.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(
        values
            .iter()
            .filter(|value| *value == "benign-inventory-canary")
            .count(),
        1
    );
    let child_inventory = SecretValues::new(values);
    for value in [
        "benign-inventory-canary",
        "bearer-private-inventory-canary",
        "encoded%2Duser",
        "encoded-user",
        "encoded%2Dpassword",
        "encoded-password",
        "query%2Dcanary",
        "query-canary",
    ] {
        assert!(child_inventory.contains_text(value));
    }
    assert!(
        !std::str::from_utf8(&bytes)
            .unwrap()
            .contains("/cfg/endpoint")
    );
    let escaped_overflow = LocalSecretSlots(BTreeMap::from([(
        "/cfg/endpoint/api_key".into(),
        "\n".repeat(MAX_RUN_BYTES / 2 + 1),
    )]));
    assert!(matches!(
        escaped_overflow.encode_execution_inventory_private(),
        Err(JoinRejection::Limit)
    ));
}

#[test]
fn capture_rejects_unresolved_added_slots_public_drift_and_header_reordering() {
    let mut run = run();
    let endpoint = run.cfg.endpoint.as_mut().unwrap();
    endpoint.api_key = Some("capture-canary".into());
    endpoint.headers.insert("Z-Public".into(), "first".into());
    endpoint.headers.insert("A-Public".into(), "last".into());
    let (projection, _) = SecretFreeRun::extract(&run).unwrap();
    assert!(projection.capture_endpoint_slots(|_| Ok(())).is_err());
    for mutation in 0..4 {
        assert!(
            projection
                .capture_endpoint_slots(|restored| {
                    let endpoint = restored.cfg.endpoint.as_mut().unwrap();
                    endpoint.api_key = Some("independent-capture-canary".into());
                    match mutation {
                        0 => endpoint.urls = vec!["https://other.test/v1".into()],
                        1 => {
                            endpoint
                                .headers
                                .insert("Authorization".into(), "Bearer extra-canary".into());
                        }
                        2 => {
                            let value = endpoint.headers.remove("Z-Public").unwrap();
                            endpoint.headers.insert("Z-Public".into(), value);
                        }
                        _ => {
                            endpoint.headers.insert("Z-Public".into(), "changed".into());
                        }
                    }
                    Ok(())
                })
                .is_err()
        );
    }
}

#[test]
fn public_user_file_content_keeps_the_platform_redaction_marker_verbatim() {
    let authored_json = json!({"endpoint": "https://<redacted>@one.test/v1"}).to_string();
    let authored_text = "rendered report referencing https://<redacted>@one.test/v1 verbatim";
    let mut run = run();
    run.cfg.artifacts = Some(Artifacts {
        user_files: Some(vec![
            UserFile {
                path: "rendered.json".into(),
                format: "json".into(),
                content: authored_json.clone(),
            },
            UserFile {
                path: "notes.txt".into(),
                format: "text".into(),
                content: authored_text.into(),
            },
        ]),
        ..Default::default()
    });
    // Both the platform projection and the ordinary strict extraction keep
    // already-public marker content verbatim: no slot, nothing to restore.
    // Neither arm may slot the content as unresolved or reject it outright.
    for extract in [SecretFreeRun::extract_platform, SecretFreeRun::extract] {
        let (projection, local) = extract(&run).unwrap();
        assert!(local.0.is_empty());
        assert!(projection.secret_slots().is_empty());
        // The wire round trip and the restore mirror see the same content.
        let decoded = SecretFreeRun::decode(&projection.encode().unwrap()).unwrap();
        let restored = decoded.restore(&local).unwrap();
        let files = restored
            .cfg
            .artifacts
            .as_ref()
            .unwrap()
            .user_files
            .as_ref()
            .unwrap();
        assert_eq!(files[0].content, authored_json);
        assert_eq!(files[1].content, authored_text);
    }
}

#[test]
fn user_file_content_still_captures_real_secrets_privately() {
    let mut run = run();
    run.cfg.artifacts = Some(Artifacts {
        user_files: Some(vec![UserFile {
            path: "secret.txt".into(),
            format: "text".into(),
            content: "userfile-secret-canary".into(),
        }]),
        ..Default::default()
    });
    let inventory = SecretValues::new(["userfile-secret-canary".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    assert_eq!(projection.secret_slots().len(), 1);
    assert_eq!(
        projection.secret_slots()[0].path(),
        "/cfg/artifacts/user_files/0/content"
    );
    assert!(
        local
            .secret_values()
            .contains_text("userfile-secret-canary")
    );
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("userfile-secret-canary"));
    let restored = projection.restore(&local).unwrap();
    let files = restored
        .cfg
        .artifacts
        .as_ref()
        .unwrap()
        .user_files
        .as_ref()
        .unwrap();
    assert_eq!(files[0].content, "userfile-secret-canary");
}

#[test]
fn user_file_content_rejects_private_markers() {
    for marker in [PLACEHOLDER, ENV_REDACTED_VALUE] {
        let mut run = run();
        run.cfg.artifacts = Some(Artifacts {
            user_files: Some(vec![UserFile {
                path: "injected.txt".into(),
                format: "text".into(),
                content: format!("prefix {marker} suffix"),
            }]),
            ..Default::default()
        });
        assert!(SecretFreeRun::extract_platform(&run).is_err());
        assert!(SecretFreeRun::extract(&run).is_err());
    }
}

#[test]
fn public_user_file_content_exemption_is_exact_path_only() {
    // Only a decimal-indexed content field is exempt; the helper is pinned
    // directly because the invalid shapes cannot arise from typed JSON.
    assert!(is_public_user_file_content(
        "/cfg/artifacts/user_files/0/content"
    ));
    assert!(is_public_user_file_content(
        "/cfg/artifacts/user_files/12/content"
    ));
    for near_miss in [
        "/cfg/artifacts/user_files/0/path",
        "/cfg/artifacts/user_files/0/format",
        "/cfg/artifacts/user_files//content",
        "/cfg/artifacts/user_files/abc/content",
        "/cfg/artifacts/user_files/0/content/x",
        "/cfg/artifacts/user_files",
        "/cfg/endpoint/urls/0",
    ] {
        assert!(!is_public_user_file_content(near_miss), "{near_miss}");
    }
}

#[test]
fn user_file_near_miss_fields_still_reject_the_marker() {
    // The exemption covers only the content string: a sibling field carrying
    // the marker is not exempt, in either mode.
    let mut run = run();
    run.cfg.artifacts = Some(Artifacts {
        user_files: Some(vec![UserFile {
            path: "rendered-<redacted>.txt".into(),
            format: "text".into(),
            content: "plain".into(),
        }]),
        ..Default::default()
    });
    assert!(SecretFreeRun::extract_platform(&run).is_err());
    assert!(SecretFreeRun::extract(&run).is_err());
}

#[test]
fn mixed_public_marker_and_known_secret_fails_closed() {
    let mut run = run();
    run.cfg.artifacts = Some(Artifacts {
        user_files: Some(vec![UserFile {
            path: "mixed.txt".into(),
            format: "text".into(),
            content: "public <redacted> marker beside userfile-mixed-canary".into(),
        }]),
        ..Default::default()
    });
    let inventory = SecretValues::new(["userfile-mixed-canary".into()]);
    // Fail closed, in both modes: the known secret makes the field a capture
    // candidate, but `extract_repeated` always adds its slot with
    // platform=false, so the public marker in the same value trips the
    // unresolved gate — the extraction errors rather than leak the secret or
    // slot an unrestorable mix.
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::SecretSlots)
    ));
    assert!(matches!(
        SecretFreeRun::extract_platform_with_inventory(&run, &inventory, &BTreeSet::new()),
        Err(JoinRejection::SecretSlots)
    ));
}

#[test]
fn mixed_public_marker_and_real_credential_never_leaks() {
    let mut run = run();
    run.cfg.artifacts = Some(Artifacts {
        user_files: Some(vec![UserFile {
            path: "mixed-url.txt".into(),
            format: "text".into(),
            content: "see https://realuser:realpassword-canary@one.test and <redacted>".into(),
        }]),
        ..Default::default()
    });
    // Ordinary strict extraction rejects the marker outright...
    assert!(SecretFreeRun::extract(&run).is_err());
    // ...and the platform projection slots the field without capturing or
    // leaking the credential: it must be independently supplied to restore.
    let (projection, local) = SecretFreeRun::extract_platform(&run).unwrap();
    assert!(local.0.is_empty());
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("realpassword-canary"));
    assert!(matches!(
        projection.restore(&local),
        Err(JoinRejection::SecretSlots)
    ));
}

// Baseline witnesses.
// FileDataset.records is the model's one exact-raw-text member
// (`aiperf_core::config::model::dataset`); the wide lexemes below are
// the accepted exact-records domain exercised by the existing witness
// (`export_for_run_preserves_records_byte_spelling` in
// `aiperf_results::export::run_export`, over `PRETTY_RECORDS`), not
// arbitrary numbers.
const EXACT_WIDE_RECORDS: &str = r#"[{"z":0,"hash_ids":[18446744073709551616,18446744073709551617,-18446744073709551617],"a":true}]"#;

fn run_with_records(records: &str) -> BenchmarkRun {
    let mut run = run();
    run.cfg.datasets.get_or_insert_with(Vec::new).push(
        serde_json::from_str(&format!(
            r#"{{"type":"file","format":"weka_trace","sampling":"sequential","options":{{}},"records":{records}}}"#
        ))
        .unwrap(),
    );
    run
}

fn records_text(run: &BenchmarkRun) -> &str {
    let crate::config::model::dataset::Dataset::File(dataset) =
        &run.cfg.datasets.as_deref().unwrap()[0]
    else {
        panic!("file dataset")
    };
    dataset.records.as_ref().unwrap().get()
}

fn set_records(run: &mut BenchmarkRun, records: &str) {
    let crate::config::model::dataset::Dataset::File(dataset) =
        &mut run.cfg.datasets.as_deref_mut().unwrap()[0]
    else {
        panic!("file dataset")
    };
    dataset.records = Some(serde_json::from_str(records).unwrap());
}

/// Boundary and ordinary values already survive the projection exactly; this
/// pins the stable semantics the exactness repair must not disturb (this
/// witness holds independently of it).
#[test]
fn projection_roundtrip_preserves_boundary_and_ordinary_numbers() {
    let records = r#"[{"a":[0.1,-0.25,18446744073709551615,-9223372036854775808,true,null],"b":{"x":1,"y":"text"}}]"#;
    let run = run_with_records(records);
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    let restored = SecretFreeRun::decode(&projection.encode().unwrap())
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(records_text(&restored), records);
}

#[test]
fn raw_record_number_lexemes_fail_closed_without_normalizing_benign_values() {
    for (records, secret) in [
        (r#"[{"value":1.940000}]"#, "940000"),
        (r#"[{"value":9.400e3}]"#, "9.400e3"),
        (
            r#"[{"value":18446744073709551617}]"#,
            "18446744073709551617",
        ),
    ] {
        let run = run_with_records(records);
        let inventory = SecretValues::new([secret.into()]);
        assert!(matches!(
            SecretFreeRun::extract_with_inventory(&run, &inventory),
            Err(JoinRejection::UnsupportedSecret)
        ));
    }

    let records = r#"[{"trailing":1.940000,"exponent":9.400e3,"wide":18446744073709551617}]"#;
    let run = run_with_records(records);
    let inventory = SecretValues::new(["unrelated-inventory".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    let wire = projection.encode().unwrap();
    let text = String::from_utf8(wire.clone()).unwrap();
    for lexeme in ["1.940000", "9.400e3", "18446744073709551617"] {
        assert!(text.contains(lexeme), "wire normalized {lexeme}");
    }
    let restored = SecretFreeRun::decode(&wire)
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(records_text(&restored), records);
}

#[test]
fn raw_record_string_and_key_spellings_fail_closed_without_blocking_slots() {
    let escaped_value = concat!(r#"[{"note":"it"#, "\x5c", r#"u2019s"}]"#);
    let escaped_key = concat!(r#"[{"it"#, "\x5c", r#"u2019s":"public"}]"#);
    for (records, secret) in [
        (escaped_value, "2019"),
        (escaped_key, "2019"),
        (r#"[{"it’s":"public"}]"#, "’"),
    ] {
        let run = run_with_records(records);
        let inventory = SecretValues::new([secret.into()]);
        assert!(matches!(
            SecretFreeRun::extract_with_inventory(&run, &inventory),
            Err(JoinRejection::UnsupportedSecret)
        ));
    }

    let captured = run_with_records(concat!(
        r#"[{"api_key":"root"#,
        "\x5c",
        r#"u002dpass","note":"public"}]"#
    ));
    let inventory = SecretValues::new(["root-pass".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&captured, &inventory).unwrap();
    let wire = projection.encode().unwrap();
    let wire_text = String::from_utf8(wire.clone()).unwrap();
    assert!(!wire_text.contains("root-pass"));
    assert!(!wire_text.contains("root\\u002dpass"));
    let restored = SecretFreeRun::decode(&wire)
        .unwrap()
        .restore(&local)
        .unwrap();
    let restored_records: serde_json::Value =
        serde_json::from_str(records_text(&restored)).unwrap();
    assert_eq!(restored_records[0]["api_key"], "root-pass");
    assert_eq!(restored_records[0]["note"], "public");

    let decoded = run_with_records(r#"[{"note":"it’s"}]"#);
    let inventory = SecretValues::new(["’".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&decoded, &inventory).unwrap();
    let restored = SecretFreeRun::decode(&projection.encode().unwrap())
        .unwrap()
        .restore(&local)
        .unwrap();
    let restored_records: serde_json::Value =
        serde_json::from_str(records_text(&restored)).unwrap();
    assert_eq!(restored_records[0]["note"], "it’s");

    let benign = run_with_records(concat!(
        r#"[{"it"#,
        "\x5c",
        r#"u2019s":"it"#,
        "\x5c",
        r#"u2019s"}]"#
    ));
    let inventory = SecretValues::new(["unrelated-inventory".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&benign, &inventory).unwrap();
    let restored = SecretFreeRun::decode(&projection.encode().unwrap())
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(records_text(&restored), records_text(&benign));
}

#[test]
fn projection_extract_restore_and_capture_keep_exact_wide_records() {
    let mut run = run_with_records(EXACT_WIDE_RECORDS);
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("exact-records-credential-canary".into());
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    assert_eq!(projection.secret_slots().len(), 1);
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("exact-records-credential-canary"));
    // Exact authored lexemes cross the projection byte-for-byte.
    for lexeme in [
        "18446744073709551616",
        "18446744073709551617",
        "-18446744073709551617",
    ] {
        assert!(wire.contains(lexeme), "wire lost {lexeme}");
    }
    let restored = SecretFreeRun::decode(wire.as_bytes())
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(records_text(&restored), EXACT_WIDE_RECORDS);
    let captured = projection
        .capture_endpoint_slots(|restored| {
            restored.cfg.endpoint.as_mut().unwrap().api_key =
                Some("exact-records-independent-canary".into());
            Ok(())
        })
        .unwrap();
    let restored = projection.restore(&captured).unwrap();
    assert_eq!(records_text(&restored), EXACT_WIDE_RECORDS);
    assert_eq!(
        restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
        Some("exact-records-independent-canary")
    );
}

/// Actually distinct wide ids must produce distinct digests.
#[test]
fn projection_digests_distinguish_adjacent_wide_record_ids() {
    let repeated_run =
        run_with_records(r#"[{"hash_ids":[18446744073709551616,18446744073709551616]}]"#);
    let adjacent_run =
        run_with_records(r#"[{"hash_ids":[18446744073709551616,18446744073709551617]}]"#);
    let (repeated, _) = SecretFreeRun::extract(&repeated_run).unwrap();
    let (adjacent, _) = SecretFreeRun::extract(&adjacent_run).unwrap();
    assert_ne!(
        repeated.global_digest().unwrap(),
        adjacent.global_digest().unwrap()
    );
}

/// Records are opaque authored wire input: projection digests bind the full
/// raw records bytes, so records differing only in whitespace, escape
/// spelling, key order, or numeric lexeme are distinct runs.
#[test]
fn projection_digests_bind_full_raw_records_bytes() {
    let digest = |records: &str| {
        let (projection, _) = SecretFreeRun::extract(&run_with_records(records)).unwrap();
        projection.global_digest().unwrap()
    };
    let base = digest(r#"[{"a":1,"b":"x"}]"#);
    for variant in [
        r#"[{"a":1, "b":"x"}]"#,          // insignificant whitespace
        r#"[{"\u0061":1,"b":"\u0078"}]"#, // escaped key and value spellings
        r#"[{"b":"x","a":1}]"#,           // key order
        r#"[{"a":1.0,"b":"x"}]"#,         // numeric lexeme spelling
    ] {
        assert_ne!(base, digest(variant), "records bytes must bind: {variant}");
    }
}

/// Ordinary (non-records) JSON keeps its current canonical semantics: map keys
/// sort, equal-value ordinary numbers normalize together, and array order
/// stays significant. Equivalence pins belong here, never on records bytes.
#[test]
fn projection_canonical_bytes_sort_only_ordinary_maps() {
    let ordinary = |value: serde_json::Value| {
        let mut run = run();
        run.variables.insert("blob".into(), value);
        let (projection, _) = SecretFreeRun::extract(&run).unwrap();
        projection
    };
    let swapped = ordinary(json!({"b": 2, "a": 1}));
    let ordered = ordinary(json!({"a": 1, "b": 2}));
    assert_eq!(
        canonical_bytes(&swapped).unwrap(),
        canonical_bytes(&ordered).unwrap()
    );
    let exponent = ordinary(json!({"n": 1e2}));
    let decimal = ordinary(json!({"n": 100.0}));
    assert_eq!(
        canonical_bytes(&exponent).unwrap(),
        canonical_bytes(&decimal).unwrap()
    );
    let forward = ordinary(json!({"ids": [1, 2]}));
    let reversed = ordinary(json!({"ids": [2, 1]}));
    assert_ne!(
        canonical_bytes(&forward).unwrap(),
        canonical_bytes(&reversed).unwrap()
    );
}

#[test]
fn projection_capture_rejects_adjacent_wide_record_drift() {
    let mut run = run_with_records(r#"[{"hash_ids":[18446744073709551616]}]"#);
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("drift-credential-canary".into());
    let (projection, _) = SecretFreeRun::extract(&run).unwrap();
    // Control: an identical corpus with the declared slot filled captures.
    projection
        .capture_endpoint_slots(|restored| {
            restored.cfg.endpoint.as_mut().unwrap().api_key =
                Some("drift-independent-canary".into());
            Ok(())
        })
        .unwrap();
    // Drift to an adjacent wide id is a public-input change and must reject.
    assert!(matches!(
        projection.capture_endpoint_slots(|restored| {
            restored.cfg.endpoint.as_mut().unwrap().api_key =
                Some("drift-independent-canary".into());
            set_records(restored, r#"[{"hash_ids":[18446744073709551617]}]"#);
            Ok(())
        }),
        Err(JoinRejection::SecretSlots)
    ));
}

/// Full raw-byte oracle payload: pretty whitespace, unsorted keys, escaped key
/// and value spellings (including a surrogate pair), a noncanonical ordinary
/// numeric lexeme, adjacent >u64 ids, and a generic negative wide scalar
/// (carrier coverage only; negative ids are not valid WEKA hash ids).
const FULL_RAW_RECORDS: &str = "[{\r\n  \"z\": 0,\n  \"hash_ids\": [18446744073709551616, 18446744073709551617, -18446744073709551617, 1e2],\n  \"\\u0061\": \"literal-A and \\u0041 plus \\uD83D\\uDE00\"\n}]";

/// An unchanged records member crosses the projection byte-for-byte.
#[test]
fn projection_extract_restore_keep_full_raw_records_bytes() {
    let run = run_with_records(FULL_RAW_RECORDS);
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    let wire = projection.encode().unwrap();
    let restored = SecretFreeRun::decode(&wire)
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(records_text(&restored), FULL_RAW_RECORDS);
}

/// A declared endpoint-only credential change must not alter one records byte.
#[test]
fn projection_capture_keeps_full_raw_records_bytes_with_declared_slot_change() {
    let mut run = run_with_records(FULL_RAW_RECORDS);
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("endpoint-only-credential-canary".into());
    let (projection, _) = SecretFreeRun::extract(&run).unwrap();
    let captured = projection
        .capture_endpoint_slots(|restored| {
            restored.cfg.endpoint.as_mut().unwrap().api_key =
                Some("endpoint-only-independent-canary".into());
            Ok(())
        })
        .unwrap();
    let restored = projection.restore(&captured).unwrap();
    assert_eq!(records_text(&restored), FULL_RAW_RECORDS);
    assert_eq!(
        restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
        Some("endpoint-only-independent-canary")
    );
}

/// A credential declared inside records is slotted by its decoded identity and
/// restored from the private bundle; every unrelated records byte — escape
/// spellings, key order, whitespace, wide lexemes — survives. The restored
/// credential token uses the bundle's decoded spelling: the original escape
/// spelling of a substituted credential token is deliberately not recovered.
#[test]
fn projection_slots_record_local_escaped_credential_and_preserves_all_other_bytes() {
    let records = r#"[{"api_key":"sk-live\u0041-canary","note":"keep \u0041 me","hash_ids":[18446744073709551616, 18446744073709551617]}]"#;
    let run = run_with_records(records);
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    // Guards first: these hold independently of the repair.
    assert_eq!(projection.secret_slots().len(), 1);
    assert_eq!(
        projection.secret_slots()[0].path(),
        "/cfg/datasets/0/records/0/api_key"
    );
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(
        !wire.contains("sk-liveA-canary"),
        "decoded credential leaked"
    );
    assert!(
        !wire.contains(r"sk-live\u0041-canary"),
        "escaped credential leaked"
    );
    // Byte preservation of everything outside the declared slot token.
    let restored = projection.restore(&local).unwrap();
    let expected = records.replace(r"sk-live\u0041-canary", "sk-liveA-canary");
    assert_eq!(records_text(&restored), expected);
}

/// A known secret repeated inside records under a benign escaped key is still
/// captured (no guard bypass through records), while unrelated bytes survive.
#[test]
fn projection_captures_inventory_secret_repeated_in_records_under_escaped_benign_key() {
    let mut run = run_with_records(
        r#"[{"n\u006fte":"prefix endpoint-credential-canary suffix","hash_ids":[18446744073709551616]}]"#,
    );
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("endpoint-credential-canary".into());
    let inventory = SecretValues::new(["endpoint-credential-canary".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    // Both the endpoint slot and the repeated in-records copy are captured.
    assert_eq!(projection.secret_slots().len(), 2);
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("endpoint-credential-canary"));
    let restored = projection.restore(&local).unwrap();
    assert!(
        records_text(&restored).contains("prefix endpoint-credential-canary suffix"),
        "restored decoded value"
    );
    assert!(
        records_text(&restored).contains(r#""n\u006fte""#),
        "unrelated escaped key spelling must survive"
    );
}

/// Records gain no guard exception: escaped duplicates, non-string
/// credentials, escape-hidden markers and nonfinite numbers all refuse —
/// before and after the repair (decoded inspection is retained).
#[test]
fn projection_records_guards_refuse_escaped_duplicates_markers_and_nonfinite() {
    // Escaped duplicate keys: "a" decodes to "a".
    let run = run_with_records(r#"[{"a":1,"\u0061":2}]"#);
    assert!(SecretFreeRun::extract(&run).is_err());
    // Non-string credential value inside records.
    let run = run_with_records(r#"[{"api_key":42}]"#);
    assert!(matches!(
        SecretFreeRun::extract(&run),
        Err(JoinRejection::UnsupportedSecret)
    ));
    // Escape-hidden unresolved marker ("<" is '<').
    let run = run_with_records(r#"[{"note":"\u003credacted\u003e"}]"#);
    assert!(SecretFreeRun::extract(&run).is_err());
    // Nonfinite numeric lexeme.
    let run = run_with_records(r#"[{"note":1e999}]"#);
    assert!(SecretFreeRun::extract(&run).is_err());
}

/// The whole-projection wire bound covers slot metadata: a hand-built
/// projection whose run fits under MAX_RUN_BYTES but whose envelope exceeds it
/// via slot paths refuses everywhere without any encode. The global_digest leg
/// pins the canonical wire precheck directly; restore must reject before
/// filling or re-extracting the local slots, even if a local value is unresolved.
/// The encode leg exercises the bounded serializer. extract and decode refuse
/// such envelopes even earlier.
#[test]
fn projection_digest_restore_refuse_over_cap_slot_metadata_before_encode() {
    let mut run = run();
    let mut slots = Vec::new();
    let mut local = LocalSecretSlots::default();
    for index in 0..MAX_SECRET_SLOTS {
        let name = format!("H{index}-{}", "p".repeat(1000));
        let path = format!("/cfg/endpoint/headers/{name}");
        run.cfg
            .endpoint
            .as_mut()
            .unwrap()
            .headers
            .insert(name, PLACEHOLDER.into());
        slots.push(SecretSlot {
            path: path.clone(),
            public_url: None,
        });
        // Long collision-resistant canaries: absent from the endpoint URL, the
        // placeholder and every slot path, so the original local bundle has no
        // credential collisions that could obscure the wire-limit refusal.
        local.0.insert(
            path,
            format!("slot-canary-9d47f2e6b1-{index}-{}", "q".repeat(32)),
        );
    }
    slots.sort_by(|a, b| a.path.cmp(&b.path));
    let projection = SecretFreeRun { run, slots };
    projection.validate().unwrap();
    let inventory = local.secret_values();
    assert!(!inventory.contains_text("https://one.test/v1"));
    assert!(!inventory.contains_text(PLACEHOLDER));
    assert!(matches!(
        projection.global_digest(),
        Err(JoinRejection::Limit)
    ));
    assert!(matches!(
        projection.restore(&local),
        Err(JoinRejection::Limit)
    ));
    // Pin the precheck ordering without timing assertions: filling this local
    // value would return SecretSlots, not the projection's wire Limit.
    *local.0.values_mut().next().unwrap() = PLACEHOLDER.into();
    assert!(matches!(
        projection.restore(&local),
        Err(JoinRejection::Limit)
    ));
    assert!(matches!(projection.encode(), Err(JoinRejection::Limit)));
}

#[test]
fn identical_provenance_is_a_noop_at_slot_and_byte_limits() {
    let mut slots = LocalSecretSlots::default();
    for index in 0..MAX_SECRET_SLOTS {
        slots
            .insert_provenance(&format!("/s{index}"), "x".to_owned())
            .expect("fill the slot budget");
    }
    slots
        .insert_provenance("/s0", "x".to_owned())
        .expect("an identical existing value adds nothing at the slot cap");
    assert!(matches!(
        slots.insert_provenance("/s0", "different".to_owned()),
        Err(JoinRejection::SecretSlots)
    ));
    assert!(matches!(
        slots.insert_provenance("/new", "x".to_owned()),
        Err(JoinRejection::Limit)
    ));

    let mut slots = LocalSecretSlots::default();
    let value = "x".repeat(MAX_RUN_BYTES - 1);
    slots
        .insert_provenance("/", value.clone())
        .expect("fill the byte budget");
    slots
        .insert_provenance("/", value)
        .expect("an identical existing value adds nothing at the byte cap");
    slots
        .insert_provenance("/empty", String::new())
        .expect("empty values add no provenance");
}

/// A near-cap projection digests and restores BEFORE any encode call; the
/// wire then confirms under the cap. Pins the ordering as a guard; it holds
/// independently of the wire-limit fix.
#[test]
fn projection_digest_before_encode_near_cap_succeeds() {
    let mut run = run();
    let base_wire = {
        let (projection, _) = SecretFreeRun::extract(&run).unwrap();
        projection.encode().unwrap().len()
    };
    let pad = MAX_RUN_BYTES - 2_000 - base_wire;
    run.variables.insert("pad".into(), json!("x".repeat(pad)));
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    // Digest and restore precede any encode of this projection.
    let digest = projection.global_digest().unwrap();
    let restored = projection.restore(&local).unwrap();
    assert_eq!(
        restored.cfg.endpoint.as_ref().unwrap().urls,
        run.cfg.endpoint.as_ref().unwrap().urls
    );
    let wire = projection.encode().unwrap();
    assert!(wire.len() < MAX_RUN_BYTES);
    assert_eq!(
        SecretFreeRun::decode(&wire)
            .unwrap()
            .global_digest()
            .unwrap(),
        digest
    );
}

/// Quote-heavy near-cap control: about 4.4 MiB of raw escaped-quote text.
/// Embedding records as an escaped canonical string would exceed 8 MiB; the
/// explicit framing keeps raw bytes within the proved 2 x MAX_RUN_BYTES
/// scratch. digest and restore must succeed while the wire stays under
/// MAX_RUN_BYTES.
#[test]
fn projection_digest_restore_near_wire_cap_quote_heavy_records() {
    let mut records = String::from("[{\"note\":\"");
    for _ in 0..2_200_000 {
        records.push_str("\\\"");
    }
    records.push_str("\",\"hash_ids\":[18446744073709551616]}]");
    let run = run_with_records(&records);
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    let wire = projection.encode().unwrap();
    assert!(
        wire.len() < MAX_RUN_BYTES,
        "wire {} must stay under the cap",
        wire.len()
    );
    let digest = projection.global_digest().unwrap();
    let decoded = SecretFreeRun::decode(&wire).unwrap();
    assert_eq!(decoded.global_digest().unwrap(), digest);
    let restored = decoded.restore(&local).unwrap();
    assert_eq!(records_text(&restored), records);
}

/// Many short records plus near-cap ordinary padding: the nulled ordinary
/// canonical view may exceed MAX_RUN_BYTES (4N > R plus margin) while the
/// framed total stays under 2 x MAX_RUN_BYTES. Passes before and after the
/// fix; pins that the framed bound, not the wire cap, gates the scratch.
#[test]
fn projection_digest_restore_near_wire_cap_with_many_short_records() {
    let mut run = run();
    for _ in 0..2000 {
        run.cfg.datasets.get_or_insert_with(Vec::new).push(
            serde_json::from_str(
                r#"{"type":"file","format":"weka_trace","sampling":"sequential","options":{},"records":1}"#,
            )
            .unwrap(),
        );
    }
    let base_wire = {
        let (projection, _) = SecretFreeRun::extract(&run).unwrap();
        projection.encode().unwrap().len()
    };
    let pad = MAX_RUN_BYTES - 5_000 - base_wire;
    run.variables.insert("pad".into(), json!("x".repeat(pad)));
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    let wire = projection.encode().unwrap();
    assert!(
        wire.len() < MAX_RUN_BYTES,
        "wire {} must stay under the cap",
        wire.len()
    );
    let digest = projection.global_digest().unwrap();
    let decoded = SecretFreeRun::decode(&wire).unwrap();
    assert_eq!(decoded.global_digest().unwrap(), digest);
    let restored = decoded.restore(&local).unwrap();
    assert_eq!(restored.cfg.datasets.as_ref().unwrap().len(), 2000);
}

/// A run whose whole projection exceeds the wire cap refuses at extraction;
/// digest and restore share the same bound through the canonical precheck.
/// Pins the shared bound as a guard; it holds independently of the fix.
#[test]
fn projection_refuses_over_cap_whole_projection() {
    let mut run = run();
    run.variables
        .insert("pad".into(), json!("x".repeat(MAX_RUN_BYTES)));
    assert!(matches!(
        SecretFreeRun::extract(&run),
        Err(JoinRejection::Limit)
    ));
}

/// A repeated known secret under an EMPTY object key (local pointer "/",
/// RFC 6901) is slotted and restored; every byte including the empty key
/// spelling survives the full extract/encode/decode/capture/restore cycle.
/// Fails without the parse_pointer root/empty-key fix.
#[test]
fn projection_slots_repeated_secret_under_empty_record_key_full_cycle() {
    let records =
        r#"{"messages":[{"role":"user","content":"hi"}],"":"copy empty-key-canary here"}"#;
    let mut run = run_with_records(records);
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("empty-key-canary".into());
    let inventory = SecretValues::new(["empty-key-canary".into()]);
    let (projection, _) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    assert_eq!(projection.secret_slots().len(), 2);
    assert!(
        projection
            .secret_slots()
            .iter()
            .any(|slot| slot.path() == "/cfg/datasets/0/records/")
    );
    let wire = projection.encode().unwrap();
    assert!(!String::from_utf8_lossy(&wire).contains("empty-key-canary"));
    let decoded = SecretFreeRun::decode(&wire).unwrap();
    let captured = decoded
        .capture_endpoint_slots(|restored| {
            restored.cfg.endpoint.as_mut().unwrap().api_key = Some("empty-key-independent".into());
            set_records(restored, records);
            Ok(())
        })
        .unwrap();
    let restored = projection.restore(&captured).unwrap();
    assert_eq!(records_text(&restored), records);
    assert_eq!(
        restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
        Some("empty-key-independent")
    );
}

/// Codec-domain control only (no runtime admission claim): a records member
/// that IS a bare JSON string carrying a credentialed URL keeps the old
/// whole-token slot behavior; container or non-string roots still refuse.
/// Fails without the parse_pointer root/empty-key fix.
#[test]
fn projection_slots_whole_records_string_token() {
    let run = run_with_records(r#""https://root-user-canary:root-pass-canary@one.test/v1""#);
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    assert_eq!(projection.secret_slots().len(), 1);
    assert_eq!(
        projection.secret_slots()[0].path(),
        "/cfg/datasets/0/records"
    );
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("root-pass-canary"));
    let restored = projection.restore(&local).unwrap();
    assert_eq!(
        records_text(&restored),
        r#""https://root-user-canary:root-pass-canary@one.test/v1""#
    );
}

/// A records-free run keeps its canonical digest input byte-for-byte;
/// records presence and dataset position bind into the digest. Pins the digest
/// input as a guard.
#[test]
fn projection_canonical_records_free_identity_and_records_position_binding() {
    fn legacy_digest(projection: &SecretFreeRun) -> [u8; 32] {
        let mut value: Value = serde_json::from_slice(&bounded_json(projection).unwrap()).unwrap();
        fn sort(value: &mut Value) {
            match value {
                Value::Object(map) => {
                    map.sort_keys();
                    for value in map.values_mut() {
                        sort(value);
                    }
                }
                Value::Array(values) => {
                    for value in values {
                        sort(value);
                    }
                }
                _ => {}
            }
        }
        sort(&mut value);
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"aiperf.join.config.v1");
        hasher.update(&bounded_json(&value).unwrap());
        *hasher.finalize().as_bytes()
    }
    let (plain, _) = SecretFreeRun::extract(&run()).unwrap();
    assert_eq!(plain.global_digest().unwrap(), legacy_digest(&plain));
    let (with_records, _) = SecretFreeRun::extract(&run_with_records(r#"[1]"#)).unwrap();
    assert_ne!(
        plain.global_digest().unwrap(),
        with_records.global_digest().unwrap()
    );
    let file_with_records = r#"{"type":"file","format":"weka_trace","sampling":"sequential","options":{},"records":[1]}"#;
    let file_without =
        r#"{"type":"file","format":"weka_trace","sampling":"sequential","options":{}}"#;
    let mut first = run();
    first.cfg.datasets = Some(vec![
        serde_json::from_str(file_with_records).unwrap(),
        serde_json::from_str(file_without).unwrap(),
    ]);
    let mut second = run();
    second.cfg.datasets = Some(vec![
        serde_json::from_str(file_without).unwrap(),
        serde_json::from_str(file_with_records).unwrap(),
    ]);
    let (first, _) = SecretFreeRun::extract(&first).unwrap();
    let (second, _) = SecretFreeRun::extract(&second).unwrap();
    assert_ne!(
        first.global_digest().unwrap(),
        second.global_digest().unwrap()
    );
}

/// Codec risk controls: multiple declared tokens in one records member with
/// differing replacement lengths, escaped and literal UTF-8 text before,
/// between and after the slots, and a multi-digit array index. Only declared
/// string value tokens may change; every other byte survives.
#[test]
fn projection_overlay_splices_multiple_declared_tokens_in_one_records_member() {
    let records = r#"[{"api_key":"sk-1","before":"\uD83D\uDE00"},0,1,2,3,4,5,6,7,8,{"api_key":"second-credential-token-canary-longer","hash_ids":[18446744073709551616],"mid":"héllo\u00D8"}]"#;
    let run = run_with_records(records);
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    // Guard assertions first: these hold independently of the repair.
    assert_eq!(projection.secret_slots().len(), 2);
    let paths: Vec<&str> = projection
        .secret_slots()
        .iter()
        .map(|slot| slot.path())
        .collect();
    assert!(paths.contains(&"/cfg/datasets/0/records/0/api_key"));
    assert!(paths.contains(&"/cfg/datasets/0/records/10/api_key"));
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("sk-1"));
    assert!(!wire.contains("second-credential-token-canary-longer"));
    // Byte assertions: these fail without the repair.
    assert!(wire.contains("18446744073709551616"));
    let restored = projection.restore(&local).unwrap();
    assert_eq!(records_text(&restored), records);
}

/// A benign repeated secret under a JSON-pointer-escaped key is located by its
/// decoded identity and restored; the key spelling and all other bytes
/// survive. Passes before and after the repair (pointer-escaping control).
#[test]
fn projection_overlay_locates_repeated_secret_under_pointer_escaped_keys() {
    let mut run = run_with_records(r#"[{"a/b~c":"copy endpoint-credential-canary here"}]"#);
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("endpoint-credential-canary".into());
    let inventory = SecretValues::new(["endpoint-credential-canary".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    assert_eq!(projection.secret_slots().len(), 2);
    assert!(
        projection
            .secret_slots()
            .iter()
            .any(|slot| slot.path() == "/cfg/datasets/0/records/0/a~1b~0c")
    );
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("endpoint-credential-canary"));
    let restored = projection.restore(&local).unwrap();
    assert_eq!(
        records_text(&restored),
        r#"[{"a/b~c":"copy endpoint-credential-canary here"}]"#
    );
}

// Closure evidence: guard pins for the current fail-closed projection semantics on set-typed
// members. Each pins refusal or correct association, never silent success.

fn trace(
    group: u32,
    template: Option<&str>,
    trajectory: &str,
    trace_id: &str,
) -> crate::config::model::run::PlannedReplayTrace {
    crate::config::model::run::PlannedReplayTrace {
        worker_group_id: group,
        template_trace_id: template.map(str::to_owned),
        trajectory_id: trajectory.to_owned(),
        trace_id: trace_id.to_owned(),
    }
}

/// (b) A placeholder substitution that would change a set's canonical order
/// must refuse at extraction, not silently re-associate: the placeholder
/// sorts before "aaa-plain", so the post-substitution order is non-canonical
/// and the typed re-decode rejects it.
#[test]
fn order_changing_set_substitution_refuses() {
    let mut run = run();
    run.planned_replay_traces = BTreeSet::from([
        trace(0, Some("aaa-plain"), "t0", "g0"),
        trace(0, Some("zzz-order-secret-canary"), "t1", "g1"),
    ]);
    let inventory = SecretValues::new(["order-secret-canary".into()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

/// (c) Distinct credentialed members that collapse to one placeholder must
/// refuse as a duplicate assignment after substitution.
#[test]
fn set_members_collapsing_to_one_placeholder_refuse() {
    let mut run = run();
    run.planned_replay_traces = BTreeSet::from([
        trace(0, Some("collapse-secret-alpha"), "t0", "g0"),
        trace(0, Some("collapse-secret-beta"), "t0", "g0"),
    ]);
    let inventory = SecretValues::new([
        "collapse-secret-alpha".into(),
        "collapse-secret-beta".into(),
    ]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

/// (d) Capture callbacks that mutate either set (input_config_fields or
/// planned_replay_traces) are caught by the re-extraction wire comparison.
#[test]
fn capture_rejects_set_mutations() {
    for mutate in [0u8, 1] {
        let mut run = run();
        run.cfg.endpoint.as_mut().unwrap().api_key = Some("set-mutation-canary".into());
        run.cfg.input_config_fields = Some(BTreeSet::from(["endpoint".to_owned()]));
        run.planned_replay_traces = BTreeSet::from([trace(0, None, "t0", "g0")]);
        let (projection, _) = SecretFreeRun::extract(&run).unwrap();
        assert!(
            matches!(
                projection.capture_endpoint_slots(|restored| {
                    restored.cfg.endpoint.as_mut().unwrap().api_key =
                        Some("set-mutation-independent".into());
                    if mutate == 0 {
                        restored
                            .cfg
                            .input_config_fields
                            .as_mut()
                            .unwrap()
                            .insert("runtime".to_owned());
                    } else {
                        restored
                            .planned_replay_traces
                            .insert(trace(1, None, "t1", "g1"));
                    }
                    Ok(())
                }),
                Err(JoinRejection::SecretSlots)
            ),
            "mutation case {mutate} must reject"
        );
    }
}

/// (e) Restoration with an independently delivered credential succeeds and
/// changes only the declared slot value: a fully populated fixture is compared
/// against an expected copy carrying ONLY the new key, so corruption of any
/// other public field fails here.
#[test]
fn restore_accepts_independent_credential_and_changes_only_the_slot() {
    let mut run = run();
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("authored-credential".into());
    run.label = "preserve-me".into();
    run.random_seed = Some(7);
    run.trial = 3;
    run.variables.insert("k".into(), json!("v"));
    run.cfg
        .endpoint
        .as_mut()
        .unwrap()
        .headers
        .insert("X-Public".into(), "p".into());
    run.planned_replay_traces = BTreeSet::from([trace(0, None, "t0", "g0")]);
    let (projection, _) = SecretFreeRun::extract(&run).unwrap();
    let local = LocalSecretSlots(BTreeMap::from([(
        "/cfg/endpoint/api_key".into(),
        "independent-credential".into(),
    )]));
    let restored = projection.restore(&local).unwrap();
    let mut expected = run;
    expected.cfg.endpoint.as_mut().unwrap().api_key = Some("independent-credential".into());
    assert_eq!(
        serde_json::to_value(&restored).unwrap(),
        serde_json::to_value(&expected).unwrap(),
        "restore must change only the declared slot value"
    );
    assert_eq!(
        restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
        Some("independent-credential")
    );
}

/// (f) The records member is public input: mutating it in a capture callback
/// rejects like any other public drift.
#[test]
fn capture_rejects_records_member_drift() {
    let mut run = run();
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("drift-canary".into());
    run.cfg.datasets = Some(vec![
        serde_json::from_str(
            r#"{"type":"file","format":"weka_trace","sampling":"sequential","options":{},"records":[1]}"#,
        )
        .unwrap(),
    ]);
    let (projection, _) = SecretFreeRun::extract(&run).unwrap();
    assert!(matches!(
        projection.capture_endpoint_slots(|restored| {
            restored.cfg.endpoint.as_mut().unwrap().api_key = Some("drift-independent".into());
            let crate::config::model::dataset::Dataset::File(file) =
                &mut restored.cfg.datasets.as_mut().unwrap()[0]
            else {
                panic!("file dataset")
            };
            file.records = Some(serde_json::from_str(r#"[2]"#).unwrap());
            Ok(())
        }),
        Err(JoinRejection::SecretSlots)
    ));
}

/// Inventory-bearing provenance is not a secret-restoration channel:
/// distinct dynamic members are rejected before set ordering or dedup can
/// change their public association.
#[test]
fn input_config_fields_distinct_secrets_refuse() {
    let mut run = run();
    run.cfg.input_config_fields = Some(BTreeSet::from([
        "field-collapse-secret-alpha".to_owned(),
        "field-collapse-secret-beta".to_owned(),
    ]));
    let inventory = SecretValues::new([
        "field-collapse-secret-alpha".into(),
        "field-collapse-secret-beta".into(),
    ]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

/// Two distinct credentialed template IDs both become the placeholder, so
/// ordering falls to the trajectory key: alpha/beta templates with INVERTED
/// trajectories make the serialized order non-canonical and must refuse.
#[test]
fn two_credentials_with_inverted_secondary_order_refuse() {
    let mut run = run();
    run.planned_replay_traces = BTreeSet::from([
        trace(0, Some("alpha-order-secret"), "z-traj", "g0"),
        trace(0, Some("beta-order-secret"), "a-traj", "g1"),
    ]);
    let inventory = SecretValues::new(["alpha-order-secret".into(), "beta-order-secret".into()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

/// Control: the same two credentialed members with ALREADY-canonical
/// secondary order extract and restore with exact member association —
/// proving the refusal is order-specific, not a blanket rejection.
#[test]
fn two_credentials_with_stable_secondary_order_restore_exactly() {
    let mut run = run();
    run.planned_replay_traces = BTreeSet::from([
        trace(0, Some("alpha-order-secret"), "a-traj", "g0"),
        trace(0, Some("beta-order-secret"), "z-traj", "g1"),
    ]);
    let inventory = SecretValues::new(["alpha-order-secret".into(), "beta-order-secret".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    assert_eq!(projection.secret_slots().len(), 2);
    let restored = projection.restore(&local).unwrap();
    let by_trajectory: BTreeMap<_, _> = restored
        .planned_replay_traces
        .iter()
        .map(|t| (t.trajectory_id.clone(), t.template_trace_id.clone()))
        .collect();
    assert_eq!(
        by_trajectory["a-traj"].as_deref(),
        Some("alpha-order-secret")
    );
    assert_eq!(
        by_trajectory["z-traj"].as_deref(),
        Some("beta-order-secret")
    );
}

/// A single inventory-bearing dynamic provenance member is rejected;
/// provenance never reaches placeholder substitution or rank reasoning.
#[test]
fn input_config_fields_single_secret_refuses() {
    let mut run = run();
    run.cfg.input_config_fields = Some(BTreeSet::from([
        "aaa-plain".to_owned(),
        "zzz-rank-secret-canary".to_owned(),
    ]));
    let inventory = SecretValues::new(["zzz-rank-secret-canary".into()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

/// Static metric provenance remains public even when a short inventory value
/// is a substring of its registered identifier, including nested metadata.
#[test]
fn fixed_schema_provenance_substring_restores_without_slots() {
    let mut run = run();
    let fields = BTreeSet::from([
        "export.console_txt.metrics.network_adjusted_clamped_records".to_owned(),
        "export.console_txt.metrics.network_adjusted_clamped_records.header".to_owned(),
    ]);
    run.cfg.input_config_fields = Some(fields.clone());
    let inventory = SecretValues::new(["two".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    assert!(projection.secret_slots().is_empty());
    let restored = projection.restore(&local).unwrap();
    assert_eq!(restored.cfg.input_config_fields, Some(fields));
}

#[test]
fn fixed_provenance_overlap_suffix_and_exact_secrets_refuse() {
    let prefix = "export.console_txt.metrics.network_adjusted_clamped_records";
    let nested = format!("{prefix}.q9F2mL8r4xN7");
    let repeated = format!("{prefix}.{prefix}");
    for (authored, secret) in [
        (nested.as_str(), "records.q9F2mL8r4xN7"),
        (nested.as_str(), "q9F2mL8r4xN7"),
        (prefix, prefix),
        (repeated.as_str(), "two"),
    ] {
        let mut run = run();
        run.cfg.input_config_fields = Some(BTreeSet::from([authored.to_owned()]));
        let inventory = SecretValues::new([secret.into()]);
        assert!(matches!(
            SecretFreeRun::extract_with_inventory(&run, &inventory),
            Err(JoinRejection::UnsupportedSecret)
        ));
    }
}

#[test]
fn embedded_secret_in_dynamic_provenance_fails_closed() {
    let mut run = run();
    run.cfg.input_config_fields = Some(BTreeSet::from(["tenant_q9F2mL8r4xN7_suffix".to_owned()]));
    let inventory = SecretValues::new(["q9F2mL8r4xN7".into()]);
    assert!(matches!(
        SecretFreeRun::extract_with_inventory(&run, &inventory),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn dynamic_provenance_debug_output_contains_only_the_field_path() {
    let mut run = run();
    run.cfg.input_config_fields = Some(BTreeSet::from(["tenant_q9F2mL8r4xN7_suffix".to_owned()]));
    let inventory = SecretValues::new(["q9F2mL8r4xN7".into()]);
    let (_, logs) =
        aiperf_test_support::tracing_capture::capture_logs_at_level(tracing::Level::DEBUG, || {
            assert!(matches!(
                SecretFreeRun::extract_with_inventory(&run, &inventory),
                Err(JoinRejection::UnsupportedSecret)
            ));
        });
    assert!(logs.contains("/cfg/input_config_fields/0"));
    assert!(!logs.contains("q9F2mL8r4xN7"));
    assert!(!logs.contains("tenant_"));
    assert!(!logs.contains("provenance_hash"));
}

#[test]
fn credentialed_url_in_provenance_fails_closed() {
    let mut run = run();
    run.cfg.input_config_fields = Some(BTreeSet::from([
        "http://ops:canary-pass@node/metrics".to_owned()
    ]));
    assert!(matches!(
        SecretFreeRun::extract(&run),
        Err(JoinRejection::SecretSlots)
    ));
}

#[test]
fn unresolved_markers_in_provenance_still_fail_closed() {
    for marker in [PLACEHOLDER, REDACTED_VALUE, ENV_REDACTED_VALUE] {
        let mut run = run();
        run.cfg.input_config_fields = Some(BTreeSet::from([marker.to_owned()]));
        assert!(matches!(
            SecretFreeRun::extract(&run),
            Err(JoinRejection::SecretSlots)
        ));
    }
}
