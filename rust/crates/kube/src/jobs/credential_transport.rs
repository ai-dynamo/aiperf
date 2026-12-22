// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Credential transport validation for Kubernetes jobs.

use aiperf_core::config::validate::{endpoint_control_paths_unresolved, is_unresolved_credential};
use aiperf_core::hf_credentials::{KUBERNETES_LITERAL_PATH_ENV_NAMES, is_static_kubernetes_path};
use aiperf_core::model::exchange::redact::{
    CREDENTIAL_TRANSPORT_ENV_NAMES, DATASET_SECRET_ENV_NAMES,
};
use anyhow::{Result, bail};
use serde_json::Value;
use std::collections::BTreeSet;

/// Dataset-only credential and identity/path environment names confined to the controller role.
/// AWS signing variables also serve endpoint authentication and therefore are not
/// classified as dataset-only transports.
pub const DATASET_CREDENTIAL_ENV_NAMES: &[&str] = &["HF_TOKEN_PATH"];

/// Extract every env array reachable from podTemplate, extraPodSpec, and init containers.
fn env_arrays(pod_template: &Value) -> Vec<(bool, bool, &[Value])> {
    let mut arrays = Vec::new();
    if let Some(env) = pod_template.get("env").and_then(Value::as_array) {
        arrays.push((true, false, env.as_slice()));
    }
    if let Some(env) = pod_template
        .get("extraPodSpec")
        .and_then(|extra| extra.get("env"))
        .and_then(Value::as_array)
    {
        arrays.push((false, false, env.as_slice()));
    }
    for container in pod_template
        .get("initContainers")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .chain(
            pod_template
                .get("extraPodSpec")
                .and_then(|extra| extra.get("initContainers"))
                .and_then(Value::as_array)
                .into_iter()
                .flatten(),
        )
    {
        if let Some(env) = container.get("env").and_then(Value::as_array) {
            arrays.push((false, true, env.as_slice()));
        }
    }
    arrays
}

/// Extract names of secret-backed environment variables from a pod template.
pub fn secret_backed_environment(pod_template: Option<&Value>) -> Result<BTreeSet<&str>> {
    let mut names = BTreeSet::new();
    for (is_direct, is_init, env) in pod_template.into_iter().flat_map(env_arrays) {
        for entry in env {
            let Some(name) = entry.get("name").and_then(Value::as_str) else {
                continue;
            };
            if !is_init && KUBERNETES_LITERAL_PATH_ENV_NAMES.contains(&name) {
                if entry.get("valueFrom").is_some() {
                    bail!("credential path env {name} must use a literal value, not valueFrom");
                }
                if let Some(value) = entry.get("value") {
                    let Some(value) = value.as_str() else {
                        bail!("credential path env {name} literal value must be a string");
                    };
                    if !is_static_kubernetes_path(value) {
                        bail!(
                            "credential path env {name} must be empty or a safe absolute literal without $, ~, or parent traversal"
                        );
                    }
                }
                continue;
            }
            if !CREDENTIAL_TRANSPORT_ENV_NAMES.contains(&name)
                && !DATASET_SECRET_ENV_NAMES.contains(&name)
            {
                continue;
            }
            if entry.get("value").is_some() {
                bail!(
                    "credential transport env {name} must use valueFrom.secretKeyRef, not a literal value"
                );
            }
            let Some(value_from) = entry.get("valueFrom").and_then(Value::as_object) else {
                bail!("credential transport env {name} requires valueFrom.secretKeyRef");
            };
            if value_from.len() != 1 || !value_from.contains_key("secretKeyRef") {
                bail!(
                    "credential transport env {name} valueFrom must contain exactly secretKeyRef"
                );
            }
            let reference = value_from
                .get("secretKeyRef")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "credential transport env {name} valueFrom must contain secretKeyRef"
                    )
                })?;
            if reference
                .keys()
                .any(|key| !["name", "key", "optional"].contains(&key.as_str()))
            {
                bail!("credential transport env {name} secretKeyRef contains unsupported fields");
            }
            for field in ["name", "key"] {
                if !reference
                    .get(field)
                    .and_then(Value::as_str)
                    .is_some_and(|value| !value.is_empty())
                {
                    bail!("credential transport env {name} secretKeyRef requires nonempty {field}");
                }
            }
            if !matches!(reference.get("optional"), None | Some(Value::Bool(false))) {
                bail!("credential transport env {name} secretKeyRef optional must be false");
            }
            if is_direct && !names.insert(name) {
                bail!("duplicate credential transport env {name}");
            }
        }
    }
    Ok(names)
}

/// Extract independently injected header paths from a run and pod template.
pub fn independently_injected_header_paths(
    run: &aiperf_core::config::model::BenchmarkRun,
    pod_template: Option<&Value>,
) -> Result<BTreeSet<String>> {
    let names = secret_backed_environment(pod_template)?;
    if !names.contains("AIPERF_INJECTED_HEADERS") && !names.contains("AIPERF_INJECTED_SECRET_SLOTS")
    {
        return Ok(BTreeSet::new());
    }
    let value = serde_json::to_value(run)?;
    let escape = |value: &str| value.replace('~', "~0").replace('/', "~1");
    let mut paths = BTreeSet::new();
    let mut collect = |endpoint: &Value, base: &str| {
        if let Some(headers) = endpoint.get("headers").and_then(Value::as_object) {
            for (name, value) in headers {
                if value.as_str() == Some(aiperf_core::model::exchange::redact::REDACTED_VALUE) {
                    paths.insert(format!("{base}/headers/{}", escape(name)));
                }
            }
        }
    };
    if let Some(endpoint) = value.pointer("/cfg/endpoint") {
        collect(endpoint, "/cfg/endpoint");
    }
    if let Some(profiles) = value
        .pointer("/cfg/endpoint_profiles")
        .and_then(Value::as_object)
    {
        for (name, endpoint) in profiles {
            collect(
                endpoint,
                &format!("/cfg/endpoint_profiles/{}", escape(name)),
            );
        }
    }
    Ok(paths)
}

/// Whether a run's file dataset path is still a transport/redaction marker.
///
/// A presigned dataset URL keeps its bearer credential in the query string,
/// so the encoded CR carries it redacted exactly like an endpoint URL. The
/// marker check (not a raw-credential check) keeps the direct path working:
/// there the run is authored raw and its value rides the private bootstrap
/// slots, so only a placeholder that needs out-of-band rehydration requires
/// the Secret-backed env var.
fn unresolved_dataset_path(run: &aiperf_core::config::model::BenchmarkRun) -> bool {
    run.cfg
        .datasets
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|dataset| {
            matches!(
                dataset,
                aiperf_core::config::model::dataset::Dataset::File(file)
                    if file.path.as_deref().is_some_and(is_unresolved_credential)
            )
        })
}

/// Validate Kubernetes credential transport for a run.
pub fn validate_kubernetes_credential_transport(
    run: &aiperf_core::config::model::BenchmarkRun,
    pod_template: Option<&Value>,
) -> Result<()> {
    let names = secret_backed_environment(pod_template)?;
    let exact = names.contains("AIPERF_INJECTED_SECRET_SLOTS");
    if unresolved_dataset_path(run) {
        anyhow::ensure!(
            exact || names.contains("AIPERF_INJECTED_DATASET_URLS"),
            "unresolved dataset URLs require Secret-backed AIPERF_INJECTED_DATASET_URLS \
             (store the full dataset URL(s) in a Secret; in a manifest, set \
             spec.podTemplate.env with name AIPERF_INJECTED_DATASET_URLS and \
             valueFrom.secretKeyRef; on submit/generate leaves, use \
             --env-from-secrets AIPERF_INJECTED_DATASET_URLS=<secret>/<key>)"
        );
    }
    let value = serde_json::to_value(&run.cfg)?;
    let escape = |value: &str| value.replace('~', "~0").replace('/', "~1");
    let endpoints = value
        .get("endpoint")
        .into_iter()
        .map(|endpoint| (false, "/cfg/endpoint".to_owned(), endpoint))
        .chain(
            value
                .get("endpoint_profiles")
                .and_then(Value::as_object)
                .into_iter()
                .flat_map(|profiles| profiles.iter())
                .map(|(name, endpoint)| {
                    (
                        true,
                        format!("/cfg/endpoint_profiles/{}", escape(name)),
                        endpoint,
                    )
                }),
        );
    for (named, base, endpoint) in endpoints {
        let has_placeholder = |field: &str| match field {
            "api_key" => endpoint
                .get("api_key")
                .and_then(Value::as_str)
                .is_some_and(is_unresolved_credential),
            "headers" => endpoint
                .get("headers")
                .and_then(Value::as_object)
                .into_iter()
                .flat_map(|headers| headers.values())
                .filter_map(Value::as_str)
                .any(is_unresolved_credential),
            "urls" => endpoint
                .get("urls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .any(is_unresolved_credential),
            "proxy" => endpoint
                .get("proxy")
                .and_then(Value::as_str)
                .is_some_and(is_unresolved_credential),
            "template" => {
                endpoint
                    .get("template")
                    .and_then(Value::as_str)
                    .is_some_and(is_unresolved_credential)
                    || endpoint
                        .get("extra")
                        .and_then(Value::as_object)
                        .and_then(|extra| extra.get("payload_template"))
                        .and_then(Value::as_str)
                        .is_some_and(is_unresolved_credential)
            }
            "control_paths" => endpoint_control_paths_unresolved(endpoint),
            _ => false,
        };
        if named
            && ["api_key", "headers", "urls", "template", "control_paths"]
                .into_iter()
                .any(has_placeholder)
        {
            let field = ["api_key", "headers", "urls", "template", "control_paths"]
                .into_iter()
                .find(|field| has_placeholder(field))
                .unwrap_or("api_key");
            let field = if field == "template"
                && endpoint
                    .get("template")
                    .and_then(Value::as_str)
                    .is_none_or(|value| !is_unresolved_credential(value))
            {
                "extra/payload_template"
            } else {
                field
            };
            anyhow::ensure!(
                exact,
                "named endpoint profile API keys, sensitive headers, endpoint URLs, request templates, and control paths require Secret-backed AIPERF_INJECTED_SECRET_SLOTS: a private JSON object mapping exact JSON-pointer paths (for example /cfg/endpoint_profiles/<name>/api_key) to values; shared API key, header, or endpoint URL injection cannot be bound safely to one profile; offending path: {base}/{field}"
            );
        }
        if endpoint
            .get("api_key")
            .and_then(Value::as_str)
            .is_some_and(is_unresolved_credential)
        {
            anyhow::ensure!(
                exact
                    || names.contains("AIPERF_INJECTED_API_KEY")
                    || names.contains("OPENAI_API_KEY"),
                "unresolved endpoint API key requires Secret-backed AIPERF_INJECTED_API_KEY (or OPENAI_API_KEY)"
            );
        }
        if endpoint
            .get("headers")
            .and_then(Value::as_object)
            .into_iter()
            .flat_map(|headers| headers.values())
            .filter_map(Value::as_str)
            .any(is_unresolved_credential)
        {
            anyhow::ensure!(
                exact || names.contains("AIPERF_INJECTED_HEADERS"),
                "unresolved endpoint headers require Secret-backed AIPERF_INJECTED_HEADERS"
            );
        }
        if endpoint
            .get("urls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .any(is_unresolved_credential)
        {
            anyhow::ensure!(
                exact || names.contains("AIPERF_INJECTED_ENDPOINT_URLS"),
                "unresolved endpoint URLs require Secret-backed AIPERF_INJECTED_ENDPOINT_URLS"
            );
        }
        if endpoint
            .get("proxy")
            .and_then(Value::as_str)
            .is_some_and(is_unresolved_credential)
        {
            anyhow::ensure!(
                exact || names.contains("AIPERF_INJECTED_PROXY_URL"),
                "unresolved endpoint proxy URL requires Secret-backed AIPERF_INJECTED_PROXY_URL"
            );
        }
        if endpoint
            .get("template")
            .and_then(Value::as_str)
            .is_some_and(is_unresolved_credential)
            || endpoint
                .get("extra")
                .and_then(Value::as_object)
                .and_then(|extra| extra.get("payload_template"))
                .and_then(Value::as_str)
                .is_some_and(is_unresolved_credential)
        {
            anyhow::ensure!(
                exact,
                "credential-bearing request templates require Secret-backed AIPERF_INJECTED_SECRET_SLOTS with the exact /cfg/endpoint/template, /cfg/endpoint/extra/payload_template, or named-profile equivalent path"
            );
        }
        if has_placeholder("control_paths") {
            anyhow::ensure!(
                exact,
                "credential-bearing endpoint control paths require Secret-backed AIPERF_INJECTED_SECRET_SLOTS with exact /cfg/endpoint/path, readiness/reset/profiler path, or named-profile equivalent slots"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_with_dataset(path: &str) -> aiperf_core::config::model::BenchmarkRun {
        aiperf_core::config::model::BenchmarkRun {
            benchmark_id: "dataset-transport".to_owned(),
            artifact_dir: "/tmp/artifacts".into(),
            cfg: aiperf_core::config::model::BenchmarkConfig {
                datasets: Some(vec![
                    serde_json::from_value(serde_json::json!({
                        "type": "file",
                        "sampling": "sequential",
                        "options": {},
                        "path": path,
                    }))
                    .expect("file dataset fixture"),
                ]),
                ..Default::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: None,
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        }
    }

    fn run_with_proxy(proxy: &str) -> aiperf_core::config::model::BenchmarkRun {
        let mut run = run_with_dataset("/tmp/local.jsonl");
        let mut endpoint = aiperf_core::config::model::endpoint::Endpoint::materialized(
            "chat",
            vec!["http://llm.test:8000".to_owned()],
        );
        endpoint.proxy = Some(proxy.to_owned());
        run.cfg.endpoint = Some(endpoint);
        run
    }

    fn run_with_named_proxy(proxy: &str) -> aiperf_core::config::model::BenchmarkRun {
        let mut run = run_with_dataset("/tmp/local.jsonl");
        run.cfg
            .endpoint_profiles
            .insert("named".to_owned(), serde_json::json!({"proxy": proxy}));
        run
    }

    fn secret_env(name: &str) -> Value {
        serde_json::json!({
            "env": [{
                "name": name,
                "valueFrom": {"secretKeyRef": {"name": "dataset-urls", "key": "urls"}},
            }],
        })
    }

    const REDACTED_DATASET: &str =
        "https://bucket.test/data.jsonl?X-Amz-Signature=<redacted>&X-Amz-Credential=<redacted>";

    #[test]
    fn a_redacted_dataset_path_requires_the_secret_transport() {
        let run = run_with_dataset(REDACTED_DATASET);
        let error = validate_kubernetes_credential_transport(&run, None)
            .expect_err("a redacted dataset path with no transport refuses");
        let message = format!("{error:#}");
        assert!(
            message.contains("AIPERF_INJECTED_DATASET_URLS"),
            "{message}"
        );
        assert!(message.contains("spec.podTemplate.env"), "{message}");
        assert!(message.contains("valueFrom.secretKeyRef"), "{message}");
        validate_kubernetes_credential_transport(
            &run,
            Some(&secret_env("AIPERF_INJECTED_DATASET_URLS")),
        )
        .expect("a Secret-backed dataset URL transport admits the run");
    }

    #[test]
    fn a_benign_or_raw_dataset_path_needs_no_transport() {
        // A local path is not a credential.
        validate_kubernetes_credential_transport(&run_with_dataset("/tmp/local.jsonl"), None)
            .expect("a local path needs no transport");
        // A raw presigned path is authored by the direct path, whose value
        // rides the private bootstrap slots; only a redacted marker needs the
        // Secret-backed env var.
        validate_kubernetes_credential_transport(
            &run_with_dataset(
                "https://bucket.test/data.jsonl?X-Amz-Signature=sig-secret&X-Amz-Credential=AKIA",
            ),
            None,
        )
        .expect("a raw presigned path is not a marker");
    }

    #[test]
    fn a_redacted_template_requires_exact_secret_slots() {
        let mut run = run_with_dataset("/tmp/local.jsonl");
        run.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({"template": "<redacted>"}),
        );
        let error = validate_kubernetes_credential_transport(&run, None)
            .expect_err("a redacted template with no transport refuses");
        assert!(format!("{error:#}").contains("AIPERF_INJECTED_SECRET_SLOTS"));
        assert!(
            format!("{error:#}").contains("offending path: /cfg/endpoint_profiles/named/template")
        );
        validate_kubernetes_credential_transport(
            &run,
            Some(&secret_env("AIPERF_INJECTED_API_KEY")),
        )
        .expect_err("shared endpoint credentials cannot restore a template");
        validate_kubernetes_credential_transport(
            &run,
            Some(&secret_env("AIPERF_INJECTED_SECRET_SLOTS")),
        )
        .expect("exact per-path slots admit the template");
        run.cfg.endpoint_profiles["named"]["template"] =
            serde_json::Value::String("nv-embedqa".to_owned());
        validate_kubernetes_credential_transport(&run, None)
            .expect("a benign named template needs no credential transport");

        let mut default_extra = run_with_proxy("http://proxy.test:3128");
        default_extra
            .cfg
            .endpoint
            .as_mut()
            .expect("default endpoint")
            .extra
            .insert("payload_template".to_owned(), "<redacted>".into());
        validate_kubernetes_credential_transport(&default_extra, None)
            .expect_err("default extra payload_template without exact slots refuses");
        validate_kubernetes_credential_transport(
            &default_extra,
            Some(&secret_env("AIPERF_INJECTED_SECRET_SLOTS")),
        )
        .expect("default extra payload_template admits exact slots");

        let mut named_extra = run_with_dataset("/tmp/local.jsonl");
        named_extra.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({"extra": {"payload_template": "<redacted>"}}),
        );
        let error = validate_kubernetes_credential_transport(&named_extra, None)
            .expect_err("named extra payload_template without exact slots refuses");
        assert!(
            format!("{error:#}")
                .contains("offending path: /cfg/endpoint_profiles/named/extra/payload_template")
        );
        validate_kubernetes_credential_transport(
            &named_extra,
            Some(&secret_env("AIPERF_INJECTED_SECRET_SLOTS")),
        )
        .expect("named extra payload_template admits exact slots");
    }

    #[test]
    fn redacted_control_paths_require_exact_secret_slots() {
        let mut named = run_with_dataset("/tmp/local.jsonl");
        named.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({"path": "/v1/<redacted>"}),
        );
        let error = validate_kubernetes_credential_transport(&named, None)
            .expect_err("a redacted named control path with no transport refuses");
        assert!(format!("{error:#}").contains("AIPERF_INJECTED_SECRET_SLOTS"));
        validate_kubernetes_credential_transport(
            &named,
            Some(&secret_env("AIPERF_INJECTED_API_KEY")),
        )
        .expect_err("shared endpoint credentials cannot restore a named control path");
        validate_kubernetes_credential_transport(
            &named,
            Some(&secret_env("AIPERF_INJECTED_SECRET_SLOTS")),
        )
        .expect("exact per-path slots admit the named control path");

        let mut default = run_with_dataset("/tmp/local.jsonl");
        default.cfg.endpoint = Some(
            aiperf_core::config::model::endpoint::Endpoint::materialized(
                "chat",
                vec!["http://llm.test:8000".to_owned()],
            ),
        );
        default.cfg.endpoint.as_mut().unwrap().path = Some("/v1/<redacted>".to_owned());
        validate_kubernetes_credential_transport(&default, None)
            .expect_err("a redacted default control path with no transport refuses");
        validate_kubernetes_credential_transport(
            &default,
            Some(&secret_env("AIPERF_INJECTED_SECRET_SLOTS")),
        )
        .expect("exact per-path slots admit the default control path");
        default.cfg.endpoint.as_mut().unwrap().path = Some("/v1/chat/completions".to_owned());
        validate_kubernetes_credential_transport(&default, None)
            .expect("a benign control path needs no credential transport");
    }

    #[test]
    fn a_redacted_proxy_url_requires_the_secret_transport() {
        let default_run = run_with_proxy("http://<redacted>@proxy.test:3128");
        let error = validate_kubernetes_credential_transport(&default_run, None)
            .expect_err("a redacted proxy URL with no transport refuses");
        let message = format!("{error:#}");
        assert!(message.contains("AIPERF_INJECTED_PROXY_URL"), "{message}");
        validate_kubernetes_credential_transport(
            &default_run,
            Some(&secret_env("AIPERF_INJECTED_PROXY_URL")),
        )
        .expect("a Secret-backed proxy URL transport admits the default run");

        let named_run = run_with_named_proxy("http://<redacted>@proxy.test:3128");
        let error = validate_kubernetes_credential_transport(&named_run, None)
            .expect_err("a named redacted proxy URL with no transport refuses");
        let message = format!("{error:#}");
        assert!(message.contains("AIPERF_INJECTED_PROXY_URL"), "{message}");
        validate_kubernetes_credential_transport(
            &named_run,
            Some(&secret_env("AIPERF_INJECTED_PROXY_URL")),
        )
        .expect("public-topology-pinned shared proxy injection admits the named run");
        validate_kubernetes_credential_transport(
            &named_run,
            Some(&secret_env("AIPERF_INJECTED_SECRET_SLOTS")),
        )
        .expect("exact per-path slots also admit the named run");
        validate_kubernetes_credential_transport(
            &run_with_proxy("http://user:literal-secret@proxy.test:3128"),
            None,
        )
        .expect("a raw direct-path proxy URL is not a marker");
    }

    #[test]
    fn credential_transport_rejects_literal_and_malformed_secret_shapes() {
        for name in CREDENTIAL_TRANSPORT_ENV_NAMES {
            let literal = serde_json::json!({"env": [{"name": name, "value": "secret"}]});
            assert!(
                secret_backed_environment(Some(&literal)).is_err(),
                "literal {name}"
            );
            let mixed = serde_json::json!({"env": [{
                "name": name,
                "value": "secret",
                "valueFrom": {"secretKeyRef": {"name": "n", "key": "k"}},
            }]});
            assert!(
                secret_backed_environment(Some(&mixed)).is_err(),
                "mixed {name}"
            );
            let extra = serde_json::json!({"env": [{
                "name": name,
                "valueFrom": {"secretKeyRef": {"name": "n", "key": "k", "extra": true}},
            }]});
            assert!(
                secret_backed_environment(Some(&extra)).is_err(),
                "extra {name}"
            );
            let optional = serde_json::json!({"env": [{
                "name": name,
                "valueFrom": {"secretKeyRef": {"name": "n", "key": "k", "optional": true}},
            }]});
            assert!(
                secret_backed_environment(Some(&optional)).is_err(),
                "optional {name}"
            );
            let empty_name = serde_json::json!({"env": [{
                "name": name,
                "valueFrom": {"secretKeyRef": {"name": "", "key": "k"}},
            }]});
            assert!(
                secret_backed_environment(Some(&empty_name)).is_err(),
                "empty name {name}"
            );
            let empty_key = serde_json::json!({"env": [{
                "name": name,
                "valueFrom": {"secretKeyRef": {"name": "n", "key": ""}},
            }]});
            assert!(
                secret_backed_environment(Some(&empty_key)).is_err(),
                "empty key {name}"
            );
            let config_map = serde_json::json!({"env": [{
                "name": name,
                "valueFrom": {"configMap": {}},
            }]});
            assert!(
                secret_backed_environment(Some(&config_map)).is_err(),
                "configMap {name}"
            );
            let no_selector = serde_json::json!({"env": [{"name": name}]});
            assert!(
                secret_backed_environment(Some(&no_selector)).is_err(),
                "no selector {name}"
            );
            let duplicates = serde_json::json!({"env": [
                {"name": name, "valueFrom": {"secretKeyRef": {"name": "n", "key": "k"}}},
                {"name": name, "valueFrom": {"secretKeyRef": {"name": "n", "key": "k"}}},
            ]});
            assert!(
                secret_backed_environment(Some(&duplicates)).is_err(),
                "duplicates {name}"
            );
            let valid = serde_json::json!({"env": [{
                "name": name,
                "valueFrom": {"secretKeyRef": {"name": "n", "key": "k", "optional": false}},
            }]});
            let names = secret_backed_environment(Some(&valid)).expect("valid secret selector");
            assert!(names.contains(name), "valid optional:false control {name}");
        }
    }

    #[test]
    fn nested_dataset_secret_literals_are_rejected_at_admission() {
        for template in [
            serde_json::json!({"extraPodSpec": {"env": [{"name": "HF_TOKEN", "value": "literal-secret"}]}}),
            serde_json::json!({"initContainers": [{"name": "init", "env": [{"name": "AIPERF_INJECTED_DATASET_URLS", "value": "literal-secret"}]}]}),
            serde_json::json!({"extraPodSpec": {"initContainers": [{"name": "extra-init", "env": [{"name": "AWS_SECRET_ACCESS_KEY", "value": "literal-secret"}]}]}}),
        ] {
            assert!(
                secret_backed_environment(Some(&template)).is_err(),
                "nested literal must fail admission: {template}"
            );
        }
    }

    #[test]
    fn nested_secret_refs_do_not_authorize_controller_transport() {
        for template in [
            serde_json::json!({"extraPodSpec": {"env": [{"name": "AIPERF_INJECTED_API_KEY", "valueFrom": {"secretKeyRef": {"name": "n", "key": "k", "optional": false}}}]}}),
            serde_json::json!({
                "initContainers": [{
                    "name": "init",
                    "env": [{
                        "name": "AIPERF_INJECTED_SECRET_SLOTS",
                        "valueFrom": {"secretKeyRef": {"name": "n", "key": "k", "optional": false}}
                    }]
                }]
            }),
        ] {
            let names = secret_backed_environment(Some(&template))
                .expect("nested Secret reference is valid");
            assert!(
                names.is_empty(),
                "nested env authorized controller transport: {template}"
            );
            let run = run_with_proxy("http://<redacted>@proxy.test:3128");
            let error = validate_kubernetes_credential_transport(&run, Some(&template))
                .expect_err("nested-only transport must not admit a redacted endpoint");
            assert!(format!("{error:#}").contains("AIPERF_INJECTED_PROXY_URL"));
        }
    }

    #[test]
    fn dataset_identity_paths_may_be_literal_but_secret_values_require_refs() {
        let paths = serde_json::json!({"env": [
            {"name": "HF_TOKEN_PATH", "value": "/mnt/hf/token"},
            {"name": "AWS_ROLE_ARN", "value": "arn:aws:iam::123456789012:role/reader"},
            {"name": "AWS_ROLE_SESSION_NAME", "value": "bench"},
            {"name": "AWS_WEB_IDENTITY_TOKEN_FILE", "value": "/mnt/irsa/token"},
            {"name": "AWS_PROFILE", "value": "reader"},
            {"name": "AWS_DEFAULT_PROFILE", "value": "reader"},
            {"name": "AWS_SHARED_CREDENTIALS_FILE", "value": "/mnt/aws/credentials"},
            {"name": "AWS_CONFIG_FILE", "value": "/mnt/aws/config"},
        ]});
        let names = secret_backed_environment(Some(&paths))
            .expect("literal identity and mounted path settings are accepted");
        assert!(names.is_empty());
        for name in KUBERNETES_LITERAL_PATH_ENV_NAMES {
            let nonliteral = serde_json::json!({"env": [{
                "name": name,
                "valueFrom": {"configMapKeyRef": {"name": "paths", "key": "token"}},
            }]});
            assert!(
                secret_backed_environment(Some(&nonliteral)).is_err(),
                "nonliteral path {name}"
            );
            for value in [
                "$(DATA)/token",
                "secrets/token",
                "~/token",
                "$DATA/token",
                "../token",
                "/data/../token",
            ] {
                let unresolved = serde_json::json!({"env": [{
                    "name": name,
                    "value": value,
                }]});
                assert!(
                    secret_backed_environment(Some(&unresolved)).is_err(),
                    "unresolved path {name}={value}"
                );
            }
        }
        let nested = serde_json::json!({"extraPodSpec": {"env": [{
            "name": "HF_HOME",
            "valueFrom": {"configMapKeyRef": {"name": "paths", "key": "home"}},
        }]}});
        assert!(secret_backed_environment(Some(&nested)).is_err());
        let init_only = serde_json::json!({"initContainers": [{
            "name": "init",
            "env": [{"name": "HOME", "value": "$(X)"}],
        }]});
        assert!(
            secret_backed_environment(Some(&init_only))
                .expect("init-only dependent HOME does not select dataset credentials")
                .is_empty()
        );
        for name in DATASET_SECRET_ENV_NAMES {
            let literal = serde_json::json!({"env": [{"name": name, "value": "actual-secret"}]});
            assert!(
                secret_backed_environment(Some(&literal)).is_err(),
                "literal {name}"
            );
            let valid = serde_json::json!({"env": [{
                "name": name,
                "valueFrom": {"secretKeyRef": {"name": "n", "key": "k", "optional": false}},
            }]});
            let names = secret_backed_environment(Some(&valid)).expect("valid secret selector");
            assert!(names.contains(name));
        }
    }
}
