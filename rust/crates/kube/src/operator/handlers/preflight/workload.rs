// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Workload-level pre-flight checks (secrets, image, ConfigMap, dry-run).
//!
//! Ports the Python AIPerf operator's `preflight._workload`.

use std::collections::BTreeSet;

use crate::operator::objects::placement::PodTemplateConfig;
use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::kubernetes_contracts::vocabulary::{CONFIGMAP_MAX_SIZE_BYTES, jobset};
use k8s_openapi::api::core::v1::Secret;
use kube::api::PostParams;
use serde_json::Value;

use crate::operator::handlers::preflight::checker::{
    OperatorPreflightChecker, custom_resource, namespaced_custom_api,
};
use crate::operator::handlers::preflight::error::{PreflightError, is_cluster_client_error};
use crate::operator::handlers::preflight::models::{CheckResult, CheckStatus};
use crate::operator::handlers::preflight::resources::format_thousands;
use crate::operator::handlers::preflight::utils::parse_image_ref;

/// Known public registries that don't need pull secrets.
const PUBLIC_REGISTRIES: &[&str] = &[
    "docker.io",
    "registry-1.docker.io",
    "ghcr.io",
    "quay.io",
    "nvcr.io",
    "registry.k8s.io",
];

/// One secret's required object and key references: the secret name plus, in
/// first-reference order, each referenced key (`None` = the whole object) and
/// whether that reference is required.
type ReferencedSecrets = Vec<(String, Vec<(Option<String>, bool)>)>;

/// Collect each secret's required object and key references from the authored
/// pod template.
///
/// Insertion order is the contract: the "Secret(s) not found" message lists
/// names in first-reference order (imagePullSecrets, then volumes, then
/// env). Python's dict `references.get(key, False) or required` accumulates
/// requiredness per key; a non-dict fragment is treated as absent (the typed
/// port does not reproduce CPython's `AttributeError` on `{"secret": null}`).
pub(crate) fn collect_referenced_secrets(pod_template: &PodTemplateConfig) -> ReferencedSecrets {
    fn add(references: &mut ReferencedSecrets, name: &str, key: Option<&str>, required: bool) {
        let index = match references.iter().position(|(n, _)| n == name) {
            Some(index) => index,
            None => {
                references.push((name.to_owned(), Vec::new()));
                references.len() - 1
            }
        };
        let references = &mut references[index].1;
        match references.iter_mut().find(|(k, _)| k.as_deref() == key) {
            Some(slot) => slot.1 = slot.1 || required,
            None => references.push((key.map(str::to_owned), required)),
        }
    }

    let mut needed: ReferencedSecrets = Vec::new();
    for pull_secret in &pod_template.image_pull_secrets {
        if let Some(name) = pull_secret.get("name").and_then(Value::as_str)
            && !name.is_empty()
        {
            add(&mut needed, name, None, true);
        }
    }
    for volume in &pod_template.volumes {
        if let Some(secret_name) = volume
            .get("secret")
            .and_then(|secret| secret.get("secretName"))
            .and_then(Value::as_str)
            && !secret_name.is_empty()
        {
            add(&mut needed, secret_name, None, true);
        }
    }
    for env_var in &pod_template.env {
        let secret_ref = env_var
            .get("valueFrom")
            .and_then(|value_from| value_from.get("secretKeyRef"));
        if let Some(secret_name) = secret_ref
            .and_then(|secret_ref| secret_ref.get("name"))
            .and_then(Value::as_str)
            && !secret_name.is_empty()
        {
            let key = secret_ref
                .and_then(|secret_ref| secret_ref.get("key"))
                .and_then(Value::as_str);
            // `not bool(secret_ref.get("optional", False))` — Python truthiness,
            // so a truthy non-bool also marks the key optional.
            let optional = secret_ref
                .and_then(|secret_ref| secret_ref.get("optional"))
                .is_some_and(value_is_truthy);
            add(&mut needed, secret_name, key, !optional);
        }
    }
    needed
}

/// Read each secret; return `(missing, permission_denied, missing_keys)`.
async fn probe_secrets(
    core: &kube::Api<Secret>,
    needed: &ReferencedSecrets,
) -> Result<(Vec<String>, Vec<String>, Vec<String>), PreflightError> {
    let mut missing: Vec<String> = Vec::new();
    let mut permission_denied: Vec<String> = Vec::new();
    let mut missing_keys: Vec<String> = Vec::new();
    for (secret_name, references) in needed {
        let required_keys: BTreeSet<&str> = references
            .iter()
            .filter(|(key, required)| *required && key.is_some())
            .filter_map(|(key, _)| key.as_deref())
            .collect();
        let required_secret = references.iter().any(|(_, required)| *required);
        match core.get(secret_name).await {
            Ok(secret) => {
                let data_keys: BTreeSet<&str> = secret
                    .data
                    .as_ref()
                    .map(|data| data.keys().map(String::as_str).collect())
                    .unwrap_or_default();
                // `sorted(required_keys - data.keys())`.
                for key in required_keys.difference(&data_keys) {
                    missing_keys.push(format!("{secret_name}/{key}"));
                }
            }
            // `_classify_secret_read_error`: 403
            // denies; a 5xx/429 from the apiserver is not proof the Secret is
            // missing, so it propagates for the dispatcher's own transient
            // classification instead of permanently failing the job with a
            // wrong "Secret not found"; anything else is missing when the
            // Secret is required and ignored when it is not. Non-Status
            // client failures were never caught by the Python probe and
            // propagate the same way here.
            Err(error) => {
                let kube::Error::Api(status) = &error else {
                    return Err(error.into());
                };
                if status.code == 403 {
                    permission_denied.push(secret_name.clone());
                } else if status.code >= 500 || status.code == 429 {
                    return Err(error.into());
                } else if required_secret {
                    missing.push(secret_name.clone());
                }
            }
        }
    }
    Ok((missing, permission_denied, missing_keys))
}

impl OperatorPreflightChecker<'_> {
    /// Verify all referenced secrets exist.
    pub async fn check_secrets(&self) -> Result<CheckResult, PreflightError> {
        let needed = collect_referenced_secrets(self.request.pod_template);
        if needed.is_empty() {
            return Ok(CheckResult::new(
                "Secrets",
                CheckStatus::Skip,
                "No secrets referenced",
            ));
        }

        let core = kube::Api::<Secret>::namespaced(self.client.clone(), self.request.namespace);
        let (missing, permission_denied, missing_keys) = probe_secrets(&core, &needed).await?;

        if !missing.is_empty() {
            return Ok(CheckResult::new(
                "Secrets",
                CheckStatus::Fail,
                format!(
                    "Secret(s) not found: {}. Create with: kubectl create secret -n {}",
                    missing.join(", "),
                    self.request.namespace
                ),
            ));
        }
        if !permission_denied.is_empty() {
            return Ok(CheckResult::new(
                "Secrets",
                CheckStatus::Warn,
                format!(
                    "Cannot verify secret(s): {} (permission denied)",
                    permission_denied.join(", ")
                ),
            ));
        }
        if !missing_keys.is_empty() {
            return Ok(CheckResult::new(
                "Secrets",
                CheckStatus::Fail,
                format!("Secret key(s) not found: {}", missing_keys.join(", ")),
            ));
        }
        Ok(CheckResult::new(
            "Secrets",
            CheckStatus::Pass,
            format!("All {} secret(s) verified", needed.len()),
        ))
    }

    /// Validate the image format and warn on an implicit `latest` tag or
    /// missing pull secrets.
    pub async fn check_image_reference(&self) -> Result<CheckResult, PreflightError> {
        let image = self.request.image;
        if image.is_empty() {
            return Ok(CheckResult::new(
                "Image Reference",
                CheckStatus::Fail,
                "No container image specified",
            ));
        }

        let (registry, _repository, tag, digest) = parse_image_ref(image);

        let mut warnings: Vec<String> = Vec::new();
        if tag.is_empty() && digest.is_empty() {
            warnings.push(
                "Image uses implicit 'latest' tag which may cause inconsistent deployments"
                    .to_owned(),
            );
        }

        let has_pull_secrets = !self.request.pod_template.image_pull_secrets.is_empty();
        if !PUBLIC_REGISTRIES.contains(&registry.as_str()) && !has_pull_secrets {
            warnings.push(format!(
                "Registry '{registry}' may require authentication but no imagePullSecrets configured"
            ));
        }

        if !warnings.is_empty() {
            return Ok(CheckResult::new(
                "Image Reference",
                CheckStatus::Warn,
                format!("Image '{image}': {}", warnings.join("; ")),
            ));
        }
        Ok(CheckResult::new(
            "Image Reference",
            CheckStatus::Pass,
            format!("Image '{image}' reference is valid"),
        ))
    }

    /// Verify the generated ConfigMap data fits within the 1 MiB limit.
    ///
    /// The Python catches `(ValueError, TypeError, OSError)` from
    /// `get_data_size_bytes()` into a FAIL; the typed request carries the
    /// size as a `usize`, so that failure mode is unreachable here.
    pub async fn check_configmap_size(&self) -> Result<CheckResult, PreflightError> {
        let size_bytes = self.request.configmap_data_size_bytes;
        if size_bytes as u64 > CONFIGMAP_MAX_SIZE_BYTES {
            let size_mib = size_bytes as f64 / (1024.0 * 1024.0);
            return Ok(CheckResult::new(
                "ConfigMap Size",
                CheckStatus::Fail,
                format!(
                    "ConfigMap data size ({size_mib:.2} MiB) exceeds 1 MiB limit. Reduce config size."
                ),
            ));
        }
        Ok(CheckResult::new(
            "ConfigMap Size",
            CheckStatus::Pass,
            format!("ConfigMap size OK ({} bytes)", format_thousands(size_bytes)),
        ))
    }

    /// POST the JobSet manifest with `dryRun=All` to catch API server
    /// rejections.
    pub async fn check_dry_run(&self) -> Result<CheckResult, PreflightError> {
        let resource = custom_resource(jobset::GROUP, jobset::VERSION, "JobSet", jobset::PLURAL);
        let api = namespaced_custom_api(&self.client, self.request.namespace, &resource);
        let object: kube::api::DynamicObject = serde_json::from_value(self.request.jobset.clone())
            .map_err(|error| {
                // A manifest that cannot even take the JobSet's wire shape is
                // a permanent failure; the Python POSTs the raw dict and the
                // apiserver rejects it, which is FAIL either way.
                PreflightError::Client(kube::Error::SerdeError(error))
            })?;
        let params = PostParams {
            dry_run: true,
            ..Default::default()
        };
        match api.create(&params, &object).await {
            Ok(_) => Ok(CheckResult::new(
                "Dry Run",
                CheckStatus::Pass,
                "Server dry-run accepted the JobSet manifest",
            )),
            Err(error) => match error {
                // A 5xx/429 from the apiserver is not a manifest rejection:
                // re-raise so the dispatcher's own transient classification
                // (→ WARN + retry) applies, rather than permanently failing
                // the job with a message blaming OPA.
                kube::Error::Api(status) if status.code >= 500 || status.code == 429 => {
                    Err(kube::Error::Api(status).into())
                }
                kube::Error::Api(status) => {
                    // The Status body's `message` is the rejection text;
                    // Python's `body.get("message", msg)` falls back to
                    // `str(e)` when the body carries no message, which the
                    // typed `ErrorResponse` cannot distinguish from an empty
                    // message.
                    Ok(CheckResult::new(
                        "Dry Run",
                        CheckStatus::Fail,
                        format!(
                            "Server dry-run rejected JobSet: {}. Fix: check OPA/Gatekeeper policies or admission webhooks.",
                            status.message
                        ),
                    ))
                }
                // `(TimeoutError, aiohttp.ClientError, OSError)` → WARN.
                error if is_cluster_client_error(&error) => Ok(CheckResult::new(
                    "Dry Run",
                    CheckStatus::Warn,
                    format!("Dry run check failed: {error}"),
                )),
                error => Err(error.into()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::operator::objects::placement::PodTemplateConfig;
    use serde_json::json;

    use super::*;

    /// Reference collection order, key accumulation, and the optional flag.
    #[test]
    fn collect_referenced_secrets_ordering_and_requiredness() {
        let template = PodTemplateConfig {
            image_pull_secrets: vec![json!({"name": "pull-a"}), json!({"name": "pull-b"})],
            volumes: vec![
                json!({"name": "cfg", "secret": {"secretName": "vol-secret"}}),
                json!({"name": "empty"}),
            ],
            env: vec![
                json!({"name": "A", "valueFrom": {"secretKeyRef": {"name": "env-secret", "key": "token"}}}),
                json!({"name": "B", "valueFrom": {"secretKeyRef": {"name": "env-secret", "key": "token", "optional": true}}}),
                json!({"name": "C", "valueFrom": {"secretKeyRef": {"name": "env-secret", "key": "other", "optional": true}}}),
                json!({"name": "D", "value": "plain"}),
            ],
            ..Default::default()
        };
        let needed = collect_referenced_secrets(&template);
        let names: Vec<&str> = needed.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["pull-a", "pull-b", "vol-secret", "env-secret"]);
        let env_refs = &needed[3].1;
        // `references.get(key, False) or required`: an optional reference
        // after a required one keeps the key required.
        assert_eq!(
            env_refs,
            &vec![
                (Some("token".to_owned()), true),
                (Some("other".to_owned()), false),
            ]
        );
        // Whole-object references (imagePullSecrets, volumes) carry the None
        // key as required.
        assert_eq!(needed[0].1, vec![(None, true)]);
    }

    /// The public-registry and implicit-latest warnings compose in order.
    #[tokio::test(flavor = "current_thread")]
    async fn image_reference_warnings_compose() {
        let template = PodTemplateConfig::default();
        let request = crate::operator::handlers::preflight::checker::PreflightRequest {
            namespace: "ns",
            jobset: &json!({}),
            benchmark: &Value::Null,
            now: chrono::DateTime::UNIX_EPOCH,
            configmap_data_size_bytes: 0,
            run_config: &[],
            controller_peak_mib: 1,
            worker_peak_mib: 1,
            memory_warnings: &[],
            resource_mode: crate::operator::objects::jobset::ResourceMode::Burstable,
            image: "registry.example.com/team/img",
            image_pull_policy: None,
            service_account_name: None,
            scheduling: &crate::operator::objects::placement::SchedulingConfig::default(),
            pod_template: &template,
            num_pods: 1,
            strict_resources: false,
            strict_confirm_seconds: 12.0,
            server_metrics_enabled: false,
        };
        let checker = OperatorPreflightChecker::new(
            kube::Client::new(
                tower::service_fn(|_request: http::Request<kube::client::Body>| async {
                    Ok::<_, std::convert::Infallible>(http::Response::new(
                        kube::client::Body::from(Vec::new()),
                    ))
                }),
                "ns",
            ),
            std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
            1_700_000_000_000_000_000,
            crate::operator::objects::environment::ManifestEnvironment::default(),
            request,
        );
        let result = checker.check_image_reference().await.unwrap();
        assert_eq!(result.status, CheckStatus::Warn);
        assert_eq!(
            result.message,
            "Image 'registry.example.com/team/img': Image uses implicit 'latest' tag which may cause inconsistent deployments; Registry 'registry.example.com' may require authentication but no imagePullSecrets configured"
        );
    }

    /// The ConfigMap size verdicts, including the Python `{size_bytes:,}`
    /// grouping and `{size_mib:.2f}` rounding.
    #[tokio::test(flavor = "current_thread")]
    async fn configmap_size_verdicts() {
        let template = PodTemplateConfig::default();
        let scheduling = crate::operator::objects::placement::SchedulingConfig::default();
        for (size_bytes, expected_status, expected_message) in [
            (
                1024usize,
                CheckStatus::Pass,
                "ConfigMap size OK (1,024 bytes)".to_owned(),
            ),
            (
                1_048_576,
                CheckStatus::Pass,
                "ConfigMap size OK (1,048,576 bytes)".to_owned(),
            ),
            (
                1_048_577,
                CheckStatus::Fail,
                "ConfigMap data size (1.00 MiB) exceeds 1 MiB limit. Reduce config size."
                    .to_owned(),
            ),
        ] {
            let jobset = json!({});
            let request = crate::operator::handlers::preflight::checker::PreflightRequest {
                namespace: "ns",
                jobset: &jobset,
                benchmark: &Value::Null,
                now: chrono::DateTime::UNIX_EPOCH,
                configmap_data_size_bytes: size_bytes,
                run_config: &[],
                controller_peak_mib: 1,
                worker_peak_mib: 1,
                memory_warnings: &[],
                resource_mode: crate::operator::objects::jobset::ResourceMode::Burstable,
                image: "nvcr.io/nvidia/aiperf:latest",
                image_pull_policy: None,
                service_account_name: None,
                scheduling: &scheduling,
                pod_template: &template,
                num_pods: 1,
                strict_resources: false,
                strict_confirm_seconds: 12.0,
                server_metrics_enabled: false,
            };
            let checker = OperatorPreflightChecker::new(
                kube::Client::new(
                    tower::service_fn(|_request: http::Request<kube::client::Body>| async {
                        Ok::<_, std::convert::Infallible>(http::Response::new(
                            kube::client::Body::from(Vec::new()),
                        ))
                    }),
                    "ns",
                ),
                std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
                1_700_000_000_000_000_000,
                crate::operator::objects::environment::ManifestEnvironment::default(),
                request,
            );
            let result = checker.check_configmap_size().await.unwrap();
            assert_eq!(result.status, expected_status);
            assert_eq!(result.message, expected_message);
        }
    }
}
