// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Diagnostic operator Pod geometry, not an executable workload or bootstrap mint.

use super::*;

use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::kubernetes_contracts::operator_resources::OperatorResourceProbe;
use http_body_util::BodyExt as _;

/// Admitted deployment inputs independent of the runnable benchmark envelope.
#[derive(Clone)]
pub struct Input {
    pub spec: Value,
    pub namespace: String,
    pub image: Option<String>,
    pub worker_replicas: u32,
}

impl Input {
    /// Resolve admission-owned defaults from the installed, served CRD version.
    pub(super) fn with_admission_defaults(&self, crd: Option<&DynamicObject>) -> Result<Self> {
        let needs_image = self.image.is_none();
        let needs_policy = self.spec.get("imagePullPolicy").is_none_or(Value::is_null);
        if !needs_image && !needs_policy {
            return Ok(self.clone());
        }
        let properties = crd
            .and_then(|crd| crd.data.pointer("/spec/versions"))
            .and_then(Value::as_array)
            .and_then(|versions| {
                versions.iter().find(|version| {
                    version["name"] == resource("AIPerfJob").version && version["served"] == true
                })
            })
            .and_then(|version| {
                version.pointer("/schema/openAPIV3Schema/properties/spec/properties")
            })
            .and_then(Value::as_object)
            .context("installed operator admission defaults could not be established")?;
        let mut effective = self.clone();
        if needs_image {
            // An installed schema without a default leaves this field to the
            // producer's documented model default, unlike an unreadable schema.
            effective.image = Some(
                properties
                    .get("image")
                    .and_then(|field| field.get("default"))
                    .map(|value| {
                        value
                            .as_str()
                            .filter(|value| !value.is_empty())
                            .context("installed operator image default is invalid")
                    })
                    .transpose()?
                    .unwrap_or("nvcr.io/nvidia/aiperf:latest")
                    .to_owned(),
            );
        }
        if needs_policy
            && let Some(default) = properties
                .get("imagePullPolicy")
                .and_then(|field| field.get("default"))
        {
            effective.spec["imagePullPolicy"] = default.clone();
        }
        effective.validate()?;
        Ok(effective)
    }

    fn image_pull_policy(&self) -> Result<Option<&'static str>> {
        let Some(value) = self
            .spec
            .get("imagePullPolicy")
            .filter(|value| !value.is_null())
        else {
            return Ok(None);
        };
        let value = value
            .as_str()
            .context("invalid operator image pull policy")?;
        ["Always", "IfNotPresent", "Never"]
            .into_iter()
            .find(|policy| policy.eq_ignore_ascii_case(value))
            .map(Some)
            .context("invalid operator image pull policy")
    }

    /// Refuse invalid authored controls before contacting a producer probe.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.worker_replicas > 0,
            "planned operator worker replicas must be positive"
        );
        ensure_dns_label(&self.namespace, "planned namespace")?;
        ensure!(
            matches!(
                self.spec["resourceMode"].as_str(),
                Some("burstable" | "guaranteed" | "none")
            ),
            "invalid operator resource mode"
        );
        self.image_pull_policy()?;
        if let Some(extra) = self
            .spec
            .pointer("/podTemplate/extraPodSpec")
            .and_then(Value::as_object)
        {
            ensure!(
                extra.keys().all(|key| ![
                    "securityContext",
                    "containers",
                    "hostNetwork",
                    "hostPID",
                    "hostIPC",
                    "hostUsers"
                ]
                .contains(&key.as_str())),
                "operator extraPodSpec contains a forbidden field"
            );
        }
        Ok(())
    }
}

/// Values reported by the actual operator process, never the submitting host.
#[derive(Eq, PartialEq)]
pub(super) struct Settings {
    requests: Vec<Value>,
}

impl Settings {
    /// ResourceMode none does not consume regular-container resource settings.
    pub(super) fn omitted() -> Self {
        Self {
            requests: Vec::new(),
        }
    }

    fn from_probe(value: Value) -> Result<Self> {
        let probe: OperatorResourceProbe = serde_json::from_value(value)
            .map_err(|_| anyhow::anyhow!("operator resource probe has an invalid contract"))?;
        ensure!(
            probe.schema_version == 1 && probe.available,
            "operator resource settings are unavailable or use an unknown version"
        );
        let resources = probe
            .resources
            .context("operator probe omitted its effective resource settings")?;
        let mut requests = Vec::new();
        for role in [
            resources.controller,
            resources.results_sidecar,
            resources.worker_group,
        ] {
            ensure!(
                [role.cpu.as_str(), role.memory.as_str()]
                    .iter()
                    .all(|value| quantity_value(value)
                        .is_some_and(|quantity| quantity.is_finite() && quantity >= 0.0)),
                "operator resource probe contains invalid quantities"
            );
            requests.push(serde_json::json!({"cpu":role.cpu,"memory":role.memory}));
        }
        Ok(Self { requests })
    }
}

fn health_port(pod: &Pod) -> Option<i32> {
    pod.spec
        .as_ref()?
        .containers
        .iter()
        .find(|container| container.name == "operator")?
        .ports
        .as_ref()?
        .iter()
        .find(|port| port.name.as_deref() == Some("health"))
        .map(|port| port.container_port)
        .filter(|port| (1..=65535).contains(port))
}

/// Query bounded settings from a non-replaced operator Pod through the API proxy.
pub(super) async fn resolve(client: Client) -> Result<Settings> {
    let pods: Api<Pod> = Api::all(client.clone());
    let listed = pods
        .list(
            &ListParams::default()
                .labels("app.kubernetes.io/name=aiperf-operator")
                .limit(16),
        )
        .await?;
    ensure!(
        listed
            .metadata
            .continue_
            .as_ref()
            .is_none_or(String::is_empty),
        "operator settings discovery was truncated"
    );
    let candidates: Vec<_> = listed
        .items
        .into_iter()
        .filter(|pod| {
            health_port(pod).is_some()
                && pod.metadata.deletion_timestamp.is_none()
                && pod.status.as_ref().is_some_and(|status| {
                    status.phase.as_deref() == Some("Running")
                        && status.conditions.as_ref().is_some_and(|conditions| {
                            conditions.iter().any(|condition| {
                                condition.type_ == "Ready" && condition.status == "True"
                            })
                        })
                })
        })
        .collect();
    ensure!(
        !candidates.is_empty(),
        "no Ready operator Pod can establish effective resource settings"
    );
    let mut established: Option<Settings> = None;
    for pod in candidates {
        let name = pod
            .metadata
            .name
            .as_deref()
            .context("operator Pod name unavailable")?;
        let namespace = pod
            .metadata
            .namespace
            .as_deref()
            .context("operator Pod namespace unavailable")?;
        let uid = pod
            .metadata
            .uid
            .as_deref()
            .context("operator Pod UID unavailable")?;
        ensure_kubernetes_dns_subdomain(name, "operator Pod name")?;
        ensure_dns_label(namespace, "operator Pod namespace")?;
        let port = health_port(&pod).context("operator health port unavailable")?;
        let transfer = async {
            let path = format!("/api/v1/namespaces/{namespace}/pods/{name}:{port}/proxy/healthz");
            let request = kube::core::Request::new(path).list(&ListParams::default())?;
            let response = client.send(request.map(kube::client::Body::from)).await?;
            if response.status() != hyper::StatusCode::OK {
                let status = response.status();
                return Err(kube::Error::Api(kube::core::ErrorResponse {
                    status: "Failure".to_owned(),
                    message: "operator resource probe is inaccessible".to_owned(),
                    reason: status.canonical_reason().unwrap_or("Unknown").to_owned(),
                    code: status.as_u16(),
                })
                .into());
            }
            let mut body = response.into_body();
            let mut bytes = Vec::new();
            while let Some(frame) = body.frame().await {
                let frame =
                    frame.map_err(|_| anyhow::anyhow!("read operator settings probe failed"))?;
                if let Some(data) = frame.data_ref() {
                    ensure!(
                        bytes.len().saturating_add(data.len()) <= 64 * 1024,
                        "operator settings probe exceeds its byte bound"
                    );
                    bytes.extend_from_slice(data);
                }
            }
            let value: Value = serde_json::from_slice(&bytes)
                .map_err(|_| anyhow::anyhow!("operator settings probe is not valid JSON"))?;
            let settings = Settings::from_probe(value["workload_resources"].clone())?;
            let current = Api::<Pod>::namespaced(client.clone(), namespace)
                .get(name)
                .await?;
            ensure!(
                current.metadata.uid.as_deref() == Some(uid)
                    && current.metadata.deletion_timestamp.is_none(),
                "operator Pod was replaced during settings discovery"
            );
            Ok::<Settings, anyhow::Error>(settings)
        };
        let settings = tokio::time::timeout(Duration::from_secs(10), transfer)
            .await
            .context("operator settings probe deadline exceeded")??;
        ensure!(
            established
                .as_ref()
                .is_none_or(|previous| previous == &settings),
            "multiple operators expose different resource settings"
        );
        established = Some(settings);
    }
    established.context("operator resource settings were not established")
}

fn user_environment(template: &Value, controller: bool) -> Vec<Value> {
    let common = [
        "AIPERF_JOB_ID",
        "AIPERF_NAMESPACE",
        "AIPERF_DISTRIBUTED_LAUNCHER",
        "AIPERF_PRIVATE_BOOTSTRAP_FILE",
    ];
    let role: &[&str] = if controller {
        // Both are framework-set on the controller container, so the renderer
        // drops a user entry with either name; the projected shape must agree.
        &["AIPERF_CONTROLLER_PORT", "AIPERF_K8S_PORT_API_SERVICE"]
    } else {
        &[
            "AIPERF_WORKER_GROUP_ID",
            "AIPERF_WORKER_GROUP_COUNT",
            "AIPERF_DISTRIBUTED_CONTROLLER_ADDR",
        ]
    };
    template["env"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|entry| {
            entry["name"].as_str().is_none_or(|name| {
                !common.contains(&name)
                    && !role.contains(&name)
                    && !crate::operator::objects::jobset_helpers::is_cache_root_env_name(name)
            })
        })
        .cloned()
        .collect()
}

/// Project only the final fields consumed by placement, resources and references.
pub(super) fn project(input: &Input, settings: &Settings) -> Result<Value> {
    input.validate()?;
    ensure!(
        input.image.is_some(),
        "effective operator image is unavailable"
    );
    let template = &input.spec["podTemplate"];
    let image_pull_policy = input.image_pull_policy()?;
    let mode = input.spec["resourceMode"]
        .as_str()
        .context("operator resource mode is unavailable")?;
    let mut jobs = Vec::new();
    for (role, replicas, controller) in [
        ("controller", 1, true),
        ("workers", input.worker_replicas, false),
    ] {
        let role_index = if controller { 0 } else { 2 };
        let make_container = |name: &str, index: usize, env: Vec<Value>| {
            let mut container = serde_json::json!({"name":name,"image":input.image,"env":env});
            if let Some(policy) = image_pull_policy {
                container["imagePullPolicy"] = Value::String(policy.to_owned());
            }
            if mode != "none" {
                container["resources"] = serde_json::json!({"requests":settings.requests[index]});
                if mode == "guaranteed" {
                    container["resources"]["limits"] = settings.requests[index].clone();
                }
            }
            container
        };
        let mut containers = vec![make_container(
            if controller {
                "controller"
            } else {
                "worker-group"
            },
            role_index,
            user_environment(template, controller),
        )];
        if controller {
            containers.push(make_container("results-sidecar", 1, Vec::new()));
        }
        let bootstrap = if controller {
            "bootstrap-controller"
        } else {
            "bootstrap-worker-group"
        };
        let mut volumes = vec![
            serde_json::json!({"name":"results","emptyDir":{}}),
            serde_json::json!({"name":"tmp","emptyDir":{}}),
        ];
        if controller {
            volumes.insert(0, serde_json::json!({"name":"config","configMap":{"name":"aiperf-aiperf-preflight-config"}}));
        }
        volumes.extend(
            template["volumes"]
                .as_array()
                .into_iter()
                .flatten()
                .cloned(),
        );
        volumes.push(serde_json::json!({"name":bootstrap,"secret":{"secretName":"aiperf-aiperf-preflight-bootstrap","defaultMode":292,"items":[{"key":if controller {"controller"} else {"worker"},"path":"bootstrap"}]}}));
        volumes.push(serde_json::json!({"name":format!("{bootstrap}-private"),"emptyDir":{}}));
        let mut init = serde_json::json!({"name":format!("{bootstrap}-copy"),"image":input.image});
        if let Some(policy) = image_pull_policy {
            init["imagePullPolicy"] = Value::String(policy.to_owned());
        }
        let mut inits = vec![init];
        inits.extend(
            template["initContainers"]
                .as_array()
                .into_iter()
                .flatten()
                .cloned(),
        );
        let mut pod = serde_json::json!({"restartPolicy":if controller {"Never"} else {"OnFailure"},"containers":containers,"initContainers":inits,"volumes":volumes});
        for key in [
            "nodeSelector",
            "tolerations",
            "affinity",
            "serviceAccountName",
            "priorityClassName",
            "runtimeClassName",
            "schedulerName",
            "topologySpreadConstraints",
            "hostAliases",
            "dnsPolicy",
            "dnsConfig",
            "imagePullSecrets",
            "shareProcessNamespace",
        ] {
            if let Some(value) = template.get(key).filter(|value| value_is_truthy(value)) {
                pod[key] = value.clone();
            }
        }
        if let Some(value) = template
            .get("terminationGracePeriodSeconds")
            .filter(|value| !value.is_null())
        {
            pod["terminationGracePeriodSeconds"] = value.clone();
        }
        if let Some(extra) = template["extraPodSpec"].as_object() {
            for (key, value) in extra {
                pod[key] = value.clone();
            }
        }
        jobs.push(serde_json::json!({"name":role,"replicas":replicas,"template":{"spec":{"parallelism":1,"completions":1,"template":{"spec":pod}}}}));
    }
    Ok(
        serde_json::json!({"apiVersion":"jobset.x-k8s.io/v1alpha2","kind":"JobSet","metadata":{"name":"aiperf-aiperf-preflight","namespace":input.namespace},"spec":{"replicatedJobs":jobs}}),
    )
}

#[cfg(test)]
mod tests {
    use super::user_environment;
    use serde_json::json;

    #[test]
    fn controller_projection_reserves_the_framework_api_port() {
        // The renderer sets both names on the controller container and drops a
        // user entry that collides, so the projected shape must drop them too.
        let template = json!({"env": [
            {"name": "AIPERF_CONTROLLER_PORT", "value": "1"},
            {"name": "AIPERF_K8S_PORT_API_SERVICE", "value": "2"},
            {"name": "USER_SETTING", "value": "kept"},
        ]});
        let controller = user_environment(&template, true);
        assert_eq!(
            controller,
            vec![json!({"name": "USER_SETTING", "value": "kept"})]
        );
        // The worker-group role sets neither, so both user entries survive.
        let workers = user_environment(&template, false);
        assert_eq!(workers.len(), 3);
    }
}
