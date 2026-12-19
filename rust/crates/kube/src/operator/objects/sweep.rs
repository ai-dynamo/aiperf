// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AIPerfSweep controller JobSet and its scoped RBAC.
//!
//! Mirrors the Python AIPerf operator's `handlers.sweep.create`. The sweep controller is a
//! native role (`aiperf --kube-sweep-controller`) plus the native
//! `aiperf --kube-results-sidecar` artifact server. Unlike the AIPerfJob path this builder renders its own pod spec
//! from a raw `podTemplate` value, so the two paths must apply the identical
//! pod-security baseline — silently diverging was the whole class of bug
//! behind the sweep path.

use aiperf_core::kubernetes_contracts::vocabulary::{containers, cr, ports};
use serde_json::{Map, Value, json};

use crate::operator::objects::BuildError;
use crate::operator::objects::environment::{ManifestEnvironment, pod_security_context};
use crate::operator::objects::jobset::{JOBSET_API_VERSION, ResourceMode};
use crate::operator::objects::names::{
    checked_sweep_rbac_name, sweep_rbac_name, sweep_stage_secret_name,
};
use crate::operator::objects::secret::sweep_staging_secret;
use crate::operator::objects::service_account::service_account;

/// The hardened container `securityContext` baseline for the sweep path.
#[must_use]
pub fn sweep_container_security_context_baseline() -> Value {
    crate::operator::objects::jobset_helpers::container_security_context_baseline()
}

/// Merge a user container `securityContext` over the hardened baseline.
///
/// Like Python's shared `build_security_context`, merge `capabilities`
/// shallowly and filter every privilege-escalating override as defense in
/// depth. The operator rejects these values before calling the builder.
#[must_use]
pub fn sweep_container_security_context(overrides: Option<&Value>) -> Value {
    let mut result = sweep_container_security_context_baseline();
    let Some(overrides) = overrides.and_then(Value::as_object) else {
        return result;
    };
    let escalating = crate::operator::objects::jobset_helpers::privilege_escalating_keys(
        &Value::Object(overrides.clone()),
    );
    if let Some(caps) = overrides.get("capabilities").and_then(Value::as_object) {
        let mut merged = result
            .get("capabilities")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for (key, value) in caps {
            merged.insert(key.clone(), value.clone());
        }
        result["capabilities"] = Value::Object(merged);
    }
    let Some(result_map) = result.as_object_mut() else {
        return result;
    };
    for (key, value) in overrides {
        if key == "capabilities" || escalating.iter().any(|offender| offender == key) {
            continue;
        }
        result_map.insert(key.clone(), value.clone());
    }
    result
}

/// The exact policy rules one native sweep controller requires.
///
/// The parent is name-scoped for both reads and status writes. Child Jobs,
/// ConfigMaps, and controller Pods are generated after admission, so
/// Kubernetes cannot apply `resourceNames` to their create/list/watch or
/// port-forward verbs. Secrets are name-scoped to this sweep's pre-created
/// staging Secret only.
#[must_use]
pub fn sweep_controller_role_rules(name: &str) -> Value {
    let stage_secret = sweep_stage_secret_name(name).unwrap_or_default();
    json!([
        {
            "apiGroups": [cr::GROUP],
            "resources": ["aiperfjobs"],
            "verbs": ["create", "get", "list", "watch", "patch", "delete"],
        },
        {
            "apiGroups": [cr::GROUP],
            "resources": ["aiperfsweeps"],
            "verbs": ["get"],
            "resourceNames": [name],
        },
        {
            "apiGroups": [cr::GROUP],
            "resources": ["aiperfsweeps/status"],
            "verbs": ["patch", "update"],
            "resourceNames": [name],
        },
        {
            "apiGroups": [""],
            "resources": ["secrets"],
            "verbs": ["get", "patch"],
            "resourceNames": [stage_secret],
        },
        {
            "apiGroups": [""],
            "resources": ["configmaps"],
            "verbs": ["create", "get", "delete"],
        },
        {
            "apiGroups": [""],
            "resources": ["pods"],
            "verbs": ["get", "list"],
        },
        {
            "apiGroups": [""],
            "resources": ["pods/portforward"],
            "verbs": ["create"],
        },
    ])
}

/// Specification for one AIPerfSweep controller JobSet and its RBAC.
#[derive(Clone, Debug)]
pub struct SweepControllerSpec {
    /// AIPerfSweep name.
    pub name: String,
    /// Kubernetes namespace.
    pub namespace: String,
    /// UID of the owning AIPerfSweep.
    pub sweep_uid: String,
    /// Generation of the owning AIPerfSweep.
    pub generation: i64,
    /// Derived run epoch key.
    pub epoch: String,
    /// Container image.
    pub image: String,
    /// Image pull policy from the sweep spec. Like the oracle's builder,
    /// render a present value verbatim; admission validation, not this
    /// renderer, owns its field constraints.
    pub image_pull_policy: Option<Value>,
    /// Effective CPU/memory resource mode.
    pub resource_mode: ResourceMode,
    /// The raw `spec.podTemplate` object.
    pub pod_template: Value,
    /// The operator's results-service base URL.
    pub operator_base_url: String,
    /// Manifest-affecting operator settings.
    pub environment: ManifestEnvironment,
}

impl SweepControllerSpec {
    /// The sweep-controller JobSet name.
    #[must_use]
    pub fn jobset_name(&self) -> String {
        crate::operator::objects::names::jobset_name(&self.name)
    }

    /// The scoped ServiceAccount/Role/RoleBinding name.
    #[must_use]
    pub fn rbac_name(&self) -> String {
        sweep_rbac_name(&self.name)
    }

    /// The owner reference fencing this sweep's objects.
    #[must_use]
    pub fn owner_reference(&self) -> Value {
        json!({
            "apiVersion": format!("{}/{}", cr::GROUP, cr::VERSION),
            "kind": cr::SWEEP_KIND,
            "name": self.name,
            "uid": self.sweep_uid,
            "controller": true,
            "blockOwnerDeletion": true,
        })
    }

    fn template_field(&self, key: &str) -> Option<&Value> {
        self.pod_template
            .as_object()
            .and_then(|map| map.get(key))
            .filter(|value| !value.is_null())
    }

    fn resolve_resources(
        &self,
        settings: &crate::operator::objects::environment::ResourceSettings,
    ) -> Option<Value> {
        if let Some(resources) = self.template_field("resources") {
            return Some(resources.clone());
        }
        if self.resource_mode == ResourceMode::None {
            return None;
        }
        Some(settings.to_k8s_resources(self.resource_mode == ResourceMode::Burstable))
    }

    /// Build the sweep-controller JobSet manifest.
    #[must_use]
    pub fn to_k8s_manifest(&self) -> Value {
        let sa_name = self.rbac_name();
        let security_context =
            sweep_container_security_context(self.template_field("containerSecurityContext"));
        // The oracle prefers `pod_template["imagePullPolicy"]`
        // and falls back to the spec-level one, but `spec.podTemplate` is a typed
        // object with no `additionalProperties`, so the CRD rejects that field and
        // the oracle's first branch can never be taken. Reading only
        // `spec.imagePullPolicy` is therefore equivalent in practice — and it is
        // what the CEL rule's immutability constraint assumes.
        let image_pull_policy = self.image_pull_policy.as_ref();

        let mut controller = Map::new();
        controller.insert("name".to_owned(), json!("sweep-controller"));
        controller.insert("image".to_owned(), json!(self.image));
        controller.insert(
            "command".to_owned(),
            json!(["aiperf", "--kube-sweep-controller"]),
        );
        let mut controller_env = vec![
            json!({"name": "AIPERF_SWEEP_NAME", "value": self.name}),
            json!({"name": "AIPERF_SWEEP_NAMESPACE", "value": self.namespace}),
            json!({"name": "AIPERF_SWEEP_UID", "value": self.sweep_uid}),
            json!({"name": "AIPERF_SWEEP_GENERATION", "value": self.generation.to_string()}),
            json!({"name": "AIPERF_SWEEP_EPOCH", "value": self.epoch}),
            json!({"name": "AIPERF_RESULTS_DIR", "value": "/results"}),
            json!({"name": "AIPERF_OPERATOR_BASE_URL", "value": self.operator_base_url}),
        ];
        // The oracle snapshots reserved names before appending authored env.
        // Dataset URLs belong to child acquirers, never this orchestration pod.
        let mut reserved: Vec<String> = controller_env
            .iter()
            .filter_map(|entry| entry["name"].as_str().map(str::to_owned))
            .collect();
        reserved.push("AIPERF_INJECTED_DATASET_URLS".to_owned());
        if let Some(user_env) = self.template_field("env").and_then(Value::as_array) {
            for entry in user_env {
                let Some(name) = entry.get("name").and_then(Value::as_str) else {
                    continue;
                };
                if !reserved.iter().any(|reserved| reserved == name) {
                    controller_env.push(entry.clone());
                }
            }
        }
        controller.insert("env".to_owned(), Value::Array(controller_env));
        controller.insert(
            "volumeMounts".to_owned(),
            json!([
                {"name": "results", "mountPath": "/results"},
                {"name": "tmp", "mountPath": "/tmp"},
            ]),
        );
        controller.insert("securityContext".to_owned(), security_context.clone());
        if let Some(resources) = self.resolve_resources(&self.environment.sweep_controller) {
            controller.insert("resources".to_owned(), resources);
        }
        if let Some(policy) = image_pull_policy {
            controller.insert("imagePullPolicy".to_owned(), policy.clone());
        }

        let sidecar_port = self.environment.ports.results_sidecar;
        let mut sidecar = Map::new();
        sidecar.insert("name".to_owned(), json!(containers::RESULTS_SIDECAR));
        sidecar.insert("image".to_owned(), json!(self.image));
        sidecar.insert(
            "command".to_owned(),
            json!(["aiperf", "--kube-results-sidecar"]),
        );
        sidecar.insert(
            "env".to_owned(),
            json!([
                {"name": "AIPERF_RESULTS_DIR", "value": "/results"},
                {"name": ports::RESULTS_SIDECAR_PORT_ENV, "value": sidecar_port.to_string()},
                {"name": "AIPERF_RESULTS_SIDECAR_LOG_LEVEL", "value": self.environment.results_sidecar_log_level},
            ]),
        );
        sidecar.insert(
            "volumeMounts".to_owned(),
            json!([
                {"name": "results", "mountPath": "/results", "readOnly": true},
                {"name": "tmp", "mountPath": "/tmp"},
            ]),
        );
        sidecar.insert(
            "ports".to_owned(),
            json!([{"containerPort": sidecar_port, "name": "results"}]),
        );
        sidecar.insert("securityContext".to_owned(), security_context);
        if self.resource_mode != ResourceMode::None {
            sidecar.insert(
                "resources".to_owned(),
                self.environment
                    .results_sidecar
                    .to_k8s_resources(self.resource_mode == ResourceMode::Burstable),
            );
        }
        if let Some(policy) = image_pull_policy {
            sidecar.insert("imagePullPolicy".to_owned(), policy.clone());
        }

        let mut pod_spec = Map::new();
        pod_spec.insert("restartPolicy".to_owned(), json!("OnFailure"));
        pod_spec.insert("serviceAccountName".to_owned(), json!(sa_name));
        pod_spec.insert(
            "containers".to_owned(),
            json!([Value::Object(controller), Value::Object(sidecar)]),
        );
        pod_spec.insert(
            "volumes".to_owned(),
            json!([
                {"name": "results", "emptyDir": {}},
                {"name": "tmp", "emptyDir": {}},
            ]),
        );
        pod_spec.insert(
            "securityContext".to_owned(),
            merge_sweep_pod_security_context(self.template_field("podSecurityContext")),
        );
        // These copy through on `is not None`, not truthiness: an empty object
        // or list supplied by the user is preserved.
        for key in [
            "nodeSelector",
            "tolerations",
            "affinity",
            "imagePullSecrets",
            "priorityClassName",
            "runtimeClassName",
        ] {
            if let Some(value) = self.template_field(key) {
                pod_spec.insert(key.to_owned(), value.clone());
            }
        }

        json!({
            "apiVersion": JOBSET_API_VERSION,
            "kind": "JobSet",
            "metadata": {
                "name": self.jobset_name(),
                "namespace": self.namespace,
                "ownerReferences": [self.owner_reference()],
            },
            "spec": {
                "network": {"enableDNSHostnames": true},
                "replicatedJobs": [
                    {
                        "name": "controller",
                        "replicas": 1,
                        "template": {
                            "spec": {
                                "completions": 1,
                                "parallelism": 1,
                                "template": {"spec": Value::Object(pod_spec)},
                            }
                        },
                    }
                ],
            },
        })
    }

    /// Build the scoped ServiceAccount.
    #[must_use]
    pub fn service_account(&self) -> Value {
        service_account(&self.rbac_name(), &self.namespace, &self.owner_reference())
    }

    /// Build the scoped Role.
    #[must_use]
    pub fn role(&self) -> Value {
        json!({
            "metadata": {
                "name": self.rbac_name(),
                "namespace": self.namespace,
                "ownerReferences": [self.owner_reference()],
            },
            "rules": sweep_controller_role_rules(&self.name),
        })
    }

    /// Build the scoped RoleBinding.
    #[must_use]
    pub fn role_binding(&self) -> Value {
        let name = self.rbac_name();
        json!({
            "metadata": {
                "name": name,
                "namespace": self.namespace,
                "ownerReferences": [self.owner_reference()],
            },
            "subjects": [
                {"kind": "ServiceAccount", "name": name, "namespace": self.namespace},
            ],
            "roleRef": {
                "apiGroup": "rbac.authorization.k8s.io",
                "kind": "Role",
                "name": name,
            },
        })
    }

    /// Refuse a sweep whose derived controller object names exceed the
    /// Kubernetes limit, before any object is created.
    ///
    /// Sweep names up to 253 characters are valid, but the controller
    /// ServiceAccount/Role/RoleBinding (`aiperf-sweep-controller-<name>`) and the
    /// staging Secret (`aiperf-sweep-<name>-stage`) carry prefixes, so names of
    /// 230 characters or more can never be provisioned. The failure is
    /// deterministic; a retry cannot fix it.
    ///
    /// # Errors
    ///
    /// Returns [`BuildError::SweepControllerNameTooLong`] or
    /// [`BuildError::StagingSecretNameTooLong`].
    pub fn validate_derived_names(&self) -> Result<(), BuildError> {
        checked_sweep_rbac_name(&self.name)?;
        sweep_stage_secret_name(&self.name)?;
        Ok(())
    }

    /// Build the mutable per-sweep staging Secret.
    ///
    /// # Errors
    ///
    /// Returns [`BuildError::StagingSecretNameTooLong`] when the derived name
    /// exceeds the Kubernetes object-name limit.
    pub fn staging_secret(&self) -> Result<Value, BuildError> {
        sweep_staging_secret(&self.name, &self.namespace, &self.owner_reference())
    }
}

/// Merge a user pod-level security context over the hardened baseline.
#[must_use]
pub fn merge_sweep_pod_security_context(user: Option<&Value>) -> Value {
    let mut merged = pod_security_context();
    if let Some(user) = user.and_then(Value::as_object) {
        let Some(target) = merged.as_object_mut() else {
            return merged;
        };
        for (key, value) in user {
            target.insert(key.clone(), value.clone());
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn golden(name: &str) -> Value {
        let text = match name {
            "sweep_jobset" => {
                include_str!("../../../tests/operator_objects/golden/sweep_jobset.json")
            }
            "sweep_rbac_0" => {
                include_str!("../../../tests/operator_objects/golden/sweep_rbac_0.json")
            }
            "sweep_rbac_1" => {
                include_str!("../../../tests/operator_objects/golden/sweep_rbac_1.json")
            }
            "sweep_rbac_2" => {
                include_str!("../../../tests/operator_objects/golden/sweep_rbac_2.json")
            }
            "sweep_rbac_3" => {
                include_str!("../../../tests/operator_objects/golden/sweep_rbac_3.json")
            }
            other => panic!("unknown golden {other}"),
        };
        serde_json::from_str(text).expect("golden is valid JSON")
    }

    fn spec() -> SweepControllerSpec {
        SweepControllerSpec {
            name: "sweep1".to_owned(),
            namespace: "ns".to_owned(),
            sweep_uid: "suid".to_owned(),
            generation: 4,
            epoch: "1700000000".to_owned(),
            image: "img:s".to_owned(),
            image_pull_policy: Some(json!("Always")),
            resource_mode: ResourceMode::Guaranteed,
            pod_template: json!({
                "env": [{"name": "X", "value": "1"}, {"name": "AIPERF_SWEEP_NAME", "value": "no"}],
                "nodeSelector": {"a": "b"},
                "containerSecurityContext": {"capabilities": {"add": ["SYS_ADMIN"]}},
                "podSecurityContext": {"fsGroup": 7},
            }),
            operator_base_url: "http://aiperf-operator.aiperf-system:8081".to_owned(),
            environment: ManifestEnvironment::default(),
        }
    }

    #[test]
    fn sweep_jobset_matches_the_native_golden() {
        let manifest = spec().to_k8s_manifest();
        if std::env::var_os("AIPERF_UPDATE_SWEEP_GOLDEN").as_deref()
            == Some(std::ffi::OsStr::new("1"))
        {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/operator_objects/golden/sweep_jobset.json");
            std::fs::write(
                path,
                format!("{}\n", serde_json::to_string_pretty(&manifest).unwrap()),
            )
            .unwrap();
        }
        assert_eq!(manifest, golden("sweep_jobset"));
    }

    #[test]
    fn sweep_rbac_matches_the_python_goldens() {
        let spec = spec();
        assert_eq!(spec.service_account(), golden("sweep_rbac_0"));
        assert_eq!(spec.role(), golden("sweep_rbac_1"));
        assert_eq!(spec.role_binding(), golden("sweep_rbac_2"));
        assert_eq!(
            spec.staging_secret().expect("valid"),
            golden("sweep_rbac_3")
        );
    }

    #[test]
    fn user_env_merge_preserves_duplicate_order_and_reserves_dataset_credentials() {
        // Pinned Python snapshots names before the extend: both user entries
        // survive in order, and Kubernetes gives the later value precedence.
        let mut spec = spec();
        spec.pod_template = json!({
            "env": [
                {"name": "CUSTOM", "value": "first"},
                {"name": "CUSTOM", "value": "second"},
                {"name": "AIPERF_RESULTS_DIR", "value": "spoof"},
                {"name": "AIPERF_INJECTED_DATASET_URLS", "valueFrom": {"secretKeyRef": {"name": "dataset-auth", "key": "urls"}}},
            ],
        });
        let manifest = spec.to_k8s_manifest();
        let env = manifest["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]
            ["containers"][0]["env"]
            .as_array()
            .expect("env list");
        let customs: Vec<&Value> = env
            .iter()
            .filter(|entry| entry["name"] == json!("CUSTOM"))
            .collect();
        assert_eq!(
            customs,
            vec![
                &json!({"name":"CUSTOM","value":"first"}),
                &json!({"name":"CUSTOM","value":"second"})
            ]
        );
        assert!(
            !env.iter()
                .any(|entry| entry["name"] == "AIPERF_INJECTED_DATASET_URLS"),
            "the sweep controller does not acquire child datasets"
        );
        let mut expected = golden("sweep_jobset")["spec"]["replicatedJobs"][0]["template"]["spec"]
            ["template"]["spec"]["containers"][0]["env"]
            .as_array()
            .unwrap()
            .clone();
        expected.retain(|entry| entry["name"] != "X");
        expected.extend([
            json!({"name":"CUSTOM","value":"first"}),
            json!({"name":"CUSTOM","value":"second"}),
        ]);
        assert_eq!(
            env, &expected,
            "the full merge is pinned to the native base golden plus ordered authored entries"
        );
        assert!(
            !env.iter()
                .any(|entry| entry["name"] == json!("AIPERF_RESULTS_DIR")
                    && entry["value"] == json!("spoof")),
            "a reserved name is never overridden"
        );
    }

    /// The controller and sidecar containers of the built manifest.
    fn manifest_containers(manifest: &Value) -> &Vec<Value> {
        manifest["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
            .as_array()
            .expect("containers list")
    }

    #[test]
    fn pod_template_cannot_override_the_spec_pull_policy() {
        // Admission rejects this unknown field; the renderer must not honor
        // it even when called directly without admission.
        let mut spec = spec();
        spec.image_pull_policy = Some(json!("Always"));
        spec.pod_template = json!({"imagePullPolicy": "Never"});
        let manifest = spec.to_k8s_manifest();
        for container in manifest_containers(&manifest) {
            assert_eq!(container["imagePullPolicy"], json!("Always"));
        }
    }

    #[test]
    fn a_non_string_spec_pull_policy_is_emitted_verbatim() {
        // The same verbatim contract for `spec.imagePullPolicy`.
        let mut spec = spec();
        spec.image_pull_policy = Some(json!({"bad": true}));
        let manifest = spec.to_k8s_manifest();
        let containers = manifest_containers(&manifest);
        assert_eq!(containers[0]["imagePullPolicy"], json!({"bad": true}));
        assert_eq!(containers[1]["imagePullPolicy"], json!({"bad": true}));
    }

    #[test]
    fn pod_template_cannot_supply_a_missing_spec_pull_policy() {
        let mut spec = spec();
        spec.image_pull_policy = None;
        spec.pod_template = json!({"imagePullPolicy": "Never"});
        let manifest = spec.to_k8s_manifest();
        for container in manifest_containers(&manifest) {
            assert!(container.get("imagePullPolicy").is_none());
        }
    }

    #[test]
    fn sweep_container_security_context_filters_all_escalating_overrides() {
        let context = sweep_container_security_context(Some(&json!({
            "capabilities": {"add": ["SYS_ADMIN"]},
            "privileged": true,
            "allowPrivilegeEscalation": true,
            "runAsNonRoot": false,
            "runAsUser": 0,
            "runAsGroup": 0,
        })));
        let mut expected = sweep_container_security_context_baseline();
        expected["capabilities"]["add"] = json!(["SYS_ADMIN"]);
        assert_eq!(context, expected);
    }

    #[test]
    fn sweep_sidecar_receives_the_configured_log_level() {
        let mut spec = spec();
        spec.environment.results_sidecar_log_level = "debug".to_owned();
        let manifest = spec.to_k8s_manifest();
        let sidecar = &manifest_containers(&manifest)[1];
        assert_eq!(sidecar["name"], containers::RESULTS_SIDECAR);
        assert_eq!(
            sidecar["command"],
            json!(["aiperf", "--kube-results-sidecar"])
        );
        let env = sidecar["env"].as_array().unwrap();
        assert!(env.contains(&json!({
            "name": "AIPERF_RESULTS_SIDECAR_LOG_LEVEL", "value": "debug",
        })));
    }
}
