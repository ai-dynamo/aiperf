// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure native trusted-role manifests; operator admission/custody precede API effects.

use crate::kube::deployment::contracts::deployment::EvalBootstrap;
use crate::kube::deployment::contracts::materialization::{
    MATERIALIZATION_SCHEMA, MaterializeEvalRequest, MaterializedEvalRole,
};
use crate::kube::deployment::contracts::{ContractError, contract_digest};
use serde_json::{Value, json};

/// Role-Pod custody is retained until exact terminal evidence has been recorded.
pub const ROLE_FINALIZER: &str = "aiperf.nvidia.com/eval-role-custody";
/// Allocation anchor is retained until validated release evidence exists.
pub const ANCHOR_FINALIZER: &str = "aiperf.nvidia.com/eval-allocation-custody";
/// Fixed bootstrap mount, not an author-controlled argument or environment value.
pub const BOOTSTRAP_PATH: &str = "/etc/aiperf-eval/bootstrap.json";
/// Protected durable volume; task Pods never mount this claim.
pub const STATE_PATH: &str = "/var/lib/aiperf-eval";

/// Produces deterministic manifests, never creates namespace/storage/RBAC/Secrets.
pub fn materialize_role(
    request: &MaterializeEvalRequest,
) -> Result<MaterializedEvalRole, ContractError> {
    let bootstrap = request.bootstrap()?;
    if bootstrap.slot.controller_image.platform.os != "linux" {
        return Err(ContractError::Input);
    }
    if bootstrap.spec.cancel {
        return Err(ContractError::Mutation);
    }
    let uid_digest = contract_digest(&bootstrap.eval.uid)?;
    let role = "controller";
    let prefix = format!("ae-{}", &uid_digest[..16]);
    let role_name = format!("{prefix}-{role}-{}", bootstrap.writer_epoch);
    let bootstrap_name = format!("{prefix}-bootstrap-{}", bootstrap.writer_epoch);
    let bootstrap_sha256 = contract_digest(&bootstrap)?;
    let mut metadata = json!({
        "name": role_name, "namespace": bootstrap.slot.control_namespace.name,
        "labels": {"app.kubernetes.io/name":"aiperf-eval", "aiperf.nvidia.com/eval-identity": &uid_digest[..32], "aiperf.nvidia.com/eval-role":role},
        "annotations": {
            "aiperf.nvidia.com/eval-uid":bootstrap.eval.uid,
            "aiperf.nvidia.com/eval-spec-sha256":bootstrap.spec_sha256,
            "aiperf.nvidia.com/eval-slot-sha256":bootstrap.spec.runtime.slot.sha256,
            "aiperf.nvidia.com/eval-writer-epoch":bootstrap.writer_epoch.to_string(),
            "aiperf.nvidia.com/eval-bootstrap-sha256":bootstrap_sha256,
        },
    });
    metadata["finalizers"] = json!([ROLE_FINALIZER]);
    let role_pod = json!({
        "apiVersion":"v1", "kind":"Pod", "metadata":metadata,
        "spec": pod_spec(&bootstrap, &bootstrap_name),
    });
    let mut bootstrap_metadata = metadata.clone();
    bootstrap_metadata["name"] = json!(bootstrap_name);
    bootstrap_metadata
        .as_object_mut()
        .ok_or(ContractError::Input)?
        .remove("finalizers");
    let bootstrap_config_map = json!({
        "apiVersion":"v1", "kind":"ConfigMap", "metadata":bootstrap_metadata,
        "immutable":true,
        "data":{"bootstrap.json":serde_json::to_string(&bootstrap).map_err(|_| ContractError::Input)?},
    });
    let mut lease_metadata = bootstrap_metadata.clone();
    lease_metadata["name"] = json!(bootstrap.slot.lease_name);
    let lease = json!({"apiVersion":"coordination.k8s.io/v1", "kind":"Lease", "metadata":lease_metadata, "spec":{}});
    let mut anchor_metadata = metadata;
    anchor_metadata["name"] = json!(format!("{prefix}-anchor"));
    anchor_metadata["namespace"] = json!(bootstrap.slot.workload_namespace.name);
    anchor_metadata["finalizers"] = json!([ANCHOR_FINALIZER]);
    // The workload anchor identifies the allocation independently of the
    // controller Pod and bootstrap objects.
    for key in [
        "aiperf.nvidia.com/eval-writer-epoch",
        "aiperf.nvidia.com/eval-bootstrap-sha256",
    ] {
        anchor_metadata["annotations"]
            .as_object_mut()
            .ok_or(ContractError::Input)?
            .remove(key);
    }
    anchor_metadata["labels"]
        .as_object_mut()
        .ok_or(ContractError::Input)?
        .remove("aiperf.nvidia.com/eval-role");
    let workload_anchor = json!({"apiVersion":"v1", "kind":"ConfigMap", "metadata":anchor_metadata, "immutable":true,"data":{"evalUid":bootstrap.eval.uid,"specSha256":bootstrap.spec_sha256,"slotSha256":bootstrap.spec.runtime.slot.sha256}});
    Ok(MaterializedEvalRole {
        schema: MATERIALIZATION_SCHEMA.into(),
        role_intent_sha256: contract_digest(&role_pod)?,
        bootstrap,
        bootstrap_config_map,
        role_pod,
        lease,
        workload_anchor,
        bootstrap_sha256,
    })
}

fn pod_spec(bootstrap: &EvalBootstrap, bootstrap_name: &str) -> Value {
    let slot = &bootstrap.slot;
    let account = &slot.controller_service_account;
    let mut volumes = vec![
        json!({"name":"bootstrap","configMap":{"name":bootstrap_name,"defaultMode":292}}),
        json!({"name":"state","persistentVolumeClaim":{"claimName":slot.pvc.name}}),
        json!({"name":"tmp","emptyDir":{}}),
        json!({"name":"api-token","projected":{"defaultMode":292,"sources":[
            {"serviceAccountToken":{"path":"token","expirationSeconds":600}},
            {"configMap":{"name":"kube-root-ca.crt","items":[{"key":"ca.crt","path":"ca.crt"}]}},
            {"downwardAPI":{"items":[{"path":"namespace","fieldRef":{"fieldPath":"metadata.namespace"}}]}}
        ]}}),
        json!({"name":"results-token","projected":{"defaultMode":292,"sources":[{"serviceAccountToken":{"path":"token","audience":slot.results.audience,"expirationSeconds":600}}]}}),
    ];
    let mut mounts = vec![
        json!({"name":"bootstrap","mountPath":"/etc/aiperf-eval","readOnly":true}),
        json!({"name":"state","mountPath":STATE_PATH}),
        json!({"name":"tmp","mountPath":"/tmp"}),
        json!({"name":"api-token","mountPath":"/var/run/secrets/kubernetes.io/serviceaccount","readOnly":true}),
        json!({"name":"results-token","mountPath":"/var/run/aiperf-eval/results-token","readOnly":true}),
    ];
    if !bootstrap.spec.credentials.is_empty() {
        // Values are files, not ambient environment. A selected model key must
        // not override API endpoints, proxy settings, role identity or config.
        let sources = bootstrap.spec.credentials.iter().enumerate().map(|(index, binding)| {
            json!({"secret":{"name":binding.secret_name,"items":[{"key":binding.secret_key,"path":index.to_string()}]}})
        }).collect::<Vec<_>>();
        volumes.push(
            json!({"name":"model-credentials","projected":{"defaultMode":288,"sources":sources}}),
        );
        mounts.push(json!({"name":"model-credentials","mountPath":"/var/run/aiperf-eval/model-credentials","readOnly":true}));
    }
    if !bootstrap.spec.task_environment.is_empty() {
        // Task-phase values are ordinal projected files, never controller
        // process environment: an `LD_PRELOAD`-class name must not alter the
        // trusted writer. The trusted engine resolves authored templates from
        // these files; task Pods never receive control credentials.
        let sources = bootstrap.spec.task_environment.iter().enumerate().map(|(index, binding)| {
            json!({"secret":{"name":binding.secret_name,"items":[{"key":binding.secret_key,"path":format!("value-{index:04}")}]}})
        }).collect::<Vec<_>>();
        volumes.push(
            json!({"name":"task-environment","projected":{"defaultMode":288,"sources":sources}}),
        );
        mounts.push(json!({"name":"task-environment","mountPath":"/etc/aiperf-eval/task-environment","readOnly":true}));
    }
    if let Some(access) = &bootstrap.spec.registry_access {
        let mut sources = Vec::new();
        for (reference, path) in [(&access.credentials, "0"), (&access.ca, "1")] {
            if let Some(reference) = reference {
                sources.push(json!({"secret":{
                    "name":reference.secret_name,
                    "items":[{"key":reference.secret_key,"path":path}]
                }}));
            }
        }
        volumes.push(
            json!({"name":"registry-access","projected":{"defaultMode":288,"sources":sources}}),
        );
        mounts.push(json!({"name":"registry-access","mountPath":"/var/run/aiperf-eval/registry-access","readOnly":true}));
    }
    let resources = &bootstrap.spec.execution.controller_resources;
    // The observation gate propagates only when the operator itself has it
    // (the chart wires it onto the operator container; the materializer runs
    // as its subprocess). Without it the controller's bridge is never
    // constructed — the variable stays absent, fail-closed.
    let mut env = vec![
        json!({"name":"AIPERF_EVAL_POD_NAME","valueFrom":{"fieldRef":{"fieldPath":"metadata.name"}}}),
        json!({"name":"AIPERF_EVAL_POD_UID","valueFrom":{"fieldRef":{"fieldPath":"metadata.uid"}}}),
    ];
    if std::env::var(crate::kube::deployment::results::OBSERVE_ENABLED_ENV)
        .ok()
        .as_deref()
        == Some("1")
    {
        env.push(
            json!({"name": crate::kube::deployment::results::OBSERVE_ENABLED_ENV, "value": "1"}),
        );
    }
    json!({
        "restartPolicy":"Never", "serviceAccountName":account,
        "automountServiceAccountToken":false, "shareProcessNamespace":false,
        "terminationGracePeriodSeconds":90,
        "nodeSelector":{"kubernetes.io/os":"linux","kubernetes.io/arch":slot.controller_image.platform.architecture},
        "securityContext":{"runAsNonRoot":true,"runAsUser":1000,"runAsGroup":1000,"fsGroup":1000},
        "containers":[{
            "name":"controller",
            "image":format!("{}@{}", slot.controller_image.repository, slot.controller_image.manifest_digest),
            "imagePullPolicy":"IfNotPresent", "command":["aiperf","--kube-eval-controller"],
            "env":env,
            "resources":{"requests":{"cpu":format!("{}m",resources.cpu_millis),"memory":resources.memory_bytes.to_string()},"limits":{"cpu":format!("{}m",resources.cpu_millis),"memory":resources.memory_bytes.to_string()}},
            "securityContext":{"allowPrivilegeEscalation":false,"readOnlyRootFilesystem":true,"capabilities":{"drop":["ALL"]}},
            "volumeMounts":mounts,
        }], "volumes":volumes,
    })
}
