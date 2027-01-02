// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The benchmark Role and RoleBinding for an AIPerfJob.
//!
//! Mirrors the Python AIPerf `RBACSpec`. The rules
//! are the least
//! privilege the native controller needs to read its own AIPerfJob, its pods,
//! its services, and the JobSet it runs under, and to patch its own status.

use aiperf_core::kubernetes_contracts::vocabulary::{cr, jobset, labels};
use serde_json::{Map, Value, json};

/// Specification for the benchmark Role and RoleBinding.
#[derive(Clone, Debug)]
pub struct RbacSpec {
    /// RBAC resource name prefix (the JobSet name, `aiperf-<cr-name>`).
    pub name: String,
    /// Kubernetes namespace.
    pub namespace: String,
    /// Job id for labeling.
    pub job_id: String,
    /// Service account the RoleBinding binds to.
    pub service_account: String,
}

impl RbacSpec {
    /// Build an RBAC spec for an AIPerfJob.
    #[must_use]
    pub fn for_job(cr_name: &str, namespace: &str, service_account: Option<&str>) -> Self {
        Self {
            name: crate::operator::objects::names::jobset_name(cr_name),
            namespace: namespace.to_owned(),
            job_id: cr_name.to_owned(),
            service_account: service_account.unwrap_or("default").to_owned(),
        }
    }

    fn manifest_labels(&self) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert(
            labels::APP_KEY.to_owned(),
            Value::String(labels::APP_VALUE.to_owned()),
        );
        map.insert(
            labels::JOB_ID.to_owned(),
            Value::String(self.job_id.clone()),
        );
        map
    }

    /// The Role name derived from this spec's prefix.
    #[must_use]
    pub fn role_name(&self) -> String {
        format!("{}-role", self.name)
    }

    /// The RoleBinding name derived from this spec's prefix.
    #[must_use]
    pub fn role_binding_name(&self) -> String {
        format!("{}-binding", self.name)
    }

    /// Generate the Role Kubernetes manifest.
    #[must_use]
    pub fn to_role_manifest(&self) -> Value {
        json!({
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "Role",
            "metadata": {
                "name": self.role_name(),
                "namespace": self.namespace,
                "labels": Value::Object(self.manifest_labels()),
            },
            "rules": role_rules(),
        })
    }

    /// Generate the RoleBinding Kubernetes manifest.
    #[must_use]
    pub fn to_role_binding_manifest(&self) -> Value {
        json!({
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "RoleBinding",
            "metadata": {
                "name": self.role_binding_name(),
                "namespace": self.namespace,
                "labels": Value::Object(self.manifest_labels()),
            },
            "subjects": [
                {
                    "kind": "ServiceAccount",
                    "name": self.service_account,
                    "namespace": self.namespace,
                }
            ],
            "roleRef": {
                "kind": "Role",
                "name": self.role_name(),
                "apiGroup": "rbac.authorization.k8s.io",
            },
        })
    }
}

/// The exact policy rules the benchmark Role grants.
#[must_use]
pub fn role_rules() -> Value {
    json!([
        {
            "apiGroups": [cr::GROUP],
            "resources": ["aiperfjobs", "aiperfjobs/status"],
            "verbs": ["get", "list", "watch", "patch"],
        },
        {
            "apiGroups": [""],
            "resources": ["configmaps"],
            "verbs": ["get", "list", "watch"],
        },
        {
            "apiGroups": [""],
            "resources": ["pods", "pods/log"],
            "verbs": ["get", "list", "watch"],
        },
        {
            "apiGroups": [""],
            "resources": ["services", "endpoints"],
            "verbs": ["get", "list", "watch"],
        },
        {
            "apiGroups": [""],
            "resources": ["events"],
            "verbs": ["get", "list", "watch"],
        },
        {
            "apiGroups": ["batch"],
            "resources": ["jobs"],
            "verbs": ["get", "list", "watch"],
        },
        {
            "apiGroups": [jobset::GROUP],
            "resources": ["jobsets"],
            "verbs": ["get", "list", "watch", "patch"],
        },
        {
            "apiGroups": [jobset::GROUP],
            "resources": ["jobsets/status"],
            "verbs": ["get", "list", "watch"],
        },
    ])
}
