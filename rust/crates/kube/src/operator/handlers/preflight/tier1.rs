// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier 1 / Tier 2 blocking pre-flight checks (cluster compat + RBAC).
//!
//! Ports the Python AIPerf operator's `preflight._tier1`, with the shared constants
//! that only this module uses (`MIN_K8S_MAJOR`/`MIN_K8S_MINOR`,
//! `OPERATOR_RBAC_PERMISSIONS`).

use aiperf_core::kubernetes_contracts::vocabulary::{JOBSET_INSTALL_HINT, jobset};
use kube::api::ListParams;

use crate::operator::handlers::preflight::checker::{
    OperatorPreflightChecker, cluster_custom_api, custom_resource,
};
use crate::operator::handlers::preflight::error::PreflightError;
use crate::operator::handlers::preflight::models::{CheckResult, CheckStatus};
use crate::operator::handlers::preflight::utils::check_rbac_access;

/// Minimum supported Kubernetes version.
const MIN_K8S_MAJOR: u128 = 1;
/// See [`MIN_K8S_MAJOR`].
const MIN_K8S_MINOR: u128 = 24;
/// Native sidecar failure isolation requires restartable sidecar support.
const NATIVE_SIDECAR_MIN_K8S_MINOR: u128 = 29;

/// Required RBAC permissions for the operator to manage resources, as
/// `(verb, resource, api_group)`. The order is the
/// contract: the failure message lists missing permissions in this order.
const OPERATOR_RBAC_PERMISSIONS: &[(&str, &str, &str)] = &[
    // Core resources
    ("create", "configmaps", ""),
    ("get", "configmaps", ""),
    ("delete", "configmaps", ""),
    ("create", "roles", "rbac.authorization.k8s.io"),
    ("create", "rolebindings", "rbac.authorization.k8s.io"),
    ("get", "pods", ""),
    ("list", "pods", ""),
    ("get", "pods/log", ""),
    ("create", "events", ""),
    ("patch", "events", ""),
    // JobSet resources
    ("create", "jobsets", jobset::GROUP),
    ("get", "jobsets", jobset::GROUP),
    ("delete", "jobsets", jobset::GROUP),
    ("watch", "jobsets", jobset::GROUP),
    ("get", "jobsets/status", jobset::GROUP),
];

/// Parse a version component by stripping every
/// non-digit (`"28+"` → `"28"`), empty → 0.
fn parse_version_component(value: &str) -> u128 {
    let value = if value.is_empty() { "0" } else { value };
    let digits: String = value.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return 0;
    }
    // CPython's `int` is unbounded; an overflowing digit string compares
    // greater than any supported version, so saturate upward.
    digits.parse::<u128>().unwrap_or(u128::MAX)
}

impl OperatorPreflightChecker<'_> {
    /// Verify the workload's resolved telemetry policy supports this cluster.
    pub async fn check_kubernetes_version(&self) -> Result<CheckResult, PreflightError> {
        let info = self.client.apiserver_version().await?;
        let major = parse_version_component(&info.major);
        let minor = parse_version_component(&info.minor);
        let git_version = if info.git_version.is_empty() {
            "unknown"
        } else {
            info.git_version.as_str()
        };
        let server_metrics_enabled = self.request.server_metrics_enabled;
        let minimum_minor = if server_metrics_enabled {
            NATIVE_SIDECAR_MIN_K8S_MINOR
        } else {
            MIN_K8S_MINOR
        };

        if major > MIN_K8S_MAJOR || (major == MIN_K8S_MAJOR && minor >= minimum_minor) {
            return Ok(CheckResult::new(
                "Kubernetes Version",
                CheckStatus::Pass,
                format!("Kubernetes {git_version} (>= {MIN_K8S_MAJOR}.{minimum_minor} required)"),
            ));
        }
        Ok(CheckResult::new(
            "Kubernetes Version",
            CheckStatus::Fail,
            format!(
                "Kubernetes {git_version} is below minimum {MIN_K8S_MAJOR}.{minimum_minor}. Upgrade your cluster to {MIN_K8S_MAJOR}.{minimum_minor}+{}",
                if server_metrics_enabled {
                    " or set serverMetrics.enabled=false to run without native server-metrics sidecars."
                } else {
                    "."
                }
            ),
        ))
    }

    /// Verify the JobSet CRD is installed.
    pub async fn check_jobset_crd(&self) -> Result<CheckResult, PreflightError> {
        let resource = custom_resource(jobset::GROUP, jobset::VERSION, "JobSet", jobset::PLURAL);
        let api = cluster_custom_api(&self.client, &resource);
        match api
            .list(&ListParams {
                limit: Some(1),
                ..Default::default()
            })
            .await
        {
            Ok(_) => Ok(CheckResult::new(
                "JobSet CRD",
                CheckStatus::Pass,
                format!(
                    "JobSet CRD ({}/{}) installed",
                    jobset::GROUP,
                    jobset::VERSION
                ),
            )),
            Err(error) => {
                let kube::Error::Api(status) = &error else {
                    // The Python catches only `ApiException`; transport
                    // failures propagate to the dispatcher's classification.
                    return Err(error.into());
                };
                if status.code == 404 {
                    return Ok(CheckResult::new(
                        "JobSet CRD",
                        CheckStatus::Fail,
                        format!("JobSet CRD not found. {JOBSET_INSTALL_HINT}"),
                    ));
                }
                let code = if status.code == 0 {
                    "unknown".to_owned()
                } else {
                    status.code.to_string()
                };
                Ok(CheckResult::new(
                    "JobSet CRD",
                    CheckStatus::Fail,
                    format!("Error checking JobSet CRD: HTTP {code}"),
                ))
            }
        }
    }

    /// Verify the operator has all required RBAC permissions.
    ///
    /// Distinguishes explicit denials (FAIL) from transient apiserver errors
    /// (WARN) — see [`check_rbac_access`]. Any per-permission probe error,
    /// of any type, lands in the transient list: the Python catch-all
    /// degrades probe errors to WARN rather than failing the job on an
    /// unanswerable question.
    pub async fn check_rbac_permissions(&self) -> Result<CheckResult, PreflightError> {
        let mut missing: Vec<String> = Vec::new();
        let mut transient: Vec<String> = Vec::new();
        for (verb, resource, group) in OPERATOR_RBAC_PERMISSIONS {
            let display = if group.is_empty() {
                (*resource).to_owned()
            } else {
                format!("{group}/{resource}")
            };
            match check_rbac_access(&self.client, verb, resource, group, self.request.namespace)
                .await
            {
                Ok(true) => {}
                Ok(false) => missing.push(format!("{verb} {display}")),
                Err(error) => {
                    transient.push(format!("{verb} {display} (check failed: {error})"));
                }
            }
        }

        if !missing.is_empty() {
            return Ok(CheckResult::new(
                "RBAC Permissions",
                CheckStatus::Fail,
                format!(
                    "Missing {} RBAC permission(s): {}. Grant permissions in namespace '{}'.",
                    missing.len(),
                    missing.join(", "),
                    self.request.namespace
                ),
            ));
        }
        if !transient.is_empty() {
            return Ok(CheckResult::new(
                "RBAC Permissions",
                CheckStatus::Warn,
                format!(
                    "Could not verify {} permission(s) due to transient apiserver errors: {}",
                    transient.len(),
                    transient.join(", ")
                ),
            ));
        }
        Ok(CheckResult::new(
            "RBAC Permissions",
            CheckStatus::Pass,
            format!(
                "All {} required permissions granted",
                OPERATOR_RBAC_PERMISSIONS.len()
            ),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `re.sub(r"[^0-9]", "", value or "0")`, empty → 0.
    #[test]
    fn version_component_parsing() {
        assert_eq!(parse_version_component("1"), 1);
        assert_eq!(parse_version_component("28+"), 28);
        assert_eq!(parse_version_component(""), 0);
        assert_eq!(parse_version_component("v2"), 2);
        assert_eq!(parse_version_component("x"), 0);
    }

    /// The permission list is ordered and complete.
    #[test]
    fn rbac_permission_list_matches_python() {
        assert_eq!(OPERATOR_RBAC_PERMISSIONS.len(), 15);
        assert_eq!(OPERATOR_RBAC_PERMISSIONS[0], ("create", "configmaps", ""));
        assert_eq!(
            OPERATOR_RBAC_PERMISSIONS[14],
            ("get", "jobsets/status", "jobset.x-k8s.io")
        );
    }
}
