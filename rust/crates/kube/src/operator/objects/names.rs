// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic Kubernetes object-name derivations.
//!
//! Names are stable across reconciliation of the same custom resource. Private
//! immutable bootstrap material additionally includes the resource's UID, so a
//! recreated name cannot alias a kubelet's cached Secret projection.

use aiperf_core::kubernetes_contracts::vocabulary::{is_dns_label, is_dns_subdomain};

use crate::operator::objects::BuildError;

/// Maximum length of a Kubernetes object name (a DNS subdomain).
const MAX_OBJECT_NAME: usize = 253;

/// The JobSet name for an AIPerfJob: `aiperf-<name>`.
///
/// The same spelling names an AIPerfSweep's controller JobSet.
#[must_use]
pub fn jobset_name(cr_name: &str) -> String {
    format!("aiperf-{cr_name}")
}

/// The run-config ConfigMap name: `aiperf-<name>-config`.
#[must_use]
pub fn config_map_name(cr_name: &str) -> String {
    format!("aiperf-{cr_name}-config")
}

/// The benchmark Role name: `aiperf-<name>-role`.
#[must_use]
pub fn role_name(cr_name: &str) -> String {
    format!("aiperf-{cr_name}-role")
}

/// The benchmark RoleBinding name: `aiperf-<name>-binding`.
#[must_use]
#[cfg(any(test, feature = "test-util"))]
pub fn role_binding_name(cr_name: &str) -> String {
    format!("aiperf-{cr_name}-binding")
}

/// Incarnation-specific bootstrap Secret name from the JobSet name and CR UID.
///
/// The caller supplies a DNS-label server UID. Keep the complete UID suffix and
/// truncate only a long JobSet prefix to stay within the Secret name limit.
/// Separate the UID with dots so neither it nor the bootstrap marker lengthens
/// the JobSet's final DNS label beyond 63 bytes.
#[must_use]
pub fn bootstrap_secret_name(jobset_name: &str, incarnation_uid: &str) -> String {
    let suffix = format!(".bootstrap.{incarnation_uid}");
    let prefix: String = jobset_name
        .chars()
        .take(MAX_OBJECT_NAME.saturating_sub(suffix.len()))
        .collect();
    format!("{}{suffix}", prefix.trim_end_matches(['.', '-']))
}

/// The sweep-controller ServiceAccount/Role/RoleBinding name:
/// `aiperf-sweep-controller-<name>`.
#[must_use]
pub fn sweep_rbac_name(sweep_name: &str) -> String {
    format!("aiperf-sweep-controller-{sweep_name}")
}

/// [`sweep_rbac_name`], refused when it exceeds the Kubernetes object-name limit.
///
/// The prefix makes the derived name 24 characters longer than the sweep's own,
/// so a sweep name that is itself a valid 230-253 character object name would
/// otherwise reach the apiserver as an invalid ServiceAccount/Role/RoleBinding
/// name.
///
/// # Errors
///
/// Returns [`BuildError::SweepControllerNameTooLong`] when the derived name
/// exceeds 253 characters.
pub fn checked_sweep_rbac_name(sweep_name: &str) -> Result<String, BuildError> {
    let name = sweep_rbac_name(sweep_name);
    if name.len() > MAX_OBJECT_NAME {
        return Err(BuildError::SweepControllerNameTooLong);
    }
    Ok(name)
}

/// The mutable per-sweep staging Secret name: `aiperf-sweep-<name>-stage`.
///
/// The native sweep controller patches per-child records into this Secret and
/// prunes acknowledged ones, so it is created empty and mutable.
///
/// # Errors
///
/// Returns [`BuildError::StagingSecretNameTooLong`] when the derived name
/// exceeds the 253-character Kubernetes object-name limit.
pub fn sweep_stage_secret_name(sweep_name: &str) -> Result<String, BuildError> {
    let name = format!("aiperf-sweep-{sweep_name}-stage");
    if name.len() > MAX_OBJECT_NAME {
        return Err(BuildError::StagingSecretNameTooLong);
    }
    Ok(name)
}

/// The controller pod hostname's first DNS label: `{jobset}-controller-0-0`.
///
/// This is the whole first label of [`controller_dns_name`]'s result. It must
/// be a single DNS label, so a dotted JobSet name makes it invalid even though
/// the JobSet name itself is a valid DNS subdomain. Callers that need to bound
/// a resource name against the controller address must validate this label,
/// not the first dot-segment of the fully qualified hostname.
#[must_use]
pub fn controller_first_label(jobset_name: &str) -> String {
    format!("{jobset_name}-controller-0-0")
}

/// The controller pod's fully qualified DNS hostname for a JobSet.
///
/// A JobSet with `enableDNSHostnames` creates a headless Service named after
/// the JobSet, and pods get names of the form
/// `{jobset}-{job}-{job-index}-{pod-index}.{jobset}.{namespace}.svc.cluster.local`.
/// The controller replicated job has exactly one replica and one pod, so the
/// indices are always `0-0`.
///
/// Both inputs are validated against the RFC 1123 shapes Kubernetes itself
/// enforces. The returned host is fed straight into HTTP and WebSocket URLs,
/// and `jobset_name` reaches this function from `status.jobSetName` on the
/// AIPerfJob custom resource — a field any principal holding `patch` on
/// `aiperfjobs/status` can write. Without this check a status write could
/// embed a scheme, port, or credential and redirect the operator's own
/// connections to an attacker-controlled host.
///
/// # Errors
///
/// Returns [`BuildError::InvalidJobSetName`] when `jobset_name` is not a DNS
/// 1123 subdomain, or [`BuildError::InvalidNamespace`] when `namespace` is not
/// a DNS 1123 label.
pub fn controller_dns_name(jobset_name: &str, namespace: &str) -> Result<String, BuildError> {
    if !is_dns_subdomain(jobset_name) {
        return Err(BuildError::InvalidJobSetName {
            name: jobset_name.to_owned(),
        });
    }
    if !is_dns_label(namespace) {
        return Err(BuildError::InvalidNamespace {
            namespace: namespace.to_owned(),
        });
    }
    Ok(format!(
        "{}.{jobset_name}.{namespace}.svc.cluster.local",
        controller_first_label(jobset_name)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_derived_from_the_custom_resource_name() {
        assert_eq!(jobset_name("bench"), "aiperf-bench");
        assert_eq!(config_map_name("bench"), "aiperf-bench-config");
        assert_eq!(role_name("bench"), "aiperf-bench-role");
        assert_eq!(role_binding_name("bench"), "aiperf-bench-binding");
        assert_eq!(
            bootstrap_secret_name("aiperf-bench", "uid"),
            "aiperf-bench.bootstrap.uid"
        );
        assert_eq!(sweep_rbac_name("sw"), "aiperf-sweep-controller-sw");
        assert_eq!(
            sweep_stage_secret_name("sw").expect("in range"),
            "aiperf-sweep-sw-stage"
        );
    }

    #[test]
    fn bootstrap_name_preserves_the_uid_with_a_bounded_prefix() {
        let uid = "8f3f6736-8bd3-4fd3-8fc4-1e37c82e79e6";
        let long_jobset = format!(
            "{}.{}.{}.{}",
            "a".repeat(63),
            "a".repeat(63),
            "a".repeat(63),
            "a".repeat(61)
        );
        assert_eq!(long_jobset.len(), MAX_OBJECT_NAME);
        assert!(is_dns_subdomain(&long_jobset));
        let name = bootstrap_secret_name(&long_jobset, uid);
        assert_eq!(name.len(), MAX_OBJECT_NAME);
        assert!(is_dns_subdomain(&name));
        assert!(name.ends_with(uid));
        assert!(is_dns_subdomain(&bootstrap_secret_name(
            &"a".repeat(63),
            uid
        )));
        assert_ne!(name, bootstrap_secret_name(&long_jobset, "other-uid"));
    }

    #[test]
    fn derived_sweep_controller_names_are_bounded_at_the_exact_limits() {
        // 229-character sweep name: `aiperf-sweep-controller-` (24) fills 253.
        let longest_rbac = "a".repeat(MAX_OBJECT_NAME - "aiperf-sweep-controller-".len());
        assert_eq!(
            checked_sweep_rbac_name(&longest_rbac).expect("fits").len(),
            MAX_OBJECT_NAME
        );
        assert_eq!(
            checked_sweep_rbac_name(&format!("{longest_rbac}a")),
            Err(BuildError::SweepControllerNameTooLong)
        );
        // 234-character sweep name: `aiperf-sweep-` + `-stage` (19) fills 253.
        let longest_stage = "a".repeat(MAX_OBJECT_NAME - "aiperf-sweep--stage".len());
        assert_eq!(
            sweep_stage_secret_name(&longest_stage).expect("fits").len(),
            MAX_OBJECT_NAME
        );
        assert_eq!(
            sweep_stage_secret_name(&format!("{longest_stage}a")),
            Err(BuildError::StagingSecretNameTooLong)
        );
        // The names between the two limits are valid sweep names whose
        // controller RBAC name is not: they must be refused, not retried.
        for length in 230..=234 {
            let name = "a".repeat(length);
            assert!(sweep_stage_secret_name(&name).is_ok(), "{length}");
            assert_eq!(
                checked_sweep_rbac_name(&name),
                Err(BuildError::SweepControllerNameTooLong),
                "{length}"
            );
        }
    }

    #[test]
    fn staging_secret_name_is_bounded() {
        let long = "a".repeat(MAX_OBJECT_NAME);
        assert_eq!(
            sweep_stage_secret_name(&long),
            Err(BuildError::StagingSecretNameTooLong)
        );
    }

    #[test]
    fn controller_dns_name_matches_the_jobset_shape() {
        assert_eq!(
            controller_dns_name("aiperf-bench", "ns").expect("valid"),
            "aiperf-bench-controller-0-0.aiperf-bench.ns.svc.cluster.local"
        );
        assert_eq!(
            controller_first_label("aiperf-bench"),
            "aiperf-bench-controller-0-0"
        );
        // The first label is the whole `{jobset}-controller-0-0`; a dotted
        // JobSet name is a valid subdomain but cannot be a single label.
        let dotted = "aiperf-qwen3.32b.perf";
        assert!(is_dns_subdomain(dotted));
        assert!(controller_dns_name(dotted, "ns").is_ok());
        assert!(!is_dns_label(&controller_first_label(dotted)));
    }

    #[test]
    fn controller_dns_name_rejects_a_hostile_status_write() {
        // A scheme or port in either component must not reach a URL.
        assert!(matches!(
            controller_dns_name("http://evil", "ns"),
            Err(BuildError::InvalidJobSetName { .. })
        ));
        assert!(matches!(
            controller_dns_name("aiperf-bench", "ns:8080"),
            Err(BuildError::InvalidNamespace { .. })
        ));
        assert!(matches!(
            controller_dns_name("", "ns"),
            Err(BuildError::InvalidJobSetName { .. })
        ));
        assert!(matches!(
            controller_dns_name("aiperf-bench", ""),
            Err(BuildError::InvalidNamespace { .. })
        ));
    }
}
