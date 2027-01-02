// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed Kubernetes object builders for the in-cluster AIPerf operator.
//!
//! Every Kubernetes object the operator creates is assembled here from the
//! same deterministic inputs the Python builders consume, so the rendered
//! manifests are equivalent to the Python ones key-for-key and value-for-value.
//! Objects are returned as [`serde_json::Value`] trees rather than typed
//! `k8s-openapi` structs: the wire form is the contract, and a `Value` can be
//! compared directly against a manifest the Python builders produced.
//!
//! The equivalence is *semantic*, not byte-for-byte. Kubernetes treats object
//! members as unordered maps, the goldens in `tests/operator_objects/golden/` are compared as
//! parsed [`serde_json::Value`]s, and nothing hashes or byte-compares a
//! rendered manifest — the only manifest digests in the workspace are over
//! *data* payloads (the run digest, the bootstrap Secret's per-role projection
//! digests) and the eval path's own hand-built cleanup manifest. A key-order
//! difference is therefore invisible to every consumer. Do not read a
//! byte-level guarantee into this module: if a caller ever needs one, the maps
//! below must become insertion-ordered first.
//!
//! Where the orders do differ, and why:
//!
//! * Most maps here are `serde_json::Map`, which is **insertion-ordered in the
//!   operator binary**. `operator::handlers` and `operator::engine`
//!   both declare `serde_json` with the `preserve_order` feature, and Cargo's
//!   feature unification applies that to the whole build. Those builders insert
//!   keys in the same order the Python `dict` literals do, so they serialize
//!   byte-identically.
//! * The exceptions are the maps deliberately built as `BTreeMap`: pod labels
//!   and pod annotations ([`jobset`]), the JobSet metadata labels, and
//!   `PodTemplateConfig`'s `nodeSelector`, `labels` and `annotations`. Those
//!   emit **sorted** keys where Python emits insertion order, so a pod's labels
//!   serialize as `aiperf.nvidia.com/job-id, app, l` here and
//!   `l, app, aiperf.nvidia.com/job-id` there.
//! * The sweep path ([`sweep`]) hand-writes key order for objects the Python
//!   side builds from `kubernetes_asyncio` models, whose serialization order is
//!   the generated client's field-declaration order (alphabetical). An owner
//!   reference is `apiVersion, kind, name, uid, controller, blockOwnerDeletion`
//!   here and `apiVersion, blockOwnerDeletion, controller, kind, name, uid`
//!   there.
//!
//! **Caveat for anyone adding a byte-level assertion:** a test build that
//! does not enable `preserve_order` builds this module *without* it, so
//! `serde_json::Map` is a sorted `BTreeMap` in that build and every map
//! serializes sorted. A byte-exact test written against such a target
//! therefore passes standalone and fails in the operator build. Compare
//! parsed values, or pin the order explicitly.
//!
//! Two object families live here:
//!
//! * the **AIPerfJob** path — the run-config ConfigMap, the controller and
//!   worker-group JobSet, the benchmark Role/RoleBinding, and the per-run
//!   bootstrap Secret ([`jobset`], [`config_map`], [`rbac`], [`secret`]);
//! * the **AIPerfSweep** path — the sweep-controller JobSet, its scoped
//!   ServiceAccount/Role/RoleBinding, and the mutable staging Secret
//!   ([`sweep`]).
//!
//! Namespace ownership is a single `coordination.k8s.io/v1` Lease per watched
//! namespace ([`lease`]), and the preflight capacity check is a pure
//! ResourceQuota arithmetic evaluation ([`resource_quota`]).
//!
//! Determinism is a hard requirement: names are derived from the custom
//! resource name, labels and annotations are inserted in a fixed order, and
//! the pod-security baseline is applied identically to every container.
//!
//! The `tests/operator_objects/golden/*.json` fixtures pin fixed-input expected manifests.
//! `sweep_jobset.json` is a native expectation, not an exact Python capture:
//! its controller command and generation environment binding are native-only.
//! Tests compare the parsed fixtures with Rust-rendered manifests.

pub mod config_map;
pub mod environment;
pub mod jobset;
pub mod jobset_helpers;
pub mod lease;
pub mod names;
pub mod placement;
pub mod rbac;
pub mod resource_quota;
pub mod secret;
pub mod service_account;
pub mod sweep;

pub use environment::ManifestEnvironment;
pub use jobset::AIPerfJobSetSpec;
pub use placement::{PodTemplateConfig, SchedulingConfig};

use thiserror::Error;

/// A manifest could not be built from the supplied inputs.
///
/// Every variant is a deterministic contract violation that a retry cannot
/// fix; messages never echo credential-bearing input.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum BuildError {
    /// A JobSet name was not a valid RFC 1123 DNS subdomain.
    #[error(
        "invalid JobSet name {name:?}: Kubernetes object names are DNS-1123 \
         subdomains of 1-253 characters (lowercase alphanumeric, '-' or '.')"
    )]
    InvalidJobSetName {
        /// The rejected name.
        name: String,
    },
    /// A namespace was not a valid RFC 1123 DNS label.
    #[error(
        "invalid namespace {namespace:?}: Kubernetes namespaces are DNS-1123 \
         labels of 1-63 characters (lowercase alphanumeric or '-')"
    )]
    InvalidNamespace {
        /// The rejected namespace.
        namespace: String,
    },
    /// The final pod volume or mount list is malformed or has duplicate names.
    #[error("pod template volumes/mounts are invalid: {reason}")]
    InvalidPodVolumes {
        /// A static diagnostic that never includes raw authored values.
        reason: &'static str,
    },
    /// Full volume replacement or credential filtering removed required storage.
    #[error(
        "pod template is missing volume {name:?}; extraPodSpec.volumes replaces the entire list, so declare every required mount/cache/bootstrap volume explicitly"
    )]
    MissingPodVolume {
        /// The validated Kubernetes volume name.
        name: String,
    },
    /// An override changed a framework authority volume's source.
    #[error(
        "pod template cannot replace authority volume {name:?}; preserve the generated config/bootstrap source"
    )]
    ReplacedAuthorityVolume {
        /// The framework-owned authority volume name.
        name: String,
    },
    /// A bootstrap volume mount selected both `subPath` and `subPathExpr`.
    #[error("sub_path and sub_path_expr are mutually exclusive")]
    MutuallyExclusiveSubPath,
    /// A derived sweep staging Secret name exceeded the Kubernetes limit.
    ///
    /// The staging name is `aiperf-sweep-<name>-stage`, so a sweep name longer
    /// than 234 characters cannot be provisioned.
    #[error(
        "sweep staging Secret name exceeds the 253-character Kubernetes limit: an \
         AIPerfSweep name longer than 234 characters cannot be provisioned"
    )]
    StagingSecretNameTooLong,
    /// A derived sweep-controller ServiceAccount/Role/RoleBinding name exceeded
    /// the Kubernetes limit.
    ///
    /// The shared name is `aiperf-sweep-controller-<name>`, so a sweep name
    /// longer than 229 characters cannot be provisioned. Every such name is a
    /// valid object name, which is why the apiserver rejects only the derived
    /// one.
    #[error(
        "sweep controller ServiceAccount/Role/RoleBinding name exceeds the \
         253-character Kubernetes limit: an AIPerfSweep name longer than 229 \
         characters cannot be provisioned"
    )]
    SweepControllerNameTooLong,
    /// A required custom-resource name was missing or empty.
    #[error("{kind} metadata.name is required")]
    MissingObjectName {
        /// The custom-resource kind whose name was missing.
        kind: &'static str,
    },
    /// A custom-resource generation was not a positive integer.
    #[error("{kind} metadata.generation must be a positive integer")]
    InvalidGeneration {
        /// The custom-resource kind whose generation was invalid.
        kind: &'static str,
    },
}
