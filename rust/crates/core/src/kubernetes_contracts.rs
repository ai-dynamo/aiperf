// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! External Kubernetes contracts shared by native AIPerf processes.

use std::collections::BTreeMap;

use crate::cpython_compat::repr::python_int_truthiness;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

pub mod diagnostics;
pub mod inline_records;
pub mod lax;
pub mod operator_resources;
pub mod quantity;
pub mod quota;
pub mod status;
pub mod vocabulary;

use crate::model::exchange::diagnostics::{
    self as field_diagnostics, DiagnosticCode, RejectionDiagnostic,
};
use inline_records::{InlineRecords, InlineRecordsError};

/// Kubernetes API group/version carried by every AIPerf custom resource.
pub const API_VERSION: &str = "aiperf.nvidia.com/v1alpha1";

/// Whether any integer in `value` falls outside the SIGNED 64-bit domain the
/// Kubernetes typed/unstructured envelope applies.
///
/// k8s apimachinery decodes integers through `i64`, then `f64`, never `u64`,
/// so an identifier above `i64::MAX` narrows at the apiserver storage boundary
/// and silently collapses distinct ids. The submitting client holds the `u64`
/// exactly, so this refuses the document before any cluster contact.
///
/// The Config-v2 tree has the same predicate over its own value type
/// (`ConfigYamlValue::contains_int_beyond_i64`), which also covers an integer
/// wider than 64 bits; a `serde_json::Value` cannot hold that.
pub fn contains_int_beyond_i64(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_u64().is_some_and(|value| value > i64::MAX as u64),
        Value::Array(values) => values.iter().any(contains_int_beyond_i64),
        Value::Object(fields) => fields.values().any(contains_int_beyond_i64),
        _ => false,
    }
}

/// Contract decode and envelope-validation failures.
///
/// `Debug` is hand-written, not derived, and none of the three variants that
/// wrap a lower-level decode/encode error (`Decode`, `DecodeYaml`, `Encode`)
/// participate in [`std::error::Error::source`]. Both of `serde_json::Error`
/// and `serde_yaml::Error`'s `Display` can embed the offending value (the
/// whole reason [`KubernetesContractError::diagnostic`] exists instead of
/// ever showing a caller this type's own message), and
/// `serde_path_to_error::Error`/`Path` additionally derive plain `Debug`,
/// which dumps every path segment -- including an authored map key -- and
/// the wrapped `serde_json::Error`'s own `Debug`. `anyhow::Error`'s
/// alternate `{:#?}` formatting delegates straight to a chain's root cause's
/// raw `Debug`, bypassing every `Display`-based scrub
/// (`aiperf_workloads::resolve::options::config::template`'s `scrub_error_with`
/// hit exactly this with `ConfigV2DocumentDecodeError`, the analogous type there). `Display`
/// itself stays rich and unredacted here too -- only a caller that has
/// independently established it is showing the value to the person who
/// authored it (a local, trusted CLI command against their own file) may
/// call it; every Kubernetes-admission-boundary caller must go through
/// [`KubernetesContractError::diagnostic`] instead.
#[derive(Error)]
pub enum KubernetesContractError {
    /// The input was not valid JSON for the requested contract, or a value at
    /// a located field failed the contract's typed shape. Carries the
    /// decode-time field location so a caller can build a
    /// [`field_diagnostics::RejectionDiagnostic`] without reflecting the offending
    /// value (see [`KubernetesContractError::diagnostic`]).
    #[error("invalid Kubernetes contract at `{}`: {}", .0.path(), .0.inner())]
    Decode(serde_path_to_error::Error<serde_json::Error>),
    /// The input was not valid YAML for the requested contract.
    #[error("invalid Kubernetes YAML contract: {0}")]
    DecodeYaml(serde_yaml::Error),
    /// A validated, already-typed resource failed to re-encode. Not expected
    /// in practice; kept distinct from [`Self::Decode`] so that variant can
    /// carry path-tracked deserialize errors instead of bare `serde_json`
    /// ones.
    #[error("failed to encode Kubernetes contract: {0}")]
    Encode(serde_json::Error),
    /// A resource declared the wrong API version.
    #[error("expected apiVersion `{expected}`, got `{actual}`")]
    UnexpectedApiVersion {
        /// Expected stable API version.
        expected: &'static str,
        /// Received API version.
        actual: String,
    },
    /// A resource declared the wrong Kubernetes kind.
    #[error("expected kind `{expected}`, got `{actual}`")]
    UnexpectedKind {
        /// Expected stable Kubernetes kind.
        expected: &'static str,
        /// Received Kubernetes kind.
        actual: String,
    },
    /// The resource kind conflicts with its typed deployment wrapper.
    #[error("invalid Kubernetes resource spec at `{path}`: {message}")]
    InvalidSpec {
        /// Field location of the violation.
        path: &'static str,
        /// Closed-set error kind.
        code: DiagnosticCode,
        /// Static, non-interpolated explanation.
        message: &'static str,
    },
}

impl std::fmt::Debug for KubernetesContractError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Deliberately reveals only the variant name -- see the type's doc
        // comment. `InvalidSpec`'s fields are all `&'static str`/closed-enum
        // (schema vocabulary this crate wrote itself, never authored), so
        // printing those specifically would be safe, but keeping this
        // uniform across every variant means adding a field to any other
        // variant later can never silently reintroduce a leak here.
        let name = match self {
            Self::Decode(_) => "Decode",
            Self::DecodeYaml(_) => "DecodeYaml",
            Self::Encode(_) => "Encode",
            Self::UnexpectedApiVersion { .. } => "UnexpectedApiVersion",
            Self::UnexpectedKind { .. } => "UnexpectedKind",
            Self::InvalidSpec { .. } => "InvalidSpec",
        };
        formatter
            .debug_struct(&format!("KubernetesContractError::{name}"))
            .finish_non_exhaustive()
    }
}

impl KubernetesContractError {
    /// Build the closed, value-free rejection diagnostic for this error.
    ///
    /// `is_open_map_field` identifies field names whose children are
    /// entirely tenant-authored (header maps, template variables, ...), so
    /// their key text is redacted even though it appears at a struct-field
    /// position in the decoded shape; see
    /// [`field_diagnostics::redacted_path_string`]. Callers that have no such
    /// fields to redact (the envelope contract decoded here carries none)
    /// can pass `|_| false`.
    #[must_use]
    pub fn diagnostic(&self, is_open_map_field: impl Fn(&str) -> bool) -> RejectionDiagnostic {
        match self {
            Self::Decode(error) => {
                field_diagnostics::diagnostic_from_path_error(error, is_open_map_field)
            }
            Self::DecodeYaml(_) | Self::Encode(_) => {
                RejectionDiagnostic::new(String::new(), DiagnosticCode::Invalid)
            }
            Self::UnexpectedApiVersion { .. } => RejectionDiagnostic::with_static_message(
                "apiVersion",
                DiagnosticCode::Unsupported,
                "unexpected apiVersion",
            ),
            Self::UnexpectedKind { .. } => RejectionDiagnostic::with_static_message(
                "kind",
                DiagnosticCode::Unsupported,
                "unexpected kind",
            ),
            Self::InvalidSpec {
                path,
                code,
                message,
            } => RejectionDiagnostic::with_static_message(*path, *code, message),
        }
    }
}

/// The metadata subset owned by an AIPerf resource contract.
///
/// Kubernetes itself may add metadata keys (UID, generation, managed fields),
/// which are retained verbatim rather than being silently lost on a read/write
/// reconciliation cycle.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct ObjectMeta {
    /// Stable Kubernetes object name.
    pub name: String,
    /// Namespace when the object has been namespaced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    /// User and controller labels.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub labels: BTreeMap<String, String>,
    /// User and controller annotations.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub annotations: BTreeMap<String, String>,
    /// Kubernetes-managed metadata retained for byte-compatible round trips.
    #[serde(default, flatten, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, Value>,
}

/// Disposition of a sweep when one child benchmark fails.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OnChildFailure {
    /// A failed child becomes a status entry; the sweep advances.
    #[default]
    Continue,
    /// Any genuine child failure terminates the sweep with phase `Failed`.
    Abort,
}

/// `spec.failurePolicy` on AIPerfSweep.
///
/// Mirrors the Python operator's `FailurePolicy` (`extra="forbid"`,
/// `onChildFailure` defaulting to `continue`, `maxFailures >= 0` defaulting
/// to `0` = unbounded). Like the oracle's `BaseConfig` (`populate_by_name`
/// with no `strict=True`), both camelCase and snake_case spellings decode,
/// and `maxFailures` coerces lax scalars (see the crate-level `lax` module).
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FailurePolicy {
    /// Whether one genuine child failure aborts the sweep.
    #[serde(default, alias = "on_child_failure")]
    pub on_child_failure: OnChildFailure,
    /// Hard failure budget for the whole sweep; `0` is unbounded.
    #[serde(default, deserialize_with = "lax::lax_u64", alias = "max_failures")]
    pub max_failures: u64,
}

impl FailurePolicy {
    /// True once genuine (non-cancelled) child failures exhaust this policy,
    /// so the sweep must stop scheduling further children.
    #[must_use]
    pub fn threshold_exceeded(&self, failed: u64) -> bool {
        match self.on_child_failure {
            OnChildFailure::Abort if failed > 0 => true,
            _ => self.max_failures > 0 && failed >= self.max_failures,
        }
    }

    /// Resolve a terminal sweep phase from child outcome counts.
    ///
    /// `failed` counts only genuine failures; out-of-band cancelled children
    /// are passed separately via `cancelled` and never consume the budget.
    #[must_use]
    pub fn resolve_terminal_phase(
        &self,
        completed: u64,
        failed: u64,
        cancelled: u64,
        cancel_requested: bool,
    ) -> &'static str {
        if cancel_requested {
            return "Cancelled";
        }
        if failed == 0 {
            if cancelled > 0 && completed == 0 {
                return "Cancelled";
            }
            return "Succeeded";
        }
        if self.max_failures > 0 && failed >= self.max_failures {
            return "Failed";
        }
        if completed == 0 {
            return "Failed";
        }
        if self.on_child_failure == OnChildFailure::Abort {
            return "Failed";
        }
        "PartiallyFailed"
    }
}

/// Typed deployment wrapper for a single benchmark CR.
///
/// Scalar leaves decode with the oracle's pydantic-lax coercion and every
/// key also accepts its snake_case spelling, matching the oracle's
/// `BaseConfig` (`alias_generator=to_camel`, `populate_by_name=True`, no
/// `strict=True`); see the crate-level `lax` module. Unknown keys stay rejected
/// (`extra="forbid"` parity).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AIPerfJobSpec {
    /// Image selected for the private native roles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Kubernetes image pull policy.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "image_pull_policy"
    )]
    pub image_pull_policy: Option<String>,
    /// CPU/memory QoS policy for benchmark pods.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "resource_mode"
    )]
    pub resource_mode: Option<String>,
    /// Maximum native connections assigned to one worker.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_u32",
        alias = "connections_per_worker"
    )]
    pub connections_per_worker: Option<u32>,
    /// End-to-end benchmark timeout in seconds.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_f64",
        alias = "timeout_seconds"
    )]
    pub timeout_seconds: Option<f64>,
    /// Kubernetes workload TTL after completion.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_u32",
        alias = "ttl_seconds_after_finished"
    )]
    pub ttl_seconds_after_finished: Option<u32>,
    /// Retention policy for completed result archives.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_u32",
        alias = "results_ttl_days"
    )]
    pub results_ttl_days: Option<u32>,
    /// Preserve failed pod trials for diagnostics.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_bool",
        alias = "keep_failed_pods"
    )]
    pub keep_failed_pods: Option<bool>,
    /// The sole mutable core-spec control.
    #[serde(default, deserialize_with = "lax::lax_bool")]
    pub cancel: bool,
    /// Kubernetes pod-level deployment declarations.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "pod_template"
    )]
    pub pod_template: Option<Value>,
    /// Kueue scheduling declarations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduling: Option<Value>,
    /// Config-v2 envelope version.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "schema_version"
    )]
    pub schema_version: Option<String>,
    /// Config-v2 envelope `runtime` section. Both CRDs advertise this
    /// envelope placement beside `benchmark.runtime` and the materializer
    /// accepts either placement, folding the envelope section under
    /// `benchmark.runtime`. The typed wrapper must carry it or admission
    /// and decode disagree (the apiserver keeps it; the strict decode would
    /// reject the admitted CR).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<Value>,
    /// Source-neutral Config-v2 benchmark authoring payload.
    pub benchmark: Value,
    /// Closed Kubernetes-only carriage for one inline file-dataset records
    /// source whose exact text cannot ride the 64-bit `benchmark` domain.
    /// Never a local Config-v2 option and never authored on sweeps; the
    /// carried text and digest stay out of `Debug` (see [`InlineRecords`]).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "inline_records"
    )]
    pub inline_records: Option<InlineRecords>,
    /// Sweep declaration when the admitted CR carries one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep: Option<Value>,
    /// Config-v2 multi-run declaration.
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "multi_run")]
    pub multi_run: Option<Value>,
    /// Optional plot declaration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plot: Option<Value>,
    /// Config-v2 template variables.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variables: Option<Value>,
    /// Deterministic authored random seed.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_u64",
        alias = "random_seed"
    )]
    pub random_seed: Option<u64>,
    /// Suppress sweep table output.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_bool",
        alias = "no_sweep_table"
    )]
    pub no_sweep_table: Option<bool>,
    /// Skip endpoint connectivity probing.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_bool",
        alias = "skip_endpoint_check"
    )]
    pub skip_endpoint_check: Option<bool>,
}

/// One host-resolved dataset pin carried into a sweep child.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DatasetPin {
    /// Canonical typed dataset index within this variation.
    pub dataset_index: u32,
    /// Public, credential-free pinned reference; HTTP(S) may carry a 64-hex
    /// SHA-256 fragment, while Hugging Face uses its revision.
    pub path: String,
    /// Resolved dataset format, applied only when the child did not author one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Manifest block_size default; an authored child value wins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_size: Option<u64>,
    /// Whether the resolved first record passed fixed-schedule timing validation.
    #[serde(default)]
    pub timing_validated: bool,
}

/// All resolved pins for one static sweep variation.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DatasetPinVariation {
    /// Zero-based variation index in the materialized coordinate list.
    pub variation_index: u32,
    /// Indexed pins for this variation; duplicate targets are rejected.
    pub datasets: Vec<DatasetPin>,
}

/// Typed deployment wrapper for a sweep CR.
///
/// Scalar leaves decode with the oracle's pydantic-lax coercion and every
/// key also accepts its snake_case spelling, matching the oracle's
/// `BaseConfig` (`alias_generator=to_camel`, `populate_by_name=True`, no
/// `strict=True`); see the crate-level `lax` module. Unknown keys stay rejected
/// (`extra="forbid"` parity).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AIPerfSweepSpec {
    /// Image selected for the private native roles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Kubernetes image pull policy.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "image_pull_policy"
    )]
    pub image_pull_policy: Option<String>,
    /// CPU/memory QoS policy for benchmark pods.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "resource_mode"
    )]
    pub resource_mode: Option<String>,
    /// Maximum native connections assigned to one worker.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_u32",
        alias = "connections_per_worker"
    )]
    pub connections_per_worker: Option<u32>,
    /// End-to-end benchmark timeout in seconds.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_f64",
        alias = "timeout_seconds"
    )]
    pub timeout_seconds: Option<f64>,
    /// Kubernetes workload TTL after completion.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_u32",
        alias = "ttl_seconds_after_finished"
    )]
    pub ttl_seconds_after_finished: Option<u32>,
    /// Retention policy for completed result archives.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_u32",
        alias = "results_ttl_days"
    )]
    pub results_ttl_days: Option<u32>,
    /// Preserve failed pod trials for diagnostics.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_bool",
        alias = "keep_failed_pods"
    )]
    pub keep_failed_pods: Option<bool>,
    /// The sole mutable core-spec control.
    #[serde(default, deserialize_with = "lax::lax_bool")]
    pub cancel: bool,
    /// Kubernetes pod-level deployment declarations.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "pod_template"
    )]
    pub pod_template: Option<Value>,
    /// Kueue scheduling declarations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduling: Option<Value>,
    /// Config-v2 envelope version.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "schema_version"
    )]
    pub schema_version: Option<String>,
    /// Config-v2 envelope `runtime` section. Both CRDs advertise this
    /// envelope placement beside `benchmark.runtime` and the materializer
    /// accepts either placement, folding the envelope section under
    /// `benchmark.runtime`. The typed wrapper must carry it or admission
    /// and decode disagree (the apiserver keeps it; the strict decode would
    /// reject the admitted CR).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<Value>,
    /// Source-neutral Config-v2 benchmark authoring payload.
    pub benchmark: Value,
    /// Source-neutral static or dynamic sweep declaration.
    pub sweep: Value,
    /// Config-v2 multi-run declaration.
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "multi_run")]
    pub multi_run: Option<Value>,
    /// Optional plot declaration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plot: Option<Value>,
    /// Config-v2 template variables.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variables: Option<Value>,
    /// Deterministic authored random seed.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_u64",
        alias = "random_seed"
    )]
    pub random_seed: Option<u64>,
    /// Suppress sweep table output.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_bool",
        alias = "no_sweep_table"
    )]
    pub no_sweep_table: Option<bool>,
    /// Skip endpoint connectivity probing.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lax::lax_opt_bool",
        alias = "skip_endpoint_check"
    )]
    pub skip_endpoint_check: Option<bool>,
    /// Sweep failure policy.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "failure_policy"
    )]
    pub failure_policy: Option<FailurePolicy>,
    /// Credential-free host-resolved pins applied to each static coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_pins: Option<Vec<DatasetPinVariation>>,
    /// Per-child metadata declarations.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "child_metadata"
    )]
    pub child_metadata: Option<Value>,
}

/// Stable `aiperf.nvidia.com/v1alpha1` AIPerfJob wire object.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AIPerfJob {
    /// Stable custom-resource group/version.
    pub api_version: String,
    /// Stable custom-resource kind.
    pub kind: String,
    /// Kubernetes object metadata.
    pub metadata: ObjectMeta,
    /// Typed Kubernetes wrapper plus authored benchmark tree.
    pub spec: AIPerfJobSpec,
    /// Status is server-owned and retained during a round trip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<Value>,
}

/// Stable `aiperf.nvidia.com/v1alpha1` AIPerfSweep wire object.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AIPerfSweep {
    /// Stable custom-resource group/version.
    pub api_version: String,
    /// Stable custom-resource kind.
    pub kind: String,
    /// Kubernetes object metadata.
    pub metadata: ObjectMeta,
    /// Typed Kubernetes wrapper plus authored benchmark/sweep trees.
    pub spec: AIPerfSweepSpec,
    /// Status is server-owned and retained during a round trip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<Value>,
}

/// Decode one JSON contract with a field-tracked error, so a rejection can
/// report *where* it happened without needing to reflect the offending
/// value's text into a plain [`serde_json::Error`] message.
fn decode_json<T: for<'de> Deserialize<'de>>(bytes: &[u8]) -> Result<T, KubernetesContractError> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    serde_path_to_error::deserialize(&mut deserializer).map_err(KubernetesContractError::Decode)
}

impl AIPerfJob {
    /// Decode and validate the outer AIPerfJob wire identity.
    pub fn decode(bytes: &[u8]) -> Result<Self, KubernetesContractError> {
        let resource: Self = decode_json(bytes)?;
        validate_identity(&resource.api_version, &resource.kind, "AIPerfJob")?;
        validate_job_spec(&resource.spec)?;
        Ok(resource)
    }

    /// Decode YAML using the same strict external wire model as JSON.
    pub fn decode_yaml(source: &str) -> Result<Self, KubernetesContractError> {
        let resource: Self =
            serde_yaml::from_str(source).map_err(KubernetesContractError::DecodeYaml)?;
        validate_identity(&resource.api_version, &resource.kind, "AIPerfJob")?;
        validate_job_spec(&resource.spec)?;
        Ok(resource)
    }

    /// Encode this resource with Kubernetes camelCase field spellings.
    pub fn encode(&self) -> Result<Vec<u8>, KubernetesContractError> {
        validate_identity(&self.api_version, &self.kind, "AIPerfJob")?;
        validate_job_spec(&self.spec)?;
        serde_json::to_vec(self).map_err(KubernetesContractError::Encode)
    }
}

impl AIPerfSweep {
    /// Decode and validate the outer AIPerfSweep wire identity.
    pub fn decode(bytes: &[u8]) -> Result<Self, KubernetesContractError> {
        let resource: Self = decode_json(bytes)?;
        validate_identity(&resource.api_version, &resource.kind, "AIPerfSweep")?;
        validate_sweep_spec(&resource.spec)?;
        Ok(resource)
    }

    /// Decode YAML using the same strict external wire model as JSON.
    pub fn decode_yaml(source: &str) -> Result<Self, KubernetesContractError> {
        let resource: Self =
            serde_yaml::from_str(source).map_err(KubernetesContractError::DecodeYaml)?;
        validate_identity(&resource.api_version, &resource.kind, "AIPerfSweep")?;
        validate_sweep_spec(&resource.spec)?;
        Ok(resource)
    }

    /// Encode this resource with Kubernetes camelCase field spellings.
    pub fn encode(&self) -> Result<Vec<u8>, KubernetesContractError> {
        validate_identity(&self.api_version, &self.kind, "AIPerfSweep")?;
        validate_sweep_spec(&self.spec)?;
        serde_json::to_vec(self).map_err(KubernetesContractError::Encode)
    }
}

fn validate_identity(
    api_version: &str,
    kind: &str,
    expected_kind: &'static str,
) -> Result<(), KubernetesContractError> {
    if api_version != API_VERSION {
        return Err(KubernetesContractError::UnexpectedApiVersion {
            expected: API_VERSION,
            actual: api_version.to_owned(),
        });
    }
    if kind != expected_kind {
        return Err(KubernetesContractError::UnexpectedKind {
            expected: expected_kind,
            actual: kind.to_owned(),
        });
    }
    Ok(())
}

/// Closed field set of the oracle's `PodTemplateConfig` (`extra="forbid"`).
///
/// The oracle's `alias_generator=to_camel` with `populate_by_name=True` also
/// accepts every field under its snake_case name, and refuses a key given under
/// both spellings; [`to_camel`] normalizes the spellings before this set is
/// consulted.
const POD_TEMPLATE_KEYS: [&str; 23] = [
    "env",
    "volumes",
    "volumeMounts",
    "nodeSelector",
    "tolerations",
    "affinity",
    "annotations",
    "labels",
    "imagePullSecrets",
    "serviceAccountName",
    "containerSecurityContext",
    "shareProcessNamespace",
    "priorityClassName",
    "runtimeClassName",
    "schedulerName",
    "topologySpreadConstraints",
    "hostAliases",
    "dnsPolicy",
    "dnsConfig",
    "terminationGracePeriodSeconds",
    "podSecurityContext",
    "initContainers",
    "extraPodSpec",
];

/// Closed field set of the oracle's `SchedulingConfig` (`extra="forbid"`).
const SCHEDULING_KEYS: [&str; 2] = ["queueName", "priorityClass"];

/// The oracle's `podTemplate.dnsPolicy` `Literal` domain (case-sensitive).
const DNS_POLICIES: [&str; 4] = ["ClusterFirst", "ClusterFirstWithHostNet", "Default", "None"];

/// `PodSpec` keys the oracle's `extraPodSpec` validator refuses, because a raw
/// override of them would defeat the hardened pod baseline.
const DENIED_EXTRA_POD_SPEC_KEYS: [&str; 6] = [
    "securityContext",
    "containers",
    "hostNetwork",
    "hostPID",
    "hostIPC",
    "hostUsers",
];

/// A `securityContext` assertion no authored override may weaken.
enum ForbiddenSecurityContext {
    /// A boolean assertion (`privileged`, `allowPrivilegeEscalation`,
    /// `runAsNonRoot`). An integer is compared by truthiness, as the oracle's
    /// `isinstance(actual, (bool, int))` branch does.
    Bool(bool),
    /// An integer assertion (`runAsUser`, `runAsGroup`). A boolean is never
    /// compared, matching the oracle's `not isinstance(actual, bool)` guard.
    Int(i64),
}

/// The oracle's `_FORBIDDEN_SECURITY_CONTEXT_VALUES`.
const FORBIDDEN_SECURITY_CONTEXT_VALUES: [(&str, ForbiddenSecurityContext); 5] = [
    ("privileged", ForbiddenSecurityContext::Bool(true)),
    (
        "allowPrivilegeEscalation",
        ForbiddenSecurityContext::Bool(true),
    ),
    ("runAsNonRoot", ForbiddenSecurityContext::Bool(false)),
    ("runAsUser", ForbiddenSecurityContext::Int(0)),
    ("runAsGroup", ForbiddenSecurityContext::Int(0)),
];

/// The oracle's `ImagePullPolicy` (`CaseInsensitiveStrEnum`) domain, folded to
/// lower case because the accepted spellings are case-insensitive.
const IMAGE_PULL_POLICIES: [&str; 3] = ["always", "never", "ifnotpresent"];

/// The oracle's `DeploymentConfig.resource_mode` `Literal` domain.
const RESOURCE_MODES: [&str; 3] = ["guaranteed", "burstable", "none"];

/// The oracle's `DeploymentConfig.results_ttl_days` inclusive range.
const RESULTS_TTL_DAYS: std::ops::RangeInclusive<u32> = 1..=365;

/// Closed, typed shape of the oracle's `PodTemplateConfig`.
///
/// Only the field *shapes* are modelled. Kubernetes-native fragments stay
/// [`Value`]/[`Map`] so their own keys remain the user's, exactly as the
/// oracle's `dict[str, Any]` / `list[dict[str, Any]]` fields leave them. The
/// two scalar fields pydantic's lax mode coerces read through the [`lax`]
/// module — the workspace's single lax implementation — so an authored
/// `"true"` or `"30"` is accepted here exactly as the oracle accepts it.
///
/// The fields are never read: the shape is decoded only to prove the authored
/// mapping matches the oracle's closed model, and the original [`Value`] is
/// what the wrapper retains.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[allow(dead_code)]
struct PodTemplateShape {
    #[serde(default)]
    env: Vec<Map<String, Value>>,
    #[serde(default)]
    volumes: Vec<Map<String, Value>>,
    #[serde(default)]
    volume_mounts: Vec<Map<String, Value>>,
    #[serde(default)]
    node_selector: BTreeMap<String, String>,
    #[serde(default)]
    tolerations: Vec<Map<String, Value>>,
    #[serde(default)]
    affinity: Map<String, Value>,
    #[serde(default)]
    annotations: BTreeMap<String, String>,
    #[serde(default)]
    labels: BTreeMap<String, String>,
    #[serde(default)]
    image_pull_secrets: Vec<Map<String, Value>>,
    #[serde(default)]
    service_account_name: Option<String>,
    #[serde(default)]
    container_security_context: Map<String, Value>,
    #[serde(default, deserialize_with = "lax::lax_bool")]
    share_process_namespace: bool,
    #[serde(default)]
    priority_class_name: Option<String>,
    #[serde(default)]
    runtime_class_name: Option<String>,
    #[serde(default)]
    scheduler_name: Option<String>,
    #[serde(default)]
    topology_spread_constraints: Vec<Map<String, Value>>,
    #[serde(default)]
    host_aliases: Vec<Map<String, Value>>,
    #[serde(default)]
    dns_policy: Option<String>,
    #[serde(default)]
    dns_config: Map<String, Value>,
    #[serde(default, deserialize_with = "lax::lax_opt_i64")]
    termination_grace_period_seconds: Option<i64>,
    #[serde(default)]
    pod_security_context: Map<String, Value>,
    #[serde(default)]
    init_containers: Vec<Map<String, Value>>,
    #[serde(default)]
    extra_pod_spec: Map<String, Value>,
}

/// Closed, typed shape of the oracle's `SchedulingConfig`. Decoded only to
/// prove the authored mapping matches the oracle's closed model.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[allow(dead_code)]
struct SchedulingShape {
    #[serde(default)]
    queue_name: Option<String>,
    #[serde(default)]
    priority_class: Option<String>,
}

/// The oracle deployment fields shared by both CR kinds.
struct DeploymentFields<'a> {
    image: Option<&'a str>,
    image_pull_policy: Option<&'a str>,
    resource_mode: Option<&'a str>,
    results_ttl_days: Option<u32>,
    timeout_seconds: Option<f64>,
    schema_version: Option<&'a str>,
    pod_template: Option<&'a Value>,
    scheduling: Option<&'a Value>,
}

/// Build a value-free spec rejection at a static field path.
fn spec_rejection(
    path: &'static str,
    code: DiagnosticCode,
    message: &'static str,
) -> KubernetesContractError {
    KubernetesContractError::InvalidSpec {
        path,
        code,
        message,
    }
}

/// Enforce the oracle's `DeploymentConfig` / `AIPerfWorkloadSpec` constraints.
///
/// The wrapper types these fields as `Option<String>`/`Option<u32>`/
/// `Option<f64>`/`Option<Value>` so an authored document round-trips
/// byte-faithfully, which is laxer than the oracle's `Literal`s, enums, ranges
/// and closed models. Every check here runs *after* serde decoding, so a lax
/// scalar coercion applied at decode (a quoted number, an integral float,
/// `"true"`) is already reflected in the value each bound judges.
fn validate_deployment(fields: &DeploymentFields<'_>) -> Result<(), KubernetesContractError> {
    if let Some(image) = fields.image
        && image.trim().is_empty()
    {
        return Err(spec_rejection(
            "spec.image",
            DiagnosticCode::InvalidValue,
            "spec.image must not be empty",
        ));
    }
    if let Some(policy) = fields.image_pull_policy
        && !IMAGE_PULL_POLICIES.contains(&policy.to_ascii_lowercase().as_str())
    {
        return Err(spec_rejection(
            "spec.imagePullPolicy",
            DiagnosticCode::InvalidValue,
            "spec.imagePullPolicy is not a known image pull policy",
        ));
    }
    if let Some(mode) = fields.resource_mode
        && !RESOURCE_MODES.contains(&mode)
    {
        return Err(spec_rejection(
            "spec.resourceMode",
            DiagnosticCode::InvalidValue,
            "spec.resourceMode is not a known resource mode",
        ));
    }
    if let Some(days) = fields.results_ttl_days
        && !RESULTS_TTL_DAYS.contains(&days)
    {
        return Err(spec_rejection(
            "spec.resultsTtlDays",
            DiagnosticCode::OutOfRange,
            "spec.resultsTtlDays must be between 1 and 365",
        ));
    }
    if let Some(seconds) = fields.timeout_seconds
        && (!seconds.is_finite() || seconds < 0.0)
    {
        return Err(spec_rejection(
            "spec.timeoutSeconds",
            DiagnosticCode::OutOfRange,
            "spec.timeoutSeconds must be a finite value at least 0",
        ));
    }
    if let Some(version) = fields.schema_version
        && version != "2.0"
    {
        return Err(spec_rejection(
            "spec.schemaVersion",
            DiagnosticCode::InvalidValue,
            "spec.schemaVersion must be \"2.0\"",
        ));
    }
    if let Some(template) = fields.pod_template {
        validate_pod_template(template)?;
    }
    if let Some(scheduling) = fields.scheduling {
        validate_scheduling(scheduling)?;
    }
    Ok(())
}

/// Enforce the oracle's closed `PodTemplateConfig` and its field domains.
fn validate_pod_template(value: &Value) -> Result<(), KubernetesContractError> {
    let Some(object) = value.as_object() else {
        return Err(spec_rejection(
            "spec.podTemplate",
            DiagnosticCode::InvalidType,
            "spec.podTemplate must be a mapping",
        ));
    };
    let normalized = normalize_section_keys(object, "spec.podTemplate", &POD_TEMPLATE_KEYS)?;
    if let Some(policy) = normalized.get("dnsPolicy").and_then(Value::as_str)
        && !DNS_POLICIES.contains(&policy)
    {
        return Err(spec_rejection(
            "spec.podTemplate.dnsPolicy",
            DiagnosticCode::InvalidValue,
            "spec.podTemplate.dnsPolicy is not a valid DNS policy",
        ));
    }
    if let Some(grace) = normalized
        .get("terminationGracePeriodSeconds")
        .and_then(lax::i64_value)
        && grace < 0
    {
        return Err(spec_rejection(
            "spec.podTemplate.terminationGracePeriodSeconds",
            DiagnosticCode::OutOfRange,
            "spec.podTemplate.terminationGracePeriodSeconds must be at least 0",
        ));
    }
    if let Some(extra) = normalized.get("extraPodSpec").and_then(Value::as_object) {
        for key in extra.keys() {
            if DENIED_EXTRA_POD_SPEC_KEYS.contains(&key.as_str()) {
                return Err(spec_rejection(
                    "spec.podTemplate.extraPodSpec",
                    DiagnosticCode::Unsupported,
                    "spec.podTemplate.extraPodSpec may not override a security-critical PodSpec key",
                ));
            }
        }
    }
    for (field, path) in [
        ("podSecurityContext", "spec.podTemplate.podSecurityContext"),
        (
            "containerSecurityContext",
            "spec.podTemplate.containerSecurityContext",
        ),
    ] {
        if let Some(context) = normalized.get(field).and_then(Value::as_object)
            && weakens_security_context(context)
        {
            return Err(spec_rejection(
                path,
                DiagnosticCode::InvalidValue,
                "spec.podTemplate securityContext may not set a privilege-escalating value",
            ));
        }
    }
    serde_json::from_value::<PodTemplateShape>(Value::Object(normalized)).map_err(|_| {
        spec_rejection(
            "spec.podTemplate",
            DiagnosticCode::InvalidType,
            "spec.podTemplate has a field of the wrong type",
        )
    })?;
    Ok(())
}

/// Enforce the oracle's closed `SchedulingConfig`.
fn validate_scheduling(value: &Value) -> Result<(), KubernetesContractError> {
    let Some(object) = value.as_object() else {
        return Err(spec_rejection(
            "spec.scheduling",
            DiagnosticCode::InvalidType,
            "spec.scheduling must be a mapping",
        ));
    };
    let normalized = normalize_section_keys(object, "spec.scheduling", &SCHEDULING_KEYS)?;
    serde_json::from_value::<SchedulingShape>(Value::Object(normalized)).map_err(|_| {
        spec_rejection(
            "spec.scheduling",
            DiagnosticCode::InvalidType,
            "spec.scheduling has a field of the wrong type",
        )
    })?;
    Ok(())
}

/// Refuse any key outside `known` and return the object with every key in its
/// camelCase spelling.
///
/// Both halves are needed. The oracle's models set
/// `alias_generator=to_camel` with `populate_by_name=True`, so a field may be
/// given under either spelling — and a key given under *both* is a duplicate
/// the oracle refuses rather than resolving.
fn normalize_section_keys(
    object: &Map<String, Value>,
    path: &'static str,
    known: &[&str],
) -> Result<Map<String, Value>, KubernetesContractError> {
    let mut normalized = Map::with_capacity(object.len());
    for (key, entry) in object {
        let camel = to_camel(key);
        if !known.contains(&camel.as_str()) {
            return Err(spec_rejection(
                path,
                DiagnosticCode::UnknownField,
                "has an unknown field",
            ));
        }
        if normalized.insert(camel, entry.clone()).is_some() {
            return Err(spec_rejection(
                path,
                DiagnosticCode::Conflict,
                "gives a field under both spellings",
            ));
        }
    }
    Ok(normalized)
}

/// Whether a `securityContext` override weakens the hardened baseline.
///
/// The numeric semantics must agree with the renderer's drop filter
/// (`privilege_escalating_keys` in the operator objects module) so a value the
/// renderer would drop is refused here too, and nothing admitted here is
/// rejected later. The renderer's crate depends on this one, so the
/// predicate cannot be shared across the boundary; both sides port the
/// oracle's `privilege_escalating_keys` comparisons:
///
/// - integer assertions compare with Python's `==`, which unites int and
///   float zero: `runAsUser: 0.0` and `-0.0` weaken exactly as `0` does;
/// - boolean assertions compare the truthiness of any JSON integer across
///   the full u64 range, and leave non-bool non-int values to the API
///   server's own type validation.
fn weakens_security_context(context: &Map<String, Value>) -> bool {
    FORBIDDEN_SECURITY_CONTEXT_VALUES
        .iter()
        .any(|(key, forbidden)| {
            let Some(actual) = context.get(*key) else {
                return false;
            };
            match forbidden {
                ForbiddenSecurityContext::Bool(expected) => actual
                    .as_bool()
                    .or_else(|| python_int_truthiness(actual))
                    .is_some_and(|truthy| truthy == *expected),
                // A JSON bool is not a number, so `as_f64` already excludes
                // the bool/int conflation the oracle guards against with
                // `not isinstance(actual, bool)`.
                ForbiddenSecurityContext::Int(expected) => actual
                    .as_f64()
                    .is_some_and(|number| number == *expected as f64),
            }
        })
}

/// Pydantic's `to_camel`: `snake_case` becomes `snakeCase`, and a key that is
/// already camelCase is returned unchanged.
#[must_use]
pub fn to_camel(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut upper_next = false;
    for character in value.chars() {
        if character == '_' {
            upper_next = true;
            continue;
        }
        if upper_next {
            out.extend(character.to_uppercase());
            upper_next = false;
        } else {
            out.push(character);
        }
    }
    out
}

fn validate_job_spec(spec: &AIPerfJobSpec) -> Result<(), KubernetesContractError> {
    validate_deployment(&DeploymentFields {
        image: spec.image.as_deref(),
        image_pull_policy: spec.image_pull_policy.as_deref(),
        resource_mode: spec.resource_mode.as_deref(),
        results_ttl_days: spec.results_ttl_days,
        timeout_seconds: spec.timeout_seconds,
        schema_version: spec.schema_version.as_deref(),
        pod_template: spec.pod_template.as_ref(),
        scheduling: spec.scheduling.as_ref(),
    })?;
    if spec.sweep.is_some() {
        return Err(KubernetesContractError::InvalidSpec {
            path: "spec.sweep",
            code: DiagnosticCode::Conflict,
            message: "spec.sweep must be null on AIPerfJob",
        });
    }
    // A present carrier must associate with the detached benchmark skeleton:
    // one explicit file dataset, no competing records or path source. Carrier
    // version, entry shape, digest, and source admission already failed closed
    // at serde decode; this binds the carrier to this spec's benchmark.
    if let Some(carrier) = &spec.inline_records
        && let Err(error) = carrier.validate_benchmark(&spec.benchmark)
    {
        let (code, message) = match error {
            InlineRecordsError::ConflictingSources => (
                DiagnosticCode::Conflict,
                "spec.inlineRecords conflicts with another dataset source",
            ),
            _ => (
                DiagnosticCode::InvalidValue,
                "spec.inlineRecords does not match the benchmark dataset source",
            ),
        };
        return Err(KubernetesContractError::InvalidSpec {
            path: "spec.inlineRecords",
            code,
            message,
        });
    }
    Ok(())
}

fn validate_sweep_spec(spec: &AIPerfSweepSpec) -> Result<(), KubernetesContractError> {
    validate_deployment(&DeploymentFields {
        image: spec.image.as_deref(),
        image_pull_policy: spec.image_pull_policy.as_deref(),
        resource_mode: spec.resource_mode.as_deref(),
        results_ttl_days: spec.results_ttl_days,
        timeout_seconds: spec.timeout_seconds,
        schema_version: spec.schema_version.as_deref(),
        pod_template: spec.pod_template.as_ref(),
        scheduling: spec.scheduling.as_ref(),
    })?;
    if !spec.benchmark.is_object() {
        return Err(KubernetesContractError::InvalidSpec {
            path: "spec.benchmark",
            code: DiagnosticCode::InvalidType,
            message: "spec.benchmark must be a mapping on AIPerfSweep",
        });
    }
    if !spec.sweep.is_object()
        || spec
            .sweep
            .as_object()
            .is_some_and(serde_json::Map::is_empty)
    {
        return Err(KubernetesContractError::InvalidSpec {
            path: "spec.sweep",
            code: DiagnosticCode::InvalidValue,
            message: "spec.sweep must be a non-empty mapping on AIPerfSweep",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn to_camel_matches_pydantics_alias_generator() {
        assert_eq!(to_camel("node_selector"), "nodeSelector");
        assert_eq!(to_camel("image_pull_secrets"), "imagePullSecrets");
        assert_eq!(to_camel("extra_pod_spec"), "extraPodSpec");
        assert_eq!(to_camel("nodeSelector"), "nodeSelector");
        assert_eq!(to_camel("env"), "env");
        assert_eq!(
            to_camel("termination_grace_period_seconds"),
            "terminationGracePeriodSeconds"
        );
    }

    #[test]
    fn integers_beyond_the_signed_domain_are_refused_at_any_depth() {
        // The apiserver decodes through i64, then f64, never u64, so exactly
        // `i64::MAX` survives and the next integer does not.
        assert!(!contains_int_beyond_i64(&json!({"a": i64::MAX})));
        assert!(contains_int_beyond_i64(&json!({"a": i64::MAX as u64 + 1})));
        assert!(contains_int_beyond_i64(&json!({"a": [{"b": u64::MAX}]})));
        // Non-integer and narrower scalars are untouched, including the
        // negative end of the domain.
        assert!(!contains_int_beyond_i64(&json!({
            "a": i64::MIN, "b": "text", "c": null, "d": 1.5,
        })));
    }

    fn context_with(key: &str, value: &Value) -> Map<String, Value> {
        Map::from_iter([(key.to_owned(), value.clone())])
    }

    /// Admission must agree with the renderer's `privilege_escalating_keys`
    /// on every numeric spelling the oracle's `==` and truthiness rules
    /// cover, so a value the renderer would drop is refused here.
    #[test]
    fn weakens_security_context_matches_the_renderer_numeric_check() {
        // Int assertions: Python's `==` unites int and float zero.
        for value in [json!(0), json!(0.0), json!(-0.0)] {
            assert!(
                weakens_security_context(&context_with("runAsUser", &value)),
                "runAsUser={value}"
            );
        }
        // Bool assertions: integer truthiness across the full u64 range.
        for (key, value, expected) in [
            ("privileged", json!(true), true),
            ("privileged", json!(1), true),
            ("privileged", json!(9223372036854776000_u64), true),
            ("privileged", json!(false), false),
            ("runAsNonRoot", json!(false), true),
            ("runAsNonRoot", json!(0), true),
        ] {
            assert_eq!(
                weakens_security_context(&context_with(key, &value)),
                expected,
                "{key}={value}"
            );
        }
        // Floats are not Python ints: `isinstance(actual, (bool, int))` is
        // False for `1.0`, so a bool-forbidden key set to a float is left to
        // the API server's own type validation.
        assert!(!weakens_security_context(&context_with(
            "privileged",
            &json!(1.0)
        )));
        // Non-escalating and non-numeric values never weaken.
        for value in [json!(1000), json!(0.5), json!("0")] {
            assert!(
                !weakens_security_context(&context_with("runAsUser", &value)),
                "runAsUser={value}"
            );
        }
    }
}
