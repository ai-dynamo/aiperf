// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerfJob creation: opaque native materialization followed by ordered effects.
//!
//! The admitted benchmark stays opaque. Only the installed native role resolves
//! Config v2; manifests come exclusively from `operator::objects`.

use std::{path::Path, time::Duration};

use crate::operator::engine::{
    error::HandlerError,
    events::EventType,
    handler::{HandlerArgs, HandlerOutcome},
};
use crate::operator::handlers::reconcile::{
    status_builder::StatusBuilder, timestamp::format_timestamp,
};
use crate::operator::objects::{
    config_map::run_config_config_map,
    environment::ManifestEnvironment,
    jobset::{AIPerfJobSetSpec, ResourceMode},
    placement::{
        PodTemplateConfig, SchedulingConfig, parse_image_pull_policy, validate_results_ttl_days,
    },
    rbac::RbacSpec,
};
use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::kubernetes_contracts::lax;
use aiperf_core::kubernetes_contracts::status::{ConditionStatus, ConditionType, Phase};
use base64::{Engine as _, engine::general_purpose::GeneralPurpose};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::operator::handlers::{
    context::HandlerContext,
    identity,
    private_sweep_child::{
        PrivateSweepChildBinding, private_sweep_child_binding, verified_private_run_config,
        verify_private_config_map_metadata,
    },
    sweep::stage::{StageReadError, read_staged_slots, stage_fence},
};

/// Python's `base64.b64decode(..., validate=True)`: the standard alphabet with canonical
/// padding, tolerating nonzero unused trailing bits, which Python discards.
/// The strict `general_purpose::STANDARD` engine rejects that spelling
/// (`InvalidLastSymbol`), which would permanently refuse a response Python
/// accepts; the decoded bytes are identical either way.
const B64: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::general_purpose::PAD.with_decode_allow_trailing_bits(true),
);

const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
const MAX_STDERR_BYTES: usize = 64 * 1024;
const MATERIALIZATION_VERSION: &str = "aiperf.kube-job-materialization.v2";
const ENVIRONMENT_REFERENCE_REASON: &str = "spec.benchmark contains a ${VAR} reference without a default; the operator does not substitute environment variables from its own environment. Author a literal value or ${VAR:default}";

/// Native materialization's externally distinct failure classes.
#[derive(Debug, thiserror::Error)]
pub enum NativeMaterializationError {
    /// Deterministic rejection; the optional reason is closed, value-free data.
    #[error("native Config-v2 materialization rejected the admitted AIPerfJob")]
    Rejected {
        /// Bounded, redacted public diagnostic.
        reason: Option<String>,
    },
    /// A response violated the closed private process binding.
    #[error("native job materialization response does not match its request")]
    Protocol,
    /// Binary resolution escaped Python's materializer transport catch; fail the job.
    #[error("{0}")]
    Resolution(String),
    /// The child could not complete safely; retry without publishing a patch.
    #[error("{0}")]
    Transport(String),
    /// The callback snapshot lacks the identity required by the native role.
    #[error("{0}")]
    InvalidInput(String),
}

/// Bounded native memory facts used only by Kubernetes preflight.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NativeMemoryEstimate {
    /// Controller peak memory, MiB.
    pub controller_peak_mib: u64,
    /// Worker peak memory, MiB.
    pub worker_peak_mib: u64,
    /// At most sixteen warnings of at most 512 characters.
    pub warnings: Vec<String>,
    /// The controller drives the workload itself (legacy WEKA agentic replay)
    /// and so holds the tokenizer and compiled corpus a worker pod holds; the
    /// controller container is then sized like a worker pod. Absent from an
    /// older materializer, which never admitted such a run distributed.
    #[serde(default)]
    pub controller_lowers_corpus: bool,
}

/// Secret-free endpoint probe outcome produced by the native role.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NativeEndpointProbe {
    /// Whether a probe was requested.
    pub checked: bool,
    /// Whether an endpoint candidate answered.
    pub reachable: bool,
    /// Whether DNS resolution exhausted its budget.
    pub dns_failed: bool,
}

/// Kubernetes-only view of an opaque native run. Never log its run or slots.
#[derive(Clone)]
pub struct NativeJobMaterialization {
    /// Digest of the exact retry-stable request bytes.
    pub source_digest: String,
    /// Bound AIPerfJob name.
    pub job_name: String,
    /// Bound namespace.
    pub job_namespace: String,
    /// Bound immutable UID.
    pub job_uid: String,
    /// Bound admitted generation.
    pub job_generation: i64,
    /// Opaque controller projection (or direct-mode bare run), decoded only by its owning consumer.
    pub run_config: String,
    /// Native-derived remote-source presence; required to prevent feature-skew fallthrough.
    pub remote_dataset: bool,
    /// Explicit operator-selected corpus listener for the controller pod only.
    pub controller_hub_http_bind: Option<std::net::SocketAddr>,
    /// Digest of the exact run bytes.
    pub run_digest: String,
    /// Native-derived worker-pod count (JobSet replicas).
    pub worker_replicas: i64,
    /// Native-derived logical worker-process count, reported in
    /// `status.workers` and the Created event. It is not the pod count.
    pub total_workers: i64,
    /// Native-derived memory estimate.
    pub memory_estimate: NativeMemoryEstimate,
    /// Native endpoint probe result.
    pub endpoint_probe: NativeEndpointProbe,
    /// Private native slot transport; never safe for public diagnostics.
    pub execution_slots: Vec<u8>,
    /// Resolved server-metrics switch used only by version preflight.
    pub server_metrics_enabled: bool,
}

impl std::fmt::Debug for NativeJobMaterialization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeJobMaterialization")
            .field("worker_replicas", &self.worker_replicas)
            .field("total_workers", &self.total_workers)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MaterializationResponse {
    schema_version: String,
    source_digest: String,
    job_name: String,
    job_namespace: String,
    job_uid: String,
    job_generation: i64,
    run_config: String,
    remote_dataset: bool,
    #[serde(default)]
    controller_hub_http_bind: Option<std::net::SocketAddr>,
    run_digest: String,
    worker_replicas: i64,
    total_workers: i64,
    memory_estimate: NativeMemoryEstimate,
    endpoint_probe: NativeEndpointProbe,
    execution_slots: String,
    server_metrics_enabled: bool,
}

fn digest(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

/// Decode the closed private response without interpreting the opaque run.
pub fn parse_native_job_materialization(
    payload: &[u8],
) -> Result<NativeJobMaterialization, NativeMaterializationError> {
    let bad = || NativeMaterializationError::Protocol;
    if payload.len() > MAX_RESPONSE_BYTES {
        return Err(bad());
    }
    let response: MaterializationResponse = serde_json::from_slice(payload).map_err(|_| bad())?;
    if response.schema_version != MATERIALIZATION_VERSION
        || !aiperf_core::kubernetes_contracts::vocabulary::digest::is_run_digest(
            &response.source_digest,
        )
        || !aiperf_core::kubernetes_contracts::vocabulary::digest::is_run_digest(
            &response.run_digest,
        )
        || response.job_name.is_empty()
        || response.job_namespace.is_empty()
        || response.job_uid.is_empty()
        || response.job_generation < 1
        || response.run_config.is_empty()
        || response.run_config.len() > 1_048_576
        || digest(response.run_config.as_bytes()) != response.run_digest
        || !(1..=10_000).contains(&response.worker_replicas)
        || !(1..=i64::from(u32::MAX)).contains(&response.total_workers)
        || response.memory_estimate.controller_peak_mib < 1
        || response.memory_estimate.worker_peak_mib < 1
        || response.memory_estimate.warnings.len() > 16
        || response
            .memory_estimate
            .warnings
            .iter()
            .any(|w| w.is_empty() || w.chars().count() > 512)
        || response.execution_slots.len() > 16 * 1024 * 1024
    {
        return Err(bad());
    }
    let execution_slots = B64.decode(&response.execution_slots).map_err(|_| bad())?;
    if execution_slots.len() > 8 * 1024 * 1024 {
        return Err(bad());
    }
    Ok(NativeJobMaterialization {
        source_digest: response.source_digest,
        job_name: response.job_name,
        job_namespace: response.job_namespace,
        job_uid: response.job_uid,
        job_generation: response.job_generation,
        run_config: response.run_config,
        remote_dataset: response.remote_dataset,
        controller_hub_http_bind: response.controller_hub_http_bind,
        run_digest: response.run_digest,
        worker_replicas: response.worker_replicas,
        total_workers: response.total_workers,
        memory_estimate: response.memory_estimate,
        endpoint_probe: response.endpoint_probe,
        execution_slots,
        server_metrics_enabled: response.server_metrics_enabled,
    })
}

/// Native probe deadline: at most N DNS attempts and four HTTP candidates.
#[must_use]
pub fn materialization_timeout(ctx: &HandlerContext, body: &Value) -> Duration {
    if body.pointer("/spec/skipEndpointCheck") == Some(&Value::Bool(true)) {
        return Duration::from_secs(60);
    }
    let config = ctx.config();
    Duration::from_secs_f64(
        60.0 + (config.endpoint_check_dns_retries as f64 + 4.0) * config.endpoint_check_timeout
            + (config.endpoint_check_dns_retries as f64 - 1.0)
                * config.endpoint_check_dns_retry_delay,
    )
}

/// Project a retry-stable request, preserving all admitted spec values.
pub fn materialization_request(body: &Value) -> Result<Value, NativeMaterializationError> {
    crate::operator::engine::native_role::identity_projected_request(body, "AIPerfJob")
        .map_err(NativeMaterializationError::InvalidInput)
}

/// Invoke the shared bounded native process boundary, never an in-process plan.
pub async fn materialize_admitted_job(
    ctx: &HandlerContext,
    body: &Value,
) -> Result<NativeJobMaterialization, NativeMaterializationError> {
    let projected = materialization_request(body)?;
    let request = serde_json::to_vec(&projected).map_err(|_| {
        NativeMaterializationError::InvalidInput(
            "admitted AIPerfJob cannot be serialized".to_owned(),
        )
    })?;
    if request.len() > MAX_REQUEST_BYTES {
        return Err(NativeMaterializationError::Rejected { reason: None });
    }
    let binary = ctx.native_binary().map_err(|error| {
        NativeMaterializationError::Resolution(
            aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string()),
        )
    })?;
    let outcome = crate::operator::engine::native_role::run_bounded_native_role(
        ctx.clock(),
        &binary,
        &["--kube-materialize-job"],
        &request,
        MAX_RESPONSE_BYTES,
        MAX_STDERR_BYTES,
        materialization_timeout(ctx, &projected).as_secs_f64(),
        "native AIPerfJob materializer",
    )
    .await
    .map_err(|error| match error {
        crate::operator::engine::native_role::NativeRoleError::Transport(message) => {
            NativeMaterializationError::Transport(message)
        }
        crate::operator::engine::native_role::NativeRoleError::ResponseTooLarge(_) => {
            NativeMaterializationError::Protocol
        }
    })?;
    interpret_native_outcome(
        &outcome.stdout,
        &outcome.stderr,
        outcome.return_code,
        &projected,
        &request,
    )
}

fn interpret_native_outcome(
    stdout: &[u8],
    stderr: &[u8],
    return_code: i32,
    body: &Value,
    request: &[u8],
) -> Result<NativeJobMaterialization, NativeMaterializationError> {
    if return_code != 0 {
        if crate::operator::engine::native_role::is_capped_allocation_abort(return_code, stderr) {
            let allocation_marker = b"memory allocation of";
            let reason = if stderr
                .windows(allocation_marker.len())
                .any(|w| w == allocation_marker)
            {
                "materializer exceeded its memory cap (AIPERF_MATERIALIZER_MAX_DATA_BYTES) while expanding Config-v2 templates"
            } else {
                "materializer aborted while expanding Config-v2 templates"
            };
            return Err(NativeMaterializationError::Rejected {
                reason: Some(reason.into()),
            });
        }
        if return_code == 2 {
            let reason =
                crate::operator::engine::native_role::parse_kube_config_rejection(stdout, MAX_RESPONSE_BYTES)
                    .and_then(|(diagnostics, truncated)| {
                        if diagnostics.len() == 1
                            && diagnostics[0].path == "benchmark"
                            && diagnostics[0].code
                                == aiperf_core::model::exchange::diagnostics::DiagnosticCode::InvalidValue
                            && diagnostics[0].message.as_deref()
                                == Some("environment reference requires a default")
                        {
                            Some(ENVIRONMENT_REFERENCE_REASON.into())
                        } else if diagnostics.is_empty() {
                            None
                        } else {
                            Some(
                                crate::operator::engine::native_role::summarize_kube_config_rejection_diagnostics(
                                    &diagnostics,
                                    truncated,
                                ),
                            )
                        }
                    });
            return Err(NativeMaterializationError::Rejected { reason });
        }
        let diagnostics = aiperf_core::model::exchange::redact::redact_diagnostic(
            String::from_utf8_lossy(stderr).trim(),
        );
        let mut message = format!("native AIPerfJob materializer exited with code {return_code}");
        if !diagnostics.is_empty() {
            message.push_str(": ");
            message.push_str(&diagnostics);
        }
        return Err(NativeMaterializationError::Transport(message));
    }
    let materialized = parse_native_job_materialization(stdout)?;
    validate_response_binding(&materialized, body, request)?;
    Ok(materialized)
}

fn validate_response_binding(
    materialized: &NativeJobMaterialization,
    body: &Value,
    source: &[u8],
) -> Result<(), NativeMaterializationError> {
    let meta = &body["metadata"];
    if Some(materialized.job_name.as_str()) != meta["name"].as_str()
        || Some(materialized.job_namespace.as_str()) != meta["namespace"].as_str()
        || Some(materialized.job_uid.as_str()) != meta["uid"].as_str()
        || Some(materialized.job_generation) != meta["generation"].as_i64()
        || materialized.source_digest != digest(source)
    {
        return Err(NativeMaterializationError::Protocol);
    }
    Ok(())
}

/// Persist the redacted admitted spec and create-index row before execution.
///
/// The runs-index crate owns its writer pragmas and durable-record timestamps;
/// all blocking disk/SQLite work stays off the engine's single local task.
pub async fn persist_admitted_spec_and_index(
    ctx: &HandlerContext,
    body: &Value,
    namespace: &str,
    job_id: &str,
) -> Result<(), HandlerError> {
    let spec = body
        .get("spec")
        .filter(|v| v.is_object())
        .ok_or_else(|| HandlerError::permanent("AIPerfJob spec must be an object"))?
        .clone();
    let epoch = aiperf_results::results_layout::epoch_key_from_body(body)
        .map_err(|e| HandlerError::permanent(e.to_string()))?;
    if !aiperf_core::kubernetes_contracts::vocabulary::is_dns_label(namespace)
        || !aiperf_core::kubernetes_contracts::vocabulary::is_dns_subdomain(job_id)
    {
        return Err(HandlerError::permanent(
            "invalid admitted AIPerfJob path identity",
        ));
    }
    let directory =
        aiperf_results::results_layout::run_dir(ctx.results_dir(), namespace, job_id, &epoch);
    let namespace = namespace.to_owned();
    let job_id = job_id.to_owned();
    // Reuse the persistence redactor, including its inline-record tombstone.
    // Diagnostics separately go through aiperf_core::model::exchange::redact; neither seam
    // invents a second redaction policy here.
    let safe_spec = crate::runs_index::omit_inline_records_carrier(
        &aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec),
    );
    let payload = serde_json::to_vec_pretty(&safe_spec)
        .map_err(|_| HandlerError::permanent("job spec could not be serialized"))?;
    let index = ctx.index_handle();
    let write_result = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let persist = || -> std::io::Result<()> {
            std::fs::create_dir_all(&directory)?;
            let path = directory.join("job_spec.json");
            // A retry may replace our own regular file, never follow a leaf link.
            // create_new on the staging path and rename also avoid partial reads.
            let temporary = tempfile_path(&directory);
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create_new(true);
            let mut file = options.open(&temporary)?;
            let result = (|| {
                use std::io::Write as _;
                file.write_all(&payload)?;
                drop(file);
                std::fs::rename(&temporary, path)
            })();
            if result.is_err() {
                let _ = std::fs::remove_file(&temporary);
            }
            result
        };
        persist()
            .map_err(|e| aiperf_core::model::exchange::redact::redact_diagnostic(e.to_string()))?;
        index
            .upsert_run_created(&namespace, &job_id, &epoch, &spec)
            .map_err(|e| aiperf_core::model::exchange::redact::redact_diagnostic(e.to_string()))
    })
    .await;
    let delay = Duration::from_secs_f64(ctx.config().reconcile.persistence_retry_delay_seconds);
    match write_result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            return Err(HandlerError::temporary(
                format!(
                    "Persisting job spec/index failed: {}",
                    aiperf_core::model::exchange::redact::redact_diagnostic(error)
                ),
                delay,
            ));
        }
        Err(_) => {
            return Err(HandlerError::temporary(
                "Persisting job spec/index failed: disk task failed",
                delay,
            ));
        }
    }
    Ok(())
}

fn tempfile_path(directory: &Path) -> std::path::PathBuf {
    // Per-process sequence plus PID is unique across cooperative create calls;
    // create_new is the actual authority if a prior crash left a file behind.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    directory.join(format!(
        ".job_spec.json.{}.{sequence}.tmp",
        std::process::id()
    ))
}

fn now(ctx: &HandlerContext) -> String {
    format_timestamp(chrono::DateTime::from_timestamp_nanos(
        ctx.clock().now_utc_ns(),
    ))
}

/// Project Kubernetes-only placement and render no benchmark semantics.
pub fn native_materialized_jobset_spec(
    body: &Value,
    namespace: &str,
    uid: &str,
    worker_replicas: i64,
    environment: ManifestEnvironment,
) -> Result<AIPerfJobSetSpec, String> {
    let name = body
        .pointer("/metadata/name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or("AIPerfJob metadata.name is required")?;
    let spec = body
        .get("spec")
        .filter(|v| v.is_object())
        .ok_or("AIPerfJob spec must be an object")?;
    let field = |camel: &str, snake: &str| spec.get(camel).or_else(|| spec.get(snake));
    let image = spec
        .get("image")
        .map_or(Ok("nvcr.io/nvidia/aiperf:latest"), |v| {
            v.as_str().ok_or("image must be a string")
        })?;
    if !aiperf_core::kubernetes_contracts::vocabulary::is_dns_label(uid) {
        return Err(
            "AIPerfJob incarnation UID must be a nonempty DNS label for private bootstrap material"
                .into(),
        );
    }
    let share_process_namespace = environment.share_process_namespace;
    let mut result = AIPerfJobSetSpec::for_job(name, namespace, uid, image, environment);
    result.worker_replicas = worker_replicas;
    result.image_pull_policy = field("imagePullPolicy", "image_pull_policy")
        .filter(|v| !v.is_null())
        .map(|value| {
            let authored = value
                .as_str()
                .ok_or_else(|| "imagePullPolicy must be a string".to_owned())?;
            parse_image_pull_policy(authored)
                .map(|policy| policy.as_str().to_owned())
                .map_err(|error| error.to_string())
        })
        .transpose()?;
    // The scalar placement leaves read through the workspace's single
    // pydantic-lax implementation (`aiperf_core::kubernetes_contracts::lax`), the
    // same coercion the admission decode applies: a CR the contract accepts
    // (`"keepFailedPods": "true"`, `"ttlSecondsAfterFinished": "300"`) must
    // render here exactly as the oracle's `extract_kubernetes_placement`
    // renders it — never refused by a second, stricter read of the raw JSON.
    if let Some(value) =
        field("resultsTtlDays", "results_ttl_days").filter(|value| !value.is_null())
    {
        let days = lax::i64_value(value).ok_or("resultsTtlDays must be an integer")?;
        validate_results_ttl_days(days).map_err(|error| error.to_string())?;
    }
    result.resource_mode =
        field("resourceMode", "resource_mode").map_or(Ok(ResourceMode::Burstable), |v| {
            v.as_str()
                .and_then(ResourceMode::parse)
                .ok_or("invalid resource mode")
        })?;
    result.ttl_seconds = match field("ttlSecondsAfterFinished", "ttl_seconds_after_finished") {
        Some(Value::Null) => None,
        Some(v) => Some(lax::i64_value(v).filter(|v| *v >= 0).ok_or("invalid TTL")?),
        None => Some(300),
    };
    result.keep_failed_pods = field("keepFailedPods", "keep_failed_pods")
        .map_or(Ok(false), |v| {
            lax::bool_value(v).ok_or("invalid keepFailedPods")
        })?;
    if let Some(template) = field("podTemplate", "pod_template") {
        result.pod_template =
            PodTemplateConfig::from_value_strict(template).map_err(|error| error.to_string())?;
    }
    if share_process_namespace
        && field("podTemplate", "pod_template").is_none_or(|template| {
            template
                .get("shareProcessNamespace")
                .or_else(|| template.get("share_process_namespace"))
                .is_none()
        })
    {
        result.pod_template.share_process_namespace = true;
    }
    if let Some(scheduling) = spec.get("scheduling") {
        result.scheduling =
            SchedulingConfig::from_value_strict(scheduling).map_err(|error| error.to_string())?;
    }
    validate_workload_security(&result.pod_template)?;
    Ok(result)
}

pub(crate) fn validate_workload_security(template: &PodTemplateConfig) -> Result<(), String> {
    for (field, value) in [
        ("pod_security_context", &template.pod_security_context),
        (
            "container_security_context",
            &template.container_security_context,
        ),
    ] {
        let offenders = crate::operator::objects::jobset_helpers::privilege_escalating_keys(value);
        if !offenders.is_empty() {
            return Err(format!(
                "{field} may not set {} to a privilege-escalating value: it would weaken the hardened securityContext AIPerf applies to every benchmark pod.",
                offenders.join(", ")
            ));
        }
    }
    if let Some(extra) = template.extra_pod_spec.as_object() {
        let mut denied = crate::operator::objects::jobset::DENIED_EXTRA_POD_SPEC_KEYS
            .iter()
            .filter(|key| extra.contains_key(**key))
            .copied()
            .collect::<Vec<_>>();
        denied.sort_unstable();
        if !denied.is_empty() {
            return Err(format!(
                "extraPodSpec may not override security-critical PodSpec keys: {}. Use the typed podTemplate fields instead.",
                denied.join(", ")
            ));
        }
    }
    // The rejection above refuses privilege escalation; these are the audit
    // warnings for the baseline-widening overrides that stay *accepted*
    // (hostPath and other node-level volumes, added or narrowed capabilities,
    // writable root filesystems, non-default seccomp, init containers carrying
    // their own securityContext). The oracle logs each once per render; the
    // spec builder calls this exactly once per
    // render, so the operator log keeps the same audit trail.
    for warning in crate::operator::objects::jobset::pod_template_audit_warnings(template) {
        tracing::warn!(
            warning = %warning,
            "accepted pod-template override widens the hardened baseline"
        );
    }
    Ok(())
}

/// The sole workload-owner fence written by AIPerfJob creation.
#[must_use]
pub fn aiperfjob_owner_reference(name: &str, uid: &str) -> Value {
    json!({"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob", "name": name,
        "uid": uid, "controller": true, "blockOwnerDeletion": true})
}

/// Render the production JobSet around opaque native output.
pub fn native_materialized_jobset_manifest(
    body: &Value,
    namespace: &str,
    uid: &str,
    materialized: &NativeJobMaterialization,
    environment: ManifestEnvironment,
) -> Result<Value, String> {
    let mut spec = native_materialized_jobset_spec(
        body,
        namespace,
        uid,
        materialized.worker_replicas,
        environment,
    )?;
    spec.controller_hub_http_bind = materialized.controller_hub_http_bind;
    spec.remote_dataset = materialized.remote_dataset;
    if materialized.memory_estimate.controller_lowers_corpus {
        spec.size_controller_for_corpus_lowering();
    }
    spec.extra_annotations.insert(
        "aiperf.nvidia.com/private-run-config".into(),
        format!("{}-config", spec.name),
    );
    spec.extra_annotations.insert(
        "aiperf.nvidia.com/private-run-digest".into(),
        materialized.run_digest.clone(),
    );
    let mut jobset = spec.to_k8s_manifest().map_err(|e| e.to_string())?;
    jobset["metadata"]["ownerReferences"] = json!([aiperfjob_owner_reference(&spec.job_id, uid)]);
    Ok(jobset)
}

fn configmap_manifest(
    body: &Value,
    namespace: &str,
    uid: &str,
    materialized: &NativeJobMaterialization,
) -> Result<Value, String> {
    let name = body
        .pointer("/metadata/name")
        .and_then(Value::as_str)
        .ok_or("AIPerfJob metadata.name is required")?;
    let generation = body
        .pointer("/metadata/generation")
        .and_then(Value::as_i64)
        .filter(|v| *v > 0)
        .ok_or("AIPerfJob metadata.generation must be a positive integer")?;
    run_config_config_map(
        name,
        namespace,
        uid,
        generation,
        &materialized.source_digest,
        &materialized.run_digest,
        &materialized.run_config,
        &aiperfjob_owner_reference(name, uid),
    )
    .map_err(|e| e.to_string())
}

fn condition(
    ctx: &HandlerContext,
    status: &mut StatusBuilder,
    kind: ConditionType,
    value: bool,
    reason: &str,
    message: &str,
) {
    status.conditions_mut().set_condition(
        kind,
        if value {
            ConditionStatus::True
        } else {
            ConditionStatus::False
        },
        reason,
        message,
        &now(ctx),
    );
}

fn publish(ctx: &HandlerContext, args: &HandlerArgs, status: &mut StatusBuilder, extra: Value) {
    let mut overlay = status.finalize(&now(ctx));
    if let (Some(target), Some(extra)) = (overlay.as_object_mut(), extra.as_object()) {
        target.extend(extra.clone());
    }
    if let Some(status) = overlay.as_object() {
        let mut patch = args.patch.borrow_mut();
        for (key, value) in status {
            patch.set_status(key, value.clone());
        }
    }
}

fn apply_endpoint_probe(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    probe: &NativeEndpointProbe,
) -> Result<(), HandlerError> {
    if probe.checked && probe.dns_failed {
        let message = "Native endpoint probe could not resolve the configured endpoint";
        condition(
            ctx,
            status,
            ConditionType::EndpointReachable,
            false,
            "EndpointDNSResolutionFailed",
            message,
        );
        failed(ctx, args, status, message);
        event(
            args,
            true,
            "Failed",
            &format!("Benchmark {} failed: {message}", args.name()),
        );
        return Err(HandlerError::permanent(message));
    }
    if probe.checked && probe.reachable {
        condition(
            ctx,
            status,
            ConditionType::EndpointReachable,
            true,
            "EndpointReachable",
            "Native endpoint probe reached the configured endpoint",
        );
        event(
            args,
            false,
            "EndpointReachable",
            "Endpoint <native endpoint> is reachable",
        );
    } else if !probe.checked {
        status.conditions_mut().set_condition(
            ConditionType::EndpointReachable,
            ConditionStatus::Unknown,
            "EndpointProbeNotAttempted",
            "Native endpoint probe was not attempted; reachability is unknown",
            &now(ctx),
        );
    } else {
        let message = "Native endpoint probe could not reach the configured endpoint";
        condition(
            ctx,
            status,
            ConditionType::EndpointReachable,
            false,
            "EndpointUnreachable",
            message,
        );
        event(
            args,
            true,
            "EndpointUnreachable",
            &format!("Endpoint <native endpoint> unreachable: {message}"),
        );
    }
    condition(
        ctx,
        status,
        ConditionType::ConfigValid,
        true,
        "NativeMaterialized",
        "Native Config-v2 materialization passed",
    );
    event(args, false, "SpecValid", "Spec validation passed");
    Ok(())
}

fn materialization_failure(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    error: NativeMaterializationError,
) -> HandlerError {
    let (reason, message, event_reason) = match error {
        NativeMaterializationError::InvalidInput(message)
        | NativeMaterializationError::Resolution(message) => {
            failed(ctx, args, status, &message);
            event(
                args,
                true,
                "Failed",
                &format!("Benchmark {} failed: {message}", args.name()),
            );
            return HandlerError::permanent(format!(
                "Failed to create AIPerfJob {}/{}: {message}",
                args.namespace().unwrap_or(""),
                args.name()
            ));
        }
        NativeMaterializationError::Transport(error) => {
            return HandlerError::temporary(
                format!(
                    "Native AIPerfJob materializer unavailable: {}",
                    aiperf_core::model::exchange::redact::redact_diagnostic(error)
                ),
                Duration::from_secs_f64(ctx.config().reconcile.create_harvest_retry_delay_seconds),
            );
        }
        NativeMaterializationError::Rejected { reason } => {
            let mut message =
                "Native Config-v2 materialization rejected the admitted AIPerfJob".to_owned();
            if let Some(reason) = reason.filter(|s| !s.is_empty()) {
                message.push_str(": ");
                message.push_str(&reason);
            }
            ("NativeMaterializationRejected", message, "SpecInvalid")
        }
        NativeMaterializationError::Protocol => (
            "NativeMaterializationProtocolInvalid",
            "Native AIPerfJob materialization response violated its private binding".to_owned(),
            "Failed",
        ),
    };
    condition(
        ctx,
        status,
        ConditionType::ConfigValid,
        false,
        reason,
        &message,
    );
    failed(ctx, args, status, &message);
    let event_message = if event_reason == "SpecInvalid" {
        format!("Spec validation failed: {message}")
    } else {
        format!("Benchmark {} failed: {message}", args.name())
    };
    event(args, true, event_reason, &event_message);
    HandlerError::permanent(message)
}

/// The `spec.resultsTtlDays` value to publish in status: the oracle writes the
/// *validated* DeploymentConfig
/// field — pydantic-lax coerced — under Python truthiness, so an authored
/// `"7"` publishes `7`, and absent/`null`/non-positive publish nothing.
/// Publishing the raw authored value would leave a string in status, which
/// the cleanup timer's numeric comparison cannot use. The create path has
/// already refused a non-coercible or out-of-range value before this runs.
fn published_results_ttl_days(spec: Option<&Value>) -> Option<i64> {
    let spec = spec?;
    let value = spec
        .get("resultsTtlDays")
        .or_else(|| spec.get("results_ttl_days"))?;
    lax::i64_value(value).filter(|days| *days > 0)
}

/// The Created event text: the logical worker-process total, never the pod count.
fn created_message(job_name: &str, total_workers: i64) -> String {
    format!("Created benchmark job {job_name} with {total_workers} workers")
}

fn finalize_success(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    total_workers: i64,
    configmap_name: &str,
    jobset_name: &str,
    private: bool,
) -> Value {
    if let Some(generation) = args
        .meta()
        .and_then(|m| m.get("generation"))
        .and_then(Value::as_i64)
    {
        status.set_observed_generation(generation);
    }
    let message = if private {
        format!("Mounted private ConfigMap/{configmap_name} in JobSet/{jobset_name}")
    } else {
        format!("Created ConfigMap/{configmap_name} and JobSet/{jobset_name}")
    };
    condition(
        ctx,
        status,
        ConditionType::ResourcesCreated,
        true,
        "ResourcesCreated",
        &message,
    );
    if !private {
        event(
            args,
            false,
            "ResourcesCreated",
            &format!("Created ConfigMap/{configmap_name} and JobSet/{jobset_name}"),
        );
        event(
            args,
            false,
            "Created",
            &created_message(args.name(), total_workers),
        );
    }
    status
        .set_phase(Phase::Pending)
        .set_workers(0, total_workers);
    let mut extra = json!({"startTime": now(ctx), "jobId": args.name(), "jobSetName": jobset_name});
    if !private && let Some(days) = published_results_ttl_days(args.spec()) {
        extra["resultsTtlDays"] = json!(days);
    }
    publish(ctx, args, status, extra);
    json!({"jobSetName": jobset_name, "workers": total_workers})
}

async fn finalize_cancelled_creation(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    jobset_name: &str,
) -> HandlerOutcome {
    // This retry path intentionally retains ONLY identity. on_cancel may have
    // fired while the create request was in flight and seen no JobSet name.
    // Without these fields its retry could never reap the running workload.
    {
        let mut patch = args.patch.borrow_mut();
        patch.set_status("jobId", json!(args.name()));
        patch.set_status("jobSetName", json!(jobset_name));
    }
    match identity::delete_owned_aiperfjob_jobset(
        ctx,
        args.namespace().unwrap_or(""),
        jobset_name,
        args.name(),
        args.uid(),
        "cancelled-creation",
    )
    .await
    {
        Ok(_) => {
            // Reaping is irreversible. Publication must be independently
            // retryable even if on_cancel already ran against a status-less CR.
            status
                .set_phase(Phase::Cancelled)
                .set_completion_time(&now(ctx));
            publish(ctx, args, status, json!({}));
            if let Some(uid) = args.uid() {
                args.patch.borrow_mut().fence_on_uid(uid);
            }
            event(
                args,
                true,
                "Cancelled",
                &format!("Benchmark {} was cancelled", args.name()),
            );
            Ok(Some(json!({})))
        }
        Err(error) => Err(HandlerError::temporary(
            format!("Could not reap JobSet {jobset_name} after cancellation: {error}"),
            Duration::from_secs_f64(ctx.config().reconcile.create_harvest_retry_delay_seconds),
        )),
    }
}

fn failed(ctx: &HandlerContext, args: &HandlerArgs, status: &mut StatusBuilder, error: &str) {
    status
        .set_phase(Phase::Failed)
        .set_error(Some(error))
        .set_completion_time(&now(ctx));
    publish(ctx, args, status, json!({}));
}

fn event(args: &HandlerArgs, warning: bool, reason: &str, message: &str) {
    args.events.post(
        &args.body,
        if warning {
            EventType::Warning
        } else {
            EventType::Normal
        },
        reason,
        message,
    );
}

/// Create the benchmark resources, retaining only the per-path Python patch.
pub async fn on_create(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let args = &args;
    let namespace = args.namespace().unwrap_or("");
    let name = args.name();
    let uid = args.uid().unwrap_or("");
    let key = crate::operator::engine::cancellation::CancellationRegistry::job_key(
        namespace,
        name,
        args.uid(),
    );
    if args
        .body
        .pointer("/status/phase")
        .and_then(Value::as_str)
        .is_some_and(crate::operator::engine::reconcile::is_terminal_phase)
    {
        // Status may have persisted before the engine checkpoint failed and
        // the process restarted. Never rematerialize a terminal benchmark.
        return Ok(None);
    }
    ctx.cancellation().revoke(&key);
    if args
        .spec()
        .and_then(|s| s.get("cancel"))
        .is_some_and(value_is_truthy)
    {
        crate::operator::handlers::lifecycle::on_cancel(ctx, args.clone()).await?;
        return Ok(Some(json!({})));
    }
    let expected_jobset = crate::operator::objects::names::jobset_name(name);
    if args.body.pointer("/status/jobId").and_then(Value::as_str) == Some(name)
        && args
            .body
            .pointer("/status/jobSetName")
            .and_then(Value::as_str)
            == Some(expected_jobset.as_str())
        && args
            .body
            .pointer("/status/conditions")
            .and_then(Value::as_array)
            .is_some_and(|conditions| {
                conditions.iter().any(|condition| {
                    condition["type"] == "ResourcesCreated" && condition["status"] == "True"
                })
            })
    {
        // These facts were published only after all creation effects succeeded.
        // Return success so the engine can finish its missing diff-base commit.
        return Ok(None);
    }
    let mut status = StatusBuilder::new(None);
    let binding = private_sweep_child_binding(&args.body)
        .map_err(|e| invalid_creation(ctx, args, &mut status, &e.to_string(), true))?;
    if let Some(binding) = binding {
        return create_private_sweep_child(ctx, args, &mut status, &binding).await;
    }
    let materialized = materialize_admitted_job(ctx, &args.body)
        .await
        .map_err(|e| materialization_failure(ctx, args, &mut status, e))?;
    let is_cancelled = || ctx.cancellation().is_requested(&key);
    // Python classifies the endpoint and emits ConfigValid before observing a
    // cancellation that arrived during materialization. Preserve that race.
    apply_endpoint_probe(ctx, args, &mut status, &materialized.endpoint_probe)?;
    if is_cancelled() {
        return Ok(Some(json!({})));
    }
    let mut jobset_spec = native_materialized_jobset_spec(
        &args.body,
        namespace,
        uid,
        materialized.worker_replicas,
        ctx.manifest().clone(),
    )
    .map_err(|e| invalid_creation(ctx, args, &mut status, &e, false))?;
    if materialized.memory_estimate.controller_lowers_corpus {
        jobset_spec.size_controller_for_corpus_lowering();
    }
    let configmap = configmap_manifest(&args.body, namespace, uid, &materialized)
        .map_err(|e| invalid_creation(ctx, args, &mut status, &e, false))?;
    let jobset = native_materialized_jobset_manifest(
        &args.body,
        namespace,
        uid,
        &materialized,
        ctx.manifest().clone(),
    )
    .map_err(|e| invalid_creation(ctx, args, &mut status, &e, false))?;
    run_k8s_preflight(
        ctx,
        args,
        &mut status,
        &jobset_spec,
        &jobset,
        &configmap,
        &materialized,
    )
    .await?;
    create_workload(
        ctx,
        args,
        &mut status,
        &materialized,
        &jobset_spec,
        &configmap,
        &jobset,
    )
    .await
}

// Keep the effectful portion behind one narrow boundary: preflight must have
// succeeded before entry. Tests exercise its actual kube/disk/SQLite effects,
// while the probe and preflight status adapters have their own golden checks.
async fn create_workload(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    materialized: &NativeJobMaterialization,
    jobset_spec: &AIPerfJobSetSpec,
    configmap: &Value,
    jobset: &Value,
) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("");
    let name = args.name();
    let uid = args.uid().unwrap_or("");
    let key = crate::operator::engine::cancellation::CancellationRegistry::job_key(
        namespace,
        name,
        args.uid(),
    );
    let is_cancelled = || ctx.cancellation().is_requested(&key);
    if is_cancelled() {
        return Ok(Some(json!({})));
    }
    create_rbac(ctx, args, status, jobset_spec, false).await?;
    if is_cancelled() {
        return Ok(Some(json!({})));
    }
    crate::operator::handlers::kube_ops::create_idempotent_config_map(ctx, namespace, configmap)
        .await
        .map_err(|e| resource_error(ctx, args, status, e, false))?;
    if is_cancelled() {
        return Ok(Some(json!({})));
    }
    ctx.clock()
        .sleep(Duration::from_secs_f64(
            ctx.config().configmap_propagation_delay_seconds,
        ))
        .await;
    if is_cancelled() {
        return Ok(Some(json!({})));
    }
    persist_admitted_spec_and_index(ctx, &args.body, namespace, name)
        .await
        .map_err(|error| match error {
            HandlerError::Permanent { message } => {
                invalid_creation(ctx, args, status, &message, false)
            }
            other => other,
        })?;
    if is_cancelled() {
        return Ok(Some(json!({})));
    }
    let trust = crate::operator::handlers::bootstrap::selected_trust(&jobset_spec.pod_template.env)
        .map_err(|e| invalid_creation(ctx, args, status, &e.to_string(), false))?;
    crate::operator::handlers::bootstrap::ensure_run_bootstrap_secret(
        ctx,
        super::bootstrap::RunBootstrapSecretRequest {
            namespace,
            run_id: name,
            secret_name: &jobset_spec.run_bootstrap_secret_name(),
            owner_reference: &aiperfjob_owner_reference(name, uid),
            execution_slots: &materialized.execution_slots,
            trust,
            pod_template: &jobset_spec.pod_template,
        },
    )
    .await
    .map_err(|e| bootstrap_error(ctx, args, status, e, false))?;
    if is_cancelled() {
        return Ok(Some(json!({})));
    }
    crate::operator::handlers::kube_ops::create_idempotent_custom_object(
        ctx,
        &jobset_resource(),
        namespace,
        jobset,
    )
    .await
    .map_err(|e| resource_error(ctx, args, status, e, false))?;
    if is_cancelled() {
        return finalize_cancelled_creation(ctx, args, status, &jobset_spec.name).await;
    }
    Ok(Some(finalize_success(
        ctx,
        args,
        status,
        materialized.total_workers,
        &format!("{}-config", jobset_spec.name),
        &jobset_spec.name,
        false,
    )))
}

fn jobset_resource() -> kube::api::ApiResource {
    kube::api::ApiResource::from_gvk_with_plural(
        &kube::core::GroupVersionKind::gvk("jobset.x-k8s.io", "v1alpha2", "JobSet"),
        "jobsets",
    )
}

fn core_api(
    ctx: &HandlerContext,
    namespace: &str,
    kind: &str,
    plural: &str,
) -> kube::Api<kube::api::DynamicObject> {
    let resource = kube::api::ApiResource::from_gvk_with_plural(
        &kube::core::GroupVersionKind::gvk("", "v1", kind),
        plural,
    );
    kube::Api::namespaced_with(ctx.client().clone(), namespace, &resource)
}

fn invalid_creation(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    error: &str,
    private: bool,
) -> HandlerError {
    let error = aiperf_core::model::exchange::redact::redact_diagnostic(error);
    failed(ctx, args, status, &error);
    event(
        args,
        true,
        "Failed",
        &format!("Benchmark {} failed: {error}", args.name()),
    );
    if private {
        HandlerError::permanent(format!("Invalid private sweep child: {error}"))
    } else {
        HandlerError::permanent(format!(
            "Failed to create AIPerfJob {}/{}: {error}",
            args.namespace().unwrap_or(""),
            args.name()
        ))
    }
}

/// Python's private-child create wraps the staging read in `except
/// ValueError`: the staging-Secret name overflow is a
/// plain `ValueError` there, finalized as a failed status with an event and a
/// permanent refusal — a deterministic refusal must never become a retry.
/// Every other staging failure is already classified (the Python stage reader
/// raises kopf errors directly) and passes through unchanged.
fn stage_read_failure(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    error: StageReadError,
) -> HandlerError {
    match error {
        StageReadError::InvalidChildName(error) => {
            invalid_creation(ctx, args, status, &error.to_string(), true)
        }
        StageReadError::Handler(error) => error,
    }
}

fn bootstrap_error(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    error: crate::operator::handlers::bootstrap::BootstrapError,
    private: bool,
) -> HandlerError {
    match error {
        crate::operator::handlers::bootstrap::BootstrapError::Bounds(_) if private => {
            HandlerError::permanent("private sweep child run material violates its bounds")
        }
        crate::operator::handlers::bootstrap::BootstrapError::Conflict(message) if private => {
            HandlerError::unexpected(aiperf_core::model::exchange::redact::redact_diagnostic(
                message,
            ))
        }
        crate::operator::handlers::bootstrap::BootstrapError::Bounds(message)
        | crate::operator::handlers::bootstrap::BootstrapError::Conflict(message) => {
            invalid_creation(ctx, args, status, &message, false)
        }
        crate::operator::handlers::bootstrap::BootstrapError::Api(error) => resource_error(
            ctx,
            args,
            status,
            crate::operator::handlers::kube_ops::KubeOpError::Api(error),
            private,
        ),
    }
}

fn resource_error(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    error: crate::operator::handlers::kube_ops::KubeOpError,
    private: bool,
) -> HandlerError {
    // Deterministic API/ownership refusals are permanent for both public and
    // private creation. Python's blanket temporary create catch is a defect.
    if matches!(
        &error,
        crate::operator::handlers::kube_ops::KubeOpError::ForeignOwnership(_)
    ) || matches!(&error, crate::operator::handlers::kube_ops::KubeOpError::Api(error)
            if matches!(error, crate::operator::engine::error::EngineError::Api(rejection)
                if matches!(rejection.code, 400 | 422)))
    {
        return invalid_creation(ctx, args, status, &error.to_string(), private);
    }
    if private {
        return HandlerError::unexpected(error);
    }
    match error {
        crate::operator::handlers::kube_ops::KubeOpError::ForeignOwnership(error) => {
            invalid_creation(ctx, args, status, &error, false)
        }
        // The AIPerfJob create path wraps every apiserver/transport failure —
        // including the post-409 identity block's — in the same generic
        // transient (the Python handler catches the raw
        // `ApiException` the Python helper re-raises).
        crate::operator::handlers::kube_ops::KubeOpError::Api(error) => HandlerError::temporary(
            format!(
                "Transient error creating AIPerfJob {}/{}: {}",
                args.namespace().unwrap_or(""),
                args.name(),
                aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
            ),
            Duration::from_secs_f64(ctx.config().reconcile.create_harvest_retry_delay_seconds),
        ),
        crate::operator::handlers::kube_ops::KubeOpError::StaleReplacement(reason)
        | crate::operator::handlers::kube_ops::KubeOpError::IdentityReadTransport(reason) => {
            HandlerError::temporary(
                format!(
                    "Transient error creating AIPerfJob {}/{}: {}",
                    args.namespace().unwrap_or(""),
                    args.name(),
                    aiperf_core::model::exchange::redact::redact_diagnostic(reason)
                ),
                Duration::from_secs_f64(ctx.config().reconcile.create_harvest_retry_delay_seconds),
            )
        }
    }
}

async fn run_k8s_preflight(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    spec: &AIPerfJobSetSpec,
    jobset: &Value,
    configmap: &Value,
    materialized: &NativeJobMaterialization,
) -> Result<(), HandlerError> {
    let configmap_data_size_bytes = configmap["data"].as_object().map_or(0, |data| {
        data.iter()
            .map(|(key, value)| key.len() + value.as_str().map_or(0, str::len))
            .sum()
    });
    let memory = &materialized.memory_estimate;
    let report = crate::operator::handlers::preflight::run_preflight(
        ctx.client(),
        ctx.clock().inner(),
        ctx.clock().now_utc_ns(),
        Some(ctx.clock().anchor()),
        crate::operator::handlers::preflight::PreflightRequest {
            namespace: args.namespace().unwrap_or(""),
            jobset,
            benchmark: &args.body["spec"]["benchmark"],
            now: chrono::DateTime::from_timestamp_nanos(ctx.clock().now_utc_ns()),
            configmap_data_size_bytes,
            run_config: materialized.run_config.as_bytes(),
            controller_peak_mib: memory.controller_peak_mib,
            worker_peak_mib: memory.worker_peak_mib,
            memory_warnings: &memory.warnings,
            resource_mode: spec.resource_mode,
            image: &spec.image,
            image_pull_policy: spec.image_pull_policy.as_deref(),
            service_account_name: spec.pod_template.service_account_name.as_deref(),
            scheduling: &spec.scheduling,
            pod_template: &spec.pod_template,
            num_pods: spec.worker_replicas,
            strict_resources: ctx.config().preflight_strict_resources,
            strict_confirm_seconds: ctx.config().preflight_strict_confirm_seconds,
            server_metrics_enabled: materialized.server_metrics_enabled,
        },
        Duration::from_secs_f64(ctx.config().preflight_timeout),
    )
    .await
    .map_err(|e| invalid_creation(ctx, args, status, &e.to_string(), false))?;
    apply_preflight_report(ctx, args, status, &report)
}

fn apply_preflight_report(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    report: &crate::operator::handlers::preflight::PreflightReport,
) -> Result<(), HandlerError> {
    if !report.passed() {
        let error = report
            .failures()
            .map(|check| format!("{}: {}", check.name, check.message))
            .collect::<Vec<_>>()
            .join("; ");
        if report
            .failures()
            .any(|check| check.name == "Remote Datasets")
        {
            condition(
                ctx,
                status,
                ConditionType::DatasetReady,
                false,
                "RemoteDatasetPreflightFailed",
                &format!("Pre-flight failed: {error}"),
            );
        }
        condition(
            ctx,
            status,
            ConditionType::PreflightPassed,
            false,
            "PreflightFailed",
            &error,
        );
        failed(ctx, args, status, &format!("Pre-flight failed: {error}"));
        event(
            args,
            true,
            "PreflightFailed",
            &format!("Pre-flight checks failed: {error}"),
        );
        return Err(HandlerError::permanent(format!(
            "Pre-flight checks failed for {}: {error}",
            args.namespace().unwrap_or("")
        )));
    }
    condition(
        ctx,
        status,
        ConditionType::PreflightPassed,
        true,
        "PreflightPassed",
        &format!("All {} K8s pre-flight checks passed", report.checks.len()),
    );
    event(
        args,
        false,
        "PreflightPassed",
        &format!("All {} pre-flight checks passed", report.checks.len()),
    );
    apply_preflight_warnings(ctx, args, status, report);
    Ok(())
}

fn apply_preflight_warnings(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    report: &crate::operator::handlers::preflight::PreflightReport,
) {
    let warnings = report.warnings().collect::<Vec<_>>();
    if warnings.is_empty() {
        condition(
            ctx,
            status,
            ConditionType::PreflightHasWarnings,
            false,
            "NoWarnings",
            "No preflight warnings",
        );
    } else {
        let summary = warnings
            .iter()
            .map(|check| format!("{}: {}", check.name, check.message))
            .collect::<Vec<_>>()
            .join("; ");
        let prefix: String = summary.chars().take(512).collect();
        condition(
            ctx,
            status,
            ConditionType::PreflightHasWarnings,
            true,
            "PreflightWarnings",
            &format!("{} check(s) produced warnings: {prefix}", warnings.len()),
        );
    }
    for check in warnings {
        event(
            args,
            true,
            "PreflightWarning",
            &format!("Pre-flight warning [{}]: {}", check.name, check.message),
        );
    }
}

// Private sweep children skip the ordinary cluster preflight, but their final
// acquiring roles must still satisfy the remote dataset declaration contract.
async fn run_private_remote_dataset_preflight(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    template: &crate::operator::objects::placement::PodTemplateConfig,
    jobset: &Value,
) -> Result<(), HandlerError> {
    use crate::operator::handlers::preflight::{PreflightReport, remote_datasets};

    let check = remote_datasets::check(
        &args.body["spec"]["benchmark"],
        template,
        remote_datasets::CredentialEvidence::RenderedJobSet(jobset),
        ctx.clock().inner(),
        chrono::DateTime::from_timestamp_nanos(ctx.clock().now_utc_ns()),
    )
    .await;
    let report = PreflightReport {
        checks: vec![check],
    };
    if !report.passed() {
        return apply_preflight_report(ctx, args, status, &report);
    }
    // Reuse warnings without claiming that the skipped K8s checks ran, or
    // converting an anonymous/declaration-only observation into DatasetReady.
    apply_preflight_warnings(ctx, args, status, &report);
    Ok(())
}

async fn create_rbac(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    jobset: &AIPerfJobSetSpec,
    private: bool,
) -> Result<(), HandlerError> {
    let service_account = jobset
        .pod_template
        .service_account_name
        .as_deref()
        .filter(|s| !s.is_empty());
    let rbac = RbacSpec::for_job(args.name(), args.namespace().unwrap_or(""), service_account);
    let owner = aiperfjob_owner_reference(args.name(), args.uid().unwrap_or(""));
    let mut role = rbac.to_role_manifest();
    let mut binding = rbac.to_role_binding_manifest();
    role["metadata"]["ownerReferences"] = json!([owner]);
    binding["metadata"]["ownerReferences"] = json!([owner]);
    crate::operator::handlers::kube_ops::create_idempotent_role(ctx, &jobset.namespace, &role)
        .await
        .map_err(|e| resource_error(ctx, args, status, e, private))?;
    crate::operator::handlers::kube_ops::create_idempotent_role_binding(
        ctx,
        &jobset.namespace,
        &binding,
    )
    .await
    .map_err(|e| resource_error(ctx, args, status, e, private))
}

async fn create_private_sweep_child(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &mut StatusBuilder,
    binding: &PrivateSweepChildBinding,
) -> HandlerOutcome {
    let namespace = args.namespace().unwrap_or("");
    let uid = args.uid().unwrap_or("");
    let cm = core_api(ctx, namespace, "ConfigMap", "configmaps")
        .get(&binding.run_config_name)
        .await
        .map_err(HandlerError::unexpected)?;
    let cm = serde_json::to_value(cm).map_err(HandlerError::unexpected)?;
    verify_private_config_map_metadata(&cm, binding)
        .map_err(|error| HandlerError::permanent(error.to_string()))?;
    let mut spec = native_materialized_jobset_spec(
        &args.body,
        namespace,
        uid,
        binding.worker_replicas,
        ctx.manifest().clone(),
    )
    .map_err(|e| invalid_creation(ctx, args, status, &e, true))?;
    spec.remote_dataset = binding.remote_dataset;
    if binding.controller_lowers_corpus {
        spec.size_controller_for_corpus_lowering();
    }
    if binding.run_config_name != format!("{}-config", spec.name) {
        return Err(invalid_creation(
            ctx,
            args,
            status,
            "private sweep child ConfigMap reference does not match its JobSet name",
            true,
        ));
    }
    let manifest = private_sweep_child_jobset_manifest(
        &args.body,
        namespace,
        uid,
        binding,
        ctx.manifest().clone(),
    )
    .map_err(|e| invalid_creation(ctx, args, status, &e, true))?;
    run_private_remote_dataset_preflight(ctx, args, status, &spec.pod_template, &manifest).await?;
    create_rbac(ctx, args, status, &spec, true).await?;
    let epoch = args
        .labels()
        .and_then(|l| l.get("aiperf.nvidia.com/sweep-run-epoch"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| HandlerError::permanent("private sweep child has no sweep run epoch"))?;
    let slots = read_staged_slots(
        ctx,
        namespace,
        &binding.parent_name,
        &stage_fence(binding, args.name(), epoch),
    )
    .await
    .map_err(|error| stage_read_failure(ctx, args, status, error))?;
    let trust = crate::operator::handlers::bootstrap::selected_trust(&spec.pod_template.env)
        .map_err(|_| {
            HandlerError::permanent("private sweep child run material violates its bounds")
        })?;
    crate::operator::handlers::bootstrap::ensure_run_bootstrap_secret(
        ctx,
        super::bootstrap::RunBootstrapSecretRequest {
            namespace,
            run_id: args.name(),
            secret_name: &spec.run_bootstrap_secret_name(),
            owner_reference: &aiperfjob_owner_reference(args.name(), uid),
            execution_slots: &slots,
            trust,
            pod_template: &spec.pod_template,
        },
    )
    .await
    .map_err(|e| bootstrap_error(ctx, args, status, e, true))?;
    crate::operator::handlers::kube_ops::create_idempotent_custom_object(
        ctx,
        &jobset_resource(),
        namespace,
        &manifest,
    )
    .await
    .map_err(|e| resource_error(ctx, args, status, e, true))?;
    Ok(Some(finalize_success(
        ctx,
        args,
        status,
        binding.total_workers,
        &binding.run_config_name,
        &spec.name,
        true,
    )))
}

fn has_owner(body: &Value, kind: &str, name: &str, uid: &str) -> bool {
    body.pointer("/metadata/ownerReferences")
        .and_then(Value::as_array)
        .is_some_and(|owners| {
            owners.iter().any(|o| {
                o["apiVersion"] == "aiperf.nvidia.com/v1alpha1"
                    && o["kind"] == kind
                    && o["name"] == name
                    && o["uid"] == uid
                    && o["controller"] == true
            })
        })
}

/// Render the established JobSet around an immutable private sweep ConfigMap.
pub fn private_sweep_child_jobset_manifest(
    body: &Value,
    namespace: &str,
    uid: &str,
    binding: &PrivateSweepChildBinding,
    environment: ManifestEnvironment,
) -> Result<Value, String> {
    let mut spec = native_materialized_jobset_spec(
        body,
        namespace,
        uid,
        binding.worker_replicas,
        environment,
    )?;
    spec.remote_dataset = binding.remote_dataset;
    if binding.controller_lowers_corpus {
        spec.size_controller_for_corpus_lowering();
    }
    if binding.run_config_name != format!("{}-config", spec.name) {
        return Err(
            "private sweep child ConfigMap reference does not match its JobSet name".into(),
        );
    }
    for (key, value) in [
        (
            "aiperf.nvidia.com/private-run-config",
            binding.run_config_name.clone(),
        ),
        (
            "aiperf.nvidia.com/private-run-digest",
            binding.run_digest.clone(),
        ),
        (
            "aiperf.nvidia.com/private-sweep-uid",
            binding.parent_uid.clone(),
        ),
        (
            "aiperf.nvidia.com/private-sweep-generation",
            binding.parent_generation.to_string(),
        ),
    ] {
        spec.extra_annotations.insert(key.into(), value);
    }
    let mut manifest = spec.to_k8s_manifest().map_err(|e| e.to_string())?;
    manifest["metadata"]["labels"]["aiperf.nvidia.com/sweep"] = json!(binding.parent_name);
    manifest["metadata"]["ownerReferences"] = json!([aiperfjob_owner_reference(&spec.job_id, uid)]);
    Ok(manifest)
}

/// Resolve completion filenames only from the immutable, identity- and
/// digest-verified ConfigMap that was handed to the native controller.
/// The child CR's authoring projection is deliberately not consulted.
pub(crate) async fn completion_key_export_names(
    ctx: &HandlerContext,
    namespace: &str,
    body: &Value,
) -> Result<crate::operator::handlers::reconcile::results_flags::KeyExportNames, HandlerError> {
    let binding = private_sweep_child_binding(body)
        .map_err(|error| HandlerError::permanent(error.to_string()))?;
    let name = body["metadata"]["name"]
        .as_str()
        .ok_or_else(|| HandlerError::unexpected("completion has no parent name"))?;
    let config_name = binding.as_ref().map_or_else(
        || crate::operator::objects::names::config_map_name(name),
        |binding| binding.run_config_name.clone(),
    );
    let configmap = match core_api(ctx, namespace, "ConfigMap", "configmaps")
        .get(&config_name)
        .await
    {
        Ok(configmap) => serde_json::to_value(configmap).map_err(HandlerError::unexpected)?,
        // The execution ConfigMap is created once, before the JobSet, and is
        // immutable and owner-bound; nothing recreates it. A 404 is therefore
        // a permanent artifact-identity failure, not a transient read error.
        Err(kube::Error::Api(response)) if response.code == 404 => {
            return Err(HandlerError::permanent(format!(
                "completion run ConfigMap {config_name} is missing"
            )));
        }
        Err(error) => return Err(HandlerError::unexpected(error)),
    };
    verified_completion_key_export_names(body, &configmap, binding.as_ref())
}

fn verified_completion_key_export_names(
    body: &Value,
    configmap: &Value,
    binding: Option<&PrivateSweepChildBinding>,
) -> Result<crate::operator::handlers::reconcile::results_flags::KeyExportNames, HandlerError> {
    use aiperf_core::kubernetes_contracts::vocabulary::private_annotations;
    let bad = || HandlerError::permanent("completion run ConfigMap failed verification");
    let annotations = &configmap["metadata"]["annotations"];
    // Both branches yield the bounded, digest-checked, duplicate-key-free run.
    // The private helper keeps its own refusal messages.
    let run_config = if let Some(binding) = binding {
        verified_private_run_config(configmap, binding)
            .map_err(|error| HandlerError::permanent(error.to_string()))?
    } else {
        let meta = &body["metadata"];
        let uid = meta["uid"]
            .as_str()
            .filter(|uid| !uid.is_empty())
            .ok_or_else(bad)?;
        let name = meta["name"].as_str().ok_or_else(bad)?;
        let generation = meta["generation"]
            .as_i64()
            .filter(|g| *g > 0)
            .ok_or_else(bad)?;
        if configmap["immutable"] != true
            || annotations[private_annotations::JOB_MATERIALIZATION] != "v1"
            || annotations[private_annotations::JOB_UID] != uid
            // cancel/timeoutSeconds edits legitimately advance the CR generation
            // without changing its immutable execution ConfigMap.
            || !annotations[private_annotations::JOB_GENERATION]
                .as_str()
                .and_then(|value| value.parse::<i64>().ok())
                .is_some_and(|created| created > 0 && created <= generation)
            || !has_owner(configmap, "AIPerfJob", name, uid)
        {
            return Err(bad());
        }
        let run_config = configmap["data"]["run_config.json"]
            .as_str()
            .ok_or_else(bad)?;
        if run_config.len() > 1_048_576
            || annotations[private_annotations::RUN_DIGEST].as_str()
                != Some(digest(run_config.as_bytes()).as_str())
            || aiperf_core::model::exchange::redact::json_has_duplicate_keys(run_config)
        {
            return Err(bad());
        }
        run_config
    };
    // This is a bounded filename-only projection of the verified run, not a
    // second materializer or an authoring fallback. Missing containers and
    // wrong field types cannot masquerade as an unset stem.
    let carrier: Value = serde_json::from_str(run_config).map_err(|_| bad())?;
    let run = if let Some(kind) = carrier.get("kind") {
        // Generated ConfigMaps carry the secret-free controller projection;
        // bare BenchmarkRun remains an accepted external controller input.
        // Never downgrade an unknown/malformed wrapper to the bare-run path.
        if kind != aiperf_core::protocol::controller::CONTROLLER_PROJECTION_KIND
            || carrier["version"] != 1
            || carrier.as_object().is_none_or(|object| object.len() != 3)
            || carrier["projection"]
                .as_object()
                .is_none_or(|object| object.len() != 2)
            || !carrier["projection"]["slots"].is_array()
        {
            return Err(bad());
        }
        &carrier["projection"]["run"]
    } else {
        &carrier
    };
    let artifacts = run
        .pointer("/cfg/artifacts")
        .and_then(Value::as_object)
        .ok_or_else(bad)?;
    let stem = match artifacts.get("export_stem") {
        None | Some(Value::Null) => None,
        Some(Value::String(stem)) => Some(stem.as_str()),
        _ => return Err(bad()),
    };
    crate::operator::handlers::reconcile::results_flags::KeyExportNames::from_export_stem(stem)
        .map_err(HandlerError::permanent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn create_reentry_after_durable_status_does_not_rematerialize() {
        let (ctx, _root) = context(inert_client());
        for phase in ["Completed", "Failed", "Cancelled", "Running"] {
            let mut body = body();
            body["status"] = json!({"phase":phase, "jobId":"opaque-job", "jobSetName":"aiperf-opaque-job",
                "conditions":[{"type":"ResourcesCreated", "status":"True"}]});
            let args = args(&ctx, body);
            assert!(on_create(&ctx, args.clone()).await.is_ok());
            assert!(args.patch.borrow().is_empty());
        }
    }

    #[tokio::test]
    async fn created_status_does_not_skip_cancel_after_the_jobset_is_already_deleted() {
        let mut body = body();
        body["spec"]["cancel"] = json!(true);
        body["status"] = json!({"phase":"Pending", "jobId":"opaque-job", "jobSetName":"aiperf-opaque-job",
            "conditions":[{"type":"ResourcesCreated", "status":"True"}]});
        let absent = json!({"apiVersion":"v1", "kind":"Status", "status":"Failure", "reason":"NotFound", "message":"gone", "code":404});
        let (client, server) = scripted_transport(vec![
            (200, body.clone()),
            (404, absent),
            (200, body.clone()),
        ])
        .await;
        let (ctx, _root) = context(client);
        let args = args(&ctx, body);
        assert!(on_create(&ctx, args.clone()).await.is_ok());
        assert_eq!(args.patch.borrow().overlay["status"]["phase"], "Cancelled");
        assert_eq!(args.patch.borrow().fence_uid.as_deref(), Some("job-uid"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn deterministic_create_refusals_are_permanent_for_private_and_public_jobs() {
        use crate::operator::engine::error::{ApiRejection, EngineError};
        use crate::operator::handlers::kube_ops::KubeOpError;
        let (ctx, _root) = context(inert_client());
        for private in [false, true] {
            for code in [400, 422] {
                let args = args(&ctx, body());
                let mut status = StatusBuilder::new(None);
                let error = resource_error(
                    &ctx,
                    &args,
                    &mut status,
                    KubeOpError::Api(EngineError::Api(ApiRejection {
                        code,
                        reason: "invalid".into(),
                    })),
                    private,
                );
                assert!(matches!(error, HandlerError::Permanent { .. }));
                assert_eq!(args.patch.borrow().overlay["status"]["phase"], "Failed");
            }
            for code in [401, 404, 408, 429, 500] {
                let args = args(&ctx, body());
                let error = resource_error(
                    &ctx,
                    &args,
                    &mut StatusBuilder::new(None),
                    KubeOpError::Api(EngineError::Api(ApiRejection {
                        code,
                        reason: "transient".into(),
                    })),
                    private,
                );
                assert!(
                    !matches!(error, HandlerError::Permanent { .. }),
                    "{code} must remain retryable"
                );
            }
            let args = args(&ctx, body());
            let error = resource_error(
                &ctx,
                &args,
                &mut StatusBuilder::new(None),
                KubeOpError::ForeignOwnership("foreign".into()),
                private,
            );
            assert!(matches!(error, HandlerError::Permanent { .. }));
        }
    }

    #[test]
    fn remote_dataset_flag_is_required_and_drives_all_startup_budgets() {
        let mut value = payload();
        value["remoteDataset"] = json!(true);
        let materialized = parse_native_job_materialization(
            &serde_json::to_vec(&value).expect("materialization response"),
        )
        .expect("required remoteDataset field");
        assert!(materialized.remote_dataset);
        let manifest = native_materialized_jobset_manifest(
            &body(),
            "bench",
            "job-uid",
            &materialized,
            ManifestEnvironment::default(),
        )
        .expect("remote JobSet");
        for job in manifest["spec"]["replicatedJobs"]
            .as_array()
            .expect("replicated jobs")
        {
            let rendered = job.to_string();
            for expected in [
                "AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS",
                "AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS",
                "AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS",
            ] {
                assert!(
                    rendered.contains(expected),
                    "missing {expected}: {rendered}"
                );
            }
        }

        value.as_object_mut().unwrap().remove("remoteDataset");
        assert!(
            parse_native_job_materialization(
                &serde_json::to_vec(&value).expect("missing-field response")
            )
            .is_err()
        );
    }

    #[test]
    fn bootstrap_secret_identity_follows_the_cr_incarnation_not_its_reused_name() {
        let body = body();
        let materialized =
            parse_native_job_materialization(&serde_json::to_vec(&payload()).unwrap()).unwrap();
        let mut names = Vec::new();
        for uid in ["first-uid", "second-uid", "second-uid"] {
            let spec = native_materialized_jobset_spec(
                &body,
                "bench",
                uid,
                20,
                ManifestEnvironment::default(),
            )
            .unwrap();
            let manifest = native_materialized_jobset_manifest(
                &body,
                "bench",
                uid,
                &materialized,
                ManifestEnvironment::default(),
            )
            .unwrap();
            let name = spec.run_bootstrap_secret_name();
            for job in manifest["spec"]["replicatedJobs"].as_array().unwrap() {
                let volumes = job["template"]["spec"]["template"]["spec"]["volumes"]
                    .as_array()
                    .unwrap();
                let references: Vec<_> = volumes
                    .iter()
                    .filter_map(|volume| volume.pointer("/secret/secretName"))
                    .collect();
                assert_eq!(references, vec![&json!(name)]);
            }
            names.push(name);
        }
        assert_ne!(
            names[0], names[1],
            "recreated CRs must not alias kubelet's immutable Secret cache"
        );
        assert_eq!(
            names[1], names[2],
            "same-incarnation reconciliation must be idempotent"
        );
        assert!(
            native_materialized_jobset_spec(&body, "bench", "", 20, ManifestEnvironment::default())
                .is_err()
        );
    }

    /// `validate_workload_security` must emit the accepted-override audit
    /// warnings (`pod_template_audit_warnings`) — not just compute them — and
    /// stay silent for a clean template.
    #[test]
    fn accepted_pod_template_overrides_emit_audit_warnings() {
        use std::sync::{Arc, Mutex};
        use tracing::{
            Event, Metadata, Subscriber,
            field::{Field, Visit},
            span::{Attributes, Id, Record},
        };

        /// A minimal subscriber that records the `warning` field of every WARN
        /// event. Implemented inline so the assertion needs no extra
        /// dev-dependency.
        struct CaptureWarnings(Arc<Mutex<Vec<String>>>);
        impl Subscriber for CaptureWarnings {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                *metadata.level() <= tracing::Level::WARN
            }
            fn new_span(&self, _span: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _span: &Id, _values: &Record<'_>) {}
            fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
            fn event(&self, event: &Event<'_>) {
                struct Fields(Option<String>);
                impl Visit for Fields {
                    fn record_str(&mut self, field: &Field, value: &str) {
                        if field.name() == "warning" {
                            self.0 = Some(value.to_owned());
                        }
                    }
                    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                        if field.name() == "warning" {
                            self.0 = Some(format!("{value:?}"));
                        }
                    }
                }
                let mut fields = Fields(None);
                event.record(&mut fields);
                if let Some(warning) = fields.0 {
                    self.0.lock().unwrap().push(warning);
                }
            }
            fn enter(&self, _span: &Id) {}
            fn exit(&self, _span: &Id) {}
        }

        let capture = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing::Dispatch::new(CaptureWarnings(Arc::clone(&capture)));
        let widening = PodTemplateConfig::from_value(&json!({
            "volumes": [{"name": "host-etc", "hostPath": {"path": "/etc"}}],
            "containerSecurityContext": {"capabilities": {"add": ["SYS_ADMIN"]}},
        }));
        tracing::dispatcher::with_default(&subscriber, || {
            // Re-register callsites against this test's dispatcher: the global
            // callsite interest cache is process-wide, so a parallel test's
            // subscriber may have disabled these callsites first.
            tracing::callsite::rebuild_interest_cache();
            validate_workload_security(&widening).unwrap();
        });
        let warnings = capture.lock().unwrap().clone();
        assert_eq!(
            warnings.len(),
            2,
            "one warning per widening override: {warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("hostPath volume mounting node path '/etc'")),
            "{warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("adds Linux capabilities ['SYS_ADMIN']")),
            "{warnings:?}"
        );

        capture.lock().unwrap().clear();
        tracing::dispatcher::with_default(&subscriber, || {
            tracing::callsite::rebuild_interest_cache();
            validate_workload_security(&PodTemplateConfig::default()).unwrap();
        });
        assert!(capture.lock().unwrap().is_empty());
    }

    #[test]
    fn completion_names_use_verified_run_not_cr_authoring() {
        let body = json!({"metadata": {"name": "bench", "uid": "uid", "generation": 1},
            "spec": {"benchmark": {"artifacts": {"prefix": "not-authoritative"}}}});
        for stem in [
            None,
            Some("sweep-e2e"),
            Some("profile_export"),
            Some("profile_export_aiperf"),
        ] {
            let run = json!({"kind": "aiperf.controller-projection", "version": 1, "projection": {"run": {"cfg": {"artifacts": {"export_stem": stem}}}, "slots": []}}).to_string();
            let cm = run_config_config_map(
                "bench",
                "ns",
                "uid",
                1,
                &digest(b"source"),
                &digest(run.as_bytes()),
                &run,
                &aiperfjob_owner_reference("bench", "uid"),
            )
            .unwrap();
            let names = verified_completion_key_export_names(&body, &cm, None).unwrap();
            let mut updated_body = body.clone();
            updated_body["metadata"]["generation"] = json!(2);
            updated_body["spec"]["timeoutSeconds"] = json!(1200);
            assert_eq!(
                verified_completion_key_export_names(&updated_body, &cm, None).unwrap(),
                names
            );
            for replacement in [
                json!({"kind": "aiperf.controller-projection", "version": 2, "projection": {"run": {"cfg": {"artifacts": {"export_stem": stem}}}, "slots": []}}),
                json!({"kind": "unknown", "cfg": {"artifacts": {"export_stem": stem}}}),
                json!({"cfg": {"artifacts": {"export_stem": false}}}),
                json!({"cfg": {"artifacts": {"export_stem": "../invalid"}}}),
                json!({"cfg": {}}),
            ] {
                let mut invalid = cm.clone();
                let bytes = replacement.to_string();
                invalid["data"]["run_config.json"] = json!(bytes);
                invalid["metadata"]["annotations"]["aiperf.nvidia.com/private-run-digest"] =
                    json!(digest(bytes.as_bytes()));
                assert!(matches!(
                    verified_completion_key_export_names(&body, &invalid, None),
                    Err(HandlerError::Permanent { .. })
                ));
            }
            assert_eq!(
                names.json_name,
                format!("{}.json", stem.unwrap_or("profile_export_aiperf"))
            );
            for pointer in [
                "/data/run_config.json",
                "/metadata/annotations/aiperf.nvidia.com~1private-job-uid",
            ] {
                let mut invalid = cm.clone();
                *invalid.pointer_mut(pointer).unwrap() = json!("wrong");
                assert!(verified_completion_key_export_names(&body, &invalid, None).is_err());
            }
        }
    }

    #[test]
    fn completion_child_names_require_parent_binding_and_payload_digest() {
        let binding = PrivateSweepChildBinding {
            run_config_name: "aiperf-child-config".into(),
            run_digest: String::new(),
            parent_name: "sweep".into(),
            parent_uid: "sweep-uid".into(),
            parent_generation: 2,
            worker_replicas: 1,
            total_workers: 1,
            controller_lowers_corpus: false,
            remote_dataset: false,
        };
        let run = json!({"kind": "aiperf.controller-projection", "version": 1, "projection": {"run": {"cfg": {"artifacts": {"export_stem": "sweep-e2e"}}}, "slots": []}}).to_string();
        let binding = PrivateSweepChildBinding {
            run_digest: digest(run.as_bytes()),
            ..binding
        };
        let mut cm = json!({"immutable": true, "data": {"run_config.json": run}, "metadata": {
            "annotations": {
                "aiperf.nvidia.com/private-run-digest": binding.run_digest,
                "aiperf.nvidia.com/private-sweep-name": "sweep",
                "aiperf.nvidia.com/private-sweep-uid": "sweep-uid",
                "aiperf.nvidia.com/private-sweep-generation": "2"
            }, "ownerReferences": [{"apiVersion": "aiperf.nvidia.com/v1alpha1",
                "kind": "AIPerfSweep", "name": "sweep", "uid": "sweep-uid", "controller": true}]
        }});
        let names = verified_completion_key_export_names(&json!({}), &cm, Some(&binding)).unwrap();
        assert_eq!(names.json_name, "sweep-e2e.json");
        cm["data"]["run_config.json"] = json!("{}");
        assert!(verified_completion_key_export_names(&json!({}), &cm, Some(&binding)).is_err());
    }
    use crate::operator::config::OperatorConfig;
    use crate::operator::engine::{
        clock::EngineClock,
        events::EventSink,
        handler::{HandlerKind, Reason},
        patch::Patch,
    };
    use crate::operator::handlers::fake_kube::{FakeKube, scripted_transport};
    use crate::operator::handlers::sweep::stage::decode_stage_record;
    use base64::engine::general_purpose::STANDARD;
    use std::{collections::BTreeMap, rc::Rc, sync::Arc};

    fn payload() -> Value {
        let run = "opaque-public-projection";
        json!({"schemaVersion": MATERIALIZATION_VERSION, "sourceDigest": format!("sha256:{}", "b".repeat(64)),
            "jobName": "opaque-job", "jobNamespace": "bench", "jobUid": "job-uid", "jobGeneration": 7,
            "runConfig": run, "remoteDataset": false, "runDigest": digest(run.as_bytes()), "workerReplicas": 2, "totalWorkers": 20,
            "memoryEstimate": {"controllerPeakMib": 225, "workerPeakMib": 900, "warnings": []},
            "endpointProbe": {"checked": false, "reachable": false, "dnsFailed": false}, "serverMetricsEnabled": false, "executionSlots": "e30="})
    }

    fn body() -> Value {
        json!({"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob", "metadata": {
            "name": "opaque-job", "namespace": "bench", "uid": "job-uid", "generation": 7,
            "creationTimestamp": "2026-09-22T00:00:00Z", "resourceVersion": "17"},
            "spec": {"benchmark": {"opaque": ["{{ untouched }}"]}, "image": "registry.example/aiperf:latest",
                "podTemplate": {"nodeSelector": {"pool": "benchmark"}}}})
    }

    #[allow(clippy::arc_with_non_send_sync)] // HandlerContext is deliberately LocalSet-bound.
    fn context_with_binary(
        client: kube::Client,
        binary: std::path::PathBuf,
    ) -> (HandlerContext, tempfile::TempDir) {
        let root = tempfile::tempdir().unwrap();
        let index = crate::runs_index::RunsIndex::open(&root.path().join("index.sqlite")).unwrap();
        let clock = EngineClock::simulated(
            Rc::new(aiperf_core::clock::SimClock::new()),
            1_700_000_000_000_000_000,
        )
        .unwrap();
        (
            HandlerContext::new(
                client,
                clock,
                Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
                Arc::new(ManifestEnvironment::default()),
                root.path().to_owned(),
                Arc::new(index),
                Rc::new(crate::operator::engine::cancellation::CancellationRegistry::new(200)),
                Some(binary),
            ),
            root,
        )
    }

    fn context(client: kube::Client) -> (HandlerContext, tempfile::TempDir) {
        context_with_binary(client, std::path::PathBuf::from("/unused/native-aiperf"))
    }

    fn args(ctx: &HandlerContext, body: Value) -> HandlerArgs {
        HandlerArgs {
            kind: HandlerKind::Cause(Reason::Create),
            body: Rc::new(body),
            patch: Rc::new(std::cell::RefCell::new(Patch::new())),
            old: Rc::new(None),
            new: Rc::new(None),
            diff: Rc::new(Vec::new()),
            initial: false,
            deleted: false,
            event_type: None,
            retry: 0,
            started_utc_ns: ctx.clock().now_utc_ns(),
            runtime: Duration::ZERO,
            events: EventSink::detached(),
            clock: ctx.clock().clone(),
        }
    }

    fn inert_client() -> kube::Client {
        crate::operator::handlers::fake_kube::initialize_crypto_provider();
        kube::Client::try_from(kube::Config::new("http://127.0.0.1:1".parse().unwrap())).unwrap()
    }

    #[tokio::test]
    async fn only_known_remote_preflight_failure_marks_dataset_unready() {
        use crate::operator::handlers::preflight::{CheckResult, CheckStatus, PreflightReport};
        let (ctx, _root) = context(inert_client());
        let args = args(&ctx, body());
        for verdict in [CheckStatus::Fail, CheckStatus::Warn, CheckStatus::Skip] {
            let report = PreflightReport {
                checks: vec![CheckResult::new(
                    "Remote Datasets",
                    verdict,
                    "dataset check",
                )],
            };
            let mut status = StatusBuilder::new(None);
            let outcome = apply_preflight_report(&ctx, &args, &mut status, &report);
            assert_eq!(outcome.is_err(), verdict == CheckStatus::Fail);
            let overlay = status.finalize(&now(&ctx));
            let dataset = overlay["conditions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|condition| condition["type"] == "DatasetReady");
            if verdict == CheckStatus::Fail {
                let dataset = dataset.unwrap();
                assert_eq!(dataset["status"], "False");
                assert_eq!(dataset["reason"], "RemoteDatasetPreflightFailed");
            } else {
                assert!(
                    dataset.is_none(),
                    "uncertainty is not failed acquisition or readiness"
                );
            }
        }
    }

    #[tokio::test]
    async fn endpoint_probe_status_distinguishes_unattempted_from_failed_and_reachable() {
        let (ctx, _root) = context(inert_client());
        let args = args(&ctx, body());
        for (checked, reachable, dns_failed, expected_status, expected_reason) in [
            (false, false, false, "Unknown", "EndpointProbeNotAttempted"),
            (false, true, true, "Unknown", "EndpointProbeNotAttempted"),
            (true, false, false, "False", "EndpointUnreachable"),
            (true, true, false, "True", "EndpointReachable"),
            (true, false, true, "False", "EndpointDNSResolutionFailed"),
        ] {
            // An old False must be replaced when no probe was attempted.
            let mut status = StatusBuilder::new(Some(&json!({"conditions": [{
                "type": "EndpointReachable", "status": "False", "reason": "EndpointUnreachable"
            }]})));
            let result = apply_endpoint_probe(
                &ctx,
                &args,
                &mut status,
                &NativeEndpointProbe {
                    checked,
                    reachable,
                    dns_failed,
                },
            );
            assert_eq!(result.is_err(), checked && dns_failed);
            let overlay = status.finalize(&now(&ctx));
            let condition = overlay["conditions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|condition| condition["type"] == "EndpointReachable")
                .unwrap();
            assert_eq!(condition["status"], expected_status);
            assert_eq!(condition["reason"], expected_reason);
        }
    }

    #[test]
    fn materialization_is_closed_bounded_and_never_debugs_private_slots() {
        let mut value = payload();
        value["executionSlots"] = json!(STANDARD.encode(b"private-slot-canary"));
        let parsed =
            parse_native_job_materialization(&serde_json::to_vec(&value).unwrap()).unwrap();
        assert_eq!(parsed.execution_slots, b"private-slot-canary");
        assert!(!format!("{parsed:?}").contains("private-slot-canary"));
        for (pointer, invalid) in [
            ("/runDigest", json!(format!("sha256:{}", "0".repeat(64)))),
            ("/workerReplicas", json!(true)),
            ("/workerReplicas", json!(10_001)),
            ("/memoryEstimate/workerPeakMib", json!(0)),
            ("/endpointProbe/checked", json!(1)),
            ("/executionSlots", json!("private-invalid-canary!")),
            ("/jobGeneration", json!(0)),
        ] {
            let mut invalid_payload = value.clone();
            *invalid_payload.pointer_mut(pointer).unwrap() = invalid;
            let error =
                parse_native_job_materialization(&serde_json::to_vec(&invalid_payload).unwrap())
                    .unwrap_err();
            assert!(matches!(error, NativeMaterializationError::Protocol));
            assert!(!error.to_string().contains("canary"));
        }
        value["unexpected"] = json!(1);
        assert!(parse_native_job_materialization(&serde_json::to_vec(&value).unwrap()).is_err());
    }

    #[test]
    fn materialization_requires_the_server_metrics_switch() {
        let mut value = payload();
        value["serverMetricsEnabled"] = json!(true);
        let parsed =
            parse_native_job_materialization(&serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(parsed.server_metrics_enabled);
        value
            .as_object_mut()
            .unwrap()
            .remove("serverMetricsEnabled");
        assert!(matches!(
            parse_native_job_materialization(&serde_json::to_vec(&value).unwrap()),
            Err(NativeMaterializationError::Protocol)
        ));
    }

    #[test]
    fn near_limit_escaped_run_is_accepted_without_decoding() {
        let mut value = payload();
        let run = "\"".repeat(1_048_576 - 128);
        value["runConfig"] = json!(run);
        value["runDigest"] = json!(digest(run.as_bytes()));
        assert_eq!(
            parse_native_job_materialization(&serde_json::to_vec(&value).unwrap())
                .unwrap()
                .run_config,
            run
        );
    }

    #[test]
    fn retry_stable_request_ignores_status_and_mutable_metadata() {
        let original = body();
        let expected = materialization_request(&original).unwrap();
        let mut changed = original.clone();
        changed["status"] = json!({"phase":"Running"});
        changed["metadata"]["resourceVersion"] = json!("999");
        changed["metadata"]["annotations"] = json!({"kopf.zalando.org/progress":"changed"});
        assert_eq!(materialization_request(&changed).unwrap(), expected);
        assert_eq!(expected["spec"], original["spec"]);
        changed["metadata"]
            .as_object_mut()
            .unwrap()
            .remove("creationTimestamp");
        assert!(materialization_request(&changed).is_err());
    }

    #[test]
    fn native_rejection_classes_keep_only_safe_diagnostics() {
        let request = body();
        for (code, stderr, rejected) in [
            (2, b"".as_slice(), true),
            (-libc::SIGABRT, b"".as_slice(), true),
            (1, b"memory allocation of 123 bytes failed".as_slice(), true),
            (7, b"unavailable".as_slice(), false),
        ] {
            let result =
                interpret_native_outcome(b"not a report", stderr, code, &request, b"request");
            if rejected {
                assert!(matches!(
                    result,
                    Err(NativeMaterializationError::Rejected { .. })
                ));
            } else {
                assert!(matches!(
                    result,
                    Err(NativeMaterializationError::Transport(_))
                ));
            }
        }
        assert!(matches!(
            interpret_native_outcome(b"not a report", b"", -libc::SIGABRT, &request, b"request"),
            Err(NativeMaterializationError::Rejected { reason: Some(reason) })
                if reason == "materializer aborted while expanding Config-v2 templates"
        ));
        assert!(matches!(
            interpret_native_outcome(
                b"not a report",
                b"memory allocation of 123 bytes failed",
                1,
                &request,
                b"request"
            ),
            Err(NativeMaterializationError::Rejected { reason: Some(reason) })
                if reason == "materializer exceeded its memory cap (AIPERF_MATERIALIZER_MAX_DATA_BYTES) while expanding Config-v2 templates"
        ));
        let report = json!({"schemaVersion":"aiperf.kube-config-rejection.v1","diagnostics":[{
            "path":"benchmark","code":"invalid_value","message":"environment reference requires a default"}],"truncated":false});
        assert!(
            matches!(interpret_native_outcome(&serde_json::to_vec(&report).unwrap(),b"ignored-private-canary",2,&request,b"request"),
            Err(NativeMaterializationError::Rejected{reason:Some(reason)}) if reason == ENVIRONMENT_REFERENCE_REASON)
        );
        assert!(matches!(
            interpret_native_outcome(b"private-malformed-canary", b"", 0, &request, b"request"),
            Err(NativeMaterializationError::Protocol)
        ));
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn actual_native_process_round_trip_keeps_request_and_response_binding() {
        // `materialize_admitted_job` reaches `run_bounded_native_role`, whose
        // child supervisor is `spawn_local`ed onto the engine's single thread,
        // so this test has to run on a `LocalSet` — the same shape production
        // uses, and the reason a plain `#[tokio::test]` panics here.
        tokio::task::LocalSet::new()
            .run_until(async {
                use std::os::unix::fs::PermissionsExt as _;
                let request = body();
                let projected = materialization_request(&request).unwrap();
                let mut response = payload();
                response["sourceDigest"] =
                    json!(digest(&serde_json::to_vec(&projected).unwrap()));
                let fixture = tempfile::tempdir().unwrap();
                let binary = fixture.path().join("materializer");
                let (ctx, _root) = context_with_binary(inert_client(), binary.clone());
                let script = format!(
                    "#!/bin/sh\ntest \"$1\" = --kube-materialize-job || exit 7\ncat >/dev/null\nprintf '%s' '{}'\n",
                    serde_json::to_string(&response).unwrap()
                );
                std::fs::write(&binary, script).unwrap();
                std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o700)).unwrap();
                let materialized = materialize_admitted_job(&ctx, &request).await.unwrap();
                assert_eq!(materialized.run_config, "opaque-public-projection");
                assert_eq!(materialized.worker_replicas, 2);
                response["jobUid"] = json!("replacement");
                let script = format!(
                    "#!/bin/sh\ncat >/dev/null\nprintf '%s' '{}'\n",
                    serde_json::to_string(&response).unwrap()
                );
                std::fs::write(&binary, script).unwrap();
                assert!(matches!(
                    materialize_admitted_job(&ctx, &request).await,
                    Err(NativeMaterializationError::Protocol)
                ));
            })
            .await;
    }

    #[test]
    fn materialization_binding_rejects_each_replaced_identity_component() {
        let mut value = payload();
        let request = body();
        let source = serde_json::to_vec(&request).unwrap();
        value["sourceDigest"] = json!(digest(&source));
        let parsed =
            parse_native_job_materialization(&serde_json::to_vec(&value).unwrap()).unwrap();
        validate_response_binding(&parsed, &request, &source).unwrap();
        for (field, replacement) in [
            ("name", json!("other")),
            ("namespace", json!("other")),
            ("uid", json!("replacement")),
            ("generation", json!(8)),
        ] {
            let mut replaced = request.clone();
            replaced["metadata"][field] = replacement;
            assert!(validate_response_binding(&parsed, &replaced, &source).is_err());
        }
        assert!(validate_response_binding(&parsed, &request, b"different bytes").is_err());
    }

    #[test]
    fn jobset_uses_only_placement_and_keeps_opaque_run_in_configmap() {
        let parsed =
            parse_native_job_materialization(&serde_json::to_vec(&payload()).unwrap()).unwrap();
        let body = body();
        let manifest = native_materialized_jobset_manifest(
            &body,
            "bench",
            "job-uid",
            &parsed,
            ManifestEnvironment::default(),
        )
        .unwrap();
        assert_eq!(manifest["metadata"]["ownerReferences"][0]["uid"], "job-uid");
        assert_eq!(manifest["spec"]["replicatedJobs"][1]["replicas"], 2);
        assert_eq!(
            manifest
                .pointer(
                    "/spec/replicatedJobs/0/template/spec/template/spec/volumes/0/configMap/name"
                )
                .unwrap(),
            "aiperf-opaque-job-config"
        );
        assert_eq!(
            manifest
                .pointer("/spec/replicatedJobs/0/template/spec/template/spec/nodeSelector/pool")
                .unwrap(),
            "benchmark"
        );
        let cm = configmap_manifest(&body, "bench", "job-uid", &parsed).unwrap();
        assert_eq!(cm["immutable"], true);
        assert_eq!(cm["data"]["run_config.json"], "opaque-public-projection");
        assert_eq!(
            cm["metadata"]["annotations"]["aiperf.nvidia.com/private-job-generation"],
            "7"
        );
    }

    #[test]
    fn corpus_bind_materialization_projects_only_the_controller_env() {
        let render = |materialized: &NativeJobMaterialization| {
            native_materialized_jobset_manifest(
                &body(),
                "bench",
                "job-uid",
                materialized,
                ManifestEnvironment::default(),
            )
            .unwrap()
        };
        let mut response = payload();
        let disabled =
            parse_native_job_materialization(&serde_json::to_vec(&response).unwrap()).unwrap();
        assert!(disabled.controller_hub_http_bind.is_none());
        let baseline = render(&disabled);
        assert!(
            !baseline
                .to_string()
                .contains("AIPERF_DISTRIBUTED_HUB_HTTP_BIND")
        );

        response["controllerHubHttpBind"] = json!("0.0.0.0:9700");
        let enabled =
            parse_native_job_materialization(&serde_json::to_vec(&response).unwrap()).unwrap();
        let mut manifest = render(&enabled);
        let env = manifest
            .pointer_mut("/spec/replicatedJobs/0/template/spec/template/spec/containers/0/env")
            .unwrap()
            .as_array_mut()
            .unwrap();
        let index = env
            .iter()
            .position(|entry| entry["name"] == "AIPERF_DISTRIBUTED_HUB_HTTP_BIND")
            .unwrap();
        assert_eq!(env.remove(index)["value"], "0.0.0.0:9700");
        // Removing the single controller entry yields the exact disabled
        // manifest: workers, sidecars and every other field are unchanged.
        assert_eq!(manifest, baseline);

        let mut authored = body();
        authored["spec"]["podTemplate"]["env"] = json!([
            {"name": "AIPERF_DISTRIBUTED_HUB_HTTP_BIND", "value": "127.0.0.1:9701"}
        ]);
        let manifest = native_materialized_jobset_manifest(
            &authored,
            "bench",
            "job-uid",
            &enabled,
            ManifestEnvironment::default(),
        )
        .unwrap();
        let env = manifest
            .pointer("/spec/replicatedJobs/0/template/spec/template/spec/containers/0/env")
            .unwrap()
            .as_array()
            .unwrap();
        let binds: Vec<_> = env
            .iter()
            .filter(|entry| entry["name"] == "AIPERF_DISTRIBUTED_HUB_HTTP_BIND")
            .collect();
        assert_eq!(binds.len(), 1);
        assert_eq!(binds[0]["value"], "127.0.0.1:9701");
    }

    #[test]
    fn strict_placement_keeps_alias_intent_and_validates_policy_and_retention() {
        let mut body = body();
        body["spec"]["podTemplate"] = json!({"node_selector":{"pool":"benchmark"}});
        body["spec"]["scheduling"] = json!({"queue_name":"queue"});
        body["spec"]["imagePullPolicy"] = json!("aLwAyS");
        body["spec"]["resultsTtlDays"] = json!(365);
        let parsed = native_materialized_jobset_spec(
            &body,
            "bench",
            "uid",
            2,
            ManifestEnvironment::default(),
        )
        .unwrap();
        assert_eq!(
            parsed.pod_template.node_selector.get("pool").unwrap(),
            "benchmark"
        );
        assert_eq!(parsed.scheduling.queue_name.as_deref(), Some("queue"));
        assert_eq!(parsed.image_pull_policy.as_deref(), Some("Always"));
        // Only the declared `1..=365` domain refuses; the oracle's lax
        // coercion admits `true` (1) and a quoted `"30"`, so they are NOT
        // invalid here.
        for invalid in [json!(0), json!(366)] {
            body["spec"]["resultsTtlDays"] = invalid;
            assert!(
                native_materialized_jobset_spec(
                    &body,
                    "bench",
                    "uid",
                    2,
                    ManifestEnvironment::default()
                )
                .is_err()
            );
        }
        body["spec"]["resultsTtlDays"] = Value::Null;
        body["spec"]["imagePullPolicy"] = json!("invalid");
        assert!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .is_err()
        );
        body["spec"]["imagePullPolicy"] = Value::Null;
        body["spec"]["podTemplate"]["unknown"] = json!(true);
        assert!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .is_err()
        );
    }

    #[test]
    fn lax_placement_scalars_render_like_the_oracle() {
        // The five spellings the oracle's `extract_kubernetes_placement`
        // coerces through pydantic's lax mode (measured against the pinned
        // oracle, pydantic 2.13.4 / pydantic-core 2.46.4): the create path
        // consumes the same single lax implementation as admission decode, so
        // it renders every one instead of refusing it.
        let mut body = body();
        body["spec"]["keepFailedPods"] = json!("true");
        body["spec"]["ttlSecondsAfterFinished"] = json!("300");
        body["spec"]["resultsTtlDays"] = json!("7");
        body["spec"]["podTemplate"] = json!({
            "shareProcessNamespace": "true",
            "terminationGracePeriodSeconds": "30",
        });
        let parsed = native_materialized_jobset_spec(
            &body,
            "bench",
            "uid",
            2,
            ManifestEnvironment::default(),
        )
        .expect("the oracle-lax spellings render");
        assert!(parsed.keep_failed_pods);
        assert_eq!(parsed.ttl_seconds, Some(300));
        assert!(parsed.pod_template.share_process_namespace);
        assert_eq!(
            parsed.pod_template.termination_grace_period_seconds,
            Some(30)
        );

        // The oracle's wider lax grammar comes along with the same reader.
        body["spec"]["resultsTtlDays"] = json!(true); // True coerces to 1
        body["spec"]["ttlSecondsAfterFinished"] = json!(30.0);
        assert!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .is_ok()
        );
    }

    #[test]
    fn lax_placement_scalars_still_refuse_what_the_oracle_refuses() {
        let mut body = body();
        // pydantic's bool strings are never trimmed, and the set is closed.
        for bad in [json!(" true"), json!("tru"), json!(2)] {
            body["spec"]["keepFailedPods"] = bad.clone();
            assert!(
                native_materialized_jobset_spec(
                    &body,
                    "bench",
                    "uid",
                    2,
                    ManifestEnvironment::default()
                )
                .is_err(),
                "keepFailedPods={bad} must be refused like the oracle"
            );
        }
        body["spec"]
            .as_object_mut()
            .unwrap()
            .remove("keepFailedPods");
        // A fractional TTL is not an integer on either side.
        body["spec"]["ttlSecondsAfterFinished"] = json!("30.5");
        assert!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .is_err()
        );
        body["spec"]
            .as_object_mut()
            .unwrap()
            .remove("ttlSecondsAfterFinished");
        // A quoted negative grace period coerces, then fails the ge=0 domain
        // with the oracle's own constraint text.
        body["spec"]["podTemplate"] = json!({"terminationGracePeriodSeconds": "-30"});
        assert_eq!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .unwrap_err(),
            "podTemplate.terminationGracePeriodSeconds: Input should be greater than or equal to 0"
        );
    }

    #[test]
    fn the_status_publication_writes_the_coerced_results_ttl() {
        // The oracle publishes the validated DeploymentConfig value:
        // a quoted "7" publishes 7, and absent/null/non-positive publish
        // nothing (Python truthiness on a value already range-validated).
        let with_camel = |value: Value| json!({"resultsTtlDays": value});
        assert_eq!(
            published_results_ttl_days(Some(&with_camel(json!("7")))),
            Some(7)
        );
        assert_eq!(
            published_results_ttl_days(Some(&with_camel(json!(7)))),
            Some(7)
        );
        assert_eq!(
            published_results_ttl_days(Some(&json!({"results_ttl_days": "30"}))),
            Some(30)
        );
        assert_eq!(
            published_results_ttl_days(Some(&with_camel(json!(0)))),
            None
        );
        assert_eq!(
            published_results_ttl_days(Some(&with_camel(Value::Null))),
            None
        );
        assert_eq!(
            published_results_ttl_days(Some(&with_camel(json!("later")))),
            None
        );
        assert_eq!(published_results_ttl_days(None), None);
    }

    #[test]
    fn an_out_of_domain_dns_policy_or_negative_grace_period_fails_the_cr_closed() {
        // The oracle validates both on `PodTemplateConfig` itself, so the CR is
        // refused at admission with the oracle's own constraint text rather than
        // the operator rendering a JobSet the apiserver then rejects. This is
        // the path both AIPerfJob and a private sweep child take.
        let mut body = body();
        body["spec"]["podTemplate"]["dnsPolicy"] = json!("Bogus");
        assert_eq!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .unwrap_err(),
            "podTemplate.dnsPolicy: Input should be 'ClusterFirst', \
             'ClusterFirstWithHostNet', 'Default' or 'None'"
        );
        body["spec"]["podTemplate"] = json!({"terminationGracePeriodSeconds": -5});
        assert_eq!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .unwrap_err(),
            "podTemplate.terminationGracePeriodSeconds: Input should be greater than or equal to 0"
        );
        // The accepted values still render.
        body["spec"]["podTemplate"] = json!({
            "dnsPolicy": "None",
            "terminationGracePeriodSeconds": 0,
        });
        assert!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .is_ok()
        );
    }

    #[test]
    fn creation_rejects_escalation_instead_of_silently_stripping_it() {
        for field in ["containerSecurityContext", "podSecurityContext"] {
            let mut body = body();
            body["spec"]["podTemplate"][field] = json!({"runAsUser":0});
            let error = native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default(),
            )
            .unwrap_err();
            assert!(error.contains("privilege-escalating value"));
        }
        let mut body = body();
        body["spec"]["podTemplate"]["extraPodSpec"] = json!({"hostNetwork":false,"containers":[]});
        assert_eq!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .unwrap_err(),
            "extraPodSpec may not override security-critical PodSpec keys: containers, hostNetwork. Use the typed podTemplate fields instead."
        );
        body["spec"]["podTemplate"]
            .as_object_mut()
            .unwrap()
            .remove("extraPodSpec");
        body["spec"]["podTemplate"]["containerSecurityContext"] =
            json!({"readOnlyRootFilesystem":false,"capabilities":{"add":["SYS_ADMIN"]}});
        assert!(
            native_materialized_jobset_spec(
                &body,
                "bench",
                "uid",
                2,
                ManifestEnvironment::default()
            )
            .is_ok()
        );
    }

    fn private_body() -> Value {
        let mut body = body();
        body["metadata"]["annotations"] = json!({"aiperf.nvidia.com/private-sweep-child": "v1",
            "aiperf.nvidia.com/private-run-config": "aiperf-opaque-job-config",
            "aiperf.nvidia.com/private-run-digest": format!("sha256:{}", "a".repeat(64)),
            "aiperf.nvidia.com/private-sweep-name": "tuning", "aiperf.nvidia.com/private-sweep-uid": "sweep-uid",
            "aiperf.nvidia.com/private-sweep-generation": "7", "aiperf.nvidia.com/private-worker-replicas": "3",
            "aiperf.nvidia.com/private-total-workers": "20", "aiperf.nvidia.com/private-remote-dataset": "true"});
        body["metadata"]["ownerReferences"] = json!([{"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfSweep",
            "name":"tuning", "uid":"sweep-uid", "controller":true}]);
        body
    }

    #[tokio::test(flavor = "current_thread")]
    async fn private_child_refuses_expired_remote_input_before_creating_workload_resources() {
        let mut body = private_body();
        body["spec"]["benchmark"]["datasets"] = json!([{
            "path":"https://must-not-contact.invalid/data?sig=private-canary&Expires=1"
        }]);
        let configmap = json!({"apiVersion":"v1","kind":"ConfigMap","immutable":true,
            "data":{"run_config.json":"opaque-private-run"},"metadata":{
                "name":"aiperf-opaque-job-config","namespace":"bench",
                "annotations":body["metadata"]["annotations"],
                "ownerReferences":body["metadata"]["ownerReferences"]}});
        // Only the existing ConfigMap read is permitted. Skipping the new
        // private-path check would attempt RBAC/bootstrap/JobSet creation.
        let (client, server) = scripted_transport(vec![(200, configmap)]).await;
        let (ctx, _root) = context(client);
        let args = args(&ctx, body);
        let error = on_create(&ctx, args.clone()).await.unwrap_err();
        assert!(matches!(error, HandlerError::Permanent { .. }));
        assert!(error.to_string().contains("expired"));
        assert!(!error.to_string().contains("private-canary"));
        {
            let patch = args.patch.borrow();
            assert_eq!(patch.overlay["status"]["phase"], "Failed");
            let conditions = patch.overlay["status"]["conditions"].as_array().unwrap();
            for (kind, reason) in [
                ("DatasetReady", "RemoteDatasetPreflightFailed"),
                ("PreflightPassed", "PreflightFailed"),
            ] {
                assert!(conditions.iter().any(|condition| {
                    condition["type"] == kind
                        && condition["status"] == "False"
                        && condition["reason"] == reason
                }));
            }
        }
        server.await.unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn private_child_local_remote_check_does_not_claim_cluster_preflight_or_readiness() {
        let (ctx, _root) = context(inert_client());
        let body = private_body();
        let binding = private_sweep_child_binding(&body).unwrap().unwrap();
        let manifest = private_sweep_child_jobset_manifest(
            &body,
            "bench",
            "job-uid",
            &binding,
            ctx.manifest().clone(),
        )
        .unwrap();
        let template = crate::operator::objects::placement::PodTemplateConfig::from_value(
            &body["spec"]["podTemplate"],
        );
        let args = args(&ctx, body);
        let mut status = StatusBuilder::new(None);
        run_private_remote_dataset_preflight(&ctx, &args, &mut status, &template, &manifest)
            .await
            .unwrap();
        let overlay = status.finalize(&now(&ctx));
        assert!(
            overlay["conditions"]
                .as_array()
                .into_iter()
                .flatten()
                .all(|condition| {
                    condition["type"] != "DatasetReady" && condition["type"] != "PreflightPassed"
                })
        );
    }

    #[test]
    fn private_binding_and_configmap_require_exact_parent_fences() {
        let body = private_body();
        let binding = private_sweep_child_binding(&body).unwrap().unwrap();
        let manifest = private_sweep_child_jobset_manifest(
            &body,
            "bench",
            "job-uid",
            &binding,
            ManifestEnvironment::default(),
        )
        .unwrap();
        assert_eq!(manifest["spec"]["replicatedJobs"][1]["replicas"], 3);
        for job in manifest["spec"]["replicatedJobs"]
            .as_array()
            .expect("replicated jobs")
        {
            let rendered = job.to_string();
            for expected in [
                "AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS",
                "AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS",
                "AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS",
            ] {
                assert!(
                    rendered.contains(expected),
                    "missing {expected}: {rendered}"
                );
            }
            let pod = &job["template"]["spec"]["template"]["spec"];
            let init = pod["initContainers"]
                .as_array()
                .expect("init containers")
                .iter()
                .find(|init| init["name"] == "remote-cache-init")
                .expect("each role has a private cache initializer");
            assert_eq!(init["securityContext"]["runAsNonRoot"], true);
            assert_eq!(
                init["securityContext"]["capabilities"]["drop"],
                json!(["ALL"])
            );
            let mounts = pod["containers"][0]["volumeMounts"]
                .as_array()
                .expect("workload mounts");
            assert!(mounts.iter().any(|mount| {
                mount["mountPath"] == "/run/aiperf/remote-cache" && mount["subPath"] == "private"
            }));
        }
        let worker_env = manifest["spec"]["replicatedJobs"][1]["template"]["spec"]
            ["template"]["spec"]["containers"][0]["env"]
            .as_array()
            .expect("worker environment");
        assert!(worker_env.iter().any(|entry| {
            entry["name"] == "AIPERF_WORKER_GROUP_COUNT" && entry["value"] == "3"
        }));
        let mut cm = json!({"immutable":true,"data":{"run_config.json":"opaque-not-even-json"},"metadata":{
            "annotations":body["metadata"]["annotations"], "ownerReferences":body["metadata"]["ownerReferences"]}});
        verify_private_config_map_metadata(&cm, &binding).unwrap();
        cm["metadata"]["ownerReferences"][0]["uid"] = json!("replacement");
        assert!(verify_private_config_map_metadata(&cm, &binding).is_err());
        let mut replaced = body;
        replaced["metadata"]["ownerReferences"][0]["uid"] = json!("replacement");
        assert!(private_sweep_child_binding(&replaced).is_err());
    }

    #[test]
    fn stage_record_rejects_noncanonical_and_replaced_bindings() {
        let binding = private_sweep_child_binding(&private_body())
            .unwrap()
            .unwrap();
        let record = json!({"v":1,"parentUid":"sweep-uid","generation":7,"epoch":"1700000000",
            "child":"opaque-job","runDigest":binding.run_digest,"slots":STANDARD.encode(b"private-canary")});
        let encoded = STANDARD.encode(serde_json::to_vec(&record).unwrap());
        let fence = stage_fence(&binding, "opaque-job", "1700000000");
        assert_eq!(
            decode_stage_record(encoded.as_bytes(), &fence)
                .unwrap()
                .slots(),
            b"private-canary"
        );
        let replaced = stage_fence(&binding, "replacement", "1700000000");
        assert!(decode_stage_record(encoded.as_bytes(), &replaced).is_err());
        let pretty = STANDARD.encode(serde_json::to_vec_pretty(&record).unwrap());
        assert!(decode_stage_record(pretty.as_bytes(), &fence).is_err());
    }

    #[test]
    fn execution_slots_tolerate_nonzero_trailing_bits_as_python_does() {
        // Python's `b64decode(..., validate=True)` discards nonzero unused
        // trailing bits: "Zh==" decodes to
        // b"f". The strict STANDARD engine rejects that spelling
        // (`InvalidLastSymbol`), which would permanently refuse a response
        // Python accepts.
        assert!(STANDARD.decode("Zh==").is_err());
        let mut value = payload();
        value["executionSlots"] = json!("Zh==");
        let parsed = parse_native_job_materialization(&serde_json::to_vec(&value).unwrap())
            .expect("the Python-accepted spelling decodes");
        assert_eq!(parsed.execution_slots, b"f");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stage_name_overflow_finalizes_failed_and_refuses_permanently() {
        // Python's `except ValueError` around the private-child create:
        // the staging-Secret name overflow becomes a
        // failed status and a permanent refusal — never the infinite retry an
        // `Unexpected` classification would produce. The runtime is only for
        // the inert kube client's tower buffer; no apiserver call is made.
        let (ctx, _root) = context(inert_client());
        let args = args(&ctx, private_body());
        let mut status = StatusBuilder::new(None);
        let overflow = crate::operator::handlers::sweep::stage::stage_secret_name(&"a".repeat(250))
            .expect_err("an overflowing stage name is refused");
        let error = stage_read_failure(
            &ctx,
            &args,
            &mut status,
            StageReadError::InvalidChildName(overflow),
        );
        assert!(
            matches!(error, HandlerError::Permanent { .. }),
            "a deterministic refusal is permanent, got {error:?}"
        );
        assert_eq!(
            error.to_string(),
            "Invalid private sweep child: sweep staging Secret name exceeds the Kubernetes limit"
        );
        assert_eq!(
            args.patch.borrow().overlay["status"]["phase"],
            json!("Failed")
        );
        assert_eq!(
            args.patch.borrow().overlay["status"]["error"],
            json!("sweep staging Secret name exceeds the Kubernetes limit")
        );
    }

    #[tokio::test]
    async fn identity_delete_sends_uid_precondition_and_conflict_abandons() {
        for code in [200, 404, 409, 500] {
            let jobset = json!({"apiVersion":"jobset.x-k8s.io/v1alpha2", "kind":"JobSet","metadata": {
                "name":"aiperf-opaque-job","namespace":"bench","uid":"js-uid",
                "ownerReferences":[aiperfjob_owner_reference("opaque-job","job-uid")]}});
            let status = json!({"apiVersion":"v1","kind":"Status","status":if code < 400 {"Success"} else {"Failure"},"reason":"Scripted","message":"Scripted","code":code});
            let (client, server) = scripted_transport(vec![(200, jobset), (code, status)]).await;
            let (ctx, _root) = context(client);
            let result = identity::delete_owned_aiperfjob_jobset(
                &ctx,
                "bench",
                "aiperf-opaque-job",
                "opaque-job",
                Some("job-uid"),
                "test",
            )
            .await;
            match code {
                200 | 404 => assert!(result.unwrap()),
                409 => assert!(!result.unwrap()),
                _ => assert!(
                    matches!(result,Err(HandlerError::Temporary{delay:Some(delay),..}) if delay == Duration::from_secs(15))
                ),
            }
            let requests = server.await.unwrap();
            assert!(requests[1].0.starts_with(
                "DELETE /apis/jobset.x-k8s.io/v1alpha2/namespaces/bench/jobsets/aiperf-opaque-job"
            ));
            assert_eq!(requests[1].1["preconditions"]["uid"], "js-uid");
        }
    }

    #[tokio::test]
    async fn parent_identity_read_rejects_replacement_absence_and_missing_version() {
        for (code, mut response) in [
            (200, body()),
            (
                404,
                json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"NotFound","message":"gone","code":404}),
            ),
            (
                500,
                json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"InternalError","message":"failure","code":500}),
            ),
        ] {
            if code == 200 {
                response["metadata"]["uid"] = json!("replacement");
            }
            let (client, server) = scripted_transport(vec![(code, response)]).await;
            let (ctx, _root) = context(client);
            let result = identity::current_aiperfjob_resource_version(
                &ctx,
                "bench",
                "opaque-job",
                Some("job-uid"),
            )
            .await;
            if code == 500 {
                assert!(matches!(result, Err(identity::IdentityError::Retry(_))));
            } else {
                assert!(matches!(result, Err(identity::IdentityError::Stale(_))));
            }
            server.await.unwrap();
        }
        let mut response = body();
        response["metadata"]
            .as_object_mut()
            .unwrap()
            .remove("resourceVersion");
        let (client, server) = scripted_transport(vec![(200, response)]).await;
        let (ctx, _root) = context(client);
        assert!(matches!(
            identity::current_aiperfjob_resource_version(
                &ctx,
                "bench",
                "opaque-job",
                Some("job-uid")
            )
            .await,
            Err(identity::IdentityError::Retry(_))
        ));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn cancelled_creation_retry_keeps_only_identity_not_staged_conditions() {
        let failure = json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"InternalError","message":"failure","code":500});
        let (client, server) = scripted_transport(vec![(500, failure)]).await;
        let (ctx, _root) = context(client);
        let args = args(&ctx, body());
        let mut status = StatusBuilder::new(None);
        condition(
            &ctx,
            &mut status,
            ConditionType::ConfigValid,
            true,
            "NativeMaterialized",
            "Native Config-v2 materialization passed",
        );
        let result =
            finalize_cancelled_creation(&ctx, &args, &mut status, "aiperf-opaque-job").await;
        assert!(
            matches!(result,Err(HandlerError::Temporary{delay:Some(delay),..}) if delay == Duration::from_secs(30))
        );
        assert_eq!(
            args.patch.borrow().overlay,
            json!({"status":{"jobId":"opaque-job","jobSetName":"aiperf-opaque-job"}})
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn cancelled_creation_finalizes_conditions_only_after_successful_reap() {
        let absent = json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"NotFound","message":"gone","code":404});
        let (client, server) = scripted_transport(vec![(404, absent)]).await;
        let (ctx, _root) = context(client);
        let args = args(&ctx, body());
        let mut status = StatusBuilder::new(None);
        condition(
            &ctx,
            &mut status,
            ConditionType::ConfigValid,
            true,
            "NativeMaterialized",
            "Native Config-v2 materialization passed",
        );
        assert_eq!(
            finalize_cancelled_creation(&ctx, &args, &mut status, "aiperf-opaque-job")
                .await
                .unwrap(),
            Some(json!({}))
        );
        assert_eq!(
            args.patch.borrow().overlay["status"]["conditions"][0]["reason"],
            "NativeMaterialized"
        );
        assert_eq!(args.patch.borrow().overlay["status"]["phase"], "Cancelled");
        assert_eq!(args.patch.borrow().fence_uid.as_deref(), Some("job-uid"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn workload_effect_order_waits_on_injected_clock_and_persists_before_execution() {
        use std::{future::Future, sync::Mutex, task::Poll};
        let fake = FakeKube::start().await;
        let (base, _root) = context(fake.client());
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim.clone(), 1_700_000_000_000_000_000).unwrap();
        let ctx = HandlerContext::new(
            base.client().clone(),
            clock,
            Arc::new(OperatorConfig::from_map(&BTreeMap::new()).unwrap()),
            Arc::new(base.manifest().clone()),
            base.results_dir().to_owned(),
            base.index_handle(),
            base.cancellation_handle(),
            Some(base.native_binary().expect("the rig pins a binary")),
        );
        let body = body();
        let args = args(&ctx, body.clone());
        let materialized =
            parse_native_job_materialization(&serde_json::to_vec(&payload()).unwrap()).unwrap();
        let spec =
            native_materialized_jobset_spec(&body, "bench", "job-uid", 2, ctx.manifest().clone())
                .unwrap();
        let cm = configmap_manifest(&body, "bench", "job-uid", &materialized).unwrap();
        let jobset = native_materialized_jobset_manifest(
            &body,
            "bench",
            "job-uid",
            &materialized,
            ctx.manifest().clone(),
        )
        .unwrap();
        let epoch = aiperf_results::results_layout::epoch_key_from_body(&body).unwrap();
        let spec_path = aiperf_results::results_layout::run_dir(
            ctx.results_dir(),
            "bench",
            "opaque-job",
            &epoch,
        )
        .join("job_spec.json");
        let snapshot_path = spec_path.clone();
        let index = ctx.index_handle();
        let observations = Arc::new(Mutex::new(Vec::new()));
        let snapshot_output = Arc::clone(&observations);
        fake.observe(move |request| {
            if request.method == "POST"
                && (request
                    .path
                    .split('?')
                    .next()
                    .unwrap()
                    .ends_with("/secrets")
                    || request
                        .path
                        .split('?')
                        .next()
                        .unwrap()
                        .ends_with("/jobsets"))
            {
                snapshot_output.lock().unwrap().push((
                    request.path.clone(),
                    snapshot_path.is_file(),
                    index
                        .get_run("bench", "opaque-job", &epoch)
                        .unwrap()
                        .is_some(),
                ));
            }
        });
        let mut status = StatusBuilder::new(None);
        apply_endpoint_probe(&ctx, &args, &mut status, &materialized.endpoint_probe).unwrap();
        let operation =
            create_workload(&ctx, &args, &mut status, &materialized, &spec, &cm, &jobset);
        tokio::pin!(operation);
        futures::future::poll_fn(|cx| {
            if let Poll::Ready(result) = operation.as_mut().poll(cx) {
                panic!("workload finished before propagation delay: {result:?}");
            }
            if sim.has_sleepers() {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
        assert_eq!(fake.requests().len(), 3);
        assert!(!spec_path.exists());
        assert_eq!(sim.next_event_time(), Some(10_000_000_000));
        sim.advance_to(10_000_000_000);
        assert_eq!(
            operation.await.unwrap(),
            Some(json!({"jobSetName":"aiperf-opaque-job","workers":20}))
        );
        // 20 workers over 2 pods: the JobSet renders the pod count while the
        // return value, status.workers.total and the Created event report the
        // logical worker-process total.
        assert_eq!(materialized.worker_replicas, 2);
        assert_eq!(materialized.total_workers, 20);
        assert_eq!(jobset["spec"]["replicatedJobs"][1]["replicas"], 2);
        assert_eq!(
            args.patch.borrow().overlay["status"]["workers"],
            json!({"ready": 0, "total": 20})
        );
        assert_eq!(
            created_message("opaque-job", materialized.total_workers),
            "Created benchmark job opaque-job with 20 workers"
        );
        let calls = fake.requests();
        // The only read is the bootstrap Secret adoption probe, which runs
        // before that Secret is created so an existing run never re-reads
        // the tenant Secret.
        let gets: Vec<_> = calls.iter().filter(|call| call.method == "GET").collect();
        assert_eq!(gets.len(), 1, "{gets:?}");
        assert!(
            gets[0]
                .path
                .ends_with("/secrets/aiperf-opaque-job.bootstrap.job-uid"),
            "{}",
            gets[0].path
        );
        let get_index = calls.iter().position(|call| call.method == "GET").unwrap();
        let bootstrap_post = calls
            .iter()
            .position(|call| {
                call.method == "POST"
                    && call.body["metadata"]["name"] == "aiperf-opaque-job.bootstrap.job-uid"
            })
            .expect("bootstrap Secret creation");
        assert!(get_index < bootstrap_post);
        let posts: Vec<_> = calls.iter().filter(|call| call.method != "GET").collect();
        let names: Vec<_> = posts
            .iter()
            .map(|call| {
                assert_eq!(call.method, "POST");
                call.body["metadata"]["name"].as_str().unwrap()
            })
            .collect();
        assert_eq!(
            names,
            [
                "aiperf-opaque-job-role",
                "aiperf-opaque-job-binding",
                "aiperf-opaque-job-config",
                "aiperf-opaque-job.bootstrap.job-uid",
                "aiperf-opaque-job"
            ]
        );
        assert_eq!(
            posts[3].body["metadata"]["labels"]["aiperf.nvidia.com/job-id"],
            "opaque-job"
        );
        let observations = observations.lock().unwrap();
        assert_eq!(observations.len(), 2);
        assert!(observations.iter().all(|(_, disk, index)| *disk && *index));
        assert_eq!(
            args.patch.borrow().overlay["status"]["observedGeneration"],
            7
        );
        assert_eq!(
            args.patch.borrow().overlay["status"]["startTime"],
            "2023-11-14T22:13:30Z"
        );
    }

    #[tokio::test]
    async fn persistence_redacts_file_and_index_before_returning() {
        let (ctx, _root) = context(inert_client());
        let mut body = body();
        body["spec"]["benchmark"]["endpoint"] =
            json!({"apiKey":"private-canary","url":"http://user:password@localhost/path"});
        body["spec"]["benchmark"]["datasets"] = json!([{
            "path": "https://datasets.invalid/input.jsonl?X-Amz-Signature=file-index-canary&part=1"
        }]);
        body["spec"]["inlineRecords"] =
            json!({"entries":[{"json":"record-canary","digest":"digest-canary"}]});
        persist_admitted_spec_and_index(&ctx, &body, "bench", "opaque-job")
            .await
            .unwrap();
        let epoch = aiperf_results::results_layout::epoch_key_from_body(&body).unwrap();
        let path = aiperf_results::results_layout::run_dir(
            ctx.results_dir(),
            "bench",
            "opaque-job",
            &epoch,
        )
        .join("job_spec.json");
        let text = std::fs::read_to_string(path).unwrap();
        for secret in [
            "private-canary",
            "password",
            "file-index-canary",
            "record-canary",
            "digest-canary",
        ] {
            assert!(!text.contains(secret), "{text}");
        }
        assert!(text.contains("X-Amz-Signature=<redacted>&part=1"));
        let stored = ctx
            .index()
            .get_run_spec("bench", "opaque-job", Some(epoch.as_str()))
            .unwrap()
            .expect("persisted run spec");
        assert!(!stored.to_string().contains("file-index-canary"));
        assert_eq!(
            stored["benchmark"]["datasets"][0]["path"],
            "https://datasets.invalid/input.jsonl?X-Amz-Signature=<redacted>&part=1"
        );
        assert!(
            body["spec"]["benchmark"]["datasets"][0]["path"]
                .as_str()
                .unwrap()
                .contains("file-index-canary"),
            "the display copy must not consume the execution credential"
        );
    }

    /// The producer and the consumer must agree end to end. A run whose
    /// admitted spec records an authored `benchmark.artifacts.prefix` is
    /// persisted by the real `persist_admitted_spec_and_index`, named on disk
    /// by the real completion naming authority, and then ingested by the real
    /// `RunsIndex::bootstrap` walk over that same directory tree. The
    /// index-side tests hand-write both the persisted spec and the summary
    /// name, so a change to the persisted spec's shape or to the naming
    /// authority would drop real prefixed runs out of the index while every
    /// hand-written fixture stayed green; this test catches that.
    #[tokio::test]
    async fn persisted_prefix_run_is_ingested_by_the_real_index() {
        let (ctx, _root) = context(inert_client());
        let mut body = body();
        // The CRD admits any string prefix
        // (the operator's `crd-aiperfjob.yaml`);
        // a space-bearing one is the shape a reader-only charset
        // would reject.
        let authored = "my bench";
        body["spec"]["benchmark"]["artifacts"] = json!({ "prefix": authored });
        persist_admitted_spec_and_index(&ctx, &body, "bench", "opaque-job")
            .await
            .unwrap();

        let epoch = aiperf_results::results_layout::epoch_key_from_body(&body).unwrap();
        let run_dir = aiperf_results::results_layout::run_dir(
            ctx.results_dir(),
            "bench",
            "opaque-job",
            &epoch,
        );

        // Name the on-disk summary the way the runtime does: plan time
        // resolves the authored prefix to an export stem with the shared
        // normalizer, and the completion path derives the filename from the
        // verified run's stem rather than from the CR's authoring.
        let stem =
            aiperf_core::model::report::export_prefix::normalize_export_prefix(authored).unwrap();
        assert_eq!(stem, "my bench");
        let run_config = json!({
            "kind": "aiperf.controller-projection", "version": 1,
            "projection": {"run": {"cfg": {"artifacts": {"export_stem": stem}}}, "slots": []},
        })
        .to_string();
        let configmap = run_config_config_map(
            "opaque-job",
            "bench",
            "job-uid",
            7,
            &digest(b"source"),
            &digest(run_config.as_bytes()),
            &run_config,
            &aiperfjob_owner_reference("opaque-job", "job-uid"),
        )
        .unwrap();
        let names = verified_completion_key_export_names(&body, &configmap, None).unwrap();
        assert_eq!(names.json_name.as_ref(), "my bench.json");

        std::fs::write(
            run_dir.join(names.json_name.as_ref()),
            serde_json::to_vec(&json!({
                "input_config": {"benchmark": {"endpoint": {}}},
                "start_time": "2026-01-01T00:00:00+00:00",
                "end_time": "2026-01-01T00:01:00+00:00",
                "metrics": {"request_throughput": {"avg": 3.0, "unit": "req/s"}}
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            run_dir.join(crate::runs_index::READY_MARKER),
            b"{\"ready\": true, \"terminal_phase\": \"Succeeded\"}",
        )
        .unwrap();

        let stats = ctx.index().bootstrap(ctx.results_dir(), false).unwrap();
        assert_eq!(stats.runs_indexed, 1, "the prefixed run must be ingested");
        let row = ctx
            .index()
            .get_run("bench", "opaque-job", &epoch)
            .unwrap()
            .expect("row");
        assert_eq!(row.phase, "Succeeded");
    }

    #[tokio::test]
    async fn bootstrap_failures_preserve_the_distinct_private_child_classification() {
        use crate::operator::engine::error::EngineError;
        use crate::operator::handlers::bootstrap::BootstrapError;
        let (ctx, _root) = context(inert_client());
        for private in [false, true] {
            for error in [
                BootstrapError::Bounds("bounds".into()),
                BootstrapError::Conflict("conflict".into()),
                BootstrapError::Api(EngineError::Transport("unavailable".into())),
            ] {
                let is_bounds = matches!(&error, BootstrapError::Bounds(_));
                let is_api = matches!(&error, BootstrapError::Api(_));
                let args = args(&ctx, body());
                let outcome =
                    bootstrap_error(&ctx, &args, &mut StatusBuilder::new(None), error, private);
                if private && is_bounds {
                    assert!(
                        matches!(outcome,HandlerError::Permanent{message} if message == "private sweep child run material violates its bounds")
                    );
                } else if private {
                    assert!(matches!(outcome, HandlerError::Unexpected { .. }));
                } else if is_api {
                    assert!(
                        matches!(outcome,HandlerError::Temporary{delay:Some(delay),..} if delay == Duration::from_secs(30))
                    );
                } else {
                    assert!(matches!(outcome, HandlerError::Permanent { .. }));
                }
                if private || is_api {
                    assert!(args.patch.borrow().is_empty());
                } else {
                    assert_eq!(args.patch.borrow().overlay["status"]["phase"], "Failed");
                }
            }
        }
    }

    #[tokio::test]
    async fn permanent_failure_has_terminal_timestamp_but_no_observed_generation() {
        let (ctx, _root) = context(inert_client());
        let args = args(&ctx, body());
        let mut status = StatusBuilder::new(None);
        let result = materialization_failure(
            &ctx,
            &args,
            &mut status,
            NativeMaterializationError::Protocol,
        );
        assert!(matches!(result, HandlerError::Permanent { .. }));
        let patch = args.patch.borrow();
        assert_eq!(patch.overlay["status"]["phase"], "Failed");
        assert_eq!(
            patch.overlay["status"]["completionTime"],
            "2023-11-14T22:13:20Z"
        );
        assert!(patch.overlay["status"].get("observedGeneration").is_none());
        assert_eq!(patch.overlay["status"]["currentPhase"], Value::Null);
        let retry_args = args.clone();
        drop(patch);
        retry_args.patch.borrow_mut().overlay = json!({});
        let retry = materialization_failure(
            &ctx,
            &retry_args,
            &mut StatusBuilder::new(None),
            NativeMaterializationError::Transport("unavailable".into()),
        );
        assert!(
            matches!(retry,HandlerError::Temporary{delay:Some(delay),..} if delay == Duration::from_secs(30))
        );
        assert!(retry_args.patch.borrow().is_empty());
    }

    /// `PreflightHasWarnings` is negative-polarity: the healthy state is
    /// `False`/`NoWarnings` and a real warning is `True`/`PreflightWarnings`.
    ///
    /// The operator UI derives its diagnostics warning count from these exact
    /// values, so a producer that flipped them would silently invert the badge
    /// (healthy counted as a warning, the warning not counted). This is the
    /// producer-side half of that contract; the UI-side half asserts that
    /// `False` counts zero and `True` counts one.
    #[tokio::test]
    async fn preflight_warning_condition_is_false_when_clean_and_true_when_warned() {
        use crate::operator::handlers::preflight::{CheckResult, CheckStatus, PreflightReport};

        let (ctx, _root) = context(inert_client());
        let args = args(&ctx, body());

        let mut clean = StatusBuilder::new(None);
        let mut report = PreflightReport::default();
        report.add(CheckResult::new(
            "memory",
            CheckStatus::Pass,
            "peak within the rendered limit",
        ));
        apply_preflight_report(&ctx, &args, &mut clean, &report).unwrap();
        let overlay = clean.finalize("2023-11-14T22:13:20Z");
        let condition = overlay["conditions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|condition| condition["type"] == "PreflightHasWarnings")
            .expect("the create handler always writes PreflightHasWarnings");
        assert_eq!(condition["status"], "False");
        assert_eq!(condition["reason"], "NoWarnings");

        let mut warned = StatusBuilder::new(None);
        let mut report = PreflightReport::default();
        report.add(CheckResult::new(
            "memory",
            CheckStatus::Warn,
            "peak within 15% of the rendered limit",
        ));
        apply_preflight_report(&ctx, &args, &mut warned, &report).unwrap();
        let overlay = warned.finalize("2023-11-14T22:13:20Z");
        let condition = overlay["conditions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|condition| condition["type"] == "PreflightHasWarnings")
            .expect("the create handler always writes PreflightHasWarnings");
        assert_eq!(condition["status"], "True");
        assert_eq!(condition["reason"], "PreflightWarnings");
    }
}
