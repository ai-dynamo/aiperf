// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerfJob monitor: the heartbeat watchdog, the monitor tick, the
//! startup-issue two-phase commit, and the watch-driven status writers.
//!
//! The port of the Python AIPerf operator's monitor handler. Decorator-free by
//! design — the registrations live in `registration.rs`.
//!
//! # There is no unconditional monitor timer
//!
//! [`heartbeat_watchdog`] is the only path into [`monitor_progress`]. The
//! gate opens on a stale `aiperf.nvidia.com/controller-heartbeat` annotation
//! (`AIPERF_K8S_CONTROLLER_HEARTBEAT_EXPIRY_SECONDS`, default 30 s), a due
//! `spec.timeoutSeconds`, or an orphaned completion claim (one this process
//! never resolved: the operator crashed between stamping it and converging
//! `handle_completion`, and controller liveness says nothing about that).
//! A per-tick poll would re-open the races event-driven completion avoids.
//! Registration must therefore wire [`heartbeat_watchdog`] and never
//! [`monitor_progress`] directly (the registry assertion in the Python
//! suite).
//!
//! No native producer refreshes the heartbeat annotation, which keeps the
//! monitor unsuppressed so snapshots keep publishing. The reader serves CRs
//! that carry the annotation; without it the freshness reference
//! is `metadata.creationTimestamp` (then `status.startTime`), so the gate
//! opens once the CR is older than the expiry.
//!
//! # Patch discipline
//!
//! Two different write paths, exactly as in Python:
//!
//! * The tick stages into the cycle's merge patch. Python writes into the
//!   kopf patch as it goes and calls `patch.clear()` on every error path so
//!   kopf's `patch_and_check` cannot 409 the timer into `forever_stopped`.
//!   Here the tick stages into a [`StagedStatus`]
//!   buffer plus a single `metadata.resourceVersion` fence in the engine
//!   patch; the buffer flushes into the engine patch only on the success
//!   path, and every error path wipes the fence. The observable result is
//!   identical: success applies the staged status, failure applies nothing.
//! * The watch-driven handlers never touch the cycle patch. They commit
//!   through [`patch_event_status`]: a JSON patch with `test` ops on
//!   `/metadata/uid`, `/metadata/resourceVersion`, `/status/phase` plus
//!   caller-supplied status/annotation tests; 404 → `false`; 409/422 →
//!   retry 1.0 s; other rejections and transport failures → retry 5.0 s.
//!
//! # The recovery flows
//!
//! Orphan-claim recovery (tick step 1), terminated-controller salvage (tick
//! and Pod event), and sidecar export recovery (tick) run through
//! `crate::operator::handlers::completion` (claim + `handle_completion`) and the engine's
//! fetch-client seam (`crate::operator::engine::fetch_client::fetch_clients`,
//! installed at operator startup). A handler running without an installed
//! cache treats the HTTP probes as "no evidence" and never fabricates a
//! recovery.

use std::{cell::RefCell, path::Path, rc::Rc, time::Duration};

use crate::operator::config::OperatorConfig;
use crate::operator::engine::{
    cancellation::CancellationRegistry,
    clock::EngineClock,
    error::HandlerError,
    events::{EventSink, EventType},
    fetch_client::fetch_clients,
    handler::{HandlerArgs, HandlerOutcome},
    patch::Patch,
};
use crate::operator::handlers::reconcile::{
    claims,
    jobset_failure::{self, JobSetFailureSide},
    results_flags::KeyExportNames,
    startup_issue::{
        self, PodStartupIssue, STARTUP_ISSUE_STATUS_KEY, StartupIssueDecision, StartupThresholds,
    },
    status_builder::StatusBuilder,
    status_merge, timestamp,
};
use aiperf_core::cpython_compat::repr::{python_strip, value_is_truthy};
use aiperf_core::kubernetes_contracts::{
    status::{ConditionStatus, ConditionType, Phase},
    vocabulary::{annotations, containers, cr, jobset, jobset_labels, kueue_labels},
};
use aiperf_workloads::dataset::remote::startup::{
    MAX_TERMINATION_MESSAGE_BYTES, POD_PREFIX as DATASET_MANAGER_POD_PREFIX,
};
use chrono::{DateTime, Utc};
use kube::{
    Api,
    api::{ApiResource, DynamicObject, ListParams, Patch as KubePatch, PatchParams},
    core::GroupVersionKind,
};
use serde_json::{Map, Value, json};
use tracing::{debug, info, warn};

use crate::operator::handlers::{
    completion,
    completion_fetch::{ControllerFetchResult, fetch_results_with_retry, split_downloaded},
    context::HandlerContext,
    identity::{self, IdentityError},
};

// ---------------------------------------------------------------------------
// Clock and configuration plumbing
// ---------------------------------------------------------------------------

/// The tick's UTC instant, projected through the injected clock.
fn clock_now(clock: &EngineClock) -> DateTime<Utc> {
    DateTime::from_timestamp_nanos(clock.now_utc_ns())
}

/// The tick's timestamp string (`status.*Time`, condition transitions).
fn now_string(clock: &EngineClock) -> String {
    timestamp::format_timestamp(clock_now(clock))
}

/// The watchdog thresholds, resolved from the operator configuration.
///
/// `AIPERF_K8S_WATCHDOG_*`.
#[must_use]
pub fn startup_thresholds(config: &OperatorConfig) -> StartupThresholds {
    StartupThresholds {
        pending_threshold_seconds: config.watchdog.pending_threshold_seconds,
        pending_critical_threshold_seconds: config.watchdog.pending_critical_threshold_seconds,
        crashloop_restart_threshold: config.watchdog.crashloop_restart_threshold,
    }
}

/// Wipe the cycle patch (`kopf.Patch.clear()`).
///
/// Every `monitor_progress` error path does this so the engine's
/// apply-on-error merge cannot conflict the timer into a permanent stop.
fn clear_engine_patch(patch: &RefCell<Patch>) {
    let mut patch = patch.borrow_mut();
    patch.overlay = Value::Object(Map::new());
    patch.fns.clear();
}

// ---------------------------------------------------------------------------
// Kubernetes API surfaces
// ---------------------------------------------------------------------------

fn dynamic_api(
    ctx: &HandlerContext,
    namespace: &str,
    group: &str,
    version: &str,
    kind: &str,
    plural: &str,
) -> Api<DynamicObject> {
    let resource =
        ApiResource::from_gvk_with_plural(&GroupVersionKind::gvk(group, version, kind), plural);
    Api::namespaced_with(ctx.client().clone(), namespace, &resource)
}

fn aiperfjobs_api(ctx: &HandlerContext, namespace: &str) -> Api<DynamicObject> {
    dynamic_api(
        ctx,
        namespace,
        cr::GROUP,
        cr::VERSION,
        cr::JOB_KIND,
        cr::JOB_PLURAL,
    )
}

fn jobsets_api(ctx: &HandlerContext, namespace: &str) -> Api<DynamicObject> {
    dynamic_api(
        ctx,
        namespace,
        jobset::GROUP,
        jobset::VERSION,
        "JobSet",
        jobset::PLURAL,
    )
}

fn pods_api(ctx: &HandlerContext, namespace: &str) -> Api<DynamicObject> {
    dynamic_api(ctx, namespace, "", "v1", "Pod", "pods")
}

/// A kube failure folded into the tick's transient class.
///
/// The apiserver reason is bounded; anything else is redacted (`kube` error
/// strings can carry request detail).
fn kube_transient(resource: &str, error: &kube::Error) -> TickError {
    let detail = match error {
        kube::Error::Api(response) => format!("({}): {}", response.code, response.reason),
        other => aiperf_core::model::exchange::redact::redact_diagnostic(other.to_string()),
    };
    TickError::Transient(format!("{resource}: {detail}"))
}

// ---------------------------------------------------------------------------
// Phase vocabulary helpers
// ---------------------------------------------------------------------------

/// Python's `status.get("phase", Phase.PENDING)` membership test.
///
/// `None` is an absent key and defaults to `Pending`; a present non-string
/// (including `null`) matches nothing; a string matches case-insensitively
/// (the Python enum is a `CaseInsensitiveStrEnum`).
fn phase_value_is(phase: Option<&Value>, target: Phase) -> bool {
    match phase {
        None => target == Phase::Pending,
        Some(value) => value
            .as_str()
            .is_some_and(|raw| raw.eq_ignore_ascii_case(target.as_str())),
    }
}

/// Whether the phase value is terminal.
fn phase_value_terminal(phase: Option<&Value>) -> bool {
    phase_value_is(phase, Phase::Completed)
        || phase_value_is(phase, Phase::Failed)
        || phase_value_is(phase, Phase::Cancelled)
}

/// Whether `status.get("phase", Phase.PENDING)` is a terminal phase.
fn status_phase_terminal(status: &Value) -> bool {
    phase_value_terminal(status.get("phase"))
}

/// `as_phase(status.get("phase"))`: coerce the raw value, unknown → Pending.
fn as_phase(status: &Value) -> Phase {
    status
        .get("phase")
        .and_then(Value::as_str)
        .map_or(Phase::Pending, Phase::from_status_str)
}

// ---------------------------------------------------------------------------
// Kubernetes Event vocabulary (from the Python AIPerf operator)
//
// The reason strings and message templates are the user-visible contract
// (`kubectl describe`, the dashboard). Only the events monitor emits live
// here; other event emitters live in their own handler modules.
// ---------------------------------------------------------------------------

/// `events.failed`: Warning `Failed` — `f"Benchmark {job_id} failed: {error}"`.
fn emit_failed(events: &EventSink, body: &Value, job_id: &str, error: &str) {
    events.post(
        body,
        EventType::Warning,
        "Failed",
        &format!("Benchmark {job_id} failed: {error}"),
    );
}

/// `events.job_timeout`: Warning `JobTimeout` —
/// `f"Benchmark {job_id} timed out after {elapsed_sec:.0f}s"`.
fn emit_job_timeout(events: &EventSink, body: &Value, job_id: &str, elapsed_sec: f64) {
    events.post(
        body,
        EventType::Warning,
        "JobTimeout",
        &format!("Benchmark {job_id} timed out after {elapsed_sec:.0}s"),
    );
}

/// `events.pod_startup_blocked`: Warning `PodStartupBlocked` with the full
/// condition message.
fn emit_pod_startup_blocked(events: &EventSink, body: &Value, message: &str) {
    events.post(body, EventType::Warning, "PodStartupBlocked", message);
}

/// `events.results_stored`: Normal `ResultsStored` —
/// `f"Stored {files} result files to {path}"`.
fn emit_results_stored(events: &EventSink, body: &Value, path: &str, files: usize) {
    events.post(
        body,
        EventType::Normal,
        "ResultsStored",
        &format!("Stored {files} result files to {path}"),
    );
}

/// `events.cancelled`: Warning `Cancelled` — `f"Benchmark {job_id} was cancelled"`.
fn emit_cancelled(events: &EventSink, body: &Value, job_id: &str) {
    events.post(
        body,
        EventType::Warning,
        "Cancelled",
        &format!("Benchmark {job_id} was cancelled"),
    );
}

/// `events.index_update_failed`: Warning `IndexUpdateFailed` —
/// `f"Job index update failed (results still on disk): {error}"`.
fn emit_index_update_failed(events: &EventSink, body: &Value, error: &str) {
    events.post(
        body,
        EventType::Warning,
        "IndexUpdateFailed",
        &format!("Job index update failed (results still on disk): {error}"),
    );
}

// ---------------------------------------------------------------------------
// The staged status document (`_EventStatusPatch` + `StatusBuilder`)
// ---------------------------------------------------------------------------

/// One reconcile cycle's staged `status` writes.
///
/// Python's `StatusBuilder(patch, status)` writes `set_*` into the patch
/// immediately and flushes conditions at `finalize()`; the monitor also
/// writes `patch.status["startupIssue"]` directly. This type is the pure
/// equivalent: scalar writes stage in the builder, direct writes land in
/// `staged`, and each [`Self::finalize`] merges the builder's overlay
/// (including the derived conditions) into `staged`.
///
/// The merge order reproduces the Python dict's insertion order — direct
/// writes first, then the builder's `set_*` order, conditions last — which
/// is the JSON-patch op order [`patch_event_status`] emits.
///
/// Every monitor path finalizes at most once; a second finalize would lose
/// the derived-condition phase read because the pure builder's `finalize`
/// takes its staged map.
pub struct StagedStatus {
    staged: Map<String, Value>,
    builder: StatusBuilder,
}

impl StagedStatus {
    /// Stage over the given live/snapshot status, preserving its conditions.
    ///
    /// A pre-cutover controller may have left `status.serverMetrics` on the CR.
    /// No native surface publishes it, so stage its removal (a merge patch
    /// deletes a null) rather than leave a frozen snapshot rendering as live.
    #[must_use]
    pub fn new(existing_status: Option<&Value>) -> Self {
        let mut staged = Map::new();
        if existing_status.is_some_and(|status| status.get("serverMetrics").is_some()) {
            staged.insert("serverMetrics".to_owned(), Value::Null);
        }
        Self {
            staged,
            builder: StatusBuilder::new(existing_status),
        }
    }

    /// The builder, for `set_*` writes and condition reads.
    #[must_use]
    pub fn builder(&self) -> &StatusBuilder {
        &self.builder
    }

    /// The builder, mutably.
    pub fn builder_mut(&mut self) -> &mut StatusBuilder {
        &mut self.builder
    }

    /// `patch.status[key] = value` — a direct write outside the builder.
    pub fn set(&mut self, key: &str, value: Value) {
        self.staged.insert(key.to_owned(), value);
    }

    /// Flush the builder's overlay (with derived conditions) into `staged`.
    pub fn finalize(&mut self, now: &str) {
        if let Value::Object(overlay) = self.builder.finalize(now) {
            self.staged.extend(overlay);
        }
    }

    /// The phase staged this cycle, if any (`sb.get_phase()`).
    ///
    /// Reads the merged document first so a post-finalize read still sees
    /// the phase the pure builder flushed.
    #[must_use]
    pub fn phase(&self) -> Option<&str> {
        self.staged
            .get("phase")
            .and_then(Value::as_str)
            .or_else(|| self.builder.phase())
    }

    /// Whether nothing is staged (`if not event_patch.status`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.staged.is_empty() && self.builder.phase().is_none()
    }

    /// The staged document (`event_patch.status`).
    #[must_use]
    pub fn staged(&self) -> &Map<String, Value> {
        &self.staged
    }

    /// Consume into the staged document.
    #[must_use]
    pub fn into_staged(self) -> Map<String, Value> {
        self.staged
    }
}

// ---------------------------------------------------------------------------
// The tick's failure classification
// ---------------------------------------------------------------------------

/// A failure inside the monitor tick, classified for the
/// [`monitor_progress`] boundary.
#[derive(Debug, thiserror::Error)]
pub enum TickError {
    /// `StaleAIPerfJobCallback`: the callback's parent identity is gone;
    /// abandon silently (clear + return).
    #[error("{0}")]
    Stale(String),
    /// An already-classified handler failure (`kopf.TemporaryError`):
    /// cleared and re-raised with its delay intact.
    #[error(transparent)]
    Classified(#[from] HandlerError),
    /// A transient apiserver/transport failure
    /// (`ApiException`/`aiohttp.ClientError`/`ConnectionError`/`TimeoutError`):
    /// cleared and re-raised with the persistence retry delay.
    #[error("{0}")]
    Transient(String),
    /// Any other failure: cleared and re-raised for the default backoff.
    #[error("{0}")]
    Unexpected(String),
}

impl TickError {
    /// Collapse to a handler error for the watch-driven entry points, which
    /// have no patch-clearing boundary of their own: a classified failure
    /// keeps its delay; anything else is unexpected.
    fn into_handler_error(self) -> HandlerError {
        match self {
            Self::Classified(error) => error,
            other => HandlerError::unexpected(other.to_string()),
        }
    }
}

// ---------------------------------------------------------------------------
// Completion-claim freshness
// ---------------------------------------------------------------------------

/// Whether `body` carries a completion claim young enough to trust.
///
/// The port of `_completion_claim_is_live`. The claim
/// timestamp comes from the body annotation first and the process-local
/// latch second (`client_cache.get_claim_timestamp` — a claim won this same
/// tick is not yet in the read-only snapshot). A claim with no parsable
/// timestamp carries no verifiable evidence, and one older than
/// `AIPERF_COMPLETION_CLAIM_TRUST_WINDOW_SECONDS` (default 900 s) is not
/// honoured. A claim more than 60 seconds in the future is also ignored:
/// bounded negative ages tolerate peer-operator clock skew, but the
/// annotation is user-writable metadata and must not permanently disable
/// `spec.timeoutSeconds` enforcement.
#[must_use]
pub fn completion_claim_is_live(
    body: &Value,
    namespace: &str,
    now: DateTime<Utc>,
    trust_window_seconds: f64,
) -> bool {
    if !claims::is_completion_claimed(body) {
        return false;
    }
    let job_id = body
        .get("status")
        .and_then(|status| status.get("jobId"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let uid = identity::body_uid(body);
    let key = CancellationRegistry::job_key(namespace, job_id, uid.as_deref());
    let age = crate::operator::handlers::reconcile::completion_retry::claim_age_seconds(
        body,
        completion::claim_timestamp(&key).as_deref(),
        now,
    );
    let Some(age) = age else {
        let name = body
            .pointer("/metadata/name")
            .and_then(Value::as_str)
            .unwrap_or("");
        warn!(
            name,
            "ignoring completion-claim annotation: no parsable timestamp"
        );
        return false;
    };
    if !claims::claim_age_is_live(age, trust_window_seconds) {
        let name = body
            .pointer("/metadata/name")
            .and_then(Value::as_str)
            .unwrap_or("");
        warn!(
            name,
            age,
            trust_window_seconds,
            "ignoring stale or implausibly future-dated completion-claim annotation"
        );
        return false;
    }
    true
}

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

/// `_get_elapsed_seconds`: seconds since `status.startTime`, or `None` when
/// the timestamp is absent, empty, or unparsable.
#[must_use]
pub fn elapsed_seconds_since_start(status: &Value, now: DateTime<Utc>) -> Option<f64> {
    let start = status
        .get("startTime")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())?;
    let parsed = timestamp::parse_timestamp(start)?;
    Some(timestamp::elapsed_seconds(now, parsed))
}

/// `_get_job_timeout`: `spec.timeoutSeconds` or the operator default; 0 means
/// no timeout.
///
/// The CRD declares `spec.timeoutSeconds` with `default: 0`, so the
/// apiserver materializes the key into every CR and a plain `get(key,
/// default)` would make `AIPERF_JOB_TIMEOUT_SECONDS` dead configuration: a
/// falsy value reads as unset. A numeric string coerces, as Python's
/// `float(...)` does; anything else reads as the default rather than
/// crashing the tick (the CRD's integer validation rejects it upstream).
#[must_use]
pub fn job_timeout_seconds(spec: Option<&Value>, config: &OperatorConfig) -> f64 {
    let raw = spec.and_then(|spec| spec.get("timeoutSeconds"));
    match raw {
        Some(value) if value_is_truthy(value) => value
            .as_f64()
            .or_else(|| value.as_str().and_then(|text| text.parse().ok()))
            .unwrap_or(config.job_timeout_seconds),
        _ => config.job_timeout_seconds,
    }
}

/// `_controller_heartbeat_is_fresh`: whether controller liveness is still
/// inside the recovery grace window.
#[must_use]
pub fn controller_heartbeat_is_fresh(
    body: &Value,
    status: &Value,
    now: DateTime<Utc>,
    expiry_seconds: f64,
) -> bool {
    // `heartbeat or metadata.creationTimestamp or status.startTime`: the
    // first truthy value wins, and a truthy non-string then fails the parse
    // gate below rather than falling through.
    let reference = body
        .pointer("/metadata/annotations")
        .and_then(Value::as_object)
        .and_then(|map| map.get(annotations::CONTROLLER_HEARTBEAT))
        .filter(|value| value_is_truthy(value))
        .or_else(|| {
            body.pointer("/metadata/creationTimestamp")
                .filter(|value| value_is_truthy(value))
        })
        .or_else(|| {
            status
                .get("startTime")
                .filter(|value| value_is_truthy(value))
        });
    let Some(reference) = reference.and_then(Value::as_str) else {
        return false;
    };
    let Some(parsed) = timestamp::parse_timestamp(reference) else {
        return false;
    };
    timestamp::elapsed_seconds(now, parsed) <= expiry_seconds
}

/// `_explicit_timeout_is_due`: whether the configured job deadline needs the
/// recovery engine.
#[must_use]
pub fn explicit_timeout_is_due(
    status: &Value,
    spec: Option<&Value>,
    config: &OperatorConfig,
    now: DateTime<Utc>,
) -> bool {
    let timeout = job_timeout_seconds(spec, config);
    let elapsed = elapsed_seconds_since_start(status, now);
    timeout > 0.0 && elapsed.is_some_and(|elapsed| elapsed > timeout)
}

/// `_controller_subphase_target`: the monotonic coarse phase implied by a
/// controller state, or `None` when the event does not advance the phase.
///
/// `status.subPhase` parses case-insensitively against the `SystemState`
/// spellings (`initializing, configuring, ready, profiling, processing,
/// stopping, shutdown`); anything else is not a controller lifecycle event.
/// Pending/Queued promote to Initializing on any valid state;
/// Pending/Queued/Initializing promote to Running on
/// `profiling|processing|stopping|shutdown`.
#[must_use]
pub fn controller_subphase_target(status: &Value, new: Option<&str>) -> Option<Phase> {
    let state = new?.to_ascii_lowercase();
    if ![
        "initializing",
        "configuring",
        "ready",
        "profiling",
        "processing",
        "stopping",
        "shutdown",
    ]
    .contains(&state.as_str())
    {
        return None;
    }
    let current_phase = as_phase(status);
    if current_phase.is_terminal() {
        return None;
    }
    if ["profiling", "processing", "stopping", "shutdown"].contains(&state.as_str())
        && matches!(
            current_phase,
            Phase::Pending | Phase::Queued | Phase::Initializing
        )
    {
        return Some(Phase::Running);
    }
    if matches!(current_phase, Phase::Pending | Phase::Queued) {
        return Some(Phase::Initializing);
    }
    None
}

/// `_controller_authored_workers`: `status.workers` only when the controller
/// authored it.
///
/// The controller pushes the full nine-key aggregate; the operator's
/// group-capacity projection never writes `totalPods`, so an integer
/// `totalPods` is itself the takeover marker. Python's
/// `isinstance(..., int)` accepts any JSON integer of any magnitude and —
/// because `bool` subclasses `int` — a JSON boolean; only a fractional
/// number or a non-number fails the check.
#[must_use]
pub fn controller_authored_workers(status: &Value) -> Option<&Map<String, Value>> {
    let workers = status.get("workers").and_then(Value::as_object)?;
    let marker = workers.get("totalPods")?;
    let is_python_int = marker.is_i64() || marker.is_u64() || marker.is_boolean();
    is_python_int.then_some(workers)
}

/// Set readiness from the controller's worker census, or actual JobSet group
/// counts before census takeover. Partial observations never assert readiness.
/// Group readiness is not evidence that the worker processes are dispatch-ready.
pub fn set_workers_ready_condition(
    staged: &mut StagedStatus,
    controller_workers: Option<&Map<String, Value>>,
    fallback_ready: i64,
    fallback_total: i64,
    now: &str,
) {
    let (ready, total, message) = if let Some(controller) = controller_workers {
        let Some(ready) = controller.get("ready").and_then(Value::as_i64) else {
            return;
        };
        let Some(total) = controller.get("total").and_then(Value::as_i64) else {
            return;
        };
        (
            ready,
            total,
            format!("{ready} of {total} worker(s) dispatch-ready"),
        )
    } else {
        if fallback_total <= 0 {
            return;
        }
        (
            fallback_ready,
            fallback_total,
            format!("{fallback_ready} of {fallback_total} worker pod(s) ready"),
        )
    };
    if total > 0 && ready == total {
        staged.builder_mut().conditions_mut().set_true(
            ConditionType::WorkersReady,
            "WorkersReady",
            &message,
            now,
        );
    } else {
        staged.builder_mut().conditions_mut().set_false(
            ConditionType::WorkersReady,
            "WorkersStarting",
            &message,
            now,
        );
    }
}

/// The rendered JobSet owns the topology, including materializer-derived groups
/// when `runtime.workerGroups` is defaulted. JobSet defaults omitted replicas to
/// one; status counters overlap (`ready` is also `active`) and cannot size it.
fn intended_worker_groups(jobset: &Value) -> Option<i64> {
    let workers = jobset
        .pointer("/spec/replicatedJobs")?
        .as_array()?
        .iter()
        .find(|entry| entry.get("name").and_then(Value::as_str) == Some("workers"))?;
    match workers.get("replicas") {
        None => Some(1),
        Some(replicas) => replicas.as_i64().filter(|replicas| *replicas >= 0),
    }
}

/// Infer ready process capacity only when the aggregate group count identifies
/// it exactly. `owned_positions` shards round-robin: lower group IDs own the
/// remainder. A partial ready count does not identify those IDs, so an uneven
/// partial topology has no exact capacity observation.
fn ready_worker_capacity(ready_groups: i64, total_groups: i64, total_workers: i64) -> Option<i64> {
    if total_workers <= 0 || total_groups <= 0 || !(0..=total_groups).contains(&ready_groups) {
        return None;
    }
    if ready_groups == 0 {
        return Some(0);
    }
    if ready_groups == total_groups {
        return Some(total_workers);
    }
    (total_workers % total_groups == 0)
        .then(|| ready_groups.saturating_mul(total_workers / total_groups))
}

/// Update group readiness and the process-unit capacity projection. Withhold
/// unknown capacity instead of assuming a packing factor. The controller's
/// nine-key census takes ownership once `totalPods` exists. Returned ready and
/// succeeded counts are groups: their callers only test whether pods started.
pub fn update_worker_counts(
    status: &Value,
    jobset: &Value,
    spec: &Value,
    staged: &mut StagedStatus,
    now: &str,
) -> (i64, i64, i64) {
    let controller_workers = controller_authored_workers(status);
    let total_groups = intended_worker_groups(jobset).unwrap_or(0);
    let total_workers = status
        .pointer("/workers/total")
        .and_then(Value::as_i64)
        .filter(|total| *total > 0)
        .or_else(|| {
            spec.pointer("/benchmark/runtime/workers")
                .and_then(aiperf_core::kubernetes_contracts::lax::i64_value)
                .filter(|total| *total > 0)
        })
        .unwrap_or(0);
    let entry = jobset
        .pointer("/status/replicatedJobsStatus")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .rfind(|entry| entry.get("name").and_then(Value::as_str) == Some("workers"));
    let ready_groups = entry
        .and_then(|entry| entry.get("ready"))
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let succeeded_groups = entry
        .and_then(|entry| entry.get("succeeded"))
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let failed_groups = entry
        .and_then(|entry| entry.get("failed"))
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    if controller_workers.is_none() {
        // Null removes an obsolete estimate in the engine's merge patch. The
        // JSON-patch publisher omits it when replacing the whole worker map.
        staged.builder_mut().set_worker_aggregate_status(&json!({
            "ready": entry.and_then(|_| ready_worker_capacity(ready_groups, total_groups, total_workers)),
            "total": (total_workers > 0).then_some(total_workers),
        }));
    }
    if failed_groups > 0 {
        // A real post-readiness failure must supersede a normal-drain latch.
        staged.builder_mut().conditions_mut().set_false(
            ConditionType::WorkersReady,
            "WorkerGroupsFailed",
            &format!(
                "{ready_groups} of {total_groups} worker pod(s) ready; {failed_groups} failed"
            ),
            now,
        );
    } else if total_groups > 0 && succeeded_groups > 0 {
        let observed_full_readiness = staged
            .builder()
            .conditions()
            .is_true(ConditionType::WorkersReady);
        let is_normal_drain = ready_groups.saturating_add(succeeded_groups) == total_groups;
        if !observed_full_readiness || !is_normal_drain {
            staged.builder_mut().conditions_mut().set_false(
                ConditionType::WorkersReady,
                "WorkerGroupsCompleted",
                &format!("{ready_groups} of {total_groups} worker pod(s) ready; {succeeded_groups} succeeded"),
                now,
            );
        }
    } else {
        set_workers_ready_condition(staged, controller_workers, ready_groups, total_groups, now);
    }
    (ready_groups, succeeded_groups, total_workers)
}

/// `_set_initializing_when_workers_start`: Pending/Queued promote to
/// Initializing when worker pods have started. No finalize here.
pub fn set_initializing_when_workers_start(
    current_phase: Option<&Value>,
    workers_ready: i64,
    workers_succeeded: i64,
    staged: &mut StagedStatus,
) {
    let pending_or_queued = phase_value_is(current_phase, Phase::Pending)
        || phase_value_is(current_phase, Phase::Queued);
    if pending_or_queued && (workers_ready > 0 || workers_succeeded > 0) {
        staged.builder_mut().set_phase(Phase::Initializing);
    }
}

/// `_handle_kueue_suspension`: detect Kueue-managed gang-scheduling
/// suspension and mark the CR Queued. Returns whether the JobSet is
/// suspended and the caller should return early.
pub fn handle_kueue_suspension(
    jobset: &Value,
    current_phase: Option<&Value>,
    staged: &mut StagedStatus,
    now: &str,
) -> bool {
    let is_kueue_managed = jobset
        .pointer("/metadata/labels")
        .and_then(Value::as_object)
        .is_some_and(|labels| labels.contains_key(kueue_labels::QUEUE_NAME));
    let jobset_suspended = jobset
        .get("spec")
        .and_then(|spec| spec.get("suspend"))
        .is_some_and(value_is_truthy);
    let pending_or_queued = phase_value_is(current_phase, Phase::Pending)
        || phase_value_is(current_phase, Phase::Queued);
    if is_kueue_managed && jobset_suspended && pending_or_queued {
        staged.builder_mut().set_phase(Phase::Queued);
        staged.finalize(now);
        return true;
    }
    false
}

/// `_container_status_by_name`: the first container status matching `name`.
#[must_use]
pub fn container_status_by_name<'a>(statuses: &'a [Value], name: &str) -> Option<&'a Value> {
    statuses
        .iter()
        .find(|status| status.get("name").and_then(Value::as_str) == Some(name))
}

/// `_terminated_state`: the terminated state for a container status — the
/// current state, or the last state's when the container restarted.
///
/// An empty or absent `state.terminated` falls through to `lastState` when
/// the restart count is nonzero (Python falsiness of `None`/`{}`).
#[must_use]
pub fn terminated_state(status: &Value) -> Option<&Value> {
    let current = status
        .get("state")
        .and_then(|state| state.get("terminated"));
    if current.is_some_and(value_is_truthy) {
        return current;
    }
    let restarts = status
        .get("restartCount")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    if restarts > 0 {
        return status
            .get("lastState")
            .and_then(|state| state.get("terminated"))
            .filter(|terminated| value_is_truthy(terminated));
    }
    None
}

/// Whether a failure reason carries the dataset preparation boundary marker.
#[must_use]
pub fn is_dataset_unavailable_reason(reason: &str) -> bool {
    reason.contains(DATASET_MANAGER_POD_PREFIX)
}

/// Scrub and bound a kubelet-supplied termination message before persisting it.
#[must_use]
pub fn scrub_termination_message(message: &str) -> String {
    aiperf_core::model::exchange::redact::truncate_utf8_at_byte_limit(
        &aiperf_core::model::exchange::redact::redact_credential_text(message, &[]),
        MAX_TERMINATION_MESSAGE_BYTES,
    )
}

/// Stamp the dataset-specific terminal condition when its marker is present.
fn set_dataset_unavailable_condition(staged: &mut StagedStatus, reason: &str, now: &str) {
    if is_dataset_unavailable_reason(reason) {
        staged.builder_mut().conditions_mut().set_false(
            ConditionType::DatasetReady,
            "DatasetUnavailable",
            reason,
            now,
        );
    }
}

/// `_get_terminated_controller_info`: `(exit_code, reason)` when a run
/// container died non-zero.
///
/// The direct topology has a controller plus its results sidecar. Any failed
/// non-sidecar container means the benchmark cannot progress; a dataset
/// preparation failure is preferred, then the controller, then any injected
/// auxiliary container. `None` when nothing terminated non-zero, or when the
/// sidecar is missing (salvage reads results through it).
#[must_use]
pub fn terminated_controller_info(pod: &Value) -> Option<(i64, String)> {
    let statuses = pod
        .get("status")
        .and_then(|status| status.get("containerStatuses"))
        .and_then(Value::as_array)?;
    container_status_by_name(statuses, containers::RESULTS_SIDECAR)?;

    let mut failures: Vec<(&str, i64, &str, Option<&str>)> = Vec::new();
    for status in statuses {
        let name = status.get("name").and_then(Value::as_str).unwrap_or("");
        if name == containers::RESULTS_SIDECAR {
            continue;
        }
        let Some(terminated) = terminated_state(status) else {
            continue;
        };
        // `int(exitCode or 0)`: a non-integer code reads as 0 (skipped)
        // rather than crashing the event path.
        let exit_code = terminated
            .get("exitCode")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        if exit_code == 0 {
            continue;
        }
        let reason = terminated
            .get("reason")
            .and_then(Value::as_str)
            .filter(|reason| !reason.is_empty())
            .unwrap_or("Error");
        let message = terminated.get("message").and_then(Value::as_str);
        failures.push((name, exit_code, reason, message));
    }
    if failures.is_empty() {
        return None;
    }
    // A dataset-startup failure is the actionable root cause. The controller
    // follows it, with remaining failures kept in their original list order.
    failures.sort_by_key(|(name, _, _, message)| {
        (
            !message.is_some_and(is_dataset_unavailable_reason),
            *name != containers::CONTROLLER,
        )
    });
    let (name, exit_code, reason, message) = failures[0];
    let mut reason = if name != containers::CONTROLLER {
        format!("{reason} (container {name})")
    } else {
        reason.to_owned()
    };
    if let Some(message) = message.map(str::trim).filter(|message| !message.is_empty()) {
        reason.push_str(": ");
        reason.push_str(&scrub_termination_message(message));
    }
    Some((exit_code, scrub_termination_message(&reason)))
}

/// Read a dataset-startup failure from any workload pod, including a worker
/// group that has no results sidecar. Dataset recovery never requires the
/// controller's results topology before recording `DatasetUnavailable`.
#[must_use]
pub fn terminated_dataset_info(pod: &Value) -> Option<(i64, String)> {
    let statuses = pod
        .get("status")
        .and_then(|status| status.get("containerStatuses"))
        .and_then(Value::as_array)?;
    for status in statuses {
        // A previous dataset failure is recoverable while the worker's backoff
        // policy keeps the current container alive. Only the current terminated
        // state is terminal; lastState belongs to the retry history.
        let Some(terminated) = status
            .get("state")
            .and_then(|state| state.get("terminated"))
            .filter(|terminated| value_is_truthy(terminated))
        else {
            continue;
        };
        let exit_code = terminated
            .get("exitCode")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let message = terminated.get("message").and_then(Value::as_str);
        if exit_code == 0 || !message.is_some_and(is_dataset_unavailable_reason) {
            continue;
        }
        let name = status.get("name").and_then(Value::as_str).unwrap_or("");
        let reason = terminated
            .get("reason")
            .and_then(Value::as_str)
            .filter(|reason| !reason.is_empty())
            .unwrap_or("Error");
        let mut reason = if name == containers::CONTROLLER {
            reason.to_owned()
        } else {
            format!("{reason} (container {name})")
        };
        if let Some(message) = message.map(str::trim).filter(|message| !message.is_empty()) {
            reason.push_str(": ");
            reason.push_str(&scrub_termination_message(message));
        }
        return Some((exit_code, scrub_termination_message(&reason)));
    }
    None
}

/// `client_cache.close_progress_client`: close the cached client and dedup
/// state for `key` — the client and its lease, the warned-pod-restart dedup
/// entry, and the cancellation flag only when unarmed (via the engine's
/// fetch-client seam) — then discard the claim latch.
///
/// The close is a no-op when no cache is installed (unit tests without the
/// seam); the claim-latch discard always runs, since the registry is
/// process-local handler state the cache cannot reach.
async fn close_progress_client(key: &str) {
    if let Some(clients) = fetch_clients() {
        clients.close(key).await;
    }
    completion::clear_claim_state(key);
}

// ---------------------------------------------------------------------------
// The identity-fenced JobSet delete
// ---------------------------------------------------------------------------

/// Delete the exact owned JobSet and report whether status may finalize.
///
/// Thin wrapper over [`identity::delete_owned_aiperfjob_jobset`]: `false`
/// means foreign/replaced/unfenced — the caller abandons its status side
/// effects rather than retrying the replacement. A transient failure raises
/// the state-retry delay.
pub async fn delete_jobset_or_retry(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    body: &Value,
    context: &str,
) -> Result<bool, TickError> {
    let deleted = identity::delete_owned_aiperfjob_jobset(
        ctx,
        namespace,
        jobset_name,
        // Python: `body_name(body, jobset_name.removeprefix("aiperf-"))`.
        &identity::body_name(
            body,
            jobset_name.strip_prefix("aiperf-").unwrap_or(jobset_name),
        ),
        identity::body_uid(body).as_deref(),
        context,
    )
    .await
    .map_err(TickError::Classified)?;
    if deleted {
        info!(jobset_name, context, "deleted JobSet");
    }
    Ok(deleted)
}

// ---------------------------------------------------------------------------
// The missing-JobSet reconcile
// ---------------------------------------------------------------------------

/// Reconcile the "JobSet not found" case with a fresh CR re-read.
///
/// Returns `true` when the caller should short-circuit (a terminal phase was
/// already reached, a live completion claim owns the CR, the fresh read
/// failed, or the callback is stale); `false` after stamping `Failed` with
/// the exact string `"JobSet not found"`.
///
/// The completion claim delegates missing-JobSet classification to its owner:
/// a successful completion can delete the JobSet before its status patch lands.
/// Timeout and startup-blocker owners can also delete JobSets, so absence alone
/// does not prove success. The settle-delay re-read covers the window where
/// the completion claim has not yet propagated to the watch cache.
pub async fn reconcile_missing_jobset(
    ctx: &HandlerContext,
    body: &Value,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    current_phase: Option<&Value>,
    staged: &mut StagedStatus,
) -> bool {
    if phase_value_terminal(current_phase) {
        debug!(
            jobset_name,
            "JobSet not found but phase is already terminal; skipping"
        );
        return true;
    }
    if completion_claim_is_live(
        body,
        namespace,
        clock_now(ctx.clock()),
        ctx.config().completion_claim_trust_window_seconds,
    ) {
        debug!(
            jobset_name,
            namespace,
            name,
            "JobSet not found but the completion-claim annotation is set; \
             the success handler owns this CR, skipping the FAILED stamp"
        );
        return true;
    }

    // Belt-and-suspenders: if the claim isn't on the cached body either,
    // re-read the CR after a short delay to give the success handler's phase
    // patch a chance to land.
    ctx.clock()
        .sleep(Duration::from_secs_f64(
            ctx.config().monitor.missing_jobset_settle_delay_seconds,
        ))
        .await;

    let fresh = match aiperfjobs_api(ctx, namespace).get(name).await {
        Ok(object) => crate::operator::engine::client::object_to_value(&object),
        Err(error) => {
            // A fresh-read failure is NOT evidence the benchmark failed; keep
            // the CR in its current phase and let the next tick retry. Falling
            // through to `Failed` here is the original JobSet-not-found
            // phase-stomp bug.
            warn!(
                namespace,
                name,
                jobset_name,
                error = %kube_transient("JobSet", &error),
                "stale-read recovery failed after JobSet not found; deferring to the next tick"
            );
            return true;
        }
    };
    let fresh_status = fresh.get("status").cloned().unwrap_or(Value::Null);
    // `fresh.get("status", {}).get("phase", "")`: absent reads as a string
    // that matches nothing, terminal or otherwise.
    let fresh_status = if fresh_status.is_object() {
        fresh_status
    } else {
        Value::Object(Map::new())
    };
    let expected_uid = identity::body_uid(body);
    let fresh_uid = identity::body_uid(&fresh);
    if expected_uid.is_some() && fresh_uid != expected_uid {
        info!(
            namespace,
            name,
            expected_uid = expected_uid.as_deref().unwrap_or(""),
            fresh_uid = fresh_uid.as_deref().unwrap_or("None"),
            "skipping stale missing-JobSet callback"
        );
        return true;
    }
    if status_phase_terminal(&fresh_status) {
        debug!(
            jobset_name,
            "JobSet not found but the fresh phase is terminal; skipping"
        );
        return true;
    }
    // Re-check the claim annotation on the fresh body: between the caller's
    // snapshot and now, a peer operator pod (HA) or a concurrent monitor tick
    // may have stamped the claim.
    if completion_claim_is_live(
        &fresh,
        namespace,
        clock_now(ctx.clock()),
        ctx.config().completion_claim_trust_window_seconds,
    ) {
        debug!(
            jobset_name,
            "JobSet not found and the fresh CR carries the completion-claim \
             annotation; skipping the FAILED stamp"
        );
        return true;
    }

    let now = now_string(ctx.clock());
    staged
        .builder_mut()
        .set_phase(Phase::Failed)
        .set_error(Some("JobSet not found"))
        .set_completion_time(&now);
    staged.finalize(&now);
    false
}

// ---------------------------------------------------------------------------
// The progress-client cache close
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The job timeout
// ---------------------------------------------------------------------------

/// Fail the CR if the elapsed time exceeds the configured timeout.
///
/// Returns `true` when the job timed out (or the JobSet delete was refused)
/// and the caller should return early.
#[allow(clippy::too_many_arguments)] // mirrors the Python's parameter list
pub async fn check_job_timeout(
    ctx: &HandlerContext,
    events: &EventSink,
    body: &Value,
    status: &Value,
    spec: Option<&Value>,
    staged: &mut StagedStatus,
    namespace: &str,
    jobset_name: Option<&str>,
    job_id: &str,
    key: &str,
) -> Result<bool, TickError> {
    let timeout_sec = job_timeout_seconds(spec, ctx.config());
    if timeout_sec <= 0.0 {
        return Ok(false);
    }
    let elapsed = elapsed_seconds_since_start(status, clock_now(ctx.clock()));
    if !elapsed.is_some_and(|elapsed| elapsed > timeout_sec) {
        return Ok(false);
    }

    // Do not fail a run that has already succeeded but is still draining:
    // the completion claim means the success branch owns the CR, and
    // `status.resultsExported` is pushed by the controller once it has
    // flushed every exporter. `currentPhase` is only a pointer into
    // `status.phases` and carries user-supplied phase names, so it must not
    // gate this.
    let claim_is_live = completion_claim_is_live(
        body,
        namespace,
        clock_now(ctx.clock()),
        ctx.config().completion_claim_trust_window_seconds,
    );
    let results_exported = status.get("resultsExported").is_some_and(value_is_truthy);
    if claim_is_live || results_exported {
        debug!(
            jobset_name,
            results_exported,
            claim_is_live,
            "job timeout reached but the run is draining/claimed; deferring \
             to the completion handler"
        );
        return Ok(false);
    }

    if let Some(jobset_name) = jobset_name.filter(|name| !name.is_empty())
        && !delete_jobset_or_retry(ctx, namespace, jobset_name, body, "timeout").await?
    {
        return Ok(true);
    }
    let elapsed = elapsed.unwrap_or(0.0);
    let now = now_string(ctx.clock());
    staged
        .builder_mut()
        .set_phase(Phase::Failed)
        .set_error(Some(&format!(
            "Job timed out after {elapsed:.0}s (limit: {timeout_sec:.0}s)"
        )))
        .set_completion_time(&now);
    staged.finalize(&now);
    emit_job_timeout(events, body, job_id, elapsed);
    close_progress_client(key).await;
    Ok(true)
}

// ---------------------------------------------------------------------------
// The JobSet terminal-condition handlers
// ---------------------------------------------------------------------------

/// What the JobSet `Failed` condition message leaves out: why the controller
/// container ended (its termination reason and exit code, read from the
/// controller pod's status) and the preflight memory warning raised for this
/// run, if any. The JobSet message names only the first failed job, so
/// without this the user sees a failure with no cause. Empty when neither is
/// known; each part is `; `-prefixed for appending.
/// The phrase every preflight memory ceiling warning carries
/// (`preflight/resources.rs` `check_memory_estimation`).
const CEILING_WARNING_MARKER: &str = "within 15% of its rendered memory";

fn controller_failure_cause(body: &Value, controller_pod: Option<&Value>) -> String {
    let mut cause = String::new();
    let mut oom_killed = false;
    // The controller container itself, whether or not the results sidecar is
    // still listed (unlike salvage's `terminated_controller_info`, which needs
    // the sidecar to read results through it).
    let terminated = controller_pod
        .and_then(|pod| pod.pointer("/status/containerStatuses"))
        .and_then(Value::as_array)
        .and_then(|statuses| container_status_by_name(statuses, containers::CONTROLLER))
        .and_then(terminated_state);
    if let Some(terminated) = terminated {
        let reason = terminated
            .get("reason")
            .and_then(Value::as_str)
            .filter(|reason| !reason.is_empty())
            .unwrap_or("unknown reason");
        let exit_code = terminated
            .get("exitCode")
            .and_then(Value::as_i64)
            .map_or_else(|| "unknown".to_owned(), |code| code.to_string());
        oom_killed = reason == "OOMKilled" || exit_code == "137";
        cause.push_str(&format!(
            "; controller container terminated: {reason} (exit code {exit_code})"
        ));
        // The termination message (the container's termination log) carries
        // the controller's own last words when it wrote any. Treat it as
        // untrusted diagnostic input: flatten, scrub and bound it before status.
        if let Some(message) = terminated
            .get("message")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|message| !message.is_empty())
        {
            cause.push_str(&format!(": {}", scrub_termination_message(message)));
        }
        cause = scrub_termination_message(&cause);
    }
    let preflight_memory_warning = body
        .pointer("/status/conditions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|condition| {
            condition.get("type").and_then(Value::as_str)
                == Some(ConditionType::PreflightHasWarnings.as_str())
                && condition.get("status").and_then(Value::as_str) == Some("True")
        })
        .and_then(|condition| condition.get("message").and_then(Value::as_str))
        .filter(|message| message.contains("Native estimate"))
        // Preflight memory text is only evidence when memory plausibly caused
        // this failure: the controller was OOM-killed, or preflight raised a
        // ceiling warning (a peak within 15% of the rendered limit or
        // request). Appending it to every failure would send the operator to
        // memory for an unrelated cause.
        .filter(|message| oom_killed || message.contains(CEILING_WARNING_MARKER));
    if let Some(warning) = preflight_memory_warning {
        cause.push_str(&format!("; preflight memory warning: {warning}"));
    }
    cause
}

/// Whether the JobSet status carries a true `Failed` condition, so a caller
/// fetches the controller pod for [`controller_failure_cause`] only then.
fn jobset_reports_failed(jobset_status: &Value) -> bool {
    jobset_status
        .get("conditions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|condition| {
            condition.get("type").and_then(Value::as_str) == Some("Failed")
                && condition.get("status").and_then(Value::as_str) == Some("True")
        })
}

/// `_handle_jobset_failed_condition`: handle one JobSet `Failed` condition.
///
/// Returns `true` when the failure was fatal and the caller should return
/// early. A controller-side failure always terminalizes the AIPerfJob; a
/// workers-only failure does not — unless the JobSet default cascade also
/// killed the controller pod (`active == 0 && succeeded == 0`), which is
/// unrecoverable regardless of scope.
#[allow(clippy::too_many_arguments)] // mirrors the Python's parameter list
pub async fn handle_jobset_failed_condition(
    events: &EventSink,
    body: &Value,
    condition: &Value,
    jobset_status: &Value,
    job_id: &str,
    key: &str,
    staged: &mut StagedStatus,
    now: &str,
    controller_pod: Option<&Value>,
) -> bool {
    let classification = jobset_failure::classify_jobset_failure(jobset_status);
    let message = || {
        condition
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("JobSet failed")
    };
    let cause = controller_failure_cause(body, controller_pod);
    if classification.fatal {
        let error = format!("{}{cause}", message());
        staged
            .builder_mut()
            .set_phase(Phase::Failed)
            .set_error(Some(&error))
            .set_completion_time(now);
        set_dataset_unavailable_condition(staged, &error, now);
        staged.finalize(now);
        emit_failed(events, body, job_id, &error);
        close_progress_client(key).await;
        return true;
    }

    warn!(
        job_id,
        failed_scope = classification
            .side
            .map_or("none", JobSetFailureSide::as_str),
        message = message(),
        "ignoring non-fatal JobSet failure"
    );

    let ctrl_active = replicated_job_count(jobset_status, "controller", "active");
    let ctrl_succeeded = replicated_job_count(jobset_status, "controller", "succeeded");
    if ctrl_active == 0 && ctrl_succeeded == 0 {
        let cascade_message = condition
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("");
        let error = format!(
            "Controller terminated after worker failure (JobSet cascade): {cascade_message}{cause}"
        );
        warn!(
            job_id,
            ctrl_active,
            ctrl_succeeded,
            "escalating a non-fatal failure to fatal: the controller pod is gone"
        );
        staged
            .builder_mut()
            .set_phase(Phase::Failed)
            .set_error(Some(&error))
            .set_completion_time(now);
        set_dataset_unavailable_condition(staged, &error, now);
        staged.finalize(now);
        emit_failed(events, body, job_id, &error);
        close_progress_client(key).await;
        return true;
    }
    false
}

/// `replicatedJobsStatus[name][field]` as an integer, zero when absent.
fn replicated_job_count(jobset_status: &Value, name: &str, field: &str) -> i64 {
    jobset_status
        .get("replicatedJobsStatus")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .rfind(|entry| entry.get("name").and_then(Value::as_str) == Some(name))
        .and_then(|entry| entry.get(field))
        .and_then(Value::as_i64)
        .unwrap_or(0)
}

/// `_handle_jobset_terminal_condition`: inspect JobSet terminal conditions
/// and handle completion/failure. Returns `true` when a terminal state was
/// handled and the caller should return early.
///
/// A JobSet `Completed` condition is never completion evidence: process exit
/// is not proof the controller completed its durable results-ready
/// handshake.
#[allow(clippy::collapsible_match)] // the Failed arm awaits; guards cannot
#[allow(clippy::too_many_arguments)] // the failed-condition handler's list plus the pod
pub async fn handle_jobset_terminal_condition(
    events: &EventSink,
    body: &Value,
    jobset_status: &Value,
    job_id: &str,
    key: &str,
    staged: &mut StagedStatus,
    now: &str,
    controller_pod: Option<&Value>,
) -> bool {
    let conditions = jobset_status.get("conditions").and_then(Value::as_array);
    for condition in conditions.into_iter().flatten() {
        // Python skips on `condition.get("status") != "True"`.
        if condition.get("status").and_then(Value::as_str) != Some("True") {
            continue;
        }
        match condition.get("type").and_then(Value::as_str) {
            Some("Completed") => continue,
            Some("Failed") => {
                if handle_jobset_failed_condition(
                    events,
                    body,
                    condition,
                    jobset_status,
                    job_id,
                    key,
                    staged,
                    now,
                    controller_pod,
                )
                .await
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

// ---------------------------------------------------------------------------
// The JobSet fetch
// ---------------------------------------------------------------------------

/// Fetch the JobSet, reconciling the 404 case. `None` means the caller
/// returns early (the 404 path is already handled by
/// [`reconcile_missing_jobset`], or the JobSet belongs to a replaced parent).
#[allow(clippy::too_many_arguments)] // mirrors the Python's parameter list
pub async fn fetch_jobset_or_reconcile(
    ctx: &HandlerContext,
    body: &Value,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    current_phase: Option<&Value>,
    key: &str,
    staged: &mut StagedStatus,
) -> Result<Option<Value>, TickError> {
    let jobset = match jobsets_api(ctx, namespace).get(jobset_name).await {
        Ok(object) => crate::operator::engine::client::object_to_value(&object),
        Err(kube::Error::Api(response)) if response.code == 404 => {
            // The JobSet may have been deleted by the completion handler
            // after a successful results fetch; never overwrite a terminal
            // phase.
            reconcile_missing_jobset(
                ctx,
                body,
                namespace,
                name,
                jobset_name,
                current_phase,
                staged,
            )
            .await;
            close_progress_client(key).await;
            return Ok(None);
        }
        Err(error) => {
            return Err(kube_transient(
                &format!("JobSet {namespace}/{jobset_name}"),
                &error,
            ));
        }
    };
    if let Some(parent_uid) = identity::body_uid(body) {
        match identity::aiperfjob_jobset_uid(
            ctx,
            &jobset,
            jobset_name,
            &identity::body_name(body, name),
            &parent_uid,
        ) {
            Ok(_) => {}
            Err(IdentityError::Stale(message)) => {
                info!(%message, "skipping a stale monitor JobSet read");
                close_progress_client(key).await;
                return Ok(None);
            }
            Err(IdentityError::Retry(error)) => return Err(TickError::Classified(error)),
        }
    }
    Ok(Some(jobset))
}

// ---------------------------------------------------------------------------
// The orphan-claim gate's cluster-side evidence
// ---------------------------------------------------------------------------

/// `_jobset_has_terminal_condition`: whether the JobSet is in a terminal
/// state or has been deleted.
///
/// A 404 means the prior completion handler reached
/// `_maybe_delete_jobset_after_success` (which only fires on a successful
/// fetch+store). Either way — Completed condition, Failed condition, or
/// deleted entirely — the benchmark is done and orphan-claim recovery is
/// safe to run. Every failure mode reads as "no evidence yet", never "still
/// running".
pub async fn jobset_has_terminal_condition(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    body: Option<&Value>,
) -> bool {
    let jobset = match jobsets_api(ctx, namespace).get(jobset_name).await {
        Ok(object) => crate::operator::engine::client::object_to_value(&object),
        Err(kube::Error::Api(response)) => return response.code == 404,
        Err(_) => return false,
    };
    if let Some(parent_uid) = body.and_then(identity::body_uid) {
        // Python: `body_name(body, jobset_name.removeprefix("aiperf-"))`.
        let parent_name = body.map(|body| {
            identity::body_name(
                body,
                jobset_name.strip_prefix("aiperf-").unwrap_or(jobset_name),
            )
        });
        if let Some(parent_name) = parent_name
            && identity::aiperfjob_jobset_uid(ctx, &jobset, jobset_name, &parent_name, &parent_uid)
                .is_err()
        {
            // A stale or unprovable ownership read is "no evidence yet", as
            // is the transient-retry signal.
            return false;
        }
    }
    jobset
        .get("status")
        .and_then(|status| status.get("conditions"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|condition| {
            condition.get("status").and_then(Value::as_str) == Some("True")
                && matches!(
                    condition.get("type").and_then(Value::as_str),
                    Some("Completed") | Some("Failed")
                )
        })
}

// ---------------------------------------------------------------------------
// The controller pod probe
// ---------------------------------------------------------------------------

/// `_get_controller_pod`: the first controller pod, or `None` on
/// failure/absence. Salvage is best-effort: a listing failure must not
/// abort the tick.
pub async fn get_controller_pod(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
) -> Option<Value> {
    let params = ListParams {
        label_selector: Some(format!(
            "{}={jobset_name},{}=controller",
            jobset_labels::JOBSET_NAME,
            jobset_labels::REPLICATED_JOB_NAME
        )),
        ..ListParams::default()
    };
    match pods_api(ctx, namespace).list(&params).await {
        Ok(list) => list
            .items
            .into_iter()
            .next()
            .map(|pod| serde_json::to_value(pod).unwrap_or(Value::Null)),
        Err(error) => {
            warn!(
                error = %kube_transient("pods", &error),
                "failed to inspect the controller pod for salvage"
            );
            None
        }
    }
}

// ---------------------------------------------------------------------------
// The recovery flows
//
// Three paths drive a job to a terminal state when the controller cannot
// report it: orphan-claim recovery (tick step 1), terminated-controller
// salvage (tick + Pod event), and sidecar export recovery (tick). All claim
// the completion branch durably before touching the shared results
// directory, and all tolerate the fetch seam being uninstalled (unit tests
// without the operator startup wiring): no cache means no evidence.
// ---------------------------------------------------------------------------

/// `_benchmark_appears_complete`: whether there is evidence the benchmark is
/// actually done.
///
/// Checked signals, short-circuiting on the first hit:
///
/// 1. The controller `/api/progress` reports `is_complete` with no
///    connection error.
/// 2. The controller container in the controller pod is terminated.
/// 3. The JobSet carries a terminal `Completed`/`Failed` condition.
///
/// Signal 3 runs whether or not a controller pod still exists: a pod
/// outliving its controller container is normal (the results sidecar holds
/// it), and the controller may die before pushing final progress. `false`
/// means "no evidence yet, try again next tick" — never "definitely still
/// running".
pub async fn benchmark_appears_complete(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    key: &str,
    body: Option<&Value>,
) -> Result<bool, TickError> {
    // The exact-ownership fence first: a stale callback must not interpret a
    // replacement's JobSet.
    if let Some(parent_uid) = body.and_then(identity::body_uid) {
        let parent_name = body.map(|body| {
            identity::body_name(
                body,
                jobset_name.strip_prefix("aiperf-").unwrap_or(jobset_name),
            )
        });
        if let Some(parent_name) = parent_name {
            match identity::owned_aiperfjob_jobset_uid(
                ctx,
                namespace,
                jobset_name,
                &parent_name,
                Some(&parent_uid),
            )
            .await
            {
                Ok(_) => {}
                // Stale: no evidence. Transient: the TemporaryError
                // propagates, as in Python.
                Err(IdentityError::Stale(_)) => return Ok(false),
                Err(IdentityError::Retry(error)) => return Err(TickError::Classified(error)),
            }
        }
    }

    let host = crate::operator::objects::names::controller_dns_name(jobset_name, namespace)
        .map_err(|error| TickError::Unexpected(error.to_string()))?;
    // Signal 1: the progress probe. A transport failure inside the client is
    // reported in the payload (`connection_error`), matching
    // `ProgressClient.get_progress`; a genuine client error is logged and
    // falls through to the pod/JobSet evidence.
    if let Some(clients) = fetch_clients() {
        let client = clients.acquire(key).await;
        let progress = client.get_progress(&host).await;
        clients.release(key).await;
        match progress {
            Ok(payload) => {
                let connection_error = payload.get("connection_error").is_some_and(value_is_truthy);
                if !connection_error && payload.get("is_complete").is_some_and(value_is_truthy) {
                    return Ok(true);
                }
            }
            Err(error) => {
                debug!(
                    jobset_name,
                    %error,
                    "progress probe during the orphan-claim gate failed"
                );
            }
        }
    }

    // Signal 2: the controller container is terminated.
    let Some(pod) = get_controller_pod(ctx, namespace, jobset_name).await else {
        // No controller pod: either the success path already deleted the
        // JobSet (pods went with it), or the JobSet's own terminal condition
        // is authoritative after pod reaping.
        return Ok(jobset_has_terminal_condition(ctx, namespace, jobset_name, body).await);
    };
    let terminated = pod
        .get("status")
        .and_then(|status| status.get("containerStatuses"))
        .and_then(Value::as_array)
        .and_then(|statuses| container_status_by_name(statuses, containers::CONTROLLER))
        .and_then(|status| status.get("state"))
        .and_then(|state| state.get("terminated"))
        .is_some_and(value_is_truthy);
    if terminated {
        return Ok(true);
    }
    // The pod is alive but the controller container has not reported
    // termination: a sidecar can hold the pod open long past the benchmark,
    // so the JobSet's own terminal condition is still authoritative.
    Ok(jobset_has_terminal_condition(ctx, namespace, jobset_name, body).await)
}

/// `_maybe_recover_orphan_claim`: run orphan-claim recovery when claim +
/// non-terminal + benchmark-done all hold.
///
/// The `_benchmark_appears_complete` gate is load-bearing: firing recovery
/// while the benchmark is still running drives `handle_completion` into a
/// retry-stagnation loop that marks the CR Failed even though the benchmark
/// itself is still in flight.
#[allow(clippy::too_many_arguments)]
pub async fn maybe_recover_orphan_claim(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &Value,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    job_id: &str,
    current_phase: Option<&Value>,
    key: &str,
    staged: &mut StagedStatus,
) -> Result<bool, TickError> {
    if !claims::is_completion_claimed(&args.body) || phase_value_terminal(current_phase) {
        return Ok(false);
    }
    if !benchmark_appears_complete(ctx, namespace, jobset_name, key, Some(&args.body)).await? {
        debug!(
            namespace,
            name,
            "orphan-claim recovery deferred: benchmark not yet complete; continuing the normal monitor tick"
        );
        return Ok(false);
    }
    recover_orphaned_completion_claim(
        ctx,
        args,
        status,
        namespace,
        name,
        jobset_name,
        job_id,
        key,
        staged,
    )
    .await?;
    Ok(true)
}

/// `_recover_orphaned_completion_claim`: re-invoke `handle_completion` for a
/// CR with a stale completion claim.
///
/// `try_claim_completion` stamps the annotation *before*
/// `handle_completion` runs; an operator crash in that window leaves a
/// claimed CR with a non-terminal phase, and every later claim attempt
/// short-circuits. This path converges it, then best-effort signals the
/// controller pod (which may already be gone), then closes the cached
/// client.
#[allow(clippy::too_many_arguments)]
async fn recover_orphaned_completion_claim(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &Value,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    job_id: &str,
    key: &str,
    staged: &mut StagedStatus,
) -> Result<(), TickError> {
    let phase = status.get("phase").and_then(Value::as_str).unwrap_or("");
    warn!(
        namespace,
        name,
        phase,
        "recovering an orphaned completion-claim: the previous handler did \
         not reach a terminal phase; re-running handle_completion to converge"
    );
    let completion_result = completion::handle_completion(
        ctx,
        args,
        namespace,
        jobset_name,
        job_id,
        staged.builder_mut(),
        None,
    )
    .await;
    if completion_result.is_ok() {
        if ctx.cancellation().is_requested(key) {
            info!(
                namespace,
                name,
                "cancellation requested during orphaned-claim recovery; skipping the controller shutdown"
            );
        } else {
            let host = crate::operator::objects::names::controller_dns_name(jobset_name, namespace)
                .map_err(|error| TickError::Unexpected(error.to_string()))?;
            if let Some(clients) = fetch_clients() {
                let client = clients.acquire(key).await;
                if let Err(error) = client.send_shutdown(&host).await {
                    // Expected when the controller pod is already gone.
                    debug!(namespace, name, %error, "send_shutdown during orphaned-claim recovery failed");
                }
                clients.release(key).await;
            }
        }
    }
    // Python's `finally`: the cached client closes even when completion
    // raised (the transient-fetch retry propagates through).
    close_progress_client(key).await;
    completion_result.map_err(TickError::Classified)?;
    Ok(())
}

/// `_skip_terminated_controller_recovery`: an existing lifecycle owner
/// already decided this run.
fn skip_terminated_controller_recovery(key: &str, status: &Value) -> bool {
    // The running benchmark already pushed a fatal reason through its
    // sidecar: its field watch owns the terminal status, and a later sidecar
    // artifact probe must not reinterpret that intentional failure.
    completion::shutdown_sent_contains(key)
        || status.get("controllerFailure").is_some_and(value_is_truthy)
}

/// `_terminated_controller_jobset_is_current`: whether salvage still targets
/// this AIPerfJob's exact JobSet.
async fn terminated_controller_jobset_is_current(
    ctx: &HandlerContext,
    body: &Value,
    namespace: &str,
    name: &str,
    jobset_name: &str,
) -> Result<bool, TickError> {
    let Some(parent_uid) = identity::body_uid(body) else {
        return Ok(true);
    };
    match identity::owned_aiperfjob_jobset_uid(
        ctx,
        namespace,
        jobset_name,
        &identity::body_name(body, name),
        Some(&parent_uid),
    )
    .await
    {
        Ok(uid) => Ok(uid.is_some()),
        Err(IdentityError::Stale(_)) => Ok(false),
        Err(IdentityError::Retry(error)) => Err(TickError::Classified(error)),
    }
}

/// `_controller_pod_for_recovery`: use the watched Pod when present,
/// otherwise find it for broad recovery.
async fn controller_pod_for_recovery(
    ctx: &HandlerContext,
    namespace: &str,
    jobset_name: &str,
    event_pod: Option<&Value>,
) -> Option<Value> {
    match event_pod {
        Some(pod) => Some(pod.clone()),
        None => get_controller_pod(ctx, namespace, jobset_name).await,
    }
}

/// `_maybe_recover_terminated_controller`: recover results from the sidecar
/// when the controller container terminated.
///
/// A regular sidecar keeps the pod alive long enough for salvage, so JobSet
/// terminal conditions alone cannot be relied on. The Pod-event recovery
/// path shares the epoch-keyed destination directory and the cached client
/// with normal completion, so it claims before the first fetch; a durable
/// claim that survives a crash is resumed by
/// [`maybe_recover_orphan_claim`].
#[allow(clippy::too_many_arguments)]
pub async fn maybe_recover_terminated_controller(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &Value,
    namespace: &str,
    jobset_name: &str,
    job_id: &str,
    key: &str,
    name: &str,
    pod: Option<&Value>,
    jobset_verified: bool,
    staged: &mut StagedStatus,
) -> Result<bool, TickError> {
    // A controller fatal event owns completion, but a dataset-marked Pod
    // event must still enrich its cause, before or after the field watch sets
    // Failed. That arm reads no artifacts and takes no completion claim;
    // other terminal states and ordinary termination recovery stay shut.
    // The bypass is keyed on the failure itself, not on the skip: a claim
    // won or lost by a normal completion also latches the skip, and that
    // in-flight completion must not be failed or have its claim cleared.
    let skip_recovery = skip_terminated_controller_recovery(key, status);
    let failure_owns_status = status.get("controllerFailure").is_some_and(value_is_truthy)
        || phase_value_is(status.get("phase"), Phase::Failed);
    let enriches_dataset_failure = skip_recovery
        && failure_owns_status
        && (!status_phase_terminal(status) || phase_value_is(status.get("phase"), Phase::Failed))
        && pod.is_some_and(|pod| terminated_dataset_info(pod).is_some());
    if skip_recovery && !enriches_dataset_failure {
        return Ok(true);
    }
    let Some(pod) = controller_pod_for_recovery(ctx, namespace, jobset_name, pod).await else {
        return Ok(false);
    };
    let Some((exit_code, reason)) =
        terminated_dataset_info(&pod).or_else(|| terminated_controller_info(&pod))
    else {
        return Ok(false);
    };
    if enriches_dataset_failure && !is_dataset_unavailable_reason(&reason) {
        // The enrichment bypass never claims completion or reads artifacts.
        return Ok(true);
    }
    let pod_name = pod
        .pointer("/metadata/name")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !jobset_verified
        && !terminated_controller_jobset_is_current(ctx, &args.body, namespace, name, jobset_name)
            .await?
    {
        return Ok(true);
    }
    if ctx.cancellation().is_requested(key) {
        debug!(
            namespace,
            name,
            "cancellation requested before terminated-controller salvage; skipping recovery side effects"
        );
        return Ok(true);
    }
    if is_dataset_unavailable_reason(&reason) {
        // Dataset preparation failed before execution. There can be no valid
        // benchmark checkpoint to salvage; presenting one would hide the real
        // startup failure behind a fabricated partial-result recovery.
        let now = now_string(ctx.clock());
        staged
            .builder_mut()
            .set_phase(Phase::Failed)
            .set_error(Some(&reason))
            .set_completion_time(&now);
        set_dataset_unavailable_condition(staged, &reason, &now);
        staged.finalize(&now);
        // Status-only enrichment must not wait on artifact work. Leave an
        // active harvest's client and claim latch under its owner's control.
        if let Some(_harvest_guard) = completion::try_acquire_harvest(key) {
            close_progress_client(key).await;
        }
        return Ok(true);
    }
    let Some(harvest_guard) = completion::try_acquire_harvest(key) else {
        return Err(TickError::Classified(HandlerError::temporary(
            "Controller harvest is already active; retrying without overlapping artifact writes",
            Duration::from_secs(5),
        )));
    };
    warn!(
        pod_name,
        reason,
        exit_code,
        "controller container terminated; attempting results recovery from the sidecar"
    );
    let key_names = match crate::operator::handlers::create::completion_key_export_names(
        ctx, namespace, &args.body,
    )
    .await
    {
        Ok(key_names) => key_names,
        Err(HandlerError::Permanent { message }) => {
            // An unverifiable run ConfigMap can never converge: terminalize
            // instead of returning an error that would end the tick before
            // the timeout gate and re-fail on every monitor tick.
            completion::fail_unverifiable_completion(
                ctx,
                args,
                jobset_name,
                job_id,
                staged.builder_mut(),
                &message,
            );
            return Ok(true);
        }
        Err(error) => return Err(TickError::Classified(error)),
    };
    // Claim before the first fetch: a racing winner is the only other path
    // that may stream into the shared destination directory or close the
    // client.
    if !completion::try_claim_completion(ctx, namespace, name, &args.body)
        .await
        .map_err(TickError::Classified)?
    {
        return Ok(false);
    }
    let host = crate::operator::objects::names::controller_dns_name(jobset_name, namespace)
        .map_err(|error| TickError::Unexpected(error.to_string()))?;
    let mut result = fetch_results_with_retry(
        ctx,
        &host,
        namespace,
        job_id,
        Some(&args.body),
        None,
        &key_names,
    )
    .await
    .map_err(TickError::Classified)?;
    result =
        recover_controller_result_from_disk(ctx, &args.body, namespace, job_id, result, &key_names)
            .await?;
    if ctx.cancellation().is_requested(key) {
        debug!(
            namespace,
            name,
            "cancellation requested during terminated-controller salvage; skipping recovery side effects"
        );
        return Ok(true);
    }
    if !result.downloaded.is_empty() {
        let terminal_failure = (exit_code != 0)
            .then(|| format!("Controller executor failed (exit {exit_code}): {reason}"));
        drop(harvest_guard);
        completion::handle_completion_with_result(
            ctx,
            args,
            namespace,
            jobset_name,
            job_id,
            staged.builder_mut(),
            result,
            None,
            terminal_failure.as_deref(),
        )
        .await
        .map_err(TickError::Classified)?;
        return Ok(true);
    }
    salvage_terminated_controller_results(
        ctx, args, result, status, namespace, job_id, &reason, &key_names, staged,
    )
    .await?;
    Ok(true)
}

/// `_apply_live_status_partial_results`: copy CR live metrics into terminal
/// partial result fields. Returns whether anything
/// was recovered.
fn apply_live_status_partial_results(status: &Value, staged: &mut StagedStatus) -> bool {
    let mut recovered = false;
    let live_metrics = status.get("liveMetrics").and_then(Value::as_object);
    let has_live_metrics = live_metrics.is_some_and(|metrics| {
        metrics
            .get("metrics")
            .and_then(Value::as_object)
            .is_some_and(|inner| !inner.is_empty())
    });
    if let (true, Some(live_metrics)) = (has_live_metrics, live_metrics) {
        staged
            .builder_mut()
            .set_results(completion::metrics_payload_for_status(&Value::Object(
                live_metrics.clone(),
            )));
        recovered = true;
    }
    let live_summary = status.get("liveSummary").and_then(Value::as_object);
    if let Some(live_summary) = live_summary.filter(|summary| !summary.is_empty()) {
        staged
            .builder_mut()
            .set_summary(completion::metrics_payload_for_status(&Value::Object(
                live_summary.clone(),
            )));
        recovered = true;
    } else if recovered {
        let summary = completion::metrics_summary_status_dict(&Value::Object(
            live_metrics.cloned().unwrap_or_default(),
        ));
        if !summary.is_empty() {
            staged.builder_mut().set_summary(Value::Object(summary));
        }
    }
    recovered
}

/// `_recover_from_live_status`: salvage CR live metrics as partial results
/// and mark the CR Failed.
#[allow(clippy::too_many_arguments)]
async fn recover_from_live_status(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &Value,
    job_id: &str,
    reason: &str,
    staged: &mut StagedStatus,
) -> Result<bool, TickError> {
    if !apply_live_status_partial_results(status, staged) {
        return Ok(false);
    }
    let cause = if args
        .body
        .pointer("/status/controllerFailure")
        .is_some_and(value_is_truthy)
    {
        "Controller reported failure"
    } else {
        "Controller container terminated"
    };
    let error = format!(
        "{cause} before final export; recovered partial live metrics from CR status: {reason}"
    );
    let now = now_string(ctx.clock());
    staged
        .builder_mut()
        .set_phase(Phase::Failed)
        .set_error(Some(&error))
        .set_completion_time(&now);
    staged.builder_mut().conditions_mut().set_true(
        ConditionType::ResultsAvailable,
        "PartialLiveMetricsRecovered",
        "Recovered partial live metrics from CR status",
        &now,
    );
    staged.finalize(&now);
    emit_failed(&args.events, &args.body, job_id, &error);
    Ok(true)
}

/// `_run_artifact_inventory`: direct-file names, directory mtime, and bytes
/// like `list_runs`.
fn run_artifact_inventory(run_path: &Path) -> std::io::Result<(Vec<String>, i64, i64)> {
    let mut entries: Vec<(String, u64)> = Vec::new();
    for entry in std::fs::read_dir(run_path)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == aiperf_results::results_layout::READY_MARKER_NAME {
            continue;
        }
        entries.push((name, entry.metadata()?.len()));
    }
    entries.sort();
    let names = entries
        .iter()
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    let total = entries.iter().map(|(_, size)| *size as i64).sum::<i64>();
    let mtime = run_path
        .metadata()?
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0);
    Ok((names, mtime, total))
}

/// Stage salvaged checkpoint metrics as terminal partial results.
///
/// The checkpoint export is the native series shape, so the same
/// series→flat projection the completion record path and the live-status
/// salvage apply runs here too: without it a checkpoint-salvaged run carries
/// a series-shaped `status.results` while the adjacent `status.summary` (which
/// flattens internally) is flat, and the dashboard's `.<tag>.avg` reads of
/// `status.results.metrics` render empty. The summary derives from the
/// projected payload so both fields agree in shape by construction.
fn stage_checkpoint_partial_results(metrics: &Map<String, Value>, staged: &mut StagedStatus) {
    let projected = completion::metrics_payload_for_status(&Value::Object(metrics.clone()));
    let summary = completion::metrics_summary_status_dict(&projected);
    staged.builder_mut().set_results(projected);
    if !summary.is_empty() {
        staged.builder_mut().set_summary(Value::Object(summary));
    }
}

/// `_recover_from_partial_checkpoints`: salvage partial checkpoint files and
/// mark the CR Failed.
#[allow(clippy::too_many_arguments)]
async fn recover_from_partial_checkpoints(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    result: &ControllerFetchResult,
    status: Option<&Value>,
    namespace: &str,
    job_id: &str,
    key_names: &KeyExportNames,
    staged: &mut StagedStatus,
) -> Result<(), TickError> {
    let epoch = aiperf_results::results_layout::epoch_key_from_body(&args.body)
        .map_err(|error| TickError::Unexpected(error.to_string()))?;
    let dest_dir =
        aiperf_results::results_layout::run_dir(ctx.results_dir(), namespace, job_id, &epoch);
    let checkpoint_metrics = {
        let dest = dest_dir.clone();
        let checkpoints = result.checkpoints.clone();
        let json_name = key_names.json_name.clone();
        tokio::task::spawn_blocking(move || {
            completion::parse_metrics_from_files(&dest, &checkpoints, json_name.as_ref())
        })
        .await
        .map_err(|error| {
            TickError::Unexpected(format!("checkpoint metrics parse failed: {error}"))
        })?
    };
    let now = now_string(ctx.clock());
    if let Some(metrics) = &checkpoint_metrics {
        stage_checkpoint_partial_results(metrics, staged);
    } else if let Some(status) = status {
        apply_live_status_partial_results(status, staged);
    }
    let cause = if args
        .body
        .pointer("/status/controllerFailure")
        .is_some_and(value_is_truthy)
    {
        "Controller reported failure"
    } else {
        "Controller container terminated"
    };
    let error = format!(
        "{cause} before final export; recovered {} partial checkpoint file(s)",
        result.checkpoints.len()
    );
    // The readiness marker makes the operator results-server actually serve
    // the salvaged checkpoint artifacts; a concurrently accepted CR
    // cancellation wins over salvage failure when the marker is published.
    let catalog_marker =
        crate::runs_index::begin_catalog_update(ctx.results_dir(), namespace, job_id, &epoch);
    {
        let dest = dest_dir.clone();
        let terminal_error = error.clone();
        tokio::task::spawn_blocking(move || {
            aiperf_results::results_layout::write_ready_marker(
                &dest,
                &aiperf_results::results_layout::ReadyMarkerOptions {
                    terminal_phase: Some("Failed".to_owned()),
                    terminal_error: Some(terminal_error),
                    honor_cancel_intent: true,
                    ..Default::default()
                },
            )
        })
        .await
        .map_err(|error| TickError::Unexpected(format!("ready-marker task failed: {error}")))?
        .map_err(|error| TickError::Unexpected(error.to_string()))?;
    }
    let mut was_cancelled = {
        let dest = dest_dir.clone();
        tokio::task::spawn_blocking(move || {
            aiperf_results::results_layout::has_cancel_intent(&dest)
        })
        .await
        .map_err(|error| TickError::Unexpected(format!("cancel-intent task failed: {error}")))?
        .map_err(|error| TickError::Unexpected(error.to_string()))?
    };
    if was_cancelled {
        staged
            .builder_mut()
            .set_phase(Phase::Cancelled)
            .set_error(None)
            .set_completion_time(&now);
    } else {
        staged
            .builder_mut()
            .set_phase(Phase::Failed)
            .set_error(Some(&error))
            .set_completion_time(&now);
    }
    let index_result: Result<(), TickError> = async {
        let (files, mtime_epoch, total_size_bytes) = {
            let dest = dest_dir.clone();
            tokio::task::spawn_blocking(move || run_artifact_inventory(&dest))
                .await
                .map_err(|error| TickError::Unexpected(format!("inventory task failed: {error}")))?
                .map_err(|error| TickError::Unexpected(error.to_string()))?
        };
        let metrics_value = checkpoint_metrics
            .clone()
            .map(Value::Object)
            .unwrap_or(Value::Null);
        let metrics_map = metrics_value.as_object().cloned().unwrap_or_default();
        let summary_blob = if metrics_map.is_empty() {
            Vec::new()
        } else {
            let raw = serde_json::to_vec(&Value::Object(metrics_map.clone()))
                .map_err(|error| TickError::Unexpected(error.to_string()))?;
            zstd::stream::encode_all(std::io::Cursor::new(raw), 3)
                .map_err(|error| TickError::Unexpected(error.to_string()))?
        };
        let start_time = metrics_map
            .get("start_time")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let index = ctx.index_handle();
        let (namespace, job_id, epoch, error, phase) = (
            namespace.to_owned(),
            job_id.to_owned(),
            epoch.clone(),
            error.clone(),
            if was_cancelled { "Cancelled" } else { "Failed" },
        );
        tokio::task::spawn_blocking(move || -> Result<(), TickError> {
            index
                .upsert_run_completed(
                    &namespace,
                    &job_id,
                    &epoch,
                    &summary_blob,
                    &Value::Object(metrics_map),
                    &files,
                    mtime_epoch,
                    start_time.as_deref(),
                    None,
                    total_size_bytes,
                    phase,
                    (!was_cancelled).then_some(error.as_str()),
                )
                .map_err(|error| TickError::Unexpected(error.to_string()))?;
            Ok(())
        })
        .await
        .map_err(|error| TickError::Unexpected(format!("index task failed: {error}")))??;
        Ok(())
    }
    .await;
    match index_result {
        Ok(()) => {
            crate::runs_index::finish_catalog_update(catalog_marker.as_deref());
        }
        Err(error) => {
            warn!(job_id, %error, "failed to index partial checkpoints");
            staged.builder_mut().conditions_mut().set_false(
                ConditionType::IndexUpdated,
                "IndexUpdateFailed",
                &format!("Index write failed: {error}"),
                &now,
            );
            emit_index_update_failed(&args.events, &args.body, &error.to_string());
        }
    }
    staged
        .builder_mut()
        .set_results_path(&dest_dir.display().to_string());
    // runEpoch lets the operator-API metrics fallback resolve the canonical
    // runs URL; without it sweep children hitting this path silently drop
    // out of the parent aggregate.
    if !epoch.is_empty()
        && epoch.bytes().all(|byte| byte.is_ascii_digit())
        && let Ok(epoch_int) = epoch.parse::<i64>()
    {
        staged.builder_mut().set_run_epoch(epoch_int);
    }
    staged.builder_mut().conditions_mut().set_true(
        ConditionType::ResultsAvailable,
        "PartialCheckpointRecovered",
        &format!(
            "Recovered {} partial checkpoint file(s)",
            result.checkpoints.len()
        ),
        &now,
    );
    if !was_cancelled {
        let dest = dest_dir.clone();
        let late_cancelled = tokio::task::spawn_blocking(move || {
            aiperf_results::results_layout::has_cancel_intent(&dest)
        })
        .await
        .map_err(|error| TickError::Unexpected(format!("cancel-intent task failed: {error}")))?
        .map_err(|error| TickError::Unexpected(error.to_string()))?;
        if late_cancelled {
            was_cancelled = true;
            staged
                .builder_mut()
                .set_phase(Phase::Cancelled)
                .set_error(None);
            // `_upsert_cancelled_phase`: best-effort — the cancelled ready
            // marker stays authoritative when the write fails.
            let index = ctx.index_handle();
            let (namespace, job_id, epoch) =
                (namespace.to_owned(), job_id.to_owned(), epoch.clone());
            let joined = tokio::task::spawn_blocking(move || {
                index.upsert_run_phase(&namespace, &job_id, &epoch, "Cancelled")
            })
            .await;
            match joined {
                Ok(Ok(())) => {}
                Ok(Err(error)) => warn!(%error, "failed to index accepted cancellation"),
                Err(error) => warn!(%error, "cancel-index task failed"),
            }
        }
    }
    staged.finalize(&now);
    emit_results_stored(
        &args.events,
        &args.body,
        &dest_dir.display().to_string(),
        result.checkpoints.len(),
    );
    if was_cancelled {
        emit_cancelled(&args.events, &args.body, job_id);
    } else {
        emit_failed(&args.events, &args.body, job_id, &error);
    }
    Ok(())
}

/// `_fail_unrecoverable_controller`: mark the CR Failed while preserving
/// diagnostic resources when no results can be recovered.
async fn fail_unrecoverable_controller(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    job_id: &str,
    reason: &str,
    staged: &mut StagedStatus,
) -> Result<(), TickError> {
    // Failure evidence is retained even when nothing can be harvested.
    // JobSet/Pod teardown belongs exclusively to lifecycle/TTL policy.
    let has_reported_failure = args
        .body
        .pointer("/status/controllerFailure")
        .is_some_and(value_is_truthy);
    let error = if has_reported_failure {
        format!("Controller reported failure before results were recoverable: {reason}")
    } else {
        format!("Controller container terminated before results were recoverable: {reason}")
    };
    let now = now_string(ctx.clock());
    staged
        .builder_mut()
        .set_phase(Phase::Failed)
        .set_error(Some(&error))
        .set_completion_time(&now);
    staged.builder_mut().conditions_mut().set_false(
        ConditionType::ResultsAvailable,
        if has_reported_failure {
            "ResultsUnrecoverable"
        } else {
            "ControllerTerminated"
        },
        if has_reported_failure {
            "Controller outcome: failed; no recoverable result files harvested"
        } else {
            "Controller terminated before exporting recoverable result files"
        },
        &now,
    );
    staged.finalize(&now);
    emit_failed(&args.events, &args.body, job_id, &error);
    Ok(())
}

/// `_salvage_terminated_controller_results`: dispatch the claimed salvage
/// branches for a terminated controller.
///
/// Tries, in order: partial checkpoint files, live CR status metrics, and
/// finally the unrecoverable-failure path. Exactly one branch runs; every
/// branch stamps a terminal phase and retains diagnostic resources for the
/// lifecycle/TTL owner. The caller holds the durable completion claim.
#[allow(clippy::too_many_arguments)]
async fn salvage_terminated_controller_results(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    result: ControllerFetchResult,
    status: &Value,
    namespace: &str,
    job_id: &str,
    reason: &str,
    key_names: &KeyExportNames,
    staged: &mut StagedStatus,
) -> Result<(), TickError> {
    if !result.checkpoints.is_empty() {
        return recover_from_partial_checkpoints(
            ctx,
            args,
            &result,
            Some(status),
            namespace,
            job_id,
            key_names,
            staged,
        )
        .await;
    }
    if recover_from_live_status(ctx, args, status, job_id, reason, staged).await? {
        return Ok(());
    }
    fail_unrecoverable_controller(ctx, args, job_id, reason, staged).await
}

/// `_maybe_recover_exported_results_from_sidecar`: complete a job from final
/// exports served by the results sidecar.
///
/// The success-path counterpart to terminated-controller salvage: when
/// controller API traffic is blackholed the controller container keeps
/// running and salvage never fires, but the sidecar is independent of that
/// API port and only exposes top-level result files after the ready marker
/// exists — so key exports there are sufficient evidence that the benchmark
/// completed and can be finalized. The listing is read-only, so the evidence
/// is gathered before anything is written; the claim lands before the
/// download because the destination directory is shared with every other
/// completion path and a losing racer must never stream into it.
#[allow(clippy::too_many_arguments)]
pub async fn maybe_recover_exported_results_from_sidecar(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    job_id: &str,
    status: &Value,
    key: &str,
    staged: &mut StagedStatus,
) -> Result<bool, TickError> {
    // `status` feeds the caller's builder, not this fn — kept for the
    // Python call shape.
    let _ = status;
    // After an operator restart the in-process shutdown-sent set is empty
    // even when a durable claim annotation already exists on the CR.
    if completion::shutdown_sent_contains(key) {
        return Ok(false);
    }
    let host = crate::operator::objects::names::controller_dns_name(jobset_name, namespace)
        .map_err(|error| TickError::Unexpected(error.to_string()))?;
    let epoch = aiperf_results::results_layout::epoch_key_from_body(&args.body)
        .map_err(|error| TickError::Unexpected(error.to_string()))?;
    let dest_dir =
        aiperf_results::results_layout::run_dir(ctx.results_dir(), namespace, job_id, &epoch);
    let Some(clients) = fetch_clients() else {
        return Ok(false);
    };
    let sidecar = clients.sidecar_client();
    let available = match sidecar.get_results_list(&host).await {
        Ok(available) => available.unwrap_or_default(),
        Err(error) => {
            debug!(namespace, name, %error, "sidecar export recovery unavailable");
            return Ok(false);
        }
    };
    let exported: std::collections::HashSet<&str> = available
        .iter()
        .filter(|entry| entry.is_object())
        .filter_map(|entry| entry.get("name"))
        .filter(|name| value_is_truthy(name))
        .filter_map(Value::as_str)
        .collect();
    // Resolved summary names cannot contain '/', so checkpoints alone cannot
    // complete a run. Avoid resolving the ConfigMap for checkpoint-only listings.
    if exported.iter().all(|name| name.starts_with("checkpoints/")) {
        return Ok(false);
    }
    let key_names = match crate::operator::handlers::create::completion_key_export_names(
        ctx, namespace, &args.body,
    )
    .await
    {
        Ok(key_names) => key_names,
        Err(HandlerError::Permanent { message }) => {
            // An unverifiable run ConfigMap can never converge: terminalize
            // instead of returning an error that would end the tick before
            // the timeout gate and re-fail on every monitor tick.
            completion::fail_unverifiable_completion(
                ctx,
                args,
                jobset_name,
                job_id,
                staged.builder_mut(),
                &message,
            );
            return Ok(true);
        }
        Err(error) => return Err(TickError::Classified(error)),
    };
    if !key_names.names().iter().any(|name| exported.contains(name)) {
        return Ok(false);
    }
    if ctx.cancellation().is_requested(key) {
        debug!(
            namespace,
            name,
            "cancellation requested during sidecar export recovery; skipping completion side effects"
        );
        return Ok(true);
    }
    if !completion::try_claim_completion(ctx, namespace, name, &args.body)
        .await
        .map_err(TickError::Classified)?
    {
        return Ok(false);
    }
    let Some(harvest_guard) = completion::try_acquire_harvest(key) else {
        return Err(TickError::Classified(HandlerError::temporary(
            "Sidecar harvest is already active; retrying without overlapping artifact writes",
            Duration::from_secs(5),
        )));
    };
    let downloaded = match sidecar.download_all_results(&host, &dest_dir).await {
        Ok(downloaded) => downloaded,
        Err(error) => {
            debug!(namespace, name, %error, "sidecar export download failed");
            return Ok(false);
        }
    };
    let (final_files, checkpoint_files) = split_downloaded(Some(&downloaded));
    drop(harvest_guard);
    completion::handle_completion_with_result(
        ctx,
        args,
        namespace,
        jobset_name,
        job_id,
        staged.builder_mut(),
        ControllerFetchResult {
            metrics: None,
            downloaded: final_files,
            checkpoints: checkpoint_files,
            error: String::new(),
        },
        None,
        None,
    )
    .await
    .map_err(TickError::Classified)?;
    Ok(true)
}

// ---------------------------------------------------------------------------
// The worker/progress phase
// ---------------------------------------------------------------------------

/// Phases from which the results-sidecar completion path may still fire.
///
/// A run that completes before the operator's first successful progress poll
/// never leaves Initializing, so it must be recoverable too
/// (`_NON_TERMINAL_RECOVERABLE_PHASES`).
const NON_TERMINAL_RECOVERABLE_PHASES: [Phase; 2] = [Phase::Initializing, Phase::Running];

/// `_run_worker_and_progress_phase`: worker aggregation, the startup-issue
/// reconcile, then the (deferred) salvage and sidecar recovery.
#[allow(clippy::too_many_arguments)]
pub async fn run_worker_and_progress_phase(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &Value,
    jobset: &Value,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    job_id: &str,
    current_phase: Option<&Value>,
    key: &str,
    staged: &mut StagedStatus,
) -> Result<(), TickError> {
    let now = now_string(ctx.clock());
    let (workers_ready, workers_succeeded, _total_workers) = update_worker_counts(
        status,
        jobset,
        args.spec().unwrap_or(&Value::Null),
        staged,
        &now,
    );
    set_initializing_when_workers_start(current_phase, workers_ready, workers_succeeded, staged);

    if reconcile_pod_startup_issue(
        ctx,
        &args.events,
        &args.body,
        status,
        staged,
        namespace,
        name,
        jobset_name,
        job_id,
        key,
        None,
    )
    .await?
    {
        return Ok(());
    }

    // `_maybe_recover_terminated_controller`: salvage
    // via the claim, the fetch-retry loop and `handle_completion`, then close
    // the progress client. `jobset_verified` is the Python default here; the
    // Pod-event path is the one that passes `true`.
    if maybe_recover_terminated_controller(
        ctx,
        args,
        status,
        namespace,
        jobset_name,
        job_id,
        key,
        name,
        None,
        false,
        staged,
    )
    .await?
    {
        close_progress_client(key).await;
        return Ok(());
    }

    // `as_phase(sb.get_phase() or current_phase)`: a benchmark can finish
    // between two ticks and take the controller API with it, so recovery
    // cannot gate on Running alone.
    // `sb.get_phase() or current_phase`: an empty staged phase falls back,
    // matching Python truthiness.
    let effective_phase = match staged.phase().filter(|phase| !phase.is_empty()) {
        Some(phase) => Phase::from_status_str(phase),
        None => current_phase
            .and_then(Value::as_str)
            .map_or(Phase::Pending, Phase::from_status_str),
    };
    // `_maybe_recover_exported_results_from_sidecar`.
    // This is the only path that can complete a run whose controller has exited
    // and whose results-sidecar keeps the JobSet's controller Job alive
    // forever — the `benchmark-complete` annotation is written by nobody, and
    // the JobSet can never reach a terminal condition.
    if NON_TERMINAL_RECOVERABLE_PHASES.contains(&effective_phase)
        && maybe_recover_exported_results_from_sidecar(
            ctx,
            args,
            namespace,
            name,
            jobset_name,
            job_id,
            status,
            key,
            staged,
        )
        .await?
    {
        return Ok(());
    }

    publish_live_metrics(
        ctx,
        namespace,
        name,
        &args.body,
        jobset_name,
        jobset,
        key,
        effective_phase,
        status.get("subPhase").and_then(Value::as_str),
        staged,
    )
    .await;
    let now = now_string(ctx.clock());
    staged.finalize(&now);
    Ok(())
}

/// Best-effort presentation snapshot; completion remains the report authority.
#[allow(clippy::too_many_arguments)] // the monitor tick's identity plus the parent it annotates
async fn publish_live_metrics(
    ctx: &HandlerContext,
    namespace: &str,
    parent_name: &str,
    parent: &Value,
    jobset_name: &str,
    jobset: &Value,
    key: &str,
    phase: Phase,
    current_sub_phase: Option<&str>,
    staged: &mut StagedStatus,
) {
    if phase.is_terminal()
        || staged
            .phase()
            .is_some_and(|phase| Phase::from_status_str(phase).is_terminal())
    {
        return;
    }
    let Some(clients) = fetch_clients() else {
        return;
    };
    let Ok(host) = crate::operator::objects::names::controller_dns_name(jobset_name, namespace)
    else {
        return;
    };
    let client = clients.acquire(key).await;
    let metrics = client.get_metrics(&host).await;
    let progress = client.get_progress(&host).await;
    clients.release(key).await;
    let has_live_metrics = metrics
        .as_ref()
        .ok()
        .and_then(|metrics| metrics.as_ref())
        .and_then(|metrics| metrics.get("metrics"))
        .and_then(Value::as_object)
        .is_some_and(|metrics| !metrics.is_empty());
    match progress {
        Ok(progress)
            if !progress
                .get("connection_error")
                .is_some_and(value_is_truthy) =>
        {
            stage_controller_progress_metadata(
                &progress,
                has_live_metrics,
                current_sub_phase,
                staged,
                &now_string(ctx.clock()),
            );
            match completion::build_live_phase_sample(&progress, ctx.clock().now_utc_ns()) {
                Ok((phases, current)) if !phases.is_empty() => {
                    // Most recently started phase (first on ties), kept even
                    // when it has sent nothing yet so `currentPhase` always
                    // names a key of `phases`.
                    let current = current.filter(|name| phases.contains_key(name));
                    if let Some(name) = current.as_deref() {
                        if let Some(current) = phases.get(name) {
                            for field in ["requestsCompleted", "requestsTotal", "requestsPerSecond"]
                            {
                                if let Some(value) = current.get(field) {
                                    staged.set(field, value.clone());
                                }
                            }
                        }
                        staged.set("currentPhase", json!(name));
                        staged.builder_mut().set_phase(Phase::Running);
                    }
                    staged.set("phases", Value::Object(phases));
                }
                Err(error) => {
                    debug!(jobset_name, %error, "invalid live progress; retaining the previous snapshot")
                }
                Ok(_) => {}
            }
        }
        Err(error) => {
            debug!(jobset_name, %error, "live progress fetch failed; continuing monitor tick")
        }
        Ok(_) => {}
    }
    match metrics {
        Ok(Some(metrics)) if metrics.get("metrics").is_some_and(Value::is_object) => {
            let metrics = completion::metrics_payload_for_status(&metrics);
            let summary = completion::metrics_summary_status_dict(&metrics);
            if !summary.is_empty() {
                staged.set("liveMetrics", metrics);
                staged.set("liveSummary", Value::Object(summary.clone()));
                staged.set("summary", Value::Object(summary));
            }
        }
        Ok(_) => debug!(
            jobset_name,
            "live metrics unavailable; retaining the previous snapshot"
        ),
        Err(error) => {
            debug!(jobset_name, %error, "live metrics fetch failed; continuing monitor tick")
        }
    }
    if let Some(annotations) = progress_annotations(staged.staged(), current_sub_phase) {
        patch_progress_annotations(
            ctx,
            namespace,
            (parent_name, parent),
            (jobset_name, jobset),
            &annotations,
        )
        .await;
    }
}

/// The five progress annotations `kubectl` watchers poll without parsing
/// status objects: `progress-phase`, `progress-percent`, `progress-requests`,
/// `progress-status` and `system-state`.
///
/// Derived from the values this tick stages on the CR — the same
/// `currentPhase`, projected phase counters and (monotonically floored)
/// `subPhase` the status carries — so an annotation never disagrees with the
/// status it mirrors. `None` when there is no lifecycle state to report.
fn progress_annotations(
    staged: &Map<String, Value>,
    current_sub_phase: Option<&str>,
) -> Option<Map<String, Value>> {
    use aiperf_core::kubernetes_contracts::vocabulary::progress_annotations as keys;
    let system_state = staged
        .get("subPhase")
        .and_then(Value::as_str)
        .or(current_sub_phase)?;
    let mut annotations = Map::new();
    annotations.insert(keys::SYSTEM_STATE.to_owned(), json!(system_state));
    let phases = staged.get("phases").and_then(Value::as_object);
    if phases.is_none_or(Map::is_empty) {
        annotations.insert(keys::STATUS.to_owned(), json!("initializing"));
        return Some(annotations);
    }
    let current = staged.get("currentPhase").and_then(Value::as_str);
    let active = current.and_then(|name| phases.and_then(|phases| phases.get(name)));
    if let Some(name) = current {
        annotations.insert(keys::PHASE.to_owned(), json!(name));
    }
    let completed = active
        .and_then(|phase| phase.get("requestsCompleted"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let total = active
        .and_then(|phase| phase.get("requestsTotal"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let percent = active
        .and_then(|phase| phase.get("requestsProgressPercent"))
        .and_then(Value::as_f64);
    let status = if percent.is_some_and(|percent| percent >= 100.0) {
        "completing"
    } else if completed > 0 {
        "running"
    } else {
        "starting"
    };
    annotations.insert(keys::STATUS.to_owned(), json!(status));
    if let Some(percent) = percent {
        annotations.insert(keys::PERCENT.to_owned(), json!(format!("{percent:.1}")));
    }
    if total > 0 {
        annotations.insert(
            keys::REQUESTS.to_owned(),
            json!(format!("{completed}/{total}")),
        );
    }
    Some(annotations)
}

/// Mirror the progress annotations onto the JobSet and the AIPerfJob.
/// Best-effort: an annotation failure never fails the monitor tick, and one
/// object's failure does not skip the other. Each object is written only when
/// its observed annotations differ, and every write is fenced on the observed
/// incarnation's UID so a same-name replacement never inherits them.
async fn patch_progress_annotations(
    ctx: &HandlerContext,
    namespace: &str,
    (parent_name, parent): (&str, &Value),
    (jobset_name, jobset): (&str, &Value),
    annotations: &Map<String, Value>,
) {
    if let Some(ops) = progress_annotation_ops(jobset, annotations)
        && let Err(error) = jobsets_api(ctx, namespace)
            .patch(
                jobset_name,
                &PatchParams::default(),
                &KubePatch::<Value>::Json(ops),
            )
            .await
    {
        debug!(jobset_name, %error, "failed to patch JobSet progress annotations");
    }
    if let Some(ops) = progress_annotation_ops(parent, annotations)
        && let Err(error) = aiperfjobs_api(ctx, namespace)
            .patch(
                parent_name,
                &PatchParams::default(),
                &KubePatch::<Value>::Json(ops),
            )
            .await
    {
        debug!(parent_name, %error, "failed to patch AIPerfJob progress annotations");
    }
}

/// The UID-fenced JSON-patch that brings `body`'s progress annotations to
/// `desired`; `None` when they already match (no write) or the observed body
/// carries no UID to fence on.
///
/// Only changed keys are written. When the observed body has no annotation
/// map, creating it would replace one a rival wrote since the observation, so
/// that case is additionally bound to the observed `resourceVersion`.
fn progress_annotation_ops(
    body: &Value,
    desired: &Map<String, Value>,
) -> Option<json_patch::Patch> {
    let uid = body
        .pointer("/metadata/uid")
        .and_then(Value::as_str)
        .filter(|uid| !uid.is_empty())?;
    let current = body
        .pointer("/metadata/annotations")
        .and_then(Value::as_object);
    let mut changed = desired
        .iter()
        .filter(|(key, value)| current.and_then(|current| current.get(*key)) != Some(*value))
        .peekable();
    changed.peek()?;
    let mut ops = vec![json!({"op": "test", "path": "/metadata/uid", "value": uid})];
    if current.is_some() {
        ops.extend(changed.map(|(key, value)| {
            json!({
                "op": "add",
                "path": format!("/metadata/annotations/{}", claims::json_pointer_token(key)),
                "value": value,
            })
        }));
    } else {
        ops.push(json!({
            "op": "test",
            "path": "/metadata/resourceVersion",
            "value": body.pointer("/metadata/resourceVersion").cloned().unwrap_or(Value::Null),
        }));
        ops.push(json!({
            "op": "add",
            "path": "/metadata/annotations",
            "value": Value::Object(desired.clone()),
        }));
    }
    serde_json::from_value(Value::Array(ops)).ok()
}

/// Mirror the controller-owned progress fields, withholding an empty census
/// so it cannot erase the creation-time declared process count.
///
/// `current_sub_phase` is the live CR's `status.subPhase`, if any. It is the
/// monotonicity floor for this write: the field is a forward-only sequence
/// (see `SystemState::rank`), so a controller that restarted — and therefore
/// reports `initializing` again — or a lagging snapshot must not walk the
/// CR's stage backwards. An unrecognized persisted value carries no rank and
/// is replaced by the observed state.
pub fn stage_controller_progress_metadata(
    progress: &Value,
    has_live_metrics: bool,
    current_sub_phase: Option<&str>,
    staged: &mut StagedStatus,
    now: &str,
) {
    use crate::operator::http::progress_models::{ControllerAggregateWorkerStatus, SystemState};
    // A mixed-version controller may omit `system_state` or send a value this
    // operator does not recognize. Neither is evidence about the sub-phase, so
    // an unrecognized state leaves the staged `subPhase` untouched rather than
    // resetting it to the default (`initializing`) and walking a later phase
    // backwards.
    let state = progress
        .get("system_state")
        .and_then(Value::as_str)
        .and_then(SystemState::from_wire);
    if let Some(mut state) = state {
        if has_live_metrics && state.rank() < SystemState::Profiling.rank() {
            state = SystemState::Profiling;
        }
        // A state this cycle already staged wins over the live snapshot: the
        // second call in a tick must not undo the first.
        let observed = staged
            .staged()
            .get("subPhase")
            .and_then(Value::as_str)
            .or(current_sub_phase)
            .and_then(SystemState::from_wire);
        if observed.is_none_or(|observed| state.rank() >= observed.rank()) {
            staged.set("subPhase", json!(state.as_str()));
        }
    }
    if progress
        .get("results_exported")
        .is_some_and(value_is_truthy)
    {
        // Latch true: an older snapshot must not re-arm the timeout gate.
        staged.set("resultsExported", json!(true));
    }
    if let Some(error) = progress
        .get("error")
        .and_then(Value::as_str)
        .map(python_strip)
        .filter(|error| !error.is_empty())
    {
        staged.set("controllerFailure", json!(error));
        if let Some(stage) = progress.get("failure_stage").and_then(Value::as_str) {
            // The producer can reject an unsafe/missing diagnostic code. The
            // validation verdict still holds; never leave ConfigValid=True.
            let code = progress
                .get("failure_code")
                .and_then(Value::as_str)
                .filter(|code| !code.is_empty())
                .unwrap_or("ValidationFailed");
            crate::operator::handlers::terminal_condition::apply_validation_failure(
                staged.builder_mut(),
                stage,
                code,
                error,
                now,
            );
        }
    }
    if let Some(raw) = progress.get("workers")
        && let Ok(workers) = serde_json::from_value::<ControllerAggregateWorkerStatus>(raw.clone())
        && workers.validate().is_ok()
        && workers.total_pods > 0
        && let Ok(workers) = serde_json::to_value(workers)
    {
        staged.builder_mut().set_worker_aggregate_status(&workers);
        set_workers_ready_condition(staged, workers.as_object(), 0, 0, now);
    }
}

// ---------------------------------------------------------------------------
// The tick pipeline
// ---------------------------------------------------------------------------

/// `_reconcile_and_handle_jobset`: fetch the JobSet and drive the per-phase
/// branches (missing / Kueue-suspended / terminal / running).
#[allow(clippy::too_many_arguments)]
pub async fn reconcile_and_handle_jobset(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &Value,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    job_id: &str,
    current_phase: Option<&Value>,
    key: &str,
    staged: &mut StagedStatus,
) -> Result<(), TickError> {
    let Some(jobset) = fetch_jobset_or_reconcile(
        ctx,
        &args.body,
        namespace,
        name,
        jobset_name,
        current_phase,
        key,
        staged,
    )
    .await?
    else {
        return Ok(());
    };
    let jobset_status = jobset.get("status").cloned().unwrap_or(Value::Null);
    let jobset_status = if jobset_status.is_object() {
        jobset_status
    } else {
        Value::Object(Map::new())
    };

    let now = now_string(ctx.clock());
    if handle_kueue_suspension(&jobset, current_phase, staged, &now) {
        return Ok(());
    }
    // Only a failed JobSet needs the controller pod's termination reason.
    let controller_pod = if jobset_reports_failed(&jobset_status) {
        get_controller_pod(ctx, namespace, jobset_name).await
    } else {
        None
    };
    if handle_jobset_terminal_condition(
        &args.events,
        &args.body,
        &jobset_status,
        job_id,
        key,
        staged,
        &now,
        controller_pod.as_ref(),
    )
    .await
    {
        return Ok(());
    }
    run_worker_and_progress_phase(
        ctx,
        args,
        status,
        &jobset,
        namespace,
        name,
        jobset_name,
        job_id,
        current_phase,
        key,
        staged,
    )
    .await
}

/// `_monitor_tick`: one monitor tick — orphan-claim recovery (deferred),
/// then the timeout, then the JobSet reconcile.
#[allow(clippy::too_many_arguments)]
pub async fn monitor_tick(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    status: &Value,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    job_id: &str,
    current_phase: Option<&Value>,
    key: &str,
    staged: &mut StagedStatus,
) -> Result<(), TickError> {
    // Tick step 1: re-drive `handle_completion`
    // when the claim annotation is present, the phase is non-terminal, and
    // the benchmark is verifiably done.
    if maybe_recover_orphan_claim(
        ctx,
        args,
        status,
        namespace,
        name,
        jobset_name,
        job_id,
        current_phase,
        key,
        staged,
    )
    .await?
    {
        return Ok(());
    }
    if check_job_timeout(
        ctx,
        &args.events,
        &args.body,
        status,
        args.spec(),
        staged,
        namespace,
        Some(jobset_name),
        job_id,
        key,
    )
    .await?
    {
        return Ok(());
    }
    reconcile_and_handle_jobset(
        ctx,
        args,
        status,
        namespace,
        name,
        jobset_name,
        job_id,
        current_phase,
        key,
        staged,
    )
    .await
}

/// `monitor_progress`: the full monitor tick.
///
/// Not registered with the engine — [`heartbeat_watchdog`] is the only
/// caller, so a stale heartbeat or a due `spec.timeoutSeconds` is the only
/// way in.
///
/// Error semantics: every failure path wipes the staged patch so the
/// engine's apply-on-error merge cannot 409 the timer into a permanent
/// stop. `observedGeneration` is stamped only when the tick did not write
/// `Failed`/`Cancelled` and no cancellation is in flight.
pub async fn monitor_progress(
    ctx: &HandlerContext,
    args: &HandlerArgs,
) -> Result<(), HandlerError> {
    let body: &Value = &args.body;
    let status = body.get("status").cloned().unwrap_or(Value::Null);
    let status = if status.is_object() {
        status
    } else {
        Value::Object(Map::new())
    };
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();

    // Stop monitoring terminal jobs; a CR with no jobSetName/jobId is
    // pre-resource-creation.
    if status_phase_terminal(&status) {
        return Ok(());
    }
    let jobset_name = status
        .get("jobSetName")
        .filter(|value| value_is_truthy(value));
    let job_id = status.get("jobId").filter(|value| value_is_truthy(value));
    let (Some(jobset_name), Some(job_id)) = (jobset_name, job_id) else {
        return Ok(());
    };
    let jobset_name = identity_string(jobset_name);
    let job_id = identity_string(job_id);

    let mut staged = StagedStatus::new(Some(&status));
    let uid = identity::body_uid(body);
    let key = CancellationRegistry::job_key(&namespace, &job_id, uid.as_deref());

    // Short-circuit if on_delete signaled cancellation for this job: without
    // it, a delete waits for the whole tick (including the completion fetch
    // backoff) before the per-object serialization lets the delete run.
    if ctx.cancellation().is_requested(&key) {
        debug!(
            namespace,
            name, "cancellation requested; skipping the monitor tick"
        );
        return Ok(());
    }

    let result: Result<(), TickError> = async {
        let resource_version = identity::current_aiperfjob_resource_version(
            ctx,
            &namespace,
            &identity::body_name(body, &name),
            uid.as_deref(),
        )
        .await
        .map_err(|error| match error {
            IdentityError::Stale(message) => TickError::Stale(message),
            IdentityError::Retry(error) => TickError::Classified(error),
        })?;
        identity::fence_status_patch(&mut args.patch.borrow_mut(), resource_version.as_deref());
        monitor_tick(
            ctx,
            args,
            &status,
            &namespace,
            &name,
            &jobset_name,
            &job_id,
            status.get("phase"),
            &key,
            &mut staged,
        )
        .await?;
        Ok(())
    }
    .await;

    match result {
        Ok(()) => {
            // The tick's API work can make the resource-version fence stale
            // even when no terminal status is written; a stale fence makes
            // the merge patch 409 and permanently stops the timer, so only
            // the explicit JSON-patch paths retain preconditions.
            identity::clear_patch_fence(&mut args.patch.borrow_mut());
            // observedGeneration is success-path-only: a tick that
            // terminalized the job must not signal spec acceptance, and a
            // mid-completion cancellation short-circuit is
            // indistinguishable from a non-terminal tick by phase alone —
            // re-check the sticky cancellation flag to exclude it.
            let staged_failed_or_cancelled = staged.phase().is_some_and(|phase| {
                phase == Phase::Failed.as_str() || phase == Phase::Cancelled.as_str()
            });
            if !staged_failed_or_cancelled
                && !ctx.cancellation().is_requested(&key)
                && let Some(generation) = body.pointer("/metadata/generation")
            {
                let parsed = generation
                    .as_i64()
                    .or_else(|| generation.as_f64().map(|value| value as i64))
                    .or_else(|| generation.as_str().and_then(|text| text.parse().ok()));
                let Some(generation) = parsed else {
                    clear_engine_patch(&args.patch);
                    return Err(HandlerError::unexpected(format!(
                        "AIPerfJob {namespace}/{name}: metadata.generation is not an integer"
                    )));
                };
                staged.set("observedGeneration", json!(generation));
            }
            // Flush the builder too: the recovery flows' `handle_completion`
            // merges its terminal status into the builder
            // (`merge_staged_overlay`), and only a finalize moves it into the
            // staged document. The pure builder's finalize is clone-based and
            // idempotent, so already-finalized paths are unaffected.
            staged.finalize(&now_string(ctx.clock()));
            let is_live_push = !staged
                .phase()
                .is_some_and(|phase| Phase::from_status_str(phase).is_terminal())
                && (staged.staged().contains_key("subPhase")
                    || staged.staged().contains_key("liveMetrics"));
            let staged = staged.into_staged();
            if is_live_push {
                // A live summary must never overwrite completion's final summary.
                // Bind the whole snapshot to the live UID/RV/phase, and replace
                // the worker census atomically instead of merging old pod keys.
                patch_event_status(
                    ctx,
                    body,
                    &namespace,
                    &name,
                    |current| {
                        let mut patch =
                            status_merge::rebase_event_status_patch(&status, &staged, current);
                        // The staged `subPhase` was floored against the timer's
                        // cached snapshot, which can lag `current`: recheck it
                        // against the live object the fence was read from, or a
                        // delayed watch delivery lets this patch regress the
                        // forward-only field.
                        status_merge::drop_regressed_sub_phase(&mut patch, current);
                        patch
                    },
                    Some(&key),
                    &[],
                    &[],
                    false,
                    false,
                    true,
                )
                .await?;
            } else {
                let mut patch = args.patch.borrow_mut();
                for (key, value) in staged {
                    patch.set_status(&key, value);
                }
            }
            Ok(())
        }
        Err(TickError::Stale(message)) => {
            info!(%message, "skipping a stale monitor callback");
            clear_engine_patch(&args.patch);
            Ok(())
        }
        Err(TickError::Classified(error)) => {
            clear_engine_patch(&args.patch);
            Err(error)
        }
        Err(TickError::Transient(message)) => {
            warn!(namespace, name, %message, "transient error monitoring");
            clear_engine_patch(&args.patch);
            Err(HandlerError::temporary(
                message,
                Duration::from_secs_f64(ctx.config().reconcile.persistence_retry_delay_seconds),
            ))
        }
        Err(TickError::Unexpected(message)) => {
            warn!(namespace, name, %message, "unexpected error monitoring");
            clear_engine_patch(&args.patch);
            Err(HandlerError::unexpected(message))
        }
    }
}

/// `metadata.name`/`jobId` read the way Python's `f"{value}"` interpolates
/// them: strings pass through, anything else stringifies.
fn identity_string(value: &Value) -> String {
    value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_owned)
}

// ---------------------------------------------------------------------------
// The heartbeat watchdog
// ---------------------------------------------------------------------------

/// The only timer path into the broad recovery engine.
///
/// A fresh controller heartbeat keeps the tick a cached-body-only operation;
/// an expired one — or a due `spec.timeoutSeconds` — hands the CR to
/// [`monitor_progress`]. An orphaned completion claim opens the gate as
/// well: `try_claim_completion` stamps the annotation *before*
/// `handle_completion` runs, so an operator crash in that window strands
/// the CR non-terminal with every completion path short-circuiting on the
/// claim. Controller liveness says nothing about the operator's crash:
/// wherever a heartbeat producer exists, a live controller would keep the
/// heartbeat fresh for the whole stall, and natively the gate opens only
/// because the producer is retired (see the module docs) — the recovery
/// must not depend on that accident, so the claim opens the gate directly.
pub async fn heartbeat_watchdog(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let body: &Value = &args.body;
    let status = body.get("status").cloned().unwrap_or(Value::Null);
    let status = if status.is_object() {
        status
    } else {
        Value::Object(Map::new())
    };
    if status_phase_terminal(&status) {
        return Ok(None);
    }
    let now = clock_now(ctx.clock());
    if controller_heartbeat_is_fresh(
        body,
        &status,
        now,
        ctx.config().controller_heartbeat.expiry_seconds,
    ) && !explicit_timeout_is_due(&status, args.spec(), ctx.config(), now)
        && !completion_claim_is_orphaned(body, &status, args.namespace().unwrap_or(""), args.name())
    {
        return Ok(None);
    }
    monitor_progress(ctx, &args).await?;
    Ok(None)
}

/// Whether the CR carries a completion claim this process never resolved —
/// the orphaned-claim signature after an operator restart (the claim
/// registry is process-local and starts empty).
///
/// The check is body- and registry-only, so a healthy unclaimed CR keeps
/// its cached-body-only tick. A claim this process resolved (won or lost
/// the race) sits in the shutdown-sent registry: the bypass must not
/// re-drive an in-flight completion, which would double-fetch results.
fn completion_claim_is_orphaned(body: &Value, status: &Value, namespace: &str, name: &str) -> bool {
    if !claims::is_completion_claimed(body) {
        return false;
    }
    let job_id = status.get("jobId").and_then(Value::as_str).unwrap_or(name);
    let uid = identity::body_uid(body);
    !completion::shutdown_sent_contains(&CancellationRegistry::job_key(
        namespace,
        job_id,
        uid.as_deref(),
    ))
}

// ---------------------------------------------------------------------------
// The watch-driven status writer
// ---------------------------------------------------------------------------

/// The live-parent fence for one watch-driven status patch.
///
/// Returns the live body, its resourceVersion, and its raw phase string when
/// every precondition holds; `None` when the event must be dropped (stale,
/// terminal, cancelled, claimed by an unrelated startup-failure cleanup, or
/// failing a caller test). A missing resourceVersion is the one retriable
/// case: the read itself succeeded, so the identity is fine, but there is
/// nothing to fence the patch with.
#[allow(clippy::too_many_arguments)]
async fn live_event_status_fence(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    expected_uid: &str,
    key: Option<&str>,
    status_tests: &[(String, Value)],
    annotation_tests: &[(String, Value)],
    allow_completed: bool,
    allow_failed: bool,
    honor_spec_cancel: bool,
) -> Result<Option<(Value, String, String)>, HandlerError> {
    let live_body =
        match identity::current_aiperfjob_body(ctx, namespace, name, Some(expected_uid)).await {
            Ok(Some(body)) => body,
            Ok(None) => return Ok(None),
            Err(IdentityError::Stale(message)) => {
                info!(%message, "skipping a stale event status patch");
                return Ok(None);
            }
            Err(IdentityError::Retry(error)) => return Err(error),
        };
    let live_metadata = live_body.get("metadata").cloned().unwrap_or(Value::Null);
    let live_status = live_body.get("status").cloned().unwrap_or(Value::Null);
    let live_status = if live_status.is_object() {
        live_status
    } else {
        Value::Object(Map::new())
    };
    let live_phase = live_status.get("phase").cloned();
    let phase_is = |phase: Phase| match &live_phase {
        None => phase == Phase::Pending,
        Some(value) => value
            .as_str()
            .is_some_and(|raw| raw.eq_ignore_ascii_case(phase.as_str())),
    };
    if (phase_is(Phase::Failed) && !allow_failed)
        || phase_is(Phase::Cancelled)
        || (phase_is(Phase::Completed) && !allow_completed)
    {
        return Ok(None);
    }
    // Python: `(live_body.get("spec") or {}).get("cancel") is True` — JSON
    // `true` only, not any truthy value. A caller recording an outcome that
    // predates a late cancel on an already-terminal run may opt out.
    if honor_spec_cancel
        && live_body
            .get("spec")
            .and_then(|spec| spec.get("cancel"))
            .and_then(Value::as_bool)
            == Some(true)
    {
        return Ok(None);
    }
    if let Some(key) = key
        && ctx.cancellation().is_requested(key)
    {
        return Ok(None);
    }
    let empty_annotations = Map::new();
    let live_annotations = live_metadata
        .get("annotations")
        .and_then(Value::as_object)
        .unwrap_or(&empty_annotations);
    let failure_claim = live_annotations
        .get(annotations::STARTUP_FAILURE_CLAIMED)
        .filter(|value| !value.is_null());
    let required_failure_claim = annotation_tests
        .iter()
        .find(|(field, _)| field == annotations::STARTUP_FAILURE_CLAIMED)
        .map(|(_, value)| value);
    if let Some(claim) = failure_claim
        && Some(claim) != required_failure_claim
    {
        return Ok(None);
    }
    for (field, value) in status_tests {
        if live_status.get(field).cloned().unwrap_or(Value::Null) != *value {
            return Ok(None);
        }
    }
    for (field, value) in annotation_tests {
        if live_annotations.get(field).cloned().unwrap_or(Value::Null) != *value {
            return Ok(None);
        }
    }
    let resource_version = live_metadata.get("resourceVersion").and_then(Value::as_str);
    let Some(resource_version) = resource_version else {
        return Err(HandlerError::temporary(
            format!(
                "AIPerfJob {namespace}/{name}: event identity read returned no \
                 metadata.resourceVersion; retrying"
            ),
            Duration::from_secs_f64(ctx.config().reconcile.event_retry_delay_seconds),
        ));
    };
    // `str(live_phase)`: the raw string when present, `"Pending"` when absent.
    let live_phase = match &live_phase {
        Some(Value::String(raw)) => raw.clone(),
        Some(other) => other.to_string(),
        None => Phase::Pending.as_str().to_owned(),
    };
    Ok(Some((live_body, resource_version.to_owned(), live_phase)))
}

/// `_patch_event_status`: apply watched-resource status fields to the exact
/// live AIPerfJob.
///
/// The commit is a JSON patch on the `status` subresource with `test` ops on
/// `/metadata/uid`, `/metadata/resourceVersion` and `/status/phase`, then the
/// caller's status/annotation tests, then one `add` op per staged key in
/// staged (insertion) order. A staged `null` is a delete, so it emits a
/// `remove` for a key the fenced live object carries instead of an `add` that
/// would write an explicit null. 404 → `false` (the CR is gone; drop the
/// event); 409/422 → retry with the conflict delay; any other rejection or a
/// transport failure → retry with the event delay.
#[allow(clippy::too_many_arguments)]
pub async fn patch_event_status(
    ctx: &HandlerContext,
    body: &Value,
    namespace: &str,
    name: &str,
    status_patch_builder: impl FnOnce(&Value) -> Map<String, Value>,
    key: Option<&str>,
    status_tests: &[(String, Value)],
    annotation_tests: &[(String, Value)],
    allow_completed: bool,
    allow_failed: bool,
    honor_spec_cancel: bool,
) -> Result<bool, HandlerError> {
    let Some(expected_uid) = identity::body_uid(body) else {
        warn!(
            namespace,
            name, "skipping an unfenced event status patch for AIPerfJob"
        );
        return Ok(false);
    };
    let parent_name = identity::body_name(body, name);
    let Some((live_body, resource_version, live_phase)) = live_event_status_fence(
        ctx,
        namespace,
        &parent_name,
        &expected_uid,
        key,
        status_tests,
        annotation_tests,
        allow_completed,
        allow_failed,
        honor_spec_cancel,
    )
    .await?
    else {
        return Ok(false);
    };
    let status_patch = status_patch_builder(&live_body);
    if status_patch.is_empty() {
        return Ok(false);
    }

    let mut operations = vec![
        json!({"op": "test", "path": "/metadata/uid", "value": expected_uid}),
        json!({"op": "test", "path": "/metadata/resourceVersion", "value": resource_version}),
        json!({"op": "test", "path": "/status/phase", "value": live_phase}),
    ];
    for (field, value) in status_tests {
        operations.push(json!({
            "op": "test",
            "path": format!("/status/{}", claims::json_pointer_token(field)),
            "value": value,
        }));
    }
    for (field, value) in annotation_tests {
        operations.push(json!({
            "op": "test",
            "path": format!("/metadata/annotations/{}", claims::json_pointer_token(field)),
            "value": value,
        }));
    }
    let live_status = live_body.get("status");
    for (key, mut value) in status_patch {
        // Merge-patch null deletes an unknown process count. Here `workers`
        // is replaced atomically, so absence must be represented by omission,
        // not an integer field containing JSON null.
        if key == "workers"
            && let Some(workers) = value.as_object_mut()
        {
            for count in ["ready", "total"] {
                if workers.get(count).is_some_and(Value::is_null) {
                    workers.remove(count);
                }
            }
        }
        let path = format!("/status/{}", claims::json_pointer_token(&key));
        if value.is_null() {
            // A staged null means "delete this key": the merge-patch path
            // deletes a null, but this path commits a JSON patch, where `add`
            // would write an explicit null instead. Remove the key when the
            // fenced live object carries it; an absent key keeps the
            // explicit-null add, which readers treat as absent.
            let present = live_status
                .and_then(|status| status.get(&key))
                .is_some_and(|current| !current.is_null());
            if present {
                operations.push(json!({"op": "remove", "path": path}));
            } else {
                operations.push(json!({"op": "add", "path": path, "value": Value::Null}));
            }
            continue;
        }
        operations.push(json!({
            "op": "add",
            "path": path,
            "value": value,
        }));
    }
    let ops: json_patch::Patch = serde_json::from_value(Value::Array(operations))
        .map_err(|error| HandlerError::unexpected(format!("json patch: {error}")))?;
    match aiperfjobs_api(ctx, namespace)
        .patch_status(
            &parent_name,
            &PatchParams::default(),
            &KubePatch::<Value>::Json(ops),
        )
        .await
    {
        Ok(_) => Ok(true),
        Err(kube::Error::Api(response)) if response.code == 404 => Ok(false),
        Err(kube::Error::Api(response)) if response.code == 409 || response.code == 422 => {
            Err(HandlerError::temporary(
                format!(
                    "AIPerfJob {namespace}/{name}: event status changed while committing \
                     ({}: {}); rebasing",
                    response.code, response.reason
                ),
                Duration::from_secs_f64(ctx.config().reconcile.conflict_retry_delay_seconds),
            ))
        }
        Err(kube::Error::Api(response)) => Err(HandlerError::temporary(
            format!(
                "AIPerfJob {namespace}/{name}: event status patch failed ({}): {}",
                response.code, response.reason
            ),
            Duration::from_secs_f64(ctx.config().reconcile.event_retry_delay_seconds),
        )),
        Err(error) => Err(HandlerError::temporary(
            format!(
                "AIPerfJob {namespace}/{name}: event status patch failed: {}",
                aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
            ),
            Duration::from_secs_f64(ctx.config().reconcile.event_retry_delay_seconds),
        )),
    }
}

// ---------------------------------------------------------------------------
// The controller-pushed field watchers
// ---------------------------------------------------------------------------

/// The `status.subPhase` field watch: project a controller lifecycle event through the
/// live parent fence and commit the monotonic promotion.
pub async fn handle_controller_subphase_event(
    ctx: &HandlerContext,
    args: HandlerArgs,
) -> HandlerOutcome {
    let body: &Value = &args.body;
    let Some(expected_uid) = identity::body_uid(body) else {
        return Ok(None);
    };
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let stale_status = body.get("status").cloned().unwrap_or(Value::Null);
    let stale_status = if stale_status.is_object() {
        stale_status
    } else {
        Value::Object(Map::new())
    };
    let job_id = stale_status.get("jobId").and_then(Value::as_str);
    let key =
        job_id.map(|job_id| CancellationRegistry::job_key(&namespace, job_id, Some(&expected_uid)));
    let Some((live_body, _, _)) = live_event_status_fence(
        ctx,
        &namespace,
        &identity::body_name(body, &name),
        &expected_uid,
        key.as_deref(),
        &[],
        &[],
        false,
        false,
        true,
    )
    .await?
    else {
        return Ok(None);
    };
    let live_status = live_body.get("status").cloned().unwrap_or(Value::Null);
    let live_status = if live_status.is_object() {
        live_status
    } else {
        Value::Object(Map::new())
    };
    let new = (*args.new).as_ref().and_then(Value::as_str);
    let Some(target) = controller_subphase_target(&live_status, new) else {
        return Ok(None);
    };

    let mut staged = StagedStatus::new(Some(&live_status));
    staged.builder_mut().set_phase(target);
    let now = now_string(ctx.clock());
    staged.finalize(&now);
    let staged_status = staged.staged().clone();
    patch_event_status(
        ctx,
        body,
        &namespace,
        &name,
        move |current| {
            status_merge::rebase_event_status_patch(&live_status, &staged_status, current)
        },
        key.as_deref(),
        &[],
        &[],
        false,
        false,
        true,
    )
    .await?;
    Ok(None)
}

/// The `status.controllerFailure` field watch: commit a controller-reported fatal failure through
/// the live status fence. `allow_completed`: the failure may flip a
/// Completed CR back to Failed.
pub async fn handle_controller_failure_event(
    ctx: &HandlerContext,
    args: HandlerArgs,
) -> HandlerOutcome {
    let body: &Value = &args.body;
    // Resume has no `new`: the CR's retained evidence is the authority after
    // an operator restart, including a crash after phase commit before cleanup.
    let failure = (*args.new).as_ref().and_then(Value::as_str).or_else(|| {
        body.pointer("/status/controllerFailure")
            .and_then(Value::as_str)
    });
    let Some(failure) = failure
        .map(python_strip)
        .filter(|failure| !failure.is_empty())
    else {
        return Ok(None);
    };
    let Some(expected_uid) = identity::body_uid(body) else {
        return Ok(None);
    };
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let stale_status = body.get("status").cloned().unwrap_or(Value::Null);
    let stale_status = if stale_status.is_object() {
        stale_status
    } else {
        Value::Object(Map::new())
    };
    let job_id = stale_status.get("jobId").and_then(Value::as_str);
    let key =
        job_id.map(|job_id| CancellationRegistry::job_key(&namespace, job_id, Some(&expected_uid)));
    let error = format!("Controller reported fatal failure: {failure}");
    let now = now_string(ctx.clock());

    let error_for_builder = error.clone();
    let committed = patch_event_status(
        ctx,
        body,
        &namespace,
        &name,
        move |current| {
            let current_status = current.get("status").cloned().unwrap_or(Value::Null);
            let current_status = if current_status.is_object() {
                current_status
            } else {
                Value::Object(Map::new())
            };
            let mut staged = StagedStatus::new(Some(&current_status));
            staged
                .builder_mut()
                .set_phase(Phase::Failed)
                .set_error(Some(&error_for_builder))
                .set_completion_time(
                    current_status
                        .get("completionTime")
                        .and_then(Value::as_str)
                        .unwrap_or(&now),
                );
            if !staged
                .builder_mut()
                .conditions()
                .is_true(ConditionType::ResultsAvailable)
            {
                staged.builder_mut().conditions_mut().set_false(
                    ConditionType::ResultsAvailable,
                    "ResultsUnharvested",
                    "Controller outcome: failed; complete results were not harvested",
                    &now,
                );
            }
            staged.builder_mut().conditions_mut().set_condition(
                ConditionType::WorkersStopped,
                ConditionStatus::Unknown,
                "ShutdownPending",
                "Controller failed; shutdown has not been delivered and worker exit is unconfirmed",
                &now,
            );
            staged.finalize(&now);
            status_merge::rebase_event_status_patch(&current_status, staged.staged(), current)
        },
        key.as_deref(),
        &[],
        &[],
        true,
        false,
        true,
    )
    .await?;
    if committed {
        let event_job_id = job_id.filter(|id| !id.is_empty()).unwrap_or(&name);
        emit_failed(&args.events, body, event_job_id, &error);
    }
    harvest_failed_controller(ctx, &args, failure).await
}

/// Recover retained exports without releasing the caller's harvest guard.
async fn recover_controller_result_from_disk(
    ctx: &HandlerContext,
    body: &Value,
    namespace: &str,
    job_id: &str,
    result: ControllerFetchResult,
    key_names: &KeyExportNames,
) -> Result<ControllerFetchResult, TickError> {
    if !body
        .pointer("/metadata/creationTimestamp")
        .is_some_and(value_is_truthy)
    {
        return Ok(result);
    }
    let base = ctx.results_dir().to_owned();
    let namespace = namespace.to_owned();
    let job_id = job_id.to_owned();
    let epoch = aiperf_results::results_layout::epoch_key_from_body(body)
        .map_err(|error| TickError::Unexpected(error.to_string()))?;
    let key_names = key_names.clone();
    tokio::task::spawn_blocking(move || {
        completion::recover_result_from_disk(&base, &namespace, &job_id, &epoch, result, &key_names)
    })
    .await
    .map_err(|error| TickError::Unexpected(format!("recover-from-disk task failed: {error}")))
}

/// Keep condition messages aligned with the live terminal verdict.
fn preserve_live_terminal_conditions(patch: &mut Map<String, Value>, current: &Value) {
    if let Some(conditions) = patch.get_mut("conditions").and_then(Value::as_array_mut) {
        for condition in conditions {
            let kind = condition.get("type").and_then(Value::as_str);
            if matches!(kind, Some("Failed" | "Complete"))
                && let Some(live) = current
                    .pointer("/status/conditions")
                    .and_then(Value::as_array)
                    .and_then(|live| {
                        live.iter()
                            .find(|live| live.get("type").and_then(Value::as_str) == kind)
                    })
            {
                *condition = live.clone();
            }
        }
    }
}

/// Fenced commit attempts per call, including the first. After the last one
/// the handler returns `Temporary` and the engine re-runs the harvest.
const FAILED_HARVEST_COMMIT_ATTEMPTS: u32 = 5;

/// Commit harvest observations against live terminal authority, never through
/// the engine's replayable overlay. Conditions are rebased per type and the
/// current failure cause/time survive both shutdown grace and API conflicts.
async fn commit_failed_harvest_status(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    base: &Value,
    staged: &serde_json::Map<String, Value>,
    key: &str,
    failure: &str,
    honor_spec_cancel: bool,
) -> Result<bool, HandlerError> {
    let namespace = args.namespace().unwrap_or("");
    let mut tests = vec![("phase".to_owned(), json!(Phase::Failed.as_str()))];
    if let Some(value) = base.pointer("/status/controllerFailure") {
        tests.push(("controllerFailure".to_owned(), value.clone()));
    }
    // Only retained-file cancellation can upgrade the terminal verdict.
    let cancelled = staged
        .get("phase")
        .and_then(Value::as_str)
        .is_some_and(|phase| phase.eq_ignore_ascii_case(Phase::Cancelled.as_str()));
    let mut attempts = 0;
    loop {
        attempts += 1;
        let result = patch_event_status(
            ctx,
            base,
            namespace,
            args.name(),
            |current| {
                let mut patch = status_merge::rebase_event_status_patch(
                    base.get("status").unwrap_or(&Value::Null),
                    staged,
                    current,
                );
                if !cancelled {
                    patch.remove("phase");
                    if patch.contains_key("error") {
                        let error = current
                            .pointer("/status/error")
                            .and_then(Value::as_str)
                            .filter(|error| !error.is_empty())
                            .unwrap_or(failure);
                        patch.insert("error".to_owned(), json!(error));
                    }
                    // These condition messages derive from terminal error and
                    // phase, so they belong to the same live authority too.
                    preserve_live_terminal_conditions(&mut patch, current);
                }
                if patch.contains_key("completionTime")
                    && let Some(completed_at) = current.pointer("/status/completionTime")
                {
                    patch.insert("completionTime".to_owned(), completed_at.clone());
                }
                patch
            },
            Some(key),
            &tests,
            &[],
            false,
            true,
            honor_spec_cancel,
        )
        .await;
        match result {
            Err(HandlerError::Temporary { delay, .. })
                if attempts < FAILED_HARVEST_COMMIT_ATTEMPTS =>
            {
                // Each retry re-reads the live object before patching again.
                // After the last attempt the Temporary error goes to the
                // engine, which re-runs the whole harvest handler.
                ctx.clock()
                    .sleep(delay.unwrap_or_else(|| {
                        Duration::from_secs_f64(ctx.config().reconcile.conflict_retry_delay_seconds)
                    }))
                    .await;
            }
            Ok(false) => {
                debug!(
                    namespace,
                    name = args.name(),
                    "failed harvest status fence declined commit"
                );
                return Ok(false);
            }
            other => return other,
        }
    }
}

/// Harvest after committing Failed; resume can retry without a live terminal event.
#[allow(clippy::too_many_lines)]
async fn harvest_failed_controller(
    ctx: &HandlerContext,
    args: &HandlerArgs,
    failure: &str,
) -> HandlerOutcome {
    let Some(expected_uid) = identity::body_uid(&args.body) else {
        return Ok(None);
    };
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let job_id = args.body.pointer("/status/jobId").and_then(Value::as_str);
    let key =
        job_id.map(|job_id| CancellationRegistry::job_key(&namespace, job_id, Some(&expected_uid)));
    // The terminal verdict is already durable. Harvest and acknowledge only
    // afterwards, so a slow/unavailable sidecar cannot leave the CR Running.
    // Resume re-enters this branch after a crash between commit and harvest.
    let live =
        match identity::current_aiperfjob_body(ctx, &namespace, &name, Some(&expected_uid)).await {
            Ok(Some(live)) => live,
            Ok(None) | Err(IdentityError::Stale(_)) => return Ok(None),
            Err(IdentityError::Retry(error)) => return Err(error),
        };
    if live.pointer("/status/phase").and_then(Value::as_str) != Some(Phase::Failed.as_str())
        // New progress writes are normalized; normalize old persisted CRs too
        // so a restart can harvest failures stored by an earlier operator.
        || live
            .pointer("/status/controllerFailure")
            .and_then(Value::as_str)
            .map(python_strip)
            != Some(failure)
        || live.pointer("/spec/cancel").and_then(Value::as_bool) == Some(true)
        || key
            .as_deref()
            .is_some_and(|key| ctx.cancellation().is_requested(key))
    {
        return Ok(None);
    }
    // Another lifecycle path can win Failed before this field watch. A
    // durable claim plus a final negative result is also a completed harvest;
    // pending/busy ResultsUnharvested is deliberately not a completion marker.
    let needs_harvest = !live
        .pointer("/status/conditions")
        .and_then(Value::as_array)
        .is_some_and(|conditions| {
            conditions.iter().any(|condition| {
                condition["type"] == "ResultsAvailable"
                    && (condition["status"] == "True"
                        || (claims::is_completion_claimed(&live)
                            && condition["status"] == "False"
                            && matches!(
                                condition["reason"].as_str(),
                                Some(
                                    "ResultsUnrecoverable"
                                        | "ResultsFetchFailed"
                                        | "ControllerTerminated"
                                )
                            )))
            })
        });
    if !needs_harvest {
        // A completed harvest needs no new shutdown request or grace on resume.
        return Ok(None);
    }
    let Some(jobset_name) = live.pointer("/status/jobSetName").and_then(Value::as_str) else {
        return Ok(None);
    };
    let Some(key) = key.as_deref() else {
        return Ok(None);
    };
    let mut harvested = StagedStatus::new(live.get("status"));
    let (reason, message) =
        request_failed_controller_shutdown(ctx, jobset_name, &namespace, key).await;
    harvested.builder_mut().conditions_mut().set_condition(
        ConditionType::WorkersStopped,
        ConditionStatus::Unknown,
        reason,
        message,
        &now_string(ctx.clock()),
    );
    harvested.finalize(&now_string(ctx.clock()));
    if !commit_failed_harvest_status(ctx, args, &live, harvested.staged(), key, failure, true)
        .await?
    {
        return Ok(None);
    }
    if fetch_clients().is_none() {
        return Ok(None);
    }
    // Timers and Pod workers are independent of the CR's event worker. Claim
    // recovery may resume only when no same-process callback is still writing.
    let Some(harvest_guard) = completion::try_acquire_harvest(key) else {
        if args.retry >= 5 {
            harvested.builder_mut().conditions_mut().set_false(
                ConditionType::ResultsAvailable,
                "ResultsUnharvested",
                "Failed-run harvest remained busy after five retries; artifacts were not modified",
                &now_string(ctx.clock()),
            );
            harvested.finalize(&now_string(ctx.clock()));
            if !commit_failed_harvest_status(
                ctx,
                args,
                &live,
                harvested.staged(),
                key,
                failure,
                true,
            )
            .await?
            {
                return Ok(None);
            }
            return Err(HandlerError::permanent(
                "Failed-run harvest remained busy after five retries; results remain unharvested",
            ));
        }
        return Err(HandlerError::temporary(
            "Failed-run harvest is active; retrying without overlapping artifact writes",
            Duration::from_secs(5),
        ));
    };
    // The shutdown observation above changed resourceVersion. Claim against
    // a new fenced snapshot, never the pre-write body: an atomic claim using
    // that old version would conflict with our own status patch and skip fetch.
    let mut tests = vec![("phase".to_owned(), json!(Phase::Failed.as_str()))];
    if let Some(value) = live.pointer("/status/controllerFailure") {
        tests.push(("controllerFailure".to_owned(), value.clone()));
    }
    let Some((live, _, _)) = live_event_status_fence(
        ctx,
        &namespace,
        &name,
        &expected_uid,
        Some(key),
        &tests,
        &[],
        false,
        true,
        true,
    )
    .await?
    else {
        return Ok(None);
    };
    let mut harvested = StagedStatus::new(live.get("status"));
    // A durable claim can outlive its process. The local guard above excludes
    // a still-live owner while a single-replica operator resumes that claim.
    if !claims::is_completion_claimed(&live)
        && !completion::try_claim_completion(ctx, &namespace, &name, &live).await?
    {
        // A benign status writer can still advance resourceVersion between
        // the fresh read and claim. Only a live winner is a reason to stop;
        // an unclaimed failure must requeue rather than lose its harvest.
        let Some((current, _, _)) = live_event_status_fence(
            ctx,
            &namespace,
            &name,
            &expected_uid,
            Some(key),
            &tests,
            &[],
            false,
            true,
            true,
        )
        .await?
        else {
            return Ok(None);
        };
        if !claims::is_completion_claimed(&current) {
            return Err(HandlerError::temporary(
                "Failed-run completion claim was not acquired; retrying unharvested artifacts",
                Duration::from_secs_f64(ctx.config().reconcile.conflict_retry_delay_seconds),
            ));
        }
        return Ok(None);
    }
    // The phase may have been won by a JobSet/Pod observer carrying a richer
    // termination cause. Harvest must not replace that outcome with fetch prose.
    let terminal_error = live
        .pointer("/status/error")
        .and_then(Value::as_str)
        .filter(|error| !error.is_empty())
        .unwrap_or(failure);
    let mut harvest_args = args.clone();
    harvest_args.body = Rc::new(live.clone());
    let key_names =
        crate::operator::handlers::create::completion_key_export_names(ctx, &namespace, &live)
            .await?;
    let host = crate::operator::objects::names::controller_dns_name(jobset_name, &namespace)
        .map_err(HandlerError::unexpected)?;
    let mut result = fetch_results_with_retry(
        ctx,
        &host,
        &namespace,
        job_id.unwrap_or(&name),
        Some(&live),
        None,
        &key_names,
    )
    .await?;
    // A re-run after an exhausted final commit (or a declined fence) finds
    // the controller already shut down, so the download is empty even though
    // an earlier attempt stored complete exports. Promote those before
    // falling back to salvage, as the Pod-termination path does.
    if result.downloaded.is_empty() {
        result = recover_controller_result_from_disk(
            ctx,
            &live,
            &namespace,
            job_id.unwrap_or(&name),
            result,
            &key_names,
        )
        .await
        .map_err(TickError::into_handler_error)?;
    }
    if result.downloaded.is_empty() {
        salvage_terminated_controller_results(
            ctx,
            &harvest_args,
            result,
            live.get("status").unwrap_or(&Value::Null),
            &namespace,
            job_id.unwrap_or(&name),
            terminal_error,
            &key_names,
            &mut harvested,
        )
        .await
        .map_err(|error| match error {
            TickError::Classified(error) => error,
            other => HandlerError::unexpected(format!("failed-run harvest: {other:?}")),
        })?;
    } else {
        // Transfer exclusion synchronously into completion's own entry guard.
        // There is no await between release and that guard's acquisition.
        drop(harvest_guard);
        completion::handle_completion_with_result(
            ctx,
            &harvest_args,
            &namespace,
            jobset_name,
            job_id.unwrap_or(&name),
            harvested.builder_mut(),
            result,
            Some(&expected_uid),
            Some(terminal_error),
        )
        .await?;
    }
    if !ctx.cancellation().is_requested(key) {
        // The final fenced commit retains the live terminal error and time.
        // Completion merges a snapshot that predates the handshake; retain
        // the newer delivery observation without claiming worker termination.
        harvested.builder_mut().conditions_mut().set_condition(
            ConditionType::WorkersStopped,
            ConditionStatus::Unknown,
            reason,
            message,
            &now_string(ctx.clock()),
        );
        harvested.finalize(&now_string(ctx.clock()));
        // `spec.cancel` set after this run went terminal is a no-op for the
        // run (on_cancel skips terminal phases) and the resume path exits on
        // it, so honouring it here would drop harvested results with nothing
        // left to record them. The phase/controllerFailure fence still holds.
        let recorded =
            commit_failed_harvest_status(ctx, args, &live, harvested.staged(), key, failure, false)
                .await?;
        if !recorded {
            let message = "Failed-run harvest results were not recorded: the live run no \
                           longer matched the harvested Failed status at the final commit";
            warn!(namespace = %namespace, name = %name, "{message}");
            args.events.post(
                &args.body,
                EventType::Warning,
                "ResultsNotRecorded",
                message,
            );
        }
        close_progress_client(key).await;
    }
    Ok(None)
}

/// Bound delivery and grace with the injected clock. The controller endpoint
/// acknowledges delivery only: it exposes no per-worker exit acknowledgement.
/// Never infer stopped workers from HTTP success, silence, or elapsed grace.
async fn request_failed_controller_shutdown(
    ctx: &HandlerContext,
    jobset_name: &str,
    namespace: &str,
    key: &str,
) -> (&'static str, &'static str) {
    const REQUEST_BOUND: Duration = Duration::from_secs(5);
    const EXIT_GRACE: Duration = Duration::from_secs(5);
    let Some(clients) = fetch_clients() else {
        return (
            "ShutdownUnacknowledged",
            "Shutdown request to controller unavailable; worker exit unconfirmed",
        );
    };
    let Ok(host) = crate::operator::objects::names::controller_dns_name(jobset_name, namespace)
    else {
        return (
            "ShutdownUnacknowledged",
            "Controller address unavailable for shutdown request; worker exit unconfirmed",
        );
    };
    let delivered = tokio::select! {
        result = async {
            let client = clients.acquire(key).await;
            let result = client.send_shutdown(&host).await;
            clients.release(key).await;
            result.unwrap_or(false)
        } => result,
        () = ctx.clock().sleep(REQUEST_BOUND) => {
            // Close any client whose acquisition/send was interrupted, rather
            // than retaining a lease from the cancelled delivery future.
            clients.close(key).await;
            false
        },
    };
    if !delivered {
        return (
            "ShutdownUnacknowledged",
            "Shutdown request to controller was not acknowledged within the delivery bound; worker exit unconfirmed",
        );
    }
    ctx.clock().sleep(EXIT_GRACE).await;
    (
        "ShutdownDeliveredExitUnconfirmed",
        "Shutdown delivered to controller; worker exit unconfirmed after bounded grace (no per-worker acknowledgement API)",
    )
}

// ---------------------------------------------------------------------------
// The JobSet-driven entry points
//
// `jobset_terminal.rs` resolves the exact owning AIPerfJob and
// calls these with the parent body and the watched JobSet body.
// ---------------------------------------------------------------------------

/// `handle_jobset_progress_event`: project one exact JobSet readiness update
/// onto its AIPerfJob status.
pub async fn handle_jobset_progress_event(
    ctx: &HandlerContext,
    events: &EventSink,
    body: &Value,
    jobset_body: &Value,
    namespace: &str,
    name: &str,
) -> Result<(), HandlerError> {
    let status = body.get("status").cloned().unwrap_or(Value::Null);
    let status = if status.is_object() {
        status
    } else {
        Value::Object(Map::new())
    };
    if as_phase(&status).is_terminal() {
        return Ok(());
    }
    let jobset_name = status.get("jobSetName").and_then(Value::as_str);
    let job_id = status.get("jobId").and_then(Value::as_str);
    let expected_uid = identity::body_uid(body);
    let (Some(jobset_name), Some(job_id), Some(expected_uid)) = (jobset_name, job_id, expected_uid)
    else {
        return Ok(());
    };
    if jobset_body
        .get("metadata")
        .and_then(|metadata| metadata.get("name"))
        .and_then(Value::as_str)
        != Some(jobset_name)
    {
        return Ok(());
    }
    match identity::aiperfjob_jobset_uid(
        ctx,
        jobset_body,
        jobset_name,
        &identity::body_name(body, name),
        &expected_uid,
    ) {
        Ok(_) => {}
        Err(IdentityError::Stale(message)) => {
            info!(%message, "skipping a stale JobSet progress event");
            return Ok(());
        }
        Err(IdentityError::Retry(error)) => return Err(error),
    }

    let key = CancellationRegistry::job_key(namespace, job_id, Some(&expected_uid));
    if ctx.cancellation().is_requested(&key) {
        return Ok(());
    }
    let _ = events;
    let mut staged = StagedStatus::new(Some(&status));
    let now = now_string(ctx.clock());
    let (workers_ready, workers_succeeded, _) = update_worker_counts(
        &status,
        jobset_body,
        body.get("spec").unwrap_or(&Value::Null),
        &mut staged,
        &now,
    );
    set_initializing_when_workers_start(
        status.get("phase"),
        workers_ready,
        workers_succeeded,
        &mut staged,
    );
    staged.finalize(&now);
    let staged_status = staged.staged().clone();
    patch_event_status(
        ctx,
        body,
        namespace,
        name,
        move |current| status_merge::rebase_event_status_patch(&status, &staged_status, current),
        Some(&key),
        &[],
        &[],
        false,
        false,
        true,
    )
    .await?;
    Ok(())
}

/// `handle_jobset_failure_event`: handle one exact AIPerfJob-owned JobSet
/// `Failed` watch transition.
pub async fn handle_jobset_failure_event(
    ctx: &HandlerContext,
    events: &EventSink,
    body: &Value,
    jobset_body: &Value,
    namespace: &str,
    name: &str,
) -> Result<(), HandlerError> {
    let status = body.get("status").cloned().unwrap_or(Value::Null);
    let status = if status.is_object() {
        status
    } else {
        Value::Object(Map::new())
    };
    if status_phase_terminal(&status) {
        return Ok(());
    }
    let jobset_name = status.get("jobSetName").and_then(Value::as_str);
    let job_id = status.get("jobId").and_then(Value::as_str);
    let (Some(jobset_name), Some(job_id)) = (jobset_name, job_id) else {
        return Ok(());
    };
    if jobset_body
        .get("metadata")
        .and_then(|metadata| metadata.get("name"))
        .and_then(Value::as_str)
        != Some(jobset_name)
    {
        return Ok(());
    }
    let Some(expected_uid) = identity::body_uid(body) else {
        return Ok(());
    };
    match identity::aiperfjob_jobset_uid(
        ctx,
        jobset_body,
        jobset_name,
        &identity::body_name(body, name),
        &expected_uid,
    ) {
        Ok(_) => {}
        Err(IdentityError::Stale(message)) => {
            info!(%message, "skipping a stale JobSet failure event");
            return Ok(());
        }
        Err(IdentityError::Retry(error)) => return Err(error),
    }

    let key = CancellationRegistry::job_key(namespace, job_id, Some(&expected_uid));
    if ctx.cancellation().is_requested(&key) {
        return Ok(());
    }
    let jobset_status = jobset_body.get("status").cloned().unwrap_or(Value::Null);
    let jobset_status = if jobset_status.is_object() {
        jobset_status
    } else {
        Value::Object(Map::new())
    };
    let failed = jobset_status
        .get("conditions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|condition| {
            condition.get("type").and_then(Value::as_str) == Some("Failed")
                && condition.get("status").and_then(Value::as_str) == Some("True")
        });
    let Some(failed) = failed else {
        return Ok(());
    };

    let mut staged = StagedStatus::new(Some(&status));
    let now = now_string(ctx.clock());
    let controller_pod = get_controller_pod(ctx, namespace, jobset_name).await;
    let handled = handle_jobset_failed_condition(
        events,
        body,
        failed,
        &jobset_status,
        job_id,
        &key,
        &mut staged,
        &now,
        controller_pod.as_ref(),
    )
    .await;
    if handled {
        let staged_status = staged.staged().clone();
        patch_event_status(
            ctx,
            body,
            namespace,
            name,
            move |current| {
                status_merge::rebase_event_status_patch(&status, &staged_status, current)
            },
            Some(&key),
            &[],
            &[],
            false,
            false,
            true,
        )
        .await?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The Pod event entry point
// ---------------------------------------------------------------------------

/// `handle_pod_recovery_event`: route one Pod event into the startup-issue
/// reconcile or the (deferred) terminated-controller salvage, and clear a
/// cached startup issue when the pod recovers.
///
/// `pod_restarts.rs` calls this from the shared Pod-event entry
/// point after resolving nothing itself; the parent lookup here reuses its
/// exact Pod → Job → JobSet → AIPerfJob ownership chain.
pub async fn handle_pod_recovery_event(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let body: &Value = &args.body;
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let thresholds = startup_thresholds(ctx.config());
    let issue = startup_issue::get_pod_startup_issue(
        std::slice::from_ref(body),
        thresholds.crashloop_restart_threshold,
    );
    let dataset_terminated = terminated_dataset_info(body);
    let terminated = dataset_terminated
        .clone()
        .or_else(|| terminated_controller_info(body));
    let Some(jobset_name) = body
        .pointer("/metadata/labels")
        .and_then(Value::as_object)
        .and_then(|labels| labels.get(jobset_labels::JOBSET_NAME))
        .and_then(Value::as_str)
    else {
        return Ok(None);
    };
    let jobset_name = jobset_name.to_owned();

    let Some(parent) = crate::operator::handlers::pod_restarts::lookup_aiperfjob_body(
        ctx,
        &namespace,
        &jobset_name,
        body,
    )
    .await?
    else {
        return Ok(None);
    };
    let parent_name = parent
        .get("metadata")
        .and_then(|metadata| metadata.get("name"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let parent_uid = identity::body_uid(&parent);
    let status = parent.get("status").cloned().unwrap_or(Value::Null);
    let status = if status.is_object() {
        status
    } else {
        Value::Object(Map::new())
    };
    let job_id = status
        .get("jobId")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let cached_issue_pod = status
        .get(STARTUP_ISSUE_STATUS_KEY)
        .and_then(Value::as_object)
        .and_then(|state| state.get("podName"))
        .and_then(Value::as_str);
    let clears_startup_issue =
        issue.is_none() && terminated.is_none() && cached_issue_pod == Some(name.as_str());
    let (Some(parent_name), Some(parent_uid), Some(job_id)) = (parent_name, parent_uid, job_id)
    else {
        return Ok(None);
    };
    // A JobSet failure event can terminalize the parent before the worker Pod
    // event that carries the actionable dataset cause arrives. Let only that
    // dataset-identified event enrich an already Failed CR; the recovery's
    // dataset arm changes status without claiming or reading any artifacts.
    // Completed and Cancelled parents, and all other terminal events, remain
    // immutable.
    let is_dataset_failure = dataset_terminated.is_some();
    let enriches_failed_dataset_status =
        is_dataset_failure && phase_value_is(status.get("phase"), Phase::Failed);
    if status.get("jobSetName").and_then(Value::as_str) != Some(jobset_name.as_str())
        || (status_phase_terminal(&status) && !enriches_failed_dataset_status)
    {
        return Ok(None);
    }
    if issue.is_none() && terminated.is_none() && !clears_startup_issue {
        return Ok(None);
    }

    let key = CancellationRegistry::job_key(&namespace, &job_id, Some(&parent_uid));
    if ctx.cancellation().is_requested(&key) {
        return Ok(None);
    }

    let mut staged = StagedStatus::new(Some(&status));
    let now = now_string(ctx.clock());
    if terminated.is_some() {
        // The event's own Pod is the controller pod; the JobSet ownership was
        // proven by the parent lookup chain, so the salvage skips its re-read
        // (`jobset_verified=true`). Completion sees the
        // parent's identity and emits on it, so it gets a parent-bodied args.
        let mut parent_args = args.clone();
        parent_args.body = Rc::new(parent.clone());
        maybe_recover_terminated_controller(
            ctx,
            &parent_args,
            &status,
            &namespace,
            &jobset_name,
            &job_id,
            &key,
            &parent_name,
            Some(body),
            true,
            &mut staged,
        )
        .await
        .map_err(TickError::into_handler_error)?;
        // The recovery's `handle_completion` merges into the builder; only a
        // finalize moves it into the staged document that the event patch
        // commits.
        staged.finalize(&now);
    } else {
        let handled = reconcile_pod_startup_issue(
            ctx,
            &args.events,
            &parent,
            &status,
            &mut staged,
            &namespace,
            &parent_name,
            &jobset_name,
            &job_id,
            &key,
            None,
        )
        .await
        .map_err(TickError::into_handler_error)?;
        if !handled {
            staged.finalize(&now);
        }
    }

    if staged.is_empty() {
        return Ok(None);
    }
    let staged_status = staged.staged().clone();
    patch_event_status(
        ctx,
        &parent,
        &namespace,
        &parent_name,
        move |current| {
            let mut patch =
                status_merge::rebase_event_status_patch(&status, &staged_status, current);
            // Enrichment may race the writer that first terminalized the run.
            // Keep that live completion time, not this later observation time.
            if is_dataset_failure
                && phase_value_is(current.pointer("/status/phase"), Phase::Failed)
                && let Some(completed_at) = current
                    .pointer("/status/completionTime")
                    .and_then(Value::as_str)
            {
                patch.insert("completionTime".to_owned(), json!(completed_at));
            }
            patch
        },
        Some(&key),
        &[],
        &[],
        false,
        // The field watch can commit Failed after the parent snapshot above.
        // The live fence must permit that same dataset-only enrichment too.
        is_dataset_failure,
        true,
    )
    .await?;
    Ok(None)
}

// ---------------------------------------------------------------------------
// The startup-issue flow
//
// The two-phase commit across ticks: the tick/pod-event path caches the
// blocker in `status.startupIssue` (phase 1); the deadline timer ages it
// from the durable `firstObservedTime`, and on critical it atomically claims
// cleanup (`aiperf.nvidia.com/startup-failure-claimed` = the fingerprint),
// deletes the owned JobSet, then commits the terminal status through the
// event-status writer (phase 2). The parent is re-read and re-validated at
// every phase boundary so a recovered, cancelled, completed, claimed or
// replaced parent silently abandons the flow.
// ---------------------------------------------------------------------------

/// `_apply_startup_issue_decision`: stage one previously-derived decision.
///
/// The stable-blocker warning latches `warningEmitted` into the durable state
/// *before* it is staged. A critical blocker additionally fails the job and
/// replaces the `WorkersReady=False` reason with `PodStartupFailed`.
pub fn apply_startup_issue_decision(
    mut decision: StartupIssueDecision,
    issue: &PodStartupIssue,
    staged: &mut StagedStatus,
    now: &str,
) {
    if decision.warning_due {
        decision.state.warning_emitted = true;
    }
    let state = decision.state.to_status_value();
    staged.set(STARTUP_ISSUE_STATUS_KEY, state);
    staged.builder_mut().conditions_mut().set_false(
        ConditionType::WorkersReady,
        startup_issue::blocked_condition_reason(issue),
        &decision.condition_message,
        now,
    );
    if !decision.is_critical || decision.error.is_none() {
        return;
    }
    let error = decision.error.clone().unwrap_or_default();
    staged
        .builder_mut()
        .set_phase(Phase::Failed)
        .set_error(Some(&error))
        .set_completion_time(now);
    staged.builder_mut().conditions_mut().set_false(
        ConditionType::WorkersReady,
        startup_issue::condition_reasons::POD_STARTUP_FAILED,
        &error,
        now,
    );
    staged.finalize(now);
}

/// `_reconcile_known_startup_issue`: persist one blocker; the fenced deadline
/// owns the critical cleanup.
///
/// The critical branch deliberately only diagnoses — it stages the durable
/// state and the `PodStartupBlocked` condition and finalizes, but writes no
/// phase and deletes nothing. Returns `true` when the caller returns early.
#[allow(clippy::too_many_arguments)] // mirrors the Python's parameter list
pub fn reconcile_known_startup_issue(
    events: &EventSink,
    issue: &PodStartupIssue,
    body: &Value,
    status: &Value,
    staged: &mut StagedStatus,
    name: &str,
    jobset_name: &str,
    thresholds: &StartupThresholds,
    now: DateTime<Utc>,
) -> bool {
    let decision =
        startup_issue::startup_issue_decision(status, issue, name, jobset_name, thresholds, now);
    if decision.is_critical {
        let state = decision.state.to_status_value();
        staged.set(STARTUP_ISSUE_STATUS_KEY, state);
        staged.builder_mut().conditions_mut().set_false(
            ConditionType::WorkersReady,
            startup_issue::condition_reasons::POD_STARTUP_BLOCKED,
            &decision.condition_message,
            &timestamp::format_timestamp(now),
        );
        staged.finalize(&timestamp::format_timestamp(now));
        return true;
    }
    let warning_due = decision.warning_due;
    let condition_message = decision.condition_message.clone();
    apply_startup_issue_decision(decision, issue, staged, &timestamp::format_timestamp(now));
    if warning_due {
        emit_pod_startup_blocked(events, body, &condition_message);
    }
    false
}

/// `_reconcile_pod_startup_issue`: surface pod startup blockers and fail
/// stable non-recoverable states.
///
/// `pods: None` re-lists every JobSet pod — the event path deliberately does
/// not trust the single watched body, so the startup-issue fingerprint stays
/// pinned to the lexicographically-first blocked pod and `firstObservedTime`
/// does not reset each time a different pod fires an event. A listing
/// failure degrades to "no evidence" and never aborts the tick.
#[allow(clippy::too_many_arguments)]
pub async fn reconcile_pod_startup_issue(
    ctx: &HandlerContext,
    events: &EventSink,
    body: &Value,
    status: &Value,
    staged: &mut StagedStatus,
    namespace: &str,
    name: &str,
    jobset_name: &str,
    job_id: &str,
    key: &str,
    pods: Option<Vec<Value>>,
) -> Result<bool, TickError> {
    let _ = (job_id, key);
    let thresholds = startup_thresholds(ctx.config());
    let pods = match pods {
        Some(pods) => pods,
        None => {
            let params = ListParams {
                label_selector: Some(format!("{}={jobset_name}", jobset_labels::JOBSET_NAME)),
                ..ListParams::default()
            };
            match pods_api(ctx, namespace).list(&params).await {
                Ok(list) => list
                    .items
                    .into_iter()
                    .map(|pod| serde_json::to_value(pod).unwrap_or(Value::Null))
                    .collect(),
                Err(error) => {
                    warn!(
                        namespace,
                        name,
                        error = %kube_transient("pods", &error),
                        "failed to inspect pods for startup states"
                    );
                    return Ok(false);
                }
            }
        }
    };

    let issue = startup_issue::get_pod_startup_issue(&pods, thresholds.crashloop_restart_threshold);
    let now = clock_now(ctx.clock());
    let Some(issue) = issue else {
        if status
            .get(STARTUP_ISSUE_STATUS_KEY)
            .is_some_and(|value| !value.is_null())
        {
            staged.set(STARTUP_ISSUE_STATUS_KEY, Value::Null);
            let blocked_or_delayed = staged
                .builder()
                .conditions()
                .get(ConditionType::WorkersReady)
                .and_then(|condition| condition.reason.as_deref())
                .is_some_and(|reason| {
                    reason == startup_issue::condition_reasons::POD_STARTUP_BLOCKED
                        || reason == startup_issue::condition_reasons::SCHEDULING_DELAYED
                });
            if blocked_or_delayed {
                staged.builder_mut().conditions_mut().set_false(
                    ConditionType::WorkersReady,
                    startup_issue::condition_reasons::WORKERS_STARTING,
                    startup_issue::condition_reasons::WORKERS_STARTING_MESSAGE,
                    &timestamp::format_timestamp(now),
                );
            }
        }
        return Ok(false);
    };
    Ok(reconcile_known_startup_issue(
        events,
        &issue,
        body,
        status,
        staged,
        name,
        jobset_name,
        &thresholds,
        now,
    ))
}

/// `_StartupDeadlineContext`: the immutable identity and blocker fence for
/// one deadline callback.
pub struct StartupDeadlineContext {
    /// The parent CR's name.
    pub parent_name: String,
    /// The JobSet name from the cached status.
    pub jobset_name: String,
    /// The job id from the cached status.
    pub job_id: String,
    /// The parent CR's immutable UID.
    pub uid: String,
    /// The cancellation-registry key.
    pub key: String,
    /// The cached blocker's fingerprint.
    pub fingerprint: String,
}

/// `_startup_deadline_context`: validate the cached callback and capture its
/// immutable identity.
pub fn startup_deadline_context(
    ctx: &HandlerContext,
    body: &Value,
    status: &Value,
    namespace: &str,
    name: &str,
    thresholds: &StartupThresholds,
    now: DateTime<Utc>,
) -> Option<StartupDeadlineContext> {
    let issue = startup_issue::cached_startup_issue(status);
    let jobset_name = status.get("jobSetName").and_then(Value::as_str);
    let job_id = status.get("jobId").and_then(Value::as_str);
    let uid = identity::body_uid(body);
    let (Some(issue), Some(jobset_name), Some(job_id), Some(uid)) =
        (issue, jobset_name, job_id, uid)
    else {
        return None;
    };
    if as_phase(status).is_terminal() {
        return None;
    }
    let decision =
        startup_issue::startup_issue_decision(status, &issue, name, jobset_name, thresholds, now);
    let key = CancellationRegistry::job_key(namespace, job_id, Some(&uid));
    if (!decision.warning_due && !decision.is_critical)
        || ctx.cancellation().is_requested(&key)
        || body
            .get("spec")
            .and_then(|spec| spec.get("cancel"))
            .and_then(Value::as_bool)
            == Some(true)
    {
        return None;
    }
    Some(StartupDeadlineContext {
        parent_name: identity::body_name(body, name),
        jobset_name: jobset_name.to_owned(),
        job_id: job_id.to_owned(),
        uid,
        key,
        fingerprint: issue.fingerprint(),
    })
}

/// `_live_startup_deadline_parent`: revalidate every parent precondition for
/// a cached blocker action.
async fn live_startup_deadline_parent(
    ctx: &HandlerContext,
    namespace: &str,
    name: &str,
    expected_uid: &str,
    key: &str,
    fingerprint: &str,
) -> Result<Option<Value>, HandlerError> {
    let live_body =
        match identity::current_aiperfjob_body(ctx, namespace, name, Some(expected_uid)).await {
            Ok(Some(body)) => body,
            Ok(None) => return Ok(None),
            Err(IdentityError::Stale(message)) => {
                info!(%message, "skipping a stale startup deadline");
                return Ok(None);
            }
            Err(IdentityError::Retry(error)) => return Err(error),
        };
    let metadata = live_body.get("metadata").cloned().unwrap_or(Value::Null);
    let uid_matches = metadata.get("uid").and_then(Value::as_str) == Some(expected_uid);
    if !uid_matches || metadata.get("resourceVersion").is_none_or(Value::is_null) {
        return Ok(None);
    }
    let live_status = live_body.get("status").cloned().unwrap_or(Value::Null);
    let live_status = if live_status.is_object() {
        live_status
    } else {
        Value::Object(Map::new())
    };
    if as_phase(&live_status).is_terminal() {
        return Ok(None);
    }
    if live_body
        .get("spec")
        .and_then(|spec| spec.get("cancel"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        return Ok(None);
    }
    if ctx.cancellation().is_requested(key) {
        return Ok(None);
    }
    let annotations = metadata.get("annotations").cloned().unwrap_or(Value::Null);
    let annotations = if annotations.is_object() {
        annotations
    } else {
        Value::Object(Map::new())
    };
    if annotations
        .get(annotations::COMPLETION_CLAIMED)
        .is_some_and(value_is_truthy)
    {
        return Ok(None);
    }
    let failure_claim = annotations
        .get(annotations::STARTUP_FAILURE_CLAIMED)
        .filter(|value| !value.is_null());
    if let Some(claim) = failure_claim
        && claim.as_str() != Some(fingerprint)
    {
        return Ok(None);
    }
    let live_issue_state = live_status.get(STARTUP_ISSUE_STATUS_KEY);
    let fingerprint_matches = live_issue_state
        .and_then(Value::as_object)
        .and_then(|state| state.get("fingerprint"))
        .and_then(Value::as_str)
        == Some(fingerprint);
    if !fingerprint_matches || startup_issue::cached_startup_issue(&live_status).is_none() {
        return Ok(None);
    }
    Ok(Some(live_body))
}

/// `_live_startup_deadline_decision`: rebuild a due decision from the exact
/// live parent.
async fn live_startup_deadline_decision(
    ctx: &HandlerContext,
    context: &StartupDeadlineContext,
    namespace: &str,
    name: &str,
    thresholds: &StartupThresholds,
    now: DateTime<Utc>,
) -> Result<Option<(Value, PodStartupIssue, StartupIssueDecision)>, HandlerError> {
    let Some(live_body) = live_startup_deadline_parent(
        ctx,
        namespace,
        &context.parent_name,
        &context.uid,
        &context.key,
        &context.fingerprint,
    )
    .await?
    else {
        return Ok(None);
    };
    let live_status = live_body.get("status").cloned().unwrap_or(Value::Null);
    let live_status = if live_status.is_object() {
        live_status
    } else {
        Value::Object(Map::new())
    };
    let Some(issue) = startup_issue::cached_startup_issue(&live_status) else {
        return Ok(None);
    };
    let decision = startup_issue::startup_issue_decision(
        &live_status,
        &issue,
        name,
        &context.jobset_name,
        thresholds,
        now,
    );
    if !decision.warning_due && !decision.is_critical {
        return Ok(None);
    }
    Ok(Some((live_body, issue, decision)))
}

/// `_delete_startup_blocker_if_due`: delete only after the exact parent
/// durably owns failure cleanup.
async fn delete_startup_blocker_if_due(
    ctx: &HandlerContext,
    context: &StartupDeadlineContext,
    namespace: &str,
    decision: &StartupIssueDecision,
    claimed_body: &Value,
) -> Result<bool, TickError> {
    if !decision.is_critical {
        return Ok(true);
    }
    let claimed = claimed_body
        .pointer("/metadata/annotations")
        .and_then(Value::as_object)
        .and_then(|map| map.get(annotations::STARTUP_FAILURE_CLAIMED))
        .and_then(Value::as_str);
    if claimed != Some(context.fingerprint.as_str()) {
        return Ok(false);
    }
    delete_jobset_or_retry(
        ctx,
        namespace,
        &context.jobset_name,
        claimed_body,
        "stable pod startup failure claim",
    )
    .await
}

/// `_claim_startup_failure`: atomically serialize stable-blocker cleanup
/// against all parent winners.
///
/// The claim patch's `test` ops are exactly `/metadata/uid`,
/// `/metadata/resourceVersion` and `/status/phase` — never a user-derived
/// document — plus the `add` of the fingerprint into
/// `aiperf.nvidia.com/startup-failure-claimed`
/// ([`claims::build_startup_failure_claim_ops`]). A 409/422 re-reads the
/// live parent: an already-owned claim resumes, an unrelated winner retries
/// with the conflict delay.
async fn claim_startup_failure(
    ctx: &HandlerContext,
    context: &StartupDeadlineContext,
    namespace: &str,
    live_body: &Value,
) -> Result<Option<Value>, HandlerError> {
    match claims::startup_failure_claim_verdict(live_body, &context.fingerprint) {
        claims::StartupFailureClaimVerdict::AlreadyClaimed => return Ok(Some(live_body.clone())),
        claims::StartupFailureClaimVerdict::Blocked => return Ok(None),
        claims::StartupFailureClaimVerdict::Available => {}
    }
    let ops = claims::build_startup_failure_claim_ops(live_body, &context.fingerprint);
    let patch: json_patch::Patch = serde_json::from_value(Value::Array(ops))
        .map_err(|error| HandlerError::unexpected(format!("json patch: {error}")))?;
    let claimed = match aiperfjobs_api(ctx, namespace)
        .patch(
            &context.parent_name,
            &PatchParams::default(),
            &KubePatch::<Value>::Json(patch),
        )
        .await
    {
        Ok(object) => crate::operator::engine::client::object_to_value(&object),
        Err(kube::Error::Api(response)) if response.code == 404 => return Ok(None),
        Err(kube::Error::Api(response)) if response.code == 409 || response.code == 422 => {
            let current = live_startup_deadline_parent(
                ctx,
                namespace,
                &context.parent_name,
                &context.uid,
                &context.key,
                &context.fingerprint,
            )
            .await?;
            let Some(current) = current else {
                return Ok(None);
            };
            let current_claim = current
                .pointer("/metadata/annotations")
                .and_then(Value::as_object)
                .and_then(|map| map.get(annotations::STARTUP_FAILURE_CLAIMED))
                .and_then(Value::as_str);
            if current_claim == Some(context.fingerprint.as_str()) {
                return Ok(Some(current));
            }
            return Err(HandlerError::temporary(
                format!(
                    "AIPerfJob {namespace}/{}: startup failure claim raced an unrelated \
                     writer; retrying",
                    context.parent_name
                ),
                Duration::from_secs_f64(ctx.config().reconcile.conflict_retry_delay_seconds),
            ));
        }
        Err(kube::Error::Api(response)) => {
            return Err(HandlerError::temporary(
                format!(
                    "AIPerfJob {namespace}/{}: startup failure claim failed ({}: {})",
                    context.parent_name, response.code, response.reason
                ),
                Duration::from_secs_f64(ctx.config().reconcile.event_retry_delay_seconds),
            ));
        }
        Err(error) => {
            return Err(HandlerError::temporary(
                format!(
                    "AIPerfJob {namespace}/{}: startup failure claim failed: {}",
                    context.parent_name,
                    aiperf_core::model::exchange::redact::redact_diagnostic(error.to_string())
                ),
                Duration::from_secs_f64(ctx.config().reconcile.event_retry_delay_seconds),
            ));
        }
    };
    // Python: `if not isinstance(claimed, dict): return None`.
    if !claimed.is_object() {
        return Ok(None);
    }
    Ok(Some(claimed))
}

/// `_commit_startup_deadline_status`: revalidate and atomically commit the
/// cached blocker decision.
async fn commit_startup_deadline_status(
    ctx: &HandlerContext,
    events: &EventSink,
    context: &StartupDeadlineContext,
    namespace: &str,
    name: &str,
    thresholds: &StartupThresholds,
    now: DateTime<Utc>,
) -> Result<(), HandlerError> {
    let Some((live_body, issue, decision)) =
        live_startup_deadline_decision(ctx, context, namespace, name, thresholds, now).await?
    else {
        return Ok(());
    };
    let live_status = live_body.get("status").cloned().unwrap_or(Value::Null);
    let live_status = if live_status.is_object() {
        live_status
    } else {
        Value::Object(Map::new())
    };
    let now_string = timestamp::format_timestamp(now);
    let mut staged = StagedStatus::new(Some(&live_status));
    apply_startup_issue_decision(decision.clone(), &issue, &mut staged, &now_string);
    if !decision.is_critical {
        staged.finalize(&now_string);
    }
    let staged_status = staged.staged().clone();
    let status_tests = [(
        STARTUP_ISSUE_STATUS_KEY.to_owned(),
        live_status
            .get(STARTUP_ISSUE_STATUS_KEY)
            .cloned()
            .unwrap_or(Value::Null),
    )];
    let annotation_tests = if decision.is_critical {
        vec![(
            annotations::STARTUP_FAILURE_CLAIMED.to_owned(),
            Value::String(context.fingerprint.clone()),
        )]
    } else {
        Vec::new()
    };
    let committed = patch_event_status(
        ctx,
        &live_body,
        namespace,
        name,
        move |current| {
            status_merge::rebase_event_status_patch(&live_status, &staged_status, current)
        },
        Some(&context.key),
        &status_tests,
        &annotation_tests,
        false,
        false,
        true,
    )
    .await?;
    if !committed {
        return Ok(());
    }
    if decision.warning_due {
        emit_pod_startup_blocked(events, &live_body, &decision.condition_message);
    }
    if decision.is_critical
        && let Some(error) = &decision.error
    {
        emit_failed(events, &live_body, &context.job_id, error);
        close_progress_client(&context.key).await;
    }
    Ok(())
}

/// The startup-issue deadline timer: age one cached startup blocker without polling
/// Kubernetes resources, and run the claim → delete → commit sequence when
/// it crosses the critical threshold.
pub async fn startup_issue_deadline(ctx: &HandlerContext, args: HandlerArgs) -> HandlerOutcome {
    let body: &Value = &args.body;
    let status = body.get("status").cloned().unwrap_or(Value::Null);
    let status = if status.is_object() {
        status
    } else {
        Value::Object(Map::new())
    };
    let namespace = args.namespace().unwrap_or("").to_owned();
    let name = args.name().to_owned();
    let thresholds = startup_thresholds(ctx.config());
    let now = clock_now(ctx.clock());
    let Some(context) =
        startup_deadline_context(ctx, body, &status, &namespace, &name, &thresholds, now)
    else {
        return Ok(None);
    };
    let Some((live_body, _issue, decision)) =
        live_startup_deadline_decision(ctx, &context, &namespace, &name, &thresholds, now).await?
    else {
        return Ok(None);
    };
    let mut claimed_body = live_body;
    if decision.is_critical {
        let Some(claimed) = claim_startup_failure(ctx, &context, &namespace, &claimed_body).await?
        else {
            return Ok(None);
        };
        claimed_body = claimed;
    }
    if !delete_startup_blocker_if_due(ctx, &context, &namespace, &decision, &claimed_body)
        .await
        .map_err(TickError::into_handler_error)?
    {
        return Ok(None);
    }
    commit_startup_deadline_status(
        ctx,
        &args.events,
        &context,
        &namespace,
        &name,
        &thresholds,
        now,
    )
    .await?;
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::engine::{
        events::{EventApi, EventPoster, PostingSettings, spawn_poster},
        handler::{HandlerKind, Reason},
    };
    use crate::operator::handlers::fake_kube::FakeKube;
    use crate::operator::objects::environment::ManifestEnvironment;
    use crate::runs_index::RunsIndex;
    use aiperf_core::kubernetes_contracts::vocabulary::jobset as jobset_vocabulary;
    use serde_json::json;
    use std::{collections::BTreeMap, future::Future, path::PathBuf, pin::Pin, rc::Rc, sync::Arc};

    /// A fixed epoch for deterministic timestamps (2026-10-26T00:00:00Z).
    const EPOCH_NS: i64 = 1_792_972_800_000_000_000;
    const EPOCH: &str = "2026-10-26T00:00:00Z";

    fn sim(name: &str) -> (Rc<aiperf_core::clock::SimClock>, EngineClock) {
        let _ = name;
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim.clone(), EPOCH_NS).expect("sim clock anchors");
        (sim, clock)
    }

    #[allow(clippy::arc_with_non_send_sync)] // HandlerContext is deliberately LocalSet-bound.
    fn context_with(
        client: kube::Client,
        clock: EngineClock,
        env: &BTreeMap<String, String>,
    ) -> (HandlerContext, tempfile::TempDir) {
        let root = tempfile::tempdir().unwrap();
        let index = RunsIndex::open(&root.path().join("index.sqlite")).unwrap();
        (
            HandlerContext::new(
                client,
                clock,
                Arc::new(OperatorConfig::from_map(env).unwrap()),
                Arc::new(ManifestEnvironment::default()),
                root.path().to_owned(),
                Arc::new(index),
                Rc::new(CancellationRegistry::new(200)),
                Some(PathBuf::from("/unused/native-aiperf")),
            ),
            root,
        )
    }

    fn context(client: kube::Client, clock: EngineClock) -> (HandlerContext, tempfile::TempDir) {
        context_with(client, clock, &BTreeMap::new())
    }

    /// Run a test body on a current-thread runtime inside a `LocalSet` (the
    /// engine's execution model; the event poster needs `spawn_local`).
    fn run_local(body: impl Future<Output = ()> + 'static) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        tokio::task::LocalSet::new().block_on(&runtime, body);
    }

    /// Let parked tasks (the event poster, a settled sleep) observe progress.
    async fn settle() {
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }

    #[derive(Clone, Default)]
    struct RecordedEvents(Rc<RefCell<Vec<(String, String, String)>>>);

    impl EventApi for RecordedEvents {
        fn post_event<'a>(
            &'a self,
            _namespace: &'a str,
            body: &'a Value,
        ) -> Pin<
            Box<dyn Future<Output = Result<(), crate::operator::engine::error::EngineError>> + 'a>,
        > {
            self.0.borrow_mut().push((
                body["type"].as_str().unwrap_or("").to_owned(),
                body["reason"].as_str().unwrap_or("").to_owned(),
                body["message"].as_str().unwrap_or("").to_owned(),
            ));
            Box::pin(async { Ok(()) })
        }
    }

    /// The events a recording poster has posted: `(reason, message, type)`.
    type PostedEvents = Rc<RefCell<Vec<(String, String, String)>>>;

    fn recording_events(clock: &EngineClock) -> (EventSink, EventPoster, PostedEvents) {
        let recorded = Rc::new(RefCell::new(Vec::new()));
        let api: Rc<dyn EventApi> = Rc::new(RecordedEvents(recorded.clone()));
        let poster = spawn_poster(api, PostingSettings::default(), clock.clone());
        (poster.sink(), poster, recorded)
    }

    /// A fetch-client cache that records `close` keys; every other method is
    /// unreachable on the close-only paths under test.
    struct ClosedKeys(Rc<RefCell<Vec<String>>>);

    impl crate::operator::engine::fetch_client::ResultsFetchClients for ClosedKeys {
        fn acquire<'a>(
            &'a self,
            _key: &'a str,
        ) -> crate::operator::engine::fetch_client::FetchFuture<
            'a,
            Rc<dyn crate::operator::engine::fetch_client::ResultsFetchClient>,
        > {
            panic!("the close-only paths never acquire")
        }

        fn release<'a>(
            &'a self,
            _key: &'a str,
        ) -> crate::operator::engine::fetch_client::FetchFuture<'a, ()> {
            panic!("the close-only paths never release")
        }

        fn sidecar_client(
            &self,
        ) -> Rc<dyn crate::operator::engine::fetch_client::ResultsFetchClient> {
            panic!("the close-only paths never open a sidecar client")
        }

        fn close<'a>(
            &'a self,
            key: &'a str,
        ) -> crate::operator::engine::fetch_client::FetchFuture<'a, ()> {
            let closed = self.0.clone();
            let key = key.to_owned();
            Box::pin(async move { closed.borrow_mut().push(key) })
        }
    }

    /// Uninstall the thread-local fetch-client cache on scope exit so a
    /// failed assertion cannot leak the fake into a neighboring test.
    struct FetchClientsGuard;

    impl Drop for FetchClientsGuard {
        fn drop(&mut self) {
            crate::operator::engine::fetch_client::uninstall_fetch_clients();
        }
    }

    struct ClaimStateGuard(&'static str);

    impl Drop for ClaimStateGuard {
        fn drop(&mut self) {
            completion::clear_claim_state(self.0);
        }
    }

    fn install_closed_keys(closed: Rc<RefCell<Vec<String>>>) -> FetchClientsGuard {
        crate::operator::engine::fetch_client::install_fetch_clients(Rc::new(ClosedKeys(closed)));
        FetchClientsGuard
    }

    fn args_with_events(ctx: &HandlerContext, body: Value, events: EventSink) -> HandlerArgs {
        HandlerArgs {
            kind: HandlerKind::Cause(Reason::Update),
            body: Rc::new(body),
            patch: Rc::new(RefCell::new(Patch::new())),
            old: Rc::new(None),
            new: Rc::new(None),
            diff: Rc::new(Vec::new()),
            initial: false,
            deleted: false,
            event_type: None,
            retry: 0,
            started_utc_ns: ctx.clock().now_utc_ns(),
            runtime: Duration::ZERO,
            events,
            clock: ctx.clock().clone(),
        }
    }

    fn args(ctx: &HandlerContext, body: Value) -> HandlerArgs {
        args_with_events(ctx, body, EventSink::detached())
    }

    /// A timestamp `seconds` before the sim epoch, in the CR format.
    fn stamp(seconds_ago: f64) -> String {
        timestamp::format_timestamp(DateTime::from_timestamp_nanos(
            EPOCH_NS - (seconds_ago * 1e9) as i64,
        ))
    }

    fn parent_body() -> Value {
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {
                "name": "benchmark",
                "namespace": "bench-prod",
                "uid": "job-uid",
                "resourceVersion": "42",
                "creationTimestamp": stamp(60.0),
                "generation": 7,
            },
            "spec": {"cancel": false},
            "status": {
                "phase": "Running",
                "jobSetName": "aiperf-benchmark",
                "jobId": "benchmark",
                "startTime": stamp(60.0),
            },
        })
    }

    fn owned_jobset() -> Value {
        json!({
            "apiVersion": "jobset.x-k8s.io/v1alpha2",
            "kind": "JobSet",
            "metadata": {
                "name": "aiperf-benchmark",
                "uid": "jobset-uid",
                "ownerReferences": [{
                    "apiVersion": "aiperf.nvidia.com/v1alpha1",
                    "kind": "AIPerfJob",
                    "name": "benchmark",
                    "uid": "job-uid",
                    "controller": true,
                }],
            },
            "status": {},
        })
    }

    fn insert_parent(fake: &FakeKube, body: Value) {
        insert_run_config(fake, &body, None);
        fake.insert(
            "aiperf.nvidia.com",
            "v1alpha1",
            "aiperfjobs",
            "bench-prod",
            "benchmark",
            body,
        );
    }

    fn insert_run_config(fake: &FakeKube, body: &Value, stem: Option<&str>) {
        use sha2::{Digest as _, Sha256};
        let run = json!({"kind": "aiperf.controller-projection", "version": 1, "projection": {"run": {"cfg": {"artifacts": {"export_stem": stem}}}, "slots": []}}).to_string();
        let digest = format!("sha256:{:x}", Sha256::digest(run.as_bytes()));
        let uid = body["metadata"]["uid"].as_str().unwrap();
        let mut cm = crate::operator::objects::config_map::run_config_config_map(
            "benchmark",
            "bench-prod",
            uid,
            body["metadata"]["generation"].as_i64().unwrap(),
            &digest,
            &digest,
            &run,
            &crate::operator::handlers::create::aiperfjob_owner_reference("benchmark", uid),
        )
        .unwrap();
        if body["metadata"]["annotations"]["aiperf.nvidia.com/private-sweep-child"] == "v1" {
            cm["metadata"]["annotations"] = body["metadata"]["annotations"].clone();
            cm["metadata"]["ownerReferences"] = body["metadata"]["ownerReferences"].clone();
        }
        fake.insert(
            "",
            "v1",
            "configmaps",
            "bench-prod",
            "aiperf-benchmark-config",
            cm,
        );
    }

    fn insert_jobset(fake: &FakeKube, jobset: Value) {
        fake.insert(
            jobset_vocabulary::GROUP,
            jobset_vocabulary::VERSION,
            jobset_vocabulary::PLURAL,
            "bench-prod",
            "aiperf-benchmark",
            jobset,
        );
    }

    /// The recorded status-subresource JSON patches for one object.
    fn status_patches(fake: &FakeKube, name: &str) -> Vec<Value> {
        fake.requests()
            .into_iter()
            .filter(|request| {
                request.method == "PATCH"
                    && request
                        .path
                        .split('?')
                        .next()
                        .unwrap_or("")
                        .ends_with(&format!("/{name}/status"))
            })
            .map(|request| request.body)
            .collect()
    }

    fn deletes_for(fake: &FakeKube, name: &str) -> usize {
        fake.requests()
            .iter()
            .filter(|request| {
                request.method == "DELETE"
                    && request
                        .path
                        .split('?')
                        .next()
                        .unwrap_or("")
                        .ends_with(&format!("/{name}"))
            })
            .count()
    }

    // -----------------------------------------------------------------
    // Pure helper ports
    // -----------------------------------------------------------------

    /// The checkpoint-salvage path stages `status.results` in the same flat
    /// per-tag shape the completion record path stamps, and `status.summary`
    /// derived from the same payload agrees with it. A native series-shaped
    /// checkpoint export staged verbatim would leave `status.results.metrics`
    /// series-shaped (the dashboard's `.<tag>.avg` reads render empty) while
    /// `status.summary` was already flat — the two fields disagreeing on the
    /// same payload.
    #[test]
    fn checkpoint_salvage_projects_series_metrics_to_the_flat_cr_shape() {
        let native = json!({"metrics": {
            "request_throughput": {"unit": "requests/sec", "series": [{"stats": {"value": 12.5}}]},
            "request_latency": {"unit": "ms", "series": [{"stats": {
                "avg": 1.5, "count": 10, "percentiles": {"p50": 1.12, "p99": 9.87}
            }}]}
        }, "end_time": "2026-05-17T00:03:21Z"});
        let metrics = native.as_object().expect("object").clone();
        let mut staged = StagedStatus::new(None);
        stage_checkpoint_partial_results(&metrics, &mut staged);
        staged.finalize(EPOCH);
        let staged = staged.staged();
        let results = &staged["results"];
        // Flat per-tag stats; no series arrays survive into the CR.
        assert_eq!(results["metrics"]["request_throughput"]["avg"], json!(12.5));
        assert_eq!(results["metrics"]["request_latency"]["avg"], json!(1.5));
        assert_eq!(results["metrics"]["request_latency"]["p50"], json!(1.12));
        assert_eq!(results["metrics"]["request_latency"]["p99"], json!(9.87));
        assert!(
            results["metrics"]["request_latency"]
                .get("series")
                .is_none()
        );
        // The envelope metadata survives the projection.
        assert_eq!(results["end_time"], json!("2026-05-17T00:03:21Z"));
        // status.summary derives from the same payload in the same flat shape.
        let summary = &staged["summary"];
        assert_eq!(
            summary.as_object().expect("summary object").clone(),
            completion::metrics_summary_status_dict(results)
        );
        assert_eq!(summary["request_latency"]["avg"], json!(1.5));
        assert_eq!(summary["request_latency"]["p99"], json!(9.87));
        assert_eq!(summary["request_throughput"]["avg"], json!(12.5));
    }

    #[test]
    fn kueue_suspension_sets_queued_only_for_suspended_managed_pending() {
        let mut staged = StagedStatus::new(None);
        let jobset = json!({
            "metadata": {"labels": {"kueue.x-k8s.io/queue-name": "default"}},
            "spec": {"suspend": true},
        });
        assert!(handle_kueue_suspension(
            &jobset,
            Some(&json!("Pending")),
            &mut staged,
            EPOCH
        ));
        assert_eq!(staged.staged().get("phase"), Some(&json!("Queued")));

        let mut staged = StagedStatus::new(None);
        // Not Kueue-managed: no queue label, no Queued write.
        let unmanaged = json!({"metadata": {"labels": {}}, "spec": {"suspend": true}});
        assert!(!handle_kueue_suspension(
            &unmanaged,
            Some(&json!("Pending")),
            &mut staged,
            EPOCH
        ));
        assert!(staged.is_empty());
        // Managed but not suspended.
        let running = json!({
            "metadata": {"labels": {"kueue.x-k8s.io/queue-name": "default"}},
            "spec": {"suspend": false},
        });
        assert!(!handle_kueue_suspension(
            &running,
            Some(&json!("Pending")),
            &mut staged,
            EPOCH
        ));
        // Post-admission suspension is not demoted to Queued.
        assert!(!handle_kueue_suspension(
            &jobset,
            Some(&json!("Running")),
            &mut staged,
            EPOCH
        ));
    }

    fn worker_jobset(groups: i64, replicated: Value) -> Value {
        json!({
            "spec": {"replicatedJobs": [{"name": "workers", "replicas": groups}]},
            "status": {"replicatedJobsStatus": replicated},
        })
    }

    #[test]
    fn worker_counts_project_only_exactly_known_process_capacity() {
        for (total, groups, ready_pods, expected_ready) in [
            (20, 2, 2, Some(20)),
            (4, 2, 2, Some(4)),
            (11, 2, 2, Some(11)),
            // Round-robin 25/3 is 9+8+8, not 10+10+5. The aggregate
            // count cannot identify whether the extra-share group is ready.
            (25, 3, 0, Some(0)),
            (25, 3, 1, None),
            (25, 3, 2, None),
            (25, 3, 3, Some(25)),
            (2000, 10, 5, Some(1000)),
            (500, 10, 5, Some(250)),
        ] {
            let status = json!({"workers": {"ready": 0, "total": total}});
            let mut staged = StagedStatus::new(Some(&status));
            let counts = update_worker_counts(
                &status,
                &worker_jobset(
                    groups,
                    json!([
                        {"name": "workers", "ready": ready_pods, "succeeded": 0}
                    ]),
                ),
                &Value::Null,
                &mut staged,
                EPOCH,
            );
            assert_eq!(counts, (ready_pods, 0, total));
            staged.finalize(EPOCH);
            assert_eq!(
                staged.staged()["workers"],
                json!({"ready": expected_ready, "total": total})
            );
            assert!(staged.staged()["workers"].get("totalPods").is_none());
        }
        let mut staged = StagedStatus::new(None);
        assert_eq!(
            update_worker_counts(
                &Value::Null,
                &worker_jobset(
                    1,
                    json!([
                        {"name": "workers", "ready": 1, "active": 1}
                    ])
                ),
                &Value::Null,
                &mut staged,
                EPOCH
            ),
            (1, 0, 0)
        );
        staged.finalize(EPOCH);
        assert!(
            staged.staged()["workers"]["ready"].is_null(),
            "unknown total cannot size ready capacity"
        );
    }

    #[test]
    fn worker_counts_prefer_the_crd_total_and_derive_process_units() {
        // The CRD status total wins over the JobSet capacity estimate.
        let mut staged = StagedStatus::new(None);
        let status = json!({"workers": {"total": 16}});
        let jobset_status = worker_jobset(
            16,
            json!([
                {"name": "workers", "ready": 10, "succeeded": 0, "active": 10, "failed": 0, "suspended": 0},
            ]),
        );
        let (ready, succeeded, total) = update_worker_counts(
            &status,
            &jobset_status,
            &json!({"benchmark": {"runtime": {"workersPerPod": 1}}}),
            &mut staged,
            EPOCH,
        );
        assert_eq!((ready, succeeded, total), (10, 0, 16));

        // Missing status totals use the declared process total, not overlapping counters.
        let mut staged = StagedStatus::new(None);
        let status = json!({"workers": {"total": 0}});
        let jobset_status = worker_jobset(
            4,
            json!([
                {"name": "workers", "ready": 3, "active": 3, "succeeded": 1, "failed": 1, "suspended": 0},
            ]),
        );
        let (ready, succeeded, total) = update_worker_counts(
            &status,
            &jobset_status,
            &json!({"benchmark": {"runtime": {"workers": 4}}}),
            &mut staged,
            EPOCH,
        );
        assert_eq!((ready, succeeded, total), (3, 1, 4));

        // Zero observed groups do not change the intended capacity.
        let mut staged = StagedStatus::new(None);
        let jobset_status = worker_jobset(
            4,
            json!([
                {"name": "workers", "ready": 0, "active": 0, "succeeded": 0, "failed": 0, "suspended": 0},
            ]),
        );
        let (_, _, total) = update_worker_counts(
            &status,
            &jobset_status,
            &json!({"benchmark": {"runtime": {"workers": 4}}}),
            &mut staged,
            EPOCH,
        );
        assert_eq!(total, 4);

        // No worker topology or total: zeros.
        let mut staged = StagedStatus::new(None);
        let jobset_status = json!({"replicatedJobsStatus": [
            {"name": "controller", "ready": 1, "active": 0, "succeeded": 0},
        ]});
        assert_eq!(
            update_worker_counts(&json!({}), &jobset_status, &Value::Null, &mut staged, EPOCH),
            (0, 0, 0)
        );

        // Succeeded pods are succeeded workers, unscaled.
        let mut staged = StagedStatus::new(None);
        let status = json!({"workers": {"total": 6}});
        let jobset_status = worker_jobset(
            6,
            json!([
                {"name": "workers", "ready": 0, "succeeded": 3, "active": 0, "failed": 0, "suspended": 0},
            ]),
        );
        assert_eq!(
            update_worker_counts(
                &status,
                &jobset_status,
                &json!({"benchmark": {"runtime": {"workersPerPod": 1}}}),
                &mut staged,
                EPOCH
            ),
            (0, 3, 6)
        );
    }

    #[test]
    fn bootstrap_write_stops_once_the_controller_owns_worker_counts() {
        // Until the controller reports, the operator writes the two-key estimate.
        let mut staged = StagedStatus::new(None);
        let status = json!({"workers": {"ready": 0, "total": 4}});
        let jobset_status = worker_jobset(
            4,
            json!([
                {"name": "workers", "ready": 4, "succeeded": 0, "active": 0, "failed": 0, "suspended": 0},
            ]),
        );
        let _ = update_worker_counts(
            &status,
            &jobset_status,
            &json!({"benchmark": {"runtime": {"workersPerPod": 1}}}),
            &mut staged,
            EPOCH,
        );
        assert_eq!(
            staged.builder().phase(),
            None,
            "worker accounting never writes a phase"
        );
        staged.finalize(EPOCH);
        assert_eq!(
            staged.staged().get("workers"),
            Some(&json!({"ready": 4, "total": 4}))
        );
        let conditions = staged.staged()["conditions"]
            .as_array()
            .expect("conditions");
        let workers_ready = conditions
            .iter()
            .find(|condition| condition["type"] == "WorkersReady")
            .expect("WorkersReady asserted");
        assert_eq!(workers_ready["status"], json!("True"));
        assert_eq!(
            workers_ready["message"],
            json!("4 of 4 worker pod(s) ready")
        );

        // A controller-authored aggregate (the nine-key form, marked by an
        // integer totalPods) stops the operator write entirely.
        let mut staged = StagedStatus::new(None);
        let status = json!({"workers": {
            "ready": 6, "total": 8, "dispatchable": 6, "routerConnected": 6,
            "readyRecordProcessors": 4, "declaredRecordProcessors": 4,
            "readyPods": 2, "totalPods": 2, "degradedPods": 0,
        }});
        let jobset_status = worker_jobset(
            2,
            json!([
                {"name": "workers", "ready": 2, "succeeded": 0, "active": 0, "failed": 0, "suspended": 0},
            ]),
        );
        let (ready, _, total) = update_worker_counts(
            &status,
            &jobset_status,
            &json!({"benchmark": {"runtime": {"workersPerPod": 1}}}),
            &mut staged,
            EPOCH,
        );
        // The returned counts stay JobSet-derived: their consumer asks
        // whether worker pods have started, a pod-scheduling question.
        assert_eq!((ready, total), (2, 8));
        assert!(
            !staged.staged().contains_key("workers"),
            "the operator must not overwrite the controller's aggregate"
        );
        staged.finalize(EPOCH);
        let conditions = staged.staged()["conditions"]
            .as_array()
            .expect("conditions");
        let workers_ready = conditions
            .iter()
            .find(|condition| condition["type"] == "WorkersReady")
            .expect("WorkersReady asserted from the controller counts");
        assert_eq!(workers_ready["status"], json!("False"));
        assert_eq!(workers_ready["reason"], json!("WorkersStarting"));
        assert_eq!(
            workers_ready["message"],
            json!("6 of 8 worker(s) dispatch-ready")
        );
    }

    #[test]
    fn workers_ready_is_false_when_the_controller_reports_none_ready() {
        let mut staged = StagedStatus::new(None);
        let status = json!({"workers": {"ready": 0, "total": 8, "totalPods": 2}});
        let jobset_status = worker_jobset(
            2,
            json!([
                {"name": "workers", "ready": 2, "succeeded": 0, "active": 0, "failed": 0, "suspended": 0},
            ]),
        );
        let _ = update_worker_counts(
            &status,
            &jobset_status,
            &json!({"benchmark": {"runtime": {"workersPerPod": 1}}}),
            &mut staged,
            EPOCH,
        );
        staged.finalize(EPOCH);
        let condition = staged.staged()["conditions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|condition| condition["type"] == "WorkersReady")
            .unwrap();
        assert_eq!(condition["status"], json!("False"));
        assert_eq!(
            condition["message"],
            json!("0 of 8 worker(s) dispatch-ready")
        );
    }

    #[test]
    fn workers_ready_and_capacity_follow_authored_group_topology() {
        for total in [500, 2000] {
            for ready in [0, 1, 9, 10] {
                let status = json!({
                    "workers": {"ready": 0, "total": total},
                    "conditions": [{"type": "WorkersReady", "status": "True",
                        "reason": "WorkersReady", "message": "previous observation",
                        "lastTransitionTime": EPOCH}],
                });
                let jobset = worker_jobset(
                    10,
                    json!([
                        {"name": "controller", "ready": 1, "active": 1},
                        {"name": "workers", "ready": ready, "active": 10},
                    ]),
                );
                let spec = json!({"benchmark": {"runtime": {
                    "workers": total, "workerGroups": 10,
                }}});
                let mut staged = StagedStatus::new(Some(&status));
                update_worker_counts(&status, &jobset, &spec, &mut staged, EPOCH);
                staged.finalize(EPOCH);
                let condition = staged.staged()["conditions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|condition| condition["type"] == "WorkersReady")
                    .unwrap();
                assert_eq!(
                    condition["status"],
                    json!(if ready == 10 { "True" } else { "False" })
                );
                assert_eq!(
                    condition["message"],
                    json!(format!("{ready} of 10 worker pod(s) ready"))
                );
                // The process-capacity projection uses the authored share,
                // not a fixed packing factor (2000/10 gives 200 per group).
                assert_eq!(
                    staged.staged()["workers"],
                    json!({"ready": ready * (total / 10), "total": total})
                );
            }
        }
    }

    #[test]
    fn worker_readiness_message_names_jobset_pods_not_authored_groups() {
        let status = json!({"workers": {"total": 2000}});
        let spec = json!({"benchmark": {"runtime": {"workers": 2000, "workerGroups": 10}}});
        let mut staged = StagedStatus::new(Some(&status));
        update_worker_counts(
            &status,
            &worker_jobset(
                20,
                json!([
                    {"name": "workers", "ready": 10, "active": 20}
                ]),
            ),
            &spec,
            &mut staged,
            EPOCH,
        );
        staged.finalize(EPOCH);
        let condition = staged.staged()["conditions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|condition| condition["type"] == "WorkersReady")
            .unwrap();
        assert_eq!(condition["status"], json!("False"));
        assert_eq!(condition["message"], json!("10 of 20 worker pod(s) ready"));
    }

    #[test]
    fn worker_group_defaults_follow_the_rendered_jobset() {
        let environment = crate::operator::objects::environment::ManifestEnvironment::default();
        let mut manifest = crate::operator::objects::jobset::AIPerfJobSetSpec::for_job(
            "benchmark",
            "bench-prod",
            // The immutable bootstrap material is scoped to the CR incarnation,
            // so the JobSet constructor now requires the incarnation UID.
            "8f3f6736-8bd3-4fd3-8fc4-1e37c82e79e6",
            "aiperf:test",
            environment,
        )
        .to_k8s_manifest()
        .unwrap();
        assert_eq!(intended_worker_groups(&manifest), Some(1));
        manifest["spec"]["replicatedJobs"][1]
            .as_object_mut()
            .unwrap()
            .remove("replicas");
        assert_eq!(
            intended_worker_groups(&manifest),
            Some(1),
            "JobSet replicas default to one"
        );
        manifest["status"] = json!({"replicatedJobsStatus": [
            {"name": "workers", "ready": 1, "active": 1},
        ]});
        let mut staged = StagedStatus::new(None);
        assert_eq!(
            update_worker_counts(&Value::Null, &manifest, &Value::Null, &mut staged, EPOCH),
            (1, 0, 0)
        );
        staged.finalize(EPOCH);
        assert_eq!(
            staged.staged()["conditions"][0]["message"],
            json!("1 of 1 worker pod(s) ready")
        );
        assert_eq!(staged.staged()["conditions"][0]["status"], json!("True"));

        // Default Config-v2 workerGroups=1 does not override materialized packing.
        manifest["spec"]["replicatedJobs"][1]["replicas"] = json!(3);
        let spec = json!({"benchmark": {"runtime": {"workerGroups": 1, "workers": 25}}});
        let mut staged = StagedStatus::new(None);
        assert_eq!(
            update_worker_counts(&Value::Null, &manifest, &spec, &mut staged, EPOCH),
            (1, 0, 25)
        );
        staged.finalize(EPOCH);
        assert_eq!(
            staged.staged()["conditions"][0]["message"],
            json!("1 of 3 worker pod(s) ready")
        );
        assert_eq!(staged.staged()["conditions"][0]["status"], json!("False"));
    }

    #[test]
    fn controller_census_requires_all_workers_and_keeps_worker_units() {
        for (ready, total) in [(8, 8), (6, 8), (0, 8), (0, 0)] {
            let workers = json!({"ready": ready, "total": total, "totalPods": 2});
            let mut staged = StagedStatus::new(None);
            set_workers_ready_condition(&mut staged, workers.as_object(), 10, 10, EPOCH);
            staged.finalize(EPOCH);
            assert_eq!(
                staged.staged()["conditions"][0]["status"],
                json!(if total > 0 && ready == total {
                    "True"
                } else {
                    "False"
                })
            );
            assert_eq!(
                staged.staged()["conditions"][0]["message"],
                json!(format!("{ready} of {total} worker(s) dispatch-ready"))
            );
        }
    }

    #[test]
    fn missing_worker_status_does_not_imply_ready_groups() {
        let jobset = worker_jobset(10, json!([{"name": "controller", "ready": 1}]));
        let mut staged = StagedStatus::new(None);
        update_worker_counts(&Value::Null, &jobset, &Value::Null, &mut staged, EPOCH);
        staged.finalize(EPOCH);
        assert_eq!(staged.staged()["conditions"][0]["status"], json!("False"));
        assert_eq!(
            staged.staged()["conditions"][0]["message"],
            json!("0 of 10 worker pod(s) ready")
        );
        assert!(staged.staged()["workers"]["ready"].is_null());
    }

    #[test]
    fn worker_readiness_survives_only_a_normal_observed_drain() {
        let full = json!({
            "workers": {"ready": 2000, "total": 2000},
            "conditions": [{"type": "WorkersReady", "status": "True",
                "reason": "WorkersReady", "message": "10 of 10 worker pod(s) ready",
                "lastTransitionTime": EPOCH}],
        });
        for (ready, succeeded, failed, expected_status, expected_reason) in [
            (5, 5, 0, "True", "WorkersReady"),
            (0, 10, 0, "True", "WorkersReady"),
            (0, 9, 1, "False", "WorkerGroupsFailed"),
            (0, 0, 0, "False", "WorkersStarting"),
            (0, 5, 0, "False", "WorkerGroupsCompleted"),
        ] {
            let mut staged = StagedStatus::new(Some(&full));
            update_worker_counts(
                &full,
                &worker_jobset(
                    10,
                    json!([
                        {"name": "workers", "ready": ready, "succeeded": succeeded, "failed": failed}
                    ]),
                ),
                &Value::Null,
                &mut staged,
                EPOCH,
            );
            staged.finalize(EPOCH);
            // A retained observation does not emit a replacement condition.
            let conditions = staged
                .staged()
                .get("conditions")
                .unwrap_or(&full["conditions"]);
            let condition = conditions
                .as_array()
                .unwrap()
                .iter()
                .find(|condition| condition["type"] == "WorkersReady")
                .unwrap();
            assert_eq!(condition["status"], json!(expected_status));
            assert_eq!(condition["reason"], json!(expected_reason));
        }
        // Succeeded groups alone cannot manufacture a missing full-readiness observation.
        let status = json!({"workers": {"total": 2000}});
        let mut staged = StagedStatus::new(Some(&status));
        update_worker_counts(
            &status,
            &worker_jobset(
                10,
                json!([
                    {"name": "workers", "ready": 0, "succeeded": 10}
                ]),
            ),
            &Value::Null,
            &mut staged,
            EPOCH,
        );
        staged.finalize(EPOCH);
        assert_eq!(staged.staged()["conditions"][0]["status"], json!("False"));
        assert_eq!(
            staged.staged()["conditions"][0]["reason"],
            json!("WorkerGroupsCompleted")
        );
    }

    #[test]
    fn controller_authored_workers_marker_is_an_integer_total_pods() {
        for workers in [
            json!({}),
            json!({"ready": 0, "total": 4}),
            json!({"ready": 4, "total": 4, "totalPods": null}),
            json!({"ready": 4, "total": 4, "totalPods": "2"}),
        ] {
            assert_eq!(
                controller_authored_workers(&json!({"workers": workers})),
                None
            );
        }
        assert_eq!(controller_authored_workers(&json!({})), None);
        assert_eq!(
            controller_authored_workers(&json!({"workers": "not-a-dict"})),
            None
        );
        // A literal totalPods: 0 can only have come from a controller write
        // (the controller withholds the key below one pod).
        let workers = json!({"ready": 0, "total": 0, "totalPods": 0});
        assert_eq!(
            controller_authored_workers(&json!({"workers": workers})),
            Some(workers.as_object().unwrap())
        );
    }

    #[test]
    fn container_status_by_name_finds_the_first_match() {
        let statuses = vec![
            json!({"name": "controller", "restartCount": 2}),
            json!({"name": "results-sidecar", "restartCount": 0}),
        ];
        assert_eq!(
            container_status_by_name(&statuses, "results-sidecar"),
            Some(&statuses[1])
        );
        assert_eq!(container_status_by_name(&statuses, "missing"), None);
        assert_eq!(container_status_by_name(&[], "anything"), None);
    }

    fn pod_with_statuses(statuses: Value) -> Value {
        json!({"metadata": {"name": "p"}, "status": {"containerStatuses": statuses}})
    }

    /// The JobSet `Failed` message names only the first failed job; the
    /// AIPerfJob error must also carry the controller container's termination
    /// reason, exit code and message, and the preflight memory warning.
    #[tokio::test]
    async fn jobset_failure_surfaces_the_controller_termination_and_preflight_warning() {
        let pod = pod_with_statuses(json!([{
            "name": "controller",
            "state": {"terminated": {
                "exitCode": 137, "reason": "OOMKilled", "message": "  last words  "
            }},
        }]));
        let mut body = parent_body();
        body["status"]["conditions"] = json!([{
            "type": "PreflightHasWarnings", "status": "True",
            "message": "1 check(s) produced warnings: Native estimate: controller peak (226 MiB) is within 15% of its rendered memory request (192 MiB)",
        }]);
        let jobset_status = json!({
            "conditions": [{"type": "Failed", "status": "True",
                "message": "jobset failed due to one or more job failures"}],
            "replicatedJobsStatus": [{"name": "controller", "failed": 1}],
        });
        assert!(jobset_reports_failed(&jobset_status));
        let mut staged = StagedStatus::new(None);
        let handled = handle_jobset_terminal_condition(
            &EventSink::detached(),
            &body,
            &jobset_status,
            "benchmark",
            "bench-prod/benchmark@job-uid",
            &mut staged,
            EPOCH,
            Some(&pod),
        )
        .await;
        assert!(handled);
        let error = staged.staged()["error"].as_str().expect("error").to_owned();
        assert!(
            error.starts_with("jobset failed due to one or more job failures; controller container terminated: OOMKilled (exit code 137): last words; preflight memory warning: "),
            "{error}"
        );
        assert!(error.contains("226 MiB"), "{error}");
        // Without a pod or warning the JobSet message is unchanged.
        assert_eq!(controller_failure_cause(&parent_body(), None), "");
        // A non-ceiling memory note is not appended to a failure
        // whose controller was not OOM-killed, so an unrelated failure is
        // never attributed to memory...
        let mut noted = parent_body();
        noted["status"]["conditions"] = json!([{
            "type": "PreflightHasWarnings", "status": "True",
            "message": "1 check(s) produced warnings: Native estimate: 3 models require 450 MiB tokenizer cache per worker pod.",
        }]);
        let errored = pod_with_statuses(json!([{
            "name": "controller",
            "state": {"terminated": {"exitCode": 1, "reason": "Error"}},
        }]));
        assert_eq!(
            controller_failure_cause(&noted, Some(&errored)),
            "; controller container terminated: Error (exit code 1)"
        );
        // ...but it is when the controller was OOM-killed.
        let killed = pod_with_statuses(json!([{
            "name": "controller",
            "state": {"terminated": {"exitCode": 137, "reason": "OOMKilled"}},
        }]));
        assert!(
            controller_failure_cause(&noted, Some(&killed)).contains("preflight memory warning"),
        );
        // A ceiling warning is evidence on its own.
        assert!(controller_failure_cause(&body, Some(&errored)).contains("226 MiB"));
    }

    #[test]
    fn terminated_controller_info_reads_non_sidecar_failures() {
        let running = json!({"name": "controller", "state": {"running": {}}});
        let sidecar = json!({"name": "results-sidecar", "state": {"running": {}}});
        let dead_controller = json!({
            "name": "controller",
            "state": {"terminated": {"exitCode": 137, "reason": "OOMKilled"}},
        });
        let dead_sidecar = json!({
            "name": "results-sidecar",
            "state": {"terminated": {"exitCode": 2, "reason": "Error"}},
        });

        // No container statuses at all.
        assert_eq!(terminated_controller_info(&json!({"status": {}})), None);
        // The sidecar is missing: salvage reads results through it.
        assert_eq!(
            terminated_controller_info(&pod_with_statuses(json!([dead_controller]))),
            None
        );
        // The sidecar's own death is not the trigger.
        assert_eq!(
            terminated_controller_info(&pod_with_statuses(json!([running, dead_sidecar]))),
            None
        );
        // A clean exit is not a failure.
        let completed = json!({
            "name": "controller",
            "state": {"terminated": {"exitCode": 0, "reason": "Completed"}},
        });
        assert_eq!(
            terminated_controller_info(&pod_with_statuses(json!([completed, sidecar]))),
            None
        );
        // A crashed controller reports its exit info.
        assert_eq!(
            terminated_controller_info(&pod_with_statuses(json!([dead_controller, sidecar]))),
            Some((137, "OOMKilled".to_owned()))
        );
        // A restarted controller's last state still reports.
        let restarted = json!({
            "name": "controller",
            "restartCount": 1,
            "state": {"running": {}},
            "lastState": {"terminated": {"exitCode": 137, "reason": "Error"}},
        });
        assert_eq!(
            terminated_controller_info(&pod_with_statuses(json!([restarted, sidecar]))),
            Some((137, "Error".to_owned()))
        );
    }

    #[test]
    fn terminated_controller_info_prefers_the_controller_over_a_sibling() {
        let sidecar = json!({"name": "results-sidecar", "state": {"running": {}}});
        let controller = json!({
            "name": "controller",
            "state": {"terminated": {"exitCode": 1, "reason": "Error"}},
        });
        let records = json!({
            "name": "records-manager",
            "state": {"terminated": {"exitCode": 137, "reason": "OOMKilled"}},
        });
        // A sibling failure is still a trigger when the controller runs.
        let alive = json!({"name": "controller", "state": {"running": {}}});
        assert_eq!(
            terminated_controller_info(&pod_with_statuses(json!([alive, records, sidecar]))),
            Some((137, "OOMKilled (container records-manager)".to_owned()))
        );
        // The controller's own failure names the primary reason.
        assert_eq!(
            terminated_controller_info(&pod_with_statuses(json!([records, controller, sidecar]))),
            Some((1, "Error".to_owned()))
        );
    }

    #[test]
    fn dataset_failure_outranks_controller_and_stamps_dataset_unavailable() {
        let sidecar = json!({"name": "results-sidecar", "state": {"running": {}}});
        let controller = json!({
            "name": "controller",
            "state": {"terminated": {"exitCode": 1, "reason": "Error"}},
        });
        let dataset = json!({
            "name": "dataset-helper",
            "state": {"terminated": {
                "exitCode": 1,
                "reason": "Error",
                "message": "[dataset-manager pod] fetch failed\nhttps://bucket.test/data?X-Amz-Signature=status-canary",
            }},
        });
        let (_, reason) =
            terminated_controller_info(&pod_with_statuses(json!([controller, dataset, sidecar,])))
                .expect("dataset failure is reported");
        assert!(reason.starts_with("Error (container dataset-helper): [dataset-manager pod]"));
        assert!(!reason.contains("status-canary"), "{reason}");
        assert!(!reason.contains('\n'), "{reason}");

        let mut staged = StagedStatus::new(None);
        set_dataset_unavailable_condition(&mut staged, &reason, EPOCH);
        staged.finalize(EPOCH);
        let conditions = staged.staged()["conditions"]
            .as_array()
            .expect("conditions")
            .clone();
        let condition = conditions
            .iter()
            .find(|condition| condition["type"] == "DatasetReady")
            .expect("DatasetReady condition");
        assert_eq!(condition["status"], json!("False"));
        assert_eq!(condition["reason"], json!("DatasetUnavailable"));
        assert_eq!(condition["message"], json!(reason));
    }

    #[test]
    fn termination_messages_are_utf8_bounded_and_scrubbed() {
        let message = format!("{DATASET_MANAGER_POD_PREFIX} {}", "🙂".repeat(5000));
        let scrubbed = scrub_termination_message(&message);
        assert!(scrubbed.len() <= MAX_TERMINATION_MESSAGE_BYTES);
        assert!(std::str::from_utf8(scrubbed.as_bytes()).is_ok());
        let secret = scrub_termination_message("failed\ntoken=status-canary");
        assert!(!secret.contains("status-canary"), "{secret}");
        assert!(!secret.contains('\n'), "{secret}");

        let pod = pod_with_statuses(json!([
            {"name": containers::CONTROLLER, "state": {"terminated": {
                "exitCode": 1, "reason": "Error", "message": message,
            }}},
            {"name": containers::RESULTS_SIDECAR, "state": {"running": {}}},
        ]));
        let (_, reason) = terminated_controller_info(&pod).expect("terminated controller");
        assert!(reason.len() <= MAX_TERMINATION_MESSAGE_BYTES);
        assert!(std::str::from_utf8(reason.as_bytes()).is_ok());
    }

    #[test]
    fn controller_subphase_target_projects_monotonic_phases() {
        let running = json!({"phase": "Running"});
        let pending = json!({"phase": "Pending"});
        let initializing = json!({"phase": "Initializing"});
        let completed = json!({"phase": "Completed"});
        // Valid benchmark states promote Pending/Queued/Initializing to Running.
        for state in ["profiling", "processing", "stopping", "shutdown"] {
            assert_eq!(
                controller_subphase_target(&pending, Some(state)),
                Some(Phase::Running)
            );
        }
        // Any valid state promotes Pending/Queued to Initializing.
        assert_eq!(
            controller_subphase_target(&pending, Some("ready")),
            Some(Phase::Initializing)
        );
        // But not Initializing backwards, and never past terminal.
        assert_eq!(
            controller_subphase_target(&running, Some("configuring")),
            None
        );
        assert_eq!(
            controller_subphase_target(&initializing, Some("ready")),
            None
        );
        assert_eq!(
            controller_subphase_target(&completed, Some("profiling")),
            None
        );
        // A non-SystemState string is not a controller lifecycle event.
        assert_eq!(controller_subphase_target(&pending, Some("bogus")), None);
        assert_eq!(controller_subphase_target(&pending, None), None);
    }

    // -----------------------------------------------------------------
    // The timeout gates
    // -----------------------------------------------------------------

    #[tokio::test]
    async fn timeout_zero_disables_the_check() {
        let (sim_clock, clock) = sim("a");
        let _ = sim_clock;
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &parent_body(),
            &json!({"startTime": "2020-01-01T00:00:00Z"}),
            Some(&json!({"timeoutSeconds": 0})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(!handled);
        assert!(staged.is_empty());
        assert!(
            fake.requests().is_empty(),
            "no cluster I/O for a disabled timeout"
        );
    }

    #[tokio::test]
    async fn timeout_with_no_start_time_never_escalates() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &parent_body(),
            &json!({}),
            Some(&json!({"timeoutSeconds": 60})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(!handled);
        assert!(staged.is_empty());
    }

    #[tokio::test]
    async fn timeout_under_the_limit_does_not_escalate() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &parent_body(),
            &json!({"startTime": stamp(1.0)}),
            Some(&json!({"timeoutSeconds": 3600})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(!handled);
        assert!(staged.is_empty());
    }

    #[test]
    fn timeout_exceeded_marks_failed_and_deletes_the_owned_jobset() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock.clone());
            let (sink, poster, recorded) = recording_events(&clock);
            let mut staged = StagedStatus::new(None);
            let body = parent_body();
            let handled = check_job_timeout(
                &ctx,
                &sink,
                &body,
                &json!({"startTime": "2020-01-01T00:00:00Z"}),
                Some(&json!({"timeoutSeconds": 1.0})),
                &mut staged,
                "bench-prod",
                Some("aiperf-benchmark"),
                "benchmark",
                "bench-prod/benchmark@job-uid",
            )
            .await
            .unwrap();
            assert!(handled);
            assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
            assert_eq!(
                staged.staged().get("error"),
                Some(&json!("Job timed out after 215136000s (limit: 1s)"))
            );
            let requests = fake.requests();
            let summary: Vec<String> = requests
                .iter()
                .map(|request| format!("{} {}", request.method, request.path))
                .collect();
            assert_eq!(
                deletes_for(&fake, "aiperf-benchmark"),
                1,
                "the owned JobSet is deleted; saw {summary:?}"
            );
            settle().await;
            poster.stop().await;
            let events = recorded.borrow();
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].0, "Warning");
            assert_eq!(events[0].1, "JobTimeout");
            assert_eq!(
                events[0].2,
                "Benchmark benchmark timed out after 215136000s"
            );
        });
    }

    #[tokio::test]
    async fn timeout_with_no_jobset_name_still_fails_without_a_delete() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &parent_body(),
            &json!({"startTime": "2020-01-01T00:00:00Z"}),
            Some(&json!({"timeoutSeconds": 1.0})),
            &mut staged,
            "bench-prod",
            None,
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(handled);
        assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
        assert!(
            fake.requests()
                .iter()
                .all(|request| request.method != "DELETE"),
            "no delete is attempted without a JobSet name"
        );
    }

    #[test]
    fn timeout_exceeded_closes_the_progress_client() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock.clone());
            let (sink, poster, _recorded) = recording_events(&clock);
            let closed = Rc::new(RefCell::new(Vec::new()));
            let _guard = install_closed_keys(closed.clone());
            let mut staged = StagedStatus::new(None);
            let handled = check_job_timeout(
                &ctx,
                &sink,
                &parent_body(),
                &json!({"startTime": "2020-01-01T00:00:00Z"}),
                Some(&json!({"timeoutSeconds": 1.0})),
                &mut staged,
                "bench-prod",
                Some("aiperf-benchmark"),
                "benchmark",
                "bench-prod/benchmark@job-uid",
            )
            .await
            .unwrap();
            assert!(handled);
            assert_eq!(
                closed.borrow().as_slice(),
                &["bench-prod/benchmark@job-uid".to_owned()],
                "the terminal timeout path closes the job's cached progress client"
            );
            settle().await;
            poster.stop().await;
        });
    }

    #[tokio::test]
    async fn timeout_with_a_live_claim_defers_to_the_completion_handler() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let mut body = parent_body();
        body["metadata"]["annotations"] =
            json!({"aiperf.nvidia.com/completion-claimed": stamp(0.0)});
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &body,
            &json!({"startTime": "2020-01-01T00:00:00Z"}),
            Some(&json!({"timeoutSeconds": 1.0})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(!handled);
        assert!(staged.is_empty());
        assert!(fake.requests().is_empty());
    }

    #[tokio::test]
    async fn timeout_with_a_stale_claim_still_escalates() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_jobset(&fake, owned_jobset());
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let mut body = parent_body();
        body["metadata"]["annotations"] = json!({
            "aiperf.nvidia.com/completion-claimed": stamp(
                ctx.config().completion_claim_trust_window_seconds + 60.0
            )
        });
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &body,
            &json!({"startTime": "2020-01-01T00:00:00Z"}),
            Some(&json!({"timeoutSeconds": 1.0})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(handled);
        assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
    }

    #[tokio::test]
    async fn timeout_with_an_implausibly_future_claim_still_escalates() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_jobset(&fake, owned_jobset());
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let mut body = parent_body();
        body["metadata"]["annotations"] = json!({
            "aiperf.nvidia.com/completion-claimed": "2999-01-01T00:00:00Z"
        });
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &body,
            &json!({"startTime": "2020-01-01T00:00:00Z"}),
            Some(&json!({"timeoutSeconds": 1.0})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(handled);
        assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
        assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 1);
    }

    #[tokio::test]
    async fn timeout_with_results_exported_defers() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &parent_body(),
            &json!({"startTime": "2020-01-01T00:00:00Z", "resultsExported": true}),
            Some(&json!({"timeoutSeconds": 1.0})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(!handled);
        assert!(staged.is_empty());
    }

    #[tokio::test]
    async fn timeout_does_not_honor_a_user_phase_name_as_drain_evidence() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_jobset(&fake, owned_jobset());
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &parent_body(),
            &json!({"startTime": "2020-01-01T00:00:00Z", "currentPhase": "processing"}),
            Some(&json!({"timeoutSeconds": 1.0})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(handled);
        assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
    }

    #[tokio::test]
    async fn timeout_delete_failure_retries_without_a_terminal_phase() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_jobset(&fake, owned_jobset());
        fake.reply(None, None, 503, json!({"kind": "Status", "code": 503}));
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let result = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &parent_body(),
            &json!({"startTime": "2020-01-01T00:00:00Z"}),
            Some(&json!({"timeoutSeconds": 1.0})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await;
        let error = result.expect_err("a refused delete retries");
        let delay = match error {
            TickError::Classified(HandlerError::Temporary {
                delay: Some(delay), ..
            }) => delay,
            other => panic!("expected the state-retry TemporaryError, got {other:?}"),
        };
        assert_eq!(delay, Duration::from_secs(15));
        assert_ne!(
            staged.staged().get("phase"),
            Some(&json!("Failed")),
            "a refused delete must not terminalize"
        );
    }

    #[tokio::test]
    async fn timeout_with_a_foreign_jobset_abandons_the_terminal_write() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let mut foreign = owned_jobset();
        foreign["metadata"]["ownerReferences"][0]["uid"] = json!("replacement-uid");
        insert_jobset(&fake, foreign);
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = check_job_timeout(
            &ctx,
            &EventSink::detached(),
            &parent_body(),
            &json!({"startTime": "2020-01-01T00:00:00Z"}),
            Some(&json!({"timeoutSeconds": 1.0})),
            &mut staged,
            "bench-prod",
            Some("aiperf-benchmark"),
            "benchmark",
            "bench-prod/benchmark@job-uid",
        )
        .await
        .unwrap();
        assert!(handled, "the caller still stops the tick");
        assert!(staged.is_empty(), "no terminal write without the delete");
        assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 0);
    }

    // -----------------------------------------------------------------
    // monitor_progress: short-circuits and the patch-clearing discipline
    // -----------------------------------------------------------------

    #[tokio::test]
    async fn terminal_phase_short_circuits_before_any_cluster_call() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        for phase in ["Completed", "Failed", "Cancelled"] {
            let mut body = parent_body();
            body["status"]["phase"] = json!(phase);
            let args = args(&ctx, body);
            monitor_progress(&ctx, &args).await.unwrap();
            assert!(args.patch.borrow().is_empty());
        }
        assert!(
            fake.requests().is_empty(),
            "a terminal CR must not trigger any k8s round-trip"
        );
    }

    #[tokio::test]
    async fn missing_jobset_name_short_circuits_silently() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let mut body = parent_body();
        body["status"] = json!({"phase": "Pending", "jobId": "benchmark"});
        let args = args(&ctx, body);
        monitor_progress(&ctx, &args).await.unwrap();
        assert!(args.patch.borrow().is_empty());
        assert!(fake.requests().is_empty());
    }

    #[tokio::test]
    async fn a_cancellation_flag_short_circuits_before_any_cluster_call() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let key = CancellationRegistry::job_key("bench-prod", "benchmark", Some("job-uid"));
        ctx.cancellation().request(&key);
        let args = args(&ctx, parent_body());
        monitor_progress(&ctx, &args).await.unwrap();
        assert!(args.patch.borrow().is_empty());
        assert!(fake.requests().is_empty());
    }

    #[tokio::test]
    async fn a_stale_callback_clears_the_fenced_patch_and_returns() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        // The live parent is a same-name replacement: the fence read must
        // abandon the tick before any JobSet work.
        let mut replacement = parent_body();
        replacement["metadata"]["uid"] = json!("replacement-uid");
        insert_parent(&fake, replacement);
        let (ctx, _root) = context(fake.client(), clock);
        let args = args(&ctx, parent_body());
        monitor_progress(&ctx, &args).await.unwrap();
        assert!(
            args.patch.borrow().is_empty(),
            "the fence resourceVersion must not reach the merge patch"
        );
        assert_eq!(
            fake.requests()
                .iter()
                .filter(|request| request.method != "GET")
                .count(),
            0,
            "a stale callback has no write side effects"
        );
    }

    #[tokio::test]
    async fn a_transient_tick_error_clears_the_patch_and_retries_at_10s() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        // The JobSet read fails: the boundary converts to the persistence retry.
        fake.reply(
            Some("GET"),
            Some("/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench-prod/jobsets/aiperf-benchmark"),
            503,
            json!({"kind": "Status", "code": 503, "reason": "ServiceUnavailable"}),
        );
        let (ctx, _root) = context(fake.client(), clock);
        let args = args(&ctx, parent_body());
        let error = monitor_progress(&ctx, &args)
            .await
            .expect_err("transient retry");
        match error {
            HandlerError::Temporary {
                delay: Some(delay), ..
            } => assert_eq!(delay, Duration::from_secs(10)),
            other => panic!("expected a 10s TemporaryError, got {other:?}"),
        }
        assert!(
            args.patch.borrow().is_empty(),
            "the fence and any partial status writes are dropped"
        );
    }

    #[tokio::test]
    async fn a_tick_raised_temporary_error_keeps_its_delay_and_clears_the_patch() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        insert_jobset(&fake, owned_jobset());
        // The timeout's JobSet delete is refused: the identity retry (15 s
        // state delay) propagates through the boundary intact.
        fake.reply(
            Some("DELETE"),
            Some("/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench-prod/jobsets/aiperf-benchmark"),
            503,
            json!({"kind": "Status", "code": 503, "reason": "ServiceUnavailable"}),
        );
        let (ctx, _root) = context(fake.client(), clock);
        let mut body = parent_body();
        body["status"]["startTime"] = json!("2020-01-01T00:00:00Z");
        body["spec"] = json!({"timeoutSeconds": 1});
        let args = args(&ctx, body);
        let error = monitor_progress(&ctx, &args).await.expect_err("retry");
        match error {
            HandlerError::Temporary {
                delay: Some(delay), ..
            } => assert_eq!(delay, Duration::from_secs(15)),
            other => panic!("expected the 15s state retry, got {other:?}"),
        }
        assert!(args.patch.borrow().is_empty());
    }

    #[tokio::test]
    async fn an_unexpected_tick_error_clears_the_patch_and_propagates() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        insert_jobset(&fake, owned_jobset());
        let (ctx, _root) = context(fake.client(), clock);
        let mut body = parent_body();
        // A non-integer generation fails `int(generation)` in Python; here it
        // fails the observedGeneration stamp the same way.
        body["metadata"]["generation"] = json!("not-a-number");
        let args = args(&ctx, body);
        let error = monitor_progress(&ctx, &args).await.expect_err("unexpected");
        assert!(matches!(error, HandlerError::Unexpected { .. }));
        assert!(args.patch.borrow().is_empty());
    }

    #[tokio::test]
    async fn a_successful_tick_clears_the_fence_and_stamps_observed_generation() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        insert_jobset(&fake, owned_jobset());
        let (ctx, _root) = context(fake.client(), clock);
        let args = args(&ctx, parent_body());
        monitor_progress(&ctx, &args).await.unwrap();
        let patch = args.patch.borrow();
        assert!(
            patch.overlay["metadata"].get("resourceVersion").is_none(),
            "the fence must not survive the tick: {:?}",
            patch.overlay
        );
        assert_eq!(
            patch.overlay["status"]["observedGeneration"],
            json!(7),
            "a non-terminal tick acknowledges the spec"
        );
    }

    #[tokio::test]
    async fn a_terminal_tick_does_not_stamp_observed_generation() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        // The JobSet reports a fatal controller failure.
        let mut jobset = owned_jobset();
        jobset["status"] = json!({
            "conditions": [{"type": "Failed", "status": "True", "message": "controller crashed"}],
            "replicatedJobsStatus": [{"name": "controller", "failed": 1}],
        });
        insert_jobset(&fake, jobset);
        let (ctx, _root) = context(fake.client(), clock);
        let args = args(&ctx, parent_body());
        monitor_progress(&ctx, &args).await.unwrap();
        let patch = args.patch.borrow();
        assert_eq!(patch.overlay["status"]["phase"], json!("Failed"));
        assert_eq!(
            patch.overlay["status"]["error"],
            json!("controller crashed")
        );
        assert_eq!(patch.overlay["status"]["currentPhase"], Value::Null);
        assert_eq!(patch.overlay["status"]["subPhase"], Value::Null);
        assert!(
            patch.overlay["status"].get("observedGeneration").is_none(),
            "a Failed tick must not signal spec acceptance"
        );
        assert!(patch.overlay["metadata"].get("resourceVersion").is_none());
    }

    // -----------------------------------------------------------------
    // The missing-JobSet reconcile
    // -----------------------------------------------------------------

    /// A zero settle delay so the fresh read needs no clock advance; the
    /// default 2 s wait has its own driving test.
    fn no_settle_context(
        client: kube::Client,
        clock: EngineClock,
    ) -> (HandlerContext, tempfile::TempDir) {
        let env: BTreeMap<String, String> = [(
            "AIPERF_OPERATOR_MONITOR_MISSING_JOBSET_SETTLE_DELAY_SECONDS".to_owned(),
            "0".to_owned(),
        )]
        .into_iter()
        .collect();
        context_with(client, clock, &env)
    }

    #[tokio::test]
    async fn missing_jobset_short_circuits_on_a_terminal_cached_phase() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = no_settle_context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = reconcile_missing_jobset(
            &ctx,
            &parent_body(),
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Completed")),
            &mut staged,
        )
        .await;
        assert!(handled);
        assert!(staged.is_empty());
        assert!(
            fake.requests().is_empty(),
            "no fresh read for a terminal CR"
        );
    }

    #[tokio::test]
    async fn missing_jobset_short_circuits_on_a_live_claim_without_a_read() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = no_settle_context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let mut body = parent_body();
        body["metadata"]["annotations"] =
            json!({"aiperf.nvidia.com/completion-claimed": stamp(0.0)});
        let handled = reconcile_missing_jobset(
            &ctx,
            &body,
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            &mut staged,
        )
        .await;
        assert!(handled);
        assert!(staged.is_empty());
        assert!(
            fake.requests().is_empty(),
            "the claim alone is sufficient evidence; no fresh read"
        );
    }

    #[tokio::test]
    async fn missing_jobset_short_circuits_when_the_fresh_read_is_terminal() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let mut fresh = parent_body();
        fresh["status"]["phase"] = json!("Completed");
        insert_parent(&fake, fresh);
        let (ctx, _root) = no_settle_context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = reconcile_missing_jobset(
            &ctx,
            &parent_body(),
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            &mut staged,
        )
        .await;
        assert!(handled);
        assert!(staged.is_empty());
    }

    #[tokio::test]
    async fn missing_jobset_short_circuits_on_a_fresh_claim_annotation() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        // A peer operator pod stamped the claim between the snapshot and the
        // fresh read; the fresh phase may still be non-terminal.
        let mut fresh = parent_body();
        fresh["metadata"]["annotations"] =
            json!({"aiperf.nvidia.com/completion-claimed": stamp(0.0)});
        insert_parent(&fake, fresh);
        let (ctx, _root) = no_settle_context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = reconcile_missing_jobset(
            &ctx,
            &parent_body(),
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            &mut staged,
        )
        .await;
        assert!(handled);
        assert!(staged.is_empty());
    }

    #[test]
    fn missing_jobset_defers_when_the_fresh_read_fails() {
        run_local(async {
            let (sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            // The default 2 s settle applies; the read then 503s.
            fake.reply(
                Some("GET"),
                Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark"),
                503,
                json!({"kind": "Status", "code": 503, "reason": "ServiceUnavailable"}),
            );
            let (ctx, _root) = context(fake.client(), clock);
            let mut staged = StagedStatus::new(None);
            let pending = tokio::task::spawn_local({
                let ctx = ctx.clone();
                async move {
                    reconcile_missing_jobset(
                        &ctx,
                        &parent_body(),
                        "bench-prod",
                        "benchmark",
                        "aiperf-benchmark",
                        Some(&json!("Running")),
                        &mut staged,
                    )
                    .await
                }
            });
            settle().await;
            assert!(
                fake.requests().is_empty(),
                "the settle delay gates the fresh read"
            );
            sim_clock.advance_to(sim_clock.now_ns() + 2_000_000_000);
            settle().await;
            // The staged map moved into the task; drive it to completion.
            let handled = pending.await.expect("task");
            assert!(handled, "a fresh-read failure defers, never stamps FAILED");
        });
    }

    #[tokio::test]
    async fn missing_jobset_stamps_failed_for_a_genuine_orphan() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        let (ctx, _root) = no_settle_context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = reconcile_missing_jobset(
            &ctx,
            &parent_body(),
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            &mut staged,
        )
        .await;
        assert!(!handled, "the caller proceeds past the stamp");
        assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
        assert_eq!(
            staged.staged().get("error"),
            Some(&json!("JobSet not found"))
        );
        assert_eq!(staged.staged().get("completionTime"), Some(&json!(EPOCH)));
    }

    #[tokio::test]
    async fn missing_jobset_ignores_a_stale_or_forged_claim() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        let (ctx, _root) = no_settle_context(fake.client(), clock);
        // Past the trust window.
        let mut stale = parent_body();
        stale["metadata"]["annotations"] = json!({
            "aiperf.nvidia.com/completion-claimed": stamp(
                ctx.config().completion_claim_trust_window_seconds + 60.0
            )
        });
        let mut staged = StagedStatus::new(None);
        let handled = reconcile_missing_jobset(
            &ctx,
            &stale,
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            &mut staged,
        )
        .await;
        assert!(!handled);
        assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));

        // An unparsable claim carries no verifiable evidence.
        let mut forged = parent_body();
        forged["metadata"]["annotations"] = json!({"aiperf.nvidia.com/completion-claimed": "yes"});
        let mut staged = StagedStatus::new(None);
        let handled = reconcile_missing_jobset(
            &ctx,
            &forged,
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            &mut staged,
        )
        .await;
        assert!(!handled);
        assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
    }

    #[tokio::test]
    async fn missing_jobset_skips_a_replaced_parent() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let mut fresh = parent_body();
        fresh["metadata"]["uid"] = json!("replacement-uid");
        insert_parent(&fake, fresh);
        let (ctx, _root) = no_settle_context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let handled = reconcile_missing_jobset(
            &ctx,
            &parent_body(),
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            &mut staged,
        )
        .await;
        assert!(handled, "a same-name replacement is not ours to fail");
        assert!(staged.is_empty());
    }

    // -----------------------------------------------------------------
    // The JobSet fetch and terminal-condition handling
    // -----------------------------------------------------------------

    #[tokio::test]
    async fn fetch_jobset_returns_the_body_verbatim() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_jobset(&fake, owned_jobset());
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let body = parent_body();
        let jobset = fetch_jobset_or_reconcile(
            &ctx,
            &body,
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            "bench-prod/benchmark@job-uid",
            &mut staged,
        )
        .await
        .unwrap()
        .expect("the JobSet");
        assert_eq!(jobset["metadata"]["uid"], json!("jobset-uid"));
    }

    #[tokio::test]
    async fn fetch_jobset_404_with_a_live_claim_stamps_nothing() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        let (ctx, _root) = no_settle_context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let mut body = parent_body();
        body["metadata"]["annotations"] =
            json!({"aiperf.nvidia.com/completion-claimed": stamp(0.0)});
        let result = fetch_jobset_or_reconcile(
            &ctx,
            &body,
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            "bench-prod/benchmark@job-uid",
            &mut staged,
        )
        .await
        .unwrap();
        assert!(result.is_none());
        assert!(staged.is_empty());
    }

    #[tokio::test]
    async fn fetch_jobset_404_closes_the_progress_client() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        let (ctx, _root) = no_settle_context(fake.client(), clock);
        let closed = Rc::new(RefCell::new(Vec::new()));
        let _guard = install_closed_keys(closed.clone());
        let mut staged = StagedStatus::new(None);
        let result = fetch_jobset_or_reconcile(
            &ctx,
            &parent_body(),
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            "bench-prod/benchmark@job-uid",
            &mut staged,
        )
        .await
        .unwrap();
        assert!(result.is_none());
        assert_eq!(
            closed.borrow().as_slice(),
            &["bench-prod/benchmark@job-uid".to_owned()],
            "the missing-JobSet reconcile closes the job's cached progress client"
        );
    }

    #[tokio::test]
    async fn fetch_jobset_rejects_a_replacement_owner_without_a_patch() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let mut foreign = owned_jobset();
        foreign["metadata"]["ownerReferences"][0]["uid"] = json!("replacement-job-uid");
        insert_jobset(&fake, foreign);
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let result = fetch_jobset_or_reconcile(
            &ctx,
            &parent_body(),
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            "bench-prod/benchmark@job-uid",
            &mut staged,
        )
        .await
        .unwrap();
        assert!(result.is_none());
        assert!(staged.is_empty());
    }

    #[tokio::test]
    async fn fetch_jobset_propagates_a_non_404_api_error() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        fake.reply(
            Some("GET"),
            Some("/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench-prod/jobsets/aiperf-benchmark"),
            500,
            json!({"kind": "Status", "code": 500, "reason": "InternalError"}),
        );
        let (ctx, _root) = context(fake.client(), clock);
        let mut staged = StagedStatus::new(None);
        let result = fetch_jobset_or_reconcile(
            &ctx,
            &parent_body(),
            "bench-prod",
            "benchmark",
            "aiperf-benchmark",
            Some(&json!("Running")),
            "bench-prod/benchmark@job-uid",
            &mut staged,
        )
        .await;
        assert!(matches!(result, Err(TickError::Transient(_))));
    }

    #[tokio::test]
    async fn jobset_completed_condition_is_never_completion_evidence() {
        let mut staged = StagedStatus::new(None);
        let handled = handle_jobset_terminal_condition(
            &EventSink::detached(),
            &parent_body(),
            &json!({"conditions": [{"type": "Completed", "status": "True"}]}),
            "benchmark",
            "bench-prod/benchmark@job-uid",
            &mut staged,
            EPOCH,
            None,
        )
        .await;
        assert!(!handled);
        assert!(staged.is_empty());

        // Non-True conditions never drive a transition.
        let mut staged = StagedStatus::new(None);
        let handled = handle_jobset_terminal_condition(
            &EventSink::detached(),
            &parent_body(),
            &json!({"conditions": [
                {"type": "Completed", "status": "False"},
                {"type": "Failed", "status": "Unknown"},
            ]}),
            "benchmark",
            "bench-prod/benchmark@job-uid",
            &mut staged,
            EPOCH,
            None,
        )
        .await;
        assert!(!handled);
        assert!(staged.is_empty());
    }

    #[tokio::test]
    async fn jobset_failed_condition_classifier_outcomes() {
        // A controller failure is fatal regardless of the workers.
        let mut staged = StagedStatus::new(None);
        let handled = handle_jobset_terminal_condition(
            &EventSink::detached(),
            &parent_body(),
            &json!({
                "conditions": [{"type": "Failed", "status": "True", "message": "controller crashed"}],
                "replicatedJobsStatus": [
                    {"name": "controller", "failed": 1},
                    {"name": "workers", "failed": 0},
                ],
            }),
            "benchmark",
            "bench-prod/benchmark@job-uid",
            &mut staged,
            EPOCH,
            None,
        )
        .await;
        assert!(handled);
        assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
        assert_eq!(
            staged.staged().get("error"),
            Some(&json!("controller crashed"))
        );

        // A workers-only failure with a live controller is non-fatal.
        let mut staged = StagedStatus::new(None);
        let handled = handle_jobset_terminal_condition(
            &EventSink::detached(),
            &parent_body(),
            &json!({
                "conditions": [{"type": "Failed", "status": "True", "message": "worker pod failed"}],
                "replicatedJobsStatus": [
                    {"name": "controller", "failed": 0, "active": 1, "succeeded": 0},
                    {"name": "workers", "failed": 1},
                ],
            }),
            "benchmark",
            "bench-prod/benchmark@job-uid",
            &mut staged,
            EPOCH,
            None,
        )
        .await;
        assert!(!handled);
        assert!(staged.is_empty());

        // The JobSet cascade killed the controller after the worker failure:
        // unrecoverable regardless of the failure scope.
        let mut staged = StagedStatus::new(None);
        let handled = handle_jobset_terminal_condition(
            &EventSink::detached(),
            &parent_body(),
            &json!({
                "conditions": [{"type": "Failed", "status": "True", "message": "worker pod failed"}],
                "replicatedJobsStatus": [
                    {"name": "controller", "failed": 0, "active": 0, "succeeded": 0},
                    {"name": "workers", "failed": 1},
                ],
            }),
            "benchmark",
            "bench-prod/benchmark@job-uid",
            &mut staged,
            EPOCH,
            None,
        )
        .await;
        assert!(handled);
        assert_eq!(
            staged.staged().get("error"),
            Some(&json!(
                "Controller terminated after worker failure (JobSet cascade): worker pod failed"
            ))
        );
    }

    // -----------------------------------------------------------------
    // The orphan-claim gate's JobSet evidence
    // -----------------------------------------------------------------

    #[tokio::test]
    async fn jobset_terminal_condition_evidence_matrix() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);

        // A deleted JobSet (404) signals successful completion-then-cleanup.
        assert!(jobset_has_terminal_condition(&ctx, "bench-prod", "aiperf-benchmark", None).await);

        // Terminal conditions are evidence; a running JobSet is not.
        let mut jobset = owned_jobset();
        jobset["status"]["conditions"] = json!([
            {"type": "Completed", "status": "True"},
            {"type": "Suspended", "status": "False"},
        ]);
        insert_jobset(&fake, jobset);
        assert!(jobset_has_terminal_condition(&ctx, "bench-prod", "aiperf-benchmark", None).await);

        let mut jobset = owned_jobset();
        jobset["status"]["conditions"] = json!([{"type": "Failed", "status": "True"}]);
        insert_jobset(&fake, jobset);
        assert!(jobset_has_terminal_condition(&ctx, "bench-prod", "aiperf-benchmark", None).await);

        insert_jobset(&fake, owned_jobset());
        assert!(!jobset_has_terminal_condition(&ctx, "bench-prod", "aiperf-benchmark", None).await);

        // An apiserver hiccup falls through to "no evidence yet".
        fake.reply(
            Some("GET"),
            Some("/apis/jobset.x-k8s.io/v1alpha2/namespaces/bench-prod/jobsets/aiperf-benchmark"),
            500,
            json!({"kind": "Status", "code": 500, "reason": "InternalError"}),
        );
        assert!(!jobset_has_terminal_condition(&ctx, "bench-prod", "aiperf-benchmark", None).await);
    }

    // -----------------------------------------------------------------
    // The watchdog gates
    // -----------------------------------------------------------------

    #[test]
    fn controller_heartbeat_freshness_includes_the_expiry_boundary() {
        for (age_ns, expected_fresh) in [
            (16_000_000_000_i64, true),
            (17_000_000_000_i64, true),
            (17_000_001_000_i64, false),
            (18_000_000_000_i64, false),
        ] {
            let heartbeat =
                timestamp::format_timestamp(DateTime::from_timestamp_nanos(EPOCH_NS - age_ns));
            let body = json!({
                "metadata": {
                    "annotations": {
                        "aiperf.nvidia.com/controller-heartbeat": heartbeat,
                    },
                },
            });
            assert_eq!(
                controller_heartbeat_is_fresh(
                    &body,
                    &json!({}),
                    DateTime::from_timestamp_nanos(EPOCH_NS),
                    17.0,
                ),
                expected_fresh,
                "heartbeat age {age_ns} ns at a 17 s expiry"
            );
        }
    }

    #[tokio::test]
    async fn a_fresh_heartbeat_keeps_the_tick_a_cached_body_no_op() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let mut body = parent_body();
        body["metadata"]["annotations"] =
            json!({"aiperf.nvidia.com/controller-heartbeat": stamp(1.0)});
        let args = args(&ctx, body);
        let patch = args.patch.clone();
        heartbeat_watchdog(&ctx, args).await.unwrap();
        assert!(
            patch.borrow().is_empty(),
            "a healthy heartbeat tick stages nothing"
        );
        assert!(
            fake.requests().is_empty(),
            "a healthy heartbeat tick touches no cluster state"
        );
    }

    #[tokio::test]
    async fn a_stale_heartbeat_invokes_the_recovery_engine() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        insert_jobset(&fake, owned_jobset());
        let (ctx, _root) = context(fake.client(), clock);
        let mut body = parent_body();
        body["metadata"]["annotations"] =
            json!({"aiperf.nvidia.com/controller-heartbeat": stamp(120.0)});
        let args = args(&ctx, body);
        heartbeat_watchdog(&ctx, args).await.unwrap();
        assert!(
            fake.requests()
                .iter()
                .any(|request| request.method == "GET" && request.path.contains("/jobsets/")),
            "an expired heartbeat hands the CR to monitor_progress"
        );
    }

    #[tokio::test]
    async fn a_due_timeout_invokes_recovery_even_with_a_fresh_heartbeat() {
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        insert_jobset(&fake, owned_jobset());
        let (ctx, _root) = context(fake.client(), clock);
        let mut body = parent_body();
        body["metadata"]["annotations"] =
            json!({"aiperf.nvidia.com/controller-heartbeat": stamp(1.0)});
        body["spec"]["timeoutSeconds"] = json!(1);
        body["status"]["startTime"] = json!("2020-01-01T00:00:00Z");
        let args = args(&ctx, body);
        let patch_cell = args.patch.clone();
        heartbeat_watchdog(&ctx, args).await.unwrap();
        let patch = patch_cell.borrow();
        assert_eq!(patch.overlay["status"]["phase"], json!("Failed"));
    }

    #[tokio::test]
    async fn an_orphaned_completion_claim_invokes_recovery_even_with_a_fresh_heartbeat() {
        // The claim is stamped before `handle_completion` runs, so an
        // operator crash in that window strands the CR non-terminal — the
        // exact scenario the orphan-claim recovery exists for.
        // The freshness gate must not suppress the recovery tick: wherever
        // a heartbeat producer exists, the live controller would keep the
        // heartbeat fresh for the whole stall.
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        insert_parent(&fake, parent_body());
        insert_jobset(&fake, owned_jobset());
        let (ctx, _root) = context(fake.client(), clock);
        let mut body = parent_body();
        body["metadata"]["annotations"] = json!({
            "aiperf.nvidia.com/controller-heartbeat": stamp(1.0),
            "aiperf.nvidia.com/completion-claimed": stamp(0.0),
        });
        let args = args(&ctx, body);
        heartbeat_watchdog(&ctx, args).await.unwrap();
        assert!(
            fake.requests()
                .iter()
                .any(|request| request.method == "GET" && request.path.contains("/jobsets/")),
            "an unresolved completion claim hands the CR to monitor_progress \
             despite the fresh heartbeat"
        );
    }

    #[tokio::test]
    async fn a_claim_resolved_in_this_process_keeps_the_fresh_heartbeat_tick_a_no_op() {
        // The bypass must never re-drive a completion this process already
        // resolved (a won claim mid-drain, or a lost race): that would
        // double-fetch results.
        let (_sim_clock, clock) = sim("a");
        let fake = FakeKube::start().await;
        let (ctx, _root) = context(fake.client(), clock);
        let mut body = parent_body();
        body["metadata"]["annotations"] = json!({
            "aiperf.nvidia.com/controller-heartbeat": stamp(1.0),
            "aiperf.nvidia.com/completion-claimed": stamp(0.0),
        });
        completion::mark_shutdown_sent("bench-prod/benchmark@job-uid");
        let args = args(&ctx, body);
        let patch = args.patch.clone();
        heartbeat_watchdog(&ctx, args).await.unwrap();
        completion::clear_claim_state("bench-prod/benchmark@job-uid");
        assert!(
            patch.borrow().is_empty(),
            "a resolved claim keeps the healthy tick a cached-body no-op"
        );
        assert!(
            fake.requests().is_empty(),
            "a resolved claim touches no cluster state"
        );
    }

    // -----------------------------------------------------------------
    // The watch-driven golden patches
    // -----------------------------------------------------------------

    use std::collections::VecDeque;

    /// A scripted fetch-seam client for the recovery flows.
    struct FakeFetchClient {
        metrics: Option<Result<Option<Value>, String>>,
        metrics_calls: Rc<RefCell<usize>>,
        progress: RefCell<VecDeque<Result<Value, String>>>,
        before_progress: Option<Box<dyn Fn()>>,
        lists: RefCell<VecDeque<Result<Option<Vec<Value>>, String>>>,
        downloads: RefCell<VecDeque<Result<Vec<String>, String>>>,
        shutdown_calls: Rc<RefCell<usize>>,
        /// None scripts a hung acknowledgement; Some returns that delivery verdict.
        shutdown_response: Option<bool>,
        before_shutdown: Option<Box<dyn Fn()>>,
        download_calls: Rc<RefCell<usize>>,
        list_calls: Rc<RefCell<usize>>,
        /// Files `download_all_results` materializes into the destination.
        written: Vec<(String, Vec<u8>)>,
        /// Runs at the start of each `download_all_results` call.
        before_download: Option<Box<dyn Fn()>>,
    }

    impl Default for FakeFetchClient {
        fn default() -> Self {
            Self {
                metrics: None,
                metrics_calls: Rc::new(RefCell::new(0)),
                progress: RefCell::new(VecDeque::new()),
                before_progress: None,
                lists: RefCell::new(VecDeque::new()),
                downloads: RefCell::new(VecDeque::new()),
                shutdown_calls: Rc::new(RefCell::new(0)),
                shutdown_response: Some(true),
                before_shutdown: None,
                download_calls: Rc::new(RefCell::new(0)),
                list_calls: Rc::new(RefCell::new(0)),
                written: Vec::new(),
                before_download: None,
            }
        }
    }

    impl crate::operator::engine::fetch_client::ResultsFetchClient for FakeFetchClient {
        fn get_metrics<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<
            Box<
                dyn Future<
                        Output = Result<
                            Option<Value>,
                            crate::operator::engine::fetch_client::FetchError,
                        >,
                    > + 'a,
            >,
        > {
            *self.metrics_calls.borrow_mut() += 1;
            let metrics = self.metrics.clone();
            Box::pin(async move {
                metrics.unwrap_or_else(|| Ok(Some(
                    json!({"metrics": {"request_throughput": {"avg": 1.0, "unit": "req/s"}}}),
                ))).map_err(crate::operator::engine::fetch_client::FetchError::other)
            })
        }

        fn download_all_results<'a>(
            &'a self,
            _host: &'a str,
            dest_dir: &'a Path,
        ) -> Pin<
            Box<
                dyn Future<
                        Output = Result<
                            Vec<String>,
                            crate::operator::engine::fetch_client::FetchError,
                        >,
                    > + 'a,
            >,
        > {
            *self.download_calls.borrow_mut() += 1;
            if let Some(callback) = &self.before_download {
                callback();
            }
            let scripted = self.downloads.borrow_mut().pop_front();
            let written = self.written.clone();
            let dest_dir = dest_dir.to_path_buf();
            Box::pin(async move {
                if let Some(scripted) = scripted {
                    return scripted
                        .map_err(crate::operator::engine::fetch_client::FetchError::from);
                }
                std::fs::create_dir_all(&dest_dir).expect("mkdir");
                let mut names = Vec::new();
                for (name, bytes) in written {
                    std::fs::write(dest_dir.join(&name), &bytes).expect("write");
                    names.push(name);
                }
                Ok(names)
            })
        }

        fn get_progress<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<
            Box<
                dyn Future<
                        Output = Result<Value, crate::operator::engine::fetch_client::FetchError>,
                    > + 'a,
            >,
        > {
            if let Some(before_progress) = &self.before_progress {
                before_progress();
            }
            let scripted = self.progress.borrow_mut().pop_front();
            Box::pin(async move {
                scripted
                    .unwrap_or_else(|| Ok(json!({"connection_error": "unreachable"})))
                    .map_err(crate::operator::engine::fetch_client::FetchError::from)
            })
        }

        fn send_shutdown<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<
            Box<
                dyn Future<Output = Result<bool, crate::operator::engine::fetch_client::FetchError>>
                    + 'a,
            >,
        > {
            *self.shutdown_calls.borrow_mut() += 1;
            if let Some(callback) = &self.before_shutdown {
                callback();
            }
            let response = self.shutdown_response;
            Box::pin(async move {
                match response {
                    Some(response) => Ok(response),
                    None => std::future::pending().await,
                }
            })
        }

        fn get_results_list<'a>(
            &'a self,
            _host: &'a str,
        ) -> Pin<
            Box<
                dyn Future<
                        Output = Result<
                            Option<Vec<Value>>,
                            crate::operator::engine::fetch_client::FetchError,
                        >,
                    > + 'a,
            >,
        > {
            *self.list_calls.borrow_mut() += 1;
            let scripted = self.lists.borrow_mut().pop_front();
            Box::pin(async move {
                scripted
                    .unwrap_or(Ok(None))
                    .map_err(crate::operator::engine::fetch_client::FetchError::from)
            })
        }
    }

    /// A scripted fetch-seam cache recording acquire/release/close.
    struct FakeFetchClients {
        client: Rc<FakeFetchClient>,
        closes: Rc<RefCell<Vec<String>>>,
    }

    impl crate::operator::engine::fetch_client::ResultsFetchClients for FakeFetchClients {
        fn acquire<'a>(
            &'a self,
            _key: &'a str,
        ) -> Pin<
            Box<
                dyn Future<
                        Output = Rc<dyn crate::operator::engine::fetch_client::ResultsFetchClient>,
                    > + 'a,
            >,
        > {
            let client: Rc<dyn crate::operator::engine::fetch_client::ResultsFetchClient> =
                self.client.clone();
            Box::pin(async move { client })
        }

        fn release<'a>(&'a self, _key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
            Box::pin(async {})
        }

        fn sidecar_client(
            &self,
        ) -> Rc<dyn crate::operator::engine::fetch_client::ResultsFetchClient> {
            let client: Rc<dyn crate::operator::engine::fetch_client::ResultsFetchClient> =
                self.client.clone();
            client
        }

        fn close<'a>(&'a self, key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
            self.closes.borrow_mut().push(key.to_owned());
            Box::pin(async {})
        }
    }

    fn install_fake_clients(client: FakeFetchClient) -> Rc<RefCell<Vec<String>>> {
        let closes = Rc::new(RefCell::new(Vec::new()));
        crate::operator::engine::fetch_client::install_fetch_clients(Rc::new(FakeFetchClients {
            client: Rc::new(client),
            closes: closes.clone(),
        }));
        closes
    }

    fn uninstall_clients() {
        crate::operator::engine::fetch_client::uninstall_fetch_clients();
    }

    #[test]
    fn non_terminal_monitor_tick_populates_live_metrics_and_curated_summary() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            // A pre-cutover controller's stale snapshot must be removed by the tick.
            let mut body = parent_body();
            body["status"]["serverMetrics"] = json!({"request_throughput": {"avg": 9.0}});
            insert_parent(&fake, body.clone());
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock);
            let metrics = json!({"metrics": {
                "request_throughput": {"unit": "req/s", "series": [{"stats": {"avg": 1.2345}}]},
                "not_in_summary": {"series": [{"stats": {"value": 7}}]}
            }});
            let client = FakeFetchClient {
                metrics: Some(Ok(Some(metrics))),
                progress: RefCell::new(VecDeque::from([Ok(json!({
                    "system_state": "ready",
                    "workers": {"ready": 20, "total": 20, "dispatchable": 20,
                        "router_connected": 20, "ready_record_processors": 2,
                        "declared_record_processors": 2, "ready_pods": 2, "total_pods": 2,
                        "degraded_pods": 0},
                    "phases": {
                        "profiling": {"phase": "profiling", "start_ns": EPOCH_NS - 1_000_000_000,
                            "total_expected_requests": 100, "requests_sent": 12, "requests_completed": 10,
                            "requests_per_second": 9.876}
                    }
                }))])),
                ..Default::default()
            };
            let calls = client.metrics_calls.clone();
            install_fake_clients(client);
            // The watched object's body carries the stale value too: the tick
            // stages the removal from the object it is reconciling.
            let args = args(&ctx, body);
            monitor_progress(&ctx, &args).await.unwrap();
            let patch = serde_json::to_value(
                aiperfjobs_api(&ctx, "bench-prod")
                    .get("benchmark")
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(*calls.borrow(), 1);
            assert_eq!(
                patch["status"]["liveMetrics"]["metrics"],
                json!({
                    "request_throughput": {"avg": 1.2345, "unit": "req/s"},
                    "not_in_summary": {"avg": 7}
                })
            );
            assert_eq!(
                patch["status"]["liveSummary"],
                json!({
                    "request_throughput": {"avg": 1.23, "unit": "req/s"}
                })
            );
            assert_eq!(patch["status"]["summary"], patch["status"]["liveSummary"]);
            assert_eq!(patch["status"]["subPhase"], "profiling");
            // The native controller does not produce `status.serverMetrics`:
            // the CRD field and the dashboard's non-WebSocket fallback reader
            // have no native writer, so a live tick must leave the key absent
            // instead of republishing a projection the native controller never
            // produces. The parent body seeded a stale value above, so this
            // also proves the tick removes one already present.
            assert!(patch["status"].get("serverMetrics").is_none());
            assert_eq!(patch["status"]["workers"]["total"], 20);
            assert_eq!(patch["status"]["workers"]["ready"], 20);
            assert_eq!(patch["status"]["workers"]["totalPods"], 2);
            assert_eq!(patch["status"]["workers"]["readyPods"], 2);
            assert!(patch["status"].get("results").is_none());
            assert_eq!(patch["status"]["requestsCompleted"], 10);
            assert_eq!(patch["status"]["requestsTotal"], 100);
            assert_eq!(patch["status"]["requestsPerSecond"], 9.88);
            assert_eq!(patch["status"]["currentPhase"], "profiling");
            assert_eq!(
                patch["status"]["phases"]["profiling"]["requestsCompleted"],
                10
            );
            uninstall_clients();
        });
    }

    /// A started phase that has sent nothing yet (a time-based or agentic
    /// phase with no request budget) is still the run's current phase: the
    /// oracle's controller push keeps it (`build_phase_progress(allow_empty)`)
    /// so `status.currentPhase` always names a key of `status.phases`.
    #[test]
    fn non_terminal_monitor_tick_names_a_started_idle_phase_as_current() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let body = parent_body();
            insert_parent(&fake, body.clone());
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock);
            let client = FakeFetchClient {
                progress: RefCell::new(VecDeque::from([Ok(json!({
                    "system_state": "profiling",
                    "workers": {"ready": 0, "total": 0, "dispatchable": 0,
                        "router_connected": 0, "ready_record_processors": 0,
                        "declared_record_processors": 0, "ready_pods": 0, "total_pods": 0,
                        "degraded_pods": 0},
                    "phases": {
                        "profiling": {"phase": "profiling", "phase_name": "profiling",
                            "phase_kind": "profiling", "start_ns": EPOCH_NS - 1_000_000_000}
                    }
                }))])),
                ..Default::default()
            };
            install_fake_clients(client);
            let args = args(&ctx, body);
            monitor_progress(&ctx, &args).await.unwrap();
            let patch = serde_json::to_value(
                aiperfjobs_api(&ctx, "bench-prod")
                    .get("benchmark")
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(patch["status"]["currentPhase"], "profiling", "{patch}");
            assert!(
                patch["status"]["phases"].get("profiling").is_some(),
                "currentPhase must name a key of status.phases: {patch}"
            );
            uninstall_clients();
        });
    }

    /// The oracle controller mirrored five progress annotations onto the
    /// JobSet and the AIPerfJob (`progress-phase`, `-percent`, `-requests`,
    /// `-status` and `system-state`). Native code declares the vocabulary but
    /// nothing produces them; the operator's tick, which already reads
    /// `/api/progress`, is the producer.
    #[test]
    fn non_terminal_monitor_tick_mirrors_progress_annotations_onto_jobset_and_cr() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let body = parent_body();
            insert_parent(&fake, body.clone());
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock);
            let client = FakeFetchClient {
                progress: RefCell::new(VecDeque::from([Ok(json!({
                    "system_state": "profiling",
                    "workers": {"ready": 0, "total": 0, "dispatchable": 0,
                        "router_connected": 0, "ready_record_processors": 0,
                        "declared_record_processors": 0, "ready_pods": 0, "total_pods": 0,
                        "degraded_pods": 0},
                    "phases": {
                        "profiling": {"phase": "profiling", "phase_name": "profiling",
                            "phase_kind": "profiling", "start_ns": EPOCH_NS - 1_000_000_000,
                            "total_expected_requests": 100, "requests_sent": 12,
                            "requests_completed": 10}
                    }
                }))])),
                ..Default::default()
            };
            install_fake_clients(client);
            let args = args(&ctx, body);
            monitor_progress(&ctx, &args).await.unwrap();
            let bodies_for = |matches: &dyn Fn(&str) -> bool| -> String {
                fake.requests()
                    .into_iter()
                    .filter(|request| {
                        request.method == "PATCH"
                            && matches(request.path.split('?').next().unwrap_or(""))
                    })
                    .map(|request| request.body.to_string())
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            let jobset = bodies_for(&|path: &str| path.contains("/aiperf-benchmark"));
            let cr = bodies_for(&|path: &str| path.ends_with("/benchmark"));
            for (object, patched) in [("JobSet", &jobset), ("AIPerfJob", &cr)] {
                for key in [
                    "progress-phase",
                    "progress-percent",
                    "progress-requests",
                    "progress-status",
                    "system-state",
                ] {
                    assert!(
                        patched.contains(key),
                        "{object} carries the {key} annotation: {patched}"
                    );
                }
                // phase name, percent, completed/total, status, system state.
                for value in ["\"profiling\"", "\"10.0\"", "\"10/100\"", "\"running\""] {
                    assert!(patched.contains(value), "{object} value {value}: {patched}");
                }
            }
            uninstall_clients();
        });
    }

    /// Progress annotations are written only when they changed, only the
    /// changed keys, and always fenced on the observed incarnation's UID; a
    /// body without an annotation map binds the map creation to its version.
    #[test]
    fn progress_annotation_patch_is_uid_fenced_and_skipped_when_unchanged() {
        let desired: Map<String, Value> = serde_json::from_value(json!({
            "aiperf.nvidia.com/progress-status": "running",
            "aiperf.nvidia.com/system-state": "profiling",
        }))
        .unwrap();
        let ops = |body: Value| {
            progress_annotation_ops(&body, &desired)
                .map(|patch| serde_json::to_value(patch).unwrap())
        };

        let unchanged = json!({"metadata": {"uid": "u", "resourceVersion": "7", "annotations": {
            "aiperf.nvidia.com/progress-status": "running",
            "aiperf.nvidia.com/system-state": "profiling",
            "user": "kept",
        }}});
        assert_eq!(ops(unchanged), None, "an unchanged tick writes nothing");

        let partial = json!({"metadata": {"uid": "u", "resourceVersion": "7", "annotations": {
            "aiperf.nvidia.com/progress-status": "starting",
            "aiperf.nvidia.com/system-state": "profiling",
        }}});
        assert_eq!(
            ops(partial),
            Some(json!([
                {"op": "test", "path": "/metadata/uid", "value": "u"},
                {"op": "add", "path": "/metadata/annotations/aiperf.nvidia.com~1progress-status",
                    "value": "running"},
            ]))
        );

        let bare = json!({"metadata": {"uid": "u", "resourceVersion": "7"}});
        assert_eq!(
            ops(bare),
            Some(json!([
                {"op": "test", "path": "/metadata/uid", "value": "u"},
                {"op": "test", "path": "/metadata/resourceVersion", "value": "7"},
                {"op": "add", "path": "/metadata/annotations", "value": desired.clone()},
            ]))
        );

        assert_eq!(
            ops(json!({"metadata": {"resourceVersion": "7"}})),
            None,
            "no UID means no fence, so no write"
        );
    }

    #[test]
    fn live_push_exported_results_prevent_a_draining_run_from_timing_out() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut body = parent_body();
            body["status"]["workers"] = json!({"ready": 0, "total": 20});
            insert_parent(&fake, body.clone());
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock);
            install_fake_clients(FakeFetchClient {
                progress: RefCell::new(VecDeque::from([Ok(json!({
                    "phases": {}, "system_state": "processing", "results_exported": true,
                    "workers": {"total_pods": 0}
                }))])),
                ..Default::default()
            });
            monitor_progress(&ctx, &args(&ctx, body)).await.unwrap();
            let mut draining = serde_json::to_value(
                aiperfjobs_api(&ctx, "bench-prod")
                    .get("benchmark")
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(draining["status"]["resultsExported"], true);
            assert_eq!(
                draining["status"]["workers"]["total"], 20,
                "empty census must not erase the declared total"
            );
            assert!(draining["status"]["workers"].get("totalPods").is_none());
            draining["spec"]["timeoutSeconds"] = json!(1);
            insert_parent(&fake, draining.clone());
            monitor_progress(&ctx, &args(&ctx, draining)).await.unwrap();
            let live = serde_json::to_value(
                aiperfjobs_api(&ctx, "bench-prod")
                    .get("benchmark")
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(live["status"]["phase"], "Running");
            assert_eq!(live["status"]["resultsExported"], true);
            assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 0);
            uninstall_clients();
        });
    }

    #[test]
    fn live_push_does_not_overwrite_a_concurrent_terminal_summary() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = Rc::new(FakeKube::start().await);
            insert_parent(&fake, parent_body());
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock);
            let completed_fake = fake.clone();
            install_fake_clients(FakeFetchClient {
                progress: RefCell::new(VecDeque::from([Ok(
                    json!({"phases": {}, "system_state": "profiling"}),
                )])),
                before_progress: Some(Box::new(move || {
                    let mut body = parent_body();
                    body["status"]["phase"] = json!("Completed");
                    body["status"]["summary"] = json!({"authoritative": true});
                    insert_parent(&completed_fake, body);
                })),
                ..Default::default()
            });
            let event = args(&ctx, parent_body());
            monitor_progress(&ctx, &event).await.unwrap();
            let live = serde_json::to_value(
                aiperfjobs_api(&ctx, "bench-prod")
                    .get("benchmark")
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(live["status"]["phase"], "Completed");
            assert_eq!(live["status"]["summary"], json!({"authoritative": true}));
            assert!(live["status"].get("subPhase").is_none());
            assert!(event.patch.borrow().overlay.get("status").is_none());
            uninstall_clients();
        });
    }

    #[test]
    fn live_push_preserves_post_profiling_states_and_failure_evidence() {
        let mut staged = StagedStatus::new(None);
        stage_controller_progress_metadata(
            &json!({"system_state": "processing", "error": "worker floor breached", "results_exported": true}),
            true,
            None,
            &mut staged,
            EPOCH,
        );
        assert_eq!(staged.staged()["subPhase"], "processing");
        assert_eq!(
            staged.staged()["controllerFailure"],
            "worker floor breached"
        );
        assert_eq!(staged.staged()["resultsExported"], true);
        stage_controller_progress_metadata(
            &json!({"system_state": "shutdown", "results_exported": false}),
            true,
            None,
            &mut staged,
            EPOCH,
        );
        assert_eq!(staged.staged()["subPhase"], "shutdown");
        assert_eq!(staged.staged()["resultsExported"], true);
    }

    /// A mixed-version controller may omit `system_state` or send a value this
    /// operator does not recognize. Neither is evidence about the sub-phase, so
    /// neither may reset a later `subPhase` back to the default.
    #[test]
    fn an_unrecognized_system_state_preserves_the_staged_sub_phase() {
        let mut staged = StagedStatus::new(None);
        stage_controller_progress_metadata(
            &json!({"system_state": "processing"}),
            false,
            None,
            &mut staged,
            EPOCH,
        );
        assert_eq!(staged.staged()["subPhase"], "processing");
        stage_controller_progress_metadata(&json!({}), false, None, &mut staged, EPOCH);
        assert_eq!(
            staged.staged()["subPhase"],
            "processing",
            "an omitted system_state must not walk the phase backwards"
        );
        stage_controller_progress_metadata(
            &json!({"system_state": "teleporting"}),
            false,
            None,
            &mut staged,
            EPOCH,
        );
        assert_eq!(
            staged.staged()["subPhase"],
            "processing",
            "an unknown system_state must not walk the phase backwards"
        );
    }

    /// A controller that restarts reports `initializing` again, and a lagging
    /// snapshot can report an earlier state. `status.subPhase` is a
    /// forward-only sequence, so neither may regress the CR's stage — the
    /// field-watch path already refuses this, and the tick's mirror must agree.
    #[test]
    fn a_recognized_lower_system_state_does_not_walk_the_sub_phase_backwards() {
        // From the live CR: the restart's `initializing` must not overwrite
        // the processing stage the job already reached.
        let mut staged = StagedStatus::new(None);
        stage_controller_progress_metadata(
            &json!({"system_state": "initializing"}),
            false,
            Some("processing"),
            &mut staged,
            EPOCH,
        );
        assert!(
            staged.staged().get("subPhase").is_none(),
            "a lower recognized state must stage nothing, got {:?}",
            staged.staged().get("subPhase")
        );

        // From this cycle's own earlier write: the same rule applies.
        let mut staged = StagedStatus::new(None);
        stage_controller_progress_metadata(
            &json!({"system_state": "processing"}),
            false,
            None,
            &mut staged,
            EPOCH,
        );
        stage_controller_progress_metadata(
            &json!({"system_state": "configuring"}),
            false,
            None,
            &mut staged,
            EPOCH,
        );
        assert_eq!(staged.staged()["subPhase"], "processing");

        // A forward step is still written, and an unrecognized persisted value
        // carries no rank so it is replaced rather than pinned.
        let mut staged = StagedStatus::new(None);
        stage_controller_progress_metadata(
            &json!({"system_state": "stopping"}),
            false,
            Some("processing"),
            &mut staged,
            EPOCH,
        );
        assert_eq!(staged.staged()["subPhase"], "stopping");

        let mut staged = StagedStatus::new(None);
        stage_controller_progress_metadata(
            &json!({"system_state": "ready"}),
            false,
            Some("teleporting"),
            &mut staged,
            EPOCH,
        );
        assert_eq!(staged.staged()["subPhase"], "ready");
    }

    /// The tick's monotonicity floor comes from the timer's cached snapshot,
    /// which is watch-backed and can lag the live CR. A delayed watch delivery
    /// must not let the live push regress `status.subPhase` back to the cached
    /// value: the candidate is rechecked against the live object the patch is
    /// fenced to.
    #[test]
    fn live_push_rechecks_the_sub_phase_floor_against_the_live_object() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            // The timer's cached body still reports `profiling`...
            let mut cached = parent_body();
            cached["status"]["subPhase"] = json!("profiling");
            // ...while the API object has already reached `processing`, and its
            // watch delivery to this timer is still in flight.
            let mut live = cached.clone();
            live["status"]["subPhase"] = json!("processing");
            live["metadata"]["resourceVersion"] = json!("43");
            insert_parent(&fake, live);
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock);
            install_fake_clients(FakeFetchClient {
                progress: RefCell::new(VecDeque::from([Ok(json!({
                    "system_state": "profiling",
                    "phases": {},
                    "workers": {"total_pods": 0}
                }))])),
                ..Default::default()
            });
            monitor_progress(&ctx, &args(&ctx, cached)).await.unwrap();
            let committed = serde_json::to_value(
                aiperfjobs_api(&ctx, "bench-prod")
                    .get("benchmark")
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                committed["status"]["subPhase"], "processing",
                "a cached `profiling` floor must not regress the live `processing`"
            );
            uninstall_clients();
        });
    }

    #[test]
    fn live_metrics_fetch_failure_does_not_fail_monitor_tick() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            insert_parent(&fake, parent_body());
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock);
            install_fake_clients(FakeFetchClient {
                metrics: Some(Err("temporarily unreachable".to_owned())),
                ..Default::default()
            });
            let args = args(&ctx, parent_body());
            monitor_progress(&ctx, &args).await.unwrap();
            let patch = &args.patch.borrow().overlay;
            assert!(patch["status"].get("liveMetrics").is_none());
            assert_ne!(patch["status"]["phase"], json!("Failed"));
            assert_eq!(patch["status"]["observedGeneration"], 7);
            uninstall_clients();
        });
    }

    #[test]
    fn terminal_monitor_tick_does_not_fetch_or_publish_live_metrics() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let (ctx, _root) = context(fake.client(), clock);
            let client = FakeFetchClient::default();
            let calls = client.metrics_calls.clone();
            install_fake_clients(client);
            for phase in ["Completed", "Failed", "Cancelled"] {
                let mut body = parent_body();
                body["status"]["phase"] = json!(phase);
                let args = args(&ctx, body);
                monitor_progress(&ctx, &args).await.unwrap();
                assert!(args.patch.borrow().overlay.get("status").is_none());
            }
            assert_eq!(*calls.borrow(), 0);
            uninstall_clients();
        });
    }

    fn jobset_with_conditions(conditions: Value, replicated: Value) -> Value {
        let mut jobset = owned_jobset();
        jobset["status"] = json!({"conditions": conditions, "replicatedJobsStatus": replicated});
        jobset
    }

    #[test]
    fn jobset_failure_event_writes_the_golden_op_list() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            insert_parent(&fake, parent_body());
            let (ctx, _root) = context(fake.client(), clock.clone());
            let (sink, poster, recorded) = recording_events(&clock);
            let jobset_body = jobset_with_conditions(
                json!([{"type": "Failed", "status": "True", "message": "controller exited"}]),
                json!([{"name": "controller", "failed": 1}]),
            );
            handle_jobset_failure_event(
                &ctx,
                &sink,
                &parent_body(),
                &jobset_body,
                "bench-prod",
                "benchmark",
            )
            .await
            .unwrap();
            settle().await;
            poster.stop().await;

            let patches = status_patches(&fake, "benchmark");
            assert_eq!(patches.len(), 1, "one fenced status patch");
            let ops = patches[0].as_array().expect("json patch ops");
            assert_eq!(
                ops[0],
                json!({"op": "test", "path": "/metadata/uid", "value": "job-uid"})
            );
            assert_eq!(
                ops[1],
                json!({"op": "test", "path": "/metadata/resourceVersion", "value": "42"})
            );
            assert_eq!(
                ops[2],
                json!({"op": "test", "path": "/status/phase", "value": "Running"})
            );
            assert_eq!(
                ops[3],
                json!({"op": "add", "path": "/status/phase", "value": "Failed"})
            );
            assert_eq!(
                ops[4],
                json!({"op": "add", "path": "/status/currentPhase", "value": null})
            );
            assert_eq!(
                ops[5],
                json!({"op": "add", "path": "/status/subPhase", "value": null})
            );
            assert_eq!(
                ops[6],
                json!({"op": "add", "path": "/status/error", "value": "controller exited"})
            );
            assert_eq!(ops[7]["path"], json!("/status/completionTime"));
            assert_eq!(ops[7]["value"], json!(EPOCH));
            assert_eq!(ops[8]["path"], json!("/status/conditions"));
            let conditions = ops[8]["value"].as_array().expect("conditions");
            assert_eq!(conditions[0]["type"], json!("Failed"));
            assert_eq!(conditions[0]["status"], json!("True"));
            assert_eq!(conditions[0]["reason"], json!("JobFailed"));
            assert_eq!(conditions[0]["message"], json!("controller exited"));
            assert_eq!(conditions[1]["type"], json!("Complete"));
            assert_eq!(conditions[1]["status"], json!("False"));
            assert_eq!(conditions[1]["reason"], json!("JobFailed"));

            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(stored["status"]["phase"], json!("Failed"));

            let events = recorded.borrow();
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].0, "Warning");
            assert_eq!(events[0].1, "Failed");
            assert_eq!(events[0].2, "Benchmark benchmark failed: controller exited");
        });
    }

    #[test]
    fn jobset_failure_event_cannot_overwrite_a_terminal_or_replaced_parent() {
        run_local(async {
            for (phase, cancel) in [("Completed", false), ("Cancelled", true)] {
                let (_sim_clock, clock) = sim("a");
                let fake = FakeKube::start().await;
                let mut live = parent_body();
                live["status"]["phase"] = json!(phase);
                live["spec"]["cancel"] = json!(cancel);
                insert_parent(&fake, live);
                let (ctx, _root) = context(fake.client(), clock);
                let jobset_body = jobset_with_conditions(
                    json!([{"type": "Failed", "status": "True", "message": "controller exited"}]),
                    json!([{"name": "controller", "failed": 1}]),
                );
                handle_jobset_failure_event(
                    &ctx,
                    &EventSink::detached(),
                    &parent_body(),
                    &jobset_body,
                    "bench-prod",
                    "benchmark",
                )
                .await
                .unwrap();
                assert!(
                    status_patches(&fake, "benchmark").is_empty(),
                    "a terminal winner stays authoritative (phase={phase})"
                );
            }
            // A same-name replacement: the fence read fails stale.
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut live = parent_body();
            live["metadata"]["uid"] = json!("replacement-uid");
            insert_parent(&fake, live);
            let (ctx, _root) = context(fake.client(), clock);
            let jobset_body = jobset_with_conditions(
                json!([{"type": "Failed", "status": "True", "message": "controller exited"}]),
                json!([{"name": "controller", "failed": 1}]),
            );
            handle_jobset_failure_event(
                &ctx,
                &EventSink::detached(),
                &parent_body(),
                &jobset_body,
                "bench-prod",
                "benchmark",
            )
            .await
            .unwrap();
            assert!(status_patches(&fake, "benchmark").is_empty());
        });
    }

    #[test]
    fn jobset_progress_event_projects_readiness_and_preserves_foreign_conditions() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut live = parent_body();
            live["status"]["phase"] = json!("Pending");
            live["status"]["workers"] = json!({"ready": 0, "total": 2});
            live["status"]["conditions"] = json!([
                {"type": "ControllerObserved", "status": "True", "reason": "Heartbeat",
                 "message": "controller heartbeat observed", "lastTransitionTime": stamp(1.0)},
                {"type": "WorkersReady", "status": "False", "reason": "WorkersStarting",
                 "message": "waiting", "lastTransitionTime": stamp(30.0)},
            ]);
            insert_parent(&fake, live);
            let (ctx, _root) = context(fake.client(), clock);
            // The snapshot predates the foreign condition.
            let mut snapshot = parent_body();
            snapshot["status"]["phase"] = json!("Pending");
            snapshot["status"]["workers"] = json!({"ready": 0, "total": 2});
            snapshot["status"]["conditions"] = json!([
                {"type": "WorkersReady", "status": "False", "reason": "WorkersStarting",
                 "message": "waiting", "lastTransitionTime": stamp(30.0)},
            ]);
            let mut jobset_body = jobset_with_conditions(
                json!([]),
                json!([{"name": "workers", "ready": 1, "active": 1}]),
            );
            jobset_body["spec"] = json!({"replicatedJobs": [{"name": "workers", "replicas": 1}]});
            handle_jobset_progress_event(
                &ctx,
                &EventSink::detached(),
                &snapshot,
                &jobset_body,
                "bench-prod",
                "benchmark",
            )
            .await
            .unwrap();

            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(stored["status"]["phase"], json!("Initializing"));
            assert_eq!(stored["status"]["workers"], json!({"ready": 2, "total": 2}));
            let conditions = stored["status"]["conditions"]
                .as_array()
                .expect("conditions");
            let types: Vec<&str> = conditions
                .iter()
                .map(|condition| condition["type"].as_str().expect("type"))
                .collect();
            // The foreign condition survives the rebase verbatim, in place.
            assert_eq!(types, ["ControllerObserved", "WorkersReady"]);
            assert_eq!(
                conditions[0],
                json!({"type": "ControllerObserved", "status": "True", "reason": "Heartbeat",
                       "message": "controller heartbeat observed", "lastTransitionTime": stamp(1.0)})
            );
            assert_eq!(conditions[1]["status"], json!("True"));
            assert_eq!(conditions[1]["reason"], json!("WorkersReady"));
            assert_eq!(
                conditions[1]["message"],
                json!("1 of 1 worker pod(s) ready")
            );
        });
    }

    #[test]
    fn watch_driven_conflicts_retry_at_one_second_and_then_apply() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut live = parent_body();
            live["status"]["phase"] = json!("Pending");
            live["status"]["workers"] = json!({"ready": 0, "total": 2});
            insert_parent(&fake, live);
            // One scripted conflict on the status subresource.
            fake.reply(
                Some("PATCH"),
                Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark/status"),
                409,
                json!({"kind": "Status", "code": 409, "reason": "Conflict"}),
            );
            let (ctx, _root) = context(fake.client(), clock);
            let mut snapshot = parent_body();
            snapshot["status"]["phase"] = json!("Pending");
            snapshot["status"]["workers"] = json!({"ready": 0, "total": 2});
            let jobset_body = jobset_with_conditions(
                json!([]),
                json!([{"name": "workers", "ready": 1, "active": 1}]),
            );
            let error = handle_jobset_progress_event(
                &ctx,
                &EventSink::detached(),
                &snapshot,
                &jobset_body,
                "bench-prod",
                "benchmark",
            )
            .await
            .expect_err("the conflict retries");
            match error {
                HandlerError::Temporary {
                    delay: Some(delay), ..
                } => {
                    assert_eq!(delay, Duration::from_secs(1))
                }
                other => panic!("expected a 1s conflict retry, got {other:?}"),
            }
            // The retry rebases against the live parent and applies.
            handle_jobset_progress_event(
                &ctx,
                &EventSink::detached(),
                &snapshot,
                &jobset_body,
                "bench-prod",
                "benchmark",
            )
            .await
            .unwrap();
            assert_eq!(status_patches(&fake, "benchmark").len(), 2);
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(stored["status"]["phase"], json!("Initializing"));
        });
    }

    #[test]
    fn controller_subphase_event_projects_only_monotonic_targets() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut live = parent_body();
            live["status"]["phase"] = json!("Initializing");
            insert_parent(&fake, live);
            let (ctx, _root) = context(fake.client(), clock);
            let mut event_args = args(&ctx, parent_body());
            event_args.new = Rc::new(Some(json!("profiling")));
            handle_controller_subphase_event(&ctx, event_args)
                .await
                .unwrap();
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(stored["status"]["phase"], json!("Running"));

            // A non-SystemState value writes nothing.
            let mut event_args = args(&ctx, parent_body());
            event_args.new = Rc::new(Some(json!("bogus-state")));
            let before = status_patches(&fake, "benchmark").len();
            handle_controller_subphase_event(&ctx, event_args)
                .await
                .unwrap();
            assert_eq!(
                status_patches(&fake, "benchmark").len(),
                before,
                "an unknown subphase must not patch"
            );
        });
    }

    #[test]
    fn controller_subphase_event_cannot_overwrite_a_live_winner() {
        run_local(async {
            for (winning, cancel) in [("Completed", false), ("Cancelled", true)] {
                let (_sim_clock, clock) = sim("a");
                let fake = FakeKube::start().await;
                let mut live = parent_body();
                live["status"]["phase"] = json!(winning);
                live["spec"]["cancel"] = json!(cancel);
                insert_parent(&fake, live);
                let (ctx, _root) = context(fake.client(), clock);
                let mut snapshot = parent_body();
                snapshot["status"]["phase"] = json!("Initializing");
                let mut event_args = args(&ctx, snapshot);
                event_args.new = Rc::new(Some(json!("profiling")));
                handle_controller_subphase_event(&ctx, event_args)
                    .await
                    .unwrap();
                assert!(
                    status_patches(&fake, "benchmark").is_empty(),
                    "a {winning} winner must not be overwritten"
                );
            }
        });
    }

    #[test]
    fn controller_failure_event_flips_completed_and_announces() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut live = parent_body();
            live["status"]["phase"] = json!("Completed");
            insert_parent(&fake, live);
            let (ctx, _root) = context(fake.client(), clock.clone());
            let (sink, poster, recorded) = recording_events(&clock);
            let mut body = parent_body();
            body["status"]["phase"] = json!("Completed");
            body["status"]["controllerFailure"] = json!("timing-manager: worker floor breached");
            let mut event_args = args_with_events(&ctx, body, sink);
            event_args.new = Rc::new(Some(json!("timing-manager: worker floor breached")));
            handle_controller_failure_event(&ctx, event_args)
                .await
                .unwrap();
            settle().await;
            poster.stop().await;

            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(stored["status"]["phase"], json!("Failed"));
            assert_eq!(
                stored["status"]["error"],
                json!("Controller reported fatal failure: timing-manager: worker floor breached")
            );
            let events = recorded.borrow();
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].1, "Failed");
            assert_eq!(
                events[0].2,
                "Benchmark benchmark failed: Controller reported fatal failure: timing-manager: worker floor breached"
            );
        });
    }

    #[test]
    fn validation_progress_writes_config_invalid_to_the_cr_even_without_a_usable_code() {
        run_local(async {
            for code in [Some("INVALID_CONFIG"), None] {
                let (_sim_clock, clock) = sim("validation-seam");
                let fake = FakeKube::start().await;
                let mut body = parent_body();
                body["status"]["conditions"] = json!([{"type":"ConfigValid","status":"True"}]);
                insert_parent(&fake, body.clone());
                insert_jobset(&fake, owned_jobset());
                let (ctx, _root) = context(fake.client(), clock);
                install_fake_clients(FakeFetchClient {
                    progress: RefCell::new(VecDeque::from([Ok(json!({
                        "system_state":"shutdown", "results_exported":false,
                        "error":" rejected input\n", "failure_stage":"validation",
                        // Invalid diagnostic codes are dropped by the producer.
                        "failure_code":code, "phases":{},
                    }))])),
                    ..Default::default()
                });
                monitor_progress(&ctx, &args(&ctx, body)).await.unwrap();
                let stored = fake
                    .get(&(
                        "aiperf.nvidia.com".into(),
                        "v1alpha1".into(),
                        "aiperfjobs".into(),
                        "bench-prod".into(),
                        "benchmark".into(),
                    ))
                    .unwrap();
                assert_eq!(stored["status"]["controllerFailure"], "rejected input");
                let condition = stored["status"]["conditions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|entry| entry["type"] == "ConfigValid")
                    .unwrap();
                assert_eq!(condition["status"], "False");
                assert_eq!(condition["reason"], code.unwrap_or("ValidationFailed"));
                assert_eq!(condition["message"], "rejected input");
                uninstall_clients();
            }
        });
    }

    #[test]
    fn retained_controller_failure_resumes_without_requiring_the_controller_api() {
        run_local(async {
            for phase in ["Running", "Failed"] {
                let (_sim_clock, clock) = sim("a");
                let fake = FakeKube::start().await;
                let mut body = parent_body();
                body["status"]["phase"] = json!(phase);
                body["status"]["controllerFailure"] = json!("executor failed");
                insert_parent(&fake, body.clone());
                insert_jobset(&fake, owned_jobset());
                let (ctx, _root) = context(fake.client(), clock);
                // A fresh operator resumes from the durable CR, not an event
                // subscription or a process-local completion claim.
                let event_args = args(&ctx, body);
                handle_controller_failure_event(&ctx, event_args)
                    .await
                    .unwrap();
                let stored = fake
                    .get(&(
                        "aiperf.nvidia.com".into(),
                        "v1alpha1".into(),
                        "aiperfjobs".into(),
                        "bench-prod".into(),
                        "benchmark".into(),
                    ))
                    .unwrap();
                assert_eq!(stored["status"]["phase"], "Failed");
                if phase == "Running" {
                    let condition = stored["status"]["conditions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|c| c["type"] == "ResultsAvailable")
                        .unwrap();
                    assert_eq!(condition["status"], "False");
                    assert_eq!(condition["reason"], "ResultsUnharvested");
                }
                assert!(
                    !fake
                        .requests()
                        .iter()
                        .any(|request| request.method == "DELETE"),
                    "terminal evidence alone must not destroy unharvested artifacts"
                );
            }
        });
    }

    #[test]
    fn durable_controller_failure_salvage_never_deletes_diagnostic_resources() {
        run_local(async {
            let (_sim_clock, clock) = sim("retain-failed");
            let fake = FakeKube::start().await;
            let mut body = parent_body();
            body["status"]["phase"] = json!("Failed");
            body["status"]["controllerFailure"] = json!("executor failed");
            body["status"]["liveMetrics"] = json!({"metrics":{"request_count":{"avg":3}}});
            insert_parent(&fake, body.clone());
            insert_jobset(&fake, owned_jobset());
            let (ctx, _root) = context(fake.client(), clock);
            let args = args(&ctx, body.clone());
            let mut staged = StagedStatus::new(body.get("status"));
            assert!(
                recover_from_live_status(
                    &ctx,
                    &args,
                    &body["status"],
                    "benchmark",
                    "executor failed",
                    &mut staged
                )
                .await
                .unwrap()
            );
            fail_unrecoverable_controller(&ctx, &args, "benchmark", "executor failed", &mut staged)
                .await
                .unwrap();
            assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 0);
            assert_eq!(staged.phase(), Some("Failed"));
        });
    }

    #[test]
    fn failed_shutdown_delivery_and_grace_are_virtual_and_never_prove_exit() {
        run_local(async {
            for response in [Some(true), Some(false), None] {
                let (sim_clock, clock) = sim("shutdown");
                let fake = FakeKube::start().await;
                let (ctx, _root) = context(fake.client(), clock);
                let client = FakeFetchClient {
                    shutdown_response: response,
                    ..Default::default()
                };
                let calls = client.shutdown_calls.clone();
                install_fake_clients(client);
                let request = request_failed_controller_shutdown(
                    &ctx,
                    "aiperf-benchmark",
                    "bench-prod",
                    "key",
                );
                tokio::pin!(request);
                if response != Some(false) {
                    tokio::select! {
                        result = &mut request => panic!("delivery/grace bound skipped: {result:?}"),
                        () = settle() => {},
                    }
                    sim_clock.advance_to(5_000_000_000);
                }
                let (reason, message) = request.await;
                assert_eq!(*calls.borrow(), 1);
                assert_eq!(
                    ctx.clock().now_ns(),
                    if response == Some(false) {
                        0
                    } else {
                        5_000_000_000
                    },
                    "only acknowledged delivery gets exit grace; timeout gets no extra wait"
                );
                assert_eq!(
                    reason,
                    if response == Some(true) {
                        "ShutdownDeliveredExitUnconfirmed"
                    } else {
                        "ShutdownUnacknowledged"
                    }
                );
                assert!(message.contains("exit unconfirmed"));
                assert!(
                    !fake
                        .requests()
                        .iter()
                        .any(|request| request.method == "DELETE")
                );
                uninstall_clients();
            }
        });
    }

    #[test]
    fn failed_harvest_requeues_an_unclaimed_conflict_then_reaches_salvage() {
        run_local(async {
            completion::clear_claim_state("bench-prod/benchmark@job-uid");
            let _claims = ClaimStateGuard("bench-prod/benchmark@job-uid");
            let _clients = FetchClientsGuard;
            let (_sim_clock, clock) = sim("harvest-claim-conflict");
            let fake = FakeKube::start().await;
            let mut body = parent_body();
            body["status"]["phase"] = json!("Failed");
            body["status"]["controllerFailure"] = json!("executor failed");
            body["spec"]["keepFailedPods"] = json!(true);
            insert_parent(&fake, body.clone());
            insert_jobset(&fake, owned_jobset());
            fake.reply(
                Some("PATCH"),
                Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark"),
                409,
                json!({"kind": "Status", "code": 409, "reason": "Conflict"}),
            );
            let env = BTreeMap::from([("AIPERF_RESULTS_RETRY_DELAY".to_owned(), "0".to_owned())]);
            let (ctx, _root) = context_with(fake.client(), clock, &env);
            let client = FakeFetchClient {
                shutdown_response: Some(false),
                ..Default::default()
            };
            let downloads = client.download_calls.clone();
            install_fake_clients(client);
            let event = args(&ctx, body);
            let error = handle_controller_failure_event(&ctx, event.clone())
                .await
                .unwrap_err();
            assert!(matches!(error, HandlerError::Temporary { .. }));
            assert_eq!(*downloads.borrow(), 0);
            handle_controller_failure_event(&ctx, event).await.unwrap();
            assert!(
                *downloads.borrow() > 0,
                "retry must reach retained artifact salvage"
            );
            assert!(
                !fake
                    .requests()
                    .iter()
                    .any(|request| request.method == "DELETE")
            );
        });
    }

    #[test]
    fn padded_failed_cr_is_committed_then_shutdown_and_empty_download_salvage_preserve_evidence() {
        run_local(async {
            for phase in ["Running", "Failed"] {
                let (sim_clock, clock) = sim("terminal-first");
                let fake = FakeKube::start().await;
                let mut body = parent_body();
                body["status"]["phase"] = json!(phase);
                // Exercise an already-persisted, pre-normalization value.
                body["status"]["controllerFailure"] = json!(" executor failed\n");
                body["status"]["completionTime"] = json!(EPOCH);
                body["spec"]["keepFailedPods"] = json!(true);
                insert_parent(&fake, body.clone());
                insert_jobset(&fake, owned_jobset());
                let env =
                    BTreeMap::from([("AIPERF_RESULTS_RETRY_DELAY".to_owned(), "0".to_owned())]);
                let (ctx, _root) = context_with(fake.client(), clock, &env);
                let (requested_tx, requested_rx) = tokio::sync::oneshot::channel();
                let requested_tx = RefCell::new(Some(requested_tx));
                let fake_in_callback = fake.handle();
                let client = FakeFetchClient {
                    before_shutdown: Some(Box::new(move || {
                        let stored = fake_in_callback
                            .get(&(
                                "aiperf.nvidia.com".into(),
                                "v1alpha1".into(),
                                "aiperfjobs".into(),
                                "bench-prod".into(),
                                "benchmark".into(),
                            ))
                            .unwrap();
                        assert_eq!(stored["status"]["phase"], "Failed");
                        requested_tx.borrow_mut().take().unwrap().send(()).unwrap();
                    })),
                    // Empty downloads drive the exact salvage branch that used
                    // to delete the JobSet before looking for any evidence.
                    ..Default::default()
                };
                let download_calls = client.download_calls.clone();
                install_fake_clients(client);
                let event_args = args(&ctx, body);
                let handler = handle_controller_failure_event(&ctx, event_args.clone());
                tokio::pin!(handler);
                tokio::select! {
                    result = &mut handler => panic!("shutdown skipped for padded failure: {result:?}"),
                    requested = requested_rx => requested.unwrap(),
                }
                sim_clock.advance_to(5_000_000_000);
                handler.await.unwrap();
                let stored = fake
                    .get(&(
                        "aiperf.nvidia.com".into(),
                        "v1alpha1".into(),
                        "aiperfjobs".into(),
                        "bench-prod".into(),
                        "benchmark".into(),
                    ))
                    .unwrap();
                assert!(
                    event_args
                        .patch
                        .borrow()
                        .overlay
                        .pointer("/status/conditions")
                        .is_none()
                );
                assert!(
                    event_args
                        .patch
                        .borrow()
                        .overlay
                        .pointer("/status/error")
                        .is_none()
                );
                let condition = stored["status"]["conditions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|entry| entry["type"] == "WorkersStopped")
                    .unwrap();
                assert_eq!(condition["status"], "Unknown");
                assert_eq!(condition["reason"], "ShutdownDeliveredExitUnconfirmed");
                assert!(
                    *download_calls.borrow() > 0,
                    "installed client must actually reach empty-download salvage"
                );
                assert_eq!(
                    stored["status"]["completionTime"], EPOCH,
                    "resume/harvest must not re-stamp terminal time"
                );
                assert_eq!(stored["status"]["phase"], "Failed");
                assert!(
                    !fake
                        .requests()
                        .iter()
                        .any(|request| request.method == "DELETE")
                );
                uninstall_clients();
            }
        });
    }

    #[test]
    fn harvested_failed_resume_skips_shutdown_and_virtual_grace() {
        run_local(async {
            for (status, reason) in [
                ("True", "TerminalFailureResultsStored"),
                ("False", "ResultsUnrecoverable"),
                ("False", "ResultsFetchFailed"),
                ("False", "ControllerTerminated"),
            ] {
                let (_sim_clock, clock) = sim("already-harvested");
                let fake = FakeKube::start().await;
                let mut body = parent_body();
                body["metadata"]["annotations"] = json!({annotations::COMPLETION_CLAIMED:EPOCH});
                body["status"]["phase"] = json!("Failed");
                body["status"]["controllerFailure"] = json!("executor failed");
                body["status"]["completionTime"] = json!(EPOCH);
                body["status"]["conditions"] =
                    json!([{"type":"ResultsAvailable","status":status,"reason":reason}]);
                insert_parent(&fake, body.clone());
                let (ctx, _root) = context(fake.client(), clock);
                let client = FakeFetchClient::default();
                let shutdowns = client.shutdown_calls.clone();
                let downloads = client.download_calls.clone();
                install_fake_clients(client);
                let event_args = args(&ctx, body);
                handle_controller_failure_event(&ctx, event_args.clone())
                    .await
                    .unwrap();
                assert_eq!(*shutdowns.borrow(), 0, "{status}/{reason}");
                assert_eq!(*downloads.borrow(), 0, "{status}/{reason}");
                assert_eq!(ctx.clock().now_ns(), 0, "{status}/{reason}");
                assert!(event_args.patch.borrow().is_empty(), "{status}/{reason}");
                uninstall_clients();
            }
        });
    }

    #[test]
    fn concurrent_failed_harvest_requeues_and_exhaustion_remains_visible() {
        run_local(async {
            for retry in [0, 5] {
                let (sim_clock, clock) = sim("harvest-contention");
                let fake = FakeKube::start().await;
                let mut body = parent_body();
                body["status"]["controllerFailure"] = json!("executor failed");
                insert_parent(&fake, body.clone());
                let (ctx, _root) = context(fake.client(), clock);
                let (requested_tx, requested_rx) = tokio::sync::oneshot::channel();
                let requested_tx = RefCell::new(Some(requested_tx));
                let client = FakeFetchClient {
                    before_shutdown: Some(Box::new(move || {
                        requested_tx.borrow_mut().take().unwrap().send(()).unwrap();
                    })),
                    ..Default::default()
                };
                let downloads = client.download_calls.clone();
                install_fake_clients(client);
                let _owner =
                    completion::try_acquire_harvest("bench-prod/benchmark@job-uid").unwrap();
                let mut event_args = args(&ctx, body);
                event_args.retry = retry;
                let handler = handle_controller_failure_event(&ctx, event_args.clone());
                tokio::pin!(handler);
                tokio::select! {
                    result = &mut handler => panic!("expected shutdown grace before contention: {result:?}"),
                    requested = requested_rx => requested.unwrap(),
                }
                sim_clock.advance_to(5_000_000_000);
                let error = handler.await.unwrap_err();
                if retry == 0 {
                    assert!(matches!(error, HandlerError::Temporary { .. }));
                } else {
                    assert!(matches!(error, HandlerError::Permanent { .. }));
                    let stored = fake
                        .get(&(
                            "aiperf.nvidia.com".into(),
                            "v1alpha1".into(),
                            "aiperfjobs".into(),
                            "bench-prod".into(),
                            "benchmark".into(),
                        ))
                        .unwrap();
                    assert!(
                        stored["status"]["conditions"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|entry| entry["type"] == "ResultsAvailable"
                                && entry["reason"] == "ResultsUnharvested"
                                && entry["message"].as_str().unwrap().contains("five retries"))
                    );
                }
                assert_eq!(
                    *downloads.borrow(),
                    0,
                    "a live owner must never be overlapped"
                );
                uninstall_clients();
            }
        });
    }

    #[test]
    fn controller_failure_event_ignores_an_empty_or_missing_value() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            insert_parent(&fake, parent_body());
            let (ctx, _root) = context(fake.client(), clock);
            for new in [json!("   "), Value::Null, json!(7)] {
                let mut event_args = args(&ctx, parent_body());
                event_args.new = Rc::new(Some(new));
                handle_controller_failure_event(&ctx, event_args)
                    .await
                    .unwrap();
            }
            assert!(status_patches(&fake, "benchmark").is_empty());
        });
    }

    // -----------------------------------------------------------------
    // The startup-issue two-phase commit
    // -----------------------------------------------------------------

    /// A parent seeded past the critical startup threshold.
    fn aged_parent() -> Value {
        let mut body = parent_body();
        body["status"]["phase"] = json!("Initializing");
        body["status"]["startupIssue"] = json!({
            "fingerprint": "ImagePull:aiperf-benchmark-controller-0:controller",
            "podName": "aiperf-benchmark-controller-0",
            "containerName": "controller",
            "reason": "ImagePullBackOff",
            "message": "image unavailable",
            "category": "ImagePull",
            "terminalAfterThreshold": true,
            "firstObservedTime": stamp(91.0),
            "warningEmitted": true,
        });
        body
    }

    const FINGERPRINT: &str = "ImagePull:aiperf-benchmark-controller-0:controller";

    #[test]
    fn startup_deadline_claims_deletes_and_commits_the_terminal_status() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            insert_parent(&fake, aged_parent());
            insert_jobset(&fake, owned_jobset());
            let closes = install_fake_clients(FakeFetchClient::default());
            let (ctx, _root) = context(fake.client(), clock.clone());
            let (sink, poster, recorded) = recording_events(&clock);
            let args = args_with_events(&ctx, aged_parent(), sink);
            let patch_cell = args.patch.clone();
            startup_issue_deadline(&ctx, args).await.unwrap();
            settle().await;
            poster.stop().await;

            assert!(
                patch_cell.borrow().is_empty(),
                "the deadline never writes the cycle patch"
            );
            // The claim: exactly the identity/RV/phase tests plus the claim add.
            let requests = fake.requests();
            let claim = requests
                .iter()
                .find(|request| {
                    request.method == "PATCH"
                        && request.path.split('?').next().unwrap_or("")
                            == "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark"
                })
                .expect("the claim patch");
            let ops = claim.body.as_array().expect("claim ops");
            assert_eq!(
                ops,
                &vec![
                    json!({"op": "test", "path": "/metadata/uid", "value": "job-uid"}),
                    json!({"op": "test", "path": "/metadata/resourceVersion", "value": "42"}),
                    json!({"op": "test", "path": "/status/phase", "value": "Initializing"}),
                    json!({"op": "add", "path": "/metadata/annotations", "value": {}}),
                    json!({
                        "op": "add",
                        "path": "/metadata/annotations/aiperf.nvidia.com~1startup-failure-claimed",
                        "value": FINGERPRINT,
                    }),
                ]
            );
            // The delete ran under the durable claim, before the status commit.
            assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 1);
            // The commit carries the startupIssue and claim test ops.
            let commits = status_patches(&fake, "benchmark");
            assert_eq!(commits.len(), 1);
            let ops = commits[0].as_array().expect("commit ops");
            assert!(ops.contains(&json!({
                "op": "test",
                "path": "/metadata/annotations/aiperf.nvidia.com~1startup-failure-claimed",
                "value": FINGERPRINT,
            })));
            assert!(
                ops.iter()
                    .any(|op| op["op"] == "test" && op["path"] == json!("/status/startupIssue"))
            );
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(stored["status"]["phase"], json!("Failed"));
            assert_eq!(
                stored["status"]["error"],
                json!(
                    "AIPerfJob benchmark JobSet aiperf-benchmark pod aiperf-benchmark-controller-0 container controller is blocked by ImagePullBackOff: image unavailable; blocker remained stable for 91s (critical threshold: 90s)"
                )
            );
            let events = recorded.borrow();
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].1, "Failed");
            assert_eq!(
                closes.borrow().as_slice(),
                &["bench-prod/benchmark@job-uid".to_owned()],
                "the critical commit closes the cached client"
            );
            uninstall_clients();
        });
    }

    #[test]
    fn startup_deadline_resumes_cleanup_under_an_existing_claim() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut parent = aged_parent();
            parent["metadata"]["annotations"] =
                json!({"aiperf.nvidia.com/startup-failure-claimed": FINGERPRINT});
            insert_parent(&fake, parent.clone());
            insert_jobset(&fake, owned_jobset());
            install_fake_clients(FakeFetchClient::default());
            let (ctx, _root) = context(fake.client(), clock);
            startup_issue_deadline(&ctx, args(&ctx, parent))
                .await
                .unwrap();

            // A crash after claiming resumes under the durable claim: no
            // second claim patch, but the delete and commit still run.
            let requests = fake.requests();
            assert!(
                !requests.iter().any(|request| {
                    request.method == "PATCH"
                        && request.path.split('?').next().unwrap_or("")
                            == "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark"
                }),
                "no second claim patch"
            );
            assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 1);
            let commits = status_patches(&fake, "benchmark");
            assert_eq!(commits.len(), 1);
            let ops = commits[0].as_array().expect("commit ops");
            assert!(ops.contains(&json!({
                "op": "test",
                "path": "/metadata/annotations/aiperf.nvidia.com~1startup-failure-claimed",
                "value": FINGERPRINT,
            })));
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(stored["status"]["phase"], json!("Failed"));
            uninstall_clients();
        });
    }

    #[test]
    fn startup_deadline_abandons_when_the_live_parent_moved_on() {
        run_local(async {
            for winning in ["recovered", "cancelled", "completed", "replacement"] {
                let (_sim_clock, clock) = sim("a");
                let fake = FakeKube::start().await;
                let mut live = aged_parent();
                match winning {
                    "recovered" => {
                        live["status"]["startupIssue"] = Value::Null;
                    }
                    "cancelled" => {
                        live["status"]["phase"] = json!("Cancelled");
                        live["spec"]["cancel"] = json!(true);
                    }
                    "completed" => {
                        live["status"]["phase"] = json!("Completed");
                    }
                    _ => {
                        live["metadata"]["uid"] = json!("replacement-uid");
                    }
                }
                insert_parent(&fake, live);
                insert_jobset(&fake, owned_jobset());
                install_fake_clients(FakeFetchClient::default());
                let (ctx, _root) = context(fake.client(), clock);
                // The cached callback is stale: the snapshot still shows the blocker.
                startup_issue_deadline(&ctx, args(&ctx, aged_parent()))
                    .await
                    .unwrap();
                assert_eq!(
                    deletes_for(&fake, "aiperf-benchmark"),
                    0,
                    "a {winning} parent must not lose its JobSet"
                );
                assert!(
                    status_patches(&fake, "benchmark").is_empty(),
                    "a {winning} parent takes no terminal write"
                );
                uninstall_clients();
            }
        });
    }

    #[test]
    fn startup_deadline_retries_when_the_claim_races_an_unrelated_writer() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            insert_parent(&fake, aged_parent());
            insert_jobset(&fake, owned_jobset());
            install_fake_clients(FakeFetchClient::default());
            // The claim patch conflicts once; the live re-read shows no claim.
            fake.reply(
                Some("PATCH"),
                Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark"),
                409,
                json!({"kind": "Status", "code": 409, "reason": "Conflict"}),
            );
            let (ctx, _root) = context(fake.client(), clock);
            let error = startup_issue_deadline(&ctx, args(&ctx, aged_parent()))
                .await
                .expect_err("the lost claim race retries");
            match error {
                HandlerError::Temporary {
                    delay: Some(delay), ..
                } => {
                    assert_eq!(delay, Duration::from_secs(1))
                }
                other => panic!("expected the 1s conflict retry, got {other:?}"),
            }
            assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 0);
            uninstall_clients();
        });
    }

    #[test]
    fn startup_deadline_skips_when_nothing_is_due() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut parent = aged_parent();
            // Freshly observed: below the warning threshold.
            parent["status"]["startupIssue"]["firstObservedTime"] = json!(stamp(0.0));
            parent["status"]["startupIssue"]["warningEmitted"] = json!(false);
            insert_parent(&fake, parent.clone());
            let (ctx, _root) = context(fake.client(), clock);
            startup_issue_deadline(&ctx, args(&ctx, parent))
                .await
                .unwrap();
            assert!(fake.requests().is_empty(), "nothing due, no cluster I/O");
        });
    }

    // -----------------------------------------------------------------
    // The Pod-event path
    // -----------------------------------------------------------------

    fn startup_pod() -> Value {
        json!({
            "metadata": {
                "name": "aiperf-benchmark-controller-0",
                "namespace": "bench-prod",
                "labels": {"jobset.sigs.k8s.io/jobset-name": "aiperf-benchmark"},
                "ownerReferences": [{
                    "apiVersion": "batch/v1", "kind": "Job",
                    "name": "aiperf-benchmark-controller-0", "uid": "job-1-uid",
                    "controller": true,
                }],
            },
            "status": {
                "containerStatuses": [{
                    "name": "controller",
                    "restartCount": 0,
                    "state": {"waiting": {"reason": "ImagePullBackOff", "message": "image unavailable"}},
                }],
            },
        })
    }

    fn healthy_pod() -> Value {
        let mut pod = startup_pod();
        pod["status"]["containerStatuses"] = json!([
            {"name": "controller", "restartCount": 0, "state": {"running": {"startedAt": stamp(0.0)}}},
            {"name": "results-sidecar", "restartCount": 0, "state": {"running": {"startedAt": stamp(0.0)}}},
        ]);
        pod
    }

    fn seed_pod_chain(fake: &FakeKube, parent: Value, pod: Value) {
        let job = json!({
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": "aiperf-benchmark-controller-0",
                "uid": "job-1-uid",
                "ownerReferences": [{
                    "apiVersion": "jobset.x-k8s.io/v1alpha2", "kind": "JobSet",
                    "name": "aiperf-benchmark", "uid": "jobset-uid", "controller": true,
                }],
            },
        });
        fake.insert(
            "batch",
            "v1",
            "jobs",
            "bench-prod",
            "aiperf-benchmark-controller-0",
            job,
        );
        insert_jobset(fake, owned_jobset());
        let pod_name = pod["metadata"]["name"]
            .as_str()
            .expect("pod name")
            .to_owned();
        fake.insert("", "v1", "pods", "bench-prod", &pod_name, pod);
        insert_parent(fake, parent);
    }

    fn pod_args(ctx: &HandlerContext, pod: Value, events: EventSink) -> HandlerArgs {
        let mut args = args_with_events(ctx, pod, events);
        args.kind = HandlerKind::Event;
        args
    }

    #[test]
    fn pod_startup_event_persists_the_focused_diagnosis_from_the_pod_list() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            seed_pod_chain(&fake, parent_body(), startup_pod());
            let (ctx, _root) = context(fake.client(), clock);
            handle_pod_recovery_event(&ctx, pod_args(&ctx, startup_pod(), EventSink::detached()))
                .await
                .unwrap();

            let patches = status_patches(&fake, "benchmark");
            assert_eq!(patches.len(), 1);
            let ops = patches[0].as_array().expect("ops");
            let adds: Vec<&Value> = ops.iter().filter(|op| op["op"] == "add").collect();
            let startup_issue = adds
                .iter()
                .find(|op| op["path"] == json!("/status/startupIssue"))
                .expect("startupIssue write");
            assert_eq!(startup_issue["value"]["reason"], json!("ImagePullBackOff"));
            assert_eq!(
                startup_issue["value"]["podName"],
                json!("aiperf-benchmark-controller-0")
            );
            let conditions = adds
                .iter()
                .find(|op| op["path"] == json!("/status/conditions"))
                .expect("conditions write");
            let workers_ready = conditions["value"]
                .as_array()
                .expect("conditions")
                .iter()
                .find(|condition| condition["type"] == "WorkersReady")
                .expect("WorkersReady");
            assert_eq!(workers_ready["reason"], json!("PodStartupBlocked"));
            assert_eq!(workers_ready["status"], json!("False"));
        });
    }

    #[test]
    fn a_healthy_pod_event_clears_the_cached_startup_diagnosis() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut parent = parent_body();
            parent["status"]["startupIssue"] = json!({
                "podName": "aiperf-benchmark-controller-0",
                "reason": "ImagePullBackOff",
            });
            parent["status"]["conditions"] = json!([{
                "type": "WorkersReady",
                "status": "False",
                "reason": "PodStartupBlocked",
                "message": "image unavailable",
                "lastTransitionTime": stamp(30.0),
            }]);
            seed_pod_chain(&fake, parent, healthy_pod());
            let (ctx, _root) = context(fake.client(), clock);
            handle_pod_recovery_event(&ctx, pod_args(&ctx, healthy_pod(), EventSink::detached()))
                .await
                .unwrap();

            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert!(
                stored["status"].get("startupIssue").is_none()
                    || stored["status"]["startupIssue"].is_null(),
                "the healthy pod clears the durable blocker: {:?}",
                stored["status"]
            );
            let conditions = stored["status"]["conditions"]
                .as_array()
                .expect("conditions");
            let workers_ready = conditions
                .iter()
                .find(|condition| condition["type"] == "WorkersReady")
                .expect("WorkersReady");
            assert_eq!(workers_ready["reason"], json!("WorkersStarting"));
            assert_eq!(
                workers_ready["message"],
                json!("Startup blocker cleared; waiting for workers to become ready")
            );
            // The status did not change (False stays False), so the
            // transition time is preserved, not re-stamped.
            assert_eq!(workers_ready["lastTransitionTime"], json!(stamp(30.0)));
        });
    }

    #[test]
    fn an_aged_pod_event_defers_the_delete_to_the_claiming_deadline() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            seed_pod_chain(&fake, aged_parent(), startup_pod());
            install_fake_clients(FakeFetchClient::default());
            let (ctx, _root) = context(fake.client(), clock);
            handle_pod_recovery_event(&ctx, pod_args(&ctx, startup_pod(), EventSink::detached()))
                .await
                .unwrap();
            // The watch path is diagnostic only: no delete before the claim.
            assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 0);
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(stored["status"]["phase"], json!("Initializing"));

            // The deadline then runs the full claim -> delete -> commit.
            let mut aged = aged_parent();
            aged["metadata"]["resourceVersion"] = stored["metadata"]["resourceVersion"].clone();
            aged["metadata"]["annotations"] = stored["metadata"]["annotations"].clone();
            startup_issue_deadline(&ctx, args(&ctx, aged))
                .await
                .unwrap();
            let log: Vec<String> = fake
                .requests()
                .iter()
                .map(|request| format!("{} {}", request.method, request.path))
                .collect();
            let stored2 = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(
                deletes_for(&fake, "aiperf-benchmark"),
                1,
                "request log: {log:?}; stored phase: {:?}",
                stored2["status"]["phase"]
            );
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert_eq!(stored["status"]["phase"], json!("Failed"));
            uninstall_clients();
        });
    }

    // -----------------------------------------------------------------
    // The recovery flows
    // -----------------------------------------------------------------

    #[test]
    fn orphan_claim_recovery_gates_on_claim_presence_and_evidence() {
        run_local(async {
            // No claim annotation: the gate never queries the evidence.
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            insert_parent(&fake, parent_body());
            insert_jobset(&fake, owned_jobset());
            let client = FakeFetchClient::default();
            let progress_calls = client.progress.clone();
            install_fake_clients(client);
            let (ctx, _root) = context(fake.client(), clock.clone());
            let body = parent_body();
            let first_args = args(&ctx, body);
            let mut staged = StagedStatus::new(first_args.status());
            let handled = maybe_recover_orphan_claim(
                &ctx,
                &first_args,
                first_args.status().unwrap_or(&Value::Null),
                "bench-prod",
                "benchmark",
                "aiperf-benchmark",
                "benchmark",
                first_args.status().and_then(|status| status.get("phase")),
                "bench-prod/benchmark@job-uid",
                &mut staged,
            )
            .await
            .unwrap();
            assert!(!handled);
            assert!(progress_calls.borrow().is_empty());
            uninstall_clients();

            // Claim + terminal phase: nothing to recover.
            let fake = FakeKube::start().await;
            let mut live = parent_body();
            live["status"]["phase"] = json!("Completed");
            live["metadata"]["annotations"] =
                json!({"aiperf.nvidia.com/completion-claimed": stamp(0.0)});
            insert_parent(&fake, live.clone());
            insert_jobset(&fake, owned_jobset());
            install_fake_clients(FakeFetchClient::default());
            let (ctx, _root) = context(fake.client(), clock);
            let terminal_args = args(&ctx, live.clone());
            let mut staged = StagedStatus::new(terminal_args.status());
            let handled = maybe_recover_orphan_claim(
                &ctx,
                &terminal_args,
                terminal_args.status().unwrap_or(&Value::Null),
                "bench-prod",
                "benchmark",
                "aiperf-benchmark",
                "benchmark",
                Some(&json!("Completed")),
                "bench-prod/benchmark@job-uid",
                &mut staged,
            )
            .await
            .unwrap();
            assert!(!handled);
            uninstall_clients();
        });
    }

    #[test]
    fn orphan_claim_recovery_defers_while_the_benchmark_is_in_flight() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut live = parent_body();
            live["metadata"]["annotations"] =
                json!({"aiperf.nvidia.com/completion-claimed": stamp(0.0)});
            insert_parent(&fake, live.clone());
            insert_jobset(&fake, owned_jobset());
            // The controller pod is alive and NOT terminated; the JobSet is
            // still running: no completion evidence.
            let pod = json!({
                "metadata": {
                    "name": "aiperf-benchmark-controller-0",
                    "namespace": "bench-prod",
                    "labels": {
                        "jobset.sigs.k8s.io/jobset-name": "aiperf-benchmark",
                        "jobset.sigs.k8s.io/replicatedjob-name": "controller",
                    },
                },
                "status": {"containerStatuses": [{
                    "name": "controller", "state": {"running": {}},
                }]},
            });
            fake.insert(
                "",
                "v1",
                "pods",
                "bench-prod",
                "aiperf-benchmark-controller-0",
                pod,
            );
            install_fake_clients(FakeFetchClient::default());
            let (ctx, _root) = context(fake.client(), clock);
            let args = args(&ctx, live.clone());
            let mut staged = StagedStatus::new(args.status());
            let handled = maybe_recover_orphan_claim(
                &ctx,
                &args,
                args.status().unwrap_or(&Value::Null),
                "bench-prod",
                "benchmark",
                "aiperf-benchmark",
                "benchmark",
                Some(&json!("Running")),
                "bench-prod/benchmark@job-uid",
                &mut staged,
            )
            .await
            .unwrap();
            assert!(!handled, "no evidence yet; the next tick retries");
            assert!(staged.is_empty());
            uninstall_clients();
        });
    }

    #[test]
    fn orphan_claim_recovery_reruns_completion_when_the_benchmark_is_done() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut live = parent_body();
            live["metadata"]["annotations"] =
                json!({"aiperf.nvidia.com/completion-claimed": stamp(0.0)});
            insert_parent(&fake, live.clone());
            insert_jobset(&fake, owned_jobset());
            // The controller container terminated: positive evidence.
            let pod = json!({
                "metadata": {
                    "name": "aiperf-benchmark-controller-0",
                    "namespace": "bench-prod",
                    "labels": {
                        "jobset.sigs.k8s.io/jobset-name": "aiperf-benchmark",
                        "jobset.sigs.k8s.io/replicatedjob-name": "controller",
                    },
                },
                "status": {"containerStatuses": [
                    {"name": "controller", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}},
                    {"name": "results-sidecar", "state": {"running": {}}},
                ]},
            });
            fake.insert(
                "",
                "v1",
                "pods",
                "bench-prod",
                "aiperf-benchmark-controller-0",
                pod,
            );
            let client = FakeFetchClient {
                written: vec![
                    (
                        "profile_export_aiperf.json".to_owned(),
                        br#"{"metrics": {"request_throughput": {"avg": 1.0}}}"#.to_vec(),
                    ),
                    (
                        "profile_export_aiperf.csv".to_owned(),
                        b"metric,value
"
                        .to_vec(),
                    ),
                ],
                ..Default::default()
            };
            let shutdown_calls = client.shutdown_calls.clone();
            let closes = install_fake_clients(client);
            let (ctx, _root) = context(fake.client(), clock.clone());
            let (sink, poster, recorded) = recording_events(&clock);
            let args = args_with_events(&ctx, live.clone(), sink);
            let patch_cell = args.patch.clone();
            let mut staged = StagedStatus::new(args.status());
            let handled = maybe_recover_orphan_claim(
                &ctx,
                &args,
                args.status().unwrap_or(&Value::Null),
                "bench-prod",
                "benchmark",
                "aiperf-benchmark",
                "benchmark",
                Some(&json!("Running")),
                "bench-prod/benchmark@job-uid",
                &mut staged,
            )
            .await
            .unwrap();
            assert!(handled, "claim + non-terminal + done => recovery ran");
            staged.finalize(EPOCH);
            assert_eq!(staged.staged().get("phase"), Some(&json!("Completed")));
            assert_eq!(
                *shutdown_calls.borrow(),
                1,
                "the controller gets the shutdown"
            );
            assert_eq!(
                closes.borrow().as_slice(),
                &["bench-prod/benchmark@job-uid".to_owned()],
                "recovery closes the cached client"
            );
            assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 1);
            let _ = patch_cell;
            settle().await;
            poster.stop().await;
            assert!(
                recorded
                    .borrow()
                    .iter()
                    .any(|(_, reason, _)| reason == "ResultsStored"),
                "completion published its events: {:?}",
                recorded.borrow()
            );
            uninstall_clients();
        });
    }

    /// A claimed CR whose execution ConfigMap is gone can never converge.
    ///
    /// The monitor tick runs orphan-claim recovery before the timeout gate, so
    /// a permanent artifact-identity failure must terminalize the CR rather
    /// than return an error: an error ends the tick before the timeout is
    /// evaluated and orphan recovery re-fails on every tick, stranding the CR
    /// in a non-terminal phase.
    #[test]
    fn orphan_claim_recovery_fails_the_job_when_the_run_config_map_is_gone() {
        run_local(async {
            completion::clear_claim_state("bench-prod/benchmark@job-uid");
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut live = parent_body();
            live["metadata"]["annotations"] =
                json!({"aiperf.nvidia.com/completion-claimed": stamp(0.0)});
            // The CR is present but its immutable execution ConfigMap is not:
            // `insert_parent` would seed both, so insert the CR alone.
            fake.insert(
                "aiperf.nvidia.com",
                "v1alpha1",
                "aiperfjobs",
                "bench-prod",
                "benchmark",
                live.clone(),
            );
            insert_jobset(&fake, owned_jobset());
            // The controller container terminated: positive completion
            // evidence, so the recovery gate fires.
            let pod = json!({
                "metadata": {
                    "name": "aiperf-benchmark-controller-0",
                    "namespace": "bench-prod",
                    "labels": {
                        "jobset.sigs.k8s.io/jobset-name": "aiperf-benchmark",
                        "jobset.sigs.k8s.io/replicatedjob-name": "controller",
                    },
                },
                "status": {"containerStatuses": [
                    {"name": "controller", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}},
                ]},
            });
            fake.insert(
                "",
                "v1",
                "pods",
                "bench-prod",
                "aiperf-benchmark-controller-0",
                pod,
            );
            install_fake_clients(FakeFetchClient::default());
            let (ctx, _root) = context(fake.client(), clock.clone());
            let (sink, poster, recorded) = recording_events(&clock);
            let args = args_with_events(&ctx, live.clone(), sink);
            let mut staged = StagedStatus::new(args.status());
            let handled = maybe_recover_orphan_claim(
                &ctx,
                &args,
                args.status().unwrap_or(&Value::Null),
                "bench-prod",
                "benchmark",
                "aiperf-benchmark",
                "benchmark",
                Some(&json!("Running")),
                "bench-prod/benchmark@job-uid",
                &mut staged,
            )
            .await
            .expect("an unverifiable ConfigMap terminalizes instead of erroring");
            assert!(handled, "claim + non-terminal + done => recovery ran");
            staged.finalize(EPOCH);
            assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
            assert!(
                staged.staged()["error"]
                    .as_str()
                    .is_some_and(|error| error.contains("ConfigMap")),
                "the failure names the artifact-identity cause: {:?}",
                staged.staged().get("error")
            );
            settle().await;
            poster.stop().await;
            assert!(
                recorded
                    .borrow()
                    .iter()
                    .any(|(_, reason, _)| reason == "ResultsFailed"),
                "the failure is announced: {:?}",
                recorded.borrow()
            );
            uninstall_clients();
        });
    }

    #[test]
    fn sidecar_recovery_claims_before_downloading_and_completes() {
        for stem in [
            None,
            Some("sweep-e2e"),
            Some("profile_export"),
            Some("profile_export_aiperf"),
        ] {
            for is_child in [false, true] {
                run_local(async move {
                    completion::clear_claim_state("bench-prod/benchmark@job-uid");
                    let (_sim_clock, clock) = sim("a");
                    let fake = FakeKube::start().await;
                    let mut body = parent_body();
                    if is_child {
                        use sha2::{Digest as _, Sha256};
                        let run = json!({"kind": "aiperf.controller-projection", "version": 1, "projection": {"run": {"cfg": {"artifacts": {"export_stem": stem}}}, "slots": []}}).to_string();
                        body["metadata"]["annotations"] = json!({
                            "aiperf.nvidia.com/private-sweep-child": "v1",
                            "aiperf.nvidia.com/private-run-config": "aiperf-benchmark-config",
                            "aiperf.nvidia.com/private-run-digest": format!("sha256:{:x}", Sha256::digest(run.as_bytes())),
                            "aiperf.nvidia.com/private-sweep-name": "sweep",
                            "aiperf.nvidia.com/private-sweep-uid": "sweep-uid",
                            "aiperf.nvidia.com/private-sweep-generation": "1",
                            "aiperf.nvidia.com/private-worker-replicas": "1",
                            "aiperf.nvidia.com/private-total-workers": "1",
                            "aiperf.nvidia.com/private-remote-dataset": "false"
                        });
                        body["metadata"]["ownerReferences"] = json!([{"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep", "name": "sweep", "uid": "sweep-uid", "controller": true}]);
                    }
                    insert_parent(&fake, body.clone());
                    insert_run_config(&fake, &body, stem);
                    let base = stem.unwrap_or("profile_export_aiperf");
                    insert_jobset(&fake, owned_jobset());
                    let client = FakeFetchClient {
                        lists: RefCell::new(VecDeque::from([Ok(Some(vec![
                            json!({"name": format!("{base}.json"), "size": 10}),
                            json!({"name": format!("{base}.csv"), "size": 10}),
                        ]))])),
                        written: vec![
                            (
                                format!("{base}.json").to_owned(),
                                br#"{"metrics": {"request_throughput": {"avg": 1.0}}}"#.to_vec(),
                            ),
                            (
                                format!("{base}.csv").to_owned(),
                                b"metric,value
"
                                .to_vec(),
                            ),
                        ],
                        ..Default::default()
                    };
                    let download_calls = client.download_calls.clone();
                    install_fake_clients(client);
                    let (ctx, _root) = context(fake.client(), clock);
                    let args = args(&ctx, body);
                    let mut staged = StagedStatus::new(args.status());
                    let handled = maybe_recover_exported_results_from_sidecar(
                        &ctx,
                        &args,
                        "bench-prod",
                        "benchmark",
                        "aiperf-benchmark",
                        "benchmark",
                        args.status().unwrap_or(&Value::Null),
                        "bench-prod/benchmark@job-uid",
                        &mut staged,
                    )
                    .await
                    .unwrap();
                    assert!(handled);
                    assert_eq!(*download_calls.borrow(), 1);
                    // The claim landed on the CR before the download ran.
                    let stored = fake
                        .get(&(
                            "aiperf.nvidia.com".into(),
                            "v1alpha1".into(),
                            "aiperfjobs".into(),
                            "bench-prod".into(),
                            "benchmark".into(),
                        ))
                        .expect("parent");
                    assert!(
                        stored["metadata"]["annotations"]
                            .get("aiperf.nvidia.com/completion-claimed")
                            .is_some(),
                        "the claim is durable before the download"
                    );
                    staged.finalize(EPOCH);
                    assert_eq!(staged.staged().get("phase"), Some(&json!("Completed")));
                    let epoch =
                        aiperf_results::results_layout::epoch_key_from_body(&args.body).unwrap();
                    let dest = aiperf_results::results_layout::run_dir(
                        ctx.results_dir(),
                        "bench-prod",
                        "benchmark",
                        &epoch,
                    );
                    assert!(dest.join(format!("{base}.json")).is_file());
                    assert_eq!(
                        staged.staged()["results"]["metrics"]["request_throughput"]["avg"],
                        json!(1.0)
                    );
                    uninstall_clients();
                });
            }
        }
    }

    #[test]
    fn sidecar_recovery_checkpoint_only_listing_does_not_resolve_config() {
        for listing in [
            vec![],
            vec![json!({"name": "checkpoints/partial.json", "size": 10})],
        ] {
            run_local(async move {
                let (_sim_clock, clock) = sim("a");
                let fake = FakeKube::start().await;
                let body = parent_body();
                insert_parent(&fake, body.clone());
                // Resolving this ConfigMap would fail verification.
                insert_run_config(&fake, &body, Some("checkpoints/invalid"));
                let client = FakeFetchClient {
                    lists: RefCell::new(VecDeque::from([Ok(Some(listing))])),
                    ..Default::default()
                };
                let download_calls = client.download_calls.clone();
                install_fake_clients(client);
                let (ctx, _root) = context(fake.client(), clock);
                let args = args(&ctx, body);
                let mut staged = StagedStatus::new(args.status());
                let before = staged.staged().clone();
                let handled = maybe_recover_exported_results_from_sidecar(
                    &ctx,
                    &args,
                    "bench-prod",
                    "benchmark",
                    "aiperf-benchmark",
                    "benchmark",
                    args.status().unwrap_or(&Value::Null),
                    "bench-prod/benchmark@job-uid",
                    &mut staged,
                )
                .await
                .unwrap();
                assert!(!handled);
                assert_eq!(*download_calls.borrow(), 0);
                assert_eq!(staged.staged(), &before);
                assert!(fake.requests().is_empty(), "no ConfigMap GET or claim");
                uninstall_clients();
            });
        }
    }

    #[test]
    fn sidecar_recovery_without_key_exports_does_not_claim() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            insert_parent(&fake, parent_body());
            insert_run_config(&fake, &parent_body(), Some("sweep-e2e"));
            let client = FakeFetchClient {
                lists: RefCell::new(VecDeque::from([Ok(Some(vec![
                    json!({"name": "partial.json", "size": 10}),
                    json!({"name": "profile_export_aiperf.json", "size": 10}),
                ]))])),
                ..Default::default()
            };
            let download_calls = client.download_calls.clone();
            install_fake_clients(client);
            let (ctx, _root) = context(fake.client(), clock);
            let args = args(&ctx, parent_body());
            let mut staged = StagedStatus::new(args.status());
            let handled = maybe_recover_exported_results_from_sidecar(
                &ctx,
                &args,
                "bench-prod",
                "benchmark",
                "aiperf-benchmark",
                "benchmark",
                args.status().unwrap_or(&Value::Null),
                "bench-prod/benchmark@job-uid",
                &mut staged,
            )
            .await
            .unwrap();
            assert!(!handled);
            assert_eq!(*download_calls.borrow(), 0, "no claim, no download");
            assert!(status_patches(&fake, "benchmark").is_empty());
            uninstall_clients();
        });
    }

    #[test]
    fn terminated_controller_salvage_honors_cancellation_before_the_claim() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            seed_pod_chain(&fake, parent_body(), terminated_pod());
            let client = FakeFetchClient::default();
            let download_calls = client.download_calls.clone();
            install_fake_clients(client);
            let (ctx, _root) = context(fake.client(), clock);
            let key = CancellationRegistry::job_key("bench-prod", "benchmark", Some("job-uid"));
            ctx.cancellation().request(&key);
            let mut staged = StagedStatus::new(None);
            let pod = terminated_pod();
            let handled = maybe_recover_terminated_controller(
                &ctx,
                &pod_args(&ctx, parent_body(), EventSink::detached()),
                &json!({"phase": "Running"}),
                "bench-prod",
                "aiperf-benchmark",
                "benchmark",
                &key,
                "benchmark",
                Some(&pod),
                true,
                &mut staged,
            )
            .await
            .unwrap();
            assert!(handled, "handled as a no-op");
            assert!(staged.is_empty(), "no claim, no fetch, no side effects");
            assert_eq!(*download_calls.borrow(), 0);
            assert!(
                fake.requests()
                    .iter()
                    .all(|request| request.method == "GET"),
                "only the owner-chain reads ran"
            );
            uninstall_clients();
        });
    }

    #[test]
    fn worker_dataset_retry_history_is_not_terminal() {
        let pod = json!({"status": {"containerStatuses": [{
            "name": "worker-group", "restartCount": 1,
            "state": {"running": {"startedAt": stamp(1.0)}},
            "lastState": {"terminated": {
                "exitCode": 1, "reason": "Error",
                "message": "[dataset-manager pod] transient dataset failure"
            }}
        }]}});
        assert!(terminated_dataset_info(&pod).is_none());
    }

    #[test]
    fn worker_dataset_failure_skips_checkpoint_recovery_without_a_sidecar() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let mut pod = terminated_pod();
            pod["status"]["containerStatuses"] = json!([{
                "name": "worker-group", "restartCount": 0,
                "state": {"terminated": {
                    "exitCode": 1, "reason": "Error",
                    "message": "[dataset-manager pod] rejected https://bucket.test/data?X-Amz-Signature=worker-canary"
                }}
            }]);
            seed_pod_chain(&fake, parent_body(), pod.clone());
            let client = FakeFetchClient::default();
            let download_calls = client.download_calls.clone();
            install_fake_clients(client);
            let (ctx, _root) = context(fake.client(), clock);
            let key = CancellationRegistry::job_key("bench-prod", "benchmark", Some("job-uid"));
            let mut staged = StagedStatus::new(None);
            let handled = maybe_recover_terminated_controller(
                &ctx,
                &pod_args(&ctx, parent_body(), EventSink::detached()),
                &json!({"phase": "Running"}),
                "bench-prod",
                "aiperf-benchmark",
                "benchmark",
                &key,
                "benchmark",
                Some(&pod),
                true,
                &mut staged,
            )
            .await
            .unwrap();
            assert!(handled);
            assert_eq!(*download_calls.borrow(), 0, "no checkpoint/result download");
            let staged = staged.staged();
            assert_eq!(staged["phase"], json!("Failed"));
            assert_eq!(staged["conditions"][0]["type"], json!("DatasetReady"));
            assert_eq!(staged["conditions"][0]["status"], json!("False"));
            assert_eq!(
                staged["conditions"][0]["reason"],
                json!("DatasetUnavailable")
            );
            let staged_json = serde_json::to_string(&staged).expect("serialize staged status");
            assert!(!staged_json.contains("worker-canary"));
            assert!(staged.get("resultsAvailable").is_none());
            uninstall_clients();
        });
    }

    #[test]
    fn failed_harvest_rerun_after_exhausted_final_commit_recovers_exports_from_disk() {
        run_local(async {
            let key = "bench-prod/benchmark@job-uid";
            completion::clear_claim_state(key);
            let _claims = ClaimStateGuard(key);
            let _clients = FetchClientsGuard;
            let (_sim_clock, clock) = sim("harvest-final-commit-exhausted");
            let fake = Rc::new(FakeKube::start().await);
            let mut body = parent_body();
            body["metadata"]["annotations"] = json!({annotations::COMPLETION_CLAIMED: EPOCH});
            body["spec"]["keepFailedPods"] = json!(true);
            body["status"]["phase"] = json!("Failed");
            body["status"]["controllerFailure"] = json!("executor failed");
            body["status"]["completionTime"] = json!(EPOCH);
            insert_parent(&fake, body.clone());
            insert_jobset(&fake, owned_jobset());
            let env = BTreeMap::from([
                ("AIPERF_RESULTS_RETRY_DELAY".to_owned(), "0".to_owned()),
                (
                    "AIPERF_OPERATOR_RECONCILE_CONFLICT_RETRY_DELAY_SECONDS".to_owned(),
                    "0".to_owned(),
                ),
            ]);
            let (ctx, _root) = context_with(fake.client(), clock, &env);
            let status_path = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark/status";
            let object_key = (
                "aiperf.nvidia.com".into(),
                "v1alpha1".into(),
                "aiperfjobs".into(),
                "bench-prod".into(),
                "benchmark".into(),
            );
            // First attempt: complete exports reach disk, then every final
            // fenced commit conflicts until the attempt budget is spent.
            // The fetch loop may call download more than once; script the
            // conflicts only on the first call so none leak into the retry.
            let fake_in_callback = Rc::clone(&fake);
            let scripted = std::cell::Cell::new(false);
            let client = FakeFetchClient {
                shutdown_response: Some(false),
                written: vec![
                    (
                        "profile_export_aiperf.json".to_owned(),
                        br#"{"metrics": {"request_throughput": {"avg": 1.0}}}"#.to_vec(),
                    ),
                    (
                        "profile_export_aiperf.csv".to_owned(),
                        b"metric,value\n".to_vec(),
                    ),
                ],
                before_download: Some(Box::new(move || {
                    if scripted.replace(true) {
                        return;
                    }
                    for _ in 0..FAILED_HARVEST_COMMIT_ATTEMPTS {
                        fake_in_callback.reply(
                            Some("PATCH"),
                            Some(status_path),
                            409,
                            json!({"apiVersion": "v1", "kind": "Status", "status": "Failure", "reason": "Conflict", "code": 409}),
                        );
                    }
                })),
                ..Default::default()
            };
            let first_downloads = client.download_calls.clone();
            install_fake_clients(client);
            let error = handle_controller_failure_event(&ctx, args(&ctx, body.clone()))
                .await
                .unwrap_err();
            assert!(matches!(error, HandlerError::Temporary { .. }), "{error:?}");
            assert!(*first_downloads.borrow() > 0);
            let conflicts = fake
                .trace()
                .iter()
                .filter(|(method, path, code)| {
                    method == "PATCH" && path.split('?').next() == Some(status_path) && *code == 409
                })
                .count();
            assert_eq!(
                conflicts,
                FAILED_HARVEST_COMMIT_ATTEMPTS as usize,
                "every scripted conflict must be spent by the first attempt: {:?}",
                fake.trace()
            );
            let after_first = fake.get(&object_key).unwrap();
            assert!(
                !after_first["status"]["conditions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|c| c["type"] == "ResultsAvailable" && c["status"] == "True"),
                "the exhausted final commit must not have recorded results"
            );
            // The retry finds the controller and its sidecar gone: metrics
            // and downloads are both unavailable.
            let client = FakeFetchClient {
                shutdown_response: Some(false),
                metrics: Some(Err("controller unreachable".to_owned())),
                downloads: RefCell::new(VecDeque::from(vec![
                    Err("sidecar unreachable".to_owned());
                    16
                ])),
                ..Default::default()
            };
            let retry_metrics = client.metrics_calls.clone();
            let retry_downloads = client.download_calls.clone();
            let retry_lists = client.list_calls.clone();
            install_fake_clients(client);
            handle_controller_failure_event(&ctx, args(&ctx, after_first))
                .await
                .unwrap();
            assert!(
                *retry_metrics.borrow() + *retry_downloads.borrow() + *retry_lists.borrow() > 0,
                "the retry must reach the unavailable controller endpoints"
            );
            let stored = fake.get(&object_key).unwrap();
            assert_eq!(stored["status"]["phase"], "Failed");
            assert_eq!(stored["status"]["completionTime"], EPOCH);
            let results = stored["status"]["conditions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["type"] == "ResultsAvailable")
                .expect("ResultsAvailable after retry");
            assert_eq!(results["status"], "True", "{results}");
            assert_eq!(results["reason"], "TerminalFailureResultsStored");
            assert!(!fake.requests().iter().any(|r| r.method == "DELETE"));
        });
    }

    #[test]
    fn failed_harvest_records_results_despite_a_late_cancel_on_the_terminal_run() {
        run_local(async {
            let key = "bench-prod/benchmark@job-uid";
            completion::clear_claim_state(key);
            let _claims = ClaimStateGuard(key);
            let _clients = FetchClientsGuard;
            let (_sim_clock, clock) = sim("harvest-late-cancel");
            let fake = FakeKube::start().await;
            let mut body = parent_body();
            body["metadata"]["annotations"] = json!({annotations::COMPLETION_CLAIMED: EPOCH});
            body["spec"]["keepFailedPods"] = json!(true);
            body["status"]["phase"] = json!("Failed");
            body["status"]["controllerFailure"] = json!("executor failed");
            body["status"]["completionTime"] = json!(EPOCH);
            insert_parent(&fake, body.clone());
            insert_jobset(&fake, owned_jobset());
            let env = BTreeMap::from([("AIPERF_RESULTS_RETRY_DELAY".to_owned(), "0".to_owned())]);
            let (ctx, _root) = context_with(fake.client(), clock, &env);
            let object_key = (
                "aiperf.nvidia.com".into(),
                "v1alpha1".into(),
                "aiperfjobs".into(),
                "bench-prod".into(),
                "benchmark".into(),
            );
            // The user cancels after the claim, while exports are streaming.
            let store = fake.handle();
            let cancel_key = object_key.clone();
            let client = FakeFetchClient {
                shutdown_response: Some(false),
                written: vec![
                    (
                        "profile_export_aiperf.json".to_owned(),
                        br#"{"metrics": {"request_throughput": {"avg": 1.0}}}"#.to_vec(),
                    ),
                    (
                        "profile_export_aiperf.csv".to_owned(),
                        b"metric,value\n".to_vec(),
                    ),
                ],
                before_download: Some(Box::new(move || {
                    let mut live = store.get(&cancel_key).unwrap();
                    live["spec"]["cancel"] = json!(true);
                    store.insert(
                        "aiperf.nvidia.com",
                        "v1alpha1",
                        "aiperfjobs",
                        "bench-prod",
                        "benchmark",
                        live,
                    );
                })),
                ..Default::default()
            };
            install_fake_clients(client);
            handle_controller_failure_event(&ctx, args(&ctx, body))
                .await
                .unwrap();
            let stored = fake.get(&object_key).unwrap();
            assert_eq!(stored["spec"]["cancel"], true);
            assert_eq!(stored["status"]["phase"], "Failed");
            assert_eq!(stored["status"]["completionTime"], EPOCH);
            let results = stored["status"]["conditions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["type"] == "ResultsAvailable")
                .expect("harvested results must be recorded despite the late cancel");
            assert_eq!(results["status"], "True", "{results}");
            assert_eq!(results["reason"], "TerminalFailureResultsStored");
        });
    }

    #[test]
    fn failed_harvest_commit_keeps_live_verdict_except_accepted_cancel_upgrade() {
        run_local(async {
            for (phase, proposed, expected) in [
                ("Failed", "Completed", "Failed"),
                ("Failed", "Cancelled", "Cancelled"),
                ("Completed", "Failed", "Completed"),
                ("Cancelled", "Failed", "Cancelled"),
            ] {
                let (_sim_clock, clock) = sim("harvest-authority");
                let fake = FakeKube::start().await;
                let mut body = parent_body();
                body["status"]["phase"] = json!(phase);
                body["status"]["controllerFailure"] = json!("executor failed");
                body["status"]["error"] = json!("live dataset cause");
                body["status"]["completionTime"] = json!(EPOCH);
                body["status"]["conditions"] =
                    json!([{"type":"Failed","status":"True","message":"live dataset cause"}]);
                insert_parent(&fake, body.clone());
                let (ctx, _root) = context(fake.client(), clock);
                let event_args = args(&ctx, body.clone());
                let staged = json!({"phase": proposed, "error": if proposed == "Cancelled" {Value::Null} else {json!("stale harvest cause")},
                    "completionTime": "2030-01-01T00:00:00Z", "conditions": [{"type":"Failed","status":"False","message":"stale harvest cause"}]});
                let committed = commit_failed_harvest_status(
                    &ctx,
                    &event_args,
                    &body,
                    staged.as_object().unwrap(),
                    "bench-prod/benchmark@job-uid",
                    "executor failed",
                    true,
                )
                .await
                .unwrap();
                assert_eq!(committed, phase == "Failed");
                let stored = fake
                    .get(&(
                        "aiperf.nvidia.com".into(),
                        "v1alpha1".into(),
                        "aiperfjobs".into(),
                        "bench-prod".into(),
                        "benchmark".into(),
                    ))
                    .unwrap();
                assert_eq!(stored["status"]["phase"], expected);
                assert_eq!(stored["status"]["completionTime"], EPOCH);
                if proposed == "Cancelled" {
                    assert!(stored["status"].get("error").is_none());
                    assert_eq!(stored["status"]["conditions"][0]["status"], "False");
                } else {
                    assert_eq!(stored["status"]["error"], "live dataset cause");
                    assert_eq!(
                        stored["status"]["conditions"][0]["message"],
                        "live dataset cause"
                    );
                }
            }
            let (_sim_clock, clock) = sim("harvest-observation-only");
            let fake = FakeKube::start().await;
            let mut body = parent_body();
            body["status"]["phase"] = json!("Failed");
            body["status"]["controllerFailure"] = json!("executor failed");
            insert_parent(&fake, body.clone());
            let (ctx, _root) = context(fake.client(), clock);
            let event_args = args(&ctx, body.clone());
            let staged = json!({"conditions": [{"type":"WorkersStopped","status":"Unknown"}]});
            commit_failed_harvest_status(
                &ctx,
                &event_args,
                &body,
                staged.as_object().unwrap(),
                "bench-prod/benchmark@job-uid",
                "executor failed",
                true,
            )
            .await
            .unwrap();
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .unwrap();
            assert!(
                stored["status"].get("error").is_none(),
                "an observation-only commit must not invent terminal error text"
            );
        });
    }

    #[test]
    fn failed_harvest_preserves_dataset_enrichment_across_shutdown_grace_and_conflict() {
        for conflict in [false, true] {
            run_local(async move {
                let key = "bench-prod/benchmark@job-uid";
                completion::clear_claim_state(key);
                let _claims = ClaimStateGuard(key);
                let _clients = FetchClientsGuard;
                uninstall_clients();
                let (sim_clock, clock) = sim("harvest-dataset-race");
                let fake = FakeKube::start().await;
                let mut parent = parent_body();
                parent["metadata"]["annotations"] = json!({annotations::COMPLETION_CLAIMED: EPOCH});
                parent["spec"]["keepFailedPods"] = json!(true);
                parent["status"]["phase"] = json!("Failed");
                parent["status"]["controllerFailure"] = json!("executor failed");
                parent["status"]["error"] =
                    json!("Controller reported fatal failure: executor failed");
                parent["status"]["completionTime"] = json!(EPOCH);
                let mut pod = terminated_pod();
                pod["status"]["containerStatuses"][0]["state"]["terminated"] = json!({
                    "exitCode": 1, "reason": "Error",
                    "message": "[dataset-manager pod] HTTP 401 https://bucket.test/data?X-Amz-Signature=late-dataset-canary"
                });
                seed_pod_chain(&fake, parent.clone(), pod.clone());
                let env = BTreeMap::from([
                    ("AIPERF_RESULTS_RETRY_DELAY".to_owned(), "0".to_owned()),
                    (
                        "AIPERF_OPERATOR_RECONCILE_CONFLICT_RETRY_DELAY_SECONDS".to_owned(),
                        "0".to_owned(),
                    ),
                ]);
                let (ctx, _root) = context_with(fake.client(), clock, &env);
                let (tx, rx) = tokio::sync::oneshot::channel();
                let tx = RefCell::new(Some(tx));
                let client = FakeFetchClient {
                    before_shutdown: Some(Box::new(move || {
                        tx.borrow_mut().take().unwrap().send(()).unwrap();
                    })),
                    ..Default::default()
                };
                let downloads = client.download_calls.clone();
                install_fake_clients(client);
                completion::mark_shutdown_sent(key);
                let watcher_args = args(&ctx, parent);
                let watcher = handle_controller_failure_event(&ctx, watcher_args.clone());
                tokio::pin!(watcher);
                tokio::select! {
                    result = &mut watcher => panic!("watcher skipped shutdown grace: {result:?}"),
                    requested = rx => requested.unwrap(),
                }
                handle_pod_recovery_event(&ctx, pod_args(&ctx, pod, EventSink::detached()))
                    .await
                    .unwrap();
                let object_key = (
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                );
                let enriched = fake.get(&object_key).unwrap();
                assert!(
                    enriched["status"]["error"]
                        .as_str()
                        .unwrap()
                        .contains("HTTP 401")
                );
                assert!(
                    enriched["status"]["conditions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|c| c["type"] == "DatasetReady" && c["status"] == "False")
                );
                let status_path = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark/status";
                let before = fake
                    .requests()
                    .iter()
                    .filter(|r| {
                        r.method == "PATCH" && r.path.split('?').next() == Some(status_path)
                    })
                    .count();
                if conflict {
                    fake.reply(Some("PATCH"), Some(status_path), 409, json!({"apiVersion": "v1", "kind": "Status", "status": "Failure", "reason": "Conflict", "code": 409}));
                }
                sim_clock.advance_to(5_000_000_000);
                watcher.await.unwrap();
                let mut final_body = fake.get(&object_key).unwrap();
                let overlay = watcher_args.patch.borrow().overlay.clone();
                assert!(overlay.pointer("/status/conditions").is_none());
                assert!(overlay.pointer("/status/error").is_none());
                // Reproduce the engine's later overlay application after both
                // writers finish; a stale conditions/error overlay must fail.
                json_patch::merge(&mut final_body, &overlay);
                assert_eq!(final_body["status"]["phase"], "Failed");
                assert_eq!(final_body["status"]["completionTime"], EPOCH);
                let conditions = final_body["status"]["conditions"].as_array().unwrap();
                for kind in ["Failed", "Complete"] {
                    let prior = enriched["status"]["conditions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|c| c["type"] == kind);
                    assert_eq!(
                        conditions.iter().find(|c| c["type"] == kind),
                        prior,
                        "terminal condition {kind} is not harvest-owned"
                    );
                }
                assert!(conditions.iter().any(|c| c["type"] == "DatasetReady"
                    && c["status"] == "False"
                    && c["reason"] == "DatasetUnavailable"));
                assert!(conditions.iter().any(|c| c["type"] == "WorkersStopped"
                    && c["status"] == "Unknown"
                    && c["reason"] == "ShutdownDeliveredExitUnconfirmed"));
                let failed = conditions.iter().find(|c| c["type"] == "Failed").unwrap();
                let failed_message = failed["message"].as_str().unwrap();
                assert!(
                    failed_message.contains(DATASET_MANAGER_POD_PREFIX)
                        && failed_message.contains("HTTP 401")
                );
                let error = final_body["status"]["error"].as_str().unwrap();
                assert!(error.contains(DATASET_MANAGER_POD_PREFIX) && error.contains("HTTP 401"));
                assert!(!final_body.to_string().contains("late-dataset-canary"));
                assert!(
                    *downloads.borrow() > 0,
                    "watcher must complete actual empty-download salvage"
                );
                let after = fake
                    .requests()
                    .iter()
                    .filter(|r| {
                        r.method == "PATCH" && r.path.split('?').next() == Some(status_path)
                    })
                    .count();
                assert_eq!(after - before, if conflict { 3 } else { 2 });
                assert!(!fake.requests().iter().any(|r| r.method == "DELETE"));
            });
        }
    }

    #[test]
    fn controller_failure_then_dataset_pod_event_preserves_terminal_fences() {
        let completed_at = "2026-01-01T00:00:01Z";
        for (phase, races_with_failure) in [
            ("Running", false),
            ("Running", true),
            ("Failed", false),
            ("Completed", false),
            ("Cancelled", false),
        ] {
            for dataset_failure in [false, true] {
                if races_with_failure && !dataset_failure {
                    continue;
                }
                run_local(async move {
                    let key = "bench-prod/benchmark@job-uid";
                    completion::clear_claim_state(key);
                    let _claim_state = ClaimStateGuard(key);
                    let _fetch_clients = FetchClientsGuard;
                    let (_sim_clock, clock) = sim("a");
                    let fake = FakeKube::start().await;
                    let mut parent = parent_body();
                    parent["status"]["phase"] = json!(phase);
                    parent["status"]["controllerFailure"] = json!("authored input failed");
                    parent["status"]["error"] = json!("Controller reported fatal failure");
                    let mut pod = terminated_pod();
                    if dataset_failure {
                        pod["status"]["containerStatuses"][0]["state"]["terminated"] = json!({
                            "exitCode": 1, "reason": "Error",
                            "message": "[dataset-manager pod] HTTP 401 https://bucket.test/data?X-Amz-Signature=late-dataset-canary"
                        });
                    }
                    if phase != "Running" {
                        parent["status"]["completionTime"] = json!(completed_at);
                    }
                    let snapshot = parent.clone();
                    if races_with_failure {
                        parent["status"]["phase"] = json!("Failed");
                        parent["status"]["completionTime"] = json!(completed_at);
                    }
                    seed_pod_chain(&fake, parent, pod.clone());
                    if races_with_failure {
                        // The first parent read returns Running; the final
                        // live status fence observes the field watch's Failed.
                        fake.reply(
                            Some("GET"),
                            Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark"),
                            200,
                            snapshot,
                        );
                    }
                    let client = FakeFetchClient::default();
                    let download_calls = client.download_calls.clone();
                    install_fake_clients(client);
                    let (ctx, _root) = context(fake.client(), clock);
                    completion::mark_shutdown_sent(key);
                    handle_pod_recovery_event(&ctx, pod_args(&ctx, pod, EventSink::detached()))
                        .await
                        .unwrap();
                    let stored = fake
                        .get(&(
                            "aiperf.nvidia.com".into(),
                            "v1alpha1".into(),
                            "aiperfjobs".into(),
                            "bench-prod".into(),
                            "benchmark".into(),
                        ))
                        .expect("parent after controller termination");
                    let enriches = matches!(phase, "Running" | "Failed") && dataset_failure;
                    assert_eq!(
                        stored["status"]["phase"],
                        if enriches { "Failed" } else { phase }
                    );
                    let condition =
                        stored["status"]["conditions"]
                            .as_array()
                            .and_then(|conditions| {
                                conditions
                                    .iter()
                                    .find(|condition| condition["type"] == "DatasetReady")
                            });
                    if enriches {
                        let condition = condition.expect("late dataset condition");
                        assert_eq!(condition["status"], "False");
                        assert_eq!(condition["reason"], "DatasetUnavailable");
                        let error = stored["status"]["error"].as_str().expect("error");
                        assert!(error.contains(DATASET_MANAGER_POD_PREFIX));
                        assert!(error.contains("HTTP 401"));
                    } else {
                        assert!(
                            condition.is_none(),
                            "unrelated terminal status is immutable"
                        );
                        assert_eq!(
                            stored["status"]["error"],
                            "Controller reported fatal failure"
                        );
                    }
                    if phase != "Running" || races_with_failure {
                        assert_eq!(stored["status"]["completionTime"], completed_at);
                    }
                    assert_eq!(*download_calls.borrow(), 0, "no artifact recovery");
                    assert!(stored["status"].get("resultsAvailable").is_none());
                    assert!(!stored.to_string().contains("late-dataset-canary"));
                    assert!(
                        fake.requests().iter().all(|request| {
                            !(request.method == "PATCH"
                                && request
                                    .path
                                    .split('?')
                                    .next()
                                    .unwrap_or("")
                                    .ends_with("/benchmark"))
                        }),
                        "no completion claim"
                    );
                });
            }
        }
    }

    #[test]
    fn dataset_enrichment_persists_while_a_failed_harvest_holds_the_guard() {
        run_local(async {
            let key = "bench-prod/benchmark@job-uid";
            completion::clear_claim_state(key);
            let _claims = ClaimStateGuard(key);
            let _clients = FetchClientsGuard;
            let (_sim_clock, clock) = sim("dataset-during-harvest");
            let fake = FakeKube::start().await;
            let mut body = parent_body();
            body["status"]["phase"] = json!("Failed");
            body["status"]["controllerFailure"] = json!("executor failed");
            body["status"]["completionTime"] = json!(EPOCH);
            let mut pod = terminated_pod();
            pod["status"]["containerStatuses"][0]["state"]["terminated"] = json!({
                "exitCode": 1, "reason": "Error",
                "message": "[dataset-manager pod] HTTP 401 https://bucket.test/data?X-Amz-Signature=busy-dataset-canary"
            });
            seed_pod_chain(&fake, body, pod.clone());
            let client = FakeFetchClient::default();
            let downloads = client.download_calls.clone();
            let closed = install_fake_clients(client);
            let (ctx, _root) = context(fake.client(), clock);
            completion::mark_shutdown_sent(key);
            let _active = completion::try_acquire_harvest(key).unwrap();
            handle_pod_recovery_event(&ctx, pod_args(&ctx, pod, EventSink::detached()))
                .await
                .unwrap();
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .unwrap();
            assert_eq!(stored["status"]["phase"], "Failed");
            assert_eq!(stored["status"]["completionTime"], EPOCH);
            assert!(
                stored["status"]["error"]
                    .as_str()
                    .unwrap()
                    .contains("HTTP 401")
            );
            assert!(
                stored["status"]["conditions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|c| c["type"] == "DatasetReady" && c["status"] == "False")
            );
            assert!(!stored.to_string().contains("busy-dataset-canary"));
            assert_eq!(*downloads.borrow(), 0);
            assert!(
                closed.borrow().is_empty(),
                "the active harvest owns its client"
            );
            assert!(completion::shutdown_sent_contains(key));
            assert!(completion::try_acquire_harvest(key).is_none());
            assert!(!fake.requests().iter().any(|r| {
                r.method == "PATCH"
                    && r.path
                        .split('?')
                        .next()
                        .is_some_and(|p| p.ends_with("/benchmark"))
            }));
        });
    }

    #[test]
    fn failed_harvest_retry_after_final_get_failure_recovers_retained_exports() {
        run_local(async {
            let mut completion_parent_gets = 0usize;
            for fail_final_get in [false, true] {
                let key = "bench-prod/benchmark@job-uid";
                completion::clear_claim_state(key);
                let _claims = ClaimStateGuard(key);
                let _clients = FetchClientsGuard;
                let (_sim_clock, clock) = sim("harvest-final-get-retry");
                let fake = Rc::new(FakeKube::start().await);
                let mut body = parent_body();
                body["metadata"]["annotations"] = json!({annotations::COMPLETION_CLAIMED: EPOCH});
                body["spec"]["keepFailedPods"] = json!(true);
                body["status"]["phase"] = json!("Failed");
                body["status"]["controllerFailure"] = json!("executor failed");
                body["status"]["completionTime"] = json!(EPOCH);
                insert_parent(&fake, body.clone());
                insert_jobset(&fake, owned_jobset());
                // Exercise every retry without parking the injected SimClock.
                let env = BTreeMap::from([
                    ("AIPERF_RESULTS_RETRY_DELAY".to_owned(), "0".to_owned()),
                    (
                        "AIPERF_OPERATOR_RECONCILE_STATE_RETRY_DELAY_SECONDS".to_owned(),
                        "0".to_owned(),
                    ),
                ]);
                let (ctx, _root) = context_with(fake.client(), clock, &env);
                let object_key = (
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                );
                let download_start = Rc::new(RefCell::new(None));
                let callback_start = Rc::clone(&download_start);
                let callback_fake = Rc::clone(&fake);
                let callback_key = object_key.clone();
                let scripted = std::cell::Cell::new(false);
                let client = FakeFetchClient {
                    shutdown_response: Some(false),
                    written: vec![
                        (
                            "profile_export_aiperf.json".to_owned(),
                            br#"{"metrics":{"request_throughput":{"avg":1.0}}}"#.to_vec(),
                        ),
                        (
                            "profile_export_aiperf.csv".to_owned(),
                            b"metric,value\n".to_vec(),
                        ),
                    ],
                    before_download: Some(Box::new(move || {
                        if scripted.replace(true) {
                            return;
                        }
                        let path = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark";
                        *callback_start.borrow_mut() = Some(callback_fake.trace().len());
                        if !fail_final_get {
                            return;
                        }
                        // A successful control identifies completion's full set of
                        // parent reads. Only the following harvest publication fails.
                        for _ in 0..completion_parent_gets - 1 {
                            callback_fake.reply(
                                Some("GET"),
                                Some(path),
                                200,
                                callback_fake.get(&callback_key).unwrap(),
                            );
                        }
                        for _ in 0..FAILED_HARVEST_COMMIT_ATTEMPTS {
                            callback_fake.reply(Some("GET"), Some(path), 503,
                            json!({"apiVersion":"v1","kind":"Status","status":"Failure","reason":"ServiceUnavailable","code":503}));
                        }
                    })),
                    ..Default::default()
                };
                install_fake_clients(client);
                let outcome = handle_controller_failure_event(&ctx, args(&ctx, body)).await;
                if !fail_final_get {
                    outcome.unwrap();
                    let trace = fake.trace();
                    let start = download_start.borrow().expect("download reached");
                    completion_parent_gets = trace.iter().skip(start).filter(|(method, path, _)|
                    method == "GET" && path.split('?').next() == Some("/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-prod/aiperfjobs/benchmark")
                ).count();
                    assert!(
                        completion_parent_gets > 1,
                        "completion probes precede final harvest publication"
                    );
                    let stored = fake.get(&object_key).unwrap();
                    assert!(
                        stored["status"]["conditions"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|c| c["type"] == "ResultsAvailable" && c["status"] == "True")
                    );
                    continue;
                }
                let error = outcome.unwrap_err();
                assert!(matches!(error, HandlerError::Temporary { .. }), "{error:?}");
                assert_eq!(
                    fake.trace()
                        .iter()
                        .filter(|(method, _, code)| method == "GET" && *code == 503)
                        .count(),
                    FAILED_HARVEST_COMMIT_ATTEMPTS as usize,
                    "all final-publication GET faults must be consumed before the handler retry"
                );
                let epoch = aiperf_results::results_layout::epoch_key_from_body(
                    &fake.get(&object_key).unwrap(),
                )
                .unwrap();
                let retained = aiperf_results::results_layout::run_dir(
                    ctx.results_dir(),
                    "bench-prod",
                    "benchmark",
                    &epoch,
                );
                assert!(
                    retained.join("profile_export_aiperf.json").is_file(),
                    "completion stored exports before the failed GET: {retained:?}"
                );
                let client = FakeFetchClient {
                    shutdown_response: Some(false),
                    metrics: Some(Err("controller unreachable".to_owned())),
                    downloads: RefCell::new(VecDeque::from(vec![
                        Err(
                            "sidecar unreachable".to_owned()
                        );
                        16
                    ])),
                    ..Default::default()
                };
                install_fake_clients(client);
                let retry = args(&ctx, fake.get(&object_key).unwrap());
                handle_controller_failure_event(&ctx, retry.clone())
                    .await
                    .unwrap();
                assert!(retry.patch.borrow().is_empty());
                let stored = fake.get(&object_key).unwrap();
                let status = &stored["status"];
                assert_eq!(status["phase"], "Failed");
                assert_eq!(status["completionTime"], EPOCH);
                assert!(
                    status["conditions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|c| c["type"] == "ResultsAvailable"
                            && c["status"] == "True"
                            && c["reason"] == "TerminalFailureResultsStored"),
                    "{status}"
                );
            }
        });
    }

    #[test]
    fn won_completion_claim_then_dataset_pod_event_leaves_completion_in_flight() {
        run_local(async {
            let key = "bench-prod/benchmark@job-uid";
            completion::clear_claim_state(key);
            let _claim_state = ClaimStateGuard(key);
            let _fetch_clients = FetchClientsGuard;
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            // A normal completion won its claim; the tick has not committed
            // Completed yet, and no controller fatal was reported.
            let mut parent = parent_body();
            parent["status"]["phase"] = json!("Running");
            let mut pod = terminated_pod();
            pod["status"]["containerStatuses"][0]["state"]["terminated"] = json!({
                "exitCode": 1, "reason": "Error",
                "message": "[dataset-manager pod] HTTP 403 https://bucket.test/data?X-Amz-Signature=expired-url-canary"
            });
            seed_pod_chain(&fake, parent, pod.clone());
            let client = FakeFetchClient::default();
            let download_calls = client.download_calls.clone();
            install_fake_clients(client);
            let (ctx, _root) = context(fake.client(), clock);
            completion::mark_shutdown_sent(key);
            handle_pod_recovery_event(&ctx, pod_args(&ctx, pod, EventSink::detached()))
                .await
                .unwrap();
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent after worker dataset termination");
            assert_eq!(stored["status"]["phase"], "Running", "no Failed commit");
            assert!(stored["status"].get("error").is_none());
            assert!(
                stored["status"]["conditions"]
                    .as_array()
                    .is_none_or(|conditions| {
                        conditions
                            .iter()
                            .all(|condition| condition["type"] != "DatasetReady")
                    }),
                "no dataset condition under a won claim"
            );
            assert!(
                completion::shutdown_sent_contains(key),
                "the in-flight completion keeps its claim"
            );
            assert_eq!(*download_calls.borrow(), 0, "no artifact recovery");
            assert!(!stored.to_string().contains("expired-url-canary"));
        });
    }

    #[test]
    fn jobset_failure_then_worker_dataset_event_enriches_terminal_status() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            let worker_pod = json!({
                "metadata": {
                    "name": "aiperf-benchmark-worker-group-0-0-0",
                    "namespace": "bench-prod",
                    "labels": {"jobset.sigs.k8s.io/jobset-name": "aiperf-benchmark"},
                    "ownerReferences": [{
                        "apiVersion": "batch/v1", "kind": "Job",
                        "name": "aiperf-benchmark-worker-group-0", "uid": "worker-job-uid",
                        "controller": true,
                    }],
                },
                "status": {"containerStatuses": [{
                    "name": "worker-group", "restartCount": 0,
                    "state": {"terminated": {
                        "exitCode": 1, "reason": "Error",
                        "message": "[dataset-manager pod] rejected https://bucket.test/data?X-Amz-Signature=terminal-worker-canary"
                    }}
                }]},
            });
            fake.insert(
                "batch",
                "v1",
                "jobs",
                "bench-prod",
                "aiperf-benchmark-worker-group-0",
                json!({
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "metadata": {
                        "name": "aiperf-benchmark-worker-group-0",
                        "uid": "worker-job-uid",
                        "ownerReferences": [{
                            "apiVersion": "jobset.x-k8s.io/v1alpha2", "kind": "JobSet",
                            "name": "aiperf-benchmark", "uid": "jobset-uid", "controller": true,
                        }],
                    },
                }),
            );
            fake.insert(
                "",
                "v1",
                "pods",
                "bench-prod",
                "aiperf-benchmark-worker-group-0-0-0",
                worker_pod.clone(),
            );
            insert_parent(&fake, parent_body());
            let client = FakeFetchClient::default();
            let download_calls = client.download_calls.clone();
            install_fake_clients(client);
            let (ctx, _root) = context(fake.client(), clock);

            let mut failed_jobset = owned_jobset();
            failed_jobset["status"] = json!({
                "conditions": [{
                    "type": "Failed", "status": "True",
                    "message": "worker dataset container failed",
                }],
                "replicatedJobsStatus": [
                    {"name": "controller", "failed": 1},
                    {"name": "workers", "failed": 1},
                ],
            });
            insert_jobset(&fake, failed_jobset.clone());
            handle_jobset_failure_event(
                &ctx,
                &EventSink::detached(),
                &parent_body(),
                &failed_jobset,
                "bench-prod",
                "benchmark",
            )
            .await
            .unwrap();

            let parent_key = || -> (String, String, String, String, String) {
                (
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                )
            };
            let stored = fake.get(&parent_key()).expect("parent after JobSet event");
            assert_eq!(stored["status"]["phase"], json!("Failed"));
            assert!(
                stored["status"]["conditions"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .all(|condition| condition["type"] != "DatasetReady"),
                "the controller-only JobSet event lacks the worker dataset cause"
            );

            handle_pod_recovery_event(&ctx, pod_args(&ctx, worker_pod, EventSink::detached()))
                .await
                .unwrap();

            let stored = fake.get(&parent_key()).expect("parent after worker event");
            assert_eq!(stored["status"]["phase"], json!("Failed"));
            assert!(
                stored["status"]["error"]
                    .as_str()
                    .expect("dataset failure error")
                    .contains(DATASET_MANAGER_POD_PREFIX)
            );
            let dataset_ready = stored["status"]["conditions"]
                .as_array()
                .expect("conditions")
                .iter()
                .find(|condition| condition["type"] == "DatasetReady")
                .expect("DatasetReady condition");
            assert_eq!(dataset_ready["status"], json!("False"));
            assert_eq!(dataset_ready["reason"], json!("DatasetUnavailable"));
            assert_eq!(*download_calls.borrow(), 0, "no checkpoint/result recovery");
            assert!(stored["status"].get("resultsAvailable").is_none());
            let status_json = serde_json::to_string(&stored["status"]).expect("serialize status");
            assert!(!status_json.contains("terminal-worker-canary"));
            uninstall_clients();
        });
    }

    fn terminated_pod() -> Value {
        json!({
            "metadata": {
                "name": "aiperf-benchmark-controller-0",
                "namespace": "bench-prod",
                "labels": {"jobset.sigs.k8s.io/jobset-name": "aiperf-benchmark"},
                "ownerReferences": [{
                    "apiVersion": "batch/v1", "kind": "Job",
                    "name": "aiperf-benchmark-controller-0", "uid": "job-1-uid",
                    "controller": true,
                }],
            },
            "status": {
                "containerStatuses": [
                    {"name": "controller", "restartCount": 0,
                     "state": {"terminated": {"exitCode": 137, "reason": "OOMKilled"}}},
                    {"name": "results-sidecar", "restartCount": 0,
                     "state": {"running": {"startedAt": stamp(0.0)}}},
                ],
            },
        })
    }

    #[test]
    fn terminated_controller_event_reaches_salvage_with_the_event_pod() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            seed_pod_chain(&fake, parent_body(), terminated_pod());
            let client = FakeFetchClient {
                written: vec![
                    (
                        "profile_export_aiperf.json".to_owned(),
                        br#"{"metrics": {"request_throughput": {"avg": 1.0}}}"#.to_vec(),
                    ),
                    (
                        "profile_export_aiperf.csv".to_owned(),
                        b"metric,value
"
                        .to_vec(),
                    ),
                ],
                ..Default::default()
            };
            let download_calls = client.download_calls.clone();
            install_fake_clients(client);
            let (ctx, _root) = context(fake.client(), clock);
            handle_pod_recovery_event(
                &ctx,
                pod_args(&ctx, terminated_pod(), EventSink::detached()),
            )
            .await
            .unwrap();
            // The watched pod drives the salvage without a pod list.
            assert!(
                !fake
                    .requests()
                    .iter()
                    .any(|request| { request.method == "GET" && request.path.contains("/pods?") }),
                "the event pod is used directly"
            );
            assert_eq!(
                *download_calls.borrow(),
                2,
                "the salvage supplements the primary harvest with the sidecar listing"
            );
            let stored = fake
                .get(&(
                    "aiperf.nvidia.com".into(),
                    "v1alpha1".into(),
                    "aiperfjobs".into(),
                    "bench-prod".into(),
                    "benchmark".into(),
                ))
                .expect("parent");
            assert!(
                stored["metadata"]["annotations"]
                    .get("aiperf.nvidia.com/completion-claimed")
                    .is_some(),
                "the salvage claimed completion durably"
            );
            assert_eq!(stored["status"]["phase"], json!("Failed"));
            assert!(
                stored["status"]["error"]
                    .as_str()
                    .unwrap()
                    .contains("exit 137")
            );
            assert_eq!(
                deletes_for(&fake, "aiperf-benchmark"),
                0,
                "recovered files cannot erase the OOM outcome or destroy diagnostic pods"
            );
            uninstall_clients();
        });
    }

    /// Oracle byte-parity pin: the recovered
    /// live-metrics `status.error` is the Python implicit-concatenation join
    /// with single spaces — a wrapped Rust literal must not bake its source
    /// indentation into the runtime string.
    #[test]
    fn live_metrics_recovery_stamps_the_exact_oracle_error_bytes() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            seed_pod_chain(&fake, parent_body(), terminated_pod());
            let (ctx, _root) = context(fake.client(), clock);
            let args = args(&ctx, parent_body());
            let status = json!({
                "liveMetrics": {"metrics": {"request_throughput": {"avg": 1.0}}},
            });
            let mut staged = StagedStatus::new(None);
            let handled = recover_from_live_status(
                &ctx,
                &args,
                &status,
                "benchmark",
                "OOMKilled",
                &mut staged,
            )
            .await
            .unwrap();
            assert!(handled, "live metrics make the recovery succeed");
            assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
            assert_eq!(
                staged.staged().get("error"),
                Some(&json!(
                    "Controller container terminated before final export; recovered partial live metrics from CR status: OOMKilled"
                )),
            );
        });
    }

    #[test]
    fn native_counter_checkpoint_recovery_preserves_artifacts_and_uses_live_status_fallback() {
        run_local(async {
            let (_sim_clock, clock) = sim("a");
            let fake = FakeKube::start().await;
            seed_pod_chain(&fake, parent_body(), terminated_pod());
            let (ctx, _root) = context(fake.client(), clock);
            let body = parent_body();
            let args = args(&ctx, body.clone());
            let epoch = aiperf_results::results_layout::epoch_key_from_body(&body).unwrap();
            let dest_dir = aiperf_results::results_layout::run_dir(
                ctx.results_dir(),
                "bench-prod",
                "benchmark",
                &epoch,
            );
            std::fs::create_dir_all(dest_dir.join("checkpoints")).unwrap();
            let native_live =
                aiperf_engine::distributed::worker_group::live::WorkerGroupLiveSnapshotV2 {
                    protocol_version: 2,
                    benchmark_id: "native-recovery".to_owned(),
                    worker_group_id: 0,
                    revision: 1,
                    observed_at_ns: 100,
                    phases: vec![
                        aiperf_engine::distributed::worker_group::live::WorkerGroupPhaseStateV2 {
                            phase_index: 0,
                            phase_name: "profiling".to_owned(),
                            phase_kind: aiperf_core::protocol::runner_v2::PhaseKindV2::Profiling,
                            revision: 1,
                            state: aiperf_core::protocol::runner_v2::PhaseLifecycleStateV2::Started,
                            observed_at_ns: 100,
                            completion_reason: None,
                            progress: Some(
                                aiperf_core::protocol::runner_v2::event::PhaseProgressStatsV2 {
                                    start_ns: Some(10),
                                    requests_end_ns: Some(90),
                                    success_records: 3,
                                    error_records: 1,
                                    ..Default::default()
                                },
                            ),
                        },
                    ],
                    accumulator:
                        aiperf_engine::distributed::worker_group::live::MergeableAccumulatorV2 {
                            schema_version: 1,
                            heartbeat:
                                aiperf_core::model::distributed::heartbeat::MetricsHeartbeat {
                                    observed_at_ns: 100,
                                    counters: Default::default(),
                                    saturation: Default::default(),
                                    ttft_ms: aiperf_core::model::report::sketch::TDigest::new(),
                                    itl_ms: aiperf_core::model::report::sketch::TDigest::new(),
                                    latency_ms: aiperf_core::model::report::sketch::TDigest::new(),
                                },
                        },
                    health: None,
                    gpus: Vec::new(),
                    stream_chunks_received: None,
                    records_folded: Some(4),
                    memory: None,
                };
            // This fixture is produced by the controller's real snapshot
            // constructor, not hand-written into a metrics-shaped payload.
            let snapshot =
                aiperf_engine::distributed::partial_checkpoint::build_checkpoint_snapshot(
                    [&native_live],
                    1,
                    123_456,
                );
            let bytes = serde_json::to_vec(&snapshot).unwrap();
            let relative = "checkpoints/profile_export_partial.json";
            std::fs::write(dest_dir.join(relative), &bytes).unwrap();
            let result = ControllerFetchResult {
                checkpoints: vec![relative.to_owned()],
                ..Default::default()
            };
            let key_names = KeyExportNames::from_export_stem(Some("sweep-e2e")).unwrap();
            std::fs::write(
                dest_dir.join(key_names.json_name.as_ref()),
                br#"{"is_complete":false,"incomplete_reason":"Controller stopped"}"#,
            )
            .unwrap();
            assert!(
                completion::parse_metrics_from_files(
                    &dest_dir,
                    &result.checkpoints,
                    key_names.json_name.as_ref()
                )
                .is_none(),
                "counter snapshots do not fabricate a metrics export"
            );
            let status = json!({
                "liveMetrics": {"metrics": {"request_throughput": {"avg": 7.5}}},
            });
            let mut staged = StagedStatus::new(None);
            salvage_terminated_controller_results(
                &ctx,
                &args,
                result.clone(),
                &status,
                "bench-prod",
                "benchmark",
                "OOMKilled",
                &key_names,
                &mut staged,
            )
            .await
            .unwrap();
            assert_eq!(staged.staged().get("phase"), Some(&json!("Failed")));
            assert_eq!(
                staged.staged()["results"]["metrics"]["request_throughput"]["avg"],
                json!(7.5),
                "live CR status supplies the recoverable metrics"
            );
            assert_eq!(
                std::fs::read(dest_dir.join(relative)).unwrap(),
                bytes,
                "the native counter artifact is preserved byte-for-byte"
            );

            // Without live CR status the same real snapshot is still retained,
            // but no metrics result is invented from its counters.
            let mut without_status = StagedStatus::new(None);
            salvage_terminated_controller_results(
                &ctx,
                &args,
                result,
                &Value::Null,
                "bench-prod",
                "benchmark",
                "OOMKilled",
                &key_names,
                &mut without_status,
            )
            .await
            .unwrap();
            assert_eq!(without_status.staged().get("phase"), Some(&json!("Failed")));
            assert!(
                without_status
                    .staged()
                    .get("results")
                    .and_then(|results| results.get("metrics"))
                    .and_then(|metrics| metrics.get("request_throughput"))
                    .is_none()
            );
            assert_eq!(std::fs::read(dest_dir.join(relative)).unwrap(), bytes);
        });
    }

    /// Failed checkpoint recovery publishes its cause with metrics atomically;
    /// the durable marker preserves that verdict through index reconstruction.
    #[test]
    fn partial_checkpoint_recovery_stamps_the_exact_oracle_error_bytes() {
        let incomplete = br#"{"is_complete":false,"incomplete_reason":"Controller stopped"}"#;
        for (cancelled, summary) in [(false, None), (true, None), (false, Some(incomplete))] {
            run_local(async move {
                let (_sim_clock, clock) = sim("a");
                let fake = FakeKube::start().await;
                seed_pod_chain(&fake, parent_body(), terminated_pod());
                let (ctx, root) = context(fake.client(), clock);
                let body = parent_body();
                let args = args(&ctx, body.clone());
                let epoch = aiperf_results::results_layout::epoch_key_from_body(&body).unwrap();
                let dest_dir = aiperf_results::results_layout::run_dir(
                    ctx.results_dir(),
                    "bench-prod",
                    "benchmark",
                    &epoch,
                );
                std::fs::create_dir_all(dest_dir.join("checkpoints")).unwrap();
                std::fs::write(
                    dest_dir.join("checkpoints/partial.json"),
                    br#"{"metrics": {"request_throughput": {"avg": 1.0}}}"#,
                )
                .unwrap();
                if cancelled {
                    aiperf_results::results_layout::mark_ready_marker_cancelled(&dest_dir).unwrap();
                }
                let connection =
                    rusqlite::Connection::open(root.path().join("index.sqlite")).unwrap();
                connection
                    .execute_batch(
                        "CREATE TRIGGER require_atomic_failure_insert BEFORE INSERT ON runs
                     WHEN NEW.phase = 'Failed' AND NEW.error IS NULL
                     BEGIN SELECT RAISE(ABORT, 'Failed must publish its cause atomically'); END;
                     CREATE TRIGGER require_atomic_failure_update BEFORE UPDATE ON runs
                     WHEN NEW.phase = 'Failed' AND NEW.error IS NULL
                     BEGIN SELECT RAISE(ABORT, 'Failed must publish its cause atomically'); END;",
                    )
                    .unwrap();
                let result = ControllerFetchResult {
                    checkpoints: vec!["checkpoints/partial.json".to_owned()],
                    ..Default::default()
                };
                let mut staged = StagedStatus::new(None);
                insert_run_config(&fake, &body, Some("checkpoints/invalid"));
                let key_names = KeyExportNames::from_export_stem(Some("sweep-e2e")).unwrap();
                if let Some(bytes) = summary {
                    std::fs::write(dest_dir.join(key_names.json_name.as_ref()), bytes).unwrap();
                }
                salvage_terminated_controller_results(
                    &ctx,
                    &args,
                    result,
                    &Value::Null,
                    "bench-prod",
                    "benchmark",
                    "OOMKilled",
                    &key_names,
                    &mut staged,
                )
                .await
                .unwrap();
                let cause = "Controller container terminated before final export; recovered 1 partial checkpoint file(s)";
                let phase = if cancelled { "Cancelled" } else { "Failed" };
                assert_eq!(staged.staged().get("phase"), Some(&json!(phase)));
                if !cancelled {
                    assert_eq!(staged.staged().get("error"), Some(&json!(cause)));
                }
                assert_eq!(
                    staged.staged()["results"]["metrics"]["request_throughput"]["avg"],
                    json!(1.0)
                );
                let marker: Value = serde_json::from_slice(
                    &std::fs::read(aiperf_results::results_layout::ready_marker_path(&dest_dir))
                        .unwrap(),
                )
                .unwrap();
                assert_eq!(marker["terminal_phase"], phase);
                assert_eq!(marker["was_cancelled"], cancelled);
                if cancelled {
                    assert!(marker.get("terminal_error").is_none());
                } else {
                    assert_eq!(marker["terminal_error"], cause);
                }
                let row = ctx
                    .index()
                    .get_run("bench-prod", "benchmark", &epoch)
                    .unwrap()
                    .unwrap();
                assert_eq!(row.phase, phase);
                assert_eq!(row.error.as_deref(), (!cancelled).then_some(cause));
                // Only the root summary counts toward the direct-file inventory.
                assert_eq!(row.file_count, i64::from(summary.is_some()));
                assert_eq!(
                    row.total_size_bytes,
                    summary.map_or(0, |bytes| bytes.len() as i64)
                );
                assert_eq!(
                    std::fs::read(dest_dir.join("checkpoints/partial.json")).unwrap(),
                    br#"{"metrics": {"request_throughput": {"avg": 1.0}}}"#,
                );
                let narrow = ctx
                    .index()
                    .get_run_narrow_metrics("bench-prod", "benchmark", Some(&epoch))
                    .unwrap()
                    .unwrap();
                assert_eq!(narrow["request_throughput_avg"], json!(1.0));
                assert_eq!(deletes_for(&fake, "aiperf-benchmark"), 0);
                assert!(
                    !fake
                        .requests()
                        .iter()
                        .any(|request| request.method == "GET"
                            && request.path.contains("/configmaps/")),
                    "checkpoint salvage must not re-resolve the ConfigMap"
                );
            });
        }
    }
}
