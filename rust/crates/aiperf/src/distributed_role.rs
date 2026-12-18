// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes/SLURM distributed roles.
//!
//! The operator's JobSet invokes the controller and worker-group subcommands
//! directly. The mounted controller input is one strict current `BenchmarkRun`.
//!
//! - `aiperf worker-group` fetches its sliced envelope over velo from the controller using the
//!   `AIPERF_WORKER_GROUP_*`/`AIPERF_DISTRIBUTED_*` environment; it does not read the mounted
//!   `--config`.

use aiperf_core::protocol::runner_v2::RunOutcomeV2;

/// The controller API's JSON media type.
const JSON: &str = "application/json";

/// The Prometheus exposition's media type, matching the oracle's
/// `PlainTextResponse`.
const PROMETHEUS_TEXT: &str = "text/plain; charset=utf-8";

/// Plain-text media type of the probe answers (`ok`, `not ready`).
const PROBE_TEXT: &str = "text/plain; charset=utf-8";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ControllerApiAction {
    Shutdown,
    /// Liveness (`GET /healthz`): the API thread is answering. Independent of
    /// the benchmark lifecycle, so a finished, failed or cancelled controller
    /// that is retaining its results is never restarted by a kubelet probe.
    Health,
    /// Readiness (`GET /readyz`): the execution child has started.
    Ready,
    Status,
    /// The versioned live-view snapshot, so a results-server can serve the
    /// same cut the WebSocket bootstrap installs without opening a socket.
    LiveView,
    /// Oracle-shaped metrics envelope consumed by operator completion.
    Metrics,
    /// The Prometheus text exposition of the run's live metrics, the scrape
    /// target the JobSet's `prometheus.io/path` annotation names.
    Prometheus,
    /// Oracle-shaped progress projected from native phase observations.
    Progress,
    NotFound,
}

/// In-process controller status made available to native `kube attach`
/// subscribers.  A broadcast carries changes to already-connected clients;
/// the retained snapshot gives late subscribers an immediate truthful state.
#[derive(Clone)]
struct ControllerProgress {
    events: tokio::sync::broadcast::Sender<String>,
    shutdown_acknowledged: std::sync::Arc<std::sync::atomic::AtomicBool>,
    current: std::sync::Arc<std::sync::Mutex<ControllerLifecycle>>,
    /// The run's durable results-ready marker. A cancelled controller whose
    /// executor committed its exports before exiting has it; its presence is
    /// what lets `/api/progress` report `results_exported` for a cancelled run.
    ready_marker: Option<std::sync::Arc<std::path::PathBuf>>,
}

/// The retained lifecycle frame plus the typed cause of an admitted failed
/// `run_terminal`, kept under one lock so a reader never sees a failed frame
/// without its cause.
struct ControllerLifecycle {
    frame: String,
    failure: Option<TerminalFailure>,
    run_origin_utc_ns: Option<i64>,
    incomplete_reason: Option<String>,
    no_profile_results: bool,
    terminal_outcome: Option<RunOutcomeV2>,
    processing_diagnostics: Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
    fatal_errors: Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
    runtime_submission_invalid_reasons: Vec<String>,
}

/// The controller lifecycle lock was abandoned by a thread that panicked while
/// holding it. The frame, retained failure cause and terminal metadata are
/// updated together under that lock, so a panic mid-update may have torn them;
/// the state is never reused, and every reader surfaces this error instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ControllerLifecyclePoisoned;

impl std::fmt::Display for ControllerLifecyclePoisoned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "controller lifecycle state (frame, failure cause and terminal metadata) was \
             abandoned mid-update by a panicked thread and cannot be trusted",
        )
    }
}

impl std::error::Error for ControllerLifecyclePoisoned {}

type ControllerRuntimeMetadata = (
    Option<i64>,
    Option<String>,
    bool,
    Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
    Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
    Vec<String>,
);

/// Upper bound on the retained failure code; the wire code is a stable
/// machine identifier, never prose.
const MAX_FAILURE_CODE_BYTES: usize = 128;
/// Upper bound on the retained, redacted failure message.
const MAX_FAILURE_MESSAGE_BYTES: usize = 1024;
/// Message served when a failed terminal carries no diagnostic, or when the
/// executor failed without an admitted terminal.
const CONTROLLER_FAILED_MESSAGE: &str = "Controller executor failed before successful completion";

/// The first actual failure cause of an admitted failed `run_terminal`,
/// bounded and redacted before it is retained.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TerminalFailure {
    stage: Option<aiperf_core::protocol::runner_v2::FailureStageV2>,
    code: Option<String>,
    message: String,
}

impl TerminalFailure {
    /// Retain the first cause, preferring its precise code over an identical
    /// distributed envelope. Bound and redact it again before serving operators.
    fn from_terminal(terminal: &aiperf_core::protocol::runner_v2::RunTerminalV2) -> Self {
        let first = terminal.errors.first().map(|first| {
            if first.code == "distributed_run_failed" {
                terminal
                    .errors
                    .iter()
                    .find(|other| {
                        other.code != "distributed_run_failed"
                            && other.message == first.message
                            && other.path == first.path
                    })
                    .unwrap_or(first)
            } else {
                first
            }
        });
        let code = first
            .map(|diagnostic| diagnostic.code.as_str())
            .filter(|code| {
                !code.is_empty()
                    && code.len() <= MAX_FAILURE_CODE_BYTES
                    && code
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"_.:-".contains(&byte))
            })
            .map(str::to_owned);
        // Redact the whole diagnostic first: truncating first could cut a
        // credential in half and defeat the redaction.
        let mut message = first
            .map(|diagnostic| {
                aiperf_core::model::exchange::redact::redact_diagnostic(&diagnostic.message)
            })
            .unwrap_or_default();
        if message.len() > MAX_FAILURE_MESSAGE_BYTES {
            let mut end = MAX_FAILURE_MESSAGE_BYTES;
            while !message.is_char_boundary(end) {
                end -= 1;
            }
            message.truncate(end);
        }
        if message.trim().is_empty() {
            message = CONTROLLER_FAILED_MESSAGE.to_owned();
        }
        Self {
            stage: terminal.stage,
            code,
            message,
        }
    }
}

impl ControllerProgress {
    fn new() -> Self {
        let (events, _) = tokio::sync::broadcast::channel(32);
        Self {
            events,
            shutdown_acknowledged: Default::default(),
            current: std::sync::Arc::new(std::sync::Mutex::new(ControllerLifecycle {
                frame: controller_lifecycle_frame("starting").to_owned(),
                failure: None,
                run_origin_utc_ns: None,
                incomplete_reason: None,
                no_profile_results: false,
                terminal_outcome: None,
                processing_diagnostics: Vec::new(),
                fatal_errors: Vec::new(),
                runtime_submission_invalid_reasons: Vec::new(),
            })),
            ready_marker: None,
        }
    }

    /// Establish this invocation's absence baseline before its executor starts.
    /// Readiness publication is exclusive: an existing marker cannot attest a
    /// later executor, even if that executor fails on the publication collision.
    /// Inspection failures likewise provide no current-execution proof.
    fn with_ready_marker(mut self, marker: std::path::PathBuf) -> Self {
        if std::fs::symlink_metadata(&marker)
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
        {
            self.ready_marker = Some(std::sync::Arc::new(marker));
        }
        self
    }

    /// A valid marker appeared after this invocation's proven absence baseline.
    /// Prior files are never deleted or adopted. The bounded no-follow read
    /// rejects symlinks, special files, malformed JSON and non-ready payloads.
    fn ready_marker_committed(&self) -> bool {
        self.ready_marker.as_deref().is_some_and(|marker| {
            aiperf_core::fsio::artifact_file::read_no_follow_bounded(
                marker,
                aiperf_results::results_layout::MAX_READY_MARKER_BYTES as u64,
            )
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .is_some_and(|marker| marker["ready"].as_bool() == Some(true))
        })
    }

    /// Publish the host-observed lifecycle. A retained failed `run_terminal`
    /// is the run's verdict and is not erased by a later host state, such as
    /// the executor's exit code or an operator-requested shutdown.
    fn publish(&self, state: &str) -> Result<(), ControllerLifecyclePoisoned> {
        let mut current = self.lifecycle()?;
        if current.failure.is_some() {
            return Ok(());
        }
        let frame = controller_lifecycle_frame(state).to_owned();
        current.frame.clone_from(&frame);
        let _ = self.events.send(frame);
        Ok(())
    }

    /// Lock the lifecycle, refusing state a panicked holder may have torn.
    fn lifecycle(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, ControllerLifecycle>, ControllerLifecyclePoisoned> {
        self.current.lock().map_err(|_| ControllerLifecyclePoisoned)
    }

    /// Publish a received failed `run_terminal` immediately, independent of
    /// the executor's exit or the event reader's drain. The first retained
    /// failure wins.
    fn publish_terminal_failure(
        &self,
        failure: TerminalFailure,
    ) -> Result<(), ControllerLifecyclePoisoned> {
        let mut current = self.lifecycle()?;
        if current.failure.is_some() {
            return Ok(());
        }
        let frame = controller_lifecycle_frame("failed").to_owned();
        current.frame.clone_from(&frame);
        current.failure = Some(failure);
        let _ = self.events.send(frame);
        Ok(())
    }

    fn publish_terminal_metadata(
        &self,
        terminal: &crate::live::observation::ObservedTerminal,
    ) -> Result<(), ControllerLifecyclePoisoned> {
        let mut current = self.lifecycle()?;
        current.run_origin_utc_ns = terminal.run_origin_utc_ns;
        current.incomplete_reason = terminal.incomplete_reason.clone();
        current.no_profile_results = terminal.no_profile_results;
        current.terminal_outcome = Some(terminal.outcome);
        current.processing_diagnostics = terminal.processing_diagnostics.clone();
        current.fatal_errors = terminal.fatal_errors.clone();
        current.runtime_submission_invalid_reasons =
            terminal.runtime_submission_invalid_reasons.clone();
        Ok(())
    }

    fn runtime_metadata(&self) -> Result<ControllerRuntimeMetadata, ControllerLifecyclePoisoned> {
        let current = self.lifecycle()?;
        Ok((
            current.run_origin_utc_ns,
            current.incomplete_reason.clone(),
            current.no_profile_results,
            current.processing_diagnostics.clone(),
            current.fatal_errors.clone(),
            current.runtime_submission_invalid_reasons.clone(),
        ))
    }

    fn terminal_outcome(&self) -> Result<Option<RunOutcomeV2>, ControllerLifecyclePoisoned> {
        Ok(self.lifecycle()?.terminal_outcome)
    }

    fn snapshot(&self) -> Result<String, ControllerLifecyclePoisoned> {
        Ok(self.lifecycle()?.frame.clone())
    }

    /// Install a lifecycle snapshot and receiver at one publication boundary.
    /// Publication holds this same lock, so queued older states cannot roll a
    /// newly subscribed client back after its retained snapshot.
    fn subscribe_snapshot(
        &self,
    ) -> Result<(tokio::sync::broadcast::Receiver<String>, String), ControllerLifecyclePoisoned>
    {
        let current = self.lifecycle()?;
        Ok((self.events.subscribe(), current.frame.clone()))
    }

    /// The lifecycle frame and its retained failure cause, read atomically.
    fn snapshot_with_failure(
        &self,
    ) -> Result<(String, Option<TerminalFailure>), ControllerLifecyclePoisoned> {
        let current = self.lifecycle()?;
        Ok((current.frame.clone(), current.failure.clone()))
    }
}

/// Convert every early error after the API starts into a terminal failure.
///
/// The guard is installed only after the listener exists. Successful and
/// cancelled outcomes are already terminal and pass through unchanged; an
/// error return from any earlier `?` cannot leave `starting`/`running` beside
/// the process's failure exit.
struct ControllerFailureOnDrop(ControllerProgress);

impl Drop for ControllerFailureOnDrop {
    fn drop(&mut self) {
        let published = self.0.snapshot().and_then(|frame| {
            if terminal_controller_state(&frame) {
                Ok(())
            } else {
                self.0.publish("failed")
            }
        });
        if let Err(error) = published {
            // Drop cannot propagate; the poisoned lifecycle already fails
            // every reader, so record why no failed frame was published.
            tracing::error!(%error, "controller lifecycle could not be marked failed");
        }
    }
}

fn controller_lifecycle_frame(state: &str) -> &'static str {
    match state {
        "starting" => "{\"message_type\":\"system_state\",\"state\":\"starting\"}",
        "running" => "{\"message_type\":\"system_state\",\"state\":\"running\"}",
        "completed" => "{\"message_type\":\"system_state\",\"state\":\"completed\"}",
        "failed" => "{\"message_type\":\"system_state\",\"state\":\"failed\"}",
        "cancelled" => "{\"message_type\":\"system_state\",\"state\":\"cancelled\"}",
        _ => "{\"message_type\":\"system_state\",\"state\":\"unknown\"}",
    }
}

/// Native message-stream contract; the versioned live-view wire is separate.
const CONTROLLER_MESSAGES_SCHEMA: &str = "aiperf.controller.messages/1";
const CONTROLLER_MESSAGE_TYPES: [&str; 2] = ["system_state", "realtime_metrics"];

#[derive(Default)]
struct LegacyWsFilter {
    types: std::collections::BTreeSet<String>,
}

/// The controller API's answer when its lifecycle was poisoned: a server
/// error naming the abandoned state, never a guessed frame.
fn controller_lifecycle_unavailable(
    content_type: &'static str,
    error: &ControllerLifecyclePoisoned,
) -> (hyper::StatusCode, &'static str, String) {
    let body = if content_type == JSON {
        serde_json::json!({"error": "lifecycle_unavailable", "detail": error.to_string()})
            .to_string()
    } else {
        error.to_string()
    };
    (hyper::StatusCode::INTERNAL_SERVER_ERROR, content_type, body)
}

fn controller_ws_error(code: &str, message: &str) -> String {
    serde_json::json!({"type": "error", "schema": CONTROLLER_MESSAGES_SCHEMA,
        "code": code, "message": message})
    .to_string()
}

impl LegacyWsFilter {
    fn delivers(&self, kind: &str) -> bool {
        self.types.contains(kind)
    }

    /// Empty subscribe retains the native attach lifecycle shorthand. Wildcard
    /// expands to supported types, so selective unsubscribe works after it too.
    fn handle(&mut self, payload: &str) -> Vec<String> {
        let error = |code, message| vec![controller_ws_error(code, message)];
        let value: serde_json::Value = match serde_json::from_str(payload) {
            Ok(value) => value,
            Err(_) => return error("invalid_json", "Invalid JSON"),
        };
        let Some(object) = value.as_object() else {
            return error("invalid_payload", "Payload must be a JSON object");
        };
        let kind = object.get("type").and_then(serde_json::Value::as_str);
        if kind == Some("ping") {
            return if object.len() == 1 {
                vec!["{\"type\":\"pong\"}".to_owned()]
            } else {
                error("invalid_payload", "Unknown ping field")
            };
        }
        if !matches!(kind, Some("subscribe" | "unsubscribe")) {
            return error(
                "unknown_command",
                "type must be subscribe, unsubscribe, or ping",
            );
        }
        if object
            .keys()
            .any(|key| !matches!(key.as_str(), "type" | "message_types"))
        {
            return error("invalid_payload", "Unknown subscription field");
        }
        let types: Vec<String> = match object.get("message_types") {
            None => Vec::new(),
            Some(serde_json::Value::Array(items)) => {
                match items
                    .iter()
                    .map(|item| item.as_str().map(str::to_owned))
                    .collect::<Option<Vec<_>>>()
                {
                    Some(types) => types,
                    None => {
                        return error(
                            "invalid_message_types",
                            "message_types must be a list of strings",
                        );
                    }
                }
            }
            Some(_) => {
                return error(
                    "invalid_message_types",
                    "message_types must be a list of strings",
                );
            }
        };
        let mut replies = Vec::new();
        let mut accepted = Vec::new();
        for name in &types {
            if name == "*" || CONTROLLER_MESSAGE_TYPES.contains(&name.as_str()) {
                accepted.push(name.clone());
            } else {
                // Protocol-v2 carries no server-metric observation. Never ack
                // a subscription that can only stay silently empty.
                replies.push(controller_ws_error("unsupported_message_type", &format!(
                    "{name} is unavailable in {CONTROLLER_MESSAGES_SCHEMA}; supported: system_state, realtime_metrics"
                )));
            }
        }
        if !types.is_empty() && accepted.is_empty() {
            return replies;
        }
        let names: Vec<&str> = if accepted.iter().any(|name| name == "*") {
            CONTROLLER_MESSAGE_TYPES.to_vec()
        } else if types.is_empty() && kind == Some("subscribe") {
            vec!["system_state"]
        } else {
            accepted.iter().map(String::as_str).collect()
        };
        if kind == Some("subscribe") {
            self.types.extend(names.into_iter().map(str::to_owned));
        } else if types.is_empty() {
            self.types.clear();
        } else {
            for name in names {
                self.types.remove(name);
            }
        }
        // Only accepted names are acknowledged, with the original order and
        // wildcard spelling. [] still names the native lifecycle shorthand.
        replies.insert(
            0,
            serde_json::json!({
                "type": if kind == Some("subscribe") { "subscribed" } else { "unsubscribed" },
                "message_types": accepted, "schema": CONTROLLER_MESSAGES_SCHEMA,
            })
            .to_string(),
        );
        replies
    }
}

/// Snapshot payload consumed by the operator UI's existing KPI dispatcher.
#[derive(serde::Serialize)]
struct ControllerRealtimeMetrics {
    message_type: &'static str,
    metrics: Vec<aiperf_results::live_view::view::MetricRow>,
}

fn controller_realtime_metrics(projection: &crate::live::web::LiveProjection) -> String {
    serde_json::to_string(&ControllerRealtimeMetrics {
        message_type: "realtime_metrics",
        metrics: projection.metric_rows(),
    })
    // The projection retains finite metric rows; a non-finite one is refused by
    // the view's serializer and reaches the subscriber as an error frame.
    .unwrap_or_else(|error| controller_ws_error("metrics_unavailable", &error.to_string()))
}

fn controller_api_action(method: &str, path: &str) -> ControllerApiAction {
    match (method, path) {
        ("POST", "/api/shutdown") => ControllerApiAction::Shutdown,
        ("GET", "/healthz") => ControllerApiAction::Health,
        ("GET", "/readyz") => ControllerApiAction::Ready,
        ("GET", "/api/status") => ControllerApiAction::Status,
        ("GET", "/live-view") => ControllerApiAction::LiveView,
        ("GET", "/api/metrics") => ControllerApiAction::Metrics,
        ("GET", "/metrics") => ControllerApiAction::Prometheus,
        ("GET", "/api/progress") => ControllerApiAction::Progress,
        _ => ControllerApiAction::NotFound,
    }
}

/// Adapt the retained native metric rows to the oracle's MetricsResponse.
/// The configuration-derived fields come from the projection's info labels;
/// unavailable metadata is null.
///
/// Rows come from the reducer, not from a paged live-view snapshot: snapshot
/// paging may omit an oversized row and records that only in the snapshot's
/// coverage, which this envelope cannot carry. An unqualified envelope is the
/// final profiling cut, so it must never be assembled from an omitting page.
fn controller_metrics_body(
    projection: &crate::live::web::LiveProjection,
) -> anyhow::Result<String> {
    ensure_run_projection(projection, "metrics")?;
    let (is_final_profiling, rows) = projection.metric_snapshot();
    let mut metrics = std::collections::BTreeMap::new();
    for row in rows {
        let tag = row.tag.clone();
        let observed_at_ns = row.observed_at_ns;
        let mut value = serde_json::to_value(row)?;
        let fields = value
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("metric row is not an object"))?;
        for key in ["tag", "scope", "observed_at_ns"] {
            fields.remove(key);
        }
        metrics.insert(tag, (observed_at_ns, value));
    }
    // Metric names and values cannot establish provenance: all-phase
    // heartbeats also contain request_error_rate. Only the sealed reliable
    // profiling table, after host finalization, is authoritative. A seal does
    // not relax the required finite profiling error-rate statistic.
    let is_final_profiling = is_final_profiling
        && metrics.get("request_error_rate").is_some_and(|(_, rate)| {
            rate.get("avg")
                .and_then(serde_json::Value::as_f64)
                .is_some_and(f64::is_finite)
        });
    let cut_at_ns = metrics
        .values()
        .map(|(at, _)| *at)
        .max()
        .ok_or_else(|| anyhow::anyhow!("controller metrics have not been observed"))?;
    // The reducer retains older rows absent from a newer table. Never mix cuts.
    let metrics: std::collections::BTreeMap<_, _> = metrics
        .into_iter()
        .filter_map(|(tag, (at, value))| (at == cut_at_ns).then_some((tag, value)))
        .collect();
    // The run's identifying configuration was captured as the projection's
    // info labels before the run crossed the protocol boundary; an absent label
    // stays null rather than claiming a setting the run does not have.
    let label = |key: &str| {
        projection
            .info_labels()
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
            .filter(|value| !value.is_empty())
    };
    let mut envelope = serde_json::json!({
        "aiperf_version": aiperf_core::version::VERSION,
        "benchmark_id": projection.identity().id,
        "model": label("model"),
        "endpoint_type": label("endpoint_type"),
        "streaming": label("streaming").and_then(|value| value.parse::<bool>().ok()),
        "concurrency": label("concurrency").and_then(|value| value.parse::<i64>().ok()),
        "request_rate": label("request_rate").and_then(|value| value.parse::<f64>().ok()),
        "metrics": metrics,
    });
    // The operator accepts only an unqualified envelope as final report
    // metrics; any snapshot_kind (including "final") denotes a non-report cut.
    if !is_final_profiling {
        envelope["snapshot_kind"] = serde_json::json!("live");
    }
    Ok(serde_json::to_string(&envelope)?)
}

/// Adapt native phase observations to the operator's progress wire contract.
///
/// Per phase this carries the oracle's `CombinedPhaseStats` fields the
/// operator reads: the live counters, `was_cancelled` and
/// `grace_period_timeout_triggered` from the phase's independent latches, every
/// `final_*` counter once the phase is complete, and `last_update_ns` (the
/// host-clock observation of a running phase, the records or requests end of a
/// completed one) so `elapsedTimeSeconds` stays truthful after completion.
/// Phases come from the reducer, not from a paged live-view snapshot, so a
/// snapshot page omission cannot drop a phase from this response.
fn controller_progress_body(
    projection: &crate::live::web::LiveProjection,
    progress: &ControllerProgress,
) -> anyhow::Result<String> {
    use aiperf_results::live_view::view::{PhaseCompletionReason, PhaseKind, PhaseState};
    // A host-observed zero exit establishes the export fence. A committed
    // marker also survives cancellation or a later failed terminal; lifecycle
    // alone must not erase that independently committed fact.
    let (lifecycle, failure) = progress.snapshot_with_failure()?;
    let results_exported =
        lifecycle == controller_lifecycle_frame("completed") || progress.ready_marker_committed();
    let is_terminal = terminal_controller_state(&lifecycle);
    ensure_run_projection(projection, "progress")?;
    let (host_clock_ns, mut rows) = projection.phase_snapshot();
    rows.sort_by_key(|phase| phase.index);
    let mut any_started = false;
    let mut all_complete = !rows.is_empty();
    let mut profiling_seen = 0_u32;
    let mut phases = serde_json::Map::new();
    for phase in rows {
        let is_complete = phase.state == PhaseState::Complete;
        any_started |= phase.state != PhaseState::Created || phase.stats.start_ns.is_some();
        all_complete &= is_complete;
        let mut stats = serde_json::to_value(&phase.stats)?;
        // Live-view decimal strings avoid JavaScript precision loss;
        // the internal progress client consumes integer nanoseconds.
        for (key, value) in [
            ("start_ns", phase.stats.start_ns),
            ("sent_end_ns", phase.stats.sent_end_ns),
            ("requests_end_ns", phase.stats.requests_end_ns),
            ("records_end_ns", phase.stats.records_end_ns),
        ] {
            if let Some(value) = value {
                stats[key] = serde_json::json!(value.0);
            }
        }
        stats["phase"] = serde_json::to_value(phase.kind)?;
        stats["phase_name"] = serde_json::json!(phase.name);
        stats["phase_kind"] = serde_json::to_value(phase.kind)?;
        stats["phase_index"] = serde_json::json!(phase.index);
        if phase.kind == PhaseKind::Profiling {
            stats["profiling_index"] = serde_json::json!(profiling_seen);
            profiling_seen += 1;
        }
        // The end-condition flags are independent facts carried in the phase
        // stats. Keep unambiguous reason fallbacks for omitted flags, but forced
        // completion means the cancellation drain ended, not that return grace
        // expired: external cancellation can force cleanup with a false grace
        // latch, while cancellation after real grace expiry retains true.
        let reason = phase.completion_reason;
        stats["was_cancelled"] = serde_json::json!(
            phase.stats.was_cancelled || reason == Some(PhaseCompletionReason::Cancelled)
        );
        stats["grace_period_timeout_triggered"] = serde_json::json!(
            phase.stats.grace_period_timeout_triggered
                || reason == Some(PhaseCompletionReason::GraceTimeout)
        );
        stats["forced_completion"] = serde_json::json!(
            phase.stats.forced_completion || reason == Some(PhaseCompletionReason::ForceCompleted)
        );
        stats["cancel_drain_timeout_triggered"] =
            serde_json::json!(phase.stats.cancel_drain_timeout_triggered);
        let counters = &phase.stats;
        if is_complete {
            stats["final_requests_sent"] = serde_json::json!(counters.requests_sent);
            stats["final_requests_completed"] = serde_json::json!(
                counters
                    .final_requests_completed
                    .unwrap_or(counters.requests_completed)
            );
            stats["final_requests_cancelled"] = serde_json::json!(counters.requests_cancelled);
            stats["final_request_errors"] = serde_json::json!(counters.request_errors);
            stats["final_sent_sessions"] = serde_json::json!(counters.sent_sessions);
            stats["final_completed_sessions"] = serde_json::json!(counters.completed_sessions);
            stats["final_cancelled_sessions"] = serde_json::json!(counters.cancelled_sessions);
        }
        let observed_ns = if is_complete {
            counters
                .records_end_ns
                .or(counters.requests_end_ns)
                .map(|end| end.0)
                .or(host_clock_ns)
        } else {
            host_clock_ns
        };
        if let Some(observed_ns) = observed_ns {
            // Elapsed time is never negative, whatever the clock bases are.
            let last_update_ns = counters
                .start_ns
                .map_or(observed_ns, |start| observed_ns.max(start.0));
            stats["last_update_ns"] = serde_json::json!(last_update_ns);
        }
        phases.insert(phase.name, stats);
    }
    // The outer lifecycle the native observations support: configuring until a
    // phase is declared, ready until one starts, profiling while any phase
    // runs, processing once every phase is complete but exports are not yet
    // committed, and shutdown at the terminal state.
    let system_state = if is_terminal {
        "shutdown"
    } else if phases.is_empty() {
        if lifecycle == controller_lifecycle_frame("running") {
            "configuring"
        } else {
            "initializing"
        }
    } else if !any_started {
        "ready"
    } else if all_complete {
        "processing"
    } else {
        "profiling"
    };
    // The native event stream has group health, not the oracle's pod-state
    // census of dispatch-ready workers and record processors. An empty census
    // must not turn health rows (pod units) into claimed worker capacity.
    let workers = serde_json::json!({
        "ready": 0,
        "total": 0,
        "dispatchable": 0,
        "router_connected": 0,
        "ready_record_processors": 0,
        "declared_record_processors": 0,
        "ready_pods": 0,
        "total_pods": 0,
        "degraded_pods": 0,
    });
    Ok(serde_json::to_string(&serde_json::json!({
        "phases": phases,
        "workers": workers,
        "results_exported": results_exported,
        "system_state": system_state,
        // Retain the terminal verdict for late/restarted operators. Shutdown
        // alone is ambiguous: a failed executor never commits complete exports.
        // The typed cause is present only when an admitted failed
        // `run_terminal` supplied it; a failed exit without one keeps the
        // generic message and no stage/code.
        "error": failure
            .as_ref()
            .map(|failure| failure.message.as_str())
            .or_else(|| {
                (lifecycle == controller_lifecycle_frame("failed"))
                    .then_some(CONTROLLER_FAILED_MESSAGE)
            }),
        "failure_stage": failure.as_ref().and_then(|failure| failure.stage),
        "failure_code": failure.as_ref().and_then(|failure| failure.code.as_deref()),
    }))?)
}

fn ensure_run_projection(
    projection: &crate::live::web::LiveProjection,
    adapter: &str,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        projection.identity().subject == aiperf_results::live_view::identity::SubjectKind::Run,
        "controller {adapter} adapter requires a run projection"
    );
    Ok(())
}

fn terminal_controller_state(frame: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(frame)
        .ok()
        .is_some_and(|frame| {
            matches!(
                frame["state"].as_str(),
                Some("completed" | "failed" | "cancelled")
            )
        })
}

/// Direct-only shutdown marker in a private lifecycle volume, not user artifacts.
pub(crate) const DIRECT_RESULTS_SHUTDOWN_MARKER: &str = ".aiperf_direct_results_shutdown";
/// Private direct-mode lifecycle mount shared only by controller and sidecar.
#[cfg(feature = "kube")]
pub(crate) const DIRECT_LIFECYCLE_ROOT: &str = "/run/aiperf-direct";

struct DirectResultsRetention {
    root: std::path::PathBuf,
    seconds: u64,
    finished: bool,
}

impl DirectResultsRetention {
    fn new(
        seconds: Option<u64>,
        root: Option<std::path::PathBuf>,
        uid: Option<&str>,
    ) -> anyhow::Result<Option<Self>> {
        let Some(seconds) = seconds else {
            anyhow::ensure!(
                root.is_none() && uid.is_none(),
                "direct result identity requires a retention window"
            );
            return Ok(None);
        };
        anyhow::ensure!(
            uid.is_some_and(|uid| !uid.is_empty()
                && uid.len() <= 253
                && uid
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')),
            "direct controller retention requires its Downward-API Pod UID"
        );
        let root = root.ok_or_else(|| {
            anyhow::anyhow!("direct controller retention requires its result volume")
        })?;
        anyhow::ensure!(
            root.is_absolute()
                && !root
                    .components()
                    .any(|component| component == std::path::Component::ParentDir)
                && std::fs::symlink_metadata(&root).is_ok_and(|metadata| metadata.is_dir()),
            "direct result root must be an absolute, non-symlink directory"
        );
        Ok(Some(Self {
            root,
            seconds,
            finished: false,
        }))
    }

    fn wait(&self, shutdown: &std::sync::mpsc::Receiver<()>, child_pid: &crate::signals::ChildPid) {
        let started = std::time::Instant::now();
        let window = std::time::Duration::from_secs(self.seconds);
        while let Some(remaining) = window.checked_sub(started.elapsed()) {
            if remaining.is_zero() || child_pid.cancellation_exit_code().is_some() {
                break;
            }
            match shutdown.recv_timeout(remaining.min(std::time::Duration::from_secs(1))) {
                Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }

    fn finish(&mut self) -> anyhow::Result<()> {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        let file = options
            .open(self.root.join(DIRECT_RESULTS_SHUTDOWN_MARKER))
            .map_err(|_| {
                anyhow::anyhow!("cannot publish the direct-results sidecar shutdown marker")
            })?;
        file.sync_all()?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for DirectResultsRetention {
    fn drop(&mut self) {
        if !self.finished && self.finish().is_err() {
            tracing::warn!("direct-results sidecar shutdown marker could not be published");
        }
    }
}

struct ControllerApi {
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
    port: u16,
}

impl Drop for ControllerApi {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Keep results reachable until the owning fetcher acknowledges completion.
/// Managed Kubernetes controllers are owned by their JobSet/operator and wait
/// for its existing shutdown handshake; local and SLURM invocations still exit.
fn retain_controller_results(
    api: ControllerApi,
    progress: &ControllerProgress,
    shutdown: &std::sync::mpsc::Receiver<()>,
    direct: Option<&mut DirectResultsRetention>,
    launcher: Option<&str>,
    execution_failed: bool,
    child_pid: &crate::signals::ChildPid,
) {
    if let Some(retention) = direct {
        if execution_failed && let Err(error) = progress.publish("failed") {
            tracing::error!(%error, "controller lifecycle could not be marked failed");
        }
        if !progress
            .shutdown_acknowledged
            .load(std::sync::atomic::Ordering::Acquire)
        {
            retention.wait(shutdown, child_pid);
        }
        // Drain the accepted shutdown HTTP response before ending the process.
        drop(api);
        if retention.finish().is_err() {
            tracing::warn!(
                "direct-results sidecar shutdown failed; delete owned resources to recover; benchmark outcome is unchanged"
            );
        }
    } else if launcher == Some("k8s") {
        // The operator fetches final metrics/files before POST /api/shutdown,
        // so this API must outlive the child. It must not outlive it forever:
        // nothing restarts this process, so an operator that neither posts
        // shutdown nor deletes the pod would leave the controller Running
        // indefinitely. Pod deletion stays the hard interruption path (the
        // idle signal handler in `signals.rs`); this window is the self-bound.
        if !progress
            .shutdown_acknowledged
            .load(std::sync::atomic::Ordering::Acquire)
            && !await_operator_shutdown(shutdown, K8S_RESULTS_RETENTION_WINDOW, child_pid)
        {
            tracing::warn!(
                window_secs = K8S_RESULTS_RETENTION_WINDOW.as_secs(),
                "operator did not acknowledge completion within the retention window; ending the controller"
            );
        }
        drop(api);
    }
}

/// How long a managed controller holds its terminal API open for the
/// operator's final fetch when no acknowledgement arrives.
///
/// This bounds the controller API's own retention, not an artifact budget:
/// the run's artifacts are served by the separate results server
/// (`--kube-results-server`), which outlives this API, so the window only
/// needs to cover the operator's final fetch against this API. It is set to
/// twice the operator's per-fetch bound
/// (`AIPERF_RESULTS_DOWNLOAD_TIMEOUT_SECONDS`, 300 s by default) so a
/// legitimate final fetch completes, and kept finite so a wedged operator
/// cannot strand the pod.
const K8S_RESULTS_RETENTION_WINDOW: std::time::Duration = std::time::Duration::from_secs(600);

/// Wait for the operator's completion acknowledgement, bounded by `window`.
///
/// Returns whether the acknowledgement arrived. A disconnected sender counts:
/// the API is being torn down anyway, so there is nothing left to serve.
fn await_operator_shutdown(
    shutdown: &std::sync::mpsc::Receiver<()>,
    window: std::time::Duration,
    child_pid: &crate::signals::ChildPid,
) -> bool {
    let started = std::time::Instant::now();
    while let Some(remaining) = window.checked_sub(started.elapsed()) {
        if remaining.is_zero() {
            return false;
        }
        if child_pid.cancellation_exit_code().is_some() {
            return false;
        }
        match shutdown.recv_timeout(remaining.min(std::time::Duration::from_secs(1))) {
            Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return true,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
    false
}

/// `AIPERF_API_SERVER_CORS_ORIGINS` (refused).
///
/// @env type: unsupported
/// @env default: null
/// @env description: Python AIPerf's opt-in CORS origin list for its API service. The native controller API serves no CORS (its browser surfaces are same-origin through the results server). Unset, empty or whitespace-only values, and `[]` with optional surrounding whitespace, leave CORS disabled; every other value is refused at controller startup by name rather than silently ignored.
const API_SERVER_CORS_ORIGINS_ENV: &str = "AIPERF_API_SERVER_CORS_ORIGINS";

/// Fail the controller by name when the oracle's CORS opt-in is set.
///
/// The native controller API has no CORS: the dashboard and live view are
/// served same-origin by the results server. Ignoring a configured origin list
/// would leave a deployment believing a cross-origin browser client can read
/// the API, so a non-empty value other than the explicit empty list `[]` is a
/// migration error.
fn refuse_unsupported_api_cors() -> anyhow::Result<()> {
    let configured = aiperf_core::env::read_raw(API_SERVER_CORS_ORIGINS_ENV)?;
    if configured
        .as_deref()
        .map(str::trim)
        .is_some_and(|value| !value.is_empty() && value != "[]")
    {
        anyhow::bail!(
            "{API_SERVER_CORS_ORIGINS_ENV} is not supported: the native controller API serves no CORS (browser clients use the same-origin results server); unset {API_SERVER_CORS_ORIGINS_ENV}"
        );
    }
    Ok(())
}

/// Validate the service-health and worker-load environment (the oracle parses
/// every documented setting at startup, so a bad override fails by name).
fn validate_service_health_env() -> anyhow::Result<()> {
    aiperf_engine::kernel::event_loop_monitor::validate_event_loop_health_env()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    aiperf_engine::capture::execute::live_presentation::validate_worker_load_env()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(())
}

/// Resolve the controller API port the operator rendered for this Pod.
///
/// The JobSet derives the controller Pod's `prometheus.io/port` annotation and
/// the operator's own progress/completion client from
/// `AIPERF_K8S_PORT_API_SERVICE`, so the listener must bind that same value. An
/// unset variable keeps the documented default; a malformed one fails closed
/// rather than binding a port the annotation and the operator are not using.
///
/// The accepted grammar is deliberately narrower than the operator's
/// Python-int spellings (`"8080.0"`, `"8_080"`): the renderer canonicalizes the
/// resolved port into a plain decimal before the container sees it, so only a
/// hand-set variable on a manual `aiperf controller` can reach the strict
/// branch, where refusing is the honest answer.
fn resolve_controller_api_port(raw: Option<&str>) -> anyhow::Result<u16> {
    let Some(raw) = raw else {
        return Ok(aiperf_core::kubernetes_contracts::vocabulary::ports::DEFAULT_API_SERVICE_PORT);
    };
    raw.trim()
        .parse::<u16>()
        .ok()
        .filter(|port| *port >= 1)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "{} rejected: {raw:?} is not a TCP port in 1..=65535",
                aiperf_core::kubernetes_contracts::vocabulary::ports::API_SERVICE_PORT_ENV
            )
        })
}

/// Read [`resolve_controller_api_port`] from this process's environment.
fn controller_api_port_from_env() -> anyhow::Result<u16> {
    let raw = aiperf_core::env::read_raw(
        aiperf_core::kubernetes_contracts::vocabulary::ports::API_SERVICE_PORT_ENV,
    )?;
    resolve_controller_api_port(raw.as_deref())
}

/// Kubernetes needs a pod-reachable service; other launchers default to local.
/// An authored host is always honored, including explicit loopback in a pod.
fn controller_api_host(authored: Option<&str>, kubernetes: bool) -> String {
    authored
        .unwrap_or(if kubernetes { "0.0.0.0" } else { "127.0.0.1" })
        .to_owned()
}

fn start_controller_api(
    shutdown: std::sync::mpsc::Sender<()>,
    progress: ControllerProgress,
    expected_pod_uid: Option<String>,
    port: u16,
    host: String,
    projection: std::sync::Arc<crate::live::web::LiveProjection>,
    results: std::sync::Arc<crate::local_results::ResultsService>,
) -> anyhow::Result<ControllerApi> {
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
    let (stop, mut stopped) = tokio::sync::oneshot::channel();
    let thread = std::thread::Builder::new()
        .name("aiperf-controller-api".to_owned())
        .spawn(move || {
            // The thread inherits the caller's mask, and `run_controller`
            // blocks it before this spawn; the runtime's worker threads are
            // covered by `on_thread_start` below. Between the two, no thread
            // in this role can take a shutdown signal's default action, so
            // `install`'s forwarder stays the only consumer.
            crate::signals::block_shutdown_signals();
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .on_thread_start(crate::signals::block_shutdown_signals)
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    let _ = ready_tx.send(Err(format!("create controller API runtime: {error}")));
                    tracing::error!(%error, "create controller API runtime");
                    return;
                }
            };
            runtime.block_on(async move {
                use bytes::Bytes;
                use futures::StreamExt;
                use hyper::{Response, StatusCode, service::service_fn};

                use crate::local_results::BuiltResponse as _;
                use hyper_util::rt::TokioIo;
                use tokio_tungstenite::WebSocketStream;
                use tokio_tungstenite::tungstenite::{Message, protocol::{Role, WebSocketConfig}};
                use tokio_tungstenite::tungstenite::handshake::derive_accept_key;

                let listener =
                    match tokio::net::TcpListener::bind((host.as_str(), port))
                        .await
                    {
                        Ok(listener) => listener,
                        Err(error) => {
                            let _ = ready_tx.send(Err(format!("bind controller API listener: {error}")));
                            tracing::error!(%error, "bind controller API listener");
                            return;
                        }
                    };
                let bound_port = match listener.local_addr() {
                    Ok(address) => address.port(),
                    Err(_) => { let _ = ready_tx.send(Err("inspect controller API listener".to_owned())); return; }
                };
                let _ = ready_tx.send(Ok(bound_port));
                let websocket_bind = crate::common::web_bind::WebBind { host, port: bound_port };
                if !websocket_bind.is_loopback() {
                    tracing::warn!(host = %websocket_bind.host, port = bound_port,
                        "controller API exposes unauthenticated metrics and shutdown on a non-loopback address");
                }
                let subscribers = std::sync::Arc::new(tokio::sync::Semaphore::new(
                    aiperf_results::live_view::bounds::MAX_SUBSCRIBERS_PER_PROJECTION,
                ));
                let mut connections = tokio::task::JoinSet::new();
                loop {
                    let connection = tokio::select! {
                        _ = &mut stopped => break,
                        connection = listener.accept() => connection,
                        _ = connections.join_next(), if !connections.is_empty() => continue,
                    };
                    let (stream, _) = match connection {
                        Ok(connection) => connection,
                        Err(error) => {
                            tracing::warn!(%error, "accept controller API connection");
                            continue;
                        }
                    };
                    let shutdown = shutdown.clone();
                    let progress = progress.clone();
                    let expected_pod_uid = expected_pod_uid.clone();
                    let projection = projection.clone();
                    let websocket_bind = websocket_bind.clone();
                    let subscribers = std::sync::Arc::clone(&subscribers);
                    let results = results.clone();
                    connections.spawn(async move {
                        let service = service_fn(move |request| {
                            let shutdown = shutdown.clone();
                            let progress = progress.clone();
                            let expected_pod_uid = expected_pod_uid.clone();
                            let projection = projection.clone();
                            let websocket_bind = websocket_bind.clone();
                            let subscribers = std::sync::Arc::clone(&subscribers);
                            let results = results.clone();
                            async move {
                                if let Some(response) = results
                                    .respond(
                                        request.method(),
                                        request.uri().path(),
                                        request.headers(),
                                    )
                                    .await
                                {
                                    return Ok::<_, std::convert::Infallible>(response);
                                }
                                if request.uri().path() == "/ws"
                                    && request.method() == hyper::Method::GET
                                {
                                    if !crate::live::web::websocket_origin_allowed(
                                        &request,
                                        &websocket_bind,
                                    ) {
                                        return Ok::<_, std::convert::Infallible>(
                                            Response::builder()
                                                .status(StatusCode::FORBIDDEN)
                                                .body(crate::local_results::full_body(Bytes::from_static(
                                                    b"{\"error\":\"forbidden_origin\"}",
                                                )))
                                                .or_internal_error("controller WebSocket rejection"),
                                        );
                                    }
                                    // Reserve atomically across both transports, including
                                    // clients that have not subscribed to any messages yet.
                                    let Ok(permit) = subscribers.try_acquire_owned() else {
                                        return Ok::<_, std::convert::Infallible>(
                                            Response::builder().status(StatusCode::SERVICE_UNAVAILABLE)
                                                .body(crate::local_results::full_body(Bytes::from_static(b"{\"error\":\"subscriber_limit\"}")))
                                                .or_internal_error("controller WebSocket rejection"));
                                    };
                                    let offered_subprotocols = request
                                        .headers()
                                        .get(hyper::header::SEC_WEBSOCKET_PROTOCOL)
                                        .and_then(|value| value.to_str().ok());
                                    if let Some(offered) = offered_subprotocols {
                                        // The versioned live-view transport is
                                        // explicit: an offered list without
                                        // the view token is refused rather
                                        // than silently downgraded to the
                                        // unversioned lifecycle stream. A
                                        // request with no subprotocol header
                                        // at all takes the unversioned path
                                        // below for its current consumers.
                                        if !offered.split(',').any(|token| {
                                            token.trim()
                                                == aiperf_results::live_view::schema::LIVE_VIEW_SUBPROTOCOL
                                        }) {
                                            return Ok::<_, std::convert::Infallible>(
                                                Response::builder()
                                                    .status(StatusCode::BAD_REQUEST)
                                                    .body(crate::local_results::full_body(Bytes::from(format!(
                                                        "{{\"error\":\"unsupported_subprotocol\",\"required\":{}}}",
                                                        serde_json::Value::from(aiperf_results::live_view::schema::LIVE_VIEW_SUBPROTOCOL)
                                                    ))))
                                                    .or_internal_error("controller WebSocket rejection"),
                                            );
                                        }
                                        let Some(key) = request
                                            .headers()
                                            .get(hyper::header::SEC_WEBSOCKET_KEY)
                                            .cloned()
                                        else {
                                            return Ok::<_, std::convert::Infallible>(
                                                Response::builder()
                                                    .status(StatusCode::BAD_REQUEST)
                                                    .body(crate::local_results::full_body(Bytes::from_static(b"missing WebSocket key")))
                                                    .or_internal_error("controller WebSocket rejection"),
                                            );
                                        };
                                        let base = match request.uri().query() {
                                            None | Some("") => None,
                                            Some(query) => match crate::live::web::parse_base_cursor(query) {
                                                Some(base) => base,
                                                None => {
                                                    return Ok::<_, std::convert::Infallible>(
                                                        Response::builder()
                                                            .status(StatusCode::BAD_REQUEST)
                                                            .body(crate::local_results::full_body(Bytes::from_static(b"{\"error\":\"invalid_cursor\"}")))
                                                            .or_internal_error("controller WebSocket rejection"),
                                                    );
                                                }
                                            },
                                        };
                                        // The subscriber cap guards the
                                        // projection's bounded queues and is
                                        // checked before the upgrade.
                                        if projection.subscriber_count()
                                            >= aiperf_results::live_view::bounds::MAX_SUBSCRIBERS_PER_PROJECTION
                                        {
                                            return Ok::<_, std::convert::Infallible>(
                                                Response::builder()
                                                    .status(StatusCode::SERVICE_UNAVAILABLE)
                                                    .body(crate::local_results::full_body(Bytes::from_static(b"{\"error\":\"subscriber_limit\"}")))
                                                    .or_internal_error("controller WebSocket rejection"),
                                            );
                                        }
                                        let mut request = request;
                                        let upgrade = hyper::upgrade::on(&mut request);
                                        tokio::spawn(async move {
                                            let _permit = permit;
                                            let Ok(upgraded) = upgrade.await else { return };
                                            let mut config = WebSocketConfig::default();
                                            // Incoming frames are bounded by
                                            // the same budget as outgoing
                                            // ones; the read-only stream
                                            // admits no application data.
                                            config.max_frame_size = Some(aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES);
                                            config.max_message_size = Some(aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES);
                                            config.max_write_buffer_size = 4 * 1024 * 1024;
                                            let mut socket = WebSocketStream::from_raw_socket(
                                                TokioIo::new(upgraded), Role::Server, Some(config),
                                            ).await;
                                            crate::live::web::serve_live_view_websocket(
                                                &projection, &mut socket, base,
                                            ).await;
                                        });
                                        return Ok(Response::builder()
                                            .status(StatusCode::SWITCHING_PROTOCOLS)
                                            .header(hyper::header::CONNECTION, "Upgrade")
                                            .header(hyper::header::UPGRADE, "websocket")
                                            .header(
                                                hyper::header::SEC_WEBSOCKET_ACCEPT,
                                                derive_accept_key(key.as_bytes()),
                                            )
                                            .header(
                                                hyper::header::SEC_WEBSOCKET_PROTOCOL,
                                                aiperf_results::live_view::schema::LIVE_VIEW_SUBPROTOCOL,
                                            )
                                            .body(crate::local_results::full_body(Bytes::new()))
                                            .or_internal_error("controller WebSocket upgrade"));
                                    }
                                    let Some(key) = request
                                        .headers()
                                        .get(hyper::header::SEC_WEBSOCKET_KEY)
                                        .cloned()
                                    else {
                                        return Ok::<_, std::convert::Infallible>(
                                            Response::builder()
                                                .status(StatusCode::BAD_REQUEST)
                                                .body(crate::local_results::full_body(Bytes::from_static(b"missing WebSocket key")))
                                                .or_internal_error("controller WebSocket rejection"),
                                        );
                                    };
                                    let mut request = request;
                                    let upgrade = hyper::upgrade::on(&mut request);
                                    tokio::spawn(async move {
                                        let _permit = permit;
                                        let Ok(upgraded) = upgrade.await else { return };
                                        let mut config = WebSocketConfig::default();
                                        config.max_frame_size = Some(aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES);
                                        config.max_message_size = config.max_frame_size;
                                        config.max_write_buffer_size = 4 * 1024 * 1024;
                                        let mut socket = WebSocketStream::from_raw_socket(
                                            TokioIo::new(upgraded), Role::Server, Some(config),
                                        ).await;
                                        let mut changes: Option<crate::live::web::LiveSubscription> = None;
                                        let mut events = progress.events.subscribe();
                                        let mut filter = LegacyWsFilter::default();
                                        let mut last_metrics = String::new();
                                        loop {
                                            // A poisoned lifecycle never recovers: answer the
                                            // subscription with the error, then end the socket so
                                            // no queued pre-subscription frame follows it.
                                            let mut close_after_replies = false;
                                            let replies = tokio::select! {
                                                frame = socket.next() => match frame {
                                                    Some(Ok(Message::Close(_))) | None => break,
                                                    Some(Ok(Message::Ping(payload))) => {
                                                        if crate::live::web::send(&mut socket, Message::Pong(payload)).await.is_err() { break; }
                                                        Vec::new()
                                                    }
                                                    Some(Ok(Message::Text(payload))) => {
                                                        let was_metrics = filter.delivers("realtime_metrics");
                                                        let was_lifecycle = filter.delivers("system_state");
                                                        let mut replies = filter.handle(&payload);
                                                        if !was_lifecycle && filter.delivers("system_state") {
                                                            match progress.subscribe_snapshot() {
                                                                Ok((receiver, snapshot)) => {
                                                                    events = receiver;
                                                                    replies.push(snapshot);
                                                                }
                                                                Err(error) => {
                                                                    replies.push(controller_ws_error("lifecycle_unavailable", &error.to_string()));
                                                                    close_after_replies = true;
                                                                }
                                                            }
                                                        }
                                                        if !was_metrics && filter.delivers("realtime_metrics") {
                                                            // Watch before cutting the initial table.
                                                            changes = Some(projection.subscribe_changes());
                                                            last_metrics = controller_realtime_metrics(&projection);
                                                            replies.push(last_metrics.clone());
                                                        } else if !filter.delivers("realtime_metrics") {
                                                            changes = None;
                                                        }
                                                        replies
                                                    }
                                                    Some(Ok(Message::Binary(_))) => vec![controller_ws_error("invalid_frame", "Expected a text JSON frame")],
                                                    Some(Err(_)) => break,
                                                    _ => Vec::new(),
                                                },
                                                event = events.recv() => match event {
                                                    Ok(frame) if filter.delivers("system_state") => vec![frame],
                                                    Ok(_) => Vec::new(),
                                                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) if !filter.delivers("system_state") => Vec::new(),
                                                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                                                        let _ = crate::live::web::send(&mut socket, Message::Text(controller_ws_error("resync_required", "Lifecycle gap; reconnect and subscribe for a fresh snapshot").into())).await;
                                                        break;
                                                    }
                                                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                                                },
                                                change = async {
                                                    match changes.as_mut() {
                                                        Some(changes) => changes.recv().await,
                                                        None => std::future::pending().await,
                                                    }
                                                } => match change {
                                                    crate::live::web::LiveFrameReceipt::Frame { is_reset: false, .. } => {
                                                        if filter.delivers("realtime_metrics") {
                                                            let metrics = controller_realtime_metrics(&projection);
                                                            if metrics != last_metrics {
                                                                last_metrics.clone_from(&metrics);
                                                                vec![metrics]
                                                            } else { Vec::new() }
                                                        } else { Vec::new() }
                                                    }
                                                    crate::live::web::LiveFrameReceipt::Closed => break,
                                                    _ => {
                                                        let _ = crate::live::web::send(&mut socket, Message::Text(controller_ws_error("resync_required", "Projection gap; reconnect and subscribe for a fresh snapshot").into())).await;
                                                        break;
                                                    }
                                                },
                                            };
                                            let mut closed = false;
                                            for reply in replies {
                                                if crate::live::web::send(&mut socket, Message::Text(reply.into())).await.is_err() {
                                                    closed = true;
                                                    break;
                                                }
                                            }
                                            if closed || close_after_replies { break; }
                                        }
                                    });
                                    return Ok(Response::builder()
                                        .status(StatusCode::SWITCHING_PROTOCOLS)
                                        .header(hyper::header::CONNECTION, "Upgrade")
                                        .header(hyper::header::UPGRADE, "websocket")
                                        .header(
                                            hyper::header::SEC_WEBSOCKET_ACCEPT,
                                            derive_accept_key(key.as_bytes()),
                                        )
                                        .body(crate::local_results::full_body(Bytes::new()))
                                        .or_internal_error("controller WebSocket upgrade"));
                                }
                                let action = controller_api_action(
                                    request.method().as_str(),
                                    request.uri().path(),
                                );
                                let (status, content_type, body) = match action {
                                    ControllerApiAction::Shutdown => {
                                        let identity_matches = expected_pod_uid.as_deref().is_none_or(|expected| request.headers().get("x-aiperf-controller-pod-uid").and_then(|value| value.to_str().ok()) == Some(expected));
                                        if !identity_matches {
                                            (StatusCode::CONFLICT, JSON, "{\"error\":\"controller Pod incarnation does not match\"}".to_owned())
                                        } else {
                                            let accept = match progress.snapshot() {
                                                Ok(frame) => terminal_controller_state(&frame),
                                                // A poisoned lifecycle already fails the run at
                                                // reconciliation and never becomes terminal, so
                                                // refusing would only strand the fetcher for the
                                                // whole retention window. Shutdown needs no
                                                // trustworthy lifecycle state: accept it.
                                                Err(error) => {
                                                    tracing::error!(%error, "accepting controller shutdown over a poisoned lifecycle");
                                                    true
                                                }
                                            };
                                            if accept {
                                                // Supervision may consume the wakeup before retention
                                                // starts. The accepted acknowledgement is durable.
                                                if !progress.shutdown_acknowledged.swap(true, std::sync::atomic::Ordering::AcqRel) {
                                                    let _ = shutdown.send(());
                                                }
                                                // 200, as the oracle's `/api/shutdown`: its clients
                                                // treat only 200 as an accepted shutdown.
                                                (StatusCode::OK, JSON, "{\"status\":\"shutting_down\"}".to_owned())
                                            } else {
                                                (
                                                    StatusCode::CONFLICT,
                                                    JSON,
                                                    "{\"error\":\"controller is still running\"}".to_owned(),
                                                )
                                            }
                                        }
                                    }
                                    ControllerApiAction::Health => {
                                        (StatusCode::OK, PROBE_TEXT, "ok".to_owned())
                                    }
                                    ControllerApiAction::Ready => match progress.snapshot() {
                                        Err(error) => controller_lifecycle_unavailable(PROBE_TEXT, &error),
                                        Ok(frame)
                                            if frame == controller_lifecycle_frame("starting")
                                                || terminal_controller_state(&frame) =>
                                        {
                                            (StatusCode::SERVICE_UNAVAILABLE, PROBE_TEXT, "not ready".to_owned())
                                        }
                                        Ok(_) => (StatusCode::OK, PROBE_TEXT, "ok".to_owned()),
                                    },
                                    ControllerApiAction::Status => match progress.snapshot() {
                                        Ok(frame) => (StatusCode::OK, JSON, frame),
                                        Err(error) => controller_lifecycle_unavailable(JSON, &error),
                                    },
                                    ControllerApiAction::LiveView => match crate::live::web::snapshot_body(&projection) {
                                        Ok(body) => (StatusCode::OK, JSON, body),
                                        Err(error) => (
                                            StatusCode::SERVICE_UNAVAILABLE,
                                            JSON,
                                            format!(
                                                "{{\"error\":\"snapshot_unavailable\",\"detail\":{}}}",
                                                serde_json::to_string(
                                                    &crate::live::web::bounded_snapshot_detail(&error),
                                                )
                                                    .unwrap_or_else(|_| "\"unrepresentable\"".to_owned())
                                            ),
                                        ),
                                    },
                                    ControllerApiAction::Metrics => match controller_metrics_body(&projection) {
                                        Ok(body) => (StatusCode::OK, JSON, body),
                                        Err(_) => (StatusCode::SERVICE_UNAVAILABLE,
                                            JSON,
                                            "{\"error\":\"metrics_unavailable\"}".to_owned()),
                                    },
                                    // The oracle's `PlainTextResponse`, so a scraper
                                    // reads the exposition's own media type.
                                    ControllerApiAction::Prometheus => (
                                        StatusCode::OK,
                                        PROMETHEUS_TEXT,
                                        crate::live::web::prometheus_body(&projection),
                                    ),
                                    ControllerApiAction::Progress => match controller_progress_body(&projection, &progress) {
                                        Ok(body) => (StatusCode::OK, JSON, body),
                                        Err(_) => (StatusCode::SERVICE_UNAVAILABLE,
                                            JSON,
                                            "{\"error\":\"progress_unavailable\"}".to_owned()),
                                    },
                                    ControllerApiAction::NotFound => {
                                        (StatusCode::NOT_FOUND, JSON, "{\"error\":\"not found\"}".to_owned())
                                    }
                                };
                                let mut response = Response::builder()
                                    .status(status)
                                    .header("content-type", content_type);
                                if action == ControllerApiAction::Prometheus {
                                    // A scrape is a live reading; never serve a
                                    // cached one.
                                    response = response.header("cache-control", "no-store");
                                }
                                Ok::<_, std::convert::Infallible>(
                                    response
                                        .body(crate::local_results::full_body(Bytes::from(body)))
                                        .or_internal_error("controller API response"),
                                )
                            }
                        });
                        // A partial request or an idle keep-alive is bounded by
                        // the header-read deadline; a response in flight (a
                        // result download) or an upgraded WebSocket is not.
                        let connection =
                            crate::local_results::header_bounded_http1_builder()
                                .serve_connection(TokioIo::new(stream), service)
                                .with_upgrades();
                        if let Err(error) = connection.await {
                            tracing::debug!(%error, "controller API HTTP connection ended with an error");
                        }
                    });
                }
                let _ = tokio::time::timeout(std::time::Duration::from_secs(2), async {
                    while connections.join_next().await.is_some() {}
                }).await;
                connections.abort_all();
            });
            runtime.shutdown_timeout(std::time::Duration::ZERO);
        })
        .map_err(|error| anyhow::anyhow!("start controller API thread: {error}"))?;
    let mut api = ControllerApi {
        stop: Some(stop),
        thread: Some(thread),
        port: 0,
    };
    match ready_rx.recv_timeout(std::time::Duration::from_secs(5)) {
        Ok(Ok(port)) => {
            api.port = port;
            Ok(api)
        }
        Ok(Err(error)) => Err(anyhow::anyhow!(error)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            anyhow::bail!("timed out waiting for controller API listener")
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            anyhow::bail!("controller API thread exited before binding its listener")
        }
    }
}

/// Construct the controller's results service after resolving its authorized root.
fn controller_results_service(
    run: &aiperf_core::config::model::BenchmarkRun,
) -> anyhow::Result<std::sync::Arc<crate::local_results::ResultsService>> {
    let is_kubernetes =
        std::env::var(aiperf_engine::kernel::worker_group_launcher::DISTRIBUTED_LAUNCHER_ENV)
            .is_ok_and(|launcher| launcher == "k8s");
    let results = if is_kubernetes {
        crate::local_results::ResultsService::kubernetes(
            run.artifact_dir.clone(),
            aiperf_core::config::model::artifacts::report_artifact_name(run.cfg.artifacts.as_ref()),
        )
    } else {
        crate::local_results::ResultsService::local(
            run.artifact_dir.clone(),
            aiperf_core::config::model::artifacts::report_artifact_name(run.cfg.artifacts.as_ref()),
        )
    };
    Ok(std::sync::Arc::new(
        results
            .with_export_visibility(run.cfg.export.as_ref())
            .with_environment_compression()?,
    ))
}

/// Run the controller role from its mounted canonical benchmark run.
pub fn run_controller(args: &[String]) -> anyhow::Result<i32> {
    // Block before anything else spawns a thread. `controller` is a public
    // command, so `main` leaves the shutdown mask unblocked; every thread this
    // role starts before [`crate::signals::install`] would otherwise inherit
    // that disposition and take SIGINT/SIGTERM's default action. A SIGTERM
    // (pod eviction) would then kill the controller outright — no forward to
    // the execution child, no reap, no `cancelled` publication — instead of
    // reaching the `sigwait` owner. The dashboard (`dashboard_view.rs`) and
    // `profile` hold the same contract for their own threads.
    crate::signals::block_shutdown_signals();
    // Help parses ahead of validation, bootstrap reads, and the execution
    // child: a `--help` prints the declared surface instead of starting the
    // role.
    let Some(args) = crate::command_line::parse_canonical::<
        crate::canonical_options::commands::CanonicalControllerArgs,
    >("aiperf controller", args)?
    else {
        return Ok(0);
    };
    let mut retention = DirectResultsRetention::new(
        args.retain_results_seconds,
        args.direct_results_root.clone(),
        args.controller_pod_uid.as_deref(),
    )?;
    let expected_pod_uid = args.controller_pod_uid.clone();
    // The controller executes the run's control hooks (which can sign), so it
    // validates the re-resolution interval exactly as the profile parent does.
    aiperf_core::transport_http_wire::transport::headers::validate_correlation_header_env()?;
    aiperf_core::transport_http_wire::transport::http_transport::validate_sigv4_reresolve_interval_env()
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    aiperf_core::transport_http_wire::config::defaults::validate_http_environment()?;
    // The oracle's settings model parses every documented timing variable at
    // `Environment` initialization regardless of consumption, so an invalid
    // timing override fails
    // here even when no ramp, series, or drain wait runs; values stay lazy.
    aiperf_workloads::timing::validate_timing_env()
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    crate::profile::progress::min_update_percent()?;
    validate_service_health_env()?;
    refuse_unsupported_api_cors()?;
    let path = benchmark_run_path(args)?;
    let bytes = read_controller_run(&path)?;
    let decoded = decode_controller_run(&bytes)?;
    let run = decoded.run;
    // Mounted runs bypass the profile parent; adopt their authored level before
    // role logging and resolved-directive propagation to the execution child.
    crate::logging::apply_run_level(run.cfg.logging.level);
    let launcher =
        std::env::var(aiperf_engine::kernel::worker_group_launcher::DISTRIBUTED_LAUNCHER_ENV).ok();
    let api_host = controller_api_host(
        run.cfg
            .runtime
            .as_ref()
            .and_then(|runtime| runtime.api_host.as_deref()),
        launcher.as_deref() == Some("k8s") || retention.is_some(),
    );
    let benchmark_id = run.benchmark_id.clone();
    let ready_marker = aiperf_results::results_layout::ready_marker_path(&run.artifact_dir);
    // The mounted run config carries redaction placeholders for credentials
    // the CR could not hold; the pod template's Secret-backed env (required
    // at admission by `aiperf_kube::jobs::credential_transport::validate_kubernetes_credential_transport`)
    // fills them here, before the run crosses the protocol-v2 boundary. A
    // placeholder with no injected value fails closed instead of
    // authenticating as `<redacted>`.
    aiperf_core::config::validate::refuse_unresolved_run_endpoint_credentials(&run.cfg)?;
    aiperf_core::config::validate::refuse_unresolved_run_dataset_credentials(&run.cfg)?;
    // The `/metrics` exposition describes the run it belongs to, so the
    // identifying labels are captured here, before the run crosses the wire.
    let prometheus_info_labels = crate::live::web::prometheus::info_labels(&run);
    // The protocol serializer retains explicit nulls required by the strict
    // direct wire; plain BenchmarkRun serde intentionally omits some of them.
    let request = aiperf_core::protocol::runner_v2::RunRequestV2 {
        protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
        run,
    };
    let results = controller_results_service(&request.run)?;
    // The resolved tokenizer name, carried out of band so the execution child
    // can start the right built-in encoding's table build before it reads the
    // request instead of guessing `builtin`. Same channel and same reasoning as
    // the `profile` parent: the prewarm must start before the request is
    // decoded, and a Hugging Face name or a path warms nothing. The name is the
    // authored `cfg.tokenizer.name` when one exists, else the same
    // primary-model derivation the load path applies.
    let tokenizer_prewarm = crate::execute_mode::tokenizer_prewarm_option(&request.run);
    // A `generated_agent` run gets a fresh execution nonce here, in the role
    // that builds the outgoing execution request, after canonical resolution:
    // the mounted run and every surface derived from it stay free of a random
    // value. This rank is the parent for a cluster run — its execution child
    // below and every worker group it serves receive this one nonce, which is
    // what makes the run's wire session identity and salt consistent across
    // the run. Without it the adapter refuses the run outright.
    let outgoing = crate::generated_agent_plan::prepare_execution(&request);
    let nonce_origin = outgoing.as_ref().map(|outgoing| outgoing.nonce_origin);
    let request = serde_json::to_vec(
        outgoing
            .as_ref()
            .map_or(&request, |outgoing| &outgoing.request),
    )?;
    let (shutdown_tx, shutdown_rx) = std::sync::mpsc::channel();
    let progress = ControllerProgress::new().with_ready_marker(ready_marker);
    // The observation projection the child's event stream folds into and the
    // `/ws` live-view surface publishes. It is a read-only side
    // channel: observation never owns control, reaping, or the child pipes.
    let projection = std::sync::Arc::new(crate::live::web::LiveProjection::new(
        crate::live::web::run_identity(&benchmark_id),
        prometheus_info_labels,
    ));
    let api = start_controller_api(
        shutdown_tx,
        progress.clone(),
        expected_pod_uid,
        controller_api_port_from_env()?,
        api_host,
        std::sync::Arc::clone(&projection),
        std::sync::Arc::clone(&results),
    )?;
    let _failure_on_drop = ControllerFailureOnDrop(progress.clone());
    tracing::debug!(port = api.port, "controller API listener ready");
    // The controller's lag monitor lives for the whole role (execution, the
    // retained results window, and every early-error return): the guard stops
    // and joins its thread when this function returns.
    let _event_loop_monitor = aiperf_engine::kernel::event_loop_monitor::spawn_thread("controller");
    let executable = std::env::current_exe()
        .map_err(|error| anyhow::anyhow!("failed to resolve the aiperf executable: {error}"))?;
    use std::process::{Command, Stdio};
    let mut command = Command::new(executable);
    command
        .arg(crate::execute_mode::EXECUTE_V2_FLAG)
        .stdin(Stdio::piped())
        // The child's protocol-v2 event stream is piped, not inherited: the
        // bounded reader below is its single owner, folds admitted events
        // into the observation projection, and re-emits every frame on this
        // role's own stdout — the run's public event stream the role used to
        // inherit, preserved rather than dropped.
        .stdout(Stdio::piped())
        // This inherited-stderr execution child writes raw UTF-8, without a final-sink relay.
        .stderr(Stdio::inherit())
        // Same resolved-directive propagation as the profile parent: the
        // child's `--execute-v2` argv carries no verbosity flags. Generated
        // directives contain only level/target pairs, never secrets; an
        // operator-set `AIPERF_LOG` is arbitrary EnvFilter text passed
        // through unchanged by design.
        .env(crate::logging::LOG_ENV, crate::logging::current_directive())
        // The run handed to the child is already credential-filled; the
        // Secret-backed injection vars stay out of its environment (the
        // oracle pops them for the same reason) so nothing downstream can
        // publish them through a spawned service or /proc/<pid>/environ.
        .env_remove("AIPERF_INJECTED_API_KEY")
        .env_remove("AIPERF_INJECTED_HEADERS")
        .env_remove("AIPERF_INJECTED_ENDPOINT_URLS")
        .env_remove("AIPERF_INJECTED_PROXY_URL")
        .env_remove("AIPERF_INJECTED_DATASET_URLS")
        .env_remove("AIPERF_INJECTED_SECRET_SLOTS")
        .env_remove("OPENAI_API_KEY");
    // Same out-of-band channel the profile parent uses: the adapter rejects
    // unknown dataset options, so the child cannot learn the nonce's origin
    // from the request.
    if let Some(origin) = nonce_origin {
        command.env(
            crate::generated_agent_plan::NONCE_ORIGIN_ENV,
            origin.as_str(),
        );
    }
    #[cfg(any(unix, feature = "distributed"))]
    let _credential_handoff = crate::execution_credentials::prepare_execution_credentials(
        &mut command,
        &decoded.slots.encode_execution_inventory_private()?,
        &decoded.independently_injected_slots,
    )?;
    // This controller rank is the parent of the execution child spawned below,
    // so that child's owned tree is rooted here. Read from the kernel, never
    // computed, so the anchor pins this process instance across PID reuse;
    // `None` on a platform or read failure, with a bounded reason logged. The
    // child re-validates it against its own ancestry and falls back to a
    // current-process census if it is missing or refused — the same
    // out-of-band argv path the `profile` parent uses, and never the
    // serialized request.
    if let Some(token) = crate::execute_mode::capture_owned_tree_anchor()
        .and_then(crate::execute_mode::owned_tree_anchor_token)
    {
        command.arg(crate::execute_mode::OWNED_TREE_ANCHOR_FLAG);
        command.arg(token);
    }
    if let Some(prewarm) = tokenizer_prewarm {
        command.args(prewarm);
    }
    aiperf_core::host_probe::process::unblock_signals_in_child(&mut command);
    aiperf_core::fsio::process::set_parent_death_signal(&mut command);
    let child_pid = crate::signals::install();
    let _finalization = child_pid.protect_finalization();
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            child_pid.clear();
            return Err(anyhow::anyhow!(
                "failed to spawn `aiperf --execute-v2`: {error}"
            ));
        }
    };
    child_pid.set(child.id());
    publish_running_or_reap(&progress, &mut child, &child_pid)?;
    // The reader thread is the child stdout's only owner; it runs
    // concurrently with the control writer and the reap loop below and never
    // blocks either. A reader that cannot start fails the spawn closed rather
    // than leaving the child to stall on a full pipe.
    let secret_values = decoded.slots.secret_values();
    let mut event_reader = match child.stdout.take() {
        Some(stdout) => match spawn_controller_event_reader(
            stdout,
            benchmark_id,
            std::sync::Arc::clone(&projection),
            progress.clone(),
            secret_values,
        ) {
            Ok(reader) => Some(reader),
            Err(error) => {
                let _ = child.kill();
                let _ = child_pid.reap(&mut child);
                child_pid.clear();
                return Err(error);
            }
        },
        None => {
            let _ = child.kill();
            let _ = child_pid.reap(&mut child);
            child_pid.clear();
            return Err(anyhow::anyhow!(
                "failed to open `aiperf --execute-v2` stdout"
            ));
        }
    };
    let outcome = reap_controller_execution(
        &mut child,
        &child_pid,
        &request,
        &shutdown_rx,
        event_reader.as_mut(),
        &progress,
    );
    finalize_controller_observation_and_results(
        projection.as_ref(),
        results.as_ref(),
        &progress,
        &outcome,
    );
    child_pid.clear();
    // Observation, results, and their markers are committed. Retention only
    // serves those completed artifacts, so it must not absorb pod termination
    // for the rest of the wait; idle signal handling is restored here.
    drop(_finalization);
    let launcher =
        std::env::var(aiperf_engine::kernel::worker_group_launcher::DISTRIBUTED_LAUNCHER_ENV).ok();
    retain_controller_results(
        api,
        &progress,
        &shutdown_rx,
        retention.as_mut(),
        launcher.as_deref(),
        outcome.is_err(),
        &child_pid,
    );
    // `outcome` already carries the role's final exit code. The cancellation
    // latch is deliberately not re-read here: doing so after retention could
    // change the process code without revisiting the finalized surfaces.
    outcome.map(|outcome| outcome.code)
}

/// Publish `running` for a spawned execution child. A poisoned lifecycle
/// cannot be published, so the child is killed and reaped before the error
/// returns rather than left running without supervision.
fn publish_running_or_reap(
    progress: &ControllerProgress,
    child: &mut std::process::Child,
    child_pid: &crate::signals::ChildPid,
) -> Result<(), ControllerLifecyclePoisoned> {
    progress.publish("running").inspect_err(|_| {
        let _ = child.kill();
        let _ = child_pid.reap(child);
        child_pid.clear();
    })
}

/// Hand off the request, reap through the production shutdown and host-exit
/// arms, drain the admitted terminal, and publish their one reconciled outcome.
fn reap_controller_execution(
    child: &mut std::process::Child,
    child_pid: &crate::signals::ChildPid,
    request: &[u8],
    shutdown_rx: &std::sync::mpsc::Receiver<()>,
    event_reader: Option<&mut ControllerEventReader>,
    progress: &ControllerProgress,
) -> anyhow::Result<ControllerReapOutcome> {
    let outcome = (|| -> anyhow::Result<ControllerReapOutcome> {
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("failed to open `aiperf --execute-v2` stdin"))?;
        if handoff_controller_request(&mut stdin, request)? == ControllerRequestHandoff::ChildClosed
        {
            // A forwarded signal can make the child close its request pipe while
            // a large handoff is still blocked. Reap it instead of turning that
            // cancellation into a controller write failure.
            tracing::debug!("execution child closed its request pipe before the handoff completed");
        }
        // Keep a successfully opened stdin alive for the child's duplex control
        // channel; a closed handoff is already detached by the child.
        loop {
            if shutdown_rx.try_recv().is_ok() {
                return Ok(shutdown_controller_child(child, child_pid)?);
            }
            if let Some(status) = try_reap_controller_child(child, child_pid)? {
                // Start with the host-observed outcome. Once the event reader
                // drains, terminal reconciliation below supplies the one final
                // verdict used by every public result surface.
                return Ok(ControllerReapOutcome::new(
                    status.code(),
                    child_pid.cancellation_exit_code(),
                    false,
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    })();
    if outcome.is_err() {
        let _ = child.kill();
        // The fenced reap clears the slot with the observation; `clear()` below
        // stays as the fallback for a child this error path could not reap.
        let _ = child_pid.reap(child);
        if let Err(error) = progress.publish("failed") {
            tracing::error!(%error, "controller lifecycle could not be marked failed");
        }
    }
    // Never retain a released PID while draining inherited pipes or finalizing views.
    child_pid.clear();
    // The child is reaped on every path above, so its stdout is at EOF: the
    // reader drains the admitted stream (folding the received terminal, and
    // relaying every frame it consumed) and exits. Only then does the
    // projection learn the host-verified outcome. Both reaped outcomes — a
    // clean exit and the shutdown-kill arm, which also returns `Ok(status)` —
    // drain without cancellation first, so the terminal frame is relayed;
    // only an error inside the reap closure, where the child may not be reaped
    // at all, is cancelled up front.
    if let Some(reader) = event_reader {
        if outcome.is_ok() {
            reader.drain_and_join();
        } else {
            reader.stop_and_join();
        }
    }
    // Publish only after the admitted terminal and reaped host status produce
    // one final outcome: a provisional host state must never complete the run
    // or accept an operator shutdown before a delayed terminal is reconciled.
    // Frozen success stays completed/0, retained failure owns its verdict while
    // preserving signal identity, and terminal cancellation outranks a clean
    // host status. No later latch read can split these surfaces.
    let outcome = outcome?;
    Ok(outcome.reconcile(progress)?.publish(progress)?)
}

/// Commit the reconciled outcome and retained terminal metadata to observation
/// and results in the same order used by the controller role.
fn finalize_controller_observation_and_results(
    projection: &crate::live::web::LiveProjection,
    results: &crate::local_results::ResultsService,
    progress: &ControllerProgress,
    outcome: &anyhow::Result<ControllerReapOutcome>,
) {
    // A poisoned lifecycle already turned `outcome` into an error in
    // `reap_controller_execution`; its metadata is not trusted here either.
    match progress.runtime_metadata() {
        Ok((
            run_origin_utc_ns,
            incomplete_reason,
            no_profile_results,
            processing_diagnostics,
            fatal_errors,
            runtime_submission_invalid_reasons,
        )) => {
            results.note_runtime_metadata(
                run_origin_utc_ns,
                incomplete_reason,
                fatal_errors,
                runtime_submission_invalid_reasons,
            );
            if no_profile_results {
                results.note_no_profile_results();
            }
            results.note_processing_diagnostics(processing_diagnostics);
        }
        Err(error) => {
            tracing::error!(%error, "controller runtime metadata unavailable for results");
        }
    }
    let succeeded = outcome.as_ref().is_ok_and(|outcome| outcome.succeeded());
    crate::live::observation::LiveObservation::finalize(projection, succeeded);
    note_controller_results_outcome(results, outcome);
    results.finalize(succeeded);
}

/// Apply the reconciled outcome to the outer results cancellation status.
fn note_controller_results_outcome(
    results: &crate::local_results::ResultsService,
    outcome: &anyhow::Result<ControllerReapOutcome>,
) {
    match outcome {
        Ok(outcome) if outcome.is_cancelled() => results.note_cancelled(),
        Ok(outcome) if outcome.is_failed() => results.note_failed(),
        Err(_) => results.note_failed(),
        _ => {}
    }
}

/// Reap and invalidate the signal target together, before any pipe drain.
fn try_reap_controller_child(
    child: &mut std::process::Child,
    child_pid: &crate::signals::ChildPid,
) -> std::io::Result<Option<std::process::ExitStatus>> {
    child_pid.try_reap(child)
}

/// Host-derived outcome before the drained terminal is reconciled.
///
/// Cancellation is always non-success, including when it races a clean child
/// exit. Unix `Child::kill` succeeds on an already-exited but unreaped child,
/// so an accepted explicit shutdown can still reap zero; that arm selects
/// `cancelled` and non-zero rather than reporting success. A latched
/// SIGINT/SIGTERM likewise supplies 130/143. Only a zero reap with neither
/// cancellation fact is `completed`/`0`. This provisional state is not
/// published until [`Self::reconcile`] has folded in the terminal verdict.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ControllerReapOutcome {
    code: i32,
    state: &'static str,
    reaped_code: Option<i32>,
}

impl ControllerReapOutcome {
    fn new(
        reaped_code: Option<i32>,
        cancellation_code: Option<i32>,
        shutdown_requested: bool,
    ) -> Self {
        let code = controller_exit_code(reaped_code, cancellation_code, shutdown_requested);
        let state = if cancellation_code.is_some() || shutdown_requested {
            "cancelled"
        } else if reaped_code == Some(0) {
            "completed"
        } else {
            "failed"
        };
        Self {
            code,
            state,
            reaped_code,
        }
    }

    /// Publish this state without duplicating an already-delivered lifecycle.
    fn publish(self, progress: &ControllerProgress) -> Result<Self, ControllerLifecyclePoisoned> {
        if progress.snapshot()? != controller_lifecycle_frame(self.state) {
            progress.publish(self.state)?;
        }
        Ok(self)
    }

    /// Fold the drained terminal into the host outcome before finalization.
    ///
    /// A frozen succeeded terminal preserves `completed`/0 over a later latch
    /// only when the child reaped zero. Any nonzero or uncodeable reap remains
    /// a contradictory failure. An admitted failure owns its verdict while
    /// retaining a signal's 130/143 identity, and terminal cancellation
    /// outranks a clean reap. Every other non-success outcome is non-zero.
    fn reconcile(self, progress: &ControllerProgress) -> Result<Self, ControllerLifecyclePoisoned> {
        let terminal_outcome = progress.terminal_outcome()?;
        let state = if progress.snapshot_with_failure()?.1.is_some() {
            "failed"
        } else {
            match terminal_outcome {
                Some(RunOutcomeV2::Succeeded) if self.reaped_code == Some(0) => "completed",
                Some(RunOutcomeV2::Succeeded) => "failed",
                Some(RunOutcomeV2::Failed) => "failed",
                Some(RunOutcomeV2::Cancelled) => "cancelled",
                None => self.state,
            }
        };
        let code =
            if terminal_outcome == Some(RunOutcomeV2::Succeeded) && self.reaped_code == Some(0) {
                0
            } else if self.code == 0 && state != "completed" {
                1
            } else {
                self.code
            };
        Ok(Self {
            code,
            state,
            reaped_code: self.reaped_code,
        })
    }

    fn succeeded(self) -> bool {
        self.state == "completed" && self.code == 0
    }

    fn is_cancelled(self) -> bool {
        self.state == "cancelled"
    }

    fn is_failed(self) -> bool {
        self.state == "failed"
    }
}

/// Kill and reap after an accepted explicit shutdown request.
///
/// The accepted request selects cancellation; the fenced reap invalidates the
/// signal target and supplies the status used to choose its non-zero exit code.
/// In particular, a zero zombie reap cannot turn this arm back into success.
fn shutdown_controller_child(
    child: &mut std::process::Child,
    child_pid: &crate::signals::ChildPid,
) -> std::io::Result<ControllerReapOutcome> {
    child.kill()?;
    let status = child_pid.reap(child)?;
    Ok(ControllerReapOutcome::new(
        status.code(),
        child_pid.cancellation_exit_code(),
        true,
    ))
}

/// The process exit code for one reaped execution-child status.
///
/// The cancellation code is sampled once by the caller and shared with the
/// lifecycle derivation, so a newly arriving signal cannot split the pair. A
/// latched signal always supplies 130/143. Explicit shutdown without a signal
/// preserves a non-zero child code but maps a zero or uncodeable reap to `1`:
/// entering that arm already means the run was cancelled, never successful.
fn controller_exit_code(
    reaped_code: Option<i32>,
    cancellation_code: Option<i32>,
    shutdown_requested: bool,
) -> i32 {
    if let Some(code) = cancellation_code {
        return code;
    }
    match (reaped_code, shutdown_requested) {
        (Some(0), true) | (None, _) => 1,
        (Some(code), _) => code,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ControllerRequestHandoff {
    Written,
    ChildClosed,
}

/// Write the initial request, distinguishing a closed child from an I/O error.
///
/// A closed pipe carries no verdict of its own: the caller obtains the child's
/// actual terminal outcome through the ordinary reap loop. A successful writer
/// stays alive for the rest of that loop as the child's duplex control channel.
fn handoff_controller_request(
    stdin: &mut impl std::io::Write,
    request: &[u8],
) -> std::io::Result<ControllerRequestHandoff> {
    use std::io::ErrorKind;

    match stdin
        .write_all(request)
        .and_then(|()| stdin.write_all(b"\n"))
    {
        Ok(()) => Ok(ControllerRequestHandoff::Written),
        Err(error) if error.kind() == ErrorKind::BrokenPipe => {
            Ok(ControllerRequestHandoff::ChildClosed)
        }
        Err(error) => Err(error),
    }
}

/// Cancellable owner of the controller's child-stdout event reader. The
/// reader is observation-only: it never owns control or reaping, and the
/// controller joins it only after the child is reaped, when the pipe is at
/// EOF and the drain cannot hang on the child's own descriptors. It is also
/// the single owner of the role's stdout relay: the child's stream is
/// re-emitted on the controller's own stdout so the role's public event
/// stream (and `kubectl logs`) keeps carrying the run's protocol frames.
struct ControllerEventReader {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ControllerEventReader {
    /// Joins the reader after a clean reap. The child's stdout is at EOF, so
    /// the drain ends on its own and every frame the child wrote — the
    /// terminal included — is consumed and relayed. Cancellation is NOT
    /// requested first: the stop flag makes the reader abandon unread bytes,
    /// which on this path is exactly the public stream the role must publish.
    /// A reader that has not been scheduled yet still gets its chance, because
    /// nothing sets the flag while it drains.
    ///
    /// The **read** is bounded by [`CONTROLLER_EVENT_DRAIN_GRACE`]: a
    /// descendant that inherited the pipe can hold it open past the child's
    /// exit, and that is the one case where abandoning the tail beats hanging
    /// the role. That bound only works because the pipe is interruptible — the
    /// reader checks the flag before each read, so a nonblocking pipe (unix) or
    /// the polling wrapper (windows) lets the flag wake it; a blocking read
    /// could not be stopped and the join below would never return.
    ///
    /// The grace does **not** cover the relay's own `write_all` to the role's
    /// stdout: a full downstream descriptor blocks that call and no flag can
    /// interrupt it, so the join below can still wait on a stalled consumer.
    /// That is the pre-existing backpressure limitation the relay inherits
    /// from the child writing to the same descriptor directly —
    /// bounded in memory, not in latency.
    fn drain_and_join(&mut self) {
        let Some(thread) = self.thread.take() else {
            return;
        };
        if !join_after_drain(thread, &self.stop, CONTROLLER_EVENT_DRAIN_GRACE) {
            tracing::warn!("controller event reader panicked");
        }
    }

    /// Cancels and joins: the child was killed on a failure path, so its pipe
    /// may never reach EOF and the reader must not wait for one.
    fn stop_and_join(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::warn!("controller event reader panicked");
        }
    }
}

/// How long a clean reap's drain may run before the reader is cancelled. The
/// child's own stdout is at EOF once it is reaped, so the drain ends at once
/// unless a descendant inherited the pipe and keeps it open.
const CONTROLLER_EVENT_DRAIN_GRACE: std::time::Duration = std::time::Duration::from_secs(10);

/// Joins a drain that is expected to end on its own, requesting cancellation
/// only once `grace` elapses without it finishing — so a clean exit relays
/// everything the child wrote before the stop flag is honoured. Returns
/// whether the reader exited without panicking.
fn join_after_drain(
    thread: std::thread::JoinHandle<()>,
    stop: &std::sync::atomic::AtomicBool,
    grace: std::time::Duration,
) -> bool {
    let deadline = std::time::Instant::now() + grace;
    while !thread.is_finished() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    if !thread.is_finished() {
        // A descendant inherited the pipe and keeps it open: the drain cannot
        // reach EOF, so the tail is abandoned rather than hanging the role.
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    thread.join().is_ok()
}

impl Drop for ControllerEventReader {
    /// The fallback for a reader dropped without an explicit join (an early
    /// return before the reap): the child may still be running, so its pipe
    /// may never reach EOF and the reader is cancelled.
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn spawn_controller_event_reader(
    stdout: std::process::ChildStdout,
    expected_benchmark_id: String,
    projection: std::sync::Arc<crate::live::web::LiveProjection>,
    progress: ControllerProgress,
    secret_values: aiperf_core::model::exchange::redact::SecretValues,
) -> anyhow::Result<ControllerEventReader> {
    // Make the child's event pipe interruptible before the reader owns it. The
    // reader's stop check precedes its read, so a blocking read on a pipe a
    // descendant keeps open could never be stopped: the drain's grace would set
    // the flag and then join forever. Nonblocking (unix) and the polling
    // wrapper (windows) are the same pair `aiperf profile` uses for its own
    // child pipes.
    #[cfg(unix)]
    if let Err(error) = crate::profile::set_native_pipe_nonblocking(&stdout) {
        return Err(error.context("configure the controller's event pipe for cancellation"));
    }
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_for_thread = std::sync::Arc::clone(&stop);
    let thread = std::thread::Builder::new()
        .name("aiperf-controller-events".to_owned())
        .spawn(move || {
            #[cfg(windows)]
            let stdout = crate::profile::CancellableNativePipe {
                pipe: stdout,
                stop: &stop_for_thread,
            };
            // The role's stdout is the run's public protocol-v2 event stream.
            // The global handle (not a held lock) is passed so the relay takes
            // the stdout lock per frame and can never deadlock against another
            // writer on this process.
            let mut relay = std::io::stdout();
            observe_execution_events(
                stdout,
                &expected_benchmark_id,
                &stop_for_thread,
                projection.as_ref(),
                Some(&mut relay),
                Some(&progress),
                &secret_values,
            );
        })
        .map_err(|error| anyhow::anyhow!("start the controller event reader: {error}"))?;
    Ok(ControllerEventReader {
        stop,
        thread: Some(thread),
    })
}

/// Redact event content without changing closed protocol vocabulary or scalar
/// types. Dynamic metric names and open diagnostic content are scrubbed;
/// typed metric entries and closed enum values retain their original shape.
fn redact_event_json_impl(
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
    value: &mut serde_json::Value,
    console_prepared: bool,
) {
    fn is_closed_scalar(key: &str, event_kind: &str) -> bool {
        // Strict decoding proves these fields are primitives or enums, not
        // arbitrary strings. Terminal artifact `kind`, diagnostic `code`,
        // hashes, and adaptive labels remain open strings even in valid DTOs.
        matches!(
            key,
            "event"
                | "outcome"
                | "stage"
                | "success"
                | "protocol_version"
                | "sequence"
                | "type"
                | "status"
                | "state"
                | "completion_reason"
                | "phase_kind"
                | "point"
                | "op"
                | "controller_phase"
                | "verdict"
                | "command"
                | "basis"
                | "scope"
        ) || (key == "kind"
            && matches!(
                event_kind,
                "metrics_snapshot" | "live_metrics" | "memory_inventory"
            ))
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Location {
        Frame,
        Summary,
        RunMetadata,
        MetricNames,
        Closed,
        Open,
    }

    fn walk(
        secrets: &aiperf_core::model::exchange::redact::SecretValues,
        value: &mut serde_json::Value,
        event_kind: &str,
        console_prepared: bool,
        open_keys: bool,
        open_values: bool,
        location: Location,
    ) {
        match value {
            serde_json::Value::Object(map) => {
                let run_metadata = location == Location::RunMetadata;
                let original = std::mem::take(map);
                for (key, mut child) in original {
                    let scalar = !matches!(
                        child,
                        serde_json::Value::Object(_) | serde_json::Value::Array(_)
                    );
                    if !open_keys
                        && (is_closed_scalar(&key, event_kind)
                            || (event_kind == "control_result" && key == "reason"))
                        && scalar
                    {
                        map.insert(key, child);
                        continue;
                    }
                    if !open_keys
                        && matches!(key.as_str(), "classes_present" | "classes_absent")
                        && child.is_array()
                    {
                        map.insert(key, child);
                        continue;
                    }
                    if run_metadata
                        && key == "run_origin_utc_ns"
                        && child
                            .as_str()
                            .is_some_and(|text| text.parse::<i64>().is_ok())
                    {
                        map.insert(key, child);
                        continue;
                    }
                    if console_prepared
                        && event_kind == "console_summary"
                        && location == Location::Frame
                        && key == "document"
                    {
                        // Console documents arrive here only after the bounded
                        // multipart relay has established their no-match or
                        // explicit-withheld form. Other frame fields still
                        // receive ordinary string redaction below.
                        map.insert(key, child);
                        continue;
                    }
                    // Authority follows the DTO path, never an arbitrary
                    // metric name or a key nested in open provenance content.
                    let child_location = match (event_kind, location, key.as_str()) {
                        ("run_terminal", Location::Frame, "summary_observation") => {
                            Location::Summary
                        }
                        ("run_terminal", Location::Frame, "run_metadata") => Location::RunMetadata,
                        ("run_terminal", Location::Summary, "dataset_provenance") => Location::Open,
                        ("run_terminal", Location::Summary, "metrics")
                        | ("metrics_snapshot", Location::Frame, "metrics") => Location::MetricNames,
                        (_, Location::Open | Location::RunMetadata, _) => Location::Open,
                        _ => Location::Closed,
                    };
                    // Only the outer metric-name map is dynamic; its typed
                    // payload and SummaryStat keys retain their scalar types.
                    if child_location == Location::MetricNames && child.is_object() {
                        walk(
                            secrets,
                            &mut child,
                            event_kind,
                            console_prepared,
                            false,
                            false,
                            child_location,
                        );
                        secrets.redact_json_keys(&mut child);
                        map.insert(key, child);
                        continue;
                    }
                    let open_content =
                        matches!(child_location, Location::RunMetadata | Location::Open);
                    walk(
                        secrets,
                        &mut child,
                        event_kind,
                        console_prepared,
                        open_keys || open_content,
                        open_values || open_content,
                        child_location,
                    );
                    map.insert(key, child);
                }
                if open_keys {
                    secrets.redact_json_keys_except(
                        value,
                        run_metadata.then_some("run_origin_utc_ns"),
                    );
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    walk(
                        secrets,
                        item,
                        event_kind,
                        console_prepared,
                        open_keys,
                        open_values,
                        location,
                    );
                }
            }
            serde_json::Value::String(text) => *text = secrets.redact_text(text),
            serde_json::Value::Number(_) | serde_json::Value::Bool(_) | serde_json::Value::Null => {
                if open_values {
                    let spelling = value.to_string();
                    let redacted = secrets.redact_text(&spelling);
                    if redacted != spelling {
                        *value = serde_json::Value::String(redacted);
                    }
                }
            }
        }
    }

    let event_kind = value
        .get("event")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    // The tag alone grants no closed-shape authority: an unexpected `status`
    // or `code` field can contain credentials even on a known event. Decode
    // the matching strict payload before preserving any protocol vocabulary.
    fn decodes<T: serde::de::DeserializeOwned>(value: &serde_json::Value) -> bool {
        T::deserialize(value).is_ok()
    }
    // Serde's internally tagged unit variants can ignore extra members even
    // with deny_unknown_fields. These nested closed arms have no optional or
    // omitted fields, so exact typed round-trip equality proves their shape.
    fn closed_arm<T: serde::de::DeserializeOwned + serde::Serialize>(
        value: Option<&serde_json::Value>,
    ) -> bool {
        value.is_some_and(|value| {
            T::deserialize(value)
                .ok()
                .and_then(|arm| serde_json::to_value(arm).ok())
                .as_ref()
                == Some(value)
        })
    }
    use aiperf_core::protocol::runner_v2::event::{
        AdaptiveWindowV2, ConsoleSummaryV2, ControlResultV2, GpuTelemetryV2, LiveMetricsV2,
        MemoryInventoryV2, MetricsSnapshotV2, PhaseProgressV2, PhaseStateV2, RunStartedV2,
        SnapshotScopeV2, WorkerStatusV2,
    };
    let known_event = match event_kind.as_str() {
        "run_started" => decodes::<RunStartedV2>(value),
        "phase_state" => decodes::<PhaseStateV2>(value),
        "phase_progress" => decodes::<PhaseProgressV2>(value),
        "metrics_snapshot" => {
            decodes::<MetricsSnapshotV2>(value) && closed_arm::<SnapshotScopeV2>(value.get("scope"))
        }
        "live_metrics" => {
            decodes::<LiveMetricsV2>(value) && closed_arm::<SnapshotScopeV2>(value.get("scope"))
        }
        "worker_status" => decodes::<WorkerStatusV2>(value),
        "gpu_telemetry" => decodes::<GpuTelemetryV2>(value),
        "adaptive_window" => decodes::<AdaptiveWindowV2>(value),
        "console_summary" => decodes::<ConsoleSummaryV2>(value),
        "control_result" => {
            decodes::<ControlResultV2>(value)
                && closed_arm::<aiperf_core::protocol::runner_v2::ControlCommandV2>(
                    value.get("command"),
                )
        }
        "memory_inventory" => decodes::<MemoryInventoryV2>(value),
        "run_terminal" => decodes::<aiperf_core::protocol::runner_v2::RunTerminalV2>(value),
        _ => false,
    };
    if event_kind == "console_summary" && !console_prepared {
        walk(
            secrets,
            value,
            &event_kind,
            false,
            true,
            true,
            Location::Open,
        );
    } else if known_event {
        walk(
            secrets,
            value,
            &event_kind,
            console_prepared,
            false,
            false,
            Location::Frame,
        );
    } else {
        // A new or malformed event has no closed-shape authority yet. Fail
        // closed over its complete content instead of guessing its open maps.
        walk(
            secrets,
            value,
            &event_kind,
            false,
            true,
            true,
            Location::Open,
        );
    }
}

fn redact_event_json(
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
    value: &mut serde_json::Value,
) {
    redact_event_json_impl(secrets, value, false);
}

fn scrub_event_value(
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
    mut value: serde_json::Value,
) -> String {
    redact_event_json(secrets, &mut value);
    aiperf_core::model::exchange::redact::redact_diagnostic(value.to_string())
}

fn scrub_prepared_console_value(
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
    mut value: serde_json::Value,
) -> String {
    redact_event_json_impl(secrets, &mut value, true);
    aiperf_core::model::exchange::redact::redact_diagnostic(value.to_string())
}

fn withheld_console_summary(
    first: &aiperf_core::protocol::runner_v2::ConsoleSummaryV2,
    last: &aiperf_core::protocol::runner_v2::ConsoleSummaryV2,
    credential_match: bool,
) -> Option<aiperf_core::protocol::runner_v2::ConsoleSummaryV2> {
    use aiperf_results::rich::document::{DocRenderable, Document, PrintCall};
    let mut document = Document::new();
    document.push(PrintCall::new(vec![DocRenderable::markup(
        if credential_match {
            "Console summary withheld because its content matched credential inventory"
        } else {
            "Console summary incomplete; the remaining display was withheld"
        },
    )]));
    let encoded = document.to_json().ok()?;
    aiperf_results::rich::document::Document::from_json(&encoded).ok()?;
    if credential_match {
        tracing::debug!("controller console summary withheld by credential redaction");
    } else {
        tracing::debug!("controller console summary incomplete; remaining display withheld");
    }
    Some(aiperf_core::protocol::runner_v2::ConsoleSummaryV2 {
        protocol_version: first.protocol_version,
        event: aiperf_core::protocol::runner_v2::RunEventKindV2::ConsoleSummary,
        sequence: first.sequence,
        benchmark_id: first.benchmark_id.clone(),
        part: 0,
        parts: 1,
        document: encoded,
        exports: last.exports.clone(),
        duration: last.duration.clone(),
    })
}

#[derive(Default)]
struct ConsoleRelayState {
    parts: Vec<aiperf_core::protocol::runner_v2::ConsoleSummaryV2>,
    bytes: usize,
    closed: bool,
}

impl ConsoleRelayState {
    fn abort(
        &mut self,
        offending: Option<aiperf_core::protocol::runner_v2::ConsoleSummaryV2>,
    ) -> Vec<aiperf_core::protocol::runner_v2::ConsoleSummaryV2> {
        if self.parts.is_empty() && offending.is_none() {
            return Vec::new();
        }
        let first = self.parts.first().or(offending.as_ref());
        let last = offending
            .as_ref()
            .filter(|part| part.part.checked_add(1) == Some(part.parts))
            .or_else(|| self.parts.last())
            .or(first);
        let withheld = match (first, last) {
            (Some(first), Some(last)) => withheld_console_summary(first, last, false),
            _ => None,
        };
        self.parts.clear();
        self.bytes = 0;
        self.closed = true;
        withheld.into_iter().collect()
    }

    fn accept(
        &mut self,
        part: aiperf_core::protocol::runner_v2::ConsoleSummaryV2,
        secrets: &aiperf_core::model::exchange::redact::SecretValues,
    ) -> Vec<aiperf_core::protocol::runner_v2::ConsoleSummaryV2> {
        if self.closed {
            return Vec::new();
        }
        let declared = part.parts as usize;
        let valid = (1..=aiperf_core::protocol::runner_v2::MAX_CONSOLE_SUMMARY_PARTS as usize)
            .contains(&declared)
            && (part.part as usize) < declared
            && part.part as usize == self.parts.len()
            && part.event == aiperf_core::protocol::runner_v2::RunEventKindV2::ConsoleSummary
            && part.protocol_version == aiperf_core::protocol::runner_v2::PROTOCOL_V2
            && (part.part as usize + 1 == declared
                || (part.exports.is_empty() && part.duration.is_none()))
            && self.parts.first().is_none_or(|first| {
                part.parts == first.parts && part.benchmark_id == first.benchmark_id
            })
            && self
                .parts
                .last()
                .is_none_or(|previous| part.sequence > previous.sequence)
            && self.bytes.saturating_add(part.document.len())
                <= aiperf_core::protocol::runner_v2::MAX_CONSOLE_SUMMARY_BYTES;
        if !valid {
            return self.abort(Some(part));
        }
        let final_part = part.part.checked_add(1) == Some(part.parts);
        self.bytes += part.document.len();
        self.parts.push(part);
        if !final_part {
            return Vec::new();
        }
        self.closed = true;
        self.bytes = 0;
        let parts = std::mem::take(&mut self.parts);
        redact_console_summary_parts(secrets, &parts)
    }
}

fn console_inventory_matched(
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
    assembled: &str,
) -> Result<bool, aiperf_core::fsio::raw_json::RawJsonError> {
    struct Scanner<'a> {
        text: &'a str,
        secrets: &'a aiperf_core::model::exchange::redact::SecretValues,
        matched: bool,
    }
    impl Scanner<'_> {
        fn token(
            &self,
            span: aiperf_core::fsio::raw_json::Span,
        ) -> Result<&str, aiperf_core::fsio::raw_json::RawJsonError> {
            self.text
                .get(span.0..span.1)
                .ok_or(aiperf_core::fsio::raw_json::RawJsonError::InvalidData)
        }
    }
    impl aiperf_core::fsio::raw_json::Visitor for Scanner<'_> {
        fn value(
            &mut self,
            _path: &[String],
            span: aiperf_core::fsio::raw_json::Span,
            string: Option<&str>,
        ) -> Result<(), aiperf_core::fsio::raw_json::RawJsonError> {
            let token = self.token(span)?;
            if self.secrets.contains_text(token)
                || string.is_some_and(|decoded| self.secrets.contains_text(decoded))
            {
                self.matched = true;
            }
            Ok(())
        }

        fn object_keys(
            &mut self,
            _span: aiperf_core::fsio::raw_json::Span,
            keys: &[aiperf_core::fsio::raw_json::KeyToken],
        ) -> Result<(), aiperf_core::fsio::raw_json::RawJsonError> {
            for key in keys {
                let token = self.token(key.span)?;
                if self.secrets.contains_text(token) || self.secrets.contains_text(&key.decoded) {
                    self.matched = true;
                }
            }
            Ok(())
        }
    }
    let mut scanner = Scanner {
        text: assembled,
        secrets,
        matched: false,
    };
    aiperf_core::fsio::raw_json::visit(
        assembled,
        aiperf_core::fsio::raw_json::RawJsonLimits {
            max_bytes: aiperf_core::protocol::runner_v2::MAX_CONSOLE_SUMMARY_BYTES,
            max_depth: 96,
        },
        aiperf_core::fsio::raw_json::DuplicatePolicy::Refuse,
        &mut scanner,
    )?;
    Ok(scanner.matched)
}

fn redact_console_summary_parts(
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
    parts: &[aiperf_core::protocol::runner_v2::ConsoleSummaryV2],
) -> Vec<aiperf_core::protocol::runner_v2::ConsoleSummaryV2> {
    let Some(first) = parts.first() else {
        return Vec::new();
    };
    let Some(last) = parts.last() else {
        return Vec::new();
    };
    let valid = parts.len() <= aiperf_core::protocol::runner_v2::MAX_CONSOLE_SUMMARY_PARTS as usize
        && first.protocol_version == aiperf_core::protocol::runner_v2::PROTOCOL_V2
        && parts.iter().enumerate().all(|(index, part)| {
            part.part as usize == index
                && part.parts as usize == parts.len()
                && part.protocol_version == first.protocol_version
                && part.benchmark_id == first.benchmark_id
                && (index == 0 || part.sequence > parts[index - 1].sequence)
        });
    if !valid {
        return withheld_console_summary(first, last, false)
            .into_iter()
            .collect();
    }
    let assembled = parts
        .iter()
        .map(|part| part.document.as_str())
        .collect::<String>();
    if assembled.len() > aiperf_core::protocol::runner_v2::MAX_CONSOLE_SUMMARY_BYTES {
        return withheld_console_summary(first, last, false)
            .into_iter()
            .collect();
    }
    let Ok(inventory_matched) = console_inventory_matched(secrets, &assembled) else {
        return withheld_console_summary(first, last, false)
            .into_iter()
            .collect();
    };
    if aiperf_results::rich::document::Document::from_json(&assembled).is_err() {
        return withheld_console_summary(first, last, false)
            .into_iter()
            .collect();
    }
    let diagnostic_changed =
        aiperf_core::model::exchange::redact::redact_diagnostic(&assembled) != assembled;
    if diagnostic_changed || inventory_matched {
        withheld_console_summary(first, last, true)
            .into_iter()
            .collect()
    } else {
        parts.to_vec()
    }
}

/// Drains the execution child's protocol-v2 event stream with the profile
/// parent's bounded-frame, strict-admission discipline
/// ([`crate::native_event_stream`]), folding admitted events into the
/// read-only observation projection.
///
/// Observation is a side channel: an admission failure marks the projection
/// lossy and stops admission, but the pipe is always drained to EOF or the
/// stop flag so the child never stalls on a full pipe and reaping or the
/// control writer are never delayed. Frames after the received terminal and
/// presentation-only kinds (memory inventory, adaptive window, console
/// summary, control results) carry no observation facts and are skipped.
///
/// `relay` preserves the role's stdout contract: the controller's stdout
/// session is the run's public protocol-v2 event stream (the child's stream),
/// so non-console frames are emitted with
/// secret-aware redaction — one JSONL frame per line — and console parts are
/// buffered for a bounded document decision before the pod's log
/// consumers. The relay is best-effort and never fails the run: a closed or
/// unwritable stdout disables it after one debug record, and observation
/// continues.
///
/// `progress`, when present, receives an admitted failed `run_terminal` as
/// soon as it is decoded — its stage and first diagnostic, preferring the
/// precise cause over a leading `distributed_run_failed` envelope, bounded and
/// redacted — so the failure is published and retained before the executor
/// exits or the drain finishes.
fn observe_execution_events(
    mut stdout: impl std::io::Read,
    expected_benchmark_id: &str,
    stop: &std::sync::atomic::AtomicBool,
    observer: &dyn crate::live::observation::LiveObservation,
    mut relay: Option<&mut dyn std::io::Write>,
    progress: Option<&ControllerProgress>,
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
) {
    use aiperf_core::protocol::runner_v2::event::{
        GpuTelemetryV2, LiveMetricsV2, MetricsSnapshotV2, PhaseProgressV2, PhaseStateV2,
        RunEventKindV2, WorkerStatusV2,
    };
    use aiperf_core::protocol::runner_v2::framing::MAX_EVENT_FRAME_BYTES;
    use aiperf_core::protocol::runner_v2::{PROTOCOL_V2, RunOutcomeV2};

    use crate::live::observation::{ObservationLoss, ObservedTerminal, RunStartedObservation};
    use crate::native_event_stream::{
        NativeEventEnvelope, NativeEventFrameBuffer, decode_native_event,
        drain_native_event_stream, read_native_event_frame,
    };

    /// Decodes one admitted frame strictly once and hands the typed payload
    /// to the observer; a refusal is observation loss, never a run failure.
    macro_rules! admit_observation {
        ($frame:expr, $kind:literal, $type:ty, $method:ident) => {{
            match decode_native_event::<$type>($frame, $kind) {
                Ok(event) => observer.$method(&event),
                Err(error) => {
                    tracing::debug!(%error, "controller observation rejected an event");
                    observer.on_observation_loss(ObservationLoss::DecodeRejected { kind: $kind });
                }
            }
        }};
    }

    let mut buffered = NativeEventFrameBuffer::default();
    let mut console_relay = ConsoleRelayState::default();
    let mut previous_sequence: Option<u64> = None;
    let mut admitting = true;
    loop {
        let frame = match read_native_event_frame(
            &mut stdout,
            &mut buffered,
            stop,
            MAX_EVENT_FRAME_BYTES,
        ) {
            Ok(Some(frame)) => frame,
            Ok(None) => break,
            Err(error) => {
                // A framing failure (oversize, invalid UTF-8, I/O) makes the
                // stream unrecoverable for admission; drain what remains so
                // the child never blocks on a full pipe.
                tracing::debug!(%error, "controller event observation stream rejected");
                if admitting {
                    observer.on_observation_loss(ObservationLoss::DecodeRejected { kind: "frame" });
                }
                drain_native_event_stream(&mut stdout, stop);
                break;
            }
        };
        // Preserve the role's stdout contract: non-console frames are emitted
        // with secret-aware redaction as one JSONL line, while console parts
        // are buffered until their bounded document decision is available. Best-effort — a closed stdout disables the relay rather
        // than failing the run. One `write_all` per frame keeps the line whole;
        // the stdout lock is taken per call, so the reader never holds it
        // across the drain. This write is the one place the drain is *not*
        // interruptible: a full downstream descriptor blocks it and no flag
        // can break in, so the join can still wait on a stalled consumer.
        if let Some(out) = relay.as_mut() {
            let mut scrubbed_frames = Vec::new();
            let console_part = if aiperf_core::model::exchange::redact::json_has_duplicate_keys(
                String::from_utf8_lossy(&frame).as_ref(),
            ) {
                None
            } else {
                serde_json::from_slice::<aiperf_core::protocol::runner_v2::ConsoleSummaryV2>(&frame)
                    .ok()
            };
            if let Some(part) = console_part {
                for part in console_relay.accept(part, secrets) {
                    if let Ok(value) = serde_json::to_value(part) {
                        scrubbed_frames.push(scrub_prepared_console_value(secrets, value));
                    }
                }
            } else {
                for part in console_relay.abort(None) {
                    if let Ok(value) = serde_json::to_value(part) {
                        scrubbed_frames.push(scrub_prepared_console_value(secrets, value));
                    }
                }
                if let Ok(value) = serde_json::from_slice(&frame)
                    && !aiperf_core::model::exchange::redact::json_has_duplicate_keys(
                        String::from_utf8_lossy(&frame).as_ref(),
                    )
                {
                    scrubbed_frames.push(scrub_event_value(secrets, value));
                } else {
                    // Raw matching cannot prove absence of credentials: JSON
                    // escapes can spell a secret without its literal bytes,
                    // and malformed/duplicate members cannot be normalized
                    // losslessly. Publish an explicit notice, never the bytes.
                    scrubbed_frames.push(
                        r#"{"relay_notice":"Controller event withheld because its JSON was malformed or contained duplicate fields"}"#.to_owned(),
                    );
                }
            }
            for scrubbed in scrubbed_frames {
                let mut line = Vec::with_capacity(scrubbed.len() + 1);
                line.extend_from_slice(scrubbed.as_bytes());
                line.push(b'\n');
                if let Err(error) = out.write_all(&line) {
                    tracing::debug!(
                        %error,
                        "controller stdout relay disabled: the stream is not writable"
                    );
                    relay = None;
                    break;
                }
            }
        }
        if !admitting {
            continue;
        }
        let envelope: NativeEventEnvelope<'_> = match serde_json::from_slice(&frame) {
            Ok(envelope) => envelope,
            Err(error) => {
                tracing::debug!(%error, "controller observation rejected an envelope");
                observer.on_observation_loss(ObservationLoss::DecodeRejected { kind: "envelope" });
                admitting = false;
                continue;
            }
        };
        let envelope_admitted = envelope.protocol_version == Some(u64::from(PROTOCOL_V2))
            && envelope.sequence.is_some_and(|sequence| {
                previous_sequence.is_none_or(|previous| sequence > previous)
            })
            && envelope
                .benchmark_id
                .as_deref()
                .is_none_or(|benchmark_id| benchmark_id == expected_benchmark_id);
        let (Some(sequence), true) = (envelope.sequence, envelope_admitted) else {
            // A producer that violates the envelope contract (protocol
            // version, sequence monotonicity, benchmark identity) is not
            // trustworthy; admission fails closed and the rest of the stream
            // is drained only to keep the child unblocked.
            tracing::debug!("controller observation rejected an event envelope");
            observer.on_observation_loss(ObservationLoss::DecodeRejected { kind: "envelope" });
            admitting = false;
            continue;
        };
        previous_sequence = Some(sequence);
        let kind = envelope.event.as_deref().and_then(RunEventKindV2::parse);
        let Some(kind) = kind else {
            tracing::debug!("controller observation rejected an unknown event kind");
            observer.on_observation_loss(ObservationLoss::DecodeRejected { kind: "envelope" });
            admitting = false;
            continue;
        };
        match kind {
            RunEventKindV2::RunStarted => match RunStartedObservation::decode(&frame) {
                Ok(started) => observer.on_run_started(&started),
                Err(error) => {
                    tracing::debug!(%error, "controller observation rejected run_started");
                    observer.on_observation_loss(ObservationLoss::DecodeRejected {
                        kind: "run_started",
                    });
                }
            },
            RunEventKindV2::PhaseState => {
                admit_observation!(&frame, "phase_state", PhaseStateV2, on_phase_state);
            }
            RunEventKindV2::PhaseProgress => {
                admit_observation!(&frame, "phase_progress", PhaseProgressV2, on_phase_progress);
            }
            RunEventKindV2::MetricsSnapshot => {
                admit_observation!(
                    &frame,
                    "metrics_snapshot",
                    MetricsSnapshotV2,
                    on_metrics_snapshot
                );
            }
            RunEventKindV2::LiveMetrics => {
                admit_observation!(&frame, "live_metrics", LiveMetricsV2, on_live_metrics);
            }
            RunEventKindV2::WorkerStatus => {
                admit_observation!(&frame, "worker_status", WorkerStatusV2, on_worker_status);
            }
            RunEventKindV2::GpuTelemetry => {
                admit_observation!(&frame, "gpu_telemetry", GpuTelemetryV2, on_gpu_telemetry);
            }
            RunEventKindV2::RunTerminal => {
                // The terminal is decoded strictly as the protocol's own
                // `RunTerminalV2`, and its outcome/success agreement is
                // validated exactly as the profile parent validates it; a
                // contradictory or malformed terminal is observation loss,
                // never a folded outcome.
                let terminal =
                    decode_native_event::<aiperf_core::protocol::runner_v2::RunTerminalV2>(
                        &frame,
                        "run_terminal",
                    )
                    .ok()
                    .filter(|event| {
                        event.event == RunEventKindV2::RunTerminal && event.sequence == sequence
                    })
                    .and_then(|event| {
                        let outcome = match (event.outcome, event.success) {
                            (RunOutcomeV2::Succeeded, true) => RunOutcomeV2::Succeeded,
                            (RunOutcomeV2::Failed, false) => RunOutcomeV2::Failed,
                            (RunOutcomeV2::Cancelled, false) => RunOutcomeV2::Cancelled,
                            _ => return None,
                        };
                        let processing_diagnostics = event
                            .errors
                            .iter()
                            .map(|diagnostic| {
                                let mut diagnostic = diagnostic.clone();
                                diagnostic.message =
                                    aiperf_core::model::exchange::redact::redact_diagnostic(
                                        secrets.redact_text(&diagnostic.message),
                                    );
                                diagnostic.path = diagnostic.path.map(|path| {
                                    aiperf_core::model::exchange::redact::redact_diagnostic(
                                        secrets.redact_text(&path),
                                    )
                                });
                                diagnostic
                            })
                            .collect::<Vec<_>>();
                        Some((
                        ObservedTerminal {
                            outcome,
                            success: event.success,
                            sequence,
                            run_origin_utc_ns: event
                                .run_metadata
                                .get(aiperf_core::protocol::runner_v2::RUN_ORIGIN_UTC_NS_METADATA)
                                .and_then(|origin| origin.parse::<i64>().ok()),
                            incomplete_reason: event
                                .run_metadata
                                .get(aiperf_core::protocol::runner_v2::INCOMPLETE_REASON_METADATA)
                                .map(|reason| {
                                    aiperf_core::model::exchange::redact::redact_diagnostic(
                                        secrets.redact_text(reason),
                                    )
                                }),
                            no_profile_results: event.run_metadata.contains_key(
                                aiperf_core::protocol::runner_v2::NO_PROFILE_RESULTS_METADATA,
                            ),
                            processing_diagnostics: processing_diagnostics.clone(),
                            fatal_errors: processing_diagnostics,
                            runtime_submission_invalid_reasons: event
                                .summary_observation
                                .as_ref()
                                .and_then(|summary| summary.submission.as_ref())
                                .map(|submission| submission.runtime_invalid_reasons.clone())
                                .unwrap_or_default(),
                        },
                        event,
                    ))
                    });
                match terminal {
                    Some((observed, event)) => {
                        // A received failed terminal is the run's verdict:
                        // retain it now, ahead of the executor's exit.
                        if observed.outcome == RunOutcomeV2::Failed
                            && let Some(progress) = progress
                        {
                            let mut progress_event = event;
                            progress_event.errors = observed.fatal_errors.clone();
                            if let Err(error) = progress.publish_terminal_failure(
                                TerminalFailure::from_terminal(&progress_event),
                            ) {
                                // Reconciliation re-reads the lifecycle and
                                // fails the run with this same error.
                                tracing::error!(%error, "controller could not retain the failed terminal");
                            }
                        }
                        if let Some(progress) = progress
                            && let Err(error) = progress.publish_terminal_metadata(&observed)
                        {
                            tracing::error!(%error, "controller could not retain terminal metadata");
                        }
                        observer.on_terminal(observed);
                    }
                    None => {
                        tracing::debug!("controller observation rejected run_terminal");
                        observer.on_observation_loss(ObservationLoss::DecodeRejected {
                            kind: "run_terminal",
                        });
                    }
                }
                // The terminal closes the observation stream; anything after
                // it is drained without admission.
                admitting = false;
            }
            RunEventKindV2::MemoryInventory
            | RunEventKindV2::AdaptiveWindow
            | RunEventKindV2::ConsoleSummary
            | RunEventKindV2::ControlResult => {}
        }
    }
    if let Some(out) = relay.as_mut() {
        for part in console_relay.abort(None) {
            if let Ok(value) = serde_json::to_value(part) {
                let scrubbed = scrub_prepared_console_value(secrets, value);
                let mut line = Vec::with_capacity(scrubbed.len() + 1);
                line.extend_from_slice(scrubbed.as_bytes());
                line.push(b'\n');
                if let Err(error) = out.write_all(&line) {
                    tracing::debug!(
                        %error,
                        "controller stdout relay disabled: the stream is not writable"
                    );
                    break;
                }
            }
        }
    }
}

struct DecodedControllerRun {
    run: aiperf_core::config::model::BenchmarkRun,
    slots: aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    #[cfg(any(unix, feature = "distributed"))]
    independently_injected_slots:
        aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
}

#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
fn dataset_restoration_error(bytes: &[u8], error: anyhow::Error) -> anyhow::Error {
    if let Ok(references) =
        aiperf_workloads::dataset::remote::inspection::remote_dataset_references_from_run_config(
            bytes,
        )
        && let Some(reference) = references.first()
    {
        aiperf_workloads::dataset::remote::startup::write_termination_message(
            reference.raw(),
            &error,
        );
    }
    error
}

#[cfg(all(feature = "distributed", not(feature = "remote-datasets")))]
fn dataset_restoration_error(_bytes: &[u8], error: anyhow::Error) -> anyhow::Error {
    error
}

#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
fn dataset_capture_error(bytes: &[u8], error: anyhow::Error) -> anyhow::Error {
    if aiperf_engine::distributed::endpoint_credentials::is_dataset_credential_error(&error) {
        dataset_restoration_error(bytes, error)
    } else {
        error
    }
}

#[cfg(all(feature = "distributed", not(feature = "remote-datasets")))]
fn dataset_capture_error(_bytes: &[u8], error: anyhow::Error) -> anyhow::Error {
    error
}

fn decode_controller_run(bytes: &[u8]) -> anyhow::Result<DecodedControllerRun> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| anyhow::anyhow!("invalid controller input encoding"))?;
    anyhow::ensure!(
        bytes.len() <= 8 * 1024 * 1024,
        "controller input exceeds its byte bound"
    );
    // Parse before the duplicate-key scan. `json_has_duplicate_keys` returns
    // `true` for malformed input too (it fails closed for persistence
    // callers), so scanning first reported "duplicate controller input field"
    // for a file that never parsed — a cause that did not occur. The scan
    // still runs before any decode that could act on a duplicate key's
    // last-wins value.
    let shape: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|_| anyhow::anyhow!("invalid controller input framing"))?;
    anyhow::ensure!(
        !aiperf_core::model::exchange::redact::json_has_duplicate_keys(text),
        "duplicate controller input field"
    );
    // The wire carrier is the mounted bare `BenchmarkRun` or a controller
    // projection. A protocol-v2 request wrapper is neither; naming it tells a
    // mixed-version deployment what it was handed instead of failing on an
    // unrelated missing field of the bare-run decode.
    anyhow::ensure!(
        !(shape.get("protocol_version").is_some() && shape.get("run").is_some()),
        "controller input is a protocol-v2 RunRequestV2 wrapper, not the mounted BenchmarkRun or controller projection; \
         deploy the operator and controller from the same aiperf version"
    );
    let is_projection = shape.get("kind").is_some()
        || shape.get("version").is_some()
        || shape.get("projection").is_some();
    #[cfg(feature = "distributed")]
    {
        use aiperf_engine::distributed::endpoint_credentials;
        if is_projection {
            let projection = aiperf_core::protocol::controller::decode_controller_projection(bytes)
                .map_err(|error| {
                    anyhow::anyhow!(
                        "{error}; the controller projection was rendered by an incompatible aiperf version: \
                         deploy the operator and controller from the same aiperf version"
                    )
                })?;
            let material = aiperf_engine::distributed::run_bootstrap::from_environment(true)?;
            let local = endpoint_credentials::capture_projection_credentials(
                &projection,
                material.execution_slots(),
            )
            .map_err(|error| dataset_capture_error(bytes, error))?;
            projection
                .validate_dataset_restoration(&local.slots)
                .map_err(|error| dataset_restoration_error(bytes, error.into()))?;
            return Ok(DecodedControllerRun {
                run: projection.restore(&local.slots)?,
                slots: local.slots,
                independently_injected_slots: local.independently_injected_slots,
            });
        }
        let mut run = decode_bare_controller_run(bytes)?;
        let restored_credentials =
            endpoint_credentials::restore_run_endpoint_credentials(&mut run)?;
        endpoint_credentials::restore_run_dataset_urls(&mut run)
            .map_err(|error| dataset_restoration_error(bytes, error))?;
        let (projection, literal) =
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform(
                &run,
            )?;
        let captured = endpoint_credentials::capture_projection_credentials(&projection, &literal)
            .map_err(|error| dataset_capture_error(bytes, error))?;
        let slots = captured.slots;
        projection
            .validate_dataset_restoration(&slots)
            .map_err(|error| dataset_restoration_error(bytes, error.into()))?;
        let run = projection.restore(&slots)?;
        aiperf_core::config::validate::refuse_unresolved_run_endpoint_credentials(&run.cfg)?;
        aiperf_core::config::validate::refuse_unresolved_run_dataset_credentials(&run.cfg)
            .map_err(|error| dataset_restoration_error(bytes, error))?;
        // Retain the base guard for already-known credentials; the newly
        // restored benign header is not part of this inventory scan.
        let (_, mut slots) =
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform_with_inventory(
                &run,
                &slots.secret_values(),
                &std::collections::BTreeSet::new(),
            )?;
        restored_credentials.merge_into(&mut slots)?;
        Ok(DecodedControllerRun {
            run,
            slots,
            #[cfg(any(unix, feature = "distributed"))]
            independently_injected_slots: captured.independently_injected_slots,
        })
    }
    #[cfg(not(feature = "distributed"))]
    {
        anyhow::ensure!(
            !is_projection,
            "controller projections require the distributed feature"
        );
        use aiperf_engine::distributed::endpoint_credentials;
        let mut run = decode_bare_controller_run(bytes)?;
        let restored_credentials =
            endpoint_credentials::restore_run_endpoint_credentials(&mut run)?;
        endpoint_credentials::restore_run_dataset_urls(&mut run)?;
        let (projection, literal) =
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform(
                &run,
            )?;
        let captured = endpoint_credentials::capture_projection_credentials(&projection, &literal)?;
        let slots = captured.slots;
        let run = projection.restore(&slots)?;
        aiperf_core::config::validate::refuse_unresolved_run_endpoint_credentials(&run.cfg)?;
        aiperf_core::config::validate::refuse_unresolved_run_dataset_credentials(&run.cfg)?;
        let (_, mut slots) =
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform_with_inventory(
                &run,
                &slots.secret_values(),
                &std::collections::BTreeSet::new(),
            )?;
        restored_credentials.merge_into(&mut slots)?;
        Ok(DecodedControllerRun {
            run,
            slots,
            #[cfg(any(unix, feature = "distributed"))]
            independently_injected_slots: captured.independently_injected_slots,
        })
    }
}

/// Decodes a bare (non-projection) controller `BenchmarkRun`, naming the
/// failing field on refusal.
///
/// The run carries endpoint credentials and other authored literals, and
/// `serde_json`'s own message embeds the offending value
/// (`invalid type: string "sk-...", expected ...`). The refusal therefore
/// reports only the value-free diagnostic: the field path (keys of open maps
/// such as headers redacted to `*`), the closed error kind, and the
/// line and column of the failure.
fn decode_bare_controller_run(
    bytes: &[u8],
) -> anyhow::Result<aiperf_core::config::model::BenchmarkRun> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let decoded: Result<aiperf_core::config::model::BenchmarkRun, _> =
        serde_path_to_error::deserialize(&mut deserializer);
    let run = match decoded {
        Ok(run) => run,
        Err(error) => {
            let (line, column) = (error.inner().line(), error.inner().column());
            let diagnostic =
                aiperf_core::model::exchange::diagnostics::diagnostic_from_path_error_with(
                    &error,
                    aiperf_core::config::decode_diagnostics::is_benchmark_run_open_map_field,
                    aiperf_core::config::decode_diagnostics::custom_field_diagnostic(
                        &error.inner().to_string(),
                    ),
                );
            let code = serde_json::to_value(diagnostic.code)
                .ok()
                .and_then(|code| code.as_str().map(str::to_owned))
                .unwrap_or_else(|| "invalid".to_owned());
            let path = if diagnostic.path.is_empty() {
                "<root>"
            } else {
                diagnostic.path.as_str()
            };
            let detail = diagnostic
                .message
                .as_deref()
                .map_or_else(String::new, |message| format!(" ({message})"));
            anyhow::bail!(
                "invalid controller BenchmarkRun: {code} at `{path}`{detail} \
                 (line {line}, column {column}); the mounted run does not match this aiperf build's \
                 BenchmarkRun contract: deploy the operator and controller from the same aiperf version"
            );
        }
    };
    deserializer
        .end()
        .map_err(|_| anyhow::anyhow!("invalid controller BenchmarkRun: trailing input"))?;
    Ok(run)
}

fn read_controller_run(path: &std::path::Path) -> anyhow::Result<Vec<u8>> {
    match read_regular_file_bounded(path) {
        Ok(bytes) => Ok(bytes),
        Err(direct_error) => read_projected_controller_run(path).ok_or(direct_error),
    }
}

fn read_projected_controller_run(path: &std::path::Path) -> Option<Vec<u8>> {
    let mount_root = std::env::var_os("AIPERF_K8S_JOBSET_CONFIG_MOUNT_PATH")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/etc/aiperf"));
    read_projected_controller_run_from(path, &mount_root)
}

fn read_projected_controller_run_from(
    path: &std::path::Path,
    mount_root: &std::path::Path,
) -> Option<Vec<u8>> {
    if !path.is_absolute() || !mount_root.is_absolute() || path.parent()? != mount_root {
        return None;
    }
    let mount_metadata = std::fs::symlink_metadata(mount_root).ok()?;
    let path_metadata = std::fs::symlink_metadata(path).ok()?;
    if mount_metadata.file_type().is_symlink() || !path_metadata.file_type().is_symlink() {
        return None;
    }
    let data_root = mount_root.join("..data").canonicalize().ok()?;
    let resolved = path.canonicalize().ok()?;
    if !data_root.is_dir() || !resolved.starts_with(&data_root) {
        return None;
    }
    read_regular_file_bounded(&resolved).ok()
}

fn benchmark_run_path(
    args: crate::canonical_options::commands::CanonicalControllerArgs,
) -> anyhow::Result<std::path::PathBuf> {
    let path = args
        .benchmark_run
        .ok_or_else(|| anyhow::anyhow!("`aiperf controller` requires `--benchmark-run <path>`"))?;
    anyhow::ensure!(
        !path.as_os_str().is_empty(),
        "`aiperf controller --benchmark-run` requires a path"
    );
    Ok(path)
}

fn read_regular_file_bounded(path: &std::path::Path) -> anyhow::Result<Vec<u8>> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
    const LIMIT: u64 = aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES as u64;
    read_no_follow_bounded(path, LIMIT).map_err(|error| match error {
        BoundedReadError::Open(error) if error.kind() == std::io::ErrorKind::InvalidData => {
            anyhow::anyhow!(
                "controller BenchmarkRun {} is not a regular file",
                path.display()
            )
        }
        BoundedReadError::Open(error) => anyhow::anyhow!(
            "unable to open controller BenchmarkRun {}: {error}",
            path.display()
        ),
        BoundedReadError::Metadata(error) => anyhow::anyhow!(
            "unable to inspect controller BenchmarkRun {}: {error}",
            path.display()
        ),
        BoundedReadError::TooLarge { .. } => anyhow::anyhow!(
            "controller BenchmarkRun {} exceeds {LIMIT} bytes",
            path.display()
        ),
        BoundedReadError::SizeChanged => anyhow::anyhow!(
            "controller BenchmarkRun {} changed size while being read",
            path.display()
        ),
        BoundedReadError::Read(error) => error.into(),
    })
}

/// Run one distributed worker group pod.
pub fn run_worker_group(args: &[String]) -> anyhow::Result<i32> {
    #[cfg(not(feature = "distributed"))]
    {
        let _ = args;
        anyhow::bail!("worker-group role requires the `distributed` feature")
    }
    #[cfg(feature = "distributed")]
    {
        // Help is recognized in any position, before validation or execution:
        // a trailing `--help` prints help instead of starting the role.
        if crate::common::clap_output::wants_help_anywhere(args) {
            aiperf_core::terminal::output::emit(
                "Run one distributed worker group role (internal)\n\nUsage: aiperf worker-group\n\nThis role is launched by the Kubernetes operator or `aiperf slurm run` and is configured through the AIPERF_WORKER_GROUP_* environment.\n\nOptions:\n  -h, --help  Print help\n",
            )?;
            return Ok(0);
        }
        // Worker pods start independently of the parent's validation (k8s), so
        // the role validates the re-resolution interval before executing.
        aiperf_core::transport_http_wire::transport::headers::validate_correlation_header_env()?;
        aiperf_core::transport_http_wire::transport::http_transport::validate_sigv4_reresolve_interval_env()
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        aiperf_core::transport_http_wire::config::defaults::validate_http_environment()?;
        // The oracle's settings model parses every documented timing variable at
        // `Environment` initialization regardless of consumption, so an invalid
        // timing override fails
        // here even when no ramp, series, or drain wait runs; values stay lazy.
        aiperf_workloads::timing::validate_timing_env()
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        crate::profile::progress::min_update_percent()?;
        validate_service_health_env()?;
        crate::execute_mode::dispatch(&[crate::execute_mode::WORKER_GROUP_FLAG.to_string()])
    }
}

/// Poison the lifecycle lock the way a panicking holder would, unwinding on
/// the calling thread.
#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::panic,
    reason = "test-util fault injection: the probe poisons the lock by panicking inside catch_unwind"
)]
fn poison_controller_lifecycle(progress: &ControllerProgress) {
    let current = std::sync::Arc::clone(&progress.current);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = current.lock();
        panic!("poison the controller lifecycle for a probe");
    }));
}

/// Integration probes for the controller's poisoned-lifecycle surfaces.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod poisoned_lifecycle_probe {
    /// The real controller API serving one in-process lifecycle the probe can
    /// publish to and then poison.
    pub struct ControllerApiProbe {
        progress: super::ControllerProgress,
        api: super::ControllerApi,
        shutdown: std::sync::mpsc::Receiver<()>,
    }

    impl ControllerApiProbe {
        /// Serve the controller API on an ephemeral loopback port.
        pub fn start(results_root: std::path::PathBuf) -> anyhow::Result<Self> {
            let (sender, shutdown) = std::sync::mpsc::channel();
            let progress = super::ControllerProgress::new();
            let api = super::start_controller_api(
                sender,
                progress.clone(),
                None,
                0,
                "127.0.0.1".to_owned(),
                std::sync::Arc::new(crate::live::web::LiveProjection::new(
                    crate::live::web::run_identity("bench"),
                    crate::live::web::prometheus::InfoLabels::new(),
                )),
                std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
                    results_root,
                    "profile_export_aiperf.json".to_owned(),
                )),
            )?;
            Ok(Self {
                progress,
                api,
                shutdown,
            })
        }

        /// The bound loopback port.
        pub fn port(&self) -> u16 {
            self.api.port
        }

        /// Publish a host lifecycle state.
        pub fn publish(&self, state: &str) -> anyhow::Result<()> {
            Ok(self.progress.publish(state)?)
        }

        /// Poison the lifecycle lock, as a panicking holder would.
        pub fn poison(&self) {
            super::poison_controller_lifecycle(&self.progress);
        }

        /// Whether an accepted `/api/shutdown` released the retention wait:
        /// the acknowledgement is latched and supervision got its wakeup.
        pub fn shutdown_released(&self) -> bool {
            self.progress
                .shutdown_acknowledged
                .load(std::sync::atomic::Ordering::Acquire)
                && self.shutdown.try_recv().is_ok()
        }
    }

    /// Run the production `running` publication for `child` over a poisoned
    /// lifecycle. Returns whether it refused with the lifecycle error.
    pub fn poisoned_running_publication(child: &mut std::process::Child) -> bool {
        let progress = super::ControllerProgress::new();
        super::poison_controller_lifecycle(&progress);
        let child_pid = crate::signals::ChildPid::default();
        child_pid.set(child.id());
        super::publish_running_or_reap(&progress, child, &child_pid)
            == Err(super::ControllerLifecyclePoisoned)
    }
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use super::ControllerProgress;
    #[cfg(feature = "distributed")]
    use super::{
        ControllerApiAction, benchmark_run_path, controller_api_action, controller_lifecycle_frame,
        read_projected_controller_run_from, terminal_controller_state,
    };
    use aiperf_core::protocol::runner_v2::RunOutcomeV2;
    #[cfg(feature = "distributed")]
    use std::os::unix::fs::symlink;

    /// A controller input that is not JSON at all must report the framing
    /// failure, not a duplicate key.
    ///
    /// `json_has_duplicate_keys` deliberately returns `true` for malformed
    /// input so persistence callers fail closed, so checking it before the
    /// parse reported "duplicate controller input field" for a file that never
    /// parsed — sending an operator to look for a repeated field that does not
    /// exist while the real cause (truncation, wrong file, wrong format) stayed
    /// hidden. A parseable document that really repeats a key keeps the
    /// duplicate diagnostic.
    #[test]
    #[cfg(feature = "distributed")]
    fn malformed_controller_input_names_the_framing_failure() {
        for malformed in [b"not json".as_slice(), b"{\"benchmark_id\":".as_slice()] {
            let error = super::decode_controller_run(malformed)
                .err()
                .expect("malformed controller input is refused");
            let message = error.to_string();
            assert!(
                message.contains("invalid controller input framing"),
                "a non-JSON controller input must name the framing failure: {message}"
            );
            assert!(
                !message.contains("duplicate"),
                "a non-JSON controller input must not claim a duplicate field: {message}"
            );
        }
        let duplicate = super::decode_controller_run(br#"{"a":1,"a":2}"#)
            .err()
            .expect("a repeated key is refused");
        assert!(
            duplicate
                .to_string()
                .contains("duplicate controller input field"),
            "a repeated key keeps the duplicate diagnostic: {duplicate}"
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn direct_retention_publishes_marker_without_following_symlinks() {
        let directory = tempfile::tempdir().unwrap();
        let mut retention = super::DirectResultsRetention::new(
            Some(0),
            Some(directory.path().to_owned()),
            Some("pod-uid"),
        )
        .unwrap()
        .unwrap();
        let (_sender, receiver) = std::sync::mpsc::channel();
        retention.wait(&receiver, &crate::signals::ChildPid::default());
        retention.finish().unwrap();
        let marker = directory.path().join(super::DIRECT_RESULTS_SHUTDOWN_MARKER);
        assert_eq!(std::fs::read(&marker).unwrap(), b"");
        std::fs::remove_file(&marker).unwrap();
        let target = directory.path().join("untouched");
        std::fs::write(&target, b"original").unwrap();
        symlink(&target, marker).unwrap();
        assert!(retention.finish().is_err());
        assert_eq!(std::fs::read(target).unwrap(), b"original");
        assert!(
            super::DirectResultsRetention::new(None, Some(directory.path().to_owned()), None)
                .is_err()
        );
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn direct_shutdown_requires_terminal_state_and_matching_pod_identity() {
        use std::io::{Read, Write};
        let (sender, receiver) = std::sync::mpsc::channel();
        let progress = super::ControllerProgress::new();
        let api = super::start_controller_api(
            sender,
            progress.clone(),
            Some("current-uid".to_owned()),
            0,
            "127.0.0.1".to_owned(),
            std::sync::Arc::new(crate::live::web::LiveProjection::new(
                crate::live::web::run_identity("bench"),
                crate::live::web::prometheus::InfoLabels::new(),
            )),
            std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
                "/results".into(),
                "profile_export_aiperf.json".to_owned(),
            )),
        )
        .unwrap();
        let request = |uid: &str| {
            let mut stream =
                std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, api.port)).unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            write!(stream, "POST /api/shutdown HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\nx-aiperf-controller-pod-uid: {uid}\r\n\r\n").unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            response
        };
        assert!(request("current-uid").starts_with("HTTP/1.1 409"));
        progress.publish("completed").unwrap();
        assert!(request("old-uid").starts_with("HTTP/1.1 409"));
        assert!(receiver.try_recv().is_err());
        // Python compatibility: the accepted shutdown is acknowledged with 200
        // (`aiperf kube` results clients and the oracle `results.py` client
        // treat only 200 as success).
        assert!(request("current-uid").starts_with("HTTP/1.1 200"));
        receiver.try_recv().unwrap();
    }

    /// The controller API's own thread must run with the shutdown mask blocked.
    ///
    /// `controller` is a public command, so `main` leaves SIGINT/SIGTERM
    /// unblocked and every thread the role spawns inherits that disposition
    /// until the role blocks it. A thread that keeps it takes the signal's
    /// default action, so a SIGTERM (pod eviction) kills the controller
    /// outright: no forward to the execution child, no reap, no `cancelled`
    /// publication. The mask is per-thread and `sigwait` only wins while every
    /// thread blocks, so this reads the API thread's own `SigBlk` rather than
    /// the spawning thread's.
    ///
    /// Linux-only by construction: the observation is the kernel's per-thread
    /// status and this test refuses to pass vacuously where it cannot read it.
    #[cfg(target_os = "linux")]
    #[test]
    fn controller_api_thread_runs_with_shutdown_signals_blocked() {
        // `comm` is 15 visible bytes, so the API thread appears truncated.
        const API_THREAD_NAME: &str = "aiperf-controll";

        fn live_threads() -> std::collections::HashSet<u32> {
            std::fs::read_dir("/proc/self/task")
                .expect("list this process's threads")
                .map(|entry| {
                    entry
                        .expect("read a thread entry")
                        .file_name()
                        .to_string_lossy()
                        .parse::<u32>()
                        .expect("a thread id")
                })
                .collect()
        }

        fn thread_name(tid: u32) -> String {
            std::fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
                .unwrap_or_default()
                .trim()
                .to_owned()
        }

        /// The thread's blocked-signal bitmask: bit `n` is signal `n + 1`.
        ///
        /// `None` when the thread exited between the listing and this read:
        /// a sibling test's API thread can be torn down at any moment, and its
        /// disappearance says nothing about the mask this test checks.
        fn blocked_mask(tid: u32) -> Option<u64> {
            let status = std::fs::read_to_string(format!("/proc/self/task/{tid}/status")).ok()?;
            let line = status.lines().find(|line| line.starts_with("SigBlk:"))?;
            Some(
                u64::from_str_radix(line["SigBlk:".len()..].trim(), 16)
                    .expect("SigBlk is hexadecimal"),
            )
        }

        // Other tests in this binary spawn threads too; only the API thread's
        // own status is asserted, and the name filters the scan to it.
        let before = live_threads();
        let root = tempfile::tempdir().expect("controller artifact root");
        let (sender, _receiver) = std::sync::mpsc::channel();
        let api = super::start_controller_api(
            sender,
            super::ControllerProgress::new(),
            None,
            0,
            "127.0.0.1".to_owned(),
            std::sync::Arc::new(crate::live::web::LiveProjection::new(
                crate::live::web::run_identity("bench"),
                crate::live::web::prometheus::InfoLabels::new(),
            )),
            std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
                root.path().to_owned(),
                "profile_export_aiperf.json".to_owned(),
            )),
        )
        .expect("start the controller API");
        // `start_controller_api` returns only after the thread reported a bound
        // listener, so the thread is alive and its mask is already installed.
        // Sibling tests may have started their own API thread concurrently, so
        // every newly named thread is checked rather than exactly one.
        let api_tids: Vec<u32> = live_threads()
            .difference(&before)
            .copied()
            .filter(|tid| thread_name(*tid).starts_with(API_THREAD_NAME))
            .collect();
        assert!(
            !api_tids.is_empty(),
            "the started controller API thread must be observable"
        );
        let mut inspected = 0usize;
        for tid in &api_tids {
            // A named thread that exited between the listing and this read is
            // a sibling test's, already gone; skip it rather than reading a
            // vanished kernel thread.
            let Some(mask) = blocked_mask(*tid) else {
                continue;
            };
            inspected += 1;
            for signal in [
                nix::sys::signal::Signal::SIGINT,
                nix::sys::signal::Signal::SIGTERM,
            ] {
                let bit = 1u64 << (signal as u32 - 1);
                assert!(
                    mask & bit != 0,
                    "{signal:?} must be blocked on the controller API thread {tid} \
                     (SigBlk {mask:#x})"
                );
            }
        }
        // This test's own API thread lives until `drop(api)` below, so at least
        // that one is always inspected: a skip-only run would prove nothing.
        assert!(
            inspected > 0,
            "at least this test's own controller API thread must be inspected"
        );
        drop(api);
    }

    /// Every reaped status and shutdown combination keeps the published state
    /// and process exit code on the same terminal outcome.
    #[test]
    fn controller_reap_outcome_keeps_state_and_exit_code_in_agreement() {
        let cases = [
            // Only an uninterrupted zero reap is successful.
            (Some(0), None, false, 0, "completed"),
            // Explicit shutdown is cancelled even if kill() lands on an
            // already-successful zombie and the reap therefore returns zero.
            (Some(0), None, true, 1, "cancelled"),
            // A latched signal wins over every reaped status, including zero.
            (Some(0), Some(130), false, 130, "cancelled"),
            (Some(0), Some(143), false, 143, "cancelled"),
            (Some(0), Some(143), true, 143, "cancelled"),
            (Some(3), Some(143), false, 143, "cancelled"),
            (Some(3), Some(143), true, 143, "cancelled"),
            (None, Some(143), false, 143, "cancelled"),
            (None, Some(143), true, 143, "cancelled"),
            // Explicit shutdown preserves a genuine non-zero child status but
            // still classifies it as cancellation rather than workload failure.
            (Some(3), None, true, 3, "cancelled"),
            (None, None, true, 1, "cancelled"),
            // Without either cancellation fact, ordinary child failures and
            // uncodeable signal death remain failures.
            (Some(3), None, false, 3, "failed"),
            (None, None, false, 1, "failed"),
        ];
        for (reaped, cancellation, shutdown, code, state) in cases {
            assert_eq!(
                super::ControllerReapOutcome::new(reaped, cancellation, shutdown),
                super::ControllerReapOutcome {
                    code,
                    state,
                    reaped_code: reaped,
                },
                "reaped={reaped:?}, cancellation={cancellation:?}, shutdown={shutdown}"
            );
        }
    }

    #[test]
    fn failure_on_drop_covers_early_errors_without_rewriting_terminal_states() {
        let progress = super::ControllerProgress::new();
        {
            let _guard = super::ControllerFailureOnDrop(progress.clone());
        }
        assert_eq!(
            progress.snapshot().unwrap(),
            super::controller_lifecycle_frame("failed")
        );

        for state in ["completed", "cancelled", "failed"] {
            let progress = super::ControllerProgress::new();
            progress.publish(state).unwrap();
            {
                let _guard = super::ControllerFailureOnDrop(progress.clone());
            }
            assert_eq!(
                progress.snapshot().unwrap(),
                super::controller_lifecycle_frame(state)
            );
        }
    }

    #[test]
    fn an_admitted_failed_terminal_cannot_exit_as_controller_success() {
        let progress = super::ControllerProgress::new();
        progress
            .publish_terminal_failure(super::TerminalFailure {
                stage: None,
                code: None,
                message: "execution failed".to_owned(),
            })
            .unwrap();
        for (host, code) in [
            (
                super::ControllerReapOutcome {
                    code: 0,
                    state: "completed",
                    reaped_code: Some(0),
                },
                1,
            ),
            (
                super::ControllerReapOutcome {
                    code: 3,
                    state: "failed",
                    reaped_code: Some(3),
                },
                3,
            ),
            (
                super::ControllerReapOutcome {
                    code: 130,
                    state: "cancelled",
                    reaped_code: Some(0),
                },
                130,
            ),
            (
                super::ControllerReapOutcome {
                    code: 143,
                    state: "cancelled",
                    reaped_code: Some(0),
                },
                143,
            ),
        ] {
            let outcome = host
                .reconcile(&progress)
                .unwrap()
                .publish(&progress)
                .unwrap();
            assert_eq!(outcome.code, code);
            assert_eq!(outcome.state, "failed");
            assert!(!outcome.succeeded());
            assert!(
                !outcome.is_cancelled(),
                "the retained failure owns the verdict even when a signal owns the exit identity"
            );
        }
        assert_eq!(
            progress.snapshot().unwrap(),
            super::controller_lifecycle_frame("failed")
        );

        let progress = super::ControllerProgress::new();
        let outcome = super::ControllerReapOutcome {
            code: 0,
            state: "completed",
            reaped_code: Some(0),
        }
        .reconcile(&progress)
        .unwrap()
        .publish(&progress)
        .unwrap();
        assert_eq!(outcome.code, 0);
        assert!(outcome.succeeded());
    }

    #[test]
    fn frozen_succeeded_terminal_outranks_latched_shutdown_signals() {
        fn succeeded_progress() -> super::ControllerProgress {
            let progress = super::ControllerProgress::new();
            super::observe_execution_events(
                br#"{"protocol_version":2,"event":"run_terminal","sequence":1,"benchmark_id":"bench","success":true,"outcome":"succeeded","errors":[]}"#
                    .as_slice(),
                "bench",
                &std::sync::atomic::AtomicBool::new(false),
                &RecordingObservation::default(),
                None,
                Some(&progress),
                &Default::default(),
            );
            assert_eq!(
                progress.terminal_outcome().unwrap(),
                Some(RunOutcomeV2::Succeeded)
            );
            progress
        }

        for code in [130, 143] {
            let progress = succeeded_progress();
            let host = super::ControllerReapOutcome::new(Some(0), Some(code), false);
            assert_eq!(host.state, "cancelled");
            let outcome = host
                .reconcile(&progress)
                .unwrap()
                .publish(&progress)
                .unwrap();
            assert_eq!(
                outcome.code, 0,
                "latched code {code} must not relabel success"
            );
            assert!(outcome.succeeded());
            assert!(!outcome.is_cancelled());
            assert_eq!(
                progress.snapshot().unwrap(),
                super::controller_lifecycle_frame("completed")
            );
        }

        for (reaped, expected) in [(Some(2), 2), (None, 1)] {
            let progress = succeeded_progress();
            let outcome = super::ControllerReapOutcome::new(reaped, None, false)
                .reconcile(&progress)
                .unwrap()
                .publish(&progress)
                .unwrap();
            assert_eq!(outcome.code, expected);
            assert!(outcome.is_failed());
            assert!(!outcome.succeeded());
            assert_eq!(
                progress.snapshot().unwrap(),
                super::controller_lifecycle_frame("failed")
            );
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn delayed_failed_terminal_cannot_be_preempted_by_host_completion() {
        struct GatedRead {
            release: std::sync::mpsc::Receiver<()>,
            bytes: Vec<u8>,
            offset: usize,
        }
        impl std::io::Read for GatedRead {
            fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
                if self.offset == 0 {
                    self.release.recv().map_err(std::io::Error::other)?;
                }
                if self.offset == self.bytes.len() {
                    return Ok(0);
                }
                let count = output.len().min(self.bytes.len() - self.offset);
                output[..count].copy_from_slice(&self.bytes[self.offset..self.offset + count]);
                self.offset += count;
                Ok(count)
            }
        }

        let progress = super::ControllerProgress::new();
        progress.publish("running").unwrap();
        let projection = std::sync::Arc::new(crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        ));
        let reader_progress = progress.clone();
        let reader_projection = std::sync::Arc::clone(&projection);
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            super::observe_execution_events(
                GatedRead {
                    release: release_rx,
                    bytes: failed_terminal_frame(1, serde_json::json!([])).into_bytes(),
                    offset: 0,
                },
                "bench",
                &std::sync::atomic::AtomicBool::new(false),
                reader_projection.as_ref(),
                None,
                Some(&reader_progress),
                &Default::default(),
            );
        });

        // The zero-reap host outcome stays provisional while the terminal is
        // delayed: no completed lifecycle or operator-completion flag escapes.
        let host = super::ControllerReapOutcome::new(Some(0), None, false);
        assert_eq!(host.state, "completed");
        assert_eq!(
            progress.snapshot().unwrap(),
            super::controller_lifecycle_frame("running")
        );
        let body: serde_json::Value = serde_json::from_str(
            &super::controller_progress_body(projection.as_ref(), &progress)
                .expect("progress before terminal"),
        )
        .expect("progress JSON");
        assert_eq!(body["results_exported"], false);

        release_tx.send(()).expect("release delayed terminal");
        reader.join().expect("terminal reader did not panic");
        let outcome = host
            .reconcile(&progress)
            .unwrap()
            .publish(&progress)
            .unwrap();
        assert_eq!(outcome.code, 1);
        assert!(outcome.is_failed());
        assert_eq!(
            progress.snapshot().unwrap(),
            super::controller_lifecycle_frame("failed")
        );
        let body: serde_json::Value = serde_json::from_str(
            &super::controller_progress_body(projection.as_ref(), &progress)
                .expect("progress after terminal"),
        )
        .expect("progress JSON");
        assert_eq!(body["results_exported"], false);
    }

    #[test]
    fn drained_terminal_and_host_status_share_one_final_outcome() {
        let progress = super::ControllerProgress::new();
        progress
            .current
            .lock()
            .expect("progress mutex")
            .terminal_outcome = Some(RunOutcomeV2::Cancelled);
        let outcome = super::ControllerReapOutcome {
            code: 0,
            state: "completed",
            reaped_code: Some(0),
        }
        .reconcile(&progress)
        .unwrap()
        .publish(&progress)
        .unwrap();
        assert_eq!(outcome.code, 1);
        assert!(outcome.is_cancelled());
        assert_eq!(
            progress.snapshot().unwrap(),
            super::controller_lifecycle_frame("cancelled")
        );

        // A terminal drained after the cancelled host publication still owns
        // the verdict; only the signal's process identity survives.
        let progress = super::ControllerProgress::new();
        let host = super::ControllerReapOutcome {
            code: 143,
            state: "cancelled",
            reaped_code: Some(0),
        }
        .publish(&progress)
        .unwrap();
        progress
            .publish_terminal_failure(super::TerminalFailure {
                stage: None,
                code: None,
                message: "execution failed after cancellation".to_owned(),
            })
            .unwrap();
        let outcome = host
            .reconcile(&progress)
            .unwrap()
            .publish(&progress)
            .unwrap();
        assert_eq!(outcome.code, 143);
        assert_eq!(outcome.state, "failed");
        assert!(!outcome.is_cancelled());
        assert_eq!(
            progress.snapshot().unwrap(),
            super::controller_lifecycle_frame("failed")
        );

        // A raw 130/143 without a latched signal or terminal cancellation is
        // an ordinary failed child status, not a second cancellation fact.
        for code in [130, 143] {
            let progress = super::ControllerProgress::new();
            let outcome = super::ControllerReapOutcome {
                code,
                state: "failed",
                reaped_code: Some(code),
            }
            .reconcile(&progress)
            .unwrap();
            assert_eq!(outcome.code, code);
            assert_eq!(outcome.state, "failed");
            assert!(!outcome.is_cancelled());
        }
    }

    #[test]
    fn closed_request_pipe_is_reaped_instead_of_becoming_a_write_failure() {
        use std::os::unix::net::UnixStream;

        let (mut writer, reader) = UnixStream::pair().expect("request pipe fixture");
        drop(reader);
        let request = vec![b'x'; 128 * 1024];
        assert_eq!(
            super::handoff_controller_request(&mut writer, &request)
                .expect("a closed child pipe enters the reap path"),
            super::ControllerRequestHandoff::ChildClosed
        );

        let mut written = std::io::sink();
        assert_eq!(
            super::handoff_controller_request(&mut written, &request)
                .expect("an open request pipe accepts the handoff"),
            super::ControllerRequestHandoff::Written
        );
    }

    /// `Child::kill` succeeds for an already-exited but unreaped Unix child.
    /// The accepted shutdown still owns the outcome: a zero zombie reap must
    /// become cancelled/non-zero, never cancelled/success or completed/success.
    #[cfg(target_os = "linux")]
    #[test]
    fn explicit_shutdown_after_a_clean_exit_publishes_cancelled_and_one() {
        use nix::sys::wait::{Id, WaitPidFlag, WaitStatus, waitid};
        use nix::unistd::Pid;
        use std::process::{Command, Stdio};

        let mut child = Command::new(std::env::current_exe().expect("test executable"))
            .arg("--list")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn a short-lived execution-child fixture");
        let pid = Pid::from_raw(child.id() as i32);
        // Observe the clean exit without consuming it. This deterministically
        // leaves the zombie in the exact window where kill() still succeeds.
        assert!(matches!(
            waitid(Id::Pid(pid), WaitPidFlag::WEXITED | WaitPidFlag::WNOWAIT),
            Ok(WaitStatus::Exited(observed, 0)) if observed == pid
        ));
        let child_pid = crate::signals::ChildPid::default();
        child_pid.set(child.id());
        let progress = super::ControllerProgress::new();

        let outcome = super::shutdown_controller_child(&mut child, &child_pid)
            .expect("kill succeeds on the unreaped zombie and the child is reaped")
            .reconcile(&progress)
            .unwrap()
            .publish(&progress)
            .unwrap();

        assert_eq!(
            outcome.code, 1,
            "accepted shutdown can never return success"
        );
        assert!(outcome.is_cancelled());
        assert_eq!(
            progress.snapshot().unwrap(),
            super::controller_lifecycle_frame("cancelled"),
            "the same accepted shutdown must publish cancellation"
        );
        assert!(child_pid.is_clear());
    }

    /// Drive the production shutdown/reap/reconcile/finalize sequence for both
    /// local and Kubernetes results. A retained failure outranks a committed
    /// cancellation flag; a shutdown without that flag must still produce
    /// cancelled results through the reconciled outcome, not the report summary.
    #[cfg(all(feature = "distributed", target_os = "linux"))]
    #[tokio::test]
    async fn shutdown_rx_production_arm_reconciles_results_and_status() {
        use nix::sys::wait::{Id, WaitPidFlag, WaitStatus, waitid};
        use nix::unistd::Pid;
        use std::io::{Read, Write};
        use std::process::{Command, Stdio};

        for (early_failure, report_was_cancelled, expected_state, expected_status, kubernetes) in [
            (true, true, "failed", "complete", false),
            (true, true, "failed", "complete", true),
            (false, false, "cancelled", "cancelled", false),
            (false, false, "cancelled", "cancelled", true),
        ] {
            let root = tempfile::tempdir().expect("controller artifact root");
            let report_path = root.path().join("profile_export_aiperf.json");
            let report = serde_json::json!({
                "summary": {
                    "start_time": 100,
                    "end_time": 200,
                    "was_cancelled": report_was_cancelled,
                },
                "metrics": {
                    "request_count": {
                        "type": "counter",
                        "unit": "requests",
                        "series": [{"stats": {"total": 1}}],
                    },
                },
            });
            std::fs::write(&report_path, serde_json::to_vec(&report).unwrap())
                .expect("committed report");
            let (sender, receiver) = std::sync::mpsc::channel();
            let shutdown_tx = sender.clone();
            let progress = super::ControllerProgress::new();
            let projection = std::sync::Arc::new(crate::live::web::LiveProjection::new(
                crate::live::web::run_identity("bench"),
                crate::live::web::prometheus::InfoLabels::new(),
            ));
            let results = std::sync::Arc::new(if kubernetes {
                crate::local_results::ResultsService::kubernetes(
                    root.path().to_owned(),
                    "profile_export_aiperf.json".to_owned(),
                )
            } else {
                crate::local_results::ResultsService::local(
                    root.path().to_owned(),
                    "profile_export_aiperf.json".to_owned(),
                )
            });
            let api = super::start_controller_api(
                sender,
                progress.clone(),
                None,
                0,
                "127.0.0.1".to_owned(),
                std::sync::Arc::clone(&projection),
                std::sync::Arc::clone(&results),
            )
            .unwrap();
            progress.publish("running").unwrap();
            if early_failure {
                super::observe_execution_events(
                    failed_terminal_frame(
                        1,
                        serde_json::json!([{
                            "code": "execution_failed",
                            "message": "execution failed before HTTP shutdown"
                        }]),
                    )
                    .as_bytes(),
                    "bench",
                    &std::sync::atomic::AtomicBool::new(false),
                    &RecordingObservation::default(),
                    None,
                    Some(&progress),
                    &Default::default(),
                );
            }

            let mut child = Command::new(std::env::current_exe().expect("test executable"))
                .arg("--list")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn a short-lived execution-child fixture");
            let pid = Pid::from_raw(child.id() as i32);
            assert!(matches!(
                waitid(Id::Pid(pid), WaitPidFlag::WEXITED | WaitPidFlag::WNOWAIT),
                Ok(WaitStatus::Exited(observed, 0)) if observed == pid
            ));
            let child_pid = crate::signals::ChildPid::default();
            child_pid.set(child.id());

            if early_failure {
                // A repeated acknowledgement is HTTP 200 with one durable
                // wakeup, even when supervision consumes it before retention.
                for _ in 0..2 {
                    let mut stream =
                        std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, api.port))
                            .unwrap();
                    stream
                        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                        .unwrap();
                    write!(stream, "POST /api/shutdown HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n").unwrap();
                    let mut response = String::new();
                    stream.read_to_string(&mut response).unwrap();
                    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
                    let (_, body) = response.split_once("\r\n\r\n").unwrap();
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(body).unwrap(),
                        serde_json::json!({"status": "shutting_down"})
                    );
                }
                assert!(
                    progress
                        .shutdown_acknowledged
                        .load(std::sync::atomic::Ordering::Acquire)
                );
            } else {
                // HTTP admits only an already-terminal controller. Exercise the
                // same queued production shutdown arm from its running state,
                // preserving a non-vacuous running-to-cancelled publication.
                shutdown_tx.send(()).expect("queue explicit shutdown");
            }

            let outcome = super::reap_controller_execution(
                &mut child, &child_pid, b"{}", &receiver, None, &progress,
            )
            .expect("production shutdown arm reaps the unreaped zero-status child");
            assert!(matches!(
                receiver.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ));
            assert_eq!(outcome.code, 1);
            assert_eq!(outcome.state, expected_state);
            assert_eq!(outcome.is_cancelled(), !early_failure);
            assert!(child_pid.is_clear());
            assert_eq!(
                progress.snapshot().unwrap(),
                super::controller_lifecycle_frame(expected_state)
            );

            super::finalize_controller_observation_and_results(
                projection.as_ref(),
                results.as_ref(),
                &progress,
                &Ok(outcome),
            );
            let mut stream =
                std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, api.port)).unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            write!(
                stream,
                "GET /api/results HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            let status: serde_json::Value =
                serde_json::from_str(response.split("\r\n\r\n").nth(1).unwrap()).unwrap();
            assert_eq!(status["status"], expected_status);
            assert_eq!(
                status["results"]["results"]["was_cancelled"],
                !early_failure
            );
            let committed: serde_json::Value = serde_json::from_slice(
                &std::fs::read(&report_path).expect("unchanged committed report"),
            )
            .expect("committed report JSON");
            assert_eq!(committed["summary"]["was_cancelled"], report_was_cancelled);
            drop(api);
        }
    }

    /// The role's first statement protects every thread it starts before the
    /// signal owner is installed. Exercise the public entry point from an
    /// explicitly unblocked process so removing that pre-block cannot pass by
    /// inheriting a mask from the test harness or the API helper.
    #[cfg(unix)]
    #[test]
    fn run_controller_blocks_shutdown_signals_before_role_startup() {
        const TEST: &str = concat!(
            module_path!(),
            "::",
            stringify!(run_controller_blocks_shutdown_signals_before_role_startup)
        );
        if aiperf_test_support::isolation::ran_in_child(TEST, &[]) {
            return;
        }
        use nix::sys::signal::{SigSet, Signal};

        crate::signals::unblock_shutdown_signals();
        let before = SigSet::thread_get_mask().expect("read the unblocked mask");
        assert!(!before.contains(Signal::SIGINT));
        assert!(!before.contains(Signal::SIGTERM));

        // Help returns before the API or execution child starts, isolating the
        // role's entry pre-block from start_controller_api's own mask.
        assert_eq!(
            super::run_controller(&["--help".to_owned()]).expect("controller help"),
            0
        );
        let after = SigSet::thread_get_mask().expect("read the role entry mask");
        assert!(after.contains(Signal::SIGINT));
        assert!(after.contains(Signal::SIGTERM));
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn accepts_the_kubernetes_atomic_writer_projection() {
        let directory = tempfile::tempdir().expect("temporary config mount");
        let mount = directory.path().join("aiperf");
        let data = mount.join(".data-epoch");
        std::fs::create_dir_all(&data).expect("projected data directory");
        let run = data.join("run.json");
        std::fs::write(&run, br#"{\"benchmark_id\":\"native\"}"#).expect("projected run");
        symlink(".data-epoch", mount.join("..data")).expect("data selector");
        symlink("..data/run.json", mount.join("run.json")).expect("projected key");

        assert_eq!(
            read_projected_controller_run_from(&mount.join("run.json"), &mount),
            Some(br#"{\"benchmark_id\":\"native\"}"#.to_vec())
        );
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn malformed_controller_projection_never_downgrades_to_bare_run() {
        for bytes in [
            br#"{"kind":"aiperf.controller-projection","version":65535,"projection":{}}"#
                .as_slice(),
            br#"{"version":1,"version":1}"#.as_slice(),
            br#"{"kind":"unknown","benchmark_id":"bare"}"#.as_slice(),
        ] {
            assert!(super::decode_controller_run(bytes).is_err());
        }
    }

    /// A refused bare run names the failing field and the kind of failure, so
    /// a hand-edited run can be corrected, but never echoes an authored value
    /// or an unknown key, either of which may be a credential.
    #[test]
    #[cfg(feature = "distributed")]
    fn a_refused_controller_run_names_the_field_without_its_value() {
        let refusal = |bytes: &[u8]| match super::decode_controller_run(bytes) {
            Ok(_) => panic!("{} must be refused", String::from_utf8_lossy(bytes)),
            Err(error) => format!("{error:#}"),
        };

        let wrong_type = refusal(br#"{"benchmark_id":"b","trial":"sk-SECRET-VALUE"}"#);
        assert!(
            wrong_type.contains("invalid_type at `trial`"),
            "{wrong_type}"
        );
        assert!(wrong_type.contains("line 1, column"), "{wrong_type}");
        assert!(!wrong_type.contains("sk-SECRET-VALUE"), "{wrong_type}");

        let missing = refusal(br#"{"benchmark_id":"b"}"#);
        assert!(
            missing.contains("missing_field at `artifact_dir`"),
            "{missing}"
        );

        let unknown = refusal(br#"{"sk-SECRET-KEY":1}"#);
        assert!(unknown.contains("unknown_field at `*`"), "{unknown}");
        assert!(!unknown.contains("sk-SECRET-KEY"), "{unknown}");

        for (authored_field, secrets, should_have_marker) in [
            (
                "api_key=FAKE-CANARY-SECRET",
                &["FAKE-CANARY-SECRET"][..],
                true,
            ),
            (
                "https://fake-user:FAKE-CANARY-PASSWORD@host.test/private",
                &["fake-user", "FAKE-CANARY-PASSWORD"][..],
                true,
            ),
            ("bogus", &[][..], false),
        ] {
            assert_eq!(
                aiperf_core::model::exchange::redact::redact_diagnostic(authored_field)
                    != authored_field,
                should_have_marker,
                "the real redactor became an identity function for {authored_field}"
            );
            let refusal = refusal(format!(r#"{{"{authored_field}":1}}"#).as_bytes());
            assert!(refusal.contains("unknown_field at `*`"), "{refusal}");
            assert_eq!(
                refusal.contains(aiperf_core::model::exchange::redact::REDACTED_VALUE),
                should_have_marker,
                "unexpected controller redaction marker for {authored_field}: {refusal}"
            );
            for &secret in secrets {
                assert!(!refusal.contains(secret), "{refusal}");
            }
        }

        let phase = refusal(br#"{"cfg":{"phases":[{"type":42}]}}"#);
        assert!(
            phase.contains("invalid_type at `cfg.phases[0].type`"),
            "{phase}"
        );
        assert!(phase.contains("expected a string"), "{phase}");
        assert!(phase.contains("line 1, column"), "{phase}");
        let phase = refusal(br#"{"cfg":{"phases":[{"type":"sk-SECRET-PHASE"}]}}"#);
        assert!(phase.contains("cfg.phases[0].type"), "{phase}");
        assert!(!phase.contains("sk-SECRET-PHASE"), "{phase}");

        let transport =
            refusal(br#"{"cfg":{"transport":{"type":"dry_run","ttft_ms":"sk-SECRET-SLA"}}}"#);
        assert!(!transport.contains("sk-SECRET-SLA"), "{transport}");
        assert!(
            transport.contains("invalid_type at `cfg.transport"),
            "{transport}"
        );
        assert!(!transport.contains("invalid type: string"), "{transport}");
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_api_port_follows_the_operator_override() {
        // The JobSet annotates `prometheus.io/port` and dials the controller
        // API on this same value, so the listener must bind the override
        // rather than the default.
        assert_eq!(
            super::resolve_controller_api_port(None).unwrap(),
            aiperf_core::kubernetes_contracts::vocabulary::ports::DEFAULT_API_SERVICE_PORT
        );
        assert_eq!(
            super::resolve_controller_api_port(Some("8443")).unwrap(),
            8443
        );
        assert_eq!(
            super::resolve_controller_api_port(Some(" 65535 ")).unwrap(),
            65535
        );
        for rejected in ["0", "65536", "8443.5", "", "eight", "-1"] {
            let error = super::resolve_controller_api_port(Some(rejected))
                .expect_err("a malformed port must fail closed");
            assert!(
                error.to_string().contains(
                    aiperf_core::kubernetes_contracts::vocabulary::ports::API_SERVICE_PORT_ENV,
                ),
                "{rejected:?} error names the variable: {error}"
            );
        }
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_api_binds_the_resolved_override_port() {
        // End of the chain the JobSet starts: a resolved non-default port must
        // be the port the listener actually binds, not a hardcoded 9090.
        //
        // A port released by the probe listener can be claimed by another test
        // thread in this process or by a host process before the API rebinds
        // it, so a refused bind retries with a fresh probe rather than failing
        // spuriously under load.
        let mut last_error = None;
        for _ in 0..3 {
            let probe = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
                .expect("probe port");
            let port = probe.local_addr().expect("probe address").port();
            drop(probe);
            let resolved = super::resolve_controller_api_port(Some(&port.to_string()))
                .expect("resolved override");
            let (sender, _receiver) = std::sync::mpsc::channel();
            match super::start_controller_api(
                sender,
                super::ControllerProgress::new(),
                None,
                resolved,
                "127.0.0.1".to_owned(),
                std::sync::Arc::new(crate::live::web::LiveProjection::new(
                    crate::live::web::run_identity("bench"),
                    crate::live::web::prometheus::InfoLabels::new(),
                )),
                std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
                    "/results".into(),
                    "profile_export_aiperf.json".to_owned(),
                )),
            ) {
                Ok(api) => {
                    assert_eq!(api.port, port);
                    std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
                        .expect("the configured port accepts connections");
                    return;
                }
                Err(error) => last_error = Some(error),
            }
        }
        panic!("controller API never bound a resolved override port: {last_error:?}");
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_arguments_are_closed_and_unambiguous() {
        let parse = |argv: &[&str]| {
            let argv: Vec<String> = argv.iter().map(|arg| (*arg).to_owned()).collect();
            crate::command_line::parse_canonical::<
                crate::canonical_options::commands::CanonicalControllerArgs,
            >("aiperf controller", &argv)
        };
        let valid = parse(&["--benchmark-run=run.json"])
            .expect("valid arguments")
            .expect("not help");
        assert_eq!(
            benchmark_run_path(valid).expect("valid path"),
            std::path::PathBuf::from("run.json")
        );
        assert!(parse(&["--benchmark-run", "one.json", "--benchmark-run=two.json"]).is_err());
        assert!(parse(&["--unexpected"]).is_err());
        let missing = parse(&[]).expect("no arguments parse").expect("not help");
        assert!(benchmark_run_path(missing).is_err());
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_api_only_accepts_shutdown_on_its_closed_route() {
        assert_eq!(
            controller_api_action("POST", "/api/shutdown"),
            ControllerApiAction::Shutdown
        );
        assert_eq!(
            controller_api_action("GET", "/api/shutdown"),
            ControllerApiAction::NotFound
        );
        assert_eq!(
            controller_api_action("POST", "/api/other"),
            ControllerApiAction::NotFound
        );
        assert_eq!(
            controller_api_action("GET", "/api/status"),
            ControllerApiAction::Status
        );
        // The `/api/server-metrics` route is not served. The native
        // controller has no live server-metrics source, so the operator never
        // projects `status.serverMetrics`.
        assert_eq!(
            controller_api_action("GET", "/api/server-metrics"),
            ControllerApiAction::NotFound
        );
        // The JobSet annotates the controller pod for Prometheus scraping at
        // `/metrics`; the exposition is read-only, so a POST is not a route.
        assert_eq!(
            controller_api_action("GET", "/metrics"),
            ControllerApiAction::Prometheus
        );
        assert_eq!(
            controller_api_action("POST", "/metrics"),
            ControllerApiAction::NotFound
        );
        assert!(terminal_controller_state(
            r#"{"message_type":"system_state","state":"completed"}"#
        ));
        assert!(!terminal_controller_state(
            r#"{"message_type":"system_state","state":"running"}"#
        ));
    }

    /// The Python `aiperf.api` debug router
    /// (`src/aiperf/api/routers/debug.py:96,134` at oracle `ea6756d171`) is
    /// retired with the rest of that FastAPI service.
    /// Those endpoints existed because the API service ran in its own
    /// container and could not read the controller's memory, so it queried the
    /// controller over the command bus and fell back to a bus-fed mirror. No
    /// such mirror exists natively: `/api/progress` emits the nine `workers`
    /// keys as zeros (the native event stream carries group health, not the
    /// oracle's pod-state census) and the operator withholds an all-zero
    /// census, so there is nothing to expose. The controller listener's route
    /// table is closed: a debug path is `NotFound` for every method, never a
    /// similarly named answer.
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_api_does_not_serve_the_retired_debug_routes() {
        for path in ["/api/debug/pod-states", "/api/debug/worker-startup-states"] {
            for method in ["GET", "HEAD", "POST"] {
                assert_eq!(
                    controller_api_action(method, path),
                    ControllerApiAction::NotFound,
                    "{method} {path} must not be served by the controller API"
                );
            }
        }
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_lifecycle_frames_use_the_progress_protocol_shape() {
        for state in ["starting", "running", "completed", "failed", "cancelled"] {
            let frame: serde_json::Value = serde_json::from_str(controller_lifecycle_frame(state))
                .expect("controller lifecycle frame is JSON");
            assert_eq!(frame["message_type"], "system_state");
            assert_eq!(frame["state"], state);
        }
    }

    /// A recording observation sink for the controller event-reader tests.
    #[derive(Default)]
    struct RecordingObservation {
        events: std::sync::Mutex<Vec<String>>,
        processing_diagnostics:
            std::sync::Mutex<Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>>,
        terminal: std::sync::Mutex<Option<crate::live::observation::ObservedTerminal>>,
    }

    impl crate::live::observation::LiveObservation for RecordingObservation {
        fn on_run_started(&self, event: &crate::live::observation::RunStartedObservation) {
            self.events
                .lock()
                .expect("recorder mutex")
                .push(format!("started:{}", event.sequence));
        }

        fn on_phase_progress(
            &self,
            event: &aiperf_core::protocol::runner_v2::event::PhaseProgressV2,
        ) {
            self.events
                .lock()
                .expect("recorder mutex")
                .push(format!("progress:{}", event.sequence));
        }

        fn on_terminal(&self, terminal: crate::live::observation::ObservedTerminal) {
            self.events.lock().expect("recorder mutex").push(format!(
                "terminal:{:?}:{}",
                terminal.outcome, terminal.success
            ));
            self.processing_diagnostics
                .lock()
                .expect("recorder mutex")
                .extend(terminal.processing_diagnostics.clone());
            *self.terminal.lock().expect("recorder mutex") = Some(terminal);
        }

        fn on_observation_loss(&self, loss: crate::live::observation::ObservationLoss) {
            self.events
                .lock()
                .expect("recorder mutex")
                .push(format!("loss:{loss:?}"));
        }
    }

    #[cfg(feature = "distributed")]
    fn phase_progress_frame(sequence: u64) -> Vec<u8> {
        use aiperf_core::protocol::runner_v2::event::{
            PhaseKindV2, PhaseProgressStatsV2, PhaseProgressV2, RunEventKindV2,
        };
        serde_json::to_string(&PhaseProgressV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            event: RunEventKindV2::PhaseProgress,
            sequence,
            benchmark_id: "bench".to_owned(),
            phase_index: 0,
            phase_name: "profiling".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: sequence,
            observed_at_ns: 1_700_000_000_000_000_000,
            stats: PhaseProgressStatsV2 {
                requests_completed: sequence,
                ..PhaseProgressStatsV2::default()
            },
        })
        .expect("the progress frame encodes")
        .into_bytes()
    }

    #[cfg(feature = "distributed")]
    const RUN_STARTED_FRAME: &[u8] = br#"{"protocol_version":2,"event":"run_started","sequence":1,"benchmark_id":"bench","started_at_ns":1700000000000000000}"#;

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_event_observation_folds_the_admitted_stream() {
        let mut stream = Vec::new();
        stream.extend_from_slice(RUN_STARTED_FRAME);
        stream.push(b'\n');
        stream.extend_from_slice(&phase_progress_frame(2));
        stream.push(b'\n');
        // A terminal without a trailing newline still flushes at EOF.
        stream.extend_from_slice(
            br#"{"protocol_version":2,"event":"run_terminal","sequence":3,"success":true,"outcome":"succeeded"}"#,
        );
        let recorder = RecordingObservation::default();
        super::observe_execution_events(
            &stream[..],
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            None,
            None,
            &Default::default(),
        );
        let events = recorder.events.lock().expect("recorder mutex");
        assert_eq!(
            events.as_slice(),
            ["started:1", "progress:2", "terminal:Succeeded:true"]
        );
    }

    #[tokio::test]
    #[cfg(feature = "distributed")]
    async fn cancelled_export_failure_retains_distributed_processing_diagnostics() {
        let stream = concat!(
            "{\"protocol_version\":2,\"sequence\":1,\"event\":\"run_terminal\",\"success\":false,\"outcome\":\"cancelled\",\"stage\":\"execution\",\"errors\":[",
            "{\"code\":\"cancelled\",\"message\":\"run cancelled early\"},",
            "{\"code\":\"export_failed\",\"message\":\"primary exporter(s) also failed: apiKey=FAKE-RESULTS-CANARY\"}",
            "]}\n",
        );
        let recorder = RecordingObservation::default();
        super::observe_execution_events(
            stream.as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            None,
            None,
            &Default::default(),
        );
        let processing = {
            let diagnostics = recorder
                .processing_diagnostics
                .lock()
                .expect("recorder mutex");
            let codes = diagnostics
                .iter()
                .map(|diagnostic| diagnostic.code.as_str())
                .collect::<Vec<_>>();
            assert_eq!(codes, ["cancelled", "export_failed"]);
            assert_eq!(
                diagnostics[1].message,
                "primary exporter(s) also failed: apiKey=<redacted>"
            );
            diagnostics.clone()
        };

        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        std::fs::write(
            directory.path().join("profile_export_aiperf.json"),
            br#"{"summary":{"start_time":100,"end_time":200},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#,
        )
        .expect("report");
        let service = std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        service.note_runtime_metadata(Some(1_000), None, Vec::new(), Vec::new());
        service.note_processing_diagnostics(processing);
        service.note_cancelled();
        service.finalize(false);
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("distributed results route");
        assert_eq!(response.status(), hyper::StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &http_body_util::BodyExt::collect(response.into_body())
                .await
                .expect("results body")
                .to_bytes(),
        )
        .expect("results JSON");
        let export_error = body["results"]["errors"]
            .as_array()
            .expect("processing errors")
            .iter()
            .find(|error| error["type"] == "export_failed")
            .expect("export_failed remains visible");
        let message = export_error["message"].as_str().expect("error message");
        assert!(message.contains("<redacted>"), "{message}");
        assert!(!message.contains("FAKE-RESULTS-CANARY"), "{message}");
    }

    #[tokio::test]
    #[cfg(feature = "distributed")]
    async fn failed_terminal_after_sigterm_outranks_cancelled_report_status() {
        let progress = super::ControllerProgress::new();
        super::observe_execution_events(
            failed_terminal_frame(
                1,
                serde_json::json!([{
                    "code": "insufficient_profile_metric_coverage",
                    "message": "coverage failed after the cancelled report"
                }]),
            )
            .as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &RecordingObservation::default(),
            None,
            Some(&progress),
            &Default::default(),
        );
        let outcome = super::ControllerReapOutcome::new(Some(0), Some(143), false)
            .reconcile(&progress)
            .unwrap()
            .publish(&progress)
            .unwrap();
        assert!(outcome.is_failed());
        assert_eq!(outcome.code, 143);

        let directory = tempfile::tempdir().expect("artifact directory");
        let report_path = directory.path().join("profile_export_aiperf.json");
        let report = br#"{"summary":{"start_time":100,"end_time":200,"was_cancelled":true},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::write(&report_path, report).expect("cancelled committed report");
        let service = std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        service.note_runtime_metadata(Some(1_000), None, Vec::new(), Vec::new());
        super::note_controller_results_outcome(service.as_ref(), &Ok(outcome));
        service.finalize(outcome.succeeded());

        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("results route");
        assert_eq!(response.status(), hyper::StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &http_body_util::BodyExt::collect(response.into_body())
                .await
                .expect("results body")
                .to_bytes(),
        )
        .expect("results JSON");
        assert_eq!(body["status"], "complete");
        assert_eq!(body["results"]["results"]["was_cancelled"], false);
        let committed: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&report_path).expect("unchanged committed report"),
        )
        .expect("committed report JSON");
        assert_eq!(committed["summary"]["was_cancelled"], true);
    }

    #[tokio::test]
    #[cfg(feature = "distributed")]
    async fn infrastructure_error_after_cancelled_report_is_not_results_cancelled() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let report_path = directory.path().join("profile_export_aiperf.json");
        let report = br#"{"summary":{"start_time":100,"end_time":200,"was_cancelled":true},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::write(&report_path, report).expect("cancelled committed report");
        let service = std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        service.note_runtime_metadata(Some(1_000), None, Vec::new(), Vec::new());
        let outcome: anyhow::Result<super::ControllerReapOutcome> =
            Err(anyhow::anyhow!("controller handoff failed"));
        super::note_controller_results_outcome(service.as_ref(), &outcome);
        service.finalize(false);

        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("results route");
        assert_eq!(response.status(), hyper::StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &http_body_util::BodyExt::collect(response.into_body())
                .await
                .expect("results body")
                .to_bytes(),
        )
        .expect("results JSON");
        assert_eq!(body["status"], "complete");
        assert_eq!(body["results"]["results"]["was_cancelled"], false);
        let committed: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&report_path).expect("unchanged committed report"),
        )
        .expect("committed report JSON");
        assert_eq!(committed["summary"]["was_cancelled"], true);
    }

    async fn assert_failed_terminal_secret_scrubbing(
        secrets: aiperf_core::model::exchange::redact::SecretValues,
        canary: &str,
    ) {
        let stream = concat!(
            "{\"protocol_version\":2,\"sequence\":1,\"event\":\"run_terminal\",\"success\":false,\"outcome\":\"failed\",\"stage\":\"execution\",\"errors\":[",
            "{\"code\":\"insufficient_profile_metric_coverage\",\"message\":\"native coverage failed raw-canary=FAKE-RESULTS-CANARY\",\"path\":\"raw-canary=FAKE-RESULTS-CANARY\"},",
            "{\"code\":\"export_failed\",\"message\":\"deferred export failed raw-canary=FAKE-RESULTS-CANARY\"}",
            "],\"run_metadata\":{\"run_origin_utc_ns\":\"1000\",\"incomplete_reason\":\"deferred failure raw-canary=FAKE-RESULTS-CANARY\"}}\n",
        )
        .replace("FAKE-RESULTS-CANARY", canary);
        let recorder = RecordingObservation::default();
        let progress = ControllerProgress::new();
        let mut relay = Vec::new();
        super::observe_execution_events(
            stream.as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            Some(&mut relay),
            Some(&progress),
            &secrets,
        );
        let observed = recorder
            .terminal
            .lock()
            .expect("recorder mutex")
            .clone()
            .expect("terminal metadata");
        assert!(observed.fatal_errors.iter().all(|diagnostic| {
            !diagnostic.message.contains(canary)
                && diagnostic.message.contains("REDACTED:env-sourced")
        }));
        assert!(observed.incomplete_reason.as_deref().is_some_and(|reason| {
            !reason.contains(canary) && reason.contains("REDACTED:env-sourced")
        }));
        let relay_text = String::from_utf8(relay).expect("relay is UTF-8 JSONL");
        let frames = relay_text
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("relay frame JSON"))
            .collect::<Vec<_>>();
        assert_eq!(frames.len(), 1, "one complete terminal frame is relayed");
        let frame = &frames[0];
        assert_eq!(frame["protocol_version"], 2);
        assert_eq!(frame["event"], "run_terminal");
        assert_eq!(frame["sequence"], 1);
        assert_eq!(frame["success"], false);
        assert_eq!(frame["outcome"], "failed");
        assert_eq!(frame["stage"], "execution");
        assert!(
            frame["errors"][0]["message"]
                .as_str()
                .is_some_and(|message| message.contains("native coverage")
                    && message.contains("REDACTED:env-sourced")
                    && !message.contains(canary))
        );
        assert!(
            frame["errors"][0]["path"]
                .as_str()
                .is_some_and(|path| path.contains("REDACTED:env-sourced")
                    && !path.contains(canary))
        );
        assert!(
            frame["errors"][1]["message"]
                .as_str()
                .is_some_and(|message| message.contains("deferred export")
                    && message.contains("REDACTED:env-sourced")
                    && !message.contains(canary))
        );
        assert!(
            frame["run_metadata"]["incomplete_reason"]
                .as_str()
                .is_some_and(
                    |reason| reason.contains("REDACTED:env-sourced") && !reason.contains(canary)
                )
        );
        {
            let retained = progress.current.lock().expect("progress mutex");
            let failure = retained
                .failure
                .as_ref()
                .expect("retained terminal failure");
            assert!(!failure.message.contains(canary), "{failure:?}");
            assert!(failure.message.contains("native coverage"), "{failure:?}");
            assert_eq!(
                failure.code.as_deref(),
                Some("insufficient_profile_metric_coverage")
            );
            assert_eq!(
                failure.stage,
                Some(aiperf_core::protocol::runner_v2::FailureStageV2::Execution)
            );
        }
        assert_eq!(progress.runtime_metadata().unwrap().0, Some(1_000));
        assert!(progress.snapshot().unwrap().contains("failed"));
        assert!(progress.snapshot_with_failure().unwrap().1.is_some());
        assert_eq!(
            progress.terminal_outcome().unwrap(),
            Some(RunOutcomeV2::Failed)
        );
        let _ = recorder.events.lock().expect("recorder mutex").len();

        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(
            directory.path().join("profile_export_aiperf.json"),
            br#"{"summary":{"start_time":100,"end_time":200},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#,
        )
        .expect("report without native coverage failures");
        let service = std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        service.note_runtime_metadata(
            observed.run_origin_utc_ns,
            observed.incomplete_reason.clone(),
            observed.fatal_errors.clone(),
            observed.runtime_submission_invalid_reasons.clone(),
        );
        service.note_processing_diagnostics(observed.processing_diagnostics.clone());
        service.finalize(false);
        let response = service
            .respond(
                &hyper::Method::GET,
                "/api/results",
                &hyper::HeaderMap::new(),
            )
            .await
            .expect("distributed results route");
        assert_eq!(response.status(), hyper::StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &http_body_util::BodyExt::collect(response.into_body())
                .await
                .expect("results body")
                .to_bytes(),
        )
        .expect("results JSON");
        let fatal = &body["results"]["fatal_errors"][0];
        assert_eq!(fatal["type"], "ProfileMetricCoverageError");
        let message = fatal["message"].as_str().expect("fatal message");
        assert!(message.contains("native coverage"), "{message}");
        assert!(message.contains("REDACTED:env-sourced"), "{message}");
        assert!(!message.contains(canary), "{message}");
        let path = fatal["details"]["path"].as_str().expect("fatal path");
        assert!(path.contains("REDACTED:env-sourced"), "{path}");
        assert!(!path.contains(canary), "{path}");
        let reason = body["results"]["results"]["incomplete_reason"]
            .as_str()
            .expect("incomplete reason");
        assert!(reason.contains("REDACTED:env-sourced"), "{reason}");
        assert!(!reason.contains(canary), "{reason}");
        let export_error = body["results"]["errors"]
            .as_array()
            .expect("processing errors")
            .iter()
            .find(|error| error["type"] == "export_failed")
            .expect("export_failed remains visible");
        let message = export_error["message"].as_str().expect("export message");
        assert!(message.contains("deferred export"), "{message}");
        assert!(message.contains("REDACTED:env-sourced"), "{message}");
        assert!(!message.contains(canary), "{message}");
    }

    fn assert_protocol_roundtrip<T: serde::de::DeserializeOwned>(
        secrets: &aiperf_core::model::exchange::redact::SecretValues,
        mut value: serde_json::Value,
    ) -> serde_json::Value {
        let console_prepared =
            value.get("event").and_then(serde_json::Value::as_str) == Some("console_summary");
        super::redact_event_json_impl(secrets, &mut value, console_prepared);
        serde_json::from_value::<T>(value.clone()).expect("redacted event must strictly decode");
        value
    }

    #[test]
    fn relay_redaction_preserves_protocol_vocabulary_and_scrubs_open_maps() {
        use aiperf_core::model::report::aggregate_output::{
            RunSummaryObservation, SummaryMetricObservation, SummaryStat,
        };
        use aiperf_core::protocol::runner_v2::event::RunEventKindV2;
        use aiperf_core::protocol::runner_v2::{FailureStageV2, RunOutcomeV2, RunTerminalV2};

        let secrets = aiperf_core::model::exchange::redact::SecretValues::new([
            "failed".to_owned(),
            "run_terminal".to_owned(),
            "1".to_owned(),
            "2".to_owned(),
            "true".to_owned(),
            "status".to_owned(),
        ]);
        let terminal = RunTerminalV2 {
            protocol_version: 2,
            event: RunEventKindV2::RunTerminal,
            sequence: 1,
            benchmark_id: Some("bench".to_owned()),
            outcome: RunOutcomeV2::Failed,
            success: false,
            report_path: None,
            summary_observation: Some(RunSummaryObservation {
                metrics: std::collections::BTreeMap::from([(
                    "1".to_owned(),
                    SummaryMetricObservation {
                        unit: "ms".to_owned(),
                        stats: std::collections::BTreeMap::from([
                            (SummaryStat::Avg, 1.0),
                            (SummaryStat::P1, 2.0),
                        ]),
                    },
                )]),
                submission: None,
                dataset_provenance: Some(serde_json::json!({
                    "entries_requested": 2,
                    "enabled": true,
                    "note": "failed",
                    "1": 1
                })),
            }),
            stage: Some(FailureStageV2::Execution),
            errors: vec![aiperf_core::protocol::runner_v2::DiagnosticV2 {
                code: "export_failed".to_owned(),
                message: "failed".to_owned(),
                path: Some("failed".to_owned()),
            }],
            diagnostic_artifacts: Vec::new(),
            run_metadata: std::collections::BTreeMap::from([
                ("run_origin_utc_ns".to_owned(), "1000".to_owned()),
                ("status".to_owned(), "failed".to_owned()),
            ]),
        };
        let value = assert_protocol_roundtrip::<RunTerminalV2>(
            &secrets,
            serde_json::to_value(terminal).expect("terminal serializes"),
        );
        assert_eq!(value["event"], "run_terminal");
        assert_eq!(value["outcome"], "failed");
        assert_eq!(value["stage"], "execution");
        assert_eq!(value["sequence"], 1);
        assert_ne!(value["errors"][0]["code"], "export_failed");
        assert_ne!(value["errors"][0]["message"], "failed");
        assert_ne!(value["errors"][0]["path"], "failed");

        let metrics = value["summary_observation"]["metrics"]
            .as_object()
            .expect("summary metrics");
        assert!(!metrics.contains_key("1"));
        let metric = metrics.values().next().expect("one redacted metric");
        assert_eq!(metric["unit"], "ms");
        assert_eq!(metric["stats"]["avg"], 1.0);
        assert_eq!(metric["stats"]["p1"], 2.0);
        let provenance = &value["summary_observation"]["dataset_provenance"];
        assert!(provenance["entries_requested"].is_string());
        assert!(provenance["enabled"].is_string());
        assert!(provenance["note"].is_string());
        assert!(
            !provenance
                .as_object()
                .expect("provenance")
                .contains_key("1")
        );

        let metadata = value["run_metadata"].as_object().expect("run metadata");
        assert_eq!(metadata["run_origin_utc_ns"], "1000");
        assert!(!metadata.contains_key("status"));
        assert!(
            metadata
                .values()
                .all(|entry| entry.as_str() != Some("failed"))
        );
    }

    #[test]
    fn relay_redaction_strictly_decodes_real_event_shapes_with_short_secrets() {
        use aiperf_core::protocol::runner_v2::event::{
            AdaptiveWindowV2, ConsoleSummaryV2, ControlResultV2, GpuTelemetryV2, LiveMetricsV2,
            MemoryInventoryV2, MetricsSnapshotV2,
        };

        let secrets = aiperf_core::model::exchange::redact::SecretValues::new([
            "1".to_owned(),
            "failed".to_owned(),
            "requested_capacity".to_owned(),
            "plans_arenas".to_owned(),
            "cancel".to_owned(),
            "terminal_started".to_owned(),
            "p95".to_owned(),
            "le".to_owned(),
            "discover".to_owned(),
            "pass".to_owned(),
            "concurrency".to_owned(),
        ]);
        let coverage = serde_json::json!({
            "worker_groups_observed": 1,
            "worker_groups_expected": 1,
            "stale_worker_groups": []
        });
        let live = assert_protocol_roundtrip::<LiveMetricsV2>(
            &secrets,
            serde_json::json!({
                "protocol_version": 2,
                "event": "live_metrics",
                "sequence": 1,
                "benchmark_id": "bench",
                "scope": {"kind": "run"},
                "revision": 1,
                "observed_at_ns": 1,
                "coverage": coverage,
                "metrics": [{
                    "tag": "1", "header": "failed", "unit": "ms",
                    "avg": 1.0, "p1": 1.0, "p95": 1.0
                }]
            }),
        );
        assert_eq!(live["metrics"][0]["avg"], 1.0);
        assert_eq!(live["metrics"][0]["p1"], 1.0);
        assert_eq!(live["metrics"][0]["p95"], 1.0);
        assert_ne!(live["metrics"][0]["tag"], "1");
        assert_ne!(live["metrics"][0]["header"], "failed");

        let gpu = assert_protocol_roundtrip::<GpuTelemetryV2>(
            &secrets,
            serde_json::json!({
                "protocol_version": 2,
                "event": "gpu_telemetry",
                "sequence": 1,
                "benchmark_id": "bench",
                "revision": 1,
                "observed_at_ns": 1,
                "gpus": [{
                    "endpoint": "http://gpu.test", "gpu_index": 0,
                    "gpu_uuid": "gpu-0", "model": "test",
                    "metrics": [{
                        "tag": "1", "name": "failed", "unit": "ms",
                        "current": 1.0, "avg": 1.0, "p50": 1.0
                    }]
                }],
                "omitted_gpus": 0
            }),
        );
        assert_eq!(gpu["gpus"][0]["metrics"][0]["avg"], 1.0);
        assert_eq!(gpu["gpus"][0]["metrics"][0]["p50"], 1.0);
        assert_ne!(gpu["gpus"][0]["metrics"][0]["tag"], "1");

        let snapshot = assert_protocol_roundtrip::<MetricsSnapshotV2>(
            &secrets,
            serde_json::json!({
                "protocol_version": 2,
                "event": "metrics_snapshot",
                "sequence": 1,
                "benchmark_id": "bench",
                "scope": {"kind": "run"},
                "revision": 1,
                "observed_at_ns": 1,
                "coverage": coverage,
                "metrics": {"1": 1.0, "plain": null}
            }),
        );
        let metrics = snapshot["metrics"].as_object().expect("snapshot metrics");
        assert!(!metrics.contains_key("1"));
        assert!(metrics.values().any(|value| value == 1.0));
        assert_eq!(snapshot["metrics"]["plain"], serde_json::Value::Null);

        let memory = assert_protocol_roundtrip::<MemoryInventoryV2>(
            &secrets,
            serde_json::json!({
                "protocol_version": 2,
                "event": "memory_inventory",
                "sequence": 1,
                "benchmark_id": "bench",
                "revision": 1,
                "observed_at_ns": 1,
                "point": "on_demand",
                "coverage": {
                    "classes_present": ["plans_arenas"], "classes_absent": [],
                    "workers_expected": 0, "workers_observed": 0
                },
                "scopes": [{
                    "scope": {"kind": "root"},
                    "sampled_at_unix_ns": 1,
                    "footprint": {
                        "components": [{
                            "name": "failed", "element_bytes": 1, "elements": 1,
                            "capacity": 1, "live_bytes": 1, "accounted_bytes": 1,
                            "basis": "requested_capacity"
                        }],
                        "accounted_bytes": 1,
                        "untracked_owners": [],
                        "shared_objects": 0,
                        "overflowed": false,
                        "allocator_overhead_included": false,
                        "diagnostic_allocations_included": false
                    },
                    "process": {"status": "read_failed", "reason": "failed"},
                    "omitted_components": 0
                }],
                "omitted_scopes": 0
            }),
        );
        assert_eq!(memory["coverage"]["classes_present"][0], "plans_arenas");
        assert_eq!(
            memory["scopes"][0]["footprint"]["components"][0]["basis"],
            "requested_capacity"
        );
        assert_ne!(memory["scopes"][0]["process"]["reason"], "failed");

        let control = assert_protocol_roundtrip::<ControlResultV2>(
            &secrets,
            serde_json::json!({
                "protocol_version": 2,
                "event": "control_result",
                "sequence": 1,
                "benchmark_id": "bench",
                "command_id": "1",
                "command": {"type": "cancel"},
                "outcome": "rejected",
                "reason": "terminal_started"
            }),
        );
        assert_eq!(control["command"]["type"], "cancel");
        assert_eq!(control["reason"], "terminal_started");

        let adaptive = assert_protocol_roundtrip::<AdaptiveWindowV2>(
            &secrets,
            serde_json::json!({
                "protocol_version": 2,
                "event": "adaptive_window",
                "sequence": 1,
                "benchmark_id": "bench",
                "phase_name": "profiling",
                "iteration": 0,
                "controller_phase": "discover",
                "window_start_ns": 0,
                "window_end_ns": 1,
                "elapsed_s": 1.0,
                "control_variable": "concurrency",
                "control_value": 1.0,
                "verdict": "pass",
                "slas": [{
                    "key": "request_latency:p95:le", "metric": "request_latency",
                    "stat": "p95", "op": "le", "threshold": 1.0, "observed": 1.0
                }],
                "completed": 1,
                "errors": 0,
                "cancelled": 0
            }),
        );
        assert_eq!(adaptive["controller_phase"], "discover");
        assert_ne!(adaptive["control_variable"], "concurrency");
        assert_eq!(adaptive["verdict"], "pass");
        assert_ne!(adaptive["slas"][0]["stat"], "p95");
        assert_eq!(adaptive["slas"][0]["op"], "le");

        let mut original = aiperf_results::rich::document::Document::new();
        original.push(aiperf_results::rich::document::PrintCall::new(vec![
            aiperf_results::rich::document::DocRenderable::markup("failed"),
        ]));
        let part = ConsoleSummaryV2 {
            protocol_version: 2,
            event: aiperf_core::protocol::runner_v2::RunEventKindV2::ConsoleSummary,
            sequence: 1,
            benchmark_id: "bench".to_owned(),
            part: 0,
            parts: 1,
            document: original.to_json().expect("console JSON"),
            exports: Vec::new(),
            duration: None,
        };
        let redacted = super::redact_console_summary_parts(&secrets, &[part]);
        assert_eq!(redacted.len(), 1);
        let console = assert_protocol_roundtrip::<ConsoleSummaryV2>(
            &secrets,
            serde_json::to_value(&redacted[0]).expect("withheld console serializes"),
        );
        let document = console["document"].as_str().expect("console document");
        aiperf_results::rich::document::Document::from_json(document)
            .expect("withheld document uses the real console schema");
        assert!(document.contains("Console summary withheld"));

        let mut malformed = serde_json::json!({
            "event": "console_summary",
            "document": {"1": 1},
            "unexpected": true,
            "1": 1
        });
        super::redact_event_json(&secrets, &mut malformed);
        assert!(
            !malformed
                .as_object()
                .expect("frame object")
                .contains_key("1")
        );
        let document = malformed["document"].as_object().expect("document object");
        assert!(!document.contains_key("1"));
        assert!(document.values().all(|value| !value.is_number()));

        let mut unknown = serde_json::json!({"event": "future_event", "1": 1});
        super::redact_event_json(&secrets, &mut unknown);
        let unknown = unknown.as_object().expect("unknown event object");
        assert!(!unknown.contains_key("1"));
        assert!(unknown.values().all(|value| !value.is_number()));
    }

    #[test]
    fn console_redaction_reassembles_before_a_bounded_fail_closed_fallback() {
        use aiperf_core::protocol::runner_v2::event::{
            CONSOLE_SUMMARY_PART_BYTES, ConsoleDurationV2, ConsoleExportV2, ConsoleSummaryV2,
        };
        use aiperf_results::rich::document::{DocRenderable, Document, PrintCall};

        const SECRET: &str = "BOUNDARY_SECRET";
        let mut padding = CONSOLE_SUMMARY_PART_BYTES;
        let (document, json) = loop {
            let mut document = Document::new();
            document.push(PrintCall::new(vec![DocRenderable::markup(format!(
                "{}{}{}",
                "x".repeat(padding),
                SECRET,
                "y"
            ))]));
            let json = document.to_json().expect("console JSON");
            let position = json.find(SECRET).expect("secret in document");
            let target = CONSOLE_SUMMARY_PART_BYTES - 2;
            if position == target {
                break (document, json);
            }
            padding = padding.saturating_sub(position.saturating_sub(target));
        };
        let parts: Vec<ConsoleSummaryV2> =
            aiperf_core::protocol::runner_v2::console_summary_parts(&json)
                .into_iter()
                .enumerate()
                .map(|(index, document)| ConsoleSummaryV2 {
                    protocol_version: 2,
                    event: aiperf_core::protocol::runner_v2::RunEventKindV2::ConsoleSummary,
                    sequence: index as u64 + 1,
                    benchmark_id: "bench".to_owned(),
                    part: index as u32,
                    parts: 2,
                    document: document.to_owned(),
                    exports: if index == 1 {
                        vec![ConsoleExportV2 {
                            label: "console".to_owned(),
                            file_name: "console.txt".to_owned(),
                        }]
                    } else {
                        Vec::new()
                    },
                    duration: (index == 1).then_some(ConsoleDurationV2 {
                        value: 1.0,
                        unit: "s".to_owned(),
                    }),
                })
                .collect();
        assert_eq!(parts.len(), 2);
        assert!(parts[0].document.ends_with("BO"));
        assert!(parts[1].document.starts_with("UNDARY_SECRET"));

        let no_match = super::redact_console_summary_parts(
            &aiperf_core::model::exchange::redact::SecretValues::new(["NOT_PRESENT".to_owned()]),
            &parts,
        );
        assert_eq!(
            no_match
                .iter()
                .map(|part| part.document.as_str())
                .collect::<String>(),
            json
        );

        let withheld = super::redact_console_summary_parts(
            &aiperf_core::model::exchange::redact::SecretValues::new([SECRET.to_owned()]),
            &parts,
        );
        assert_eq!(withheld.len(), 1);
        assert_eq!(withheld[0].sequence, parts[0].sequence);
        assert_eq!(withheld[0].exports, parts[1].exports);
        assert_eq!(withheld[0].duration, parts[1].duration);
        Document::from_json(&withheld[0].document).expect("withheld document decodes");
        let mut assembler = crate::summary::ConsoleSummaryAssembler::default();
        for part in withheld {
            assembler.accept(part).expect("withheld part assembles");
        }
        assert!(assembler.finish().is_some());

        let mut token_document = Document::new();
        let mut print = PrintCall::new(vec![DocRenderable::markup("secret ’")]);
        print.width = Some(1);
        print.crop = true;
        print.new_line_start = false;
        token_document.push(print);
        let escaped_apostrophe = format!("{}u2019", char::from(92));
        let token_document_json = token_document
            .to_json()
            .expect("token document JSON")
            .replace('’', &escaped_apostrophe);
        Document::from_json(&token_document_json)
            .expect("token-match control must be a valid document");
        for secret in [
            "secret",
            "schema",
            "1",
            "true",
            "false",
            "null",
            "’",
            &escaped_apostrophe,
        ] {
            let part = ConsoleSummaryV2 {
                protocol_version: 2,
                event: aiperf_core::protocol::runner_v2::RunEventKindV2::ConsoleSummary,
                sequence: 1,
                benchmark_id: "bench".to_owned(),
                part: 0,
                parts: 1,
                document: token_document_json.clone(),
                exports: Vec::new(),
                duration: None,
            };
            let withheld = super::redact_console_summary_parts(
                &aiperf_core::model::exchange::redact::SecretValues::new([secret.to_owned()]),
                &[part],
            );
            assert_eq!(withheld.len(), 1, "secret form must be withheld");
            assert!(
                withheld[0].document.contains("Console summary withheld"),
                "secret form must produce the explicit notice"
            );
            Document::from_json(&withheld[0].document).expect("withheld document decodes");
        }

        let mut reversed = parts.clone();
        reversed.reverse();
        assert_eq!(
            super::redact_console_summary_parts(
                &aiperf_core::model::exchange::redact::SecretValues::default(),
                &reversed,
            )
            .len(),
            1
        );
        assert_eq!(
            super::redact_console_summary_parts(
                &aiperf_core::model::exchange::redact::SecretValues::default(),
                &parts[..1],
            )
            .len(),
            1
        );

        let secrets = aiperf_core::model::exchange::redact::SecretValues::new([SECRET.to_owned()]);
        let mut bounded = super::ConsoleRelayState::default();
        assert!(bounded.accept(parts[0].clone(), &secrets).is_empty());
        assert_eq!(bounded.parts.len(), 1);
        assert_eq!(bounded.accept(parts[0].clone(), &secrets).len(), 1);
        assert!(bounded.closed);
        assert!(bounded.parts.is_empty());
        assert!(bounded.accept(parts[0].clone(), &secrets).is_empty());
        let overflow = ConsoleSummaryV2 {
            part: u32::MAX,
            parts: u32::MAX,
            ..parts[0].clone()
        };
        let mut overflow_state = super::ConsoleRelayState::default();
        assert_eq!(overflow_state.accept(overflow, &secrets).len(), 1);
        assert!(overflow_state.closed);
        drop(document);
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn console_redaction_flushes_withheld_before_terminal_and_at_eof() {
        use aiperf_core::protocol::runner_v2::event::ConsoleSummaryV2;

        let part = ConsoleSummaryV2 {
            protocol_version: 2,
            event: aiperf_core::protocol::runner_v2::RunEventKindV2::ConsoleSummary,
            sequence: 1,
            benchmark_id: "bench".to_owned(),
            part: 0,
            parts: 2,
            document: "{\"unterminated\":".to_owned(),
            exports: Vec::new(),
            duration: None,
        };
        let secrets =
            aiperf_core::model::exchange::redact::SecretValues::new(["BOUNDARY_SECRET".to_owned()]);
        let stream = format!(
            "{}\n{}",
            serde_json::to_string(&part).expect("part JSON"),
            failed_terminal_frame(2, serde_json::json!([]))
        );
        let mut relay = Vec::new();
        super::observe_execution_events(
            stream.as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &RecordingObservation::default(),
            Some(&mut relay),
            None,
            &secrets,
        );
        let lines: Vec<serde_json::Value> = String::from_utf8(relay)
            .expect("relay UTF-8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("relay JSON"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["event"], "console_summary");
        assert_eq!(lines[0]["parts"], 1);
        assert!(
            lines[0]["document"]
                .as_str()
                .is_some_and(|document| document.contains("Console summary incomplete"))
        );
        assert_eq!(lines[1]["event"], "run_terminal");

        let mut relay = Vec::new();
        super::observe_execution_events(
            format!("{}\n", serde_json::to_string(&part).expect("part JSON")).as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &RecordingObservation::default(),
            Some(&mut relay),
            None,
            &secrets,
        );
        let lines: Vec<serde_json::Value> = String::from_utf8(relay)
            .expect("relay UTF-8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("relay JSON"))
            .collect();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["event"], "console_summary");

        let final_part = ConsoleSummaryV2 {
            sequence: 3,
            part: 1,
            document: "tail".to_owned(),
            ..part.clone()
        };
        let live = serde_json::json!({
            "protocol_version": 2,
            "event": "live_metrics",
            "sequence": 2,
            "benchmark_id": "bench",
            "scope": {"kind": "run"},
            "revision": 1,
            "observed_at_ns": 1,
            "coverage": {
                "worker_groups_observed": 1,
                "worker_groups_expected": 1,
                "stale_worker_groups": []
            },
            "metrics": []
        });
        let stream = format!(
            "{}\n{}\n{}",
            serde_json::to_string(&part).expect("part JSON"),
            serde_json::to_string(&live).expect("live JSON"),
            serde_json::to_string(&final_part).expect("final part JSON")
        );
        let mut relay = Vec::new();
        super::observe_execution_events(
            stream.as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &RecordingObservation::default(),
            Some(&mut relay),
            None,
            &secrets,
        );
        let lines: Vec<serde_json::Value> = String::from_utf8(relay)
            .expect("relay UTF-8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("relay JSON"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["event"], "console_summary");
        assert_eq!(lines[0]["sequence"], 1);
        assert_eq!(lines[1]["event"], "live_metrics");
        assert_eq!(lines[1]["sequence"], 2);
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn console_redaction_preserves_run_started_multipart_terminal_streams() {
        use aiperf_core::protocol::runner_v2::event::ConsoleSummaryV2;
        use aiperf_results::rich::document::{DocRenderable, Document, PrintCall};

        let mut document = Document::new();
        document.push(PrintCall::new(vec![DocRenderable::markup("plain")]));
        let json = document.to_json().expect("console JSON");
        let split = json.len() / 2;
        let parts: Vec<ConsoleSummaryV2> = [&json[..split], &json[split..]]
            .into_iter()
            .enumerate()
            .map(|(index, document)| ConsoleSummaryV2 {
                protocol_version: 2,
                event: aiperf_core::protocol::runner_v2::RunEventKindV2::ConsoleSummary,
                sequence: index as u64 + 2,
                benchmark_id: "bench".to_owned(),
                part: index as u32,
                parts: 2,
                document: document.to_owned(),
                exports: Vec::new(),
                duration: None,
            })
            .collect();
        for secret in ["NOT_PRESENT", "1"] {
            let stream = format!(
                "{}\n{}\n{}\n{}",
                String::from_utf8_lossy(RUN_STARTED_FRAME),
                serde_json::to_string(&parts[0]).expect("part zero JSON"),
                serde_json::to_string(&parts[1]).expect("part one JSON"),
                failed_terminal_frame(4, serde_json::json!([]))
            );
            let mut relay = Vec::new();
            super::observe_execution_events(
                stream.as_bytes(),
                "bench",
                &std::sync::atomic::AtomicBool::new(false),
                &RecordingObservation::default(),
                Some(&mut relay),
                None,
                &aiperf_core::model::exchange::redact::SecretValues::new([secret.to_owned()]),
            );
            let lines: Vec<serde_json::Value> = String::from_utf8(relay)
                .expect("relay UTF-8")
                .lines()
                .map(|line| serde_json::from_str(line).expect("relay JSON"))
                .collect();
            assert_eq!(lines[0]["event"], "run_started");
            assert_eq!(lines.last().expect("terminal")["event"], "run_terminal");
            let console: Vec<_> = lines
                .iter()
                .filter(|line| line["event"] == "console_summary")
                .collect();
            assert_eq!(console.len(), if secret == "1" { 1 } else { 2 });
            if secret == "1" {
                assert!(
                    console[0]["document"]
                        .as_str()
                        .is_some_and(|document| document.contains("Console summary withheld"))
                );
            } else {
                assert_eq!(
                    console
                        .iter()
                        .map(|line| line["document"].as_str().expect("document"))
                        .collect::<String>(),
                    json
                );
            }
            let sequences: Vec<u64> = lines
                .iter()
                .map(|line| line["sequence"].as_u64().expect("sequence"))
                .collect();
            assert!(sequences.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    #[tokio::test]
    async fn failed_terminal_runtime_metadata_is_secret_scrubbed_in_distributed_results() {
        assert_failed_terminal_secret_scrubbing(
            aiperf_core::model::exchange::redact::SecretValues::new([
                "FAKE-RESULTS-CANARY".to_owned()
            ]),
            "FAKE-RESULTS-CANARY",
        )
        .await;
        assert_failed_terminal_secret_scrubbing(
            aiperf_core::model::exchange::redact::SecretValues::new([
                "failed".to_owned(),
                "run_terminal".to_owned(),
            ]),
            "failed",
        )
        .await;
    }

    fn bare_controller_run_with_redacted_control_path() -> aiperf_core::config::model::BenchmarkRun
    {
        let mut endpoint = aiperf_core::config::model::endpoint::Endpoint::materialized(
            "chat",
            vec!["http://llm.test:8000".to_owned()],
        );
        endpoint.path = Some("/v1/<redacted>?mode=profile&mode=exact%20bytes".to_owned());
        aiperf_core::config::model::BenchmarkRun {
            benchmark_id: "bare-control-path".into(),
            artifact_dir: "/tmp/bare-control-path".into(),
            cfg: aiperf_core::config::model::BenchmarkConfig {
                endpoint: Some(endpoint),
                ..Default::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: Some(42),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        }
    }

    #[test]
    fn bare_controller_run_restores_exact_control_path_before_validation() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::bare_controller_run_restores_exact_control_path_before_validation"
            ),
            &[
                ("AIPERF_INJECTED_API_KEY", None),
                ("OPENAI_API_KEY", None),
                ("AIPERF_INJECTED_HEADERS", None),
                ("AIPERF_INJECTED_ENDPOINT_URLS", None),
                ("AIPERF_INJECTED_PROXY_URL", None),
                ("AIPERF_INJECTED_DATASET_URLS", None),
                (
                    "AIPERF_INJECTED_SECRET_SLOTS",
                    Some(
                        r#"{"/cfg/endpoint/path":"/v1/controller-path-canary?mode=profile&mode=exact%20bytes"}"#,
                    ),
                ),
            ],
        ) {
            return;
        }
        let bytes = serde_json::to_vec(&bare_controller_run_with_redacted_control_path())
            .expect("serialize redacted bare run");
        let decoded = super::decode_controller_run(&bytes)
            .expect("exact private control-path slot is restored before validation");
        let path = "/v1/controller-path-canary?mode=profile&mode=exact%20bytes";
        #[cfg(any(unix, feature = "distributed"))]
        {
            let exact: std::collections::BTreeMap<String, String> = serde_json::from_slice(
                &decoded
                    .independently_injected_slots
                    .encode_private()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                exact["/cfg/endpoint/path"], path,
                "the parent must retain only successfully consumed independent exact slots"
            );
        }
        assert_eq!(
            decoded
                .run
                .cfg
                .endpoint
                .as_ref()
                .and_then(|endpoint| endpoint.path.as_deref()),
            Some(path),
            "control-path and query bytes must remain exact"
        );
        assert!(
            decoded
                .slots
                .secret_values()
                .redact_text(path)
                .contains("REDACTED:env-sourced"),
            "the restored control path must remain in the secret inventory"
        );
    }

    #[test]
    fn bare_controller_run_refuses_missing_exact_control_path_slot() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::bare_controller_run_refuses_missing_exact_control_path_slot"
            ),
            &[
                ("AIPERF_INJECTED_API_KEY", None),
                ("OPENAI_API_KEY", None),
                ("AIPERF_INJECTED_HEADERS", None),
                ("AIPERF_INJECTED_ENDPOINT_URLS", None),
                ("AIPERF_INJECTED_PROXY_URL", None),
                ("AIPERF_INJECTED_DATASET_URLS", None),
                ("AIPERF_INJECTED_SECRET_SLOTS", None),
            ],
        ) {
            return;
        }
        let bytes = serde_json::to_vec(&bare_controller_run_with_redacted_control_path())
            .expect("serialize redacted bare run");
        let error = super::decode_controller_run(&bytes)
            .err()
            .expect("a redacted control path without its exact private slot must fail closed");
        assert!(matches!(
            error.downcast_ref::<aiperf_core::protocol::controller::join::JoinRejection>(),
            Some(aiperf_core::protocol::controller::join::JoinRejection::SecretSlots)
        ));
    }

    fn bare_run_with_redacted_header(name: &str) -> aiperf_core::config::model::run::BenchmarkRun {
        let mut endpoint = aiperf_core::config::model::endpoint::Endpoint::materialized(
            "chat",
            vec!["http://llm.test:8000".to_owned()],
        );
        endpoint.api_key = Some("FAKE-RESULTS-CANARY".to_owned());
        endpoint.headers.insert(
            name.to_owned(),
            aiperf_core::model::exchange::redact::REDACTED_VALUE.to_owned(),
        );
        aiperf_core::config::model::run::BenchmarkRun {
            benchmark_id: "bare-secret-inventory".into(),
            artifact_dir: "/tmp/bare-secret-inventory".into(),
            cfg: aiperf_core::config::model::BenchmarkConfig {
                endpoint: Some(endpoint),
                ..Default::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: Some(42),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        }
    }

    #[cfg(feature = "distributed")]
    #[tokio::test]
    async fn bare_controller_run_secret_inventory_covers_all_terminal_surfaces() {
        assert_bare_controller_header_inventory(
            concat!(
                module_path!(),
                "::bare_controller_run_secret_inventory_covers_all_terminal_surfaces"
            ),
            "X-Benign",
            "FAKE-BENIGN-HEADER-CANARY",
        )
        .await;
    }

    #[cfg(feature = "distributed")]
    #[tokio::test]
    async fn bare_controller_sensitive_api_key_header_inventory_covers_terminal_surfaces() {
        assert_bare_controller_header_inventory(
            concat!(
                module_path!(),
                "::bare_controller_sensitive_api_key_header_inventory_covers_terminal_surfaces"
            ),
            "X-Api-Key",
            "FAKE-SENSITIVE-HEADER-CANARY",
        )
        .await;
    }

    #[cfg(not(feature = "distributed"))]
    #[tokio::test]
    async fn bare_controller_sensitive_api_key_header_inventory_covers_terminal_surfaces() {
        assert_bare_controller_header_inventory(
            concat!(
                module_path!(),
                "::bare_controller_sensitive_api_key_header_inventory_covers_terminal_surfaces"
            ),
            "X-Api-Key",
            "FAKE-SENSITIVE-HEADER-CANARY",
        )
        .await;
    }

    async fn assert_bare_controller_header_inventory(
        test_name: &str,
        name: &str,
        header_canary: &str,
    ) {
        const CANARY: &str = "FAKE-RESULTS-CANARY";
        // Benign-header provenance exists only when the value came from the
        // Secret-backed transport: the mounted run carries the `<redacted>`
        // marker and the pod's environment supplies the value. The injected
        // environment is process-global, so this runs in an isolated child.
        if crate::isolation::ran_in_child(
            test_name,
            &[
                (
                    aiperf_engine::distributed::endpoint_credentials::INJECTED_HEADERS,
                    Some(format!(r#"{{"{name}":"{header_canary}"}}"#).as_str()),
                ),
                ("AIPERF_INJECTED_API_KEY", None),
                ("AIPERF_INJECTED_SECRET_SLOTS", None),
                ("AIPERF_INJECTED_ENDPOINT_URLS", None),
                ("AIPERF_INJECTED_PROXY_URL", None),
                ("AIPERF_INJECTED_DATASET_URLS", None),
                ("OPENAI_API_KEY", None),
            ],
        ) {
            return;
        }
        let run = bare_run_with_redacted_header(name);
        // The decode restores exactly the injected header value and nothing
        // else, so the expected form differs from the authored marker only
        // there.
        let mut restored_expected = run.clone();
        restored_expected
            .cfg
            .endpoint
            .as_mut()
            .expect("endpoint")
            .headers
            .insert(name.to_owned(), header_canary.to_owned());
        let before = serde_json::to_value(&restored_expected).expect("encode restored bare run");
        let decoded =
            super::decode_controller_run(&serde_json::to_vec(&run).expect("serialize bare run"))
                .expect("bare controller run with literal credentials");
        assert_eq!(
            serde_json::to_value(&decoded.run).expect("encode decoded bare run"),
            before,
            "decode must restore the injected header and change nothing else"
        );
        assert_eq!(
            decoded.run.cfg.endpoint.as_ref().expect("endpoint").headers[name],
            header_canary,
            "the injected benign header value must reach the decoded run"
        );
        assert!(
            decoded
                .slots
                .secret_values()
                .redact_text(CANARY)
                .contains("REDACTED:env-sourced"),
            "bare-run slots must include the literal API key"
        );
        assert!(
            decoded
                .slots
                .secret_values()
                .redact_text(header_canary)
                .contains("REDACTED:env-sourced"),
            "restored benign-header provenance must remain in the inventory"
        );
        let (projection, _) =
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform_with_inventory(
                &decoded.run,
                &decoded.slots.secret_values(),
                &std::collections::BTreeSet::new(),
            )
            .expect("project restored bare run");
        let encoded = aiperf_core::protocol::controller::encode_controller_projection(&projection)
            .expect("encode restored projection");
        let text = encoded;
        assert!(!text.contains(CANARY));
        assert!(!text.contains(header_canary));
        assert_failed_terminal_secret_scrubbing(decoded.slots.secret_values(), header_canary).await;
        assert_failed_terminal_secret_scrubbing(decoded.slots.secret_values(), CANARY).await;
    }

    #[tokio::test]
    async fn bare_controller_short_injected_header_does_not_reject_healthy_run() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::bare_controller_short_injected_header_does_not_reject_healthy_run"
            ),
            &[
                (
                    aiperf_engine::distributed::endpoint_credentials::INJECTED_HEADERS,
                    Some(r#"{"X-Short":"1"}"#),
                ),
                ("AIPERF_INJECTED_API_KEY", None),
                ("AIPERF_INJECTED_SECRET_SLOTS", None),
                ("AIPERF_INJECTED_ENDPOINT_URLS", None),
                ("AIPERF_INJECTED_PROXY_URL", None),
                ("AIPERF_INJECTED_DATASET_URLS", None),
                ("OPENAI_API_KEY", None),
            ],
        ) {
            return;
        }
        let run = bare_run_with_redacted_header("X-Short");
        let decoded =
            super::decode_controller_run(&serde_json::to_vec(&run).expect("serialize bare run"))
                .expect("a one-character Secret value must not reject ordinary JSON content");
        assert_eq!(
            decoded.run.cfg.endpoint.as_ref().expect("endpoint").headers["X-Short"],
            "1"
        );
        assert!(
            decoded.slots.secret_values().contains_exact_text("1"),
            "the short value remains redaction provenance"
        );
        let mut expected = run.clone();
        expected
            .cfg
            .endpoint
            .as_mut()
            .expect("endpoint")
            .headers
            .insert("X-Short".to_owned(), "1".to_owned());
        assert_eq!(
            serde_json::to_value(decoded.run).expect("encode decoded run"),
            serde_json::to_value(expected).expect("encode expected run")
        );
        assert_failed_terminal_secret_scrubbing(decoded.slots.secret_values(), "1").await;

        let mut repeated = run;
        repeated.cfg.input_config_fields = Some(std::collections::BTreeSet::from([
            "FAKE-RESULTS-CANARY".to_owned(),
        ]));
        assert!(
            super::decode_controller_run(
                &serde_json::to_vec(&repeated).expect("serialize repeated-secret run")
            )
            .is_err(),
            "the pre-existing input-config credential guard must remain closed"
        );
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_results_semantics_follow_launcher_topology() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::controller_results_semantics_follow_launcher_topology"
            ),
            &[
                ("AIPERF_DISTRIBUTED_LAUNCHER", Some("slurm")),
                ("AIPERF_COMPRESSION_GZIP_LEVEL", Some("6")),
                ("AIPERF_COMPRESSION_ZSTD_LEVEL", Some("3")),
                ("AIPERF_COMPRESSION_CHUNK_SIZE", Some("65536")),
            ],
        ) {
            return;
        }
        let directory = tempfile::tempdir().expect("artifact directory");
        let run = aiperf_core::config::model::run::BenchmarkRun {
            benchmark_id: "launcher-results".into(),
            artifact_dir: directory.path().to_owned(),
            cfg: Default::default(),
            cli_command: None,
            label: String::new(),
            random_seed: Some(42),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        };
        let local = super::controller_results_service(&run).expect("local results");
        local.finalize(false);
        assert_eq!(
            local.status_at(0).expect("local missing report")["status"],
            "incomplete"
        );
        // SAFETY: this test runs in its own child process.
        unsafe {
            std::env::set_var(
                aiperf_engine::kernel::worker_group_launcher::DISTRIBUTED_LAUNCHER_ENV,
                "k8s",
            );
        }
        let kubernetes = super::controller_results_service(&run).expect("Kubernetes results");
        kubernetes.finalize(false);
        kubernetes.set_completed_at_ns_for_test(0);
        assert_eq!(
            kubernetes.status_at(0).expect("Kubernetes late result")["status"],
            "running"
        );
        assert_eq!(
            kubernetes
                .status_at(10_000_000_001)
                .expect("expired late result")["status"],
            "incomplete"
        );
    }

    #[test]
    fn relay_redaction_scrubs_malformed_known_event_scalars_before_publication() {
        const SECRET: &str = "RELAY_NEGATIVE_CANARY";
        let secrets = aiperf_core::model::exchange::redact::SecretValues::new([SECRET.to_owned()]);
        for kind in [
            "run_started",
            "phase_state",
            "phase_progress",
            "metrics_snapshot",
            "live_metrics",
            "worker_status",
            "gpu_telemetry",
            "adaptive_window",
            "console_summary",
            "control_result",
            "memory_inventory",
            "run_terminal",
        ] {
            let frame = serde_json::json!({
                "protocol_version": 2, "event": kind, "sequence": 1,
                "benchmark_id": "bench", "status": SECRET, "code": SECRET,
                "unexpected": {"state": SECRET, "classes_present": [SECRET]}
            });
            let stream = format!("{frame}\n");
            let mut relay = Vec::new();
            super::observe_execution_events(
                stream.as_bytes(),
                "bench",
                &std::sync::atomic::AtomicBool::new(false),
                &RecordingObservation::default(),
                Some(&mut relay),
                None,
                &secrets,
            );
            let raw = String::from_utf8(relay).expect("relay UTF-8");
            assert_eq!(raw.lines().count(), 1, "malformed frame remains visible");
            assert!(!raw.contains(SECRET), "{kind} leaked a malformed scalar");
            serde_json::from_str::<serde_json::Value>(raw.trim()).expect("relay JSON");
        }

        // Start with a complete DTO too: a known tag and otherwise-valid
        // payload must not grant exemptions to an additional scalar field.
        let mut frame = serde_json::json!({
            "protocol_version": 2, "event": "run_terminal", "sequence": 1,
            "benchmark_id": "bench", "success": false, "outcome": "failed"
        });
        serde_json::from_value::<aiperf_core::protocol::runner_v2::RunTerminalV2>(frame.clone())
            .expect("baseline terminal strictly decodes");
        frame["status"] = SECRET.into();
        frame["code"] = SECRET.into();
        let mut relay = Vec::new();
        super::observe_execution_events(
            format!("{frame}\n").as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &RecordingObservation::default(),
            Some(&mut relay),
            None,
            &secrets,
        );
        assert!(
            !String::from_utf8(relay)
                .expect("relay UTF-8")
                .contains(SECRET)
        );
    }

    #[test]
    fn relay_redaction_rejects_extra_members_on_nested_tagged_unit_arms() {
        let frames = [
            serde_json::json!({
                "protocol_version": 2, "event": "metrics_snapshot", "sequence": 1,
                "benchmark_id": "bench", "scope": {"kind": "run", "status": "RELAY_NEGATIVE_CANARY"},
                "revision": 1, "observed_at_ns": 1,
                "coverage": {"worker_groups_observed": 1, "worker_groups_expected": 1, "stale_worker_groups": []},
                "metrics": {}
            }),
            serde_json::json!({
                "protocol_version": 2, "event": "control_result", "sequence": 1,
                "benchmark_id": "bench", "command_id": "control-1", "outcome": "accepted",
                "command": {"type": "cancel", "status": "RELAY_NEGATIVE_CANARY"}
            }),
        ];
        for frame in frames {
            let mut relay = Vec::new();
            super::observe_execution_events(
                format!("{frame}\n").as_bytes(),
                "bench",
                &std::sync::atomic::AtomicBool::new(false),
                &RecordingObservation::default(),
                Some(&mut relay),
                None,
                &aiperf_core::model::exchange::redact::SecretValues::new([
                    "RELAY_NEGATIVE_CANARY".to_owned()
                ]),
            );
            let raw = String::from_utf8(relay).expect("relay UTF-8");
            assert_eq!(raw.lines().count(), 1);
            assert!(!raw.contains("RELAY_NEGATIVE_CANARY"));
        }
    }

    #[test]
    fn relay_redaction_binds_metadata_and_metric_authority_to_exact_dto_paths() {
        let metrics: serde_json::Map<String, serde_json::Value> = [
            "dataset_provenance",
            "run_metadata",
            "metrics",
            "summary_observation",
            "status",
            "1",
        ]
        .into_iter()
        .map(|name| {
            (
                name.to_owned(),
                serde_json::json!({
                    "unit": "ms", "stats": {"avg": 1.0}
                }),
            )
        })
        .collect();
        let frame = serde_json::json!({
            "protocol_version": 2, "event": "run_terminal", "sequence": 1,
            "benchmark_id": "bench", "success": false, "outcome": "failed",
            "run_metadata": {"run_origin_utc_ns": "1000"},
            "summary_observation": {
                "metrics": metrics,
                "dataset_provenance": {"run_metadata": {"run_origin_utc_ns": "123456789"}}
            }
        });
        serde_json::from_value::<aiperf_core::protocol::runner_v2::RunTerminalV2>(frame.clone())
            .expect("path-confusion control is a valid terminal");
        let mut relay = Vec::new();
        super::observe_execution_events(
            format!("{frame}\n").as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &RecordingObservation::default(),
            Some(&mut relay),
            None,
            &aiperf_core::model::exchange::redact::SecretValues::new([
                "1".to_owned(),
                "123456789".to_owned(),
            ]),
        );
        let raw = String::from_utf8(relay).expect("relay UTF-8");
        assert!(!raw.contains("123456789"));
        let terminal: aiperf_core::protocol::runner_v2::RunTerminalV2 =
            serde_json::from_str(raw.trim()).expect("all typed metric values remain numeric");
        assert_eq!(terminal.run_metadata["run_origin_utc_ns"], "1000");
        let metrics = terminal.summary_observation.expect("summary").metrics;
        assert_eq!(metrics.len(), 6);
        assert!(!metrics.contains_key("1"));
        assert!(metrics.values().all(|metric| metric.stats
            [&aiperf_core::model::report::aggregate_output::SummaryStat::Avg]
            == 1.0));
    }

    #[test]
    fn relay_redaction_scrubs_open_strings_in_complete_terminal_dtos() {
        const SECRET: &str = "RELAY_NEGATIVE_CANARY";
        let frame = serde_json::json!({
            "protocol_version": 2, "event": "run_terminal", "sequence": 1,
            "benchmark_id": "bench", "success": false, "outcome": "failed",
            "errors": [{"code": SECRET, "message": "ordinary"}],
            "diagnostic_artifacts": [{
                "kind": SECRET, "relative_path": "diagnostic.json", "content_hash": SECRET
            }],
            "run_metadata": {"run_origin_utc_ns": SECRET}
        });
        serde_json::from_value::<aiperf_core::protocol::runner_v2::RunTerminalV2>(frame.clone())
            .expect("negative control is a complete valid terminal");
        let mut relay = Vec::new();
        super::observe_execution_events(
            format!("{frame}\n").as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &RecordingObservation::default(),
            Some(&mut relay),
            None,
            &aiperf_core::model::exchange::redact::SecretValues::new([SECRET.to_owned()]),
        );
        let raw = String::from_utf8(relay).expect("relay UTF-8");
        assert!(!raw.contains(SECRET));
        serde_json::from_str::<aiperf_core::protocol::runner_v2::RunTerminalV2>(raw.trim())
            .expect("redaction preserves the terminal DTO shape");
    }

    #[test]
    fn relay_withholds_malformed_and_duplicate_json_with_escaped_credentials() {
        let escaped = format!("{}u0052ELAY_NEGATIVE_CANARY", char::from(92));
        for frame in [
            format!(r#"{{"event":"run_terminal","note":"{escaped}","event":"run_terminal"}}"#),
            format!(r#"{{"event":"run_terminal","note":"{escaped}","unfinished":"#),
        ] {
            assert!(
                !frame.contains("RELAY_NEGATIVE_CANARY"),
                "control must use escaped bytes"
            );
            let mut relay = Vec::new();
            super::observe_execution_events(
                format!("{frame}\n").as_bytes(),
                "bench",
                &std::sync::atomic::AtomicBool::new(false),
                &RecordingObservation::default(),
                Some(&mut relay),
                None,
                &aiperf_core::model::exchange::redact::SecretValues::new([
                    "RELAY_NEGATIVE_CANARY".to_owned()
                ]),
            );
            let raw = String::from_utf8(relay).expect("relay UTF-8");
            assert_eq!(raw.lines().count(), 1);
            assert!(!raw.contains("NEGATIVE_CANARY"));
            let notice: serde_json::Value = serde_json::from_str(raw.trim()).expect("notice JSON");
            assert!(
                notice["relay_notice"]
                    .as_str()
                    .is_some_and(|text| text.contains("withheld"))
            );
        }
    }

    #[test]
    fn console_redaction_labels_malformed_documents_incomplete_without_credential_claim() {
        use aiperf_core::protocol::runner_v2::{ConsoleSummaryV2, RunEventKindV2};
        let secrets = aiperf_core::model::exchange::redact::SecretValues::new([
            "RELAY_NEGATIVE_CANARY".to_owned(),
        ]);
        for document in ["{\"unterminated\":", "{}", "{\"a\":1,\"a\":2}"] {
            let part = ConsoleSummaryV2 {
                protocol_version: 2,
                event: RunEventKindV2::ConsoleSummary,
                sequence: 1,
                benchmark_id: "bench".to_owned(),
                part: 0,
                parts: 1,
                document: document.to_owned(),
                exports: Vec::new(),
                duration: None,
            };
            let mut relay = Vec::new();
            super::observe_execution_events(
                format!("{}\n", serde_json::to_string(&part).expect("console JSON")).as_bytes(),
                "bench",
                &std::sync::atomic::AtomicBool::new(false),
                &RecordingObservation::default(),
                Some(&mut relay),
                None,
                &secrets,
            );
            let raw = String::from_utf8(relay).expect("relay UTF-8");
            assert_eq!(raw.lines().count(), 1);
            assert!(raw.contains("Console summary incomplete"));
            assert!(!raw.contains("matched credential inventory"));
            let relayed: ConsoleSummaryV2 = serde_json::from_str(raw.trim()).expect("console DTO");
            aiperf_results::rich::document::Document::from_json(&relayed.document)
                .expect("incomplete notice is a valid document");
        }
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn relay_preserves_multiple_frames_and_benign_prose() {
        let stream = concat!(
            "{\"protocol_version\":2,\"sequence\":1,\"event\":\"run_started\"}\n",
            "{\"protocol_version\":2,\"sequence\":2,\"event\":\"run_terminal\",\"success\":true,\"outcome\":\"succeeded\",\"errors\":[{\"code\":\"ok\",\"message\":\"ordinary completed\"}]}\n",
        );
        let mut relay = Vec::new();
        super::observe_execution_events(
            stream.as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &RecordingObservation::default(),
            Some(&mut relay),
            None,
            &Default::default(),
        );
        let text = String::from_utf8(relay).expect("benign relay JSONL");
        let frames = text
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("benign frame"))
            .collect::<Vec<_>>();
        assert_eq!(
            frames.len(),
            2,
            "independent frames retain their boundaries"
        );
        assert_eq!(frames[0]["event"], "run_started");
        assert_eq!(frames[1]["event"], "run_terminal");
        assert_eq!(frames[1]["errors"][0]["message"], "ordinary completed");
    }

    #[cfg(not(feature = "distributed"))]
    #[test]
    fn non_distributed_terminal_uses_structural_redaction_without_secret_inventory() {
        let stream = concat!(
            "{\"protocol_version\":2,\"sequence\":1,\"event\":\"run_terminal\",\"success\":false,\"outcome\":\"failed\",\"stage\":\"execution\",\"errors\":[",
            "{\"code\":\"export_failed\",\"message\":\"primary exporter(s) also failed: apiKey=FAKE-RESULTS-CANARY\"}",
            "]}\n",
        );
        let recorder = RecordingObservation::default();
        super::observe_execution_events(
            stream.as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            None,
            None,
            &Default::default(),
        );
        let diagnostics = recorder
            .processing_diagnostics
            .lock()
            .expect("recorder mutex")
            .clone();
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(
            diagnostics[0].message,
            "primary exporter(s) also failed: apiKey=<redacted>"
        );
        assert!(!diagnostics[0].message.contains("FAKE-RESULTS-CANARY"));
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_event_observation_admits_a_coalescing_sequence_gap_without_loss() {
        // Protocol v2 coalesces live views, so a producer may skip a sequence
        // value (here 2) between emitted events. A gap alone is not proof of
        // missed lifecycle, so admission continues and reports no loss.
        let mut stream = Vec::new();
        stream.extend_from_slice(RUN_STARTED_FRAME);
        stream.push(b'\n');
        stream.extend_from_slice(&phase_progress_frame(3));
        stream.push(b'\n');
        stream.extend_from_slice(
            br#"{"protocol_version":2,"event":"run_terminal","sequence":4,"success":true,"outcome":"succeeded"}"#,
        );
        let recorder = RecordingObservation::default();
        super::observe_execution_events(
            &stream[..],
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            None,
            None,
            &Default::default(),
        );
        let events = recorder.events.lock().expect("recorder mutex");
        assert_eq!(
            events.as_slice(),
            ["started:1", "progress:3", "terminal:Succeeded:true"]
        );
    }

    /// The role's stdout contract: the child's frames are re-emitted with secret-aware redaction
    /// as JSONL, including frames admission refuses — the stream is the run's
    /// public event log, not a projection of what observation accepted.
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_stdout_relay_re_emits_every_child_frame_verbatim() {
        let mut stream = Vec::new();
        stream.extend_from_slice(RUN_STARTED_FRAME);
        stream.push(b'\n');
        // A sequence regression: admission fails closed, the frame is still
        // part of the public stream.
        stream.extend_from_slice(RUN_STARTED_FRAME);
        stream.push(b'\n');
        stream.extend_from_slice(&phase_progress_frame(2));
        stream.push(b'\n');
        let recorder = RecordingObservation::default();
        let mut relay: Vec<u8> = Vec::new();
        super::observe_execution_events(
            &stream[..],
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            Some(&mut relay),
            None,
            &Default::default(),
        );
        let mut expected = Vec::new();
        let progress = phase_progress_frame(2);
        for frame in [RUN_STARTED_FRAME, RUN_STARTED_FRAME, progress.as_slice()] {
            expected.extend_from_slice(frame);
            expected.push(b'\n');
        }
        assert_eq!(
            relay, expected,
            "the relayed stream is the child's frames, one JSONL line each"
        );
        // Admission still refused the regression: the relay never widens what
        // observation folds.
        let events = recorder.events.lock().expect("recorder mutex");
        assert_eq!(
            events.as_slice(),
            ["started:1", "loss:DecodeRejected { kind: \"envelope\" }"]
        );
    }

    /// A clean reap must not cancel the drain: the stop flag makes the reader
    /// abandon unread bytes, so setting it first would drop whatever the child
    /// wrote last — the terminal frame included — and, for a reader that had
    /// not been scheduled yet, the whole stream. The reader here runs the real
    /// drain over a pipe that reaches EOF, so this covers the read path, not
    /// just the flag.
    #[cfg(unix)]
    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn a_clean_drain_is_joined_without_cancellation() {
        use std::os::unix::net::UnixStream;
        let (read_end, write_end) = UnixStream::pair().expect("socket pair");
        crate::profile::set_native_pipe_nonblocking(&read_end).expect("nonblocking read end");
        // EOF: the child exited and nothing inherited the write end.
        drop(write_end);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_for_thread = std::sync::Arc::clone(&stop);
        let reader = std::thread::spawn(move || {
            let recorder = RecordingObservation::default();
            super::observe_execution_events(
                read_end,
                "bench",
                &stop_for_thread,
                &recorder,
                None,
                None,
                &Default::default(),
            );
        });
        assert!(super::join_after_drain(
            reader,
            &stop,
            std::time::Duration::from_secs(5)
        ));
        assert!(
            !stop.load(std::sync::atomic::Ordering::SeqCst),
            "a drain that reached EOF is never cancelled"
        );
    }

    /// The anti-hang bound, over a genuinely blocked read: the write end stays
    /// open (a descendant inherited it) and nothing is ever written, so the
    /// reader is parked in `read`. Setting the flag can only wake it because
    /// the pipe is nonblocking — with a blocking read this join never returns,
    /// which is exactly the defect this test exists to catch.
    #[cfg(unix)]
    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn a_blocked_drain_is_cancelled_after_the_grace() {
        use std::os::unix::net::UnixStream;
        let (read_end, _write_end) = UnixStream::pair().expect("socket pair");
        crate::profile::set_native_pipe_nonblocking(&read_end).expect("nonblocking read end");
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_for_thread = std::sync::Arc::clone(&stop);
        let reader = std::thread::spawn(move || {
            let recorder = RecordingObservation::default();
            super::observe_execution_events(
                read_end,
                "bench",
                &stop_for_thread,
                &recorder,
                None,
                None,
                &Default::default(),
            );
        });
        // Bounded from the test's side too, so a regression fails rather than
        // hanging the harness.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let joiner_stop = std::sync::Arc::clone(&stop);
        let joiner = std::thread::spawn(move || {
            let joined = super::join_after_drain(
                reader,
                &joiner_stop,
                std::time::Duration::from_millis(100),
            );
            let _ = done_tx.send(joined);
        });
        let joined = done_rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the grace wakes a blocked reader instead of joining forever");
        assert!(joined);
        joiner.join().expect("joiner thread");
        assert!(stop.load(std::sync::atomic::Ordering::SeqCst));
    }

    /// A framing error must not turn a temporarily empty nonblocking pipe into
    /// EOF. The child stays alive across that empty interval, then writes more
    /// than the pipe capacity: closing the read end early makes its exit fail.
    #[cfg(unix)]
    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn post_framing_error_drain_survives_an_empty_nonblocking_pipe() {
        use std::io::Write;

        struct NotifyWouldBlock<R> {
            pipe: R,
            saw_frame_delimiter: bool,
            would_block: Option<std::sync::mpsc::Sender<()>>,
        }

        impl<R: std::io::Read> std::io::Read for NotifyWouldBlock<R> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                let result = self.pipe.read(buffer);
                match &result {
                    Ok(count) => {
                        self.saw_frame_delimiter |= buffer[..*count].contains(&b'\n');
                    }
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && self.saw_frame_delimiter =>
                    {
                        if let Some(notify) = self.would_block.take() {
                            let _ = notify.send(());
                        }
                    }
                    _ => {}
                }
                result
            }
        }

        let mut child = std::process::Command::new("sh")
            .args([
                "-c",
                "printf '\\377\\n'; read release; dd if=/dev/zero bs=1048576 count=3 2>/dev/null",
            ])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn framing-error pipe fixture");
        let mut stdin = child.stdin.take().expect("open fixture stdin");
        let stdout = child.stdout.take().expect("open fixture stdout");
        crate::profile::set_native_pipe_nonblocking(&stdout).expect("nonblocking stdout");
        let (would_block_tx, would_block_rx) = std::sync::mpsc::channel();
        let stdout = NotifyWouldBlock {
            pipe: stdout,
            saw_frame_delimiter: false,
            would_block: Some(would_block_tx),
        };
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_for_thread = std::sync::Arc::clone(&stop);
        let reader = std::thread::spawn(move || {
            let recorder = RecordingObservation::default();
            super::observe_execution_events(
                stdout,
                "bench",
                &stop_for_thread,
                &recorder,
                None,
                None,
                &Default::default(),
            );
        });

        if would_block_rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .is_err()
        {
            stop.store(true, std::sync::atomic::Ordering::SeqCst);
            drop(stdin);
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader.join();
            panic!("the invalid frame was not followed by an empty-pipe read");
        }
        stdin.write_all(b"release\n").expect("release fixture");
        drop(stdin);
        let status = child.wait().expect("reap framing-error pipe fixture");
        assert!(super::join_after_drain(
            reader,
            &stop,
            std::time::Duration::from_secs(5)
        ));
        assert!(
            !stop.load(std::sync::atomic::Ordering::SeqCst),
            "EOF should finish the drain before its cancellation deadline"
        );
        assert!(
            status.success(),
            "the child must drain its full tail without EPIPE/SIGPIPE: {status}"
        );
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_event_observation_fails_closed_on_envelope_violations() {
        // A sequence regression stops admission; later well-formed frames are
        // drained, never folded.
        let mut stream = Vec::new();
        stream.extend_from_slice(RUN_STARTED_FRAME);
        stream.push(b'\n');
        stream.extend_from_slice(RUN_STARTED_FRAME);
        stream.push(b'\n');
        stream.extend_from_slice(&phase_progress_frame(2));
        stream.push(b'\n');
        let recorder = RecordingObservation::default();
        super::observe_execution_events(
            &stream[..],
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            None,
            None,
            &Default::default(),
        );
        let events = recorder.events.lock().expect("recorder mutex");
        assert_eq!(
            events.as_slice(),
            ["started:1", "loss:DecodeRejected { kind: \"envelope\" }"]
        );
        drop(events);

        // A foreign benchmark identity never admits.
        let mut stream = Vec::new();
        stream.extend_from_slice(
            br#"{"protocol_version":2,"event":"run_started","sequence":1,"benchmark_id":"other","started_at_ns":1}"#,
        );
        stream.push(b'\n');
        let recorder = RecordingObservation::default();
        super::observe_execution_events(
            &stream[..],
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            None,
            None,
            &Default::default(),
        );
        let events = recorder.events.lock().expect("recorder mutex");
        assert_eq!(
            events.as_slice(),
            ["loss:DecodeRejected { kind: \"envelope\" }"]
        );
        drop(events);

        // A contradictory terminal is observation loss, never a folded outcome.
        let mut stream = Vec::new();
        stream.extend_from_slice(
            br#"{"protocol_version":2,"event":"run_terminal","sequence":1,"success":true,"outcome":"failed"}"#,
        );
        stream.push(b'\n');
        let recorder = RecordingObservation::default();
        super::observe_execution_events(
            &stream[..],
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            None,
            None,
            &Default::default(),
        );
        let events = recorder.events.lock().expect("recorder mutex");
        assert_eq!(
            events.as_slice(),
            ["loss:DecodeRejected { kind: \"run_terminal\" }"]
        );
    }

    /// Performs a raw WebSocket handshake against the controller API and
    /// returns the response head and the connected stream. The controller API
    /// fixtures also serve lean builds without the distributed transport.
    fn controller_ws_connect(
        port: u16,
        path: &str,
        extra_headers: &str,
    ) -> (String, std::net::TcpStream) {
        use std::io::{Read, Write};
        let mut stream =
            std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n{extra_headers}\r\n"
        )
        .unwrap();
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut byte).unwrap();
            head.push(byte[0]);
        }
        (String::from_utf8(head).unwrap(), stream)
    }

    /// Reads one unmasked server text frame.
    fn controller_ws_read_text(stream: &mut std::net::TcpStream) -> String {
        use std::io::Read;
        let mut header = [0u8; 2];
        stream.read_exact(&mut header).unwrap();
        assert_eq!(header[1] & 0x80, 0, "server frames are unmasked");
        let length = match header[1] & 0x7f {
            126 => {
                let mut extended = [0u8; 2];
                stream.read_exact(&mut extended).unwrap();
                u16::from_be_bytes(extended) as usize
            }
            127 => {
                let mut extended = [0u8; 8];
                stream.read_exact(&mut extended).unwrap();
                u64::from_be_bytes(extended) as usize
            }
            length => length as usize,
        };
        let mut payload = vec![0u8; length];
        stream.read_exact(&mut payload).unwrap();
        String::from_utf8(payload).unwrap()
    }

    /// Sends one masked client text frame.
    fn controller_ws_send_text(stream: &mut std::net::TcpStream, text: &str) {
        controller_ws_send_frame(stream, 1, text.as_bytes());
    }

    fn controller_ws_send_frame(stream: &mut std::net::TcpStream, opcode: u8, payload: &[u8]) {
        use std::io::Write;
        assert!(payload.len() < 126, "test frames stay in the short form");
        let mask = [0x12u8, 0x34, 0x56, 0x78];
        let mut frame = vec![0x80 | opcode, 0x80 | payload.len() as u8];
        frame.extend_from_slice(&mask);
        frame.extend(
            payload
                .iter()
                .zip(mask.iter().cycle())
                .map(|(byte, mask)| byte ^ mask),
        );
        stream.write_all(&frame).unwrap();
    }

    fn test_controller_api() -> (
        super::ControllerApi,
        super::ControllerProgress,
        std::sync::Arc<crate::live::web::LiveProjection>,
        std::sync::mpsc::Receiver<()>,
        tempfile::TempDir,
    ) {
        let root = tempfile::tempdir().expect("controller artifact root");
        let (sender, receiver) = std::sync::mpsc::channel();
        let progress = super::ControllerProgress::new();
        let projection = std::sync::Arc::new(crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        ));
        let api = super::start_controller_api(
            sender,
            progress.clone(),
            None,
            0,
            "127.0.0.1".to_owned(),
            std::sync::Arc::clone(&projection),
            std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
                root.path().to_owned(),
                "profile_export_aiperf.json".to_owned(),
            )),
        )
        .unwrap();
        (api, progress, projection, receiver, root)
    }

    #[test]
    fn a_poisoned_lifecycle_fails_reconciliation_instead_of_panicking() {
        let progress = super::ControllerProgress::new();
        progress.publish("running").unwrap();
        super::poison_controller_lifecycle(&progress);
        assert!(progress.current.is_poisoned());
        assert_eq!(progress.snapshot(), Err(super::ControllerLifecyclePoisoned));
        assert_eq!(
            progress.publish("completed"),
            Err(super::ControllerLifecyclePoisoned)
        );
        assert_eq!(
            super::ControllerReapOutcome::new(Some(0), None, false).reconcile(&progress),
            Err(super::ControllerLifecyclePoisoned)
        );
        // The drop guard can only log; it must not panic.
        drop(super::ControllerFailureOnDrop(progress.clone()));
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_results_retention_does_not_park_local_or_slurm_roles() {
        for launcher in [None, Some("local"), Some("slurm")] {
            let (api, progress, _projection, receiver, _root) = test_controller_api();
            let port = api.port;
            super::retain_controller_results(
                api,
                &progress,
                &receiver,
                None,
                launcher,
                false,
                &crate::signals::ChildPid::default(),
            );
            assert!(std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err());
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn operator_shutdown_wait_is_bounded_and_accepts_a_signal() {
        // No acknowledgement: the wait returns false after the window rather
        // than parking forever, which is what keeps a failed managed
        // controller from Running indefinitely.
        let (_tx, rx) = std::sync::mpsc::channel::<()>();
        assert!(!super::await_operator_shutdown(
            &rx,
            std::time::Duration::from_millis(20),
            &crate::signals::ChildPid::default()
        ));

        // An acknowledgement returns true.
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        tx.send(()).expect("send");
        assert!(super::await_operator_shutdown(
            &rx,
            std::time::Duration::from_secs(1),
            &crate::signals::ChildPid::default()
        ));

        // A dropped sender also counts: the API is being torn down anyway.
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        drop(tx);
        assert!(super::await_operator_shutdown(
            &rx,
            std::time::Duration::from_secs(1),
            &crate::signals::ChildPid::default()
        ));
    }

    #[cfg(all(unix, feature = "test-util"))]
    #[test]
    fn retention_stops_on_the_actual_shutdown_signal() {
        let child = crate::signals::ChildPid::default();
        let generation = child.probe_arm();
        child.set(42);
        assert_eq!(child.cancellation_exit_code(), None);
        assert!(
            child.probe_profile_signal_target_action(42, generation, || {
                child.record_cancellation_exit(130);
            })
        );
        assert_eq!(child.cancellation_exit_code(), Some(130));
        child.record_cancellation_exit(143);
        assert_eq!(
            child.cancellation_exit_code(),
            Some(130),
            "first signal stays authoritative"
        );
        let (_tx, rx) = std::sync::mpsc::channel::<()>();
        assert!(!super::await_operator_shutdown(
            &rx,
            std::time::Duration::from_secs(600),
            &child
        ));
        let directory = tempfile::tempdir().unwrap();
        let retention = super::DirectResultsRetention {
            root: directory.path().to_owned(),
            seconds: 600,
            finished: false,
        };
        retention.wait(&rx, &child);
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_metrics_labels_a_live_timing_only_heartbeat() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::{
            MetricsSnapshotV2, RunEventKindV2, SnapshotCoverageV2, SnapshotScopeV2,
        };
        let projection = crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        );
        projection.on_metrics_snapshot(&MetricsSnapshotV2 {
            protocol_version: 2,
            event: RunEventKindV2::MetricsSnapshot,
            sequence: 1,
            benchmark_id: "bench".to_owned(),
            scope: SnapshotScopeV2::Run,
            revision: 0,
            observed_at_ns: 1,
            coverage: SnapshotCoverageV2 {
                worker_groups_observed: 1,
                worker_groups_expected: 1,
                stale_worker_groups: Vec::new(),
            },
            metrics: [("request_latency".to_owned(), Some(10.0))]
                .into_iter()
                .collect(),
        });
        let body: serde_json::Value =
            serde_json::from_str(&super::controller_metrics_body(&projection).unwrap()).unwrap();
        assert_eq!(body["snapshot_kind"], "live");
        assert_eq!(body["metrics"]["request_latency"]["avg"], 10.0);

        // Host finalization alone cannot turn timing-only observations into
        // final profiling statistics.
        projection.finalize(true);
        let body: serde_json::Value =
            serde_json::from_str(&super::controller_metrics_body(&projection).unwrap()).unwrap();
        assert_eq!(body["snapshot_kind"], "live");
        assert_eq!(body["metrics"]["request_latency"]["avg"], 10.0);
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn controller_metrics_never_promote_an_all_phase_heartbeat_after_failure() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::model::metrics::{ExportContext, Phase, RecordIngest};
        use aiperf_core::protocol::runner_v2::event::LiveMetricsV2;
        use aiperf_results::metrics::MetricsAccumulator;

        // The periodic local producer exports all phases through the same
        // live_metrics_from_summary path. Its error rate is not profiling-only.
        let mut accumulator = MetricsAccumulator::new();
        for (index, phase, errored) in [(0, Phase::Warmup, true), (1, Phase::Profiling, false)] {
            let mut record = RecordIngest::minimal(index * 10, index * 10 + 5, phase);
            record.request_index = Some(index as usize);
            record.errored = errored;
            if !errored {
                record.first_token_ns = Some(index * 10 + 1);
                record.last_content_ns = Some(index * 10 + 4);
            }
            accumulator.process_record(&record);
        }
        let summary = accumulator.export_results(&ExportContext::all());
        for wrong_sequence in [false, true] {
            let projection = crate::live::web::LiveProjection::new(
                crate::live::web::run_identity("bench"),
                crate::live::web::prometheus::InfoLabels::new(),
            );
            let mut heartbeat: LiveMetricsV2 = serde_json::from_str(include_str!(
                "../../../contracts/runner/v2/fixtures/event_final_profiling_metrics.json"
            ))
            .unwrap();
            heartbeat.profiling_final_sequence = None;
            heartbeat.metrics =
                aiperf_engine::capture::execute::live_presentation::live_metrics_from_summary(
                    &summary,
                );
            projection.on_live_metrics(&heartbeat);
            if wrong_sequence {
                heartbeat.sequence += 1;
                heartbeat.profiling_final_sequence = Some(heartbeat.sequence + 1);
                projection.on_live_metrics(&heartbeat);
            }
            projection.finalize(false);
            let body: serde_json::Value =
                serde_json::from_str(&super::controller_metrics_body(&projection).unwrap())
                    .unwrap();
            assert_eq!(body["snapshot_kind"], "live");
            assert_eq!(body["metrics"]["request_error_rate"]["avg"], 50.0);
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn controller_metrics_keep_sealed_tables_without_a_finite_error_rate_live() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::LiveMetricsV2;
        for nonfinite in [false, true] {
            let projection = crate::live::web::LiveProjection::new(
                crate::live::web::run_identity("bench"),
                crate::live::web::prometheus::InfoLabels::new(),
            );
            let mut table: LiveMetricsV2 = serde_json::from_str(include_str!(
                "../../../contracts/runner/v2/fixtures/event_final_profiling_metrics.json"
            ))
            .unwrap();
            if nonfinite {
                table.metrics[0].avg = Some(f64::NAN);
            } else {
                table.metrics.retain(|row| row.tag != "request_error_rate");
            }
            projection.on_live_metrics(&table);
            projection.finalize(true);
            let body: serde_json::Value =
                serde_json::from_str(&super::controller_metrics_body(&projection).unwrap())
                    .unwrap();
            assert_eq!(body["snapshot_kind"], "live");
        }
    }

    /// A row the bounded live-view snapshot must omit still reaches the
    /// unqualified final-cut envelope, which carries no loss signal.
    #[cfg(feature = "distributed")]
    #[test]
    fn controller_final_metrics_keep_a_row_the_live_snapshot_omits() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::LiveMetricsV2;
        let projection = crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        );
        // The reducer copies the tag into the row header, so this row encodes
        // to more than twice the snapshot part budget and cannot be paged.
        let oversized = "m".repeat(300_000);
        let mut table: LiveMetricsV2 = serde_json::from_str(include_str!(
            "../../../contracts/runner/v2/fixtures/event_final_profiling_metrics.json"
        ))
        .unwrap();
        table.benchmark_id = "bench".to_owned();
        let mut row = table.metrics[0].clone();
        row.tag = oversized.clone();
        row.header = oversized.clone();
        row.avg = Some(1.0);
        table.metrics.push(row);
        projection.on_live_metrics(&table);
        let snapshot = crate::live::web::snapshot_body(&projection).unwrap();
        assert!(snapshot.contains("\"lossy\":true"), "{snapshot}");
        assert!(!snapshot.contains(&oversized));

        let pending: serde_json::Value =
            serde_json::from_str(&super::controller_metrics_body(&projection).unwrap()).unwrap();
        assert_eq!(pending["snapshot_kind"], "live");
        assert_eq!(pending["metrics"][oversized.as_str()]["avg"], 1.0);
        // Even a later heartbeat at the same timestamp cannot overwrite the
        // exact sealed profiling table or add all-phase-only tags to it.
        let mut heartbeat = table.clone();
        heartbeat.sequence += 1;
        heartbeat.profiling_final_sequence = None;
        heartbeat.metrics[0].avg = Some(50.0);
        heartbeat.metrics[1].tag = "all_phase_only".to_owned();
        projection.on_live_metrics(&heartbeat);
        projection.finalize(true);

        let body: serde_json::Value =
            serde_json::from_str(&super::controller_metrics_body(&projection).unwrap()).unwrap();
        assert!(
            body.get("snapshot_kind").is_none(),
            "final cut must be unqualified"
        );
        assert_eq!(body["metrics"]["request_error_rate"]["avg"], 0.0);
        assert_eq!(body["metrics"][oversized.as_str()]["avg"], 1.0);
        assert!(body["metrics"].get("all_phase_only").is_none());
    }

    /// A nested metric key larger than the frame cap must not suppress the
    /// controller's typed 503 or make its detail exceed the frame budget.
    #[cfg(all(test, unix, feature = "distributed"))]
    #[test]
    fn controller_live_view_error_is_bounded_for_an_oversized_nested_metric_key() {
        let (_api, _progress, projection, _receiver, _root) = test_controller_api();
        let oversized = "request_latency.".to_owned()
            + &"x".repeat(aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES + 1024);
        let mut view =
            aiperf_results::live_view::view::RunView::new(crate::live::web::run_identity("bench"));
        view.metrics.insert(
            oversized.clone(),
            aiperf_results::live_view::view::MetricRow {
                tag: oversized.clone(),
                header: "Request Latency".to_owned(),
                unit: "ms".to_owned(),
                scope: aiperf_results::live_view::view::MetricScope::Run,
                observed_at_ns: aiperf_results::live_view::value::DecimalI64(0),
                avg: Some(f64::NAN),
                min: None,
                max: None,
                p1: None,
                p5: None,
                p10: None,
                p25: None,
                p50: None,
                p75: None,
                p90: None,
                p95: None,
                p99: None,
                std: None,
                count: None,
                sum: None,
                current: None,
            },
        );
        projection.replace_run_view_for_test(view);

        let (status, _, body) = controller_get(_api.port, "GET", "/live-view");
        assert_eq!(status, 503, "{body}");
        assert!(body.len() < aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES);
        let payload: serde_json::Value = serde_json::from_str(&body).expect("bounded JSON refusal");
        assert_eq!(payload["error"], "snapshot_unavailable");
        assert!(
            payload["detail"]
                .as_str()
                .is_some_and(|detail| detail.chars().count() <= 256)
        );
        assert!(
            payload["detail"].as_str().is_some_and(|detail| {
                detail.contains("metrics entry")
                    && detail.contains(".avg")
                    && detail.contains("view statistics must be finite or absent")
            }),
            "the controller diagnostic must retain the section, stat and cause: {body}"
        );
        assert!(!body.contains(&oversized));
    }

    /// Controller diagnostics redact credential-bearing nested keys before the
    /// shared character bound is applied.
    #[cfg(all(test, unix, feature = "distributed"))]
    #[test]
    fn controller_live_view_error_redacts_nested_credentials_and_stays_bounded() {
        let (_api, _progress, projection, _receiver, _root) = test_controller_api();
        let key = "api_key=FAKE-CANARY-SECRET".to_owned();
        let mut view =
            aiperf_results::live_view::view::RunView::new(crate::live::web::run_identity("bench"));
        view.metrics.insert(
            key.clone(),
            aiperf_results::live_view::view::MetricRow {
                tag: key,
                header: "Request Latency".to_owned(),
                unit: "ms".to_owned(),
                scope: aiperf_results::live_view::view::MetricScope::Run,
                observed_at_ns: aiperf_results::live_view::value::DecimalI64(0),
                avg: Some(f64::NAN),
                min: None,
                max: None,
                p1: None,
                p5: None,
                p10: None,
                p25: None,
                p50: None,
                p75: None,
                p90: None,
                p95: None,
                p99: None,
                std: None,
                count: None,
                sum: None,
                current: None,
            },
        );
        projection.replace_run_view_for_test(view);

        let (status, _, body) = controller_get(_api.port, "GET", "/live-view");
        assert_eq!(status, 503, "{body}");
        let payload: serde_json::Value = serde_json::from_str(&body).expect("bounded JSON refusal");
        let detail = payload["detail"].as_str().expect("string detail");
        assert!(detail.chars().count() <= 256, "{detail}");
        assert!(!detail.contains("FAKE-CANARY-SECRET"), "{detail}");
        assert!(
            detail.contains(aiperf_core::model::exchange::redact::REDACTED_VALUE),
            "{detail}"
        );
        assert!(detail.contains(".avg"), "{detail}");
    }

    /// The JobSet annotates the controller pod for Prometheus scraping at
    /// `/metrics`; the route must answer with the exposition's own media type
    /// and the run's info block, not the controller's JSON envelope.
    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_metrics_serves_the_prometheus_exposition() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::{
            LiveMetricV2, LiveMetricsV2, MetricSum, MetricsSnapshotV2, RunEventKindV2,
            SnapshotCoverageV2, SnapshotScopeV2,
        };
        use std::io::{Read, Write};
        let (api, _progress, projection, _receiver, _root) = test_controller_api();
        projection.on_live_metrics(&LiveMetricsV2 {
            profiling_final_sequence: None,
            protocol_version: 2,
            event: RunEventKindV2::LiveMetrics,
            sequence: 1,
            benchmark_id: "bench".to_owned(),
            scope: SnapshotScopeV2::Run,
            revision: 1,
            observed_at_ns: 1,
            coverage: SnapshotCoverageV2 {
                worker_groups_observed: 1,
                worker_groups_expected: 1,
                stale_worker_groups: Vec::new(),
            },
            metrics: vec![LiveMetricV2 {
                tag: "request_latency".to_owned(),
                header: "Request Latency".to_owned(),
                unit: "ms".to_owned(),
                avg: Some(100.0),
                min: Some(10.0),
                max: Some(200.0),
                p1: None,
                p5: None,
                p10: None,
                p25: None,
                p50: Some(95.0),
                p75: None,
                p90: None,
                p95: None,
                p99: None,
                std: None,
                count: Some(500),
                sum: Some(MetricSum::Float(50000.0)),
                current: None,
            }],
        });
        let mut stream =
            std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, api.port)).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        stream
            .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let head = response
            .split("\r\n\r\n")
            .next()
            .unwrap()
            .to_ascii_lowercase();
        assert!(
            head.contains("content-type: text/plain; charset=utf-8"),
            "{head}"
        );
        assert!(head.contains("cache-control: no-store"), "{head}");
        // This projection carries no run identity labels, so the exposition is
        // the metric blocks alone.
        let body = response.split("\r\n\r\n").nth(1).unwrap();
        assert!(
            body.starts_with("# HELP aiperf_request_latency_ms Request Latency (in ms)\n"),
            "{body}"
        );
        assert!(
            body.contains("# TYPE aiperf_request_latency_ms summary\n"),
            "{body}"
        );
        assert!(
            body.contains("aiperf_request_latency_ms{quantile=\"0.5\"} 95.0\n"),
            "{body}"
        );
        assert!(
            body.contains("aiperf_request_latency_ms_sum 50000.0\n"),
            "{body}"
        );
        assert!(
            body.contains("aiperf_request_latency_ms_count 500\n"),
            "{body}"
        );

        // A cumulative `metrics_snapshot` carries an average only. It must not
        // degrade the richer row the live table already published: a scrape
        // landing between the two folds still serves the unit suffix, the
        // quantiles, and the companions.
        projection.on_metrics_snapshot(&MetricsSnapshotV2 {
            protocol_version: 2,
            event: RunEventKindV2::MetricsSnapshot,
            sequence: 2,
            benchmark_id: "bench".to_owned(),
            scope: SnapshotScopeV2::Run,
            revision: 2,
            observed_at_ns: 2,
            coverage: SnapshotCoverageV2 {
                worker_groups_observed: 1,
                worker_groups_expected: 1,
                stale_worker_groups: Vec::new(),
            },
            metrics: [("request_latency".to_owned(), Some(10.0))]
                .into_iter()
                .collect(),
        });
        let mut stream =
            std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, api.port)).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        stream
            .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let body = response.split("\r\n\r\n").nth(1).unwrap();
        assert!(
            body.contains("# TYPE aiperf_request_latency_ms summary\n"),
            "{body}"
        );
        assert!(
            body.contains("aiperf_request_latency_ms{quantile=\"0.5\"} 95.0\n"),
            "{body}"
        );
        // The snapshot's cumulative average must not be spliced onto the live
        // table's row under a newer timestamp: the row keeps the live table's
        // coherent observation (avg 100 alongside sum 50000 / count 500).
        assert!(
            body.contains("aiperf_request_latency_avg_ms 100.0\n"),
            "{body}"
        );
        assert!(
            !body.contains("aiperf_request_latency_avg_ms 10.0\n"),
            "the snapshot average must not overwrite the live table row: {body}"
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_progress_route_serves_native_phase_observations() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::PhaseProgressV2;
        use std::io::{Read, Write};
        let (api, _progress, projection, _receiver, _root) = test_controller_api();
        let mut event: PhaseProgressV2 = serde_json::from_slice(&phase_progress_frame(2)).unwrap();
        event.phase_name = "steady-custom".to_owned();
        event.stats.start_ns = Some(1_700_000_000_000_000_000);
        event.stats.requests_sent = 4;
        event.stats.total_expected_requests = Some(100);
        event.stats.requests_per_second = Some(9.876);
        projection.on_phase_progress(&event);
        let mut stream =
            std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, api.port)).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        stream
            .write_all(
                b"GET /api/progress HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let body: serde_json::Value =
            serde_json::from_str(response.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let phase = &body["phases"]["steady-custom"];
        assert_eq!(phase["phase"], "profiling");
        assert_eq!(phase["phase_name"], "steady-custom");
        assert_eq!(phase["start_ns"], 1_700_000_000_000_000_000_i64);
        assert_eq!(phase["requests_completed"], 2);
        assert_eq!(phase["total_expected_requests"], 100);
        assert_eq!(phase["requests_per_second"], 9.876);
        assert_eq!(body["system_state"], "profiling");
        assert_eq!(body["results_exported"], false);
        assert_eq!(
            body["workers"],
            serde_json::json!({
                "ready": 0, "total": 0, "dispatchable": 0, "router_connected": 0,
                "ready_record_processors": 0, "declared_record_processors": 0,
                "ready_pods": 0, "total_pods": 0, "degraded_pods": 0,
            })
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_progress_reports_only_observed_system_lifecycle() {
        let projection = crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        );
        let progress = super::ControllerProgress::new();
        for (lifecycle, expected) in [
            ("starting", "initializing"),
            // A running executor with no phase observed is configuring, not
            // initializing; the full ladder is pinned separately.
            ("running", "configuring"),
            ("completed", "shutdown"),
            ("failed", "shutdown"),
            ("cancelled", "shutdown"),
        ] {
            progress.publish(lifecycle).unwrap();
            let body: serde_json::Value = serde_json::from_str(
                &super::controller_progress_body(&projection, &progress).unwrap(),
            )
            .unwrap();
            assert_eq!(body["system_state"], expected, "{lifecycle}");
            assert_eq!(body["results_exported"], lifecycle == "completed");
            assert_eq!(body["error"].is_string(), lifecycle == "failed");
            // A new observer receives the same retained failure, without
            // needing to be subscribed when the executor ended.
            let replay: serde_json::Value = serde_json::from_str(
                &super::controller_progress_body(&projection, &progress).unwrap(),
            )
            .unwrap();
            assert_eq!(replay["error"], body["error"]);
            assert!(body["workers"].is_object());
        }
    }

    #[cfg(feature = "kube")]
    #[tokio::test(flavor = "current_thread")]
    #[cfg(feature = "distributed")]
    async fn controller_progress_exports_fence_drives_operator_completion() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::PhaseProgressV2;
        let (api, progress, projection, _receiver, _root) = test_controller_api();
        let mut event: PhaseProgressV2 = serde_json::from_slice(&phase_progress_frame(2)).unwrap();
        event.stats.requests_sent = 2;
        event.stats.requests_completed = 2;
        event.stats.total_expected_requests = Some(2);
        event.stats.requests_end_ns = Some(20);
        event.stats.records_end_ns = Some(30);
        projection.on_phase_progress(&event);
        let config =
            aiperf_kube::operator::config::OperatorConfig::from_map(&Default::default()).unwrap();
        let client = aiperf_kube::operator::http::progress_client::ProgressClient::new(
            std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
            &config,
            &Default::default(),
        )
        .with_port(Some(i64::from(api.port)))
        .with_max_retries(Some(0))
        .with_controller_http_url_override(None);
        for state in ["starting", "running", "failed", "cancelled", "completed"] {
            progress.publish(state).unwrap();
            let response = client.get_progress("127.0.0.1").await.unwrap();
            assert!(
                response
                    .primary_phase_stats()
                    .unwrap()
                    .is_requests_complete()
            );
            assert!(
                response
                    .primary_phase_stats()
                    .unwrap()
                    .is_records_complete()
            );
            assert_eq!(response.results_exported, state == "completed", "{state}");
            assert_eq!(response.is_complete(), state == "completed", "{state}");
            assert_eq!(response.error.is_some(), state == "failed", "{state}");
        }
    }

    #[cfg(feature = "distributed")]
    fn failed_terminal_frame(sequence: u64, errors: serde_json::Value) -> String {
        serde_json::json!({
            "protocol_version": 2,
            "event": "run_terminal",
            "sequence": sequence,
            "benchmark_id": "bench",
            "outcome": "failed",
            "success": false,
            "stage": "execution",
            "errors": errors,
        })
        .to_string()
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn signal_only_cancellation_marks_results_cancelled_without_a_terminal_frame() {
        let outcome = super::ControllerReapOutcome::new(None, Some(130), false);
        assert!(outcome.is_cancelled());
        assert!(!outcome.succeeded());
        assert_eq!(outcome.code, 130);
    }

    #[cfg(unix)]
    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_reap_clears_the_signal_target_before_pipe_drain() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--list")
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let slot = crate::signals::ChildPid::default();
        slot.set(child.id());
        child.wait().unwrap();
        assert!(
            super::try_reap_controller_child(&mut child, &slot)
                .unwrap()
                .is_some()
        );
        assert!(
            slot.is_clear(),
            "no released PID may survive into pipe drain"
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn terminal_failure_prefers_the_precise_duplicate_envelope_cause() {
        for code in ["all_requests_cancelled", "plan_fidelity_gate_failed"] {
            let terminal = serde_json::from_str(&failed_terminal_frame(
                2,
                serde_json::json!([
                    {"code": "distributed_run_failed", "message": "typed cause witness"},
                    {"code": code, "message": "typed cause witness"},
                ]),
            ))
            .unwrap();
            let failure = super::TerminalFailure::from_terminal(&terminal);
            assert_eq!(failure.code.as_deref(), Some(code));
            assert_eq!(failure.message, "typed cause witness");
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn terminal_failure_retains_the_first_diagnostic_bounded_and_redacted() {
        let terminal =
            |errors: serde_json::Value| -> aiperf_core::protocol::runner_v2::RunTerminalV2 {
                serde_json::from_str(&failed_terminal_frame(2, errors)).unwrap()
            };
        let failure = super::TerminalFailure::from_terminal(&terminal(serde_json::json!([
            {"code": "worker.exit", "message": "worker died: api_key=planted-credential tail"},
            {"code": "second.error", "message": "ignored"},
        ])));
        assert_eq!(
            failure.stage,
            Some(aiperf_core::protocol::runner_v2::FailureStageV2::Execution)
        );
        assert_eq!(failure.code.as_deref(), Some("worker.exit"));
        assert!(
            !failure.message.contains("planted-credential"),
            "{}",
            failure.message
        );
        assert!(failure.message.starts_with("worker died"));

        // An oversize message is truncated on a character boundary; a code
        // outside the stable-identifier alphabet is dropped, not served.
        let oversize = "é".repeat(super::MAX_FAILURE_MESSAGE_BYTES);
        let failure = super::TerminalFailure::from_terminal(&terminal(serde_json::json!([
            {"code": "has space", "message": oversize},
        ])));
        assert!(failure.code.is_none());
        assert!(failure.message.len() <= super::MAX_FAILURE_MESSAGE_BYTES);
        assert!(!failure.message.is_empty());

        // No diagnostic at all keeps the generic message, with no code.
        let failure = super::TerminalFailure::from_terminal(&terminal(serde_json::json!([])));
        assert_eq!(failure.message, super::CONTROLLER_FAILED_MESSAGE);
        assert!(failure.code.is_none());
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn a_failed_terminal_is_published_without_waiting_for_the_executor_exit() {
        let progress = super::ControllerProgress::new();
        let mut events = progress.events.subscribe();
        let recorder = RecordingObservation::default();
        let frame = failed_terminal_frame(
            2,
            serde_json::json!([{"code": "worker.exit", "message": "worker died"}]),
        );
        let mut stream = RUN_STARTED_FRAME.to_vec();
        stream.push(b'\n');
        stream.extend_from_slice(frame.as_bytes());
        super::observe_execution_events(
            &stream[..],
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &recorder,
            None,
            Some(&progress),
            &Default::default(),
        );
        // No host lifecycle was ever published: the reader alone made the
        // failure terminal, and the subscribed client saw it.
        assert_eq!(
            events.try_recv().unwrap(),
            super::controller_lifecycle_frame("failed")
        );
        let (lifecycle, failure) = progress.snapshot_with_failure().unwrap();
        assert_eq!(lifecycle, super::controller_lifecycle_frame("failed"));
        assert_eq!(failure.unwrap().code.as_deref(), Some("worker.exit"));

        // A later host state, including a zero exit, cannot erase the verdict.
        for state in ["completed", "cancelled", "running"] {
            progress.publish(state).unwrap();
            assert_eq!(
                progress.snapshot().unwrap(),
                super::controller_lifecycle_frame("failed")
            );
            assert_eq!(
                progress.snapshot_with_failure().unwrap().1.unwrap().message,
                "worker died"
            );
        }

        // A contradictory terminal never reaches the retained verdict.
        let progress = super::ControllerProgress::new();
        let contradictory = serde_json::json!({
            "protocol_version": 2, "event": "run_terminal", "sequence": 1,
            "benchmark_id": "bench", "outcome": "failed", "success": true,
        })
        .to_string();
        super::observe_execution_events(
            contradictory.as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            &RecordingObservation::default(),
            None,
            Some(&progress),
            &Default::default(),
        );
        assert!(progress.snapshot_with_failure().unwrap().1.is_none());
        assert_eq!(
            progress.snapshot().unwrap(),
            super::controller_lifecycle_frame("starting")
        );
    }

    /// Producer (the controller's event reader and `/api/progress` route) to
    /// consumer (the operator's `ProgressClient`): a failed `run_terminal`'s
    /// stage, code and redacted message survive for observers that connect
    /// after the failure, and the host's later zero exit cannot override it.
    #[cfg(feature = "kube")]
    #[tokio::test(flavor = "current_thread")]
    #[cfg(feature = "distributed")]
    async fn failed_run_terminal_cause_reaches_late_progress_observers() {
        let (api, progress, projection, _receiver, _root) = test_controller_api();
        let frames = format!(
            "{}\n{}\n",
            String::from_utf8(RUN_STARTED_FRAME.to_vec()).unwrap(),
            failed_terminal_frame(
                2,
                serde_json::json!([
                    {"code": "worker.exit", "message": "worker died: api_key=planted-credential tail"},
                    {"code": "second.error", "message": "later diagnostics are not retained"},
                ]),
            ),
        );
        super::observe_execution_events(
            frames.as_bytes(),
            "bench",
            &std::sync::atomic::AtomicBool::new(false),
            projection.as_ref(),
            None,
            Some(&progress),
            &Default::default(),
        );
        // The executor then exits cleanly after the failed terminal.
        progress.publish("completed").unwrap();

        let config =
            aiperf_kube::operator::config::OperatorConfig::from_map(&Default::default()).unwrap();
        let client = || {
            aiperf_kube::operator::http::progress_client::ProgressClient::new(
                std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
                &config,
                &Default::default(),
            )
            .with_port(Some(i64::from(api.port)))
            .with_max_retries(Some(0))
            .with_controller_http_url_override(None)
        };
        // Two independent observers, both connecting after the terminal.
        for _ in 0..2 {
            let response = client().get_progress("127.0.0.1").await.unwrap();
            assert_eq!(response.failure_stage.as_deref(), Some("execution"));
            assert_eq!(response.failure_code.as_deref(), Some("worker.exit"));
            let error = response
                .error
                .as_ref()
                .expect("the failed terminal's message");
            assert!(error.starts_with("worker died"), "{error}");
            assert!(!error.contains("planted-credential"), "{error}");
            assert_eq!(
                response.system_state,
                aiperf_kube::operator::http::progress_models::SystemState::Shutdown
            );
            assert!(!response.results_exported);
            assert!(!response.is_complete());
        }
    }

    #[cfg(feature = "kube")]
    #[tokio::test(flavor = "current_thread")]
    #[cfg(feature = "distributed")]
    async fn validation_terminal_reaches_operator_config_condition_even_when_code_is_rejected() {
        for code in ["INVALID_CONFIG", "invalid code\n"] {
            let (api, progress, projection, _receiver, _root) = test_controller_api();
            let mut terminal: serde_json::Value = serde_json::from_str(&failed_terminal_frame(
                2,
                serde_json::json!([{"code":code,"message":" invalid dataset\n"}]),
            ))
            .unwrap();
            terminal["stage"] = serde_json::json!("validation");
            let frames = format!(
                "{}\n{terminal}\n",
                String::from_utf8(RUN_STARTED_FRAME.to_vec()).unwrap()
            );
            super::observe_execution_events(
                frames.as_bytes(),
                "bench",
                &std::sync::atomic::AtomicBool::new(false),
                projection.as_ref(),
                None,
                Some(&progress),
                &Default::default(),
            );
            let config =
                aiperf_kube::operator::config::OperatorConfig::from_map(&Default::default())
                    .unwrap();
            let client = aiperf_kube::operator::http::progress_client::ProgressClient::new(
                std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
                &config,
                &Default::default(),
            )
            .with_port(Some(i64::from(api.port)))
            .with_max_retries(Some(0))
            .with_controller_http_url_override(None);
            let response = client.get_progress("127.0.0.1").await.unwrap();
            assert_eq!(response.failure_stage.as_deref(), Some("validation"));
            let mut staged = aiperf_kube::operator::handlers::monitor::StagedStatus::new(Some(
                &serde_json::json!({
                    "conditions":[{"type":"ConfigValid","status":"True"}]
                }),
            ));
            aiperf_kube::operator::handlers::monitor::stage_controller_progress_metadata(
                &serde_json::to_value(response).unwrap(),
                false,
                None,
                &mut staged,
                "2026-11-04T00:00:00Z",
            );
            staged.finalize("2026-11-04T00:00:00Z");
            let condition = staged.staged()["conditions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|entry| entry["type"] == "ConfigValid")
                .unwrap();
            assert_eq!(condition["status"], "False");
            assert_eq!(
                condition["reason"],
                if code == "INVALID_CONFIG" {
                    code
                } else {
                    "ValidationFailed"
                }
            );
            assert_eq!(condition["message"], "invalid dataset");
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_progress_serves_a_short_runs_final_counters_for_completed_phases() {
        // The publication order a run shorter than the publish cadence
        // produces at its single final tick: every phase's terminal
        // `phase_progress` (final counters and end markers) ahead of that
        // tick's `phase_state` lifecycle, so the reducer lands the counters
        // before each row closes. The operator's final phase sample depends on
        // this order — a phase whose counters arrive after its `complete`
        // transition is discarded by the reducer's terminal guard and would
        // be missing from `status.phases`.
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::{
            PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressStatsV2,
            PhaseProgressV2, PhaseStateV2, RunEventKindV2,
        };
        use std::io::{Read, Write};

        let (api, _progress, projection, _receiver, _root) = test_controller_api();
        let named = [
            (0_u32, "cache_prime", PhaseKindV2::Warmup, 2_u64),
            (1, "baseline", PhaseKindV2::Profiling, 5),
            (2, "cooldown", PhaseKindV2::Warmup, 2),
        ];
        let mut sequence = 1_u64;
        for &(phase_index, phase_name, phase_kind, requests) in &named {
            projection.on_phase_progress(&PhaseProgressV2 {
                protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
                event: RunEventKindV2::PhaseProgress,
                sequence,
                benchmark_id: "bench".to_owned(),
                phase_index,
                phase_name: phase_name.to_owned(),
                phase_kind,
                revision: 0,
                observed_at_ns: 1_700_000_000_000_000_000,
                stats: PhaseProgressStatsV2 {
                    start_ns: Some(1_699_999_999_000_000_000),
                    sent_end_ns: Some(1_700_000_000_000_000_000),
                    requests_end_ns: Some(1_700_000_000_000_000_000),
                    records_end_ns: Some(1_700_000_000_000_000_000),
                    requests_sent: requests,
                    requests_completed: requests,
                    total_expected_requests: Some(requests),
                    success_records: requests,
                    ..PhaseProgressStatsV2::default()
                },
            });
            sequence += 1;
        }
        for &(phase_index, phase_name, phase_kind, _) in &named {
            for (revision, state) in [
                PhaseLifecycleStateV2::Created,
                PhaseLifecycleStateV2::Started,
                PhaseLifecycleStateV2::SendingComplete,
                PhaseLifecycleStateV2::Complete,
            ]
            .into_iter()
            .enumerate()
            {
                projection.on_phase_state(&PhaseStateV2 {
                    protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
                    event: RunEventKindV2::PhaseState,
                    sequence,
                    benchmark_id: "bench".to_owned(),
                    phase_index,
                    phase_name: phase_name.to_owned(),
                    phase_kind,
                    revision: revision as u64,
                    state,
                    observed_at_ns: 1_700_000_000_000_000_000,
                    completion_reason: (state == PhaseLifecycleStateV2::Complete)
                        .then_some(PhaseCompletionReasonV2::Completed),
                });
                sequence += 1;
            }
        }

        let mut stream =
            std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, api.port)).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        stream
            .write_all(
                b"GET /api/progress HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let body: serde_json::Value =
            serde_json::from_str(response.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        for &(_, phase_name, _, requests) in &named {
            let phase = &body["phases"][phase_name];
            assert_eq!(phase["requests_sent"], requests, "{phase}");
            assert_eq!(phase["requests_completed"], requests, "{phase}");
            assert_eq!(phase["total_expected_requests"], requests, "{phase}");
            // The end markers the operator maps to sendingComplete /
            // isRequestsComplete / isRecordsComplete.
            assert_eq!(
                phase["sent_end_ns"], 1_700_000_000_000_000_000_i64,
                "{phase}"
            );
            assert_eq!(
                phase["requests_end_ns"], 1_700_000_000_000_000_000_i64,
                "{phase}"
            );
            assert_eq!(
                phase["records_end_ns"], 1_700_000_000_000_000_000_i64,
                "{phase}"
            );
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_metrics_retains_the_final_all_error_profiling_payload() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::model::metrics::{ExportContext, Phase, RecordIngest};
        use aiperf_core::protocol::runner_v2::event::{
            LiveMetricsV2, RunEventKindV2, SnapshotCoverageV2, SnapshotScopeV2,
        };
        use aiperf_results::metrics::MetricsAccumulator;
        use std::io::{Read, Write};

        for should_error in [true, false] {
            let mut accumulator = MetricsAccumulator::new();
            for index in 0..300 {
                let start = index as i64 * 10;
                let mut record = RecordIngest::minimal(
                    start,
                    start + 5,
                    if index < 200 {
                        Phase::Profiling
                    } else {
                        Phase::Warmup
                    },
                );
                record.request_index = Some(index);
                record.errored = if index < 200 {
                    should_error
                } else {
                    !should_error
                };
                if !record.errored {
                    record.first_token_ns = Some(start + 1);
                    record.last_content_ns = Some(start + 4);
                }
                accumulator.process_record(&record);
            }
            let summary = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
            let final_metrics = LiveMetricsV2 {
                profiling_final_sequence: Some(3),
                protocol_version: 2,
                event: RunEventKindV2::LiveMetrics,
                sequence: 3,
                benchmark_id: "bench".to_owned(),
                scope: SnapshotScopeV2::Run,
                revision: 1,
                observed_at_ns: 123,
                coverage: SnapshotCoverageV2 {
                    worker_groups_observed: 1,
                    worker_groups_expected: 1,
                    stale_worker_groups: Vec::new(),
                },
                metrics:
                    aiperf_engine::capture::execute::live_presentation::live_metrics_from_summary(
                        &summary,
                    ),
            };
            let (api, progress, projection, receiver, _root) = test_controller_api();
            let frames = format!(
                "{}\n{}\n{}\n{}\n",
                serde_json::json!({"protocol_version":2,"event":"run_started","sequence":1,
                "benchmark_id":"bench","started_at_ns":1}),
                serde_json::json!({"protocol_version":2,"event":"metrics_snapshot","sequence":2,
                "benchmark_id":"bench","scope":{"kind":"run"},"revision":0,"observed_at_ns":10,
                "coverage":{"worker_groups_observed":1,"worker_groups_expected":1,"stale_worker_groups":[]},
                "metrics":{"requests_completed":1000.0,"request_latency":10.0}}),
                serde_json::to_string(&final_metrics).unwrap(),
                serde_json::json!({"protocol_version":2,"event":"run_terminal","sequence":4,
                "benchmark_id":"bench","outcome":"succeeded","success":true})
            );
            super::observe_execution_events(
                frames.as_bytes(),
                "bench",
                &std::sync::atomic::AtomicBool::new(false),
                projection.as_ref(),
                None,
                None,
                &Default::default(),
            );
            projection.finalize(true);
            progress.publish("completed").unwrap();
            let finalized_snapshot = crate::live::web::snapshot_body(&projection).unwrap();
            let port = api.port;
            let owner = std::thread::spawn(move || {
                super::retain_controller_results(
                    api,
                    &progress,
                    &receiver,
                    None,
                    Some("k8s"),
                    false,
                    &crate::signals::ChildPid::default(),
                );
            });

            let mut stream =
                std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            write!(
                stream,
                "GET /api/metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            // The managed lifecycle, with no direct-results flags, holds this
            // API until the fetcher acknowledges completion on its old route.
            let mut shutdown =
                std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).unwrap();
            shutdown
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            write!(shutdown, "POST /api/shutdown HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n").unwrap();
            let mut acknowledged = String::new();
            shutdown.read_to_string(&mut acknowledged).unwrap();
            owner.join().unwrap();
            assert!(acknowledged.starts_with("HTTP/1.1 200"), "{acknowledged}");
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            let (_, body) = response.split_once("\r\n\r\n").unwrap();
            let payload: serde_json::Value = serde_json::from_str(body).unwrap();
            assert!(
                payload.get("snapshot_kind").is_none(),
                "the operator must accept the finalized cut as report metrics"
            );
            assert_eq!(
                crate::live::web::snapshot_body(&projection).unwrap(),
                finalized_snapshot,
                "retention must serve the finalized projection without finalizing it again"
            );
            assert_eq!(payload["benchmark_id"], "bench");
            assert!(payload["aiperf_version"].is_string());
            let metrics = payload["metrics"].as_object().unwrap();
            assert!(
                !metrics.is_empty(),
                "ProgressClient must receive has_metrics=true"
            );
            assert_eq!(
                metrics["request_error_rate"]["avg"],
                if should_error { 100.0 } else { 0.0 }
            );
            assert!(
                !metrics.contains_key("requests_completed"),
                "all-phase heartbeat rows must not leak into final profiling metrics"
            );
            assert_eq!(metrics["request_error_rate"]["unit"], "%");
            assert!(
                !metrics["request_error_rate"]
                    .as_object()
                    .unwrap()
                    .contains_key("tag")
            );
        }
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_ws_refuses_a_mismatched_subprotocol() {
        let (api, _progress, _projection, _receiver, _root) = test_controller_api();
        use std::io::Read;
        let (head, mut stream) =
            controller_ws_connect(api.port, "/ws", "Sec-WebSocket-Protocol: nope\r\n");
        assert!(head.starts_with("HTTP/1.1 400"), "{head}");
        let length: usize = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().unwrap())
            })
            .expect("rejection response has a content length");
        let mut body = vec![0; length];
        stream.read_exact(&mut body).unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"], "unsupported_subprotocol");
        assert_eq!(body["required"], "aiperf.live.view.v1");
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn controller_ws_refuses_foreign_browser_origins_but_not_nonbrowser_clients() {
        let (api, _progress, _projection, _receiver, _root) = test_controller_api();
        let (head, _stream) = controller_ws_connect(
            api.port,
            "/ws",
            "Origin: http://evil.example\r\nSec-WebSocket-Protocol: aiperf.live.view.v1\r\n",
        );
        assert!(head.starts_with("HTTP/1.1 403"), "{head}");

        let same_origin = format!("Origin: http://localhost:{}\r\n", api.port);
        let (head, _stream) = controller_ws_connect(api.port, "/ws", &same_origin);
        assert!(
            head.starts_with("HTTP/1.1 101"),
            "the unversioned nonbrowser-compatible stream accepts a same-origin browser: {head}"
        );

        // Existing native clients do not send Origin. The lifecycle test below
        // exercises that path; this assertion makes the security distinction
        // explicit beside the foreign-origin refusal.
        let (head, _stream) = controller_ws_connect(api.port, "/ws", "");
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    }

    #[test]
    #[cfg(feature = "distributed")]
    fn controller_ws_serves_the_live_view_projection_on_its_subprotocol() {
        use crate::live::observation::{LiveObservation, RunStartedObservation};
        let (api, _progress, projection, _receiver, _root) = test_controller_api();
        let (head, mut stream) = controller_ws_connect(
            api.port,
            "/ws",
            "Sec-WebSocket-Protocol: aiperf.live.view.v1\r\n",
        );
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        assert!(
            head.to_ascii_lowercase()
                .contains("sec-websocket-protocol: aiperf.live.view.v1"),
            "{head}"
        );
        let begin = controller_ws_read_text(&mut stream);
        assert!(begin.contains("\"frame\":\"snapshot_begin\""), "{begin}");
        let part = controller_ws_read_text(&mut stream);
        assert!(part.contains("\"frame\":\"snapshot_part\""), "{part}");
        let end = controller_ws_read_text(&mut stream);
        assert!(end.contains("\"frame\":\"snapshot_end\""), "{end}");
        // A folded observation reaches the subscriber as a live diff.
        projection.on_run_started(&RunStartedObservation {
            benchmark_id: "bench".to_owned(),
            started_at_ns: 1_700_000_000_000_000_000,
            sequence: 1,
        });
        let diff = controller_ws_read_text(&mut stream);
        assert!(diff.contains("\"frame\":\"diff\""), "{diff}");
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_ws_preserves_the_unversioned_lifecycle_stream() {
        let (api, progress, _projection, _receiver, _root) = test_controller_api();
        let (head, mut stream) = controller_ws_connect(api.port, "/ws", "");
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        assert!(
            !head
                .to_ascii_lowercase()
                .contains("sec-websocket-protocol:"),
            "{head}"
        );
        controller_ws_send_text(&mut stream, "{\"type\":\"subscribe\"}");
        let ack = controller_ws_read_text(&mut stream);
        assert!(ack.contains("subscribed"), "{ack}");
        let snapshot = controller_ws_read_text(&mut stream);
        let frame: serde_json::Value = serde_json::from_str(&snapshot).unwrap();
        assert_eq!(frame["message_type"], "system_state");
        assert_eq!(frame["state"], "starting");
        progress.publish("running").unwrap();
        let update = controller_ws_read_text(&mut stream);
        let frame: serde_json::Value = serde_json::from_str(&update).unwrap();
        assert_eq!(frame["state"], "running");
    }

    /// Controller liveness (oracle `GET /healthz`): 200 `ok` whenever the API
    /// thread answers, independent of the benchmark lifecycle, so a kubelet
    /// liveness or startup probe never restarts a controller that is merely
    /// finished, failed or cancelled.
    #[test]
    fn controller_healthz_serves_liveness_in_every_lifecycle_state() {
        let (api, progress, _projection, _receiver, _root) = test_controller_api();
        for state in ["starting", "running", "completed", "failed", "cancelled"] {
            progress.publish(state).unwrap();
            let (status, _content_type, body) = controller_get(api.port, "GET", "/healthz");
            assert_eq!(status, 200, "{state}: /healthz -> {body}");
            assert_eq!(body.trim(), "ok", "{state}: /healthz body");
        }
    }

    /// Controller readiness (oracle `GET /readyz`): 200 only while the
    /// execution child is running. Liveness remains available for terminal
    /// diagnostics and result harvest after readiness has ended.
    #[test]
    fn controller_readyz_tracks_the_executor_running_state() {
        let (api, progress, _projection, _receiver, _root) = test_controller_api();
        let (status, _, body) = controller_get(api.port, "GET", "/readyz");
        assert_eq!(status, 503, "starting: /readyz -> {body}");
        progress.publish("running").unwrap();
        let (status, _, body) = controller_get(api.port, "GET", "/readyz");
        assert_eq!(status, 200, "running: /readyz -> {body}");
        progress.publish("completed").unwrap();
        let (status, _, body) = controller_get(api.port, "GET", "/readyz");
        assert_eq!(status, 503, "completed: /readyz -> {body}");
    }

    fn phase_state_event(
        sequence: u64,
        phase_index: u32,
        phase_name: &str,
        revision: u64,
        state: aiperf_core::protocol::runner_v2::event::PhaseLifecycleStateV2,
        completion_reason: Option<aiperf_core::protocol::runner_v2::event::PhaseCompletionReasonV2>,
    ) -> aiperf_core::protocol::runner_v2::event::PhaseStateV2 {
        use aiperf_core::protocol::runner_v2::event::{PhaseKindV2, PhaseStateV2, RunEventKindV2};
        PhaseStateV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            event: RunEventKindV2::PhaseState,
            sequence,
            benchmark_id: "bench".to_owned(),
            phase_index,
            phase_name: phase_name.to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision,
            state,
            observed_at_ns: 1_700_000_000_000_000_000,
            completion_reason,
        }
    }

    /// The oracle `/api/progress` carries `was_cancelled`, `last_update_ns` and
    /// every `final_*` counter of a completed phase. The operator derives
    /// `wasCancelled` and `elapsedTimeSeconds` from them, so a cancelled phase
    /// must not read as an uncancelled one with no elapsed time.
    #[test]
    fn controller_progress_serves_final_counters_cancellation_and_last_update() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::{
            PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressStatsV2,
            PhaseProgressV2, RunEventKindV2,
        };
        const START_NS: i64 = 1_699_999_990_000_000_000;
        const END_NS: i64 = 1_700_000_000_000_000_000;
        let (api, _progress, projection, _receiver, _root) = test_controller_api();
        let mut sequence = 1_u64;
        for (phase_index, name, reason, cancelled) in [
            (0_u32, "finished", PhaseCompletionReasonV2::Completed, false),
            (1, "cut_short", PhaseCompletionReasonV2::Cancelled, true),
        ] {
            projection.on_phase_progress(&PhaseProgressV2 {
                protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
                event: RunEventKindV2::PhaseProgress,
                sequence,
                benchmark_id: "bench".to_owned(),
                phase_index,
                phase_name: name.to_owned(),
                phase_kind: PhaseKindV2::Profiling,
                revision: 0,
                observed_at_ns: END_NS,
                stats: PhaseProgressStatsV2 {
                    start_ns: Some(START_NS),
                    sent_end_ns: Some(END_NS),
                    requests_end_ns: Some(END_NS),
                    records_end_ns: Some(END_NS),
                    requests_sent: 7,
                    requests_completed: 5,
                    requests_cancelled: 2,
                    request_errors: 1,
                    sent_sessions: 3,
                    completed_sessions: 2,
                    cancelled_sessions: 1,
                    total_expected_requests: Some(7),
                    success_records: 4,
                    error_records: 1,
                    ..PhaseProgressStatsV2::default()
                },
            });
            sequence += 1;
            for (revision, state) in [
                PhaseLifecycleStateV2::Created,
                PhaseLifecycleStateV2::Started,
                PhaseLifecycleStateV2::SendingComplete,
                PhaseLifecycleStateV2::Complete,
            ]
            .into_iter()
            .enumerate()
            {
                projection.on_phase_state(&phase_state_event(
                    sequence,
                    phase_index,
                    name,
                    revision as u64,
                    state,
                    (state == PhaseLifecycleStateV2::Complete).then_some(reason),
                ));
                sequence += 1;
            }
            let (status, _, body) = controller_get(api.port, "GET", "/api/progress");
            assert_eq!(status, 200, "/api/progress -> {body}");
            let body: serde_json::Value = serde_json::from_str(&body).expect("progress is JSON");
            let phase = &body["phases"][name];
            assert_eq!(
                phase["was_cancelled"],
                serde_json::json!(cancelled),
                "{phase}"
            );
            for (key, expected) in [
                ("final_requests_sent", 7),
                ("final_requests_completed", 5),
                ("final_requests_cancelled", 2),
                ("final_request_errors", 1),
                ("final_sent_sessions", 3),
                ("final_completed_sessions", 2),
                ("final_cancelled_sessions", 1),
            ] {
                assert_eq!(phase[key], serde_json::json!(expected), "{key}: {phase}");
            }
            let last_update = phase["last_update_ns"]
                .as_i64()
                .unwrap_or_else(|| panic!("last_update_ns is an integer: {phase}"));
            assert!(last_update >= START_NS, "{phase}");
        }
    }

    /// The oracle reports the controller's outer lifecycle on `/api/progress`
    /// (`status.subPhase` mirrors it). Native observations support the whole
    /// ladder, not just initializing/profiling/shutdown.
    #[test]
    fn controller_progress_system_state_follows_the_observed_lifecycle_ladder() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::{
            PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressStatsV2,
            PhaseProgressV2, RunEventKindV2,
        };
        let projection = crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        );
        let progress = super::ControllerProgress::new();
        let system_state = |projection: &crate::live::web::LiveProjection,
                            progress: &super::ControllerProgress| {
            let body: serde_json::Value = serde_json::from_str(
                &super::controller_progress_body(projection, progress).unwrap(),
            )
            .unwrap();
            body["system_state"].as_str().unwrap().to_owned()
        };
        assert_eq!(system_state(&projection, &progress), "initializing");
        progress.publish("running").unwrap();
        assert_eq!(system_state(&projection, &progress), "configuring");
        projection.on_phase_state(&phase_state_event(
            1,
            0,
            "profiling",
            0,
            PhaseLifecycleStateV2::Created,
            None,
        ));
        assert_eq!(system_state(&projection, &progress), "ready");
        projection.on_phase_state(&phase_state_event(
            2,
            0,
            "profiling",
            1,
            PhaseLifecycleStateV2::Started,
            None,
        ));
        projection.on_phase_progress(&PhaseProgressV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            event: RunEventKindV2::PhaseProgress,
            sequence: 3,
            benchmark_id: "bench".to_owned(),
            phase_index: 0,
            phase_name: "profiling".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: 3,
            observed_at_ns: 1_700_000_000_000_000_000,
            stats: PhaseProgressStatsV2 {
                start_ns: Some(1_700_000_000_000_000_000),
                requests_sent: 1,
                total_expected_requests: Some(4),
                ..PhaseProgressStatsV2::default()
            },
        });
        assert_eq!(system_state(&projection, &progress), "profiling");
        for (sequence, revision, state, reason) in [
            (4_u64, 2_u64, PhaseLifecycleStateV2::SendingComplete, None),
            (
                5,
                3,
                PhaseLifecycleStateV2::Complete,
                Some(PhaseCompletionReasonV2::Completed),
            ),
        ] {
            projection.on_phase_state(&phase_state_event(
                sequence,
                0,
                "profiling",
                revision,
                state,
                reason,
            ));
        }
        // Every phase is complete, but the executor has not yet committed its
        // exports: the controller is processing results, not profiling.
        assert_eq!(system_state(&projection, &progress), "processing");
        // Cancellation is a terminal executor state, so the ladder ends at
        // shutdown exactly like completion; no `stopping` rung is observed.
        progress.publish("cancelled").unwrap();
        assert_eq!(system_state(&projection, &progress), "shutdown");
        progress.publish("completed").unwrap();
        assert_eq!(system_state(&projection, &progress), "shutdown");
    }

    /// The progress body reports each end-condition flag from the phase's own
    /// stats, so a phase that was cancelled and whose grace period expired
    /// reports both, and a forced completion does not invent a cancel-drain
    /// timeout. The final snapshot arrives after the complete transition, as
    /// the local publisher orders them.
    #[test]
    fn controller_progress_reports_independent_end_condition_flags() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::{
            PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressStatsV2,
            PhaseProgressV2, RunEventKindV2,
        };
        let projection = crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        );
        let progress = super::ControllerProgress::new();
        let mut sequence = 1_u64;
        for (phase_index, name, reason, stats) in [
            (
                0_u32,
                "cancelled_grace",
                PhaseCompletionReasonV2::GraceTimeout,
                PhaseProgressStatsV2 {
                    was_cancelled: true,
                    grace_period_timeout_triggered: true,
                    ..PhaseProgressStatsV2::default()
                },
            ),
            (
                1,
                "forced",
                PhaseCompletionReasonV2::ForceCompleted,
                PhaseProgressStatsV2 {
                    grace_period_timeout_triggered: true,
                    forced_completion: true,
                    ..PhaseProgressStatsV2::default()
                },
            ),
            (
                2,
                "forced_reason_only",
                PhaseCompletionReasonV2::ForceCompleted,
                PhaseProgressStatsV2::default(),
            ),
            (
                3,
                "grace_reason_only",
                PhaseCompletionReasonV2::GraceTimeout,
                PhaseProgressStatsV2::default(),
            ),
        ] {
            for (revision, state) in [
                PhaseLifecycleStateV2::Created,
                PhaseLifecycleStateV2::Started,
                PhaseLifecycleStateV2::SendingComplete,
                PhaseLifecycleStateV2::Complete,
            ]
            .into_iter()
            .enumerate()
            {
                projection.on_phase_state(&phase_state_event(
                    sequence,
                    phase_index,
                    name,
                    revision as u64,
                    state,
                    (state == PhaseLifecycleStateV2::Complete).then_some(reason),
                ));
                sequence += 1;
            }
            projection.on_phase_progress(&PhaseProgressV2 {
                protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
                event: RunEventKindV2::PhaseProgress,
                sequence,
                benchmark_id: "bench".to_owned(),
                phase_index,
                phase_name: name.to_owned(),
                phase_kind: PhaseKindV2::Profiling,
                revision: 4,
                observed_at_ns: 1_700_000_000_000_000_000,
                stats: PhaseProgressStatsV2 {
                    start_ns: Some(1_699_999_990_000_000_000),
                    requests_sent: 4,
                    requests_completed: 2,
                    requests_cancelled: 2,
                    total_expected_requests: Some(4),
                    ..stats
                },
            });
            sequence += 1;
        }
        let body: serde_json::Value =
            serde_json::from_str(&super::controller_progress_body(&projection, &progress).unwrap())
                .unwrap();
        for (name, expected) in [
            ("cancelled_grace", [true, true, false, false]),
            ("forced", [false, true, true, false]),
            ("forced_reason_only", [false, false, true, false]),
            ("grace_reason_only", [false, true, false, false]),
        ] {
            let phase = &body["phases"][name];
            for (key, expected) in [
                "was_cancelled",
                "grace_period_timeout_triggered",
                "forced_completion",
                "cancel_drain_timeout_triggered",
            ]
            .into_iter()
            .zip(expected)
            {
                assert_eq!(
                    phase[key],
                    serde_json::json!(expected),
                    "{name}.{key}: {phase}"
                );
            }
        }
    }

    /// A forced cancellation may finish its drain before a finite return
    /// deadline, under infinite grace, or after a real observed grace expiry.
    /// Exercise actual lifecycle latches through the reducer and HTTP boundary,
    /// including a final snapshot delivered after the complete transition.
    #[cfg(all(feature = "distributed", feature = "kube"))]
    #[tokio::test(flavor = "current_thread")]
    async fn controller_progress_forced_cancellation_preserves_actual_grace_expiry() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::clock::SimClock;
        use aiperf_core::protocol::runner_v2::event::{
            PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressStatsV2,
            PhaseProgressV2, RunEventKindV2,
        };
        use aiperf_workloads::timing::{
            GracePeriod, PhaseCompletionReason, PhaseConfig, PhaseKind, PhaseLifecycle, StopConfig,
        };
        const START_NS: i64 = 1_700_000_000_000_000_000;
        for late_snapshot in [false, true] {
            let (api, _progress, projection, _receiver, _root) = test_controller_api();
            let config =
                aiperf_kube::operator::config::OperatorConfig::from_map(&Default::default())
                    .expect("operator test configuration");
            let client = aiperf_kube::operator::http::progress_client::ProgressClient::new(
                std::rc::Rc::new(SimClock::new()),
                &config,
                &Default::default(),
            )
            .with_port(Some(i64::from(api.port)))
            .with_max_retries(Some(0))
            .with_controller_http_url_override(None);
            let mut sequence = 1;
            for (phase_index, (name, grace, expired)) in [
                ("forced_before_grace", GracePeriod::Finite(1_000), false),
                ("forced_infinite_grace", GracePeriod::Infinite, false),
                ("forced_after_grace", GracePeriod::Finite(20), true),
            ]
            .into_iter()
            .enumerate()
            {
                let clock = std::rc::Rc::new(SimClock::new());
                clock.advance_to(START_NS);
                let config = PhaseConfig::new(
                    name,
                    PhaseKind::Profiling,
                    StopConfig {
                        expected_duration_ns: Some(100),
                        ..StopConfig::default()
                    },
                )
                .with_grace_period(grace);
                let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
                lifecycle.start().unwrap();
                clock.advance_to(START_NS + 100);
                lifecycle.mark_sending_complete(true).unwrap();
                let cancel_at = START_NS + if expired { 125 } else { 110 };
                clock.advance_to(cancel_at);
                if expired {
                    assert_eq!(lifecycle.time_left_ns(true), Some(0));
                    lifecycle.mark_grace_deadline_elapsed();
                } else {
                    assert!(lifecycle.time_left_ns(true).is_none_or(|left| left > 0));
                }
                lifecycle.cancel();
                clock.advance_to(cancel_at + 5);
                lifecycle.mark_cancel_drain_timeout();
                lifecycle
                    .mark_complete(PhaseCompletionReason::ForceCompleted)
                    .unwrap();
                let snapshot = lifecycle.snapshot();
                assert_eq!(snapshot.grace_period_timeout_triggered, expired);
                assert!(
                    snapshot.timeout_triggered
                        && snapshot.was_cancelled
                        && snapshot.forced_completion
                        && snapshot.cancel_drain_timeout_triggered
                );
                let phase_index = phase_index as u32;
                for (revision, state) in [
                    PhaseLifecycleStateV2::Created,
                    PhaseLifecycleStateV2::Started,
                    PhaseLifecycleStateV2::SendingComplete,
                ]
                .into_iter()
                .enumerate()
                {
                    projection.on_phase_state(&phase_state_event(
                        sequence,
                        phase_index,
                        name,
                        revision as u64,
                        state,
                        None,
                    ));
                    sequence += 1;
                }
                let mut event = PhaseProgressV2 {
                    protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
                    event: RunEventKindV2::PhaseProgress,
                    sequence,
                    benchmark_id: "bench".to_owned(),
                    phase_index,
                    phase_name: name.to_owned(),
                    phase_kind: PhaseKindV2::Profiling,
                    revision: 4,
                    observed_at_ns: snapshot.complete_at_ns.unwrap(),
                    stats: PhaseProgressStatsV2 {
                        start_ns: snapshot.started_at_ns,
                        sent_end_ns: snapshot.sending_complete_at_ns,
                        requests_end_ns: snapshot.complete_at_ns,
                        records_end_ns: snapshot.complete_at_ns,
                        timeout_triggered: snapshot.timeout_triggered,
                        was_cancelled: snapshot.was_cancelled,
                        grace_period_timeout_triggered: snapshot.grace_period_timeout_triggered,
                        forced_completion: snapshot.forced_completion,
                        cancel_drain_timeout_triggered: snapshot.cancel_drain_timeout_triggered,
                        requests_sent: 4,
                        requests_completed: 2,
                        requests_cancelled: 2,
                        success_records: 2,
                        total_expected_requests: Some(4),
                        ..PhaseProgressStatsV2::default()
                    },
                };
                if late_snapshot {
                    // Scheduler counters freeze at Complete; only the independent
                    // end-condition flags arrive late in this ordering control.
                    let mut earlier = event.clone();
                    earlier.revision = 3;
                    earlier.stats.was_cancelled = false;
                    earlier.stats.grace_period_timeout_triggered = false;
                    earlier.stats.forced_completion = false;
                    earlier.stats.cancel_drain_timeout_triggered = false;
                    projection.on_phase_progress(&earlier);
                    sequence += 1;
                    projection.on_phase_state(&phase_state_event(
                        sequence,
                        phase_index,
                        name,
                        3,
                        PhaseLifecycleStateV2::Complete,
                        Some(PhaseCompletionReasonV2::ForceCompleted),
                    ));
                    sequence += 1;
                    event.sequence = sequence;
                }
                projection.on_phase_progress(&event);
                sequence += 1;
                if !late_snapshot {
                    projection.on_phase_state(&phase_state_event(
                        sequence,
                        phase_index,
                        name,
                        3,
                        PhaseLifecycleStateV2::Complete,
                        Some(PhaseCompletionReasonV2::ForceCompleted),
                    ));
                    sequence += 1;
                }
                let (status, _, body) = controller_get(api.port, "GET", "/api/progress");
                assert_eq!(status, 200, "{body}");
                let value: serde_json::Value = serde_json::from_str(&body).unwrap();
                let phase = &value["phases"][name];
                assert_eq!(
                    phase["grace_period_timeout_triggered"],
                    serde_json::json!(expired),
                    "{name}, late={late_snapshot}: {phase}"
                );
                for flag in [
                    "timeout_triggered",
                    "was_cancelled",
                    "forced_completion",
                    "cancel_drain_timeout_triggered",
                ] {
                    assert_eq!(phase[flag], true, "{name}.{flag}: {phase}");
                }
                assert_eq!(phase["final_requests_sent"], 4);
                assert_eq!(phase["final_requests_completed"], 2);
                assert_eq!(phase["final_requests_cancelled"], 2);
                assert_eq!(phase["final_request_errors"], 0);
                // JobProgress is decoded by the operator client, which also
                // validates phase entries; it intentionally has no Deserialize.
                let decoded = client
                    .get_progress("127.0.0.1")
                    .await
                    .expect("operator fetches and decodes progress wire");
                assert!(decoded.connection_error.is_none(), "{decoded:?}");
                let decoded = decoded
                    .phases
                    .get(name)
                    .expect("operator retains the completed phase");
                assert_eq!(decoded.grace_period_timeout_triggered, expired);
                assert!(decoded.was_cancelled);
            }
        }
    }

    /// `/api/metrics` carries the run's configuration-derived metadata (the
    /// oracle `MetricsResponse.model/endpoint_type/streaming/concurrency/
    /// request_rate`), already captured as the projection's info labels.
    #[test]
    fn controller_metrics_serves_config_derived_run_metadata() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::{
            MetricsSnapshotV2, RunEventKindV2, SnapshotCoverageV2, SnapshotScopeV2,
        };
        let labels: crate::live::web::prometheus::InfoLabels = [
            ("benchmark_id", "bench"),
            ("model", "m-a,m-b"),
            ("endpoint_type", "chat"),
            ("streaming", "true"),
            ("concurrency", "8"),
            ("request_rate", "2.5"),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .collect();
        let projection = std::sync::Arc::new(crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            labels,
        ));
        let (sender, _receiver) = std::sync::mpsc::channel();
        let api = super::start_controller_api(
            sender,
            super::ControllerProgress::new(),
            None,
            0,
            "127.0.0.1".to_owned(),
            std::sync::Arc::clone(&projection),
            std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
                "/results".into(),
                "profile_export_aiperf.json".to_owned(),
            )),
        )
        .unwrap();
        projection.on_metrics_snapshot(&MetricsSnapshotV2 {
            protocol_version: 2,
            event: RunEventKindV2::MetricsSnapshot,
            sequence: 1,
            benchmark_id: "bench".to_owned(),
            scope: SnapshotScopeV2::Run,
            revision: 0,
            observed_at_ns: 1,
            coverage: SnapshotCoverageV2 {
                worker_groups_observed: 1,
                worker_groups_expected: 1,
                stale_worker_groups: Vec::new(),
            },
            metrics: [("request_latency".to_owned(), Some(10.0))]
                .into_iter()
                .collect(),
        });
        let (status, _, body) = controller_get(api.port, "GET", "/api/metrics");
        assert_eq!(status, 200, "/api/metrics -> {body}");
        let body: serde_json::Value = serde_json::from_str(&body).expect("metrics is JSON");
        assert_eq!(body["benchmark_id"], "bench", "{body}");
        assert_eq!(
            body["aiperf_version"],
            aiperf_core::version::VERSION,
            "{body}"
        );
        assert_eq!(body["model"], "m-a,m-b", "{body}");
        assert_eq!(body["endpoint_type"], "chat", "{body}");
        assert_eq!(body["streaming"], serde_json::json!(true), "{body}");
        assert_eq!(body["concurrency"], serde_json::json!(8), "{body}");
        assert_eq!(body["request_rate"], serde_json::json!(2.5), "{body}");
    }

    /// The unversioned `/ws` stream keeps the oracle subscribe handshake: the
    /// ack echoes the requested `message_types`, `{"type":"ping"}` is answered
    /// with `{"type":"pong"}`, and malformed input is answered with an error
    /// frame rather than a silent close. By documented native contract an
    /// empty `message_types` selects the lifecycle stream (the native
    /// `kube attach` sends `[]`); it is not the oracle's "no messages".
    #[test]
    fn controller_ws_legacy_subscribe_echoes_filter_and_answers_ping() {
        let (api, progress, _projection, _receiver, _root) = test_controller_api();
        let (head, mut stream) = controller_ws_connect(api.port, "/ws", "");
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        controller_ws_send_text(&mut stream, "{\"type\":\"subscribe\",\"message_types\":[]}");
        let ack: serde_json::Value =
            serde_json::from_str(&controller_ws_read_text(&mut stream)).expect("ack is JSON");
        assert_eq!(ack["type"], "subscribed", "{ack}");
        assert_eq!(ack["message_types"], serde_json::json!([]), "{ack}");
        // Empty filter: the lifecycle stream still flows.
        let snapshot: serde_json::Value =
            serde_json::from_str(&controller_ws_read_text(&mut stream)).expect("snapshot is JSON");
        assert_eq!(snapshot["state"], "starting", "{snapshot}");
        controller_ws_send_text(&mut stream, "{\"type\":\"ping\"}");
        let pong: serde_json::Value =
            serde_json::from_str(&controller_ws_read_text(&mut stream)).expect("pong is JSON");
        assert_eq!(pong["type"], "pong", "{pong}");
        controller_ws_send_text(&mut stream, "not json");
        let error: serde_json::Value =
            serde_json::from_str(&controller_ws_read_text(&mut stream)).expect("error is JSON");
        assert_eq!(error["type"], "error", "{error}");
        progress.publish("running").unwrap();
        let update: serde_json::Value =
            serde_json::from_str(&controller_ws_read_text(&mut stream)).expect("update is JSON");
        assert_eq!(update["state"], "running", "{update}");
    }

    #[test]
    fn controller_ws_streams_real_metrics_and_honors_unsubscribe() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::{
            MetricsSnapshotV2, RunEventKindV2, SnapshotCoverageV2, SnapshotScopeV2,
        };
        let (api, progress, projection, _receiver, _root) = test_controller_api();
        // No subprotocol or Origin: this is also the canonical operator proxy path.
        let (head, mut stream) = controller_ws_connect(api.port, "/ws", "");
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        controller_ws_send_text(
            &mut stream,
            r#"{"type":"subscribe","message_types":["realtime_metrics"]}"#,
        );
        let read = |stream: &mut std::net::TcpStream| -> serde_json::Value {
            serde_json::from_str(&controller_ws_read_text(stream)).unwrap()
        };
        let ack = read(&mut stream);
        assert_eq!(
            ack["message_types"],
            serde_json::json!(["realtime_metrics"])
        );
        assert_eq!(ack["schema"], super::CONTROLLER_MESSAGES_SCHEMA);
        assert_eq!(read(&mut stream)["metrics"], serde_json::json!([]));
        progress.publish("running").unwrap(); // lifecycle must not leak through this filter
        let observe = |revision, avg| {
            projection.on_metrics_snapshot(&MetricsSnapshotV2 {
                protocol_version: 2,
                event: RunEventKindV2::MetricsSnapshot,
                sequence: revision,
                benchmark_id: "bench".to_owned(),
                scope: SnapshotScopeV2::Run,
                revision,
                observed_at_ns: revision as i64,
                coverage: SnapshotCoverageV2 {
                    worker_groups_observed: 1,
                    worker_groups_expected: 1,
                    stale_worker_groups: vec![],
                },
                metrics: [("request_latency".to_owned(), Some(avg))].into(),
            })
        };
        observe(1, 17.0);
        let metric = read(&mut stream);
        assert_eq!(metric["message_type"], "realtime_metrics");
        assert_eq!(metric["metrics"][0]["tag"], "request_latency");
        assert_eq!(metric["metrics"][0]["avg"], 17.0);
        assert_eq!(
            metric["metrics"][0]["unit"], "",
            "average-only observations do not invent units"
        );
        let rich = serde_json::from_value(serde_json::json!({
            "protocol_version":2, "event":"live_metrics", "sequence":2,
            "benchmark_id":"bench", "scope":{"kind":"run"}, "revision":2,
            "observed_at_ns":2, "coverage":{"worker_groups_observed":1,
                "worker_groups_expected":1,"stale_worker_groups":[]},
            "metrics":[{"tag":"request_latency","header":"Request Latency",
                "unit":"ms","avg":19.0,"p50":18.0,"count":3}]
        }))
        .unwrap();
        projection.on_live_metrics(&rich);
        let metric = read(&mut stream);
        assert_eq!(metric["metrics"][0]["unit"], "ms");
        assert_eq!(metric["metrics"][0]["avg"], 19.0);
        assert_eq!(metric["metrics"][0]["p50"], 18.0);
        controller_ws_send_text(
            &mut stream,
            r#"{"type":"unsubscribe","message_types":["realtime_metrics"]}"#,
        );
        let ack = read(&mut stream);
        assert_eq!(ack["type"], "unsubscribed");
        assert_eq!(
            ack["message_types"],
            serde_json::json!(["realtime_metrics"])
        );
        observe(3, 99.0);
        controller_ws_send_text(&mut stream, r#"{"type":"ping"}"#);
        assert_eq!(read(&mut stream), serde_json::json!({"type":"pong"}));
    }

    #[test]
    fn controller_ws_reports_unavailable_server_metrics_and_malformed_frames() {
        let (api, _progress, _projection, _receiver, _root) = test_controller_api();
        let (_, mut stream) = controller_ws_connect(api.port, "/ws", "");
        controller_ws_send_text(
            &mut stream,
            r#"{"type":"subscribe","message_types":["realtime_server_metrics"]}"#,
        );
        let read = |stream: &mut std::net::TcpStream| -> serde_json::Value {
            serde_json::from_str(&controller_ws_read_text(stream)).unwrap()
        };
        let error = read(&mut stream);
        assert_eq!(error["code"], "unsupported_message_type");
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains("realtime_server_metrics")
        );
        controller_ws_send_text(
            &mut stream,
            r#"{"type":"subscribe","message_types":["realtime_metrics","realtime_server_metrics"]}"#,
        );
        assert_eq!(
            read(&mut stream)["message_types"],
            serde_json::json!(["realtime_metrics"])
        );
        assert_eq!(read(&mut stream)["code"], "unsupported_message_type");
        assert_eq!(read(&mut stream)["message_type"], "realtime_metrics");
        for (payload, code) in [
            ("bad", "invalid_json"),
            ("[]", "invalid_payload"),
            (
                r#"{"type":"subscribe","message_types":[1]}"#,
                "invalid_message_types",
            ),
            (r#"{"type":"missing"}"#, "unknown_command"),
        ] {
            controller_ws_send_text(&mut stream, payload);
            assert_eq!(read(&mut stream)["code"], code);
        }
        controller_ws_send_frame(&mut stream, 2, b"binary");
        assert_eq!(read(&mut stream)["code"], "invalid_frame");
        controller_ws_send_frame(&mut stream, 9, b"transport ping");
        assert_eq!(controller_ws_read_text(&mut stream), "transport ping");
        controller_ws_send_text(&mut stream, r#"{"type":"ping"}"#);
        assert_eq!(read(&mut stream)["type"], "pong");
    }

    #[test]
    fn controller_ws_caps_unsubscribed_connections_before_upgrade() {
        let (api, _progress, _projection, _receiver, _root) = test_controller_api();
        let held: Vec<_> = (0..aiperf_results::live_view::bounds::MAX_SUBSCRIBERS_PER_PROJECTION)
            .map(|_| {
                let (head, stream) = controller_ws_connect(api.port, "/ws", "");
                assert!(head.starts_with("HTTP/1.1 101"), "{head}");
                stream
            })
            .collect();
        let (head, _stream) = controller_ws_connect(api.port, "/ws", "");
        assert!(head.starts_with("HTTP/1.1 503"), "{head}");
        drop(held);
    }

    #[test]
    fn controller_lifecycle_join_discards_history_before_its_snapshot() {
        let progress = super::ControllerProgress::new();
        progress.publish("running").unwrap();
        let (mut receiver, snapshot) = progress.subscribe_snapshot().unwrap();
        assert_eq!(snapshot, super::controller_lifecycle_frame("running"));
        progress.publish("completed").unwrap();
        assert_eq!(
            receiver.try_recv().unwrap(),
            super::controller_lifecycle_frame("completed")
        );
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn controller_ws_wildcard_allows_selective_unsubscribe() {
        let mut filter = super::LegacyWsFilter::default();
        filter.handle(r#"{"type":"subscribe","message_types":["*"]}"#);
        filter.handle(r#"{"type":"unsubscribe","message_types":["system_state"]}"#);
        assert!(!filter.delivers("system_state"));
        assert!(filter.delivers("realtime_metrics"));
        filter.handle(r#"{"type":"unsubscribe"}"#);
        assert!(!filter.delivers("realtime_metrics"));
    }

    #[test]
    fn controller_api_host_honors_authored_exposure_and_defaults_local() {
        assert_eq!(super::controller_api_host(None, false), "127.0.0.1");
        assert_eq!(super::controller_api_host(None, true), "0.0.0.0");
        assert_eq!(
            super::controller_api_host(Some("127.0.0.2"), true),
            "127.0.0.2"
        );
        assert_eq!(
            super::controller_api_host(Some("0.0.0.0"), false),
            "0.0.0.0"
        );
        #[cfg(target_os = "linux")]
        {
            let (sender, _receiver) = std::sync::mpsc::channel();
            let api = super::start_controller_api(
                sender,
                super::ControllerProgress::new(),
                None,
                0,
                "127.0.0.2".to_owned(),
                std::sync::Arc::new(crate::live::web::LiveProjection::new(
                    crate::live::web::run_identity("bind-test"),
                    Default::default(),
                )),
                std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
                    "/results".into(),
                    "profile_export_aiperf.json".to_owned(),
                )),
            )
            .unwrap();
            assert!(
                std::net::TcpStream::connect((std::net::Ipv4Addr::new(127, 0, 0, 2), api.port))
                    .is_ok()
            );
            assert!(
                std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, api.port)).is_err()
            );
        }
    }

    #[test]
    fn controller_exports_marker_survives_failed_or_cancelled_terminal() {
        let root = tempfile::tempdir().unwrap();
        let marker = root.path().join("ready");
        let progress = super::ControllerProgress::new().with_ready_marker(marker.clone());
        std::fs::write(
            &marker,
            br#"{"ready":true,"was_cancelled":true,"partial":false,"terminal_phase":"Cancelled"}"#,
        )
        .unwrap();
        let projection = crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            Default::default(),
        );
        for state in ["failed", "cancelled"] {
            progress.publish(state).unwrap();
            let body: serde_json::Value = serde_json::from_str(
                &super::controller_progress_body(&projection, &progress).unwrap(),
            )
            .unwrap();
            assert_eq!(body["results_exported"], true, "{state}");
        }
    }

    #[test]
    fn controller_does_not_adopt_prior_ready_markers() {
        for prior in [
            br#"{"ready":true,"was_cancelled":true,"partial":false,"terminal_phase":"Cancelled"}"#
                .as_slice(),
            b"not JSON".as_slice(),
        ] {
            let root = tempfile::tempdir().unwrap();
            let marker = root.path().join("ready");
            std::fs::write(&marker, prior).unwrap();
            let progress = super::ControllerProgress::new().with_ready_marker(marker.clone());
            let projection = crate::live::web::LiveProjection::new(
                crate::live::web::run_identity("bench"),
                Default::default(),
            );
            for state in ["starting", "running", "failed", "cancelled"] {
                progress.publish(state).unwrap();
                let body: serde_json::Value = serde_json::from_str(
                    &super::controller_progress_body(&projection, &progress).unwrap(),
                )
                .unwrap();
                assert_eq!(body["results_exported"], false, "{state}");
            }
            assert_eq!(
                std::fs::read(&marker).unwrap(),
                prior,
                "prior artifacts stay intact"
            );
            // Even later replacement cannot erase the invocation's failed
            // absence proof and make an older results directory current.
            std::fs::write(&marker, br#"{"ready":true}"#).unwrap();
            assert!(!progress.ready_marker_committed());
        }
    }

    #[test]
    fn controller_rejects_new_malformed_or_nonready_markers() {
        for payload in [
            b"not JSON".as_slice(),
            br#"{}"#.as_slice(),
            br#"{"ready":"true"}"#.as_slice(),
            br#"{"ready":false}"#.as_slice(),
        ] {
            let root = tempfile::tempdir().unwrap();
            let marker = root.path().join("ready");
            let progress = super::ControllerProgress::new().with_ready_marker(marker.clone());
            std::fs::write(&marker, payload).unwrap();
            assert!(!progress.ready_marker_committed());
        }
    }

    #[cfg(unix)]
    #[test]
    fn controller_does_not_follow_a_new_ready_marker_symlink() {
        let root = tempfile::tempdir().unwrap();
        let marker = root.path().join("ready");
        let progress = super::ControllerProgress::new().with_ready_marker(marker.clone());
        let target = root.path().join("target");
        std::fs::write(&target, br#"{"ready":true}"#).unwrap();
        std::os::unix::fs::symlink(target, marker).unwrap();
        assert!(!progress.ready_marker_committed());
    }

    #[test]
    fn controller_failed_terminal_shutdown_ack_survives_consumed_wakeup() {
        let (api, progress, projection, receiver, _root) = test_controller_api();
        // The reader can expose a terminal failure before supervision reaps.
        progress
            .publish_terminal_failure(super::TerminalFailure {
                stage: None,
                code: None,
                message: "failed".into(),
            })
            .unwrap();
        use std::io::{Read, Write};
        let mut stream =
            std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, api.port)).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        stream.write_all(b"POST /api/shutdown HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n").unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        receiver
            .try_recv()
            .expect("supervision consumed the one wakeup");
        assert!(
            progress
                .shutdown_acknowledged
                .load(std::sync::atomic::Ordering::Acquire)
        );
        progress.publish("cancelled").unwrap();
        assert_eq!(
            progress.snapshot().unwrap(),
            super::controller_lifecycle_frame("failed")
        );
        let outcome = super::ControllerReapOutcome::new(Some(1), Some(130), false)
            .reconcile(&progress)
            .unwrap();
        assert!(outcome.is_failed());
        assert_eq!(outcome.code, 130);
        // Retention must not wait for a second notification (600 seconds).
        super::retain_controller_results(
            api,
            &progress,
            &receiver,
            None,
            Some("k8s"),
            false,
            &crate::signals::ChildPid::default(),
        );
        assert_eq!(projection.metric_rows().len(), 0);
    }

    /// An authored `AIPERF_API_SERVER_CORS_ORIGINS` was an oracle opt-in. The
    /// native controller serves no CORS, so a non-empty value other than `[]`
    /// is refused by name with migration guidance instead of silently ignored. The refusal
    /// belongs to the environment-validation chain that precedes reading the
    /// mounted run, so no run file is needed to observe it.
    #[test]
    fn controller_refuses_a_nonempty_cors_origin_env_by_name() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::controller_refuses_a_nonempty_cors_origin_env_by_name"
            ),
            &[(
                "AIPERF_API_SERVER_CORS_ORIGINS",
                Some("https://dashboard.example"),
            )],
        ) {
            return;
        }
        let message = format!(
            "{:#}",
            super::run_controller(&[]).expect_err("a CORS origin list must be refused")
        );
        assert!(
            message.contains("AIPERF_API_SERVER_CORS_ORIGINS"),
            "the refusal names the variable: {message}"
        );
        assert!(
            message.contains("not supported") || message.contains("unsupported"),
            "the refusal says CORS is not supported: {message}"
        );
    }

    /// The oracle parses every documented service/worker setting at startup,
    /// so an out-of-range event-loop health interval fails closed by name
    /// (`AIPERF_SERVICE_EVENT_LOOP_HEALTH_INTERVAL` is bounded 0.05..=10).
    #[test]
    fn controller_validates_the_event_loop_health_interval_env() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::controller_validates_the_event_loop_health_interval_env"
            ),
            &[("AIPERF_SERVICE_EVENT_LOOP_HEALTH_INTERVAL", Some("0.01"))],
        ) {
            return;
        }
        let message = format!(
            "{:#}",
            super::run_controller(&[]).expect_err("an out-of-range interval must be refused")
        );
        assert!(
            message.contains("AIPERF_SERVICE_EVENT_LOOP_HEALTH_INTERVAL"),
            "{message}"
        );
    }

    /// `AIPERF_WORKER_HIGH_LOAD_CPU_USAGE` is bounded 50..=100 (default 85).
    #[test]
    fn controller_validates_the_worker_high_load_cpu_env() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::controller_validates_the_worker_high_load_cpu_env"
            ),
            &[("AIPERF_WORKER_HIGH_LOAD_CPU_USAGE", Some("10"))],
        ) {
            return;
        }
        let message = format!(
            "{:#}",
            super::run_controller(&[]).expect_err("an out-of-range threshold must be refused")
        );
        assert!(
            message.contains("AIPERF_WORKER_HIGH_LOAD_CPU_USAGE"),
            "{message}"
        );
    }

    #[cfg(feature = "kube")]
    fn operator_progress_client(
        port: u16,
    ) -> aiperf_kube::operator::http::progress_client::ProgressClient {
        let config =
            aiperf_kube::operator::config::OperatorConfig::from_map(&Default::default()).unwrap();
        aiperf_kube::operator::http::progress_client::ProgressClient::new(
            std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
            &config,
            &Default::default(),
        )
        .with_port(Some(i64::from(port)))
        .with_max_retries(Some(0))
        .with_controller_http_url_override(None)
    }

    /// The operator's `ProgressClient::check_health` probes `/healthz` on the
    /// controller API port; against the real controller listener it must see a
    /// healthy controller.
    #[cfg(feature = "kube")]
    #[tokio::test(flavor = "current_thread")]
    async fn operator_progress_client_health_check_reaches_the_live_controller() {
        let (api, _progress, _projection, _receiver, _root) = test_controller_api();
        let client = operator_progress_client(api.port);
        assert!(
            client
                .check_health("127.0.0.1")
                .await
                .expect("health probe transport"),
            "the controller's /healthz must satisfy the operator's health check"
        );
    }

    /// Producer-to-consumer: the typed operator client reads a cancelled
    /// phase's cancellation, final counters and last update from the real
    /// controller listener, which `elapsedTimeSeconds`/`wasCancelled` need.
    #[cfg(feature = "kube")]
    #[tokio::test(flavor = "current_thread")]
    async fn operator_progress_client_reads_cancellation_and_elapsed_inputs() {
        use crate::live::observation::LiveObservation;
        use aiperf_core::protocol::runner_v2::event::{
            PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressStatsV2,
            PhaseProgressV2, RunEventKindV2,
        };
        let (api, _progress, projection, _receiver, _root) = test_controller_api();
        projection.on_phase_progress(&PhaseProgressV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            event: RunEventKindV2::PhaseProgress,
            sequence: 1,
            benchmark_id: "bench".to_owned(),
            phase_index: 0,
            phase_name: "profiling".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: 0,
            observed_at_ns: 1_700_000_000_000_000_000,
            stats: PhaseProgressStatsV2 {
                start_ns: Some(1_699_999_990_000_000_000),
                sent_end_ns: Some(1_700_000_000_000_000_000),
                requests_end_ns: Some(1_700_000_000_000_000_000),
                records_end_ns: Some(1_700_000_000_000_000_000),
                requests_sent: 7,
                requests_completed: 5,
                requests_cancelled: 2,
                total_expected_requests: Some(7),
                ..PhaseProgressStatsV2::default()
            },
        });
        for (revision, state) in [
            PhaseLifecycleStateV2::Created,
            PhaseLifecycleStateV2::Started,
            PhaseLifecycleStateV2::SendingComplete,
            PhaseLifecycleStateV2::Complete,
        ]
        .into_iter()
        .enumerate()
        {
            projection.on_phase_state(&phase_state_event(
                2 + revision as u64,
                0,
                "profiling",
                revision as u64,
                state,
                (state == PhaseLifecycleStateV2::Complete)
                    .then_some(PhaseCompletionReasonV2::Cancelled),
            ));
        }
        let client = operator_progress_client(api.port);
        let progress = client.get_progress("127.0.0.1").await.unwrap();
        let stats = progress.primary_phase_stats().expect("profiling phase");
        assert!(stats.was_cancelled, "a cancelled phase reads as cancelled");
        assert_eq!(stats.final_requests_cancelled, Some(2));
        let start = stats.start_ns.expect("start_ns");
        assert!(
            stats.last_update_ns.is_some_and(|last| last >= start),
            "last_update_ns drives elapsedTimeSeconds: {:?}",
            stats.last_update_ns
        );
    }

    #[cfg(unix)]
    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_results_service_canonicalizes_the_authorized_artifact_root() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::controller_results_service_canonicalizes_the_authorized_artifact_root"
            ),
            &[
                ("AIPERF_DISTRIBUTED_LAUNCHER", Some("k8s")),
                ("AIPERF_COMPRESSION_GZIP_LEVEL", Some("6")),
                ("AIPERF_COMPRESSION_ZSTD_LEVEL", Some("3")),
                ("AIPERF_COMPRESSION_CHUNK_SIZE", Some("65536")),
            ],
        ) {
            return;
        }
        let directory = tempfile::tempdir().expect("artifact directory");
        let report = br#"{"summary":{"start_time":1,"end_time":2},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::write(directory.path().join("aiperf-v2.json"), report).expect("committed report");
        let aliases = tempfile::tempdir().expect("alias parent");
        let alias = aliases.path().join("alias");
        std::os::unix::fs::symlink(directory.path(), &alias).expect("artifact root alias");
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        run.artifact_dir = alias;
        let results = super::controller_results_service(&run).expect("canonical artifact root");
        results.note_runtime_metadata(Some(0), None, Vec::new(), Vec::new());
        results.finalize(true);
        let status = results
            .status_at(0)
            .expect("symlinked authorized root serves results");
        assert_eq!(status["status"], "complete");
        assert_eq!(status["results"]["results"]["start_ns"], 1);

        run.artifact_dir = aliases.path().join("missing");
        let missing = super::controller_results_service(&run)
            .expect("controller construction tolerates a not-yet-created artifact root");
        assert_eq!(
            missing.status_at(0).expect("pre-finalization status")["status"],
            "running"
        );
        missing.finalize(true);
        assert!(
            missing.status_at(0).is_err(),
            "a missing finalized root is an operational error, not an empty late result"
        );
    }

    #[cfg(unix)]
    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn slurm_controller_results_retry_a_missing_alias_and_serve_the_public_routes() {
        if crate::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::slurm_controller_results_retry_a_missing_alias_and_serve_the_public_routes"
            ),
            &[
                ("AIPERF_DISTRIBUTED_LAUNCHER", Some("slurm")),
                ("AIPERF_COMPRESSION_GZIP_LEVEL", Some("6")),
                ("AIPERF_COMPRESSION_ZSTD_LEVEL", Some("3")),
                ("AIPERF_COMPRESSION_CHUNK_SIZE", Some("65536")),
            ],
        ) {
            return;
        }
        let directory = tempfile::tempdir().expect("artifact parent");
        let target = directory.path().join("target");
        let alias = directory.path().join("alias");
        std::os::unix::fs::symlink(&target, &alias).expect("artifact root alias");
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        run.artifact_dir = alias;
        let results = super::controller_results_service(&run).expect("SLURM results");
        results.note_runtime_metadata(Some(0), None, Vec::new(), Vec::new());
        results.finalize(true);
        let (sender, _receiver) = std::sync::mpsc::channel();
        let progress = super::ControllerProgress::new();
        let projection = std::sync::Arc::new(crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        ));
        let api = super::start_controller_api(
            sender,
            progress,
            None,
            0,
            "127.0.0.1".to_owned(),
            projection,
            results,
        )
        .expect("controller API");

        let (status, _, body) = controller_get(api.port, "GET", "/api/results");
        assert_eq!(status, 200, "{body}");
        let body: serde_json::Value = serde_json::from_str(&body).expect("missing status JSON");
        assert_eq!(body["status"], "incomplete");
        let (status, _, body) = controller_get(api.port, "GET", "/api/results/list");
        assert_eq!(status, 200, "{body}");
        let body: serde_json::Value = serde_json::from_str(&body).expect("missing listing JSON");
        assert_eq!(body["ready"], false);
        assert_eq!(body["files"], serde_json::json!([]));
        let (status, _, body) =
            controller_get(api.port, "GET", "/api/results/files/aiperf-v2.json");
        assert_eq!(status, 404, "{body}");

        let report = br#"{"summary":{"start_time":1,"end_time":2},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::create_dir(&target).expect("create late artifact root");
        std::fs::write(target.join("aiperf-v2.json"), report).expect("committed report");
        std::fs::write(target.join(crate::local_results::READY_MARKER), b"{}")
            .expect("ready marker");
        let (status, _, body) = controller_get(api.port, "GET", "/api/results");
        assert_eq!(status, 200, "{body}");
        let body: serde_json::Value = serde_json::from_str(&body).expect("retried status JSON");
        assert_eq!(body["status"], "complete");
        assert_eq!(body["results"]["results"]["start_ns"], 1);
        let (status, _, body) = controller_get(api.port, "GET", "/api/results/list");
        assert_eq!(status, 200, "{body}");
        let body: serde_json::Value = serde_json::from_str(&body).expect("retried listing JSON");
        assert_eq!(body["ready"], true);
        assert!(
            body["files"].as_array().is_some_and(|files| {
                files.iter().any(|entry| entry["name"] == "aiperf-v2.json")
            }),
            "published report must appear in the retried listing: {body}"
        );
        let (status, _, body) =
            controller_get(api.port, "GET", "/api/results/files/aiperf-v2.json");
        assert_eq!(status, 200, "{body}");
        assert_eq!(body.as_bytes(), report);
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_results_route_serves_a_failed_committed_report_without_a_marker() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let report = br#"{"summary":{"start_time":1,"end_time":2},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
            .expect("committed report");
        let results = std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        results.note_runtime_metadata(
            Some(40),
            Some("request outcome failed".to_owned()),
            Vec::new(),
            Vec::new(),
        );
        results.finalize(false);
        let (sender, _receiver) = std::sync::mpsc::channel();
        let progress = super::ControllerProgress::new();
        let projection = std::sync::Arc::new(crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        ));
        let api = super::start_controller_api(
            sender,
            progress,
            None,
            0,
            "127.0.0.1".to_owned(),
            projection,
            results,
        )
        .expect("controller API");
        let (status, _, body) = controller_get(api.port, "GET", "/api/results");
        assert_eq!(status, 200, "{body}");
        let body: serde_json::Value = serde_json::from_str(&body).expect("results JSON");
        assert_eq!(body["status"], "complete");
        assert_eq!(body["results"]["results"]["start_ns"], 41);
        assert_eq!(
            body["results"]["results"]["incomplete_reason"],
            "request outcome failed"
        );
        let (status, _, _) = controller_get(api.port, "POST", "/api/results");
        assert_eq!(status, 405);
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn evicted_worker_committed_error_reaches_results_with_runtime_metadata() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let report = br#"{"summary":{"start_time":1,"end_time":2},"metrics":{"request_count":{"type":"counter","unit":"requests","series":[{"stats":{"total":1}}]}}}"#;
        std::fs::write(directory.path().join("profile_export_aiperf.json"), report)
            .expect("committed report");
        let source = anyhow::anyhow!("worker group 1 evicted");
        let committed = anyhow::Error::new(
            aiperf_engine::distributed::controller::DistributedReportCommittedError {
                report_path: directory.path().join("aiperf-v2.json"),
                message: "distributed post-commit finalization failed".to_owned(),
                source,
                run_origin_utc_ns: Some(40),
                incomplete_reason: Some("worker group 1 evicted".to_owned()),
            },
        );
        let (origin, reason) = crate::execute_mode::distributed_committed_metadata(&committed);
        assert_eq!(origin, Some(40));
        assert_eq!(reason.as_deref(), Some("worker group 1 evicted"));

        let results = std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        results.note_runtime_metadata(origin, reason, Vec::new(), Vec::new());
        results.finalize(false);
        let (sender, _receiver) = std::sync::mpsc::channel();
        let progress = super::ControllerProgress::new();
        let projection = std::sync::Arc::new(crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        ));
        let api = super::start_controller_api(
            sender,
            progress,
            None,
            0,
            "127.0.0.1".to_owned(),
            projection,
            results,
        )
        .expect("controller API");
        let (status, _, body) = controller_get(api.port, "GET", "/api/results");
        assert_eq!(status, 200, "{body}");
        let body: serde_json::Value = serde_json::from_str(&body).expect("results JSON");
        assert_eq!(body["status"], "complete");
        assert_eq!(body["results"]["results"]["start_ns"], 41);
        assert_eq!(
            body["results"]["results"]["incomplete_reason"],
            "worker group 1 evicted"
        );
    }

    #[cfg(feature = "distributed")]
    struct ControllerReleaseOnDrop(std::sync::Arc<crate::local_results::TestStall>);

    #[cfg(feature = "distributed")]
    impl Drop for ControllerReleaseOnDrop {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    #[cfg(feature = "distributed")]
    fn run_stalled_controller_shutdown_case(whole_handler: bool) {
        let (stall, started, dropped) = crate::local_results::TestStall::new();
        let stall = std::sync::Arc::new(stall);
        let _release = ControllerReleaseOnDrop(stall.clone());
        if whole_handler {
            crate::local_results::install_offload_stall(stall.clone());
        } else {
            crate::local_results::install_reader_stall(stall.clone());
        }
        let directory = tempfile::tempdir().expect("artifact directory");
        std::fs::write(directory.path().join(".aiperf_results_ready.json"), b"{}")
            .expect("ready marker");
        std::fs::write(directory.path().join("profile_export_aiperf.json"), b"{}").expect("report");
        let results = std::sync::Arc::new(crate::local_results::ResultsService::kubernetes(
            directory.path().to_owned(),
            "profile_export_aiperf.json".to_owned(),
        ));
        let (sender, _receiver) = std::sync::mpsc::channel();
        let progress = super::ControllerProgress::new();
        let projection = std::sync::Arc::new(crate::live::web::LiveProjection::new(
            crate::live::web::run_identity("bench"),
            crate::live::web::prometheus::InfoLabels::new(),
        ));
        let api = super::start_controller_api(
            sender,
            progress,
            None,
            0,
            "127.0.0.1".to_owned(),
            projection,
            results,
        )
        .expect("controller API");
        let port = api.port;
        let path = if whole_handler {
            "/api/results/list"
        } else {
            "/api/results/files/profile_export_aiperf.json"
        };
        let client = std::thread::spawn(move || {
            let mut stream = std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
                .expect("connect stalled controller client");
            use std::io::{Read, Write};
            write!(
                stream,
                "GET {path} HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n"
            )
            .expect("write stalled controller request");
            let mut response = Vec::new();
            let _ = stream.read_to_end(&mut response);
        });
        started
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("stalled operation started");
        let (shutdown_tx, shutdown_rx) = std::sync::mpsc::sync_channel(1);
        let shutdown = std::thread::spawn(move || {
            drop(api);
            let _ = shutdown_tx.send(());
        });
        shutdown_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("controller shutdown completes before release");
        stall.release();
        shutdown.join().expect("controller shutdown thread");
        client.join().expect("stalled controller client");
        dropped
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("reader or handler dropped after release");
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn stalled_streamed_result_does_not_hold_controller_shutdown() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                "stalled_streamed_result_does_not_hold_controller_shutdown"
            ),
            &[],
        ) {
            return;
        }
        run_stalled_controller_shutdown_case(false);
    }

    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn stalled_whole_handler_does_not_hold_controller_shutdown() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                "stalled_whole_handler_does_not_hold_controller_shutdown"
            ),
            &[],
        ) {
            return;
        }
        run_stalled_controller_shutdown_case(true);
    }

    /// One raw HTTP exchange with the controller listener.
    fn controller_get(port: u16, method: &str, path: &str) -> (u16, String, String) {
        use std::io::{Read, Write};
        let mut stream =
            std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        // A body-bearing method needs explicit framing; the GET probes do not.
        let framing = if method == "GET" {
            ""
        } else {
            "Content-Length: 0\r\n"
        };
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{framing}Connection: close\r\n\r\n"
        )
        .unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).unwrap();
        let (head, body) = raw
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("{method} {path} has no body separator: {raw}"));
        let status = head
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or_else(|| panic!("{method} {path} has no status: {head}"));
        let content_type = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-type")
                    .then(|| value.trim().to_owned())
            })
            .unwrap_or_default();
        (status, content_type, body.to_owned())
    }

    /// The controller listener serves the operator's lifecycle/progress
    /// routes and the oracle results contract. Unrelated routes stay
    /// refused rather than receiving similarly named but different answers.
    #[cfg(feature = "distributed")]
    #[test]
    #[cfg(feature = "distributed")]
    fn controller_api_serves_its_published_routes_and_refuses_the_retired_ones() {
        let (api, _progress, _projection, _receiver, _root) = test_controller_api();
        let port = api.port;

        // Served: the operator's lifecycle, progress and live-view polls.
        let (status, content_type, body) = controller_get(port, "GET", "/api/status");
        assert_eq!(status, 200, "/api/status -> {body}");
        assert_eq!(content_type, "application/json", "/api/status");
        let body: serde_json::Value = serde_json::from_str(&body).expect("status is JSON");
        assert_eq!(body["message_type"], "system_state", "{body}");

        let (status, content_type, body) = controller_get(port, "GET", "/api/progress");
        assert_eq!(status, 200, "/api/progress -> {body}");
        assert_eq!(content_type, "application/json", "/api/progress");
        let body: serde_json::Value = serde_json::from_str(&body).expect("progress is JSON");
        assert!(body.get("phases").is_some(), "{body}");
        assert!(body.get("workers").is_some(), "{body}");

        let (status, content_type, body) = controller_get(port, "GET", "/live-view");
        assert_eq!(status, 200, "/live-view -> {body}");
        assert_eq!(content_type, "application/json", "/live-view");
        let body: serde_json::Value = serde_json::from_str(&body).expect("live-view is JSON");
        assert_eq!(
            body["schema"],
            aiperf_results::live_view::schema::LIVE_VIEW_SCHEMA
        );
        assert_eq!(body["identity"]["id"], "bench");

        // Served but refusing until a metrics snapshot exists: an unobserved
        // table must never be reported as a measured one.
        let (status, content_type, body) = controller_get(port, "GET", "/api/metrics");
        assert_eq!(status, 503, "/api/metrics -> {body}");
        assert_eq!(content_type, "application/json", "/api/metrics");
        assert_eq!(body, r#"{"error":"metrics_unavailable"}"#);

        let (status, content_type, body) = controller_get(port, "GET", "/api/results");
        assert_eq!(status, 200, "/api/results -> {body}");
        assert_eq!(content_type, "application/json");
        let body: serde_json::Value = serde_json::from_str(&body).expect("results is JSON");
        assert_eq!(
            body,
            serde_json::json!({"status":"running", "results":null})
        );

        let (status, content_type, body) = controller_get(port, "GET", "/api/results/list");
        assert_eq!(status, 200, "/api/results/list -> {body}");
        assert_eq!(content_type, "application/json");
        let body: serde_json::Value = serde_json::from_str(&body).expect("listing is JSON");
        assert_eq!(body["files"], serde_json::json!([]));
        assert_eq!(body["ready"], false);

        let (status, content_type, body) =
            controller_get(port, "GET", "/api/results/files/..%2F..%2Fetc%2Fpasswd");
        assert_eq!(status, 400, "traversal -> {body}");
        assert_eq!(content_type, "application/json");

        // Unrelated retired routes stay refused with a JSON 404.
        for path in [
            "/api/config",
            "/api/run",
            "/api/workers",
            "/api/server-metrics",
            "/api/dataset/data",
            "/api/dataset/index",
            "/api/dataset/state",
            "/api/debug/pod-states",
            "/api/debug/worker-startup-states",
            "/docs",
            "/redoc",
            "/openapi.json",
        ] {
            let (status, content_type, body) = controller_get(port, "GET", path);
            assert_eq!(status, 404, "{path} -> {body}");
            assert_eq!(content_type, "application/json", "{path}");
            assert_eq!(body, r#"{"error":"not found"}"#, "{path}");
        }

        // A retired POST-only route is refused by the same closed table
        // rather than reaching a handler.
        let (status, _, body) = controller_get(port, "POST", "/api/results/upload/x.jsonl");
        assert_eq!(status, 404, "/api/results/upload -> {body}");
    }
}
