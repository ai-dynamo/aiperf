// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request JSONL generated from native metric records.
//!
//! Convergence and detailed-aggregation consumers require the
//! `MetricRecordInfo` wire shape. Every value is produced by the same
//! [`crate::metrics::MetricsAccumulator`] used for native-v2 aggregation.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::metrics::MetricsAccumulator;
use crate::results_layout::fsync_directory;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::exchange::dispatch::ObservedLoadReport;
use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
use aiperf_core::model::exchange::dispatch::TransportFallbackReason;
use aiperf_core::model::exchange::dispatch::TransportRoute;
use aiperf_core::model::exchange::measure::BinaryResponse;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::RichTraceData;
use aiperf_core::model::exchange::measure::SseFieldName;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::model::exchange::measure::TextResponse;
use aiperf_core::model::exchange::redact::redact_header_map;
use aiperf_core::model::metrics::captured::{CapturedRecord, InputSession};
use aiperf_core::model::metrics::export_order::{
    MetricExportOrder, reference_record_metric_filters,
};
use aiperf_core::model::metrics::outcome::GENERIC_REQUEST_FAILURE_MESSAGE;
use aiperf_core::model::metrics::{
    MetricFlags, MetricSpec, MetricValue, MetricsConfig, MetricsStorageMode, Phase, RecordIngest,
    RecordMetricColumn, record_worker_id,
};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use aiperf_core::model::report::report_output::ReportError;
use anyhow::{Context, Result};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE as BASE64_URL_SAFE;
use indexmap::IndexMap;
use serde::Serialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use uuid::Uuid;

/// Create (truncating) one export file, creating its parent directory first.
///
/// `dir_what` / `file_what` are the `with_context` subjects for the
/// `create_dir_all` and `File::create` operations; each caller supplies its own
/// values to preserve per-writer error text.
pub fn create_export_writer(
    path: &Path,
    dir_what: &str,
    file_what: &str,
) -> Result<BufWriter<File>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {dir_what} {}", parent.display()))?;
    }
    let file =
        File::create(path).with_context(|| format!("creating {file_what} {}", path.display()))?;
    Ok(BufWriter::new(file))
}

fn record_artifact_location(path: &Path) -> Result<(&Path, &str)> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .ok_or_else(|| anyhow::anyhow!("record artifact path has no UTF-8 file name"))?;
    Ok((parent, filename))
}

/// Create an unnamed sibling staging file. The final destination is untouched
/// until [`publish_staged_record_file`] commits the complete generation.
pub(crate) fn create_staged_record_file(
    path: &Path,
    dir_what: &str,
    file_what: &str,
) -> Result<File> {
    let (parent, _) = record_artifact_location(path)?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("creating {dir_what} {}", parent.display()))?;
    tempfile::tempfile_in(parent).with_context(|| {
        format!(
            "creating private staging file for {file_what} in {}",
            parent.display()
        )
    })
}

pub(crate) fn create_staged_record_writer(
    path: &Path,
    dir_what: &str,
    file_what: &str,
) -> Result<BufWriter<File>> {
    create_staged_record_file(path, dir_what, file_what).map(BufWriter::new)
}

/// Temporary-file family of record artifact publications
/// (`.record-artifact.<pid>.<seq>.tmp`).
const RECORD_TEMPORARY_PREFIX: &str = ".record-artifact";

/// Publish a completed staging file through the shared descriptor-relative,
/// no-follow atomic replacement helper.
///
/// The stage is anonymous (unlinked), so a crash before publication leaves
/// nothing behind, but publishing copies it into a named temporary beside the
/// destination: one extra write of the payload and, until the rename, both
/// copies on disk. Naming the stage up front would avoid the copy at the cost
/// of leftover temporaries after a crash. On Linux the copy runs in-kernel
/// (`copy_file_range`).
pub(crate) fn publish_staged_record_file(
    path: &Path,
    file_what: &str,
    staged: &mut File,
) -> Result<()> {
    staged
        .seek(SeekFrom::Start(0))
        .with_context(|| format!("rewinding staged {file_what} {}", path.display()))?;
    let (parent, filename) = record_artifact_location(path)?;
    aiperf_core::fsio::atomic_replace::publish(
        parent,
        filename,
        RECORD_TEMPORARY_PREFIX,
        |destination| std::io::copy(staged, destination).map(|_| ()),
    )
    .with_context(|| format!("publishing {file_what} {}", path.display()))
}

pub(crate) fn publish_staged_record_writer(
    path: &Path,
    file_what: &str,
    writer: &mut BufWriter<File>,
) -> Result<()> {
    writer
        .flush()
        .with_context(|| format!("flushing {file_what} {}", path.display()))?;
    publish_staged_record_file(path, file_what, writer.get_mut())
}

/// Remove an earlier generation when the resolved empty-result contract calls
/// for no artifact. Unsafe destination leaves are refused without following them.
pub(crate) fn discard_previous_record_artifact(path: &Path, file_what: &str) -> Result<()> {
    let (parent, filename) = record_artifact_location(path)?;
    aiperf_core::fsio::atomic_replace::discard_previous(parent, filename)
        .with_context(|| format!("discarding previous {file_what} {}", path.display()))
}

#[cfg(test)]
thread_local! {
    static FAIL_RECORD_TEXT_EXPORT_AFTER_FIRST_ROW: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn set_record_text_export_failure_for_test(enabled: bool) {
    FAIL_RECORD_TEXT_EXPORT_AFTER_FIRST_ROW.with(|flag| flag.set(enabled));
}

#[cfg(test)]
fn inject_record_text_export_failure_after_first_row(
    writer: &mut BufWriter<File>,
    rows_written: usize,
) -> Result<()> {
    if rows_written == 1 && FAIL_RECORD_TEXT_EXPORT_AFTER_FIRST_ROW.with(std::cell::Cell::get) {
        writer
            .flush()
            .context("flushing record text export before injected failure")?;
        anyhow::bail!("injected record text export failure after first row");
    }
    Ok(())
}

/// One `profile_export.jsonl` row. Top-level keys follow the reference
/// `MetricRecordInfo` order (`metadata, metrics, trace_data,
/// spec_decode_acceptance, error`, absent values omitted like its
/// `exclude_none` dump); the native-only `retry_of` leads and `load_report`
/// trails.
#[derive(Serialize)]
pub struct RecordRow {
    #[serde(skip_serializing_if = "Option::is_none")]
    retry_of: Option<Uuid>,
    metadata: RecordMetadata,
    metrics: RecordJsonMetrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    trace_data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_decode_acceptance: Option<ObservedSpecDecodeAcceptance>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<RecordError>,
    #[serde(skip_serializing_if = "Option::is_none")]
    load_report: Option<ObservedLoadReport>,
}

/// Canonical typed-only suite row, without raw exchanges or provider error text.
///
/// Construction owns the existing eval-node metric policy; only the records
/// writer can serialize the opaque projection.
pub struct EvalRunRecordRow(RecordRow);

/// A canonical completion row or a fatal producer-projection failure.
pub type CompletionRecord = Result<EvalRunRecordRow>;

/// Capacity reserved before issuing a request, committed without awaiting IO.
pub trait CompletedRecordPermit {
    /// Publish the actual completed row, or a fatal projection failure.
    fn publish(self: Box<Self>, row: CompletionRecord);
}

/// Worker-local wait for capacity in a host-selected completion lane.
pub type RecordReservation<'a> = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<Box<dyn CompletedRecordPermit>>> + 'a>,
>;

/// Host-owned bounded delivery of canonical completed records.
///
/// Reserving capacity may await; committing the resulting permit must not block,
/// perform file IO, or spawn work. Publication failures remain artifact failures,
/// never model/provider outcomes.
pub trait CompletedRecordSink {
    /// Reserve capacity before the request reaches measured execution.
    fn reserve(&self) -> RecordReservation<'_>;
}

impl EvalRunRecordRow {
    /// Project one completed eval-node record under the existing default policy.
    pub fn from_eval_node(captured: &CapturedRecord) -> Self {
        Self(record_row(
            captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::EvalRunTypedOnly,
        ))
    }

    pub(crate) fn write(&self, writer: &mut dyn Write) -> Result<()> {
        serde_json::to_writer(&mut *writer, &self.0)
            .context("serializing eval run record export row")?;
        writer
            .write_all(b"\n")
            .context("writing eval run record export row newline")
    }
}

/// Row metadata. Keys the reference `MetricRecordMetadata` declares come first
/// in its declaration order with `None` omitted (`exclude_none`); the native
/// run-origin monotonic stamps and dispatch/route facts trail.
#[derive(Serialize)]
struct RecordMetadata {
    session_num: u64,
    /// Serialized exactly as `Uuid::to_string()` (hyphenated lowercase), but
    /// written from a stack buffer so a row costs no id allocation.
    x_request_id: Uuid,
    x_correlation_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    conversation_id: Option<String>,
    turn_index: u32,
    /// Loader-specific origin label (Weka reconstruction kind, SPEED-Bench
    /// category). `None` for ordinary runs and omitted from the JSON then.
    #[serde(skip_serializing_if = "Option::is_none")]
    source_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_trace_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_outer_idx: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_inner_idx: Option<i64>,
    /// Wall-clock epoch nanoseconds of credit issue.
    #[serde(skip_serializing_if = "Option::is_none")]
    credit_issued_ns: Option<i64>,
    /// Wall-clock epoch nanoseconds of request start.
    #[serde(skip_serializing_if = "Option::is_none")]
    request_start_ns: Option<i64>,
    /// Wall-clock epoch nanoseconds at which the 2xx response was established
    /// (the reference `recv_start_perf_ns`).
    #[serde(skip_serializing_if = "Option::is_none")]
    request_ack_ns: Option<i64>,
    /// Wall-clock epoch nanoseconds of the last raw response, falling back to
    /// last content and then the transport terminal (`responses[-1]` anchor).
    #[serde(skip_serializing_if = "Option::is_none")]
    request_end_ns: Option<i64>,
    worker_id: String,
    record_processor_id: String,
    benchmark_phase: Phase,
    #[serde(skip_serializing_if = "Option::is_none")]
    phase_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profiling_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    phase_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    phase_kind: Option<std::borrow::Cow<'static, str>>,
    was_cancelled: bool,
    /// Wall-clock epoch nanoseconds of cancellation.
    #[serde(skip_serializing_if = "Option::is_none")]
    cancellation_time_ns: Option<i64>,
    /// Loop-scenario `MetricRecordMetadata.outside_slice`, in its declaration
    /// position; see [`SliceColumns`].
    #[serde(flatten)]
    slice: SliceColumns,
    /// Python `MetricRecordMetadata.context_overflow_skip`; always `false` here
    /// because flagged records never reach the records-side artifacts.
    context_overflow_skip: bool,
    /// Oracle `agent_depth` (0 for root sessions and non-DAG records, parent
    /// depth + 1 for branch children); always serialized, matching the
    /// oracle's `int = 0` default under `exclude_none`.
    agent_depth: u32,
    /// Oracle `parent_correlation_id`: present only on post-turn FORK/SPAWN
    /// branch records; omitted for root and pre-session records.
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_correlation_id: Option<String>,
    /// Oracle `root_correlation_id` (`effective_root_correlation_id`): the
    /// lineage root's correlation id, which for a root session is its own
    /// `x_correlation_id`. Omitted when the record carries no correlation
    /// identity at all (aggregate export) and on coordinator-synthesized
    /// pre-transport error records, matching the oracle's omission there.
    #[serde(skip_serializing_if = "Option::is_none")]
    root_correlation_id: Option<String>,
    /// Planned agent-workload columns (`generated_agent` only); every key is
    /// omitted when unset.
    #[serde(flatten)]
    agent: AgentRecordColumns,
    #[serde(skip_serializing_if = "Option::is_none")]
    credit_issued_monotonic_ns: Option<i64>,
    request_start_monotonic_ns: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_token_monotonic_ns: Option<i64>,
    /// Run-origin-relative transport terminal (not the last-response anchor
    /// of `request_end_ns`).
    request_end_monotonic_ns: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    cancellation_time_monotonic_ns: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    actual_transport_route: Option<TransportRoute>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transport_fallback_reason: Option<TransportFallbackReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    global_dispatch_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    worker_assignment_index: Option<u64>,
    is_prewarm: bool,
}

/// The loop-scenario slice columns shared by the records row and the raw row
/// (`MetricRecordMetadata.outside_slice` / `slice_lane`), flattened into the
/// row's metadata at their reference declaration position.
///
/// Only a loop scenario sets either, so both are omitted at their defaults:
/// `outside_slice` appears only as `true` (a load request kept out of every
/// metric) and `slice_lane` only on a measured slice request. Every other run
/// keeps its existing row shape, which the pinned oracle — whose metadata has
/// neither key — and the recorded parity fixtures depend on.
#[derive(Default, Serialize)]
struct SliceColumns {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    outside_slice: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    slice_lane: Option<u32>,
}

impl SliceColumns {
    fn from_ingest(ingest: &RecordIngest) -> Self {
        Self {
            outside_slice: ingest.outside_slice,
            slice_lane: ingest.slice_lane,
        }
    }
}

/// The planned agent-workload columns shared by the records row and the raw
/// row. Flattened into the row's metadata; an unset field is omitted.
/// The planned output budget stays internal to the plan-fidelity gate.
#[derive(Default, Serialize)]
struct AgentRecordColumns {
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_request_class: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compaction_operation_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compaction_attempt: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compaction_expected_effect: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_trigger: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_classes: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    planned_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    predecessor_failed: Option<bool>,
    /// Whether the request was canceled by its own planned abort deadline
    /// (`cancelled_by_plan`). Present only on planned-abort rows: `true` when
    /// the client cancellation fired, `false` when the attempt was expected to
    /// abort but did not. Excluded from error counts and from latency and
    /// throughput metrics.
    #[serde(skip_serializing_if = "Option::is_none")]
    cancelled_by_plan: Option<bool>,
}

impl AgentRecordColumns {
    fn from_ingest(ingest: &RecordIngest) -> Self {
        let Some(agent) = ingest.agent.as_deref() else {
            return Self::default();
        };
        Self {
            agent_request_class: agent.request_class.clone(),
            compaction_operation_id: agent.compaction_operation_id.clone(),
            compaction_attempt: agent.compaction_attempt,
            compaction_expected_effect: agent.compaction_expected_effect.clone(),
            input_trigger: agent.input_trigger.clone(),
            tool_classes: agent.tool_classes.clone(),
            planned_input_tokens: agent.planned_input_tokens,
            predecessor_failed: agent.predecessor_failed,
            cancelled_by_plan: agent
                .is_planned_abort()
                .then_some(ingest.cancellation_fired()),
        }
    }
}

#[derive(Serialize)]
struct RecordMetric {
    value: f64,
    unit: &'static str,
}

/// One per-record metric value as the reference serializes it: integer-typed
/// metrics without a unit conversion stay integers, list metrics
/// (`inter_chunk_latency`) are lists, everything else is a float.
#[derive(Serialize)]
#[serde(untagged)]
enum RecordJsonValue {
    Int(i64),
    Float(f64),
    List(Vec<f64>),
}

#[derive(Serialize)]
struct RecordJsonMetric {
    value: RecordJsonValue,
    /// Catalog unit spelling; static, so a hot-path row allocates nothing for it.
    unit: &'static str,
}

/// Row metrics in a stable order: alphabetical, with native-only metrics after
/// every metric the reference also emits. (The reference's own order follows
/// `graphlib` topological sorting over hash-randomized sets, so it differs
/// between processes and cannot be reproduced.)
struct RecordJsonMetrics(Vec<(String, RecordJsonMetric)>);

impl Serialize for RecordJsonMetrics {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (name, metric) in &self.0 {
            map.serialize_entry(name, metric)?;
        }
        map.end()
    }
}

#[derive(Serialize)]
struct RecordError {
    /// HTTP or pseudo-status code, e.g. 499 for a post-send cancellation.
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<u16>,
    #[serde(rename = "type")]
    error_type: String,
    message: String,
    /// Wrapped root cause's display text, when the transport retained one.
    /// Omitted when absent, matching the oracle's `exclude_none` dump.
    #[serde(skip_serializing_if = "Option::is_none")]
    cause: Option<String>,
    /// Error-type names from this error's type to the root cause's type.
    /// Omitted when absent, matching the oracle's `exclude_none` dump.
    #[serde(skip_serializing_if = "Option::is_none")]
    cause_chain: Option<Vec<String>>,
}

/// Terminal error classification shared by the per-request record row and the
/// run-level error summary so both agree on the code, the stable type, and the
/// message for one failed or cancelled request.
struct ClassifiedRecordError {
    /// HTTP or pseudo-status code; `Some(499)` for post-send cancellation.
    code: Option<u16>,
    /// Stable error type used by request records and error summaries.
    error_type: String,
    /// Human-readable message.
    message: String,
    /// Wrapped root cause's display text, when retained by the transport.
    cause: Option<String>,
    /// Type names from this error's type to the root cause's type.
    cause_chain: Option<Vec<String>>,
}

/// Spell the executing-worker identity for `partition`.
///
/// The one spelling shared by both `workers > 1` label sites — the shard label
/// in `execute::sharding` and the placement labels in `centralized` — and by
/// the core metrics constant `UNATTRIBUTED_WORKER_ID`, which is this function's
/// `worker_group_id == 0` output. The fallback constant lives in
/// `crate::metrics` next to `RecordIngest` so the artifact row builders
/// and the live OTLP series share it; `unattributed_id_is_the_zero_partition_label`
/// pins that they agree.
pub fn worker_label(
    partition: aiperf_core::model::distributed::ModuloWorkerGroupPartition,
) -> std::sync::Arc<str> {
    use aiperf_core::model::distributed::WorkerGroupPartition;

    std::sync::Arc::from(format!("rust-{}", partition.worker_group_id()))
}

/// Oracle `effective_root_correlation_id` (`root or
/// x_correlation_id`): the lineage root registered on the ingest, else the
/// record's own non-empty correlation id — a root session (and every non-DAG
/// session) is its own lineage root. `None` when no correlation identity was
/// retained at all (aggregate export blanks it to empty), and on
/// coordinator-synthesized pre-transport error records: the pinned oracle
/// stamps the id only on its send path,
/// so its pre-transport error paths export the field as
/// omitted.
fn effective_root_correlation_id(ingest: &RecordIngest, x_correlation_id: &str) -> Option<String> {
    if ingest.synthesized_pre_transport {
        return None;
    }
    ingest
        .root_correlation_id
        .clone()
        .or_else(|| (!x_correlation_id.is_empty()).then(|| x_correlation_id.to_string()))
}

/// Fixed message projected when transport error text is withheld (see
/// [`RecordErrorProjection::EvalRunTypedOnly`]).
const GENERIC_TRANSPORT_FAILURE_MESSAGE: &str = "request failed in the native transport";

/// Fixed message projected for a post-send cancellation (HTTP 499). Used by
/// the flag-only cancellation arm and by [`RecordErrorProjection::EvalRunTypedOnly`]
/// for transport-backed cancellations: the message a producer attached to
/// [`ErrorDetails::cancelled`](aiperf_core::model::exchange::measure::ErrorDetails::cancelled)
/// is free-form transport text and must not displace the deterministic
/// cancellation wording in suite evidence.
const CANCELLED_BY_POLICY_MESSAGE: &str = "request was cancelled by benchmark policy";

/// How much of a classified transport error's free-form text projects into a
/// record row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RecordErrorProjection {
    /// Full fidelity: the redacted transport message and cause
    /// chain. Used by profile-owned artifacts (records/CSV/Parquet rows and
    /// the run-level error summary), where preserving the provider's failure
    /// detail is the documented contract.
    Full,
    /// Suite-owned artifacts (eval node records, per-trial records,
    /// model-call rows) carry the typed classification only: the code and
    /// stable type survive, but the free-form transport message is replaced
    /// by fixed stage-appropriate wording and the cause chain is
    /// dropped. A non-2xx provider body is arbitrary endpoint-controlled
    /// content and redaction only strips recognized secret/URL shapes, so
    /// suite evidence that sealed scoring and downstream tooling consume must
    /// never embed it. The exported type is always the deterministic
    /// [`ErrorKind::report_type_name`](aiperf_core::model::exchange::measure::ErrorKind::report_type_name);
    /// a provider free-form `report_type_override` (an AWS eventstream
    /// `:exception-type`/`:error-code` label) is endpoint-controlled text on
    /// the same footing and is withheld for the same reason.
    EvalRunTypedOnly,
}

/// Classify a captured record's terminal error.
///
/// The exact transport [`ErrorDetails`](aiperf_core::model::exchange::measure::ErrorDetails)
/// is preferred from ingest independently of raw capture, with a raw-only
/// fallback for alternate producers. Sanitization precedes every projection,
/// and `error_projection` decides whether the sanitized free-form text is
/// exported at all. Otherwise the code and stable type are derived from the
/// record's terminal disposition: post-send cancellation is HTTP 499
/// `RequestCancellationError`. Records that reached a normal terminal return
/// `None`.
fn classify_record_error(
    captured: &CapturedRecord,
    error_projection: RecordErrorProjection,
) -> Option<ClassifiedRecordError> {
    if let Some(error) = captured.ingest.error_details.as_ref().or_else(|| {
        captured
            .raw
            .as_ref()
            .and_then(|raw| raw.record.error.as_ref())
    }) {
        let error = error.clone().into_redacted();
        let (error_type, message, cause, cause_chain) = match error_projection {
            RecordErrorProjection::Full => (
                error.report_type().to_owned(),
                error.message.clone(),
                error.cause.clone(),
                error.cause_chain.clone(),
            ),
            RecordErrorProjection::EvalRunTypedOnly => {
                let message = match error.kind {
                    aiperf_core::model::exchange::measure::ErrorKind::Cancelled => {
                        CANCELLED_BY_POLICY_MESSAGE
                    }
                    aiperf_core::model::exchange::measure::ErrorKind::InvalidInferenceResult => {
                        "response produced no valid inference result"
                    }
                    _ => GENERIC_TRANSPORT_FAILURE_MESSAGE,
                }
                .to_owned();
                (
                    error.kind.report_type_name().to_owned(),
                    message,
                    None,
                    None,
                )
            }
        };
        return Some(ClassifiedRecordError {
            code: error.code,
            error_type,
            message,
            cause,
            cause_chain,
        });
    }
    let record = &captured.ingest;
    // Suite-owned rows project an unabsorbed abort as the failure it is. The
    // profile-owned rows and the run-level error summary keep the ingest's
    // cancellation, so the run's cancellation accounting, retry and resume
    // behaviour are unchanged.
    let eval_run_owned = error_projection == RecordErrorProjection::EvalRunTypedOnly;
    let canceled = projected_canceled(record, eval_run_owned);
    if canceled {
        return Some(ClassifiedRecordError {
            code: Some(499),
            error_type: "RequestCancellationError".to_owned(),
            message: CANCELLED_BY_POLICY_MESSAGE.to_owned(),
            cause: None,
            cause_chain: None,
        });
    }
    // Cancellation takes precedence over a synthesized timestamp error: a
    // cancelled request with out-of-domain timestamps is still HTTP 499
    // `RequestCancellationError`, not an invalid inference result.
    if let Some(error) = record.invalid_timestamp_error() {
        let (error_type, message, cause_chain) = match error_projection {
            RecordErrorProjection::Full => (
                error.report_type().to_owned(),
                error.message.clone(),
                error.cause_chain.clone(),
            ),
            RecordErrorProjection::EvalRunTypedOnly => (
                error.kind.report_type_name().to_owned(),
                "response produced no valid inference result".to_owned(),
                None,
            ),
        };
        return Some(ClassifiedRecordError {
            code: error.code,
            error_type,
            message,
            cause: None,
            cause_chain,
        });
    }
    if record.errored || (eval_run_owned && record.unabsorbed_abort) {
        return Some(ClassifiedRecordError {
            code: None,
            error_type: "NativeRequestError".to_owned(),
            message: GENERIC_REQUEST_FAILURE_MESSAGE.to_owned(),
            cause: None,
            cause_chain: None,
        });
    }
    None
}

/// Order records by completion: `(end_ns, global_dispatch_index, uuid)`.
///
/// The default capture path retains records in completion order, but the
/// retained-mode path (`AIPERF_RUNTIME_EXACT_FOLD=0`) drains them in dispatch order, so a
/// first-seen grouping over the raw slice depends on the retention mode.
/// Sorting by completion instant first makes the grouping order identical
/// either way for the same begun-turn population; never-begun retained/fold
/// population differences remain. The tie key must be retention-invariant as
/// well: `request_index` is NOT — a fold-and-drop shard renumbers it
/// store-locally while the retained path stamps it globally, so an
/// equal-`end_ns` tie ordered differently across modes.
/// `global_dispatch_index` is stamped once at dispatch with the run-wide
/// ordinal and survives both modes unchanged; a path that assigns no global
/// ordinal (`None`) sorts before `Some` at equal completion times. UUID breaks
/// remaining ties (including two absent ordinals); it is stamped once,
/// retention-invariant, and unique, making the order total and stable.
fn completion_order<'a>(
    records: impl Iterator<Item = &'a CapturedRecord>,
) -> Vec<&'a CapturedRecord> {
    let mut ordered: Vec<&CapturedRecord> = records.collect();
    ordered.sort_by(|left, right| {
        left.ingest
            .end_ns
            .cmp(&right.ingest.end_ns)
            .then(
                left.ingest
                    .global_dispatch_index
                    .cmp(&right.ingest.global_dispatch_index),
            )
            .then(left.uuid.cmp(&right.uuid))
    });
    ordered
}

/// Group profiling-phase terminal errors into the run-level report summary,
/// keyed by `(code, stable type, message)`.
///
/// This preserves the HTTP 499 post-send cancellation code and its
/// `RequestCancellationError` type in the aggregated `error_summary`. Only
/// profiling-phase records are grouped so the summary matches the profiling
/// `error_request_count`. Prewarm and detail-only successful records are excluded
/// on both summary surfaces. Groups use first-seen insertion order, not key order.
/// Native first-seen uses the completion key in `completion_order` for retention
/// invariance; this is not the oracle's message-receipt order or an oracle tie rule.
pub fn group_record_errors(records: &[CapturedRecord]) -> Vec<ReportError> {
    let ordered = completion_order(records.iter().filter(|captured| {
        captured.ingest.phase == Phase::Profiling && is_summary_error(captured)
    }));
    let mut grouped: IndexMap<(Option<u16>, String, String), GroupedRecordError> = IndexMap::new();
    for (first_seen, captured) in ordered.into_iter().enumerate() {
        if let Some(classified) = classify_record_error(captured, RecordErrorProjection::Full) {
            let part = error_projection_part(captured, &classified, first_seen);
            // The first-seen record's cause/cause_chain ride with the group,
            // like the oracle's first-`ErrorDetails`-keyed tracker.
            let entry = grouped
                .entry((classified.code, classified.error_type, classified.message))
                .or_insert_with(|| GroupedRecordError {
                    count: 0,
                    cause: classified.cause.clone(),
                    cause_chain: classified.cause_chain.clone(),
                    projection_parts: Vec::new(),
                });
            entry.count += 1;
            add_error_projection_part(&mut entry.projection_parts, part);
        }
    }
    grouped
        .into_iter()
        .map(|((code, error_type, message), entry)| ReportError {
            projection_parts: entry.projection_parts,
            code,
            error_type,
            message,
            count: entry.count,
            cause: entry.cause,
            cause_chain: entry.cause_chain,
        })
        .collect()
}

/// Groups terminal errors by authored phase index in completion-first-seen order.
///
/// Uses the same `(end_ns, global_dispatch_index, uuid)` ordering and
/// `(code, type, message)` identity as [`group_record_errors`]. The first
/// completed occurrence supplies each group's redacted cause metadata. Fold
/// paths retain errors when successes are dropped, so the same begun-turn
/// population groups identically across retention modes and shard merge order.
/// Never-begun rejections can differ between retention modes.
/// Records without a phase index cannot be attributed to a phase artifact.
/// Prewarm calls perform no inference and contribute neither phase errors nor
/// counters. A detail-only successful record is likewise excluded, matching
/// fold capture's terminal-error retention predicate. Only errors are sorted.
pub fn group_record_errors_by_phase(
    records: &[CapturedRecord],
) -> std::collections::BTreeMap<usize, Vec<ReportError>> {
    group_errors_by_phase_with_representatives(records)
        .into_iter()
        .map(|(phase_index, groups)| {
            let errors = groups
                .into_iter()
                .map(|((code, error_type, message), entry)| ReportError {
                    projection_parts: entry.projection_parts,
                    code,
                    error_type,
                    message,
                    cause: entry.cause,
                    cause_chain: entry.cause_chain,
                    count: entry.count,
                })
                .collect();
            (phase_index, errors)
        })
        .collect()
}

/// One grouped terminal error's count and causal projection plus its first-seen
/// representative's completion-ordering keys (the controller needs them to
/// re-establish first-seen across aligned members).
struct PhaseErrorGroupEntry {
    projection_parts: Vec<aiperf_core::model::report::report_output::ErrorProjectionPart>,
    count: usize,
    cause: Option<String>,
    cause_chain: Option<Vec<String>>,
    representative_end_ns: i64,
    representative_global_dispatch_index: Option<usize>,
    representative_uuid: Uuid,
}

/// A phase error group's identity: `(code, type, message)`.
type PhaseErrorGroupKey = (Option<u16>, String, String);

/// One phase's grouped terminal errors in first-seen insertion order.
type PhaseErrorGroups = IndexMap<PhaseErrorGroupKey, PhaseErrorGroupEntry>;

/// The one phase-grouping pass both the report projection and the terminal
/// carrier share: summary-error population, `(code, type, message)` identity,
/// completion-order first-seen representative with its redacted causal
/// projection, per-phase insertion order, and running counts.
fn group_errors_by_phase_with_representatives(
    records: &[CapturedRecord],
) -> BTreeMap<usize, PhaseErrorGroups> {
    let mut by_phase: BTreeMap<usize, PhaseErrorGroups> = BTreeMap::new();
    for (first_seen, captured) in
        completion_order(records.iter().filter(|record| is_summary_error(record)))
            .into_iter()
            .enumerate()
    {
        let Some(phase_index) = captured.ingest.phase_index else {
            continue;
        };
        let Some(classified) = classify_record_error(captured, RecordErrorProjection::Full) else {
            continue;
        };
        let part = error_projection_part(captured, &classified, first_seen);
        let entry = by_phase
            .entry(phase_index)
            .or_default()
            .entry((classified.code, classified.error_type, classified.message))
            .or_insert_with(|| PhaseErrorGroupEntry {
                projection_parts: Vec::new(),
                count: 0,
                cause: classified.cause,
                cause_chain: classified.cause_chain,
                representative_end_ns: captured.ingest.end_ns,
                representative_global_dispatch_index: captured.ingest.global_dispatch_index,
                representative_uuid: captured.uuid,
            });
        entry.count += 1;
        add_error_projection_part(&mut entry.projection_parts, part);
    }
    by_phase
}

// Both summary surfaces use the accumulator's inference-error population and
// fold capture's retention predicate, not incidental diagnostics on successes.
// A fired planned abort is the plan's own outcome, not an error: the
// accumulator's `classify_error_summary_record` drops it, so retained records
// must drop it too or the report's `error_summary` disagrees with the folded
// store and with `error_request_count`.
fn is_summary_error(record: &CapturedRecord) -> bool {
    is_records_side(record)
        && !record.ingest.is_prewarm
        && (record.ingest.errored
            || record.ingest.canceled
            || !record.ingest.has_valid_timestamps())
        && !record.ingest.planned_abort_fired()
}

/// Group terminal errors by configured phase index into the terminal carrier
/// form a distributed worker group ships with its partition.
///
/// Same population, grouping identity, redacted first-seen causal projection,
/// and completion ordering as [`group_record_errors_by_phase`]; each group
/// additionally retains its first-seen representative's completion-ordering
/// keys so the controller can re-establish first-seen across members after
/// aligning their timelines. A folded store and retained records yield
/// identical groups over the same begun-turn population; never-begun
/// placement or capability rejections can differ between retention modes.
/// Warmup-phase errors group beside profiling ones.
pub fn terminal_phase_error_groups(
    records: &[CapturedRecord],
) -> Result<Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>> {
    let mut groups_out = Vec::new();
    for (phase_index, groups) in group_errors_by_phase_with_representatives(records) {
        let phase_index = u32::try_from(phase_index).map_err(|_| {
            anyhow::anyhow!("configured phase index exceeds the terminal carrier width")
        })?;
        for ((code, error_type, message), entry) in groups {
            groups_out.push(
                aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup {
                    phase_index,
                    code,
                    error_type,
                    message,
                    cause: entry.cause,
                    cause_chain: entry.cause_chain,
                    count: u64::try_from(entry.count)
                        .context("terminal error group count exceeds the carrier width")?,
                    representative_end_ns: entry.representative_end_ns,
                    representative_global_dispatch_index: entry
                        .representative_global_dispatch_index
                        .map(u64::try_from)
                        .transpose()
                        .context("global dispatch ordinal exceeds the carrier width")?,
                    representative_uuid: entry.representative_uuid,
                },
            );
        }
    }
    Ok(groups_out)
}

/// One grouped error's running count plus the first-seen record's retained
/// causal metadata (already redacted at classification). Used by the run-level
/// grouping; the per-phase pass carries representative keys in its own entry.
struct GroupedRecordError {
    count: usize,
    cause: Option<String>,
    cause_chain: Option<Vec<String>>,
    projection_parts: Vec<aiperf_core::model::report::report_output::ErrorProjectionPart>,
}

fn error_projection_part(
    captured: &CapturedRecord,
    classified: &ClassifiedRecordError,
    first_seen: usize,
) -> aiperf_core::model::report::report_output::ErrorProjectionPart {
    let condition = captured
        .ingest
        .error_details
        .as_ref()
        .or_else(|| {
            captured
                .raw
                .as_ref()
                .and_then(|raw| raw.record.error.as_ref())
        })
        .and_then(|error| match error.kind {
            aiperf_core::model::exchange::measure::ErrorKind::InvalidInferenceResult => error
                .response_observation
                .map(|observation| match observation {
                    aiperf_core::model::exchange::measure::error::ResponseErrorObservation::ChatFirstChoiceInteger => {
                        aiperf_core::model::report::report_output::ErrorProjectionCondition::Parser(
                            observation,
                        )
                    }
                    aiperf_core::model::exchange::measure::error::ResponseErrorObservation::NoParsedContentResponses => {
                        aiperf_core::model::report::report_output::ErrorProjectionCondition::NoParsedContentResponses
                    }
                }),
            _ => None,
        });
    aiperf_core::model::report::report_output::ErrorProjectionPart {
        condition,
        count: 1,
        first_seen,
        cause: classified.cause.clone(),
        cause_chain: classified.cause_chain.clone(),
    }
}

fn add_error_projection_part(
    parts: &mut Vec<aiperf_core::model::report::report_output::ErrorProjectionPart>,
    part: aiperf_core::model::report::report_output::ErrorProjectionPart,
) {
    // Bounded buckets per observed condition plus everything unmapped. First
    // representatives and native group identity stay intact.
    if let Some(existing) = parts
        .iter_mut()
        .find(|entry| entry.condition == part.condition)
    {
        existing.count += part.count;
    } else {
        parts.push(part);
    }
}

#[derive(Serialize)]
pub struct RawRecordRow<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    retry_of: Option<Uuid>,
    metadata: RawRecordMetadata,
    start_perf_ns: i64,
    /// Exact successful client HTTP response-body EOF, in the same worker
    /// clock domain as `start_perf_ns`. Distinct from the last raw response
    /// retained in `responses` (a trailing usage-only frame or `[DONE]` can
    /// precede EOF) and from `metadata.request_end_monotonic_ns`, the transport
    /// terminal. Absent for failed or non-draining exchanges and when the raw
    /// exchange was not retained. This raw-record field is the contract anchor
    /// and stays in the record's own clock domain; no wall-clock projection of
    /// it is emitted (`request_end_ns` keeps the last-response wall-clock
    /// anchor).
    #[serde(skip_serializing_if = "Option::is_none")]
    response_body_eof_perf_ns: Option<i64>,
    /// Why an observed exchange has no retained payload; absent for no exchange.
    #[serde(skip_serializing_if = "Option::is_none")]
    payload_omission_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_headers: Option<BTreeMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<u16>,
    // No `response_headers`: the oracle's raw writer hardcodes
    // `RawRecordInfo.response_headers=None` (raw_record_writer_processor
    // `_build_export_record`), deliberately keeping server response headers out
    // of the persisted artifact. The transport may retain them in memory for
    // measurement; the opt-in `trace_data` export owns that surface. Omitting
    // the field here makes persistence unrepresentable rather than filtered.
    responses: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<Value>,
    /// Best-effort cleanup failure, kept distinct from the primary error so
    /// artifact consumers do not mistake it for the request outcome.
    #[serde(skip_serializing_if = "Option::is_none")]
    cleanup_error: Option<Value>,
    /// Pre-rendered cache-bust marker text applied to this record's session
    /// history, whitespace edges included (oracle `RawRecordInfo`
    /// `cache_bust_marker`, sourced from the request context — present even
    /// when a pre-transport failure left no payload). Absent, never null, when
    /// cache-bust is disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_bust_marker: Option<String>,
    /// Marker placement as the oracle `CacheBustTarget` snake value
    /// (`RawRecordInfo` `cache_bust_target`); present exactly when
    /// `cache_bust_marker` is.
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_bust_target: Option<String>,
    /// Exact JSON payload, appended after the cache fields to match the
    /// oracle's `orjson.Fragment` splice into its model dump.
    #[serde(skip_serializing_if = "Option::is_none")]
    payload: Option<&'a RawValue>,
}

#[derive(Serialize)]
struct RawRecordMetadata {
    session_num: u64,
    /// Serialized exactly as `Uuid::to_string()` (hyphenated lowercase), but
    /// written from a stack buffer so a row costs no id allocation.
    x_request_id: Uuid,
    x_correlation_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    conversation_id: Option<String>,
    turn_index: u32,
    /// Wall-clock epoch nanoseconds of credit issue (the reference
    /// `MetricRecordMetadata.credit_issued_ns`, `time.time_ns()`); omitted
    /// under a virtual clock, which has no epoch frame, rather than
    /// fabricated.
    #[serde(skip_serializing_if = "Option::is_none")]
    credit_issued_ns: Option<i64>,
    /// Wall-clock epoch nanoseconds of request start (the reference
    /// `request_start_ns`).
    #[serde(skip_serializing_if = "Option::is_none")]
    request_start_ns: Option<i64>,
    /// Wall-clock epoch nanoseconds at which the 2xx response headers arrived
    /// (the reference `request_ack_ns`, `recv_start_perf_ns`); absent for
    /// non-2xx or unacknowledged requests and under a virtual clock.
    #[serde(skip_serializing_if = "Option::is_none")]
    request_ack_ns: Option<i64>,
    /// Wall-clock epoch nanoseconds of the last raw response (the reference
    /// `request_end_ns`), the same last-response anchor the per-record JSONL
    /// metadata uses.
    #[serde(skip_serializing_if = "Option::is_none")]
    request_end_ns: Option<i64>,
    worker_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    actual_transport_route: Option<TransportRoute>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transport_fallback_reason: Option<TransportFallbackReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    global_dispatch_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    worker_assignment_index: Option<u64>,
    record_processor_id: String,
    benchmark_phase: Phase,
    #[serde(skip_serializing_if = "Option::is_none")]
    phase_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    phase_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    phase_kind: Option<std::borrow::Cow<'static, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profiling_index: Option<usize>,
    was_cancelled: bool,
    /// Wall-clock epoch nanoseconds of cancellation (the reference
    /// `cancellation_time_ns`); omitted when uncancelled and under a virtual
    /// clock.
    #[serde(skip_serializing_if = "Option::is_none")]
    cancellation_time_ns: Option<i64>,
    /// Loop-scenario slice fields, in the reference declaration position; see
    /// [`SliceColumns`].
    #[serde(flatten)]
    slice: SliceColumns,
    /// Python `MetricRecordMetadata.context_overflow_skip`, serialized right after
    /// the cancellation and slice fields (see `RecordIngest::context_overflow_skip`).
    context_overflow_skip: bool,
    is_prewarm: bool,
    /// Oracle `agent_depth` (0 for root sessions and non-DAG records, parent
    /// depth + 1 for branch children); always serialized, matching the
    /// oracle's `int = 0` default under `exclude_none`.
    agent_depth: u32,
    /// Oracle `parent_correlation_id`: present only on post-turn FORK/SPAWN
    /// branch records; omitted for root and pre-session records.
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_correlation_id: Option<String>,
    /// Oracle `root_correlation_id` (`effective_root_correlation_id`): the
    /// lineage root's correlation id, which for a root session is its own
    /// `x_correlation_id`. Omitted when the record carries no correlation
    /// identity at all (aggregate export) and on coordinator-synthesized
    /// pre-transport error records, matching the oracle's omission there.
    #[serde(skip_serializing_if = "Option::is_none")]
    root_correlation_id: Option<String>,
    /// Planned agent-workload columns (`generated_agent` only); every key is
    /// omitted when unset.
    #[serde(flatten)]
    agent: AgentRecordColumns,
    /// Loader-specific origin label (Weka reconstruction kind, SPEED-Bench
    /// category). `None` for ordinary runs and omitted from the JSON then.
    #[serde(skip_serializing_if = "Option::is_none")]
    source_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_trace_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_outer_idx: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_inner_idx: Option<i64>,
    // Native run-origin-relative monotonic companions, trailing exactly as the
    // per-record JSONL metadata's monotonic block does, so both per-record
    // artifacts agree on the reference epoch keys and carry the same extras.
    #[serde(skip_serializing_if = "Option::is_none")]
    credit_issued_monotonic_ns: Option<i64>,
    request_start_monotonic_ns: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_token_monotonic_ns: Option<i64>,
    /// Run-origin-relative transport terminal (not the last-response anchor
    /// of `request_end_ns`).
    request_end_monotonic_ns: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    cancellation_time_monotonic_ns: Option<i64>,
}

#[derive(Serialize)]
pub struct OutputRow<'a> {
    session_num: u64,
    conversation_id: &'a str,
    turn_index: u32,
    /// Serialized exactly as `Uuid::to_string()` (hyphenated lowercase), but
    /// written from a stack buffer so a row costs no id allocation.
    x_request_id: Uuid,
    /// Phase the record ran in (`profiling` or `warmup`); rows also partition into
    /// the document's `data` / `warmup` arrays by this label.
    benchmark_phase: Phase,
    /// Wall-clock epoch nanoseconds (Python `time.time_ns()` parity): the
    /// run-origin-relative start projected through [`OutputsWallClock`];
    /// `null` under a virtual clock.
    request_start_ns: Option<i64>,
    /// Wall-clock epoch nanoseconds of the request end, projected the same way.
    request_end_ns: Option<i64>,
    /// Run-origin-relative monotonic nanoseconds (native extra).
    request_start_monotonic_ns: i64,
    request_end_monotonic_ns: i64,
    metrics: IndexMap<&'static str, f64>,
    response_text: Option<&'a str>,
    reasoning_text: Option<&'a str>,
    /// Emitted only by token-native endpoints, so a text-only run's document is
    /// byte-identical to one written before token IDs were retained.
    #[serde(skip_serializing_if = "Option::is_none")]
    output_token_ids: Option<&'a [u32]>,
}

const OUTPUT_METRICS: &[&str] = &[
    "input_sequence_length",
    "output_token_count",
    "output_sequence_length",
    "request_latency",
    "time_to_first_token",
    "inter_token_latency",
];

/// Serialize one record row (compact JSON + trailing newline) into `writer`,
/// exactly as [`write_records_jsonl`] emits each line. Shared by the batch writer
/// and the streaming [`crate::records::record_lane::RecordArtifactLane`] so both are
/// byte-identical for the same record. `wall_clock` projects the rich
/// `trace_data` timestamps (see [`OutputsWallClock`]). Returns whether a row
/// was emitted; records without projected metrics or an error remain filtered.
pub fn write_record_jsonl_row(
    writer: &mut dyn Write,
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
) -> Result<bool> {
    let row = record_row(
        captured,
        config,
        include_trace,
        wall_clock,
        RecordErrorProjection::Full,
    );
    write_record_row(writer, &row)
}

/// Serialize one record row from already-projected canonical metric values.
///
/// The values must be the record's canonical per-record projection; the row
/// builder applies the same visibility and ordering rules, so the emitted bytes
/// match [`write_record_jsonl_row`] for the same record. The streaming lane
/// supplies values projected by the authoritative exact fold, and the
/// export-pass calibration uses it to compare projections without duplicating
/// the row builder.
pub fn write_record_jsonl_row_with_values(
    writer: &mut dyn Write,
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
    values: &aiperf_core::model::metrics::accumulator::RecordMetricValues,
) -> Result<bool> {
    let row = record_row_with_values(
        captured,
        config,
        include_trace,
        wall_clock,
        RecordErrorProjection::Full,
        Some(values),
    );
    write_record_row(writer, &row)
}

fn write_record_row(writer: &mut dyn Write, row: &RecordRow) -> Result<bool> {
    // The reference skips rows with no displayable metric unless they carry
    // an error (`RecordExportJSONLWriter.process_record`).
    if row.metrics.0.is_empty() && row.error.is_none() {
        return Ok(false);
    }
    serde_json::to_writer(&mut *writer, row).context("serializing record export row")?;
    writer
        .write_all(b"\n")
        .context("writing record export row newline")?;
    Ok(true)
}

/// Serialize one record row for a suite-owned artifact (eval node records,
/// per-trial records, replayed model-call rows): byte-identical to
/// [`write_record_jsonl_row`] except that a transport error's free-form text
/// never reaches the row. The typed classification (HTTP/pseudo code and
/// stable error type) is preserved for actionable failure triage, but the
/// detailed transport error projects as fixed native-transport text with its
/// cause chain omitted, because a non-2xx provider body is arbitrary
/// endpoint-controlled content that redaction cannot fully neutralize. A failed
/// record without details uses the shared stage-neutral missing-details fallback;
/// content failures retain invalid-result wording, and cancellations retain policy
/// wording. Suite evidence feeds sealed scoring and downstream tooling; profile-owned
/// artifacts keep the full detail via [`write_record_jsonl_row`].
pub fn write_suite_record_jsonl_row(
    writer: &mut dyn Write,
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
) -> Result<()> {
    EvalRunRecordRow(record_row(
        captured,
        config,
        include_trace,
        wall_clock,
        RecordErrorProjection::EvalRunTypedOnly,
    ))
    .write(writer)
}

/// Whether `captured` belongs in the records-side artifacts (`records.jsonl`,
/// per-record CSV/Parquet) and the error summary. A skip-path context overflow
/// (`RecordIngest::context_overflow_skip`) does not; it still reaches the raw and
/// `outputs.json` artifacts.
pub fn is_records_side(captured: &CapturedRecord) -> bool {
    !captured.ingest.context_overflow_skip
}

/// Write finalized request metrics in completion order (transport terminal,
/// ties in dispatch order), the order the reference's streaming writer sees
/// records arrive and the order the streaming record lane appends them.
pub fn write_records_jsonl(
    path: &Path,
    records: &[CapturedRecord],
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
) -> Result<()> {
    let mut writer =
        create_staged_record_writer(path, "record export directory", "native record export")?;
    #[cfg(test)]
    let mut test_rows_written = 0_usize;
    for captured in completion_order(records.iter())
        .into_iter()
        .filter(|captured| is_records_side(captured))
    {
        write_record_jsonl_row(&mut writer, captured, config, include_trace, wall_clock)
            .with_context(|| format!("writing record export {}", path.display()))?;
        #[cfg(test)]
        {
            test_rows_written += 1;
            inject_record_text_export_failure_after_first_row(&mut writer, test_rows_written)?;
        }
    }
    publish_staged_record_writer(path, "native record export", &mut writer)
}

/// Write finalized request metrics as a wide, columnar Parquet sidecar beside
/// the per-request JSONL.
///
/// This columnar artifact reuses the same `record_metrics` projection and
/// `classify_record_error`
/// classification (no logic is duplicated), so the Parquet metric columns and
/// error fields agree with the JSONL row for the same record, and the
/// [`PerRecordRow`](crate::records::per_record_parquet::PerRecordRow)
/// field set mirrors the [`RecordRow`] surface field-for-field. The columnar
/// assembly lives in [`crate::records::per_record_parquet`]. `include_trace` controls the same
/// conditional trace data as JSONL, appended as flat `trace_*` columns.
pub fn write_records_parquet(
    path: &Path,
    records: &[CapturedRecord],
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
) -> Result<()> {
    use crate::records::per_record_parquet::write_per_record_parquet;
    use aiperf_core::model::metrics::{RecordMetricPolicy, record_metric_columns};

    let columns = record_metric_columns(RecordMetricPolicy::of(config));
    // Records arrive batched: reserve the whole batch up front instead of
    // regrowing (and moving every wide row) as the map fills.
    let mut rows = Vec::with_capacity(records.len());
    rows.extend(
        records
            .iter()
            .filter(|captured| is_records_side(captured))
            .map(|captured| per_record_parquet_row(captured, config, include_trace, wall_clock)),
    );
    write_per_record_parquet(path, &rows, &columns, include_trace)
        .with_context(|| format!("writing per-record parquet export {}", path.display()))
}

/// Serialized [`Phase`] discriminant matching the JSONL `benchmark_phase` field
/// (serde `snake_case`). Shared by the Parquet and CSV per-record writers.
fn phase_str(phase: Phase) -> &'static str {
    match phase {
        Phase::Warmup => "warmup",
        Phase::Profiling => "profiling",
    }
}

/// Map one [`CapturedRecord`] into the shared wide Parquet row.
///
/// Shared by the batch [`write_records_parquet`] and the streaming
/// [`crate::records::record_lane::RecordArtifactLane`] so both produce the identical wide
/// row for the same record.
pub fn per_record_parquet_row(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
) -> crate::records::per_record_parquet::PerRecordRow {
    per_record_parquet_row_with_values(captured, config, include_trace, wall_clock, None)
}

/// [`per_record_parquet_row`] from canonical values the caller already
/// projected (the authoritative exact fold). `None` selects the fallback
/// projection.
pub fn per_record_parquet_row_with_values(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
    values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
) -> crate::records::per_record_parquet::PerRecordRow {
    use crate::records::per_record_parquet::{PerRecordRow, PerRecordTrace};

    let record = &captured.ingest;
    let metrics = match values {
        Some(values) => record_metrics_from_values(values, config),
        None => record_metrics(captured, config),
    }
    .into_iter()
    .map(|(name, metric)| (name.to_owned(), metric.value))
    .collect();
    let error = classify_record_error(captured, RecordErrorProjection::Full);
    let trace = include_trace.then(|| {
        let http = &record.http;
        PerRecordTrace {
            stream_setup_ns: http.stream_setup_ns,
            blocked_ns: http.blocked_ns,
            dns_lookup_ns: http.dns_lookup_ns,
            connecting_ns: http.connecting_ns,
            sending_ns: http.sending_ns,
            waiting_ns: http.waiting_ns,
            receiving_ns: http.receiving_ns,
            duration_ns: http.duration_ns,
            connection_reused: http.connection_reused,
            data_sent_bytes: http.data_sent_bytes.map(|value| value as i64),
            data_received_bytes: http.data_received_bytes.map(|value| value as i64),
            chunks_sent: http.chunks_sent.map(|value| value as i64),
            chunks_received: http.chunks_received.map(|value| value as i64),
        }
    });
    PerRecordRow {
        session_num: record.session_num,
        x_request_id: captured.uuid.to_string(),
        x_correlation_id: captured.x_correlation_id.clone(),
        conversation_id: record.conversation_id.clone(),
        turn_index: record.turn_index,
        agent_depth: record.agent_depth,
        parent_correlation_id: record.parent_correlation_id.clone(),
        root_correlation_id: effective_root_correlation_id(record, &captured.x_correlation_id),
        agent: record.agent.as_deref().cloned(),
        credit_issued_ns: record.admit_ns,
        request_start_ns: record.start_ns,
        first_token_ns: record.first_token_ns,
        request_end_ns: record.end_ns,
        credit_issued_wall_ns: record.admit_ns.and_then(|ns| wall_clock.project(ns)),
        request_start_wall_ns: wall_clock.project(record.start_ns),
        request_ack_wall_ns: request_ack_wall_ns(record, wall_clock),
        request_end_wall_ns: request_end_wall_ns(record, wall_clock),
        worker_id: record_worker_id(record),
        actual_transport_route: record
            .transport
            .actual_route
            .map(|route| route.as_str().to_owned()),
        transport_fallback_reason: record
            .transport
            .fallback_reason
            .map(|reason| reason.as_str().to_owned()),
        global_dispatch_index: record
            .global_dispatch_index
            .and_then(|index| i64::try_from(index).ok()),
        worker_assignment_index: record
            .worker_assignment_index
            .and_then(|index| i64::try_from(index).ok()),
        record_processor_id: record_worker_id(record),
        benchmark_phase: phase_str(record.phase),
        phase_index: record
            .phase_index
            .and_then(|index| i64::try_from(index).ok()),
        phase_name: record.phase_name.clone(),
        phase_kind: record.phase_kind.as_deref().map(str::to_owned),
        profiling_index: record
            .profiling_index
            .and_then(|index| i64::try_from(index).ok()),
        was_cancelled: projected_cancellation_ns(record, false).is_some(),
        cancellation_time_ns: projected_cancellation_ns(record, false),
        cancellation_time_wall_ns: projected_cancellation_ns(record, false)
            .and_then(|ns| wall_clock.project(ns)),
        outside_slice: record.outside_slice,
        slice_lane: record.slice_lane.map(i64::from),
        context_overflow_skip: record.context_overflow_skip,
        is_prewarm: record.is_prewarm,
        source_kind: record.source_kind.clone(),
        source_trace_id: record
            .replay_source
            .as_ref()
            .map(|source| source.trace_id.clone()),
        source_outer_idx: record
            .replay_source
            .as_ref()
            .map(|source| source.outer_index),
        source_inner_idx: record
            .replay_source
            .as_ref()
            .and_then(|source| source.inner_index),
        spec_decode_acceptance: record.spec_decode_acceptance.clone(),
        load_report: record.load_report.clone(),
        error_code: error.as_ref().and_then(|classified| classified.code),
        error_type: error
            .as_ref()
            .map(|classified| classified.error_type.clone()),
        error_message: error.as_ref().map(|classified| classified.message.clone()),
        error_cause: error
            .as_ref()
            .and_then(|classified| classified.cause.clone()),
        error_cause_chain: error
            .as_ref()
            .and_then(|classified| classified.cause_chain.clone()),
        metrics,
        trace,
    }
}

/// Fixed per-record metadata columns for the records CSV, in the CSV's own
/// column order — a subset of the JSONL/Parquet metadata fields, ordered
/// differently. Shared header for the records CSV.
const CSV_METADATA_COLUMNS: &[&str] = &[
    "session_num",
    "x_request_id",
    "x_correlation_id",
    "conversation_id",
    "turn_index",
    "source_kind",
    "source_trace_id",
    "source_outer_idx",
    "source_inner_idx",
    "phase_index",
    "profiling_index",
    "phase_name",
    "phase_kind",
    "credit_issued_monotonic_ns",
    "request_start_monotonic_ns",
    "first_token_monotonic_ns",
    "request_end_monotonic_ns",
    "worker_id",
    "actual_transport_route",
    "transport_fallback_reason",
    "record_processor_id",
    "benchmark_phase",
    "was_cancelled",
    "cancellation_time_monotonic_ns",
    "is_prewarm",
];

/// Flat `trace_*` CSV columns, appended when trace capture is enabled. Names and
/// order match the Parquet sink's trace columns.
const CSV_TRACE_COLUMNS: &[&str] = &[
    "trace_stream_setup_ns",
    "trace_blocked_ns",
    "trace_dns_lookup_ns",
    "trace_connecting_ns",
    "trace_sending_ns",
    "trace_waiting_ns",
    "trace_receiving_ns",
    "trace_duration_ns",
    "trace_data_sent_bytes",
    "trace_data_received_bytes",
    "trace_chunks_sent",
    "trace_chunks_received",
    "trace_connection_reused",
];

/// Escape one CSV field: quote when the value contains a comma, double-quote,
/// or a line break, doubling any embedded quote. RFC 4180 counts a bare
/// carriage return as a line break alongside the newline: a CR-aware reader
/// treats an unquoted `\r` as a record terminator and splits the row.
fn csv_escape(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

/// Render an optional integer cell: the number, or empty when absent.
fn csv_opt_i64(value: Option<i64>) -> String {
    value.map(|v| v.to_string()).unwrap_or_default()
}

/// Render an optional unsigned integer cell.
fn csv_opt_u64(value: Option<u64>) -> String {
    value.map(|v| v.to_string()).unwrap_or_default()
}

/// Build the records CSV header line (no trailing newline): fixed metadata
/// columns, one column per catalog record-metric (`{Header} ({unit})`), the error
/// triple, then the optional flat `trace_*` columns. Shared by [`write_records_csv`]
/// and the streaming [`crate::records::record_lane::RecordArtifactLane`] so both emit the
/// exact same header bytes.
pub fn record_csv_header(config: &MetricsConfig, include_trace: bool) -> String {
    use aiperf_core::model::metrics::{RecordMetricPolicy, record_metric_columns};

    let columns = record_metric_columns(RecordMetricPolicy::of(config));
    let mut header: Vec<String> = CSV_METADATA_COLUMNS
        .iter()
        .map(|name| name.to_string())
        .collect();
    for column in &columns {
        header.push(csv_escape(&column.csv_display_name()));
    }
    header.push("error_code".to_string());
    header.push("error_type".to_string());
    header.push("error_message".to_string());
    if include_trace {
        header.extend(CSV_TRACE_COLUMNS.iter().map(|name| name.to_string()));
    }
    header.join(",")
}

/// Build one records CSV data row (no trailing newline) for `captured`, or `None`
/// when the record has neither a projected metric nor an error and must be skipped.
/// Shared by
/// [`write_records_csv`] and the streaming lane so both emit identical row bytes and
/// apply the identical skip-empty rule.
///
/// `columns` is the run's [`record_metric_columns`](aiperf_core::model::metrics::record_metric_columns)
/// list, supplied by the caller so a writer that emits many rows builds it once
/// instead of rebuilding three `String`s per column per row.
pub fn record_csv_row(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    columns: &[RecordMetricColumn],
) -> Option<String> {
    record_csv_row_with_values(captured, config, include_trace, columns, None)
}

/// [`record_csv_row`] from canonical values the caller already projected (the
/// authoritative exact fold), so the streaming lane does not rebuild a
/// throwaway accumulator per record. `None` selects the fallback projection.
pub fn record_csv_row_with_values(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    columns: &[RecordMetricColumn],
    values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
) -> Option<String> {
    let metrics = match values {
        Some(values) => record_metrics_from_values(values, config),
        None => record_metrics(captured, config),
    };
    let error = classify_record_error(captured, RecordErrorProjection::Full);
    // Skip records with nothing to report unless they carry an error.
    if metrics.is_empty() && error.is_none() {
        return None;
    }
    let record = &captured.ingest;
    let mut cells: Vec<String> = Vec::with_capacity(
        CSV_METADATA_COLUMNS.len() + columns.len() + 3 + CSV_TRACE_COLUMNS.len(),
    );

    cells.push(record.session_num.to_string());
    cells.push(csv_escape(&captured.uuid.to_string()));
    cells.push(csv_escape(&captured.x_correlation_id));
    cells.push(
        record
            .conversation_id
            .as_deref()
            .map(csv_escape)
            .unwrap_or_default(),
    );
    cells.push(record.turn_index.to_string());
    cells.push(
        record
            .source_kind
            .as_deref()
            .map(csv_escape)
            .unwrap_or_default(),
    );
    cells.push(
        record
            .replay_source
            .as_ref()
            .map(|source| csv_escape(&source.trace_id))
            .unwrap_or_default(),
    );
    cells.push(csv_opt_i64(
        record
            .replay_source
            .as_ref()
            .map(|source| source.outer_index),
    ));
    cells.push(csv_opt_i64(
        record
            .replay_source
            .as_ref()
            .and_then(|source| source.inner_index),
    ));
    cells.push(
        record
            .phase_index
            .map(|index| index.to_string())
            .unwrap_or_default(),
    );
    cells.push(
        record
            .profiling_index
            .map(|index| index.to_string())
            .unwrap_or_default(),
    );
    cells.push(
        record
            .phase_name
            .as_deref()
            .map(csv_escape)
            .unwrap_or_default(),
    );
    cells.push(
        record
            .phase_kind
            .as_deref()
            .map(csv_escape)
            .unwrap_or_default(),
    );
    cells.push(csv_opt_i64(record.admit_ns));
    cells.push(record.start_ns.to_string());
    cells.push(csv_opt_i64(record.first_token_ns));
    cells.push(record.end_ns.to_string());
    cells.push(record_worker_id(record));
    cells.push(
        record
            .transport
            .actual_route
            .map(|route| csv_escape(route.as_str()))
            .unwrap_or_default(),
    );
    cells.push(
        record
            .transport
            .fallback_reason
            .map(|reason| csv_escape(reason.as_str()))
            .unwrap_or_default(),
    );
    cells.push(record_worker_id(record));
    cells.push(phase_str(record.phase).to_string());
    cells.push(
        projected_cancellation_ns(record, false)
            .is_some()
            .to_string(),
    );
    cells.push(csv_opt_i64(projected_cancellation_ns(record, false)));
    cells.push(record.is_prewarm.to_string());

    for column in columns {
        match metrics.get(column.tag.as_str()) {
            Some(metric) => cells.push(metric.value.to_string()),
            None => cells.push(String::new()),
        }
    }

    match &error {
        Some(classified) => {
            cells.push(csv_opt_i64(classified.code.map(i64::from)));
            // The error type is endpoint-controlled free-form text: an HTTP
            // status-line reason phrase or an AWS eventstream exception label
            // (`ReportTypeOverride::Endpoint`). Escape it like every other
            // free-form cell, or a comma in the phrase splits the row and shifts
            // every later column.
            cells.push(csv_escape(&classified.error_type));
            cells.push(csv_escape(&classified.message));
        }
        None => {
            cells.push(String::new());
            cells.push(String::new());
            cells.push(String::new());
        }
    }

    if include_trace {
        let http = &record.http;
        cells.push(csv_opt_i64(http.stream_setup_ns));
        cells.push(csv_opt_i64(http.blocked_ns));
        cells.push(csv_opt_i64(http.dns_lookup_ns));
        cells.push(csv_opt_i64(http.connecting_ns));
        cells.push(csv_opt_i64(http.sending_ns));
        cells.push(csv_opt_i64(http.waiting_ns));
        cells.push(csv_opt_i64(http.receiving_ns));
        cells.push(csv_opt_i64(http.duration_ns));
        cells.push(csv_opt_u64(http.data_sent_bytes));
        cells.push(csv_opt_u64(http.data_received_bytes));
        cells.push(csv_opt_u64(http.chunks_sent));
        cells.push(csv_opt_u64(http.chunks_received));
        cells.push(
            http.connection_reused
                .map(|v| v.to_string())
                .unwrap_or_default(),
        );
    }

    Some(cells.join(","))
}

/// Write finalized request metrics as a per-record CSV.
///
/// Writes metadata columns, then one column per catalog record-metric (in catalog
/// order, empty when a request lacks the metric), then the error columns. Reuses
/// the exact `record_metrics` projection and `classify_record_error`
/// classification the JSONL/Parquet sinks use, so all three per-record artifacts
/// agree.
///
/// Metric columns use one column per metric named `{Header} ({unit})`
/// (`RecordMetricColumn::csv_display_name`), so the unit lives in the header
/// exactly like `profile_export_aiperf.csv`.
///
/// The artifact includes the `error_code`/`error_type`/`error_message` triple and,
/// when `include_trace` is set, flat `trace_*` HTTP-timing columns. A record with
/// no projected metrics and no error is skipped; an all-skipped run writes no
/// file.
pub fn write_records_csv(
    path: &Path,
    records: &[CapturedRecord],
    config: &MetricsConfig,
    include_trace: bool,
) -> Result<()> {
    use aiperf_core::model::metrics::{RecordMetricPolicy, record_metric_columns};

    // The column list is a pure function of the run's visibility: build it once
    // for the whole batch rather than once per row.
    let columns = record_metric_columns(RecordMetricPolicy::of(config));
    // Stream each rendered row straight into the buffered writer instead of
    // materializing the whole run's rows first: the live buffer is one row
    // string, so the writer's memory is O(1) in the record count. The file and
    // header are created lazily on the first non-skipped row, so an all-skipped
    // run still writes no file.
    let mut writer: Option<BufWriter<File>> = None;
    #[cfg(test)]
    let mut test_rows_written = 0_usize;
    for captured in records.iter().filter(|captured| is_records_side(captured)) {
        let Some(row) = record_csv_row(captured, config, include_trace, &columns) else {
            continue;
        };
        let writer = match writer.take() {
            Some(existing) => writer.insert(existing),
            None => {
                let mut created = create_staged_record_writer(
                    path,
                    "records CSV directory",
                    "records CSV export",
                )?;
                created
                    .write_all(record_csv_header(config, include_trace).as_bytes())
                    .and_then(|()| created.write_all(b"\n"))
                    .with_context(|| format!("writing records CSV header {}", path.display()))?;
                writer.insert(created)
            }
        };
        writer
            .write_all(row.as_bytes())
            .and_then(|()| writer.write_all(b"\n"))
            .with_context(|| format!("writing records CSV row {}", path.display()))?;
        #[cfg(test)]
        {
            test_rows_written += 1;
            inject_record_text_export_failure_after_first_row(writer, test_rows_written)?;
        }
    }
    match writer.as_mut() {
        Some(writer) => publish_staged_record_writer(path, "records CSV export", writer),
        None => discard_previous_record_artifact(path, "records CSV export"),
    }
}

/// Serialize one terminal record through the canonical compatibility shape.
///
/// Live extension workers consume this exact object while the post-run JSONL
/// writer above consumes the same private row builder. This keeps streaming
/// and persisted records on one Rust-owned metric projection.
pub fn record_json_value(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
) -> Result<Value> {
    serde_json::to_value(record_row(
        captured,
        config,
        include_trace,
        wall_clock,
        RecordErrorProjection::Full,
    ))
    .context("serializing live native metric record")
}

/// Serialize one raw request/response row (compact JSON + trailing newline) into
/// `writer`, exactly as [`write_raw_records_jsonl`] emits each line. Shared by the
/// batch writer and the streaming
/// [`crate::records::record_lane::RecordArtifactLane`] so both are
/// byte-identical for the same record. The captured request payload is validated
/// through [`RawValue`] here (preserving its original bytes verbatim), matching the
/// batch writer. `wall_clock` projects the metadata's epoch timestamps
/// (`credit_issued_ns`/`request_start_ns`/`request_ack_ns`/`request_end_ns`/
/// `cancellation_time_ns`; see [`OutputsWallClock`]) — under a virtual clock
/// they are omitted and only the monotonic companions persist.
/// Under the explicit `agentx-1.0.12` profile artifact contract a non-2xx row
/// omits its captured response bodies (the pinned oracle's error-record
/// population); every other contract retains the captured body verbatim.
pub fn write_raw_record_jsonl_row(
    writer: &mut dyn Write,
    captured: &CapturedRecord,
    profile_contract: ProfileArtifactContract,
    wall_clock: &OutputsWallClock,
) -> Result<()> {
    write_raw_record_jsonl_row_projected(writer, captured, false, profile_contract, wall_clock)
}

/// [`write_raw_record_jsonl_row`] for a suite-owned raw artifact: a dispatch
/// aborted before response accounting publishes `was_cancelled: false` (see
/// [`write_suite_record_jsonl_row`]) instead of the ingest's cancellation.
/// Suite raw rows keep the native body-retention contract.
pub fn write_suite_raw_record_jsonl_row(
    writer: &mut dyn Write,
    captured: &CapturedRecord,
    wall_clock: &OutputsWallClock,
) -> Result<()> {
    write_raw_record_jsonl_row_projected(
        writer,
        captured,
        true,
        ProfileArtifactContract::Native,
        wall_clock,
    )
}

fn write_raw_record_jsonl_row_projected(
    writer: &mut dyn Write,
    captured: &CapturedRecord,
    eval_run_owned: bool,
    profile_contract: ProfileArtifactContract,
    wall_clock: &OutputsWallClock,
) -> Result<()> {
    let payload = captured
        .raw
        .as_ref()
        .map(|raw| -> Result<Option<Box<RawValue>>> {
            if raw.record.raw_omitted_due_to_resource_limit {
                anyhow::ensure!(
                    raw.request_payload.is_empty() && raw.record.responses.is_empty(),
                    "resource-exhaustion omission must not contain raw payload or responses"
                );
                return Ok(None);
            }
            Ok(Some(serde_json::from_slice::<Box<RawValue>>(
                &raw.request_payload,
            )?))
        })
        .transpose()
        .map(Option::flatten)
        .with_context(|| {
            format!(
                "validating captured request payload for raw record {}",
                captured.uuid
            )
        })?;
    let row = raw_record_row_projected(
        captured,
        payload.as_deref(),
        eval_run_owned,
        profile_contract,
        wall_clock,
    );
    let secrets = captured
        .raw
        .as_ref()
        .map(|raw| &raw.record.secret_values)
        .filter(|secrets| !secrets.is_empty());
    if let Some(secrets) = secrets {
        let mut value = serde_json::to_value(&row).context("projecting secret-aware raw record")?;
        if redact_raw_record_projection(secrets, &mut value) {
            serde_json::to_writer(&mut *writer, &value)
                .context("serializing redacted raw record export row")?;
        } else {
            // No secret occurred: retain RawValue payload bytes and row order exactly.
            serde_json::to_writer(&mut *writer, &row)
                .context("serializing raw record export row")?;
        }
    } else {
        serde_json::to_writer(&mut *writer, &row).context("serializing raw record export row")?;
    }
    writer
        .write_all(b"\n")
        .context("writing raw record export row newline")
}

/// Write every record's raw exchange row (one compact JSON line each, in the
/// slice's order) to `path`. The file is created eagerly, so an empty run still
/// leaves an empty file. `wall_clock` projects the metadata epoch timestamps
/// (`credit_issued_ns`/`request_start_ns`/`request_ack_ns`/`request_end_ns`/
/// `cancellation_time_ns`); under a virtual clock they are omitted and only the
/// monotonic companions persist. `profile_contract` selects the body-retention
/// rule documented on [`write_raw_record_jsonl_row`].
pub fn write_raw_records_jsonl(
    path: &Path,
    records: &[CapturedRecord],
    profile_contract: ProfileArtifactContract,
    wall_clock: &OutputsWallClock,
) -> Result<()> {
    let mut writer =
        create_staged_record_writer(path, "raw record directory", "native raw record export")?;
    #[cfg(test)]
    let mut test_rows_written = 0_usize;
    for captured in records {
        write_raw_record_jsonl_row(&mut writer, captured, profile_contract, wall_clock)
            .with_context(|| format!("writing raw record export {}", path.display()))?;
        #[cfg(test)]
        {
            test_rows_written += 1;
            inject_record_text_export_failure_after_first_row(&mut writer, test_rows_written)?;
        }
    }
    publish_staged_record_writer(path, "native raw record export", &mut writer)
}

/// The `inputs.json` document prefix, up to and including the opening `[` of the
/// `data` array — byte-identical to what `serde_json::to_writer_pretty` emits for
/// the enclosing document. A streaming writer emits this once, then appends rows
/// with [`InputsDocumentWriter::write_row`] and closes with
/// [`InputsDocumentWriter::finish`].
pub const INPUTS_PREFIX: &str = "{\n  \"data\": [";

/// Two-space indent unit, matching `serde_json`'s `PrettyFormatter` default.
const INPUTS_INDENT: &[u8] = b"                                ";

/// Emit `depth` levels of the two-space indent.
fn write_inputs_indent<W: Write>(writer: &mut W, depth: usize) -> std::io::Result<()> {
    let mut remaining = depth.saturating_mul(2);
    while remaining > 0 {
        let take = remaining.min(INPUTS_INDENT.len());
        writer.write_all(&INPUTS_INDENT[..take])?;
        remaining -= take;
    }
    Ok(())
}

/// Re-indent one already-validated JSON value onto `writer`.
///
/// This reproduces `serde_json`'s `PrettyFormatter` layout (two-space indent,
/// `": "` after a key, no padding inside empty containers) without building a
/// `Value` tree: the value's own bytes are copied verbatim, so key order, number
/// spelling, and string escaping are preserved exactly rather than normalized
/// through a parse-and-reserialize round trip. `base_depth` is the nesting level
/// of the value's own opening bracket in the enclosing document.
fn write_inputs_pretty_raw<W: Write>(
    writer: &mut W,
    raw: &[u8],
    base_depth: usize,
) -> std::io::Result<()> {
    /// Bytes that end a verbatim run of string contents or scalar text.
    const STRUCTURAL: [bool; 256] = {
        let mut table = [false; 256];
        table[b'"' as usize] = true;
        table[b'{' as usize] = true;
        table[b'[' as usize] = true;
        table[b'}' as usize] = true;
        table[b']' as usize] = true;
        table[b',' as usize] = true;
        table[b':' as usize] = true;
        table[b' ' as usize] = true;
        table[b'\t' as usize] = true;
        table[b'\n' as usize] = true;
        table[b'\r' as usize] = true;
        table
    };

    let mut depth = base_depth;
    let mut in_string = false;
    let mut escaped = false;
    let mut index = 0;
    while index < raw.len() {
        let byte = raw[index];
        if in_string {
            // Copy the whole string body (escapes included) in one write.
            let start = index;
            while index < raw.len() {
                let current = raw[index];
                index += 1;
                if escaped {
                    escaped = false;
                } else if current == b'\\' {
                    escaped = true;
                } else if current == b'"' {
                    in_string = false;
                    break;
                }
            }
            writer.write_all(&raw[start..index])?;
            continue;
        }
        match byte {
            b'"' => {
                in_string = true;
                writer.write_all(b"\"")?;
            }
            b'{' | b'[' => {
                let close = if byte == b'{' { b'}' } else { b']' };
                let mut peek = index + 1;
                while peek < raw.len() && raw[peek].is_ascii_whitespace() {
                    peek += 1;
                }
                if peek < raw.len() && raw[peek] == close {
                    // Empty container: `serde_json` emits `{}` / `[]` inline.
                    writer.write_all(&[byte, close])?;
                    index = peek + 1;
                    continue;
                }
                depth += 1;
                writer.write_all(&[byte, b'\n'])?;
                write_inputs_indent(writer, depth)?;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                writer.write_all(b"\n")?;
                write_inputs_indent(writer, depth)?;
                writer.write_all(&[byte])?;
            }
            b',' => {
                writer.write_all(b",\n")?;
                write_inputs_indent(writer, depth)?;
            }
            b':' => writer.write_all(b": ")?,
            b' ' | b'\t' | b'\n' | b'\r' => {}
            _ => {
                // Copy the whole scalar token (`true`, `null`, a number) at once.
                let start = index;
                while index < raw.len() && !STRUCTURAL[raw[index] as usize] {
                    index += 1;
                }
                writer.write_all(&raw[start..index])?;
                continue;
            }
        }
        index += 1;
    }
    Ok(())
}

/// Streaming writer for the `inputs.json` document.
///
/// Emits exactly the bytes `serde_json::to_writer_pretty` produces for the
/// equivalent `{data: [{session_id, payloads}]}` document: two-space indent, no
/// trailing newline, `{}`/`[]` inline. Rows are appended one at a time and each
/// payload is re-indented from its own JSON bytes rather than parsed into a
/// `Value`, so key order, number spelling, and string escaping survive verbatim
/// and no parsed copy of the document is retained.
///
/// This is the layout owner for `inputs.json`: the single-process writer and the
/// distributed worker-group merge both emit through it, which is what makes the
/// merged document byte-identical to a single-worker-group run.
pub struct InputsDocumentWriter<W: Write> {
    writer: W,
    wrote_row: bool,
}

impl<W: Write> InputsDocumentWriter<W> {
    /// Start a document on `writer`.
    pub fn new(mut writer: W) -> std::io::Result<Self> {
        writer.write_all(INPUTS_PREFIX.as_bytes())?;
        Ok(Self {
            writer,
            wrote_row: false,
        })
    }

    /// Append one `{session_id, payloads}` row.
    ///
    /// `payloads` yields each payload's own JSON bytes. Every payload must already
    /// be exactly one valid JSON value; the caller validates it (for example as a
    /// borrowed [`RawValue`]) before handing it over.
    pub fn write_row<'a>(
        &mut self,
        session_id: &str,
        payloads: impl IntoIterator<Item = &'a [u8]>,
    ) -> std::io::Result<()> {
        self.writer
            .write_all(if self.wrote_row { b",\n" } else { b"\n" })?;
        self.writer.write_all(b"    {\n      \"session_id\": ")?;
        serde_json::to_writer(&mut self.writer, session_id)?;
        self.writer.write_all(b",\n      \"payloads\": [")?;
        let mut wrote_payload = false;
        for payload in payloads {
            self.writer
                .write_all(if wrote_payload { b",\n" } else { b"\n" })?;
            self.writer.write_all(b"        ")?;
            write_inputs_pretty_raw(&mut self.writer, payload, 4)?;
            wrote_payload = true;
        }
        self.writer.write_all(if wrote_payload {
            b"\n      ]\n    }"
        } else {
            b"]\n    }"
        })?;
        self.wrote_row = true;
        Ok(())
    }

    /// Close the document and flush the underlying writer. There is no trailing
    /// newline.
    pub fn finish(&mut self) -> std::io::Result<()> {
        self.writer
            .write_all(if self.wrote_row { b"\n  ]\n}" } else { b"]\n}" })?;
        self.writer.flush()
    }
}

/// Write the per-session formatted request payloads as `inputs.json`.
///
/// The shape matches the Pydantic `InputsFile` model
/// (`aiperf.common.models.dataset_models`): a top-level `data` array of
/// `{session_id, payloads}` objects, where each payload is the exact JSON body
/// the runner sent for that turn. Consumers (integration harness, GenAI-Perf
/// compatibility) read multimodal presence directly from
/// `payloads[].messages[].content[]`.
///
/// Credential policy: payloads persist RAW, including any
/// credential passed as a request-body extra input
/// (`--extra-inputs api_key:sk-...`). Keeping the raw payload MATCHES the
/// oracle (it masks neither); `inputs.json` is the faithful record of what
/// was actually sent on the wire — masking it would make the artifact lie
/// about the dispatched request and break replay/debugging. The deliberate
/// divergence from the oracle is on the echo surfaces: every surface that
/// ECHOES the authored configuration (the `CLI Command:` line, the exported
/// `input_config`, the MLflow/W&B params) redacts credential-named extra keys
/// instead. The same policy covers the captured request body embedded in
/// `--export-level raw` record rows ([`write_raw_record_jsonl_row`]): request
/// headers on those rows are redacted
/// (`aiperf_core::model::exchange::redact::redact_header_map`), response headers are omitted
/// entirely (the oracle's raw writer suppresses them by construction), and
/// bodies are not redacted.
///
/// UPLOAD DISCLOSURE: keeping
/// this file raw means the default MLflow artifact upload (`*.json`/`*.jsonl`
/// — only `mlflow_export.json` is excluded) and the W&B online artifact lane
/// send it, and `--export-level raw`'s `profile_export_raw.jsonl`, to the
/// configured tracking server. The raw extra-input credential therefore
/// leaves for the user's tracking server even though every echo surface is
/// redacted. Whether default uploads should
/// exclude these files is the product open product question.
pub fn write_inputs_json(path: &Path, sessions: &[InputSession]) -> Result<()> {
    // The reference writes this document with `orjson.OPT_INDENT_2`: every
    // nested payload is fully indented and there is no trailing newline. The
    // layout is produced by re-indenting each payload's own bytes rather than
    // parsing it into a `Value` and re-serializing it, so key order, number
    // spelling, and string escaping survive verbatim instead of being
    // normalized through a tree.
    //
    // The document is emitted one session at a time instead of materializing
    // every session's `Value` tree and serializing the whole document. A 1 GiB
    // corpus retains ~1 GiB of payloads; holding all of them as `Value` at once
    // cost ~5 GiB of peak RSS and ~11 s of wall clock on the measured host,
    // because the whole document and its trees stayed live until the single
    // `to_writer_pretty` call returned. Streaming keeps only one session's
    // payloads live. The emitted bytes are unchanged: each row is rendered at
    // the four-space base indent `to_writer_pretty` gives it inside the
    // enclosing `data` array, and the separators and closing delimiters are
    // written explicitly.
    //
    // Because rows are validated as they stream, the document is published
    // through [`publish_inputs_json`]: written to a sibling staging file,
    // fsynced, and only then renamed over `path`, with the parent directory
    // fsynced after the rename where the platform supports it. A payload that
    // fails validation, or a crash mid-write, therefore never leaves a
    // truncated `inputs.json` that a reader could mistake for a real one, and
    // the previous document survives any failure before the rename. The rename
    // is durable only where directory sync actually completes; see
    // [`publish_inputs_json`] for the platform qualification.
    publish_inputs_json(path, |writer| write_inputs_document(writer, path, sessions))
}

#[cfg(not(windows))]
type InputsParentDirectory = ();
#[cfg(windows)]
type InputsParentDirectory = File;

/// Create the uniquely named staging file, retaining its parent on Windows so
/// publication and cleanup never need to resolve the staging or destination
/// pathname. The authored parent alias is resolved only at acquisition; later
/// writes and cleanup stay handle-relative. Unix preserves the existing
/// pathname-based sequence.
fn create_inputs_staged(
    parent: &Path,
    file_name: &std::ffi::OsStr,
) -> Result<(String, File, InputsParentDirectory)> {
    let stem = file_name.to_string_lossy();
    #[cfg(not(windows))]
    {
        let (staging_name, file) = aiperf_core::fsio::staging_name::create_staged(&stem, |name| {
            File::create_new(parent.join(name))
        })?;
        Ok((staging_name, file, ()))
    }
    #[cfg(windows)]
    {
        use aiperf_core::fsio::windows_nt;

        let directory = windows_nt::open_directory_path_for_writes_following(parent)?;
        let (staging_name, file) = aiperf_core::fsio::staging_name::create_staged(&stem, |name| {
            let (file, _) = windows_nt::open_relative(
                &directory,
                std::ffi::OsStr::new(name),
                windows_nt::write_only_delete_file_access(),
                windows_nt::FILE_CREATE,
                windows_nt::FILE_NON_DIRECTORY_FILE,
                windows_nt::FILE_ATTRIBUTE_NORMAL,
            )?;
            if let Err(error) = windows_nt::ensure_kind(&file, false) {
                let _ = windows_nt::delete(&file);
                return Err(error);
            }
            Ok(file)
        })?;
        Ok((staging_name, file, directory))
    }
}

/// Publish a complete `inputs.json` document at `path` through the
/// crash-durable sequence shared by the single-process writer and the
/// distributed worker-group merge.
///
/// `write` receives the staging writer and must emit the whole document through
/// it. The sequence is: write the document to a sibling staging file, flush and
/// fsync that file, atomically rename it over `path`, then fsync the parent
/// directory. Any failure before the rename leaves a previous document at
/// `path` untouched and removes the staging file. A parent-directory sync
/// failure after the rename is reported as [`InputsCommitStateError`], which
/// distinguishes "published but not confirmed durable" from a failed publish.
///
/// Durability qualification: the published rename is directory-synced only
/// where `fsync_directory` actually completes. On Windows it is a no-op, and on
/// filesystems that reject the directory open it returns `Ok` without a sync,
/// so the rename is **not** guaranteed durable there — matching the
/// repository's existing "Windows directory durability is not established"
/// boundary. File-content durability is established on every platform by the
/// file `sync_all`.
pub fn publish_inputs_json(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<()> {
    #[cfg(windows)]
    let path = std::path::absolute(path)
        .with_context(|| format!("resolving inputs export path {}", path.display()))?;
    #[cfg(windows)]
    let path = path.as_path();
    let file_name = path
        .file_name()
        .with_context(|| format!("inputs export path {} has no file name", path.display()))?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("creating inputs export directory {}", parent.display()))?;
    let (staging_name, file, parent_directory) = create_inputs_staged(parent, file_name)
        .with_context(|| format!("creating native inputs export beside {}", path.display()))?;
    let staging = parent.join(staging_name);
    write_inputs_staged(&staging, path, &parent_directory, file_name, file, write)
}

/// Admit the observed destination without following its final reparse point.
/// NT POSIX replacement can replace a directory junction as a link entry, so
/// the kernel rename alone does not enforce the inputs directory-leaf refusal.
#[cfg(windows)]
fn refuse_inputs_directory_destination(
    parent: &File,
    name: &std::ffi::OsStr,
) -> std::io::Result<()> {
    use aiperf_core::fsio::windows_nt;

    let open = || {
        #[cfg(test)]
        if let Some(kind) = FAIL_INPUTS_DESTINATION_OPEN.with(std::cell::Cell::take) {
            return Err(std::io::Error::new(
                kind,
                "injected destination open failure",
            ));
        }
        windows_nt::open_relative(
            parent,
            name,
            windows_nt::FILE_READ_ATTRIBUTES | windows_nt::SYNCHRONIZE_ACCESS,
            windows_nt::FILE_OPEN,
            0,
            windows_nt::FILE_ATTRIBUTE_NORMAL,
        )
    };
    match open() {
        Ok((entry, _)) => {
            let inspect = || {
                #[cfg(test)]
                if let Some(kind) = FAIL_INPUTS_DESTINATION_ATTRIBUTES.with(std::cell::Cell::take) {
                    return Err(std::io::Error::new(
                        kind,
                        "injected destination attribute failure",
                    ));
                }
                windows_nt::attributes(&entry)
            };
            if inspect()?.is_directory() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "inputs export destination is a directory or directory reparse point",
                ));
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn write_inputs_staged(
    staging: &Path,
    path: &Path,
    parent_directory: &InputsParentDirectory,
    file_name: &std::ffi::OsStr,
    file: File,
    write: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<()> {
    // Keep the owning handle outside the fallible sequence so Windows cleanup
    // can delete exactly this staged object even when writing or flushing fails.
    let mut writer = BufWriter::new(&file);
    let mut rename_completed = false;
    let written: Result<()> = (|| {
        write(&mut writer)?;
        writer
            .flush()
            .with_context(|| format!("flushing inputs export {}", path.display()))?;
        sync_inputs_file(&file, path)?;
        #[cfg(any(test, feature = "test-util"))]
        if FAIL_INPUTS_PUBLISH.with(std::cell::Cell::get) {
            return Err(anyhow::anyhow!("injected inputs publication failure"));
        }
        #[cfg(not(windows))]
        let published = {
            let _ = (parent_directory, file_name);
            std::fs::rename(staging, path)
        };
        #[cfg(windows)]
        let published =
            refuse_inputs_directory_destination(parent_directory, file_name).and_then(|()| {
                aiperf_core::fsio::windows_nt::rename_replace(&file, parent_directory, file_name)
            });
        published.with_context(|| {
            format!(
                "publishing inputs export {} from {}",
                path.display(),
                staging.display()
            )
        })?;
        rename_completed = true;
        #[cfg(test)]
        if FAIL_INPUTS_AFTER_RENAME.with(std::cell::Cell::get) {
            return Err(anyhow::anyhow!("injected post-rename failure"));
        }
        Ok(())
    })();
    if written.is_err() && !rename_completed {
        // Best effort: only an incomplete rename retains this publisher's
        // staging object. Once the rename completes, this handle names the
        // published destination and must never be deleted by failure cleanup.
        // Unix unlinks its unique staging name; Windows sets delete disposition
        // on the pinned handle rather than resolving a successor.
        #[cfg(not(windows))]
        let _ = std::fs::remove_file(staging);
        #[cfg(windows)]
        let _ = aiperf_core::fsio::windows_nt::delete(&file);
    }
    written?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Err(error) = fsync_directory(parent) {
        // The rename already succeeded, so the destination exists with the new
        // document; only its directory-entry durability is unconfirmed. Report
        // that distinctly so a caller cannot mistake it for a failed publish.
        return Err(anyhow::Error::new(InputsCommitStateError {
            inputs_path: path.to_path_buf(),
            destination_may_exist: true,
            message: format!(
                "inputs.json publication may exist but directory durability was not \
                 confirmed: {error}"
            ),
        }));
    }
    Ok(())
}

/// Sync one staged inputs document before its rename. Keeping the failpoint in
/// this production helper makes the durability test sensitive to deletion of
/// the actual sync call, rather than letting an independent early return pass.
fn sync_inputs_file(file: &std::fs::File, path: &Path) -> Result<()> {
    #[cfg(test)]
    if FAIL_INPUTS_FILE_SYNC.with(std::cell::Cell::get) {
        return Err(anyhow::anyhow!("injected inputs file sync failure"));
    }
    file.sync_all()
        .with_context(|| format!("syncing inputs export {}", path.display()))
}

/// An `inputs.json` destination that was renamed into place but not confirmed
/// durable because the parent-directory sync failed.
///
/// Distinct from a pre-publication failure: the complete document is present at
/// [`Self::inputs_path`] even though the call returned an error.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct InputsCommitStateError {
    /// The intended destination.
    pub inputs_path: std::path::PathBuf,
    /// Whether publication created the destination.
    pub destination_may_exist: bool,
    /// Secret-safe failure detail.
    pub message: String,
}

/// Continue past a post-rename directory-sync failure.
///
/// [`publish_inputs_json`] reports [`InputsCommitStateError`] when the document
/// was renamed into place but the parent-directory sync failed. The complete
/// `inputs.json` is already at the destination, so only namespace durability is
/// unconfirmed; failing the run over that would turn a successful
/// export into a failed one on filesystems (FUSE, some network mounts) where
/// `File::open(dir)` succeeds but `fsync(dir)` errors. This consumes that error,
/// emits a labelled degraded-condition warning, and returns `Ok`; every other
/// error is returned unchanged so a real publication failure still fails the run.
///
/// `context` names the caller so the warning is attributable in a log.
pub fn tolerate_unconfirmed_inputs_publication(
    error: anyhow::Error,
    context: &'static str,
) -> Result<()> {
    match error.downcast::<InputsCommitStateError>() {
        Ok(state) => {
            tracing::warn!(
                context = context,
                inputs_path = %state.inputs_path.display(),
                destination_may_exist = state.destination_may_exist,
                error = %state.message,
                "inputs.json was published but its directory durability is unconfirmed; \
                 continuing with a degraded durability guarantee"
            );
            Ok(())
        }
        Err(error) => Err(error),
    }
}

#[cfg(all(test, windows))]
thread_local! {
    static FAIL_INPUTS_DESTINATION_OPEN: std::cell::Cell<Option<std::io::ErrorKind>> = const { std::cell::Cell::new(None) };
    static FAIL_INPUTS_DESTINATION_ATTRIBUTES: std::cell::Cell<Option<std::io::ErrorKind>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    static FAIL_INPUTS_FILE_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static FAIL_INPUTS_PUBLISH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    static FAIL_INPUTS_AFTER_RENAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only: fail the next Windows destination open before publication.
#[cfg(all(test, windows))]
fn inject_inputs_destination_open_failure(kind: std::io::ErrorKind) {
    FAIL_INPUTS_DESTINATION_OPEN.with(|flag| flag.set(Some(kind)));
}

/// Test-only: fail the next Windows destination attribute query before publication.
#[cfg(all(test, windows))]
fn inject_inputs_destination_attributes_failure(kind: std::io::ErrorKind) {
    FAIL_INPUTS_DESTINATION_ATTRIBUTES.with(|flag| flag.set(Some(kind)));
}

/// Test-only: force the staged file's `sync_all` to fail, proving the rename
/// only runs after the file is synced.
#[cfg(test)]
pub(crate) fn inject_inputs_file_sync_failure(fail: bool) {
    FAIL_INPUTS_FILE_SYNC.with(|flag| flag.set(fail));
}

/// Inject a publication failure after the staged document is written and
/// fsynced but before the rename. Test-only: proves the previous artifact at the
/// published path survives a mid-publication failure.
#[cfg(any(test, feature = "test-util"))]
pub fn inject_inputs_publish_failure(fail: bool) {
    FAIL_INPUTS_PUBLISH.with(|flag| flag.set(fail));
}

/// Test-only: force a fallible step immediately after a successful rename so
/// cleanup cannot delete the destination it just published.
#[cfg(test)]
pub(crate) fn inject_inputs_after_rename_failure(fail: bool) {
    FAIL_INPUTS_AFTER_RENAME.with(|flag| flag.set(fail));
}

/// Stream the `inputs.json` document for `sessions` into `writer`.
/// `path` is the published name, used only in diagnostics.
///
/// The document is emitted through [`InputsDocumentWriter`], the same layout
/// owner the distributed worker-group merge writes through, so a
/// single-process run and a merged distributed run are byte-identical by
/// construction. Each payload is validated as exactly one JSON value through a
/// borrowed [`RawValue`] and then re-indented from its own bytes: the payloads
/// are already canonical `serde_json` output (they are the bodies the runner
/// dispatched), so a parse into a `Value` tree and a re-serialize would only
/// reproduce the bytes it started from, at the cost of a full tree per turn.
///
/// The caller ([`publish_inputs_json`]) owns the flush, file sync, and rename.
fn write_inputs_document(
    writer: &mut dyn Write,
    path: &Path,
    sessions: &[InputSession],
) -> Result<()> {
    let mut writer = InputsDocumentWriter::new(writer)
        .with_context(|| format!("creating inputs export {}", path.display()))?;
    for session in sessions {
        let payloads = session
            .payloads
            .iter()
            .map(|payload| {
                serde_json::from_slice::<&RawValue>(payload.as_ref()).with_context(|| {
                    format!(
                        "validating inputs.json payload for conversation {:?}",
                        session.session_id
                    )
                })
            })
            .collect::<Result<Vec<&RawValue>>>()?;
        writer
            .write_row(
                &session.session_id,
                payloads.iter().map(|payload| payload.get().as_bytes()),
            )
            .with_context(|| format!("serializing inputs export {}", path.display()))?;
    }
    writer
        .finish()
        .with_context(|| format!("flushing inputs export {}", path.display()))
}

/// Outputs schema token, shared by the batch writer, the streaming lane, and the
/// distributed shard merge. It is the upstream Python exporter's `"1.1"` token,
/// and the Python-defined row fields (`session_num`, `conversation_id` with `""`
/// for none, `turn_index`, `x_request_id`, `benchmark_phase`, wall-clock
/// `request_start_ns` / `request_end_ns` (`null` under a virtual clock),
/// `metrics`, and `response_text` as Python's per-frame `get_text()` join) are
/// unchanged. Native rows add only the run-origin-relative
/// `request_{start,end}_monotonic_ns` pair, the separate provider
/// `reasoning_text`, and token-native `output_token_ids`. The document carries
/// the `warmup` array and per-row `benchmark_phase` labels, as Python does.
pub const OUTPUTS_SCHEMA_VERSION: &str = "1.1";

/// The `outputs.json` document prefix up to (and including) the opening `[` of the
/// `data` array, byte-identical to what `serde_json::to_writer_pretty` emits for the
/// enclosing native outputs document. The streaming lane writes this once, then appends
/// pretty entries (see [`outputs_entry_indented`]), the `warmup` array, and the
/// matching suffix. Must stay consistent with [`OUTPUTS_SCHEMA_VERSION`]; a test
/// pins the pair.
pub(crate) const OUTPUTS_PREFIX: &str = "{\n  \"schema_version\": \"1.1\",\n  \"data\": [";

/// Maps a record's run-origin-relative timestamps onto wall-clock epoch
/// nanoseconds for `outputs.json`'s Python-parity `request_start_ns` /
/// `request_end_ns`.
///
/// Record ingest timestamps are measured from the run origin (the execution
/// clock's reading when the run started, possibly shifted to a distributed
/// shared origin), not from the clock's raw timeline. [`Self::at_run_origin`]
/// therefore rebases the run's single `UtcMonotonicAnchor` so its monotonic
/// coordinate zero is that origin; a relative timestamp then projects directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputsWallClock {
    /// A real clock: the run's UTC anchor rebased onto the run origin.
    Anchored(UtcMonotonicAnchor),
    /// A virtual clock has no wall clock; the wall-clock fields are `null`
    /// rather than a fabricated instant.
    Virtual,
}

impl OutputsWallClock {
    /// Rebase `anchor` (captured on the clock's raw timeline) so that
    /// `run_origin_ns` on that same timeline becomes relative coordinate zero.
    pub fn at_run_origin(anchor: &UtcMonotonicAnchor, run_origin_ns: i64) -> Result<Self> {
        let origin_utc_ns = anchor
            .utc_ns_at(run_origin_ns)
            .context("projecting the run origin onto UTC")?;
        let rebased = UtcMonotonicAnchor::new(origin_utc_ns, 0, anchor.uncertainty_ns)
            .context("rebasing the outputs UTC anchor onto the run origin")?;
        Ok(Self::Anchored(rebased))
    }

    /// Wall-clock epoch nanoseconds for a run-origin-relative timestamp, or
    /// `None` under a virtual clock. A projection that would leave the
    /// representable post-epoch range is also `None`, so one pathological
    /// record cannot fail the whole document.
    pub(crate) fn project(&self, relative_ns: i64) -> Option<i64> {
        match self {
            Self::Anchored(anchor) => anchor.utc_ns_at(relative_ns).ok(),
            Self::Virtual => None,
        }
    }
}

/// An `outputs.json` destination bundled with the wall-clock mapping its rows
/// need, so a writer can never hold one without the other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputsArtifact {
    /// Final `outputs.json` path.
    pub path: std::path::PathBuf,
    /// Run-origin wall-clock mapping for `request_start_ns` / `request_end_ns`.
    pub wall_clock: OutputsWallClock,
}

/// A JSONL or Parquet records destination bundled with its run-origin UTC
/// mapping. Real-clock metadata is dated independently of trace capture;
/// virtual clocks never fabricate epoch instants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordArtifact {
    /// Final records artifact path.
    pub path: std::path::PathBuf,
    /// Run-origin wall-clock mapping for metadata and rich trace timestamps.
    pub wall_clock: OutputsWallClock,
}

/// Project one captured record into its `outputs.json` row, labeled with its
/// benchmark phase. Shared by the batch [`write_outputs_json`] and the streaming
/// lane so both select the same `OUTPUT_METRICS` and text fields.
#[cfg(test)]
fn output_row<'a>(
    captured: &'a CapturedRecord,
    config: &MetricsConfig,
    wall_clock: &OutputsWallClock,
) -> OutputRow<'a> {
    output_row_with_values(captured, config, wall_clock, None)
}

/// [`output_row`] from canonical values the caller already projected (the
/// authoritative exact fold). `None` selects the fallback projection.
fn output_row_with_values<'a>(
    captured: &'a CapturedRecord,
    config: &MetricsConfig,
    wall_clock: &OutputsWallClock,
    values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
) -> OutputRow<'a> {
    let metrics = match values {
        Some(values) => record_metrics_from_values(values, config),
        None => record_metrics(captured, config),
    };
    let metrics = OUTPUT_METRICS
        .iter()
        .filter_map(|name| metrics.get(name).map(|metric| (*name, metric.value)))
        .collect();
    OutputRow {
        session_num: captured.ingest.session_num,
        conversation_id: captured.ingest.conversation_id.as_deref().unwrap_or(""),
        turn_index: captured.ingest.turn_index,
        x_request_id: captured.uuid,
        benchmark_phase: captured.ingest.phase,
        request_start_ns: wall_clock.project(captured.ingest.start_ns),
        request_end_ns: request_end_wall_ns(&captured.ingest, wall_clock),
        request_start_monotonic_ns: captured.ingest.start_ns,
        request_end_monotonic_ns: captured.ingest.end_ns,
        metrics,
        response_text: captured.output.response_text.as_deref(),
        reasoning_text: captured.output.reasoning_text.as_deref(),
        output_token_ids: captured.output.output_token_ids.as_deref(),
    }
}

/// The four-space base indent an `outputs.json` entry carries inside its phase
/// array: two for the object nesting, two for the array nesting.
const OUTPUTS_ENTRY_BASE_INDENT: usize = 4;

/// Serialization reserve for one `outputs.json` entry. Only a starting capacity
/// for the per-record byte buffer; a longer entry grows as it always did.
const OUTPUTS_ENTRY_TYPICAL_BYTES: usize = 512;

/// A [`serde_json::ser::Formatter`] rendering `serde_json::to_string_pretty`'s
/// two-space nesting shifted right by [`OUTPUTS_ENTRY_BASE_INDENT`] spaces.
///
/// An `outputs.json` entry sits two levels deep inside the phase array, so
/// [`outputs_entry_indented`] must prefix every line with four spaces. Writing
/// that indent during serialization avoids materializing the un-indented
/// document and then re-indenting it in a second pass. The structural methods
/// mirror `PrettyFormatter` exactly, so the bytes match
/// `to_string_pretty` + re-indent.
struct OutputsEntryFormatter {
    current_indent: usize,
    has_value: bool,
}

impl OutputsEntryFormatter {
    fn new() -> Self {
        Self {
            current_indent: 0,
            has_value: false,
        }
    }

    /// Write the indent for a line at nesting `level`: the base shift plus two
    /// spaces per level.
    fn write_indent<W>(&self, writer: &mut W, level: usize) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        const SPACES: &[u8; 32] = b"                                ";
        let mut remaining = OUTPUTS_ENTRY_BASE_INDENT + level * 2;
        while remaining > 0 {
            let chunk = remaining.min(SPACES.len());
            writer.write_all(&SPACES[..chunk])?;
            remaining -= chunk;
        }
        Ok(())
    }

    /// Write the base shift before the entry's own opening delimiter.
    ///
    /// `PrettyFormatter` writes a top-level delimiter with no indent because a
    /// parent container normally introduces the line; the entry has no parent
    /// here, so the base shift is written explicitly.
    fn begin_value<W>(&self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        if self.current_indent == 0 {
            self.write_indent(writer, 0)?;
        }
        Ok(())
    }
}

impl serde_json::ser::Formatter for OutputsEntryFormatter {
    fn begin_array<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        self.begin_value(writer)?;
        self.current_indent += 1;
        self.has_value = false;
        writer.write_all(b"[")
    }

    fn end_array<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        self.current_indent -= 1;
        if self.has_value {
            writer.write_all(b"\n")?;
            self.write_indent(writer, self.current_indent)?;
        }
        writer.write_all(b"]")
    }

    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        writer.write_all(if first { b"\n" } else { b",\n" })?;
        self.write_indent(writer, self.current_indent)
    }

    fn end_array_value<W>(&mut self, _writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        self.has_value = true;
        Ok(())
    }

    fn begin_object<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        self.begin_value(writer)?;
        self.current_indent += 1;
        self.has_value = false;
        writer.write_all(b"{")
    }

    fn end_object<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        self.current_indent -= 1;
        if self.has_value {
            writer.write_all(b"\n")?;
            self.write_indent(writer, self.current_indent)?;
        }
        writer.write_all(b"}")
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        writer.write_all(if first { b"\n" } else { b",\n" })?;
        self.write_indent(writer, self.current_indent)
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        writer.write_all(b": ")
    }

    fn end_object_value<W>(&mut self, _writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + Write,
    {
        self.has_value = true;
        Ok(())
    }
}

/// Serialize one record's `outputs.json` entry indented to sit inside its phase
/// array, byte-for-byte as `serde_json::to_writer_pretty` would render that element
/// within the enclosing native outputs document (every line shifted right by four spaces:
/// two for the object nesting, two for the array nesting). Returns the record's phase
/// alongside the entry so the streaming lane can route it to `data` or `warmup`,
/// matching the batch [`write_outputs_json`] partition.
pub fn outputs_entry_indented(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    wall_clock: &OutputsWallClock,
) -> Result<(Phase, String)> {
    outputs_entry_indented_with_values(captured, config, wall_clock, None)
}

/// [`outputs_entry_indented`] from canonical values the caller already
/// projected (the authoritative exact fold). `None` selects the fallback
/// projection.
pub fn outputs_entry_indented_with_values(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    wall_clock: &OutputsWallClock,
    values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
) -> Result<(Phase, String)> {
    let row = output_row_with_values(captured, config, wall_clock, values);
    // `String` is not an `io::Write`, so serialize into a byte buffer and adopt
    // it; serde_json only ever emits UTF-8. One entry is a few hundred bytes of
    // metadata, metrics and indentation, so reserve that up front instead of
    // regrowing the buffer several times per record.
    let mut bytes = Vec::with_capacity(OUTPUTS_ENTRY_TYPICAL_BYTES);
    let mut serializer =
        serde_json::Serializer::with_formatter(&mut bytes, OutputsEntryFormatter::new());
    row.serialize(&mut serializer)
        .context("serializing outputs export entry")?;
    let indented = String::from_utf8(bytes).context("outputs export entry is not valid UTF-8")?;
    Ok((captured.ingest.phase, indented))
}

/// Write response and reasoning text for every record through the bounded native
/// spool. Profiling and warmup rows are ordered by
/// `(phase, session_num, turn_index, arrival_ordinal)` and atomically published.
///
/// The document carries Python's `1.1` schema token (see
/// [`OUTPUTS_SCHEMA_VERSION`]): `response_text` is Python's `get_text()` join,
/// provider reasoning is also retained in the native-only `reasoning_text`, and
/// `request_{start,end}_ns` are wall-clock epoch nanoseconds
/// projected through `wall_clock` (`null` under a virtual clock) beside the
/// run-origin-relative `*_monotonic_ns` pair.
pub fn write_outputs_json(
    path: &Path,
    records: &[CapturedRecord],
    config: &MetricsConfig,
    wall_clock: &OutputsWallClock,
) -> Result<()> {
    let mut spool = crate::records::native_outputs::NativeOutputsSpool::new(path)?;
    for captured in records {
        let (phase, entry) = outputs_entry_indented(captured, config, wall_clock)?;
        spool.append(
            phase,
            captured.ingest.session_num,
            u64::from(captured.ingest.turn_index),
            &entry,
        )?;
    }
    spool.finish(path).map(|_| ())
}

fn record_row(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
    error_projection: RecordErrorProjection,
) -> RecordRow {
    record_row_with_values(
        captured,
        config,
        include_trace,
        wall_clock,
        error_projection,
        None,
    )
}

fn record_row_with_values(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    include_trace: bool,
    wall_clock: &OutputsWallClock,
    error_projection: RecordErrorProjection,
    values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
) -> RecordRow {
    let record = &captured.ingest;
    let eval_run_owned = error_projection == RecordErrorProjection::EvalRunTypedOnly;
    let error = classify_record_error(captured, error_projection).map(|classified| RecordError {
        code: classified.code,
        error_type: classified.error_type,
        message: classified.message,
        cause: classified.cause,
        cause_chain: classified.cause_chain,
    });
    let metrics = record_json_metrics(captured, config, error.is_some(), values);
    let request_start_wall_ns = wall_clock.project(record.start_ns);
    RecordRow {
        retry_of: captured.output.retry_of,
        metadata: RecordMetadata {
            session_num: record.session_num,
            x_request_id: captured.uuid,
            x_correlation_id: captured.x_correlation_id.clone(),
            conversation_id: record.conversation_id.clone(),
            turn_index: record.turn_index,
            source_kind: record.source_kind.clone(),
            source_trace_id: record
                .replay_source
                .as_ref()
                .map(|source| source.trace_id.clone()),
            source_outer_idx: record
                .replay_source
                .as_ref()
                .map(|source| source.outer_index),
            source_inner_idx: record
                .replay_source
                .as_ref()
                .and_then(|source| source.inner_index),
            credit_issued_ns: record.admit_ns.and_then(|ns| wall_clock.project(ns)),
            request_start_ns: request_start_wall_ns,
            request_ack_ns: request_ack_wall_ns(record, wall_clock),
            request_end_ns: request_end_wall_ns(record, wall_clock),
            worker_id: record_worker_id(record),
            record_processor_id: record_worker_id(record),
            benchmark_phase: record.phase,
            phase_index: record.phase_index,
            profiling_index: record.profiling_index,
            phase_name: record.phase_name.clone(),
            phase_kind: record.phase_kind.clone(),
            was_cancelled: projected_cancellation_ns(record, eval_run_owned).is_some(),
            cancellation_time_ns: projected_cancellation_ns(record, eval_run_owned)
                .and_then(|ns| wall_clock.project(ns)),
            slice: SliceColumns::from_ingest(record),
            context_overflow_skip: record.context_overflow_skip,
            agent_depth: record.agent_depth,
            parent_correlation_id: record.parent_correlation_id.clone(),
            root_correlation_id: effective_root_correlation_id(record, &captured.x_correlation_id),
            agent: AgentRecordColumns::from_ingest(record),
            credit_issued_monotonic_ns: record.admit_ns,
            request_start_monotonic_ns: record.start_ns,
            first_token_monotonic_ns: record.first_token_ns,
            request_end_monotonic_ns: record.end_ns,
            cancellation_time_monotonic_ns: projected_cancellation_ns(record, eval_run_owned),
            actual_transport_route: record.transport.actual_route,
            transport_fallback_reason: record.transport.fallback_reason,
            global_dispatch_index: record.global_dispatch_index,
            worker_assignment_index: record.worker_assignment_index,
            is_prewarm: record.is_prewarm,
        },
        metrics,
        trace_data: include_trace.then(|| trace_value(record, wall_clock)),
        spec_decode_acceptance: record.spec_decode_acceptance.clone(),
        error,
        load_report: record.load_report.clone(),
    }
}

/// Wall-clock instant 2xx response headers arrived, the reference
/// `request_ack_ns` (`recv_start_perf_ns`, stamped only for 2xx responses).
/// The transport records it only for 2xx, and it is kept when the body or
/// stream fails afterwards: the reference exports it for errored records too.
fn request_ack_wall_ns(record: &RecordIngest, wall_clock: &OutputsWallClock) -> Option<i64> {
    let setup = record.http.stream_setup_ns?;
    wall_clock.project(record.start_ns.checked_add(setup)?)
}

/// Wall-clock instant of the last raw response message, falling back to the
/// transport terminal: the reference anchors `request_end_ns` on
/// `responses[-1].perf_ns`, which counts every SSE message (usage-only chunks
/// and `[DONE]` included), not on connection close. Latency metrics keep their
/// content-based end; only this export instant follows the raw stream.
/// Transports that record no raw response timing fall back to the last
/// content response.
fn request_end_wall_ns(record: &RecordIngest, wall_clock: &OutputsWallClock) -> Option<i64> {
    wall_clock.project(record.last_response_end_ns())
}

#[cfg(test)]
fn raw_record_row<'a>(
    captured: &'a CapturedRecord,
    payload: Option<&'a RawValue>,
) -> RawRecordRow<'a> {
    raw_record_row_projected(
        captured,
        payload,
        false,
        ProfileArtifactContract::Native,
        &OutputsWallClock::Virtual,
    )
}

fn raw_record_row_projected<'a>(
    captured: &'a CapturedRecord,
    payload: Option<&'a RawValue>,
    eval_run_owned: bool,
    profile_contract: ProfileArtifactContract,
    wall_clock: &OutputsWallClock,
) -> RawRecordRow<'a> {
    let ingest = &captured.ingest;
    let raw = captured.raw.as_ref();
    let request_headers = raw.map(|raw| redact_header_map(&raw.record.request_headers));
    let status = raw.and_then(|raw| raw.record.status);
    // Exact successful-body EOF, only ever present on a retained raw exchange
    // whose transport drained the response to end-of-stream. Native-only: the
    // pinned AgentX 1.0.12 artifact contract has no such field, and adding one
    // there would break byte parity with that oracle.
    let response_body_eof_perf_ns = profile_contract
        .is_native()
        .then(|| {
            raw.and_then(|raw| raw.record.trace.as_ref())
                .and_then(|trace| trace.response_body_eof_ns)
        })
        .flatten();
    let responses = raw
        .map(|raw| {
            // The explicit AgentX 1.0.12 artifact contract matches the pinned
            // oracle's error-record population: a non-2xx body projects only
            // into the classified error, never into raw responses. The native
            // contract retains the captured body verbatim, and a 2xx record
            // whose content failed validation keeps its frames either way.
            if profile_contract.is_agentx_1_0_12()
                && status.is_some_and(|status| !(200..300).contains(&status))
            {
                Vec::new()
            } else {
                raw.record.responses.iter().map(response_value).collect()
            }
        })
        .unwrap_or_default();
    let error = raw
        .and_then(|raw| {
            if let Some(error) = &raw.record.error {
                return Some(error_value(error));
            }
            // An unabsorbed request carries no transport completion. Its raw
            // evidence may know cancellation even when the metric reduction
            // does not; do not rewrite standard rows or infer wire receipt.
            if raw.record.end_ns.is_none()
                && raw.record.status.is_none()
                && raw.record.responses.is_empty()
                && !raw.request_payload.is_empty()
            {
                if raw.record.cancellation_ns.is_some() {
                    return Some(error_value(
                        &aiperf_core::model::exchange::measure::ErrorDetails::cancelled(
                            "request cancelled before a completed transport exchange was retained",
                        ),
                    ));
                }
                if ingest.errored {
                    return Some(error_value(
                        &aiperf_core::model::exchange::measure::ErrorDetails::other(
                            "completed transport exchange unavailable for retained request",
                        ),
                    ));
                }
            }
            None
        })
        .or_else(|| native_error_value(ingest, eval_run_owned));
    let cleanup_error = raw.and_then(|raw| raw.record.cleanup_error.as_ref().map(error_value));
    RawRecordRow {
        retry_of: captured.output.retry_of,
        metadata: RawRecordMetadata {
            session_num: ingest.session_num,
            x_request_id: captured.uuid,
            x_correlation_id: captured.x_correlation_id.clone(),
            conversation_id: ingest.conversation_id.clone(),
            turn_index: ingest.turn_index,
            agent_depth: ingest.agent_depth,
            parent_correlation_id: ingest.parent_correlation_id.clone(),
            root_correlation_id: effective_root_correlation_id(ingest, &captured.x_correlation_id),
            agent: AgentRecordColumns::from_ingest(ingest),
            credit_issued_ns: ingest.admit_ns.and_then(|ns| wall_clock.project(ns)),
            request_start_ns: wall_clock.project(ingest.start_ns),
            request_ack_ns: request_ack_wall_ns(ingest, wall_clock),
            request_end_ns: request_end_wall_ns(ingest, wall_clock),
            worker_id: record_worker_id(ingest),
            actual_transport_route: ingest.transport.actual_route,
            transport_fallback_reason: ingest.transport.fallback_reason,
            global_dispatch_index: ingest.global_dispatch_index,
            worker_assignment_index: ingest.worker_assignment_index,
            record_processor_id: record_worker_id(ingest),
            benchmark_phase: ingest.phase,
            phase_index: ingest.phase_index,
            phase_name: ingest.phase_name.clone(),
            phase_kind: ingest.phase_kind.clone(),
            profiling_index: ingest.profiling_index,
            was_cancelled: projected_cancellation_ns(ingest, eval_run_owned).is_some(),
            cancellation_time_ns: projected_cancellation_ns(ingest, eval_run_owned)
                .and_then(|ns| wall_clock.project(ns)),
            slice: SliceColumns::from_ingest(ingest),
            context_overflow_skip: ingest.context_overflow_skip,
            is_prewarm: ingest.is_prewarm,
            source_kind: ingest.source_kind.clone(),
            source_trace_id: ingest
                .replay_source
                .as_ref()
                .map(|source| source.trace_id.clone()),
            source_outer_idx: ingest
                .replay_source
                .as_ref()
                .map(|source| source.outer_index),
            source_inner_idx: ingest
                .replay_source
                .as_ref()
                .and_then(|source| source.inner_index),
            credit_issued_monotonic_ns: ingest.admit_ns,
            request_start_monotonic_ns: ingest.start_ns,
            first_token_monotonic_ns: ingest.first_token_ns,
            request_end_monotonic_ns: ingest.end_ns,
            cancellation_time_monotonic_ns: projected_cancellation_ns(ingest, eval_run_owned),
        },
        start_perf_ns: raw.map_or(ingest.start_ns, |raw| raw.record.start_ns),
        response_body_eof_perf_ns,
        payload_omission_reason: raw
            .filter(|raw| raw.record.raw_omitted_due_to_resource_limit)
            .map(|_| "raw_capture_resource_exhausted"),
        request_headers,
        status,
        responses,
        error,
        cleanup_error,
        cache_bust_marker: ingest.cache_bust_marker.clone(),
        cache_bust_target: ingest.cache_bust_target.clone(),
        payload,
    }
}

fn response_value(response: &Response) -> Value {
    match response {
        Response::Sse(message) => sse_response_value(message),
        Response::AwsEventStream(message) => aws_eventstream_response_value(message),
        Response::Text(response) => text_response_value(response),
        Response::Binary(response) => binary_response_value(response),
    }
}

// This projection owns the trusted DTO structure. Arbitrary tool arguments
// and header maps use the core generic walker, never DTO key exemptions.
fn redact_raw_record_projection(
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
    row: &mut Value,
) -> bool {
    fn strings(
        secrets: &aiperf_core::model::exchange::redact::SecretValues,
        value: &mut Value,
    ) -> bool {
        match value {
            Value::String(_) => secrets.redact_json(value),
            Value::Array(items) => items
                .iter_mut()
                .fold(false, |changed, child| strings(secrets, child) | changed),
            Value::Object(object) => object
                .values_mut()
                .fold(false, |changed, child| strings(secrets, child) | changed),
            _ => false,
        }
    }
    let mut changed = false;
    if let Some(metadata) = row.get_mut("metadata").and_then(Value::as_object_mut) {
        for (key, value) in metadata {
            if !matches!(
                key.as_str(),
                // raw_record_row_projected constructs this UUID directly from
                // captured.uuid, not an endpoint/header/authoring label. Raw
                // reconciliation depends on preserving that producer identity.
                "x_request_id"
                    | "benchmark_phase"
                    | "actual_transport_route"
                    | "transport_fallback_reason"
            ) {
                changed |= strings(secrets, value);
            }
        }
    }
    if let Some(value) = row.get_mut("request_headers") {
        changed |= secrets.redact_json(value);
    }
    if let Some(value) = row.get_mut("payload") {
        changed |= secrets.redact_provider_json(value);
    }
    for key in ["error", "cleanup_error"] {
        if let Some(value) = row.get_mut(key) {
            changed |= strings(secrets, value);
        }
    }
    let mut documents = Vec::new();
    let mut locations = Vec::new();
    if let Some(responses) = row.get_mut("responses").and_then(Value::as_array_mut) {
        for (index, response) in responses.iter_mut().enumerate() {
            if let Some(content_type) = response.get_mut("content_type")
                && !matches!(
                    content_type.as_str(),
                    Some(
                        "application/json"
                            | "text/event-stream"
                            | "text/plain"
                            | "application/octet-stream"
                    )
                )
            {
                changed |= secrets.redact_json(content_type);
            }
            if let Some(encoded) = response.get_mut("raw_bytes") {
                changed |= secrets.redact_base64(encoded);
            }
            for key in ["text", "line", "raw_line"] {
                if let Some(value) = response.get_mut(key) {
                    if let Some(text) = value.as_str() {
                        if let Ok(document) = serde_json::from_str::<Value>(text) {
                            documents.push(document);
                            locations.push(format!("/responses/{index}/{key}"));
                        } else {
                            changed |= secrets.redact_json(value);
                        }
                    } else {
                        changed |= secrets.redact_provider_json(value);
                    }
                }
            }
            if let Some(packets) = response.get_mut("packets").and_then(Value::as_array_mut) {
                let data: Vec<_> = packets
                    .iter()
                    .enumerate()
                    .filter(|(_, packet)| packet["name"] == "data")
                    .map(|(at, packet)| (at, packet["value"].as_str().unwrap_or("").to_owned()))
                    .collect();
                let joined = data
                    .iter()
                    .map(|(_, text)| text.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                if !data.is_empty() && joined != "[DONE]" {
                    // The joined payload is written back to the first data packet with
                    // a string value: a leading valueless (bare) `data` packet retains
                    // its explicit null and cannot capture the valued payload.
                    let destination = data
                        .iter()
                        .map(|&(at, _)| at)
                        .find(|&at| packets[at]["value"].is_string());
                    if let (Some(destination), Ok(document)) =
                        (destination, serde_json::from_str::<Value>(&joined))
                    {
                        documents.push(document);
                        locations.push(format!("/responses/{index}/packets/{destination}/value"));
                        // Only existing string values are rewritten: a valueless
                        // packet keeps its explicit null instead of gaining a string.
                        for &(at, _) in &data {
                            if at == destination {
                                continue;
                            }
                            if let Some(slot) =
                                packets[at].get_mut("value").filter(|v| v.is_string())
                            {
                                *slot = Value::String(String::new());
                                changed = true;
                            }
                        }
                    } else {
                        for (at, _) in &data {
                            if let Some(slot) =
                                packets[*at].get_mut("value").filter(|v| v.is_string())
                            {
                                *slot = Value::String("[REDACTED:invalid-provider-payload]".into());
                                changed = true;
                            }
                        }
                    }
                }
                for packet in packets {
                    // Packet DTO names are closed except Other; inspect those
                    // without allowing a secret-bearing custom name to escape.
                    if !matches!(
                        packet["name"].as_str(),
                        Some("data" | "event" | "id" | "retry" | "comment")
                    ) {
                        changed |= secrets.redact_json(&mut packet["name"]);
                    }
                    // Mutate an existing `value` only; redaction leaves a valueless
                    // packet's explicit null untouched.
                    let is_event = packet["name"] == "event";
                    let is_data = packet["name"] == "data";
                    if let Some(slot) = packet.get_mut("value") {
                        if is_event {
                            let mut kind = json!({"type": slot.take()});
                            changed |= secrets.redact_provider_json(&mut kind);
                            *slot = kind["type"].take();
                        } else if !is_data {
                            changed |= secrets.redact_json(slot);
                        }
                    }
                }
            }
        }
    }
    changed |= secrets.redact_provider_sequence(&mut documents);
    for (document, path) in documents.into_iter().zip(locations) {
        if let Some(value) = row.pointer_mut(&path) {
            let encoded = Value::String(document.to_string());
            changed |= *value != encoded;
            *value = encoded;
        }
    }
    changed
}

/// Project one AWS eventstream line into the raw-record row: the oracle's
/// `AwsEventStreamMessage` dumps `{perf_ns, line, raw_line}` in declaration
/// order, with `raw_line` (pydantic `bytes`) emitted as its UTF-8 string —
/// always exact here because the reader strict-decoded the line.
fn aws_eventstream_response_value(
    message: &aiperf_core::model::exchange::measure::AwsEventStreamMessage,
) -> Value {
    json!({
        "perf_ns": message.perf_ns,
        "line": message.line,
        // Valid UTF-8 by construction (the reader rejects a line that is
        // not), so the lossy conversion is the exact text.
        "raw_line": String::from_utf8_lossy(&message.raw_line),
    })
}

fn sse_response_value(message: &SseMessage) -> Value {
    let packets = message
        .packets
        .iter()
        .map(|packet| json!({"name": sse_field_name(&packet.name), "value": &packet.value}))
        .collect::<Vec<_>>();
    json!({"perf_ns": message.perf_ns, "packets": packets})
}

fn sse_field_name(name: &SseFieldName) -> &str {
    match name {
        SseFieldName::Data => "data",
        SseFieldName::Event => "event",
        SseFieldName::Id => "id",
        SseFieldName::Retry => "retry",
        SseFieldName::Comment => "comment",
        SseFieldName::Other(name) => name,
    }
}

fn text_response_value(response: &TextResponse) -> Value {
    json!({
        "perf_ns": response.perf_ns,
        "text": response.text,
        "content_type": &response.content_type,
    })
}

/// Binary bodies always use URL-safe padded base64, including UTF-8 and empty bodies.
fn binary_response_value(response: &BinaryResponse) -> Value {
    json!({
        "perf_ns": response.perf_ns,
        "raw_bytes": BASE64_URL_SAFE.encode(&response.raw_bytes),
        "content_type": &response.content_type,
    })
}

/// Project a transport [`ErrorDetails`](aiperf_core::model::exchange::measure::ErrorDetails)
/// into the raw-record error object.
///
/// Optional error fields are omitted when absent, matching the oracle's
/// `model_dump(exclude_none=True)` shape.
fn error_value(error: &aiperf_core::model::exchange::measure::ErrorDetails) -> Value {
    let error = error.clone().into_redacted();
    let mut value = json!({
        // The free-form report-type override (an AWS eventstream failure's
        // server-side label) wins over the kind's canonical name.
        "type": error.report_type(),
        "message": error.message,
    });
    if let Some(code) = error.code {
        value["code"] = json!(code);
    }
    if let Some(cause) = &error.cause {
        value["cause"] = json!(cause);
    }
    if let Some(cause_chain) = &error.cause_chain {
        value["cause_chain"] = json!(cause_chain);
    }
    value
}

/// Whether a record's cancellation reaches a row as a cancellation.
///
/// A cancellation that aborted the dispatch before it began response
/// accounting is an unabsorbed abort: the run's own accounting keeps
/// `canceled`. Suite-owned rows carry the generic native-transport failure
/// instead, while the confirmed cancellation stays in the raw exchange's
/// content-free `RequestCancellationError`/499. Profile-owned rows keep the
/// ingest's cancellation unchanged.
fn projected_canceled(record: &RecordIngest, eval_run_owned: bool) -> bool {
    record.canceled && !(eval_run_owned && record.unabsorbed_abort)
}

/// Metadata reports an observation independently of terminal/error policy.
/// A terminal-only cancellation retains the existing Native end-time fallback.
fn projected_cancellation_ns(record: &RecordIngest, eval_run_owned: bool) -> Option<i64> {
    if eval_run_owned && record.unabsorbed_abort {
        return None;
    }
    record
        .cancellation_observed_ns
        .or_else(|| record.canceled.then_some(record.end_ns))
}

fn native_error_value(record: &RecordIngest, eval_run_owned: bool) -> Option<Value> {
    if let Some(error) = &record.error_details {
        return Some(error_value(error));
    }
    let canceled = projected_canceled(record, eval_run_owned);
    (record.errored || (eval_run_owned && record.unabsorbed_abort) || canceled).then(|| {
        // Optional error fields are omitted when absent, matching the oracle's
        // `model_dump(exclude_none=True)` shape exactly as `error_value` does.
        let mut value = json!({
            "type": if canceled {
                "NativeRequestCancelled"
            } else {
                "NativeRequestError"
            },
            "message": if canceled {
                "request was cancelled by benchmark policy"
            } else {
                GENERIC_REQUEST_FAILURE_MESSAGE
            },
        });
        if canceled {
            value["code"] = json!(499);
        }
        value
    })
}

/// One record's per-record metric results with their catalog spec: the typed
/// projection every per-record lowering shares.
pub(crate) struct RecordMetricResult {
    pub(crate) spec: &'static MetricSpec,
    pub(crate) value: f64,
}

/// The record's canonical per-record values, from a throwaway single-row store.
fn record_metric_values(
    captured: &CapturedRecord,
    config: &MetricsConfig,
) -> aiperf_core::model::metrics::accumulator::RecordMetricValues {
    let mut accumulator = MetricsAccumulator::with_config(config.clone());
    // Process into a throwaway single-row store, not at the record's absolute
    // `request_index`: a store sized at `request_index` would be `request_index`
    // rows wide, so the per-record reduction would scan O(request_index) rows for
    // every metric — O(N^2) across the run and the dominant export cost. Row 0
    // yields byte-identical results (only the one occupied row is ever selected),
    // and a fresh accumulator's only row *is* row 0, which is what
    // `process_record_unindexed` selects; ingesting the record by reference
    // therefore matches clearing `request_index` without copying the record.
    //
    // Per-record metrics describe the request itself; a skip-path record's
    // outputs.json metrics must not depend on the accumulator's skip branch. A
    // loop scenario's load request (`outside_slice`) is likewise kept out of
    // every aggregate but still exports its own per-record row, as the oracle's
    // record processor computes it before the accumulator drops it. Those
    // records are the only ones that need a corrected copy; the row's slice
    // columns still come from the captured record.
    let corrected;
    let record = if captured.ingest.context_overflow_skip || captured.ingest.outside_slice {
        corrected = {
            let mut copy = captured.ingest.clone();
            copy.context_overflow_skip = false;
            copy.outside_slice = false;
            copy
        };
        &corrected
    } else {
        &captured.ingest
    };

    // Project the inserted row directly instead of running the whole record-tier
    // reduction and keeping only each distribution's average: the reduction
    // builds a `BTreeMap` of `MetricResult`s (three owned `String`s per metric)
    // and a full distribution per metric to describe a single value. The
    // exact-row projection is the one the streaming lane already consumes, so the
    // values are identical (see `record_lane`'s byte-parity test). Sketch storage
    // keeps no rows, so it retains the reduction.
    if !matches!(config.storage_mode, MetricsStorageMode::Sketch { .. })
        && let Ok(Some(values)) = accumulator.process_record_at_ordinal(record, 0, true)
    {
        return mask_effective_latency(values, record);
    }

    accumulator.process_record_unindexed(record);
    accumulator
        .export_record_results()
        .into_values()
        .filter_map(|result| Some((result.source_tag?, result.representative_value())))
        .collect()
}

/// Drop `effective_latency` where the aggregate reduction masks it.
///
/// The reduction excludes errored and content-empty records from that metric's
/// base distribution; the exact-row projection has no such mask, so the
/// exporter applies the same predicate here. `RecordIngest::answered` is the
/// store's content-presence column at ingest, exactly
/// `ColumnStore::is_empty_response`'s negation.
fn mask_effective_latency(
    values: aiperf_core::model::metrics::accumulator::RecordMetricValues,
    record: &RecordIngest,
) -> aiperf_core::model::metrics::accumulator::RecordMetricValues {
    if !record.errored && record.answered() {
        return values;
    }
    values
        .into_iter()
        .filter(|(tag, _)| *tag != MetricTagId::EffectiveLatency)
        .collect()
}

pub(crate) fn record_metric_results(
    captured: &CapturedRecord,
    config: &MetricsConfig,
) -> Vec<RecordMetricResult> {
    record_metric_results_from_values(&record_metric_values(captured, config), config)
}

fn record_metric_results_from_values(
    results: &aiperf_core::model::metrics::accumulator::RecordMetricValues,
    config: &MetricsConfig,
) -> Vec<RecordMetricResult> {
    let policy = aiperf_core::model::metrics::RecordMetricPolicy::of(config);
    // Unordered: every consumer of this projection is order-insensitive — the
    // CSV/Parquet/outputs lowerings key by tag and `selected_outputs` looks its
    // metrics up by tag — so the hot path does not sort here.
    results
        .iter()
        .filter_map(|(tag, value)| {
            let spec = aiperf_core::model::metrics::catalog::spec_for(*tag);
            if !policy.admits(spec) {
                return None;
            }
            Some(RecordMetricResult {
                spec,
                value: value.as_f64()?,
            })
        })
        .collect()
}

/// [`record_metric_results`] keyed by metric id, for the scalar CSV, Parquet,
/// and `outputs.json` lowerings. Catalog tags are `&'static str`, so the key
/// carries no per-record allocation.
fn record_metrics(
    captured: &CapturedRecord,
    config: &MetricsConfig,
) -> BTreeMap<&'static str, RecordMetric> {
    record_metrics_from_results(record_metric_results(captured, config))
}

/// [`record_metrics`] from values the caller already projected (the
/// authoritative exact fold), so the CSV/Parquet/`outputs.json` lowerings do
/// not rebuild a throwaway accumulator per record.
fn record_metrics_from_values(
    values: &aiperf_core::model::metrics::accumulator::RecordMetricValues,
    config: &MetricsConfig,
) -> BTreeMap<&'static str, RecordMetric> {
    record_metrics_from_results(record_metric_results_from_values(values, config))
}

fn record_metrics_from_results(
    results: Vec<RecordMetricResult>,
) -> BTreeMap<&'static str, RecordMetric> {
    results
        .into_iter()
        .map(|metric| {
            (
                metric.spec.tag.as_str(),
                RecordMetric {
                    value: metric.value,
                    unit: metric.spec.def.unit.as_str(),
                },
            )
        })
        .collect()
}

/// Project the record's canonical values into the reference JSONL value shapes
/// and order: integer metrics whose display unit equals their base unit stay
/// integers (the reference converts only across units), `inter_chunk_latency`
/// is the per-gap list in display units, and keys follow the reference record
/// processor's computation order for a valid or an error record, with
/// native-only metrics trailing.
fn record_json_metrics(
    captured: &CapturedRecord,
    config: &MetricsConfig,
    is_error_record: bool,
    values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
) -> RecordJsonMetrics {
    let exclusion = MetricFlags::record_exclusion(config.visibility);
    let record = &captured.ingest;
    let mut metrics = match values {
        Some(values) => record_json_metric_entries(
            values.iter().map(|(tag, value)| (*tag, *value)),
            values.len(),
            exclusion,
            record,
        ),
        None => {
            let values = record_metric_values(captured, config);
            let capacity = values.len();
            record_json_metric_entries(values, capacity, exclusion, record)
        }
    };
    MetricExportOrder::record(
        reference_record_metric_filters(config, captured.ingest.tokens.uses_server_counts),
        is_error_record,
    )
    .sort(&mut metrics);
    RecordJsonMetrics(metrics)
}

/// Lower canonical `(tag, value)` pairs into the reference metric entries,
/// applying the record-tier and visibility filter in the same pass. Entries
/// leave here in alphabetical order — the stable stand-in order the export sort
/// keeps for metrics the reference order does not name.
fn record_json_metric_entries(
    values: impl IntoIterator<Item = (MetricTagId, MetricValue)>,
    capacity: usize,
    exclusion: MetricFlags,
    record: &RecordIngest,
) -> Vec<(String, RecordJsonMetric)> {
    let mut metrics: Vec<(String, RecordJsonMetric)> = Vec::with_capacity(capacity);
    for (tag, value) in values {
        let spec = aiperf_core::model::metrics::catalog::spec_for(tag);
        if !spec.is_per_record() || spec.flags.intersects(exclusion) {
            continue;
        }
        let Some(value) = value.as_f64() else {
            continue;
        };
        metrics.push((
            spec.tag.as_str().to_owned(),
            RecordJsonMetric {
                value: json_metric_value(spec, value, record),
                unit: spec.display_unit().unwrap_or(spec.unit()).as_str(),
            },
        ));
    }
    metrics.sort_by(|left, right| left.0.cmp(&right.0));
    metrics
}

fn json_metric_value(spec: &MetricSpec, value: f64, record: &RecordIngest) -> RecordJsonValue {
    use aiperf_core::model::report::units::MetricValueType;
    let definition = &spec.def;
    let unit = definition.unit;
    let display = definition.effective_display_unit();
    if let Some(series) = per_record_series(spec.tag, record) {
        return RecordJsonValue::List(
            series
                .iter()
                .map(|sample| {
                    let sample = *sample as f64;
                    unit.convert_value(sample, display).unwrap_or(sample)
                })
                .collect(),
        );
    }
    match definition.value_type {
        MetricValueType::Int
            if unit == display && value.fract() == 0.0 && value.abs() < 9_007_199_254_740_992.0 =>
        {
            RecordJsonValue::Int(value as i64)
        }
        _ => RecordJsonValue::Float(value),
    }
}

/// The per-record sample series behind a list-valued metric, in base units.
/// The reference exports these metrics as the list itself; `None` for scalar
/// metrics and for a list metric whose series is empty.
fn per_record_series(tag: MetricTagId, record: &RecordIngest) -> Option<&[i64]> {
    match tag {
        MetricTagId::InterChunkLatency if !record.gaps_ns.is_empty() => Some(&record.gaps_ns),
        _ => None,
    }
}

fn trace_value(record: &RecordIngest, wall_clock: &OutputsWallClock) -> Value {
    match record.trace_data.as_deref() {
        Some(rich) => rich_trace_value(rich, wall_clock),
        None => compact_trace_value(record),
    }
}

/// The compact `trace_data` shape: 13 flat duration/count fields from the
/// native metric facts. The projection for every record without a retained rich
/// trace (non-HTTP transports, dry runs, dispatches that errored before
/// transport capture), and the same values the CSV/Parquet `trace_*` columns
/// carry.
fn compact_trace_value(record: &RecordIngest) -> Value {
    json!({
        "trace_type": "aiperf-transport-http",
        "stream_setup_ns": record.http.stream_setup_ns,
        "blocked_ns": record.http.blocked_ns,
        "dns_lookup_ns": record.http.dns_lookup_ns,
        "connecting_ns": record.http.connecting_ns,
        "sending_ns": record.http.sending_ns,
        "waiting_ns": record.http.waiting_ns,
        "receiving_ns": record.http.receiving_ns,
        "duration_ns": record.http.duration_ns,
        "connection_reused": record.http.connection_reused,
        "data_sent_bytes": record.http.data_sent_bytes,
        "data_received_bytes": record.http.data_received_bytes,
        "chunks_sent": record.http.chunks_sent,
        "chunks_received": record.http.chunks_received,
    })
}

/// The oracle-shaped rich `trace_data` projection: the pinned
/// Python `AioHttpTraceDataExport` field order (pinned ai-dynamo/aiperf @
/// 62510dc2b, key order verified against an executed
/// `model_dump(exclude_none=True)` probe), with
/// every captured timestamp projected from run-origin-relative to wall-clock
/// epoch nanoseconds through `wall_clock` and `None` values omitted, matching
/// the oracle's `exclude_none` dump.
///
/// - Chunk lists serialize as `[timestamp_ns, size]` pairs; empty lists and
///   zero counts are emitted, as the oracle emits them.
/// - Headers arrive already redacted from the dispatch seam; names are
///   lowercase because the `http` crate normalizes them at capture.
/// - `tcp_connect_end_ns` is TLS-inclusive (`tls_connect_end_ns` when present),
///   matching the oracle's aiohttp `on_connection_create_end` span.
/// - The computed k6/HAR durations derive from the run-origin-relative values;
///   differences are invariant under the wall-clock shift.
/// - `trace_type` stays the native token `aiperf-transport-http`; unlike
///   `outputs.json`, this document does not use the Python schema token.
///
/// Under a virtual clock every wall-clock timestamp — and both chunk lists,
/// whose elements are timestamps — is omitted rather than fabricated; the
/// counts, byte totals, header maps, status, socket facts, and durations
/// remain. A projection that leaves the representable post-epoch range drops
/// that field (and, for a chunk list, the whole list) rather than failing the
/// row, mirroring [`OutputsWallClock::project`].
fn rich_trace_value(rich: &RichTraceData, wall_clock: &OutputsWallClock) -> Value {
    let trace = &rich.trace;
    let mut out = serde_json::Map::with_capacity(38);
    let mut put = |key: &str, value: Option<Value>| {
        if let Some(value) = value {
            out.insert(key.to_string(), value);
        }
    };
    // One absolute timestamp: omit when absent or unprojectable.
    let at = |ns: Option<i64>| ns.and_then(|ns| wall_clock.project(ns)).map(Value::from);
    // One chunk list: omit under a virtual clock or when any element leaves
    // the representable range; emit (possibly empty) otherwise.
    let chunks = |chunks: &[(i64, u64)]| -> Option<Value> {
        if matches!(wall_clock, OutputsWallClock::Virtual) {
            return None;
        }
        chunks
            .iter()
            .map(|(ts, size)| Some(json!([wall_clock.project(*ts)?, size])))
            .collect::<Option<Vec<Value>>>()
            .map(Value::Array)
    };
    // One header map: emit when retained (even empty), omit when the turn
    // retained none (restricted-transient policy).
    let headers = |headers: &Option<BTreeMap<String, String>>| -> Option<Value> {
        headers.as_ref().map(|headers| {
            headers
                .iter()
                .map(|(name, value)| (name.clone(), Value::from(value.clone())))
                .collect::<serde_json::Map<String, Value>>()
                .into()
        })
    };

    put("trace_type", Some(Value::from("aiperf-transport-http")));
    put("request_send_start_ns", at(trace.request_send_start_ns));
    put("request_headers", headers(&rich.request_headers));
    put("request_headers_sent_ns", at(trace.request_headers_sent_ns));
    put("request_chunks", chunks(&trace.request_chunks));
    put("request_send_end_ns", at(trace.request_send_end_ns));
    put(
        "request_chunks_count",
        Some(trace.request_chunks_count.into()),
    );
    put(
        "request_bytes_total",
        Some(trace.request_bytes_total.into()),
    );
    put(
        "response_status_code",
        trace.response_status_code.map(Value::from),
    );
    put(
        "response_reason",
        trace.response_reason.clone().map(Value::from),
    );
    put(
        "response_receive_start_ns",
        at(trace.response_receive_start_ns),
    );
    put("response_headers", headers(&rich.response_headers));
    put(
        "response_headers_received_ns",
        at(trace.response_headers_received_ns),
    );
    put("response_chunks", chunks(&trace.response_chunks));
    put(
        "response_chunks_count",
        Some(trace.response_chunks_count.into()),
    );
    put(
        "response_bytes_total",
        Some(trace.response_bytes_total.into()),
    );
    put("response_receive_end_ns", at(trace.response_receive_end_ns));
    put("error_timestamp_ns", at(trace.error_timestamp_ns));
    put(
        "connection_pool_wait_start_ns",
        at(trace.connection_pool_wait_start_ns),
    );
    put(
        "connection_pool_wait_end_ns",
        at(trace.connection_pool_wait_end_ns),
    );
    put("tcp_connect_start_ns", at(trace.tcp_connect_start_ns));
    // TLS-inclusive, matching the oracle's aiohttp span: the oracle's
    // `tcp_connect_end_ns` is `on_connection_create_end`, which covers the
    // TLS handshake on HTTPS.
    put(
        "tcp_connect_end_ns",
        at(trace.tls_connect_end_ns.or(trace.tcp_connect_end_ns)),
    );
    put("connection_reused_ns", at(trace.connection_reused_ns));
    put("dns_cache_hit_ns", at(trace.dns_cache_hit_ns));
    put("dns_cache_miss_ns", at(trace.dns_cache_miss_ns));
    put("dns_lookup_start_ns", at(trace.dns_lookup_start_ns));
    put("dns_lookup_end_ns", at(trace.dns_lookup_end_ns));
    put("local_ip", trace.local_ip.clone().map(Value::from));
    put("local_port", trace.local_port.map(Value::from));
    put("remote_ip", trace.remote_ip.clone().map(Value::from));
    put("remote_port", trace.remote_port.map(Value::from));
    // Computed k6/HAR durations, base class first, then the aiohttp subclass
    // additions — the oracle's computed-field emission order.
    put("sending_ns", trace.sending().map(Value::from));
    put("waiting_ns", trace.waiting().map(Value::from));
    put("receiving_ns", trace.receiving().map(Value::from));
    put("duration_ns", trace.duration().map(Value::from));
    put("blocked_ns", trace.blocked_for_export().map(Value::from));
    put(
        "dns_lookup_ns",
        trace.dns_lookup_for_export().map(Value::from),
    );
    put("connecting_ns", trace.connecting().map(Value::from));
    Value::Object(out)
}

/// Fixed wall-clock mapping (run origin at UTC 1.7e18) shared by this crate's
/// outputs tests so batch and streaming documents stay byte-comparable.
#[cfg(test)]
pub(crate) fn test_outputs_wall_clock() -> OutputsWallClock {
    OutputsWallClock::Anchored(
        UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0)
            .expect("fixed test anchor is post-epoch"),
    )
}

#[cfg(test)]
mod tests {
    use super::exporter_measurement::{
        ArtifactTreeEntry, artifact_tree_observable_bytes, measure_exporter_interval,
    };
    use super::*;
    use aiperf_core::model::exchange::measure::RequestRecord;
    use aiperf_core::model::metrics::captured::{CapturedHttpExchange, CapturedModelOutput};
    use aiperf_core::model::metrics::{Phase, TokenCounts};

    /// The streaming `inputs.json` writer must emit exactly the bytes
    /// `serde_json::to_string_pretty` produces for the equivalent document. The
    /// payloads are in the canonical form `write_inputs_json` emits (a parse of a
    /// worker-group file round-trips them unchanged) and cover the layout's hard
    /// cases: empty containers, nesting, escapes, unicode, and number spelling.
    #[test]
    fn inputs_document_writer_matches_pretty_rendering() {
        let values: Vec<Value> = vec![
            json!({"model": "m", "messages": [{"role": "user", "content": "hi \"there\"\n\ttab"}]}),
            json!({"empty_obj": {}, "empty_arr": [], "nested": [{"a": [1, 2, {"b": null}]}], "ok": true}),
            json!({"unicode": "héllo — 世界", "escaped": "éA", "slash": "a/b"}),
            json!({"floats": [1.5, -0.0, 100000.0], "ints": [0, -7]}),
            json!([]),
            json!("bare string"),
            json!(42),
        ];
        let payloads: Vec<String> = values
            .iter()
            .map(|value| serde_json::to_string(value).unwrap())
            .collect();
        let raw: Vec<&RawValue> = payloads
            .iter()
            .map(|payload| serde_json::from_str::<&RawValue>(payload).unwrap())
            .collect();

        let mut streamed = Vec::new();
        let mut writer = InputsDocumentWriter::new(&mut streamed).unwrap();
        writer
            .write_row(
                "session-a",
                raw.iter().map(|payload| payload.get().as_bytes()),
            )
            .unwrap();
        writer
            .write_row("session-b", std::iter::empty::<&[u8]>())
            .unwrap();
        writer.finish().unwrap();

        let document = json!({
            "data": [
                {"session_id": "session-a", "payloads": values},
                {"session_id": "session-b", "payloads": []},
            ]
        });
        assert_eq!(
            String::from_utf8(streamed).unwrap(),
            serde_json::to_string_pretty(&document).unwrap()
        );
    }

    /// An empty document is `{"data": []}` with the array inline and no trailing
    /// newline, exactly as the pretty renderer emits it.
    #[test]
    fn inputs_document_writer_renders_an_empty_document() {
        let mut streamed = Vec::new();
        let mut writer = InputsDocumentWriter::new(&mut streamed).unwrap();
        writer.finish().unwrap();
        assert_eq!(
            String::from_utf8(streamed).unwrap(),
            serde_json::to_string_pretty(&json!({"data": []})).unwrap()
        );
    }

    /// The re-indenter copies the payload's own bytes, so a number spelling or
    /// escape that a parse-and-reserialize round trip would normalize survives
    /// verbatim.
    #[test]
    fn inputs_document_writer_preserves_payload_bytes_verbatim() {
        let payload = r#"{"exp":1e5,"escaped":"A","ratio":1.50}"#;
        let raw = serde_json::from_str::<&RawValue>(payload).unwrap();
        let mut streamed = Vec::new();
        let mut writer = InputsDocumentWriter::new(&mut streamed).unwrap();
        writer
            .write_row("s", std::iter::once(raw.get().as_bytes()))
            .unwrap();
        writer.finish().unwrap();
        let text = String::from_utf8(streamed).unwrap();
        assert!(text.contains(r#""exp": 1e5"#), "{text}");
        assert!(text.contains(r#""escaped": "A""#), "{text}");
        assert!(text.contains(r#""ratio": 1.50"#), "{text}");
    }

    /// Both projections of the same record's cancellation metadata: the
    /// profile JSONL row and the raw exchange row must agree.
    fn cancellation_metadata(
        observed_ns: Option<i64>,
        canceled: bool,
        unabsorbed_abort: bool,
        eval_run_owned: bool,
    ) -> (serde_json::Value, serde_json::Value) {
        let mut ingest = RecordIngest::minimal(1_000_000_000, 1_100_000_000, Phase::Profiling);
        ingest.cancellation_observed_ns = observed_ns;
        ingest.canceled = canceled;
        ingest.unabsorbed_abort = unabsorbed_abort;
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "cancellation-observation-controls".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let projection = if eval_run_owned {
            RecordErrorProjection::EvalRunTypedOnly
        } else {
            RecordErrorProjection::Full
        };
        let row = serde_json::to_value(
            record_row(
                &captured,
                &MetricsConfig::default(),
                false,
                &OutputsWallClock::Virtual,
                projection,
            )
            .metadata,
        )
        .unwrap();
        let raw = serde_json::to_value(
            raw_record_row_projected(
                &captured,
                None,
                eval_run_owned,
                ProfileArtifactContract::Native,
                &OutputsWallClock::Virtual,
            )
            .metadata,
        )
        .unwrap();
        (row, raw)
    }

    /// Sort a projected value set into a comparable order: the exact-row
    /// projection walks the catalog, the reduction walks a `BTreeMap` keyed by
    /// tag string, and consumers are order-insensitive.
    fn sorted_values(
        mut values: aiperf_core::model::metrics::accumulator::RecordMetricValues,
    ) -> Vec<(MetricTagId, MetricValue)> {
        values.sort_by_key(|(tag, _)| *tag);
        values
    }

    /// The exact-row projection must agree with the full record-tier reduction
    /// for the one case where the reduction masks a metric: `effective_latency`
    /// is excluded from errored and content-empty records.
    #[test]
    fn exact_row_metric_projection_matches_the_reduction_for_masked_records() {
        let config = MetricsConfig::default();
        for (label, errored, first_token_ns) in [
            ("errored_with_content", true, Some(6_000_000)),
            ("errored_without_content", true, None),
            ("success_without_content", false, None),
            ("success_with_content", false, Some(6_000_000)),
        ] {
            let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
            // `effective_latency` is stored whenever admission is known, so an
            // errored record carries a value the reduction must mask.
            ingest.admit_ns = Some(500_000);
            ingest.errored = errored;
            ingest.first_token_ns = first_token_ns;
            ingest.tokens = TokenCounts {
                input: Some(8),
                output: Some(3),
                requested_output: Some(3),
                ..TokenCounts::default()
            };
            let captured = CapturedRecord {
                uuid: Uuid::from_u128(11),
                x_correlation_id: "projection-parity".into(),
                output: CapturedModelOutput::from_parts("deterministic output", None),
                raw: None,
                ingest,
            };

            let projected = sorted_values(record_metric_values(&captured, &config));
            let mut reduction = MetricsAccumulator::with_config(config.clone());
            reduction.process_record_unindexed(&captured.ingest);
            let reduced = sorted_values(
                reduction
                    .export_record_results()
                    .into_values()
                    .filter_map(|result| Some((result.source_tag?, result.representative_value())))
                    .collect(),
            );
            assert_eq!(projected, reduced, "{label}");
        }
    }

    #[test]
    fn observed_cancellation_sets_row_flag_and_observed_instant() {
        // The observation alone establishes the cancellation fact, and the
        // observed instant wins over the transport terminal (1_100_000_000) in
        // BOTH the profile row and the raw exchange row.
        let (metadata, raw) = cancellation_metadata(Some(1_040_000_000), false, false, false);
        assert_eq!(metadata["was_cancelled"], serde_json::json!(true));
        assert_eq!(
            metadata["cancellation_time_monotonic_ns"],
            serde_json::json!(1_040_000_000_i64)
        );
        assert_eq!(raw["was_cancelled"], serde_json::json!(true));
        assert_eq!(
            raw["cancellation_time_monotonic_ns"],
            serde_json::json!(1_040_000_000_i64)
        );
    }

    #[test]
    fn terminal_cancellation_without_observation_keeps_terminal_time() {
        let (metadata, raw) = cancellation_metadata(None, true, false, false);
        assert_eq!(metadata["was_cancelled"], serde_json::json!(true));
        assert_eq!(
            metadata["cancellation_time_monotonic_ns"],
            serde_json::json!(1_100_000_000_i64)
        );
        assert_eq!(
            raw["cancellation_time_monotonic_ns"],
            serde_json::json!(1_100_000_000_i64)
        );
    }

    #[test]
    fn unobserved_uncancelled_row_keeps_cancellation_absent() {
        let (metadata, raw) = cancellation_metadata(None, false, false, false);
        assert_eq!(metadata["was_cancelled"], serde_json::json!(false));
        assert!(metadata.get("cancellation_time_monotonic_ns").is_none());
        assert_eq!(raw["was_cancelled"], serde_json::json!(false));
        assert!(raw.get("cancellation_time_monotonic_ns").is_none());
    }

    #[test]
    fn suite_owned_unabsorbed_abort_still_projects_failure() {
        // Even with an observed instant, the suite-owned rows carry
        // the failure projection, not the cancellation.
        let (metadata, raw) = cancellation_metadata(Some(1_050_000_000), true, true, true);
        assert_eq!(metadata["was_cancelled"], serde_json::json!(false));
        assert!(metadata.get("cancellation_time_monotonic_ns").is_none());
        assert_eq!(raw["was_cancelled"], serde_json::json!(false));
        assert!(raw.get("cancellation_time_monotonic_ns").is_none());
    }

    #[test]
    fn observed_cancellation_metadata_never_manufactures_a_terminal_error() {
        for observed in [None, Some(0), Some(-7), Some(1_040_000_000)] {
            let mut ingest = RecordIngest::minimal(1_000_000_000, 1_100_000_000, Phase::Profiling);
            ingest.first_token_ns = Some(1_020_000_000);
            ingest.last_content_ns = Some(1_040_000_000);
            ingest.tokens.input = Some(8);
            ingest.tokens.output = Some(4);
            let mut captured = CapturedRecord {
                uuid: Uuid::from_u128(7),
                x_correlation_id: "observation-only".into(),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            };
            let config = MetricsConfig::default();
            let before =
                record_json_value(&captured, &config, false, &OutputsWallClock::Virtual).unwrap();
            captured.ingest.cancellation_observed_ns = observed;
            let after =
                record_json_value(&captured, &config, false, &OutputsWallClock::Virtual).unwrap();
            let raw = serde_json::to_value(raw_record_row(&captured, None)).unwrap();
            assert_eq!(after["metadata"]["was_cancelled"], observed.is_some());
            assert_eq!(
                after["metadata"]["cancellation_time_monotonic_ns"].as_i64(),
                observed
            );
            assert_eq!(raw["metadata"]["was_cancelled"], observed.is_some());
            assert_eq!(
                raw["metadata"]["cancellation_time_monotonic_ns"].as_i64(),
                observed
            );
            assert!(after.get("error").is_none());
            assert!(raw.get("error").is_none());
            assert!(classify_record_error(&captured, RecordErrorProjection::Full).is_none());
            assert!(native_error_value(&captured.ingest, false).is_none());
            assert!(!captured.ingest.canceled);
            assert!(
                aiperf_core::model::metrics::outcome::Outcome::of_record(&captured.ingest)
                    .is_success()
            );
            assert_eq!(
                serde_json::to_vec(&before["metrics"]).unwrap(),
                serde_json::to_vec(&after["metrics"]).unwrap()
            );
            let csv = record_csv_row(
                &captured,
                &config,
                false,
                &aiperf_core::model::metrics::record_metric_columns(
                    aiperf_core::model::metrics::RecordMetricPolicy::of(&config),
                ),
            )
            .unwrap();
            let cells: Vec<_> = csv.split(',').collect();
            let column = |name| {
                CSV_METADATA_COLUMNS
                    .iter()
                    .position(|candidate| *candidate == name)
                    .unwrap()
            };
            assert_eq!(
                cells[column("was_cancelled")],
                observed.is_some().to_string()
            );
            assert_eq!(
                cells[column("cancellation_time_monotonic_ns")],
                csv_opt_i64(observed)
            );
            {
                let row =
                    per_record_parquet_row(&captured, &config, false, &OutputsWallClock::Virtual);
                assert_eq!(row.was_cancelled, observed.is_some());
                assert_eq!(row.cancellation_time_ns, observed);
            }
        }
    }

    #[test]
    fn cancellation_metadata_preserves_terminal_fallback_and_suite_suppression() {
        let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
        assert_eq!(projected_cancellation_ns(&record, false), None);
        record.canceled = true;
        assert_eq!(projected_cancellation_ns(&record, false), Some(100));
        record.cancellation_observed_ns = Some(40);
        assert_eq!(projected_cancellation_ns(&record, false), Some(40));
        record.unabsorbed_abort = true;
        assert_eq!(projected_cancellation_ns(&record, true), None);
        assert!(!projected_canceled(&record, true));
        assert_eq!(
            native_error_value(&record, true).unwrap()["type"],
            "NativeRequestError"
        );
    }

    #[test]
    fn observed_cancellation_survives_physical_batch_and_streaming_artifacts() {
        use crate::records::record_lane::RecordArtifactLane;
        use arrow::array::{Array, BooleanArray, Int64Array, StringArray};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let config = MetricsConfig::default();
        let cases = [
            (None, false, false, None),
            (Some(0), false, false, Some(0)),
            (Some(-7), false, false, Some(-7)),
            (Some(1_040_000_000), false, false, Some(1_040_000_000)),
            (None, true, false, Some(1_100_000_000)),
            (Some(1_040_000_000), true, false, Some(1_040_000_000)),
            (Some(1_040_000_000), false, true, Some(1_040_000_000)),
        ];
        let records: Vec<_> = cases
            .iter()
            .enumerate()
            .map(|(index, &(observed, canceled, failed, _))| {
                let mut ingest =
                    RecordIngest::minimal(1_000_000_000, 1_100_000_000, Phase::Profiling);
                ingest.first_token_ns = Some(1_020_000_000);
                ingest.last_content_ns = Some(1_040_000_000);
                ingest.tokens.input = Some(8);
                ingest.tokens.output = Some(4);
                ingest.canceled = canceled;
                ingest.errored = failed;
                ingest.cancellation_observed_ns = observed;
                let error = failed.then(|| {
                    aiperf_core::model::exchange::measure::ErrorDetails::http(
                        503,
                        "service unavailable",
                    )
                });
                ingest.error_details = error.clone();
                CapturedRecord {
                    uuid: Uuid::from_u128(index as u128 + 1),
                    x_correlation_id: format!("observed-{index}"),
                    output: CapturedModelOutput::from_parts("content", None),
                    raw: Some(CapturedHttpExchange {
                        request_payload: bytes::Bytes::from_static(b"{}"),
                        record: RequestRecord {
                            start_ns: ingest.start_ns,
                            end_ns: Some(ingest.end_ns),
                            cancellation_ns: observed,
                            error,
                            ..Default::default()
                        },
                    }),
                    ingest,
                }
            })
            .collect();
        for anchored in [false, true] {
            let wall = if anchored {
                test_outputs_wall_clock()
            } else {
                OutputsWallClock::Virtual
            };
            for streaming in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let path = |name| directory.path().join(name);
                if streaming {
                    let lane = RecordArtifactLane::new(
                        Some(RecordArtifact {
                            path: path("records.jsonl"),
                            wall_clock: wall,
                        }),
                        Some(RecordArtifact {
                            path: path("raw.jsonl"),
                            wall_clock: wall,
                        }),
                        Some(path("records.csv")),
                        Some(RecordArtifact {
                            path: path("records.parquet"),
                            wall_clock: wall,
                        }),
                        None,
                        false,
                        aiperf_core::model::metrics::RecordMetricPolicy::of(&config),
                        ProfileArtifactContract::Native,
                    )
                    .unwrap()
                    .unwrap();
                    for record in &records {
                        lane.write(record, &config).unwrap();
                    }
                    lane.finish().unwrap();
                } else {
                    write_records_jsonl(&path("records.jsonl"), &records, &config, false, &wall)
                        .unwrap();
                    write_raw_records_jsonl(
                        &path("raw.jsonl"),
                        &records,
                        ProfileArtifactContract::Native,
                        &wall,
                    )
                    .unwrap();
                    write_records_csv(&path("records.csv"), &records, &config, false).unwrap();
                    write_records_parquet(
                        &path("records.parquet"),
                        &records,
                        &config,
                        false,
                        &wall,
                    )
                    .unwrap();
                }
                let read_jsonl = |name| -> Vec<Value> {
                    std::fs::read_to_string(path(name))
                        .unwrap()
                        .lines()
                        .map(|line| serde_json::from_str(line).unwrap())
                        .collect()
                };
                let jsonl = read_jsonl("records.jsonl");
                let raw = read_jsonl("raw.jsonl");
                let csv_text = std::fs::read_to_string(path("records.csv")).unwrap();
                // Fixture cells contain no commas or escaped quotes.
                let csv: Vec<Vec<_>> = csv_text
                    .lines()
                    .map(|line| line.split(',').collect())
                    .collect();
                let csv_index = |name| csv[0].iter().position(|cell| *cell == name).unwrap();
                let mut parquet = ParquetRecordBatchReaderBuilder::try_new(
                    File::open(path("records.parquet")).unwrap(),
                )
                .unwrap()
                .build()
                .unwrap();
                let batch = parquet.next().unwrap().unwrap();
                assert!(parquet.next().is_none());
                assert_eq!(batch.num_rows(), cases.len());
                assert_eq!(jsonl.len(), cases.len());
                assert_eq!(raw.len(), cases.len());
                assert_eq!(csv.len(), cases.len() + 1);
                for (index, (record, &(_, canceled, failed, expected))) in
                    records.iter().zip(&cases).enumerate()
                {
                    let uuid = record.uuid.to_string();
                    let epoch = expected
                        .filter(|_| anchored)
                        .map(|ns| 1_700_000_000_000_000_000 + ns);
                    let int_cell = |name| {
                        let column = batch
                            .column_by_name(name)
                            .unwrap()
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap();
                        column.is_valid(index).then(|| column.value(index))
                    };
                    let string_cell = |name| {
                        let column = batch
                            .column_by_name(name)
                            .unwrap()
                            .as_any()
                            .downcast_ref::<StringArray>()
                            .unwrap();
                        column
                            .is_valid(index)
                            .then(|| column.value(index).to_owned())
                    };
                    let was_cancelled = batch
                        .column_by_name("was_cancelled")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<BooleanArray>()
                        .unwrap()
                        .value(index);
                    for row in [&jsonl[index], &raw[index]] {
                        assert_eq!(row["metadata"]["x_request_id"], uuid);
                        assert_eq!(row["metadata"]["was_cancelled"], expected.is_some());
                        assert_eq!(
                            row["metadata"]["cancellation_time_monotonic_ns"].as_i64(),
                            expected
                        );
                        assert_eq!(row.get("error").is_some(), canceled || failed);
                    }
                    assert_eq!(
                        jsonl[index]["metadata"]["cancellation_time_ns"].as_i64(),
                        epoch
                    );
                    // The raw metadata restores the reference epoch keys: it
                    // must agree with the per-record JSONL exactly.
                    assert_eq!(
                        raw[index]["metadata"]["cancellation_time_ns"].as_i64(),
                        epoch,
                        "raw and per-record metadata share the epoch cancellation instant"
                    );
                    assert_eq!(string_cell("x_request_id").as_deref(), Some(uuid.as_str()));
                    assert_eq!(was_cancelled, expected.is_some());
                    assert_eq!(int_cell("cancellation_time_monotonic_ns"), expected);
                    assert_eq!(int_cell("cancellation_time_ns"), epoch);
                    assert_eq!(csv[index + 1][csv_index("x_request_id")], uuid);
                    assert_eq!(
                        csv[index + 1][csv_index("was_cancelled")],
                        expected.is_some().to_string()
                    );
                    assert_eq!(
                        csv[index + 1][csv_index("cancellation_time_monotonic_ns")],
                        csv_opt_i64(expected)
                    );
                    assert_eq!(
                        string_cell("error_type").as_deref(),
                        jsonl[index]["error"]["type"].as_str()
                    );
                    assert_eq!(
                        csv[index + 1][csv_index("error_type")],
                        jsonl[index]["error"]["type"].as_str().unwrap_or("")
                    );
                    if failed {
                        assert_eq!(jsonl[index]["error"]["code"], 503);
                        assert_eq!(raw[index]["error"]["code"], 503);
                        assert_eq!(int_cell("error_code"), Some(503));
                    }
                    let mut control = record.clone();
                    control.ingest.cancellation_observed_ns = None;
                    let control_row = record_json_value(&control, &config, false, &wall).unwrap();
                    assert_eq!(
                        serde_json::to_vec(&jsonl[index]["metrics"]).unwrap(),
                        serde_json::to_vec(&control_row["metrics"]).unwrap()
                    );
                    println!(
                        "PERSISTED_CANCELLATION_READBACK {}",
                        json!({"anchored":anchored,"streaming":streaming,"uuid":uuid,"jsonl":jsonl[index],"raw":raw[index],"csv":csv[index+1],"parquet_monotonic":int_cell("cancellation_time_monotonic_ns"),"parquet_epoch":int_cell("cancellation_time_ns"),"parquet_error_type":string_cell("error_type")})
                    );
                }
            }
        }
    }

    #[test]
    fn suite_abort_observation_is_suppressed_in_persisted_record_and_raw_rows() {
        let mut ingest = RecordIngest::minimal(10, 100, Phase::Profiling);
        ingest.canceled = true;
        ingest.unabsorbed_abort = true;
        ingest.cancellation_observed_ns = Some(40);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(8),
            x_correlation_id: "suite-abort".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let directory = tempfile::tempdir().unwrap();
        for raw in [false, true] {
            let path = directory
                .path()
                .join(if raw { "raw.jsonl" } else { "records.jsonl" });
            let mut writer = BufWriter::new(File::create(&path).unwrap());
            if raw {
                write_suite_raw_record_jsonl_row(
                    &mut writer,
                    &captured,
                    &test_outputs_wall_clock(),
                )
                .unwrap();
            } else {
                write_suite_record_jsonl_row(
                    &mut writer,
                    &captured,
                    &MetricsConfig::default(),
                    false,
                    &test_outputs_wall_clock(),
                )
                .unwrap();
            }
            writer.flush().unwrap();
            let row: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            assert_eq!(row["metadata"]["x_request_id"], captured.uuid.to_string());
            assert_eq!(row["metadata"]["was_cancelled"], false);
            assert!(
                row["metadata"]
                    .get("cancellation_time_monotonic_ns")
                    .is_none()
            );
            assert!(row["metadata"].get("cancellation_time_ns").is_none());
            assert_eq!(row["error"]["type"], "NativeRequestError");
            println!(
                "PERSISTED_SUITE_ABORT_READBACK {}",
                json!({"raw":raw,"row":row})
            );
        }
    }

    #[test]
    fn raw_jsonl_omits_missing_error_codes_and_preserves_present_codes() {
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(21),
            x_correlation_id: "error-code".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: RecordIngest::minimal(2, 12, Phase::Profiling),
        };
        captured.ingest.errored = true;
        for error in [
            None,
            Some(aiperf_core::model::exchange::measure::ErrorDetails::decode(
                "invalid body",
            )),
            Some(aiperf_core::model::exchange::measure::ErrorDetails::http(
                503,
                "unavailable",
            )),
        ] {
            let expected_code = error.as_ref().and_then(|error| error.code);
            captured.ingest.error_details = error;
            let mut bytes = Vec::new();
            write_raw_record_jsonl_row(
                &mut bytes,
                &captured,
                ProfileArtifactContract::Native,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
            let row: Value = serde_json::from_slice(&bytes).unwrap();
            match expected_code {
                Some(code) => assert_eq!(row["error"]["code"], code),
                None => assert!(row["error"].get("code").is_none(), "{row}"),
            }
        }
        captured.ingest.error_details = None;
        captured.ingest.canceled = true;
        let row = native_error_value(&captured.ingest, false).unwrap();
        assert_eq!(row["code"], 499);
    }

    #[test]
    fn oracle_sse_export_repr_red_first() {
        let corpus: Value = serde_json::from_str(include_str!(
            "../../../../contracts/errors/from_exception.json"
        ))
        .unwrap();
        for case in corpus["cases"].as_array().unwrap().iter().filter(|case| {
            matches!(
                case["name"].as_str(),
                Some("sse_plain" | "sse_quote" | "sse_cap")
            )
        }) {
            let error = aiperf_core::model::exchange::measure::ErrorDetails::sse_with_code(
                case["input"]["code"].as_u64().unwrap() as u16,
                case["input"]["message"].as_str().unwrap(),
            );
            assert_eq!(error_value(&error), case["oracle"], "{}", case["name"]);
        }
    }

    #[test]
    fn exception_exports_keep_stricter_credential_safety_without_capping_direct_bodies() {
        use aiperf_core::model::exchange::measure::ErrorDetails;
        let corpus: Value = serde_json::from_str(include_str!(
            "../../../../contracts/errors/from_exception.json"
        ))
        .unwrap();
        for case in corpus["cases"].as_array().unwrap().iter().filter(|case| {
            matches!(
                case["name"].as_str(),
                Some("sse_credentials" | "sse_headers" | "sse_redact_before_cap")
            )
        }) {
            let error =
                ErrorDetails::sse_with_code(429, case["input"]["message"].as_str().unwrap());
            let exported = error_value(&error);
            let text = exported["message"].as_str().unwrap();
            assert!(text.starts_with("SSEResponseError("));
            for secret in ["fixture-secret", "alice", "pass@", "opaque"] {
                assert!(
                    !text.contains(secret),
                    "{} leaked {secret}: {text}",
                    case["name"]
                );
            }
            assert!(text.chars().count() < 4096, "redaction must precede cap");
            assert!(text.contains("<redacted>"));
        }
        let direct = ErrorDetails::http(500, "é".repeat(4200));
        assert_eq!(
            error_value(&direct)["message"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            4200
        );
        assert!(error_value(&direct).get("cause_chain").is_none());
    }

    /// Every declared id resolves in the metric catalog.
    ///
    /// `OUTPUT_METRICS` is a hand-written allowlist of catalog spellings that
    /// selects which per-record metrics reach an output row. A typo or a
    /// renamed metric does not fail -- the `get` lookup in
    /// `output_row_with_values` simply never matches, and the metric silently
    /// vanishes from every row. The duplicate check below is a test-time
    /// assertion about this source constant, not runtime duplicate-key rejection.
    #[test]
    fn declared_output_metrics_resolve_in_the_catalog() {
        for id in OUTPUT_METRICS {
            assert!(
                aiperf_core::model::report::metric_tag::MetricTagId::resolve(id).is_some(),
                "OUTPUT_METRICS entry {id:?} is not a catalog metric id"
            );
        }
        let mut seen = std::collections::HashSet::new();
        for id in OUTPUT_METRICS {
            assert!(seen.insert(*id), "OUTPUT_METRICS lists {id:?} twice");
        }
    }

    /// The fallback constant is the zero-partition label, not an independent
    /// string that happens to match today.
    #[test]
    fn unattributed_id_is_the_zero_partition_label() {
        let partition = aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(0, 1)
            .expect("worker group 0 of 1 is a valid partition");
        assert_eq!(
            &*worker_label(partition),
            aiperf_core::model::metrics::UNATTRIBUTED_WORKER_ID
        );
    }

    #[test]
    fn captured_output_response_text_is_python_get_text_join_with_separate_reasoning() {
        // Oracle `ReasoningResponseData.get_text`: reasoning then content, no
        // separator; `outputs.json` `response_text` is that join.
        let split = CapturedModelOutput::from_parts("whyanswer", Some("why"));
        assert_eq!(split.response_text.as_deref(), Some("whyanswer"));
        assert_eq!(split.reasoning_text.as_deref(), Some("why"));

        let reasoning_only = CapturedModelOutput::from_parts("why", Some("why"));
        assert_eq!(reasoning_only.response_text.as_deref(), Some("why"));
        assert_eq!(reasoning_only.reasoning_text.as_deref(), Some("why"));

        let flattened = CapturedModelOutput::from_parts("answer", None);
        assert_eq!(flattened.response_text.as_deref(), Some("answer"));
        assert_eq!(flattened.reasoning_text, None);
    }

    #[test]
    fn mixed_profile_client_record_keeps_reference_diagnostic_order() {
        let mut ingest = RecordIngest::minimal(0, 100_000_000, Phase::Profiling);
        ingest.first_token_ns = Some(50_000_000);
        ingest.tokens = TokenCounts {
            input: Some(5),
            client_input: Some(5),
            output: Some(1),
            requested_output: Some(4),
            ..TokenCounts::default()
        };
        ingest.usage.prompt_tokens = Some(6);
        ingest.usage.completion_tokens = Some(4);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "client-profile".into(),
            output: CapturedModelOutput::from_parts("answer", None),
            raw: None,
            ingest,
        };
        let config = MetricsConfig {
            use_server_token_count: true,
            ..MetricsConfig::default()
        };
        let actual = record_json_metrics(&captured, &config, false, None).0;
        assert!(
            actual
                .iter()
                .any(|(tag, _)| tag == "usage_prompt_tokens_diff_pct")
        );
        let mut expected: Vec<_> = actual.iter().map(|(tag, _)| (tag.clone(), ())).collect();
        MetricExportOrder::record(
            aiperf_core::model::metrics::export_order::reference_metric_filters(
                &MetricsConfig::default(),
            ),
            false,
        )
        .sort(&mut expected);
        assert_eq!(
            actual.iter().map(|(tag, _)| tag).collect::<Vec<_>>(),
            expected.iter().map(|(tag, _)| tag).collect::<Vec<_>>()
        );
    }

    /// Loop-scenario slice keys sit at the reference declaration position
    /// (after the cancellation pair, before `context_overflow_skip`), appear
    /// only when set — including on error records — and are absent from every
    /// ordinary row, in both the records row and the raw row.
    #[test]
    fn slice_fields_export_only_when_set_including_error_records() {
        let config = MetricsConfig::default();
        let wall_clock = OutputsWallClock::Virtual;
        let row = |ingest: RecordIngest| CapturedRecord {
            uuid: Uuid::from_u128(9),
            x_correlation_id: "session-9".into(),
            output: CapturedModelOutput::from_parts("answer", None),
            raw: None,
            ingest,
        };
        let succeeded = || {
            let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
            ingest.set_token_arrivals(&[5_000_000, 11_000_000]);
            ingest.tokens.output = Some(2);
            ingest
        };
        let keys = |value: &Value| -> Vec<String> {
            value["metadata"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect()
        };

        // Ordinary row: neither key.
        let plain = record_json_value(&row(succeeded()), &config, false, &wall_clock).unwrap();
        let plain_keys = keys(&plain);
        assert!(!plain_keys.iter().any(|key| key == "outside_slice"));
        assert!(!plain_keys.iter().any(|key| key == "slice_lane"));

        // Measured slice request: `slice_lane` only, right before
        // `context_overflow_skip`.
        let mut slice = succeeded();
        slice.slice_lane = Some(2);
        let value = record_json_value(&row(slice), &config, false, &wall_clock).unwrap();
        assert_eq!(value["metadata"]["slice_lane"], 2);
        assert!(value["metadata"].get("outside_slice").is_none());
        let slice_keys = keys(&value);
        let lane_at = slice_keys
            .iter()
            .position(|key| key == "slice_lane")
            .unwrap();
        assert_eq!(slice_keys[lane_at + 1], "context_overflow_skip");
        assert_eq!(slice_keys[lane_at - 1], "was_cancelled");

        // Successful load request: kept out of every aggregate, but its own
        // per-record metrics still reach the records export, flagged.
        let mut delivered_load = succeeded();
        delivered_load.outside_slice = true;
        let delivered_load = row(delivered_load);
        let value = record_json_value(&delivered_load, &config, false, &wall_clock).unwrap();
        assert_eq!(value["metadata"]["outside_slice"], true);
        assert!(value["metadata"].get("slice_lane").is_none());
        assert_eq!(
            value["metrics"]["request_latency"]["value"], 10.0,
            "{value:#}"
        );
        let mut out = Vec::new();
        assert!(
            write_record_jsonl_row(&mut out, &delivered_load, &config, false, &wall_clock).unwrap()
        );

        // Errored load request: still exported, flagged, with its error.
        let mut load = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        load.errored = true;
        load.error_details = Some(aiperf_core::model::exchange::measure::ErrorDetails::http(
            503,
            "service unavailable",
        ));
        load.outside_slice = true;
        let captured = row(load);
        let value = record_json_value(&captured, &config, false, &wall_clock).unwrap();
        assert_eq!(value["metadata"]["outside_slice"], true);
        assert!(value["metadata"].get("slice_lane").is_none());
        assert_eq!(value["error"]["code"], 503);

        let mut out = Vec::new();
        write_raw_record_jsonl_row(
            &mut out,
            &captured,
            ProfileArtifactContract::Native,
            &wall_clock,
        )
        .unwrap();
        let raw: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(raw["metadata"]["outside_slice"], true);
        assert!(raw["metadata"].get("slice_lane").is_none());
    }

    #[test]
    fn raw_row_exports_cache_bust_fields_verbatim_and_omits_them_when_absent() {
        // Serialization-only coverage: the fields must not depend on a raw
        // exchange. Capture tests exercise the production failure paths.
        let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ingest.errored = true;
        ingest.cache_bust_marker = Some("[rid:012345abcdef]\n\n".to_string());
        ingest.cache_bust_target = Some("first_turn_prefix".to_string());
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "client-profile".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let mut out = Vec::new();
        write_raw_record_jsonl_row(
            &mut out,
            &captured,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        // Exact marker text with whitespace edges through JSON escaping, and
        // the oracle's snake_case target value.
        assert!(
            text.contains(r#""cache_bust_marker":"[rid:012345abcdef]\n\n""#),
            "{text}"
        );
        assert!(
            text.contains(r#""cache_bust_target":"first_turn_prefix""#),
            "{text}"
        );
        let row: Value = serde_json::from_str(&text).unwrap();
        assert!(row.get("payload").is_none(), "{row}");
        let keys: Vec<&str> = row
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys[keys.len() - 2..],
            ["cache_bust_marker", "cache_bust_target"],
            "a payloadless cache-bust row must end with marker then target"
        );

        // Disabled cache-bust: keys absent, never explicit null.
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(8),
            x_correlation_id: "client-profile".into(),
            output: CapturedModelOutput::from_parts("answer", None),
            raw: None,
            ingest: RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling),
        };
        let mut out = Vec::new();
        write_raw_record_jsonl_row(
            &mut out,
            &captured,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("cache_bust_marker"), "{text}");
        assert!(!text.contains("cache_bust_target"), "{text}");
        let row: Value = serde_json::from_str(&text).unwrap();
        assert!(row.get("payload").is_none(), "{row}");
        let keys: Vec<&str> = row
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys.last().copied(),
            Some("responses"),
            "omitting payload and both cache fields must not change the remaining key order"
        );
    }

    #[test]
    fn original_source_coordinates_survive_raw_metric_and_csv_exports() {
        let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ingest.first_token_ns = Some(6_000_000);
        ingest.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
        ingest.tokens = TokenCounts {
            input: Some(8),
            output: Some(3),
            requested_output: Some(3),
            ..TokenCounts::default()
        };
        ingest.turn_index = 1;
        ingest.source_kind = Some("weka_subagent".into());
        ingest.replay_source = Some(aiperf_core::model::exchange::replay_source::ReplaySource {
            trace_id: "original-trace".into(),
            outer_index: 2,
            inner_index: Some(9),
            kind: "weka_subagent".into(),
        });
        ingest.phase_index = Some(0);
        ingest.profiling_index = Some(0);
        ingest.phase_name = Some("measured".into());
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "recycled-session".into(),
            output: CapturedModelOutput::from_parts("hello", None),
            raw: None,
            ingest,
        };
        let config = MetricsConfig::default();
        let metric =
            record_json_value(&captured, &config, false, &OutputsWallClock::Virtual).unwrap();
        let mut raw = Vec::new();
        write_raw_record_jsonl_row(
            &mut raw,
            &captured,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let raw: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(metric["metrics"]["request_latency"]["value"], 10.0);
        for row in [&metric, &raw] {
            assert_eq!(row["metadata"]["turn_index"], 1);
            assert_eq!(row["metadata"]["source_trace_id"], "original-trace");
            assert_eq!(row["metadata"]["source_outer_idx"], 2);
            assert_eq!(row["metadata"]["source_inner_idx"], 9);
            assert_eq!(row["metadata"]["source_kind"], "weka_subagent");
            assert_eq!(row["metadata"]["phase_index"], 0);
        }
        let header = record_csv_header(&config, false);
        let columns = aiperf_core::model::metrics::record_metric_columns(
            aiperf_core::model::metrics::RecordMetricPolicy::of(&config),
        );
        let row = record_csv_row(&captured, &config, false, &columns).unwrap();
        let cells: BTreeMap<_, _> = header.split(',').zip(row.split(',')).collect();
        assert_eq!(cells["source_trace_id"], "original-trace");
        assert_eq!(cells["source_outer_idx"], "2");
        assert_eq!(cells["source_inner_idx"], "9");
        assert_eq!(cells["phase_index"], "0");
        assert_eq!(cells["turn_index"], "1");
        let mut captured = captured;
        for (authored, profiling) in [
            (None, None),
            (Some(0), None),
            (Some(1), Some(0)),
            (Some(2), Some(1)),
        ] {
            captured.ingest.phase_index = authored;
            captured.ingest.profiling_index = profiling;
            captured.ingest.phase_name = authored.map(|_| "authored-name".into());
            let metric =
                record_json_value(&captured, &config, false, &OutputsWallClock::Virtual).unwrap();
            let mut raw = Vec::new();
            write_raw_record_jsonl_row(
                &mut raw,
                &captured,
                ProfileArtifactContract::Native,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
            let raw: Value = serde_json::from_slice(&raw).unwrap();
            for row in [&metric, &raw] {
                assert_eq!(
                    row["metadata"]["phase_index"].as_u64(),
                    authored.map(|index| index as u64)
                );
                assert_eq!(
                    row["metadata"]["profiling_index"].as_u64(),
                    profiling.map(|index| index as u64)
                );
                assert_eq!(
                    row["metadata"]["phase_name"].as_str(),
                    authored.map(|_| "authored-name")
                );
            }
            let csv = record_csv_row(&captured, &config, false, &columns).unwrap();
            let cells: BTreeMap<_, _> = header.split(',').zip(csv.split(',')).collect();
            assert_eq!(
                cells["phase_index"],
                authored.map(|index| index.to_string()).unwrap_or_default()
            );
            assert_eq!(
                cells["profiling_index"],
                profiling.map(|index| index.to_string()).unwrap_or_default()
            );
            assert_eq!(
                cells["phase_name"],
                authored.map(|_| "authored-name").unwrap_or_default()
            );
        }
    }

    #[test]
    fn jsonl_uses_native_record_metrics_and_compatible_metadata_shape() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export.jsonl");
        let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ingest.first_token_ns = Some(6_000_000);
        ingest.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
        ingest.tokens = TokenCounts {
            input: Some(8),
            output: Some(3),
            requested_output: Some(3),
            ..TokenCounts::default()
        };
        ingest.transport.actual_route = Some(TransportRoute::HttpSse);
        ingest.transport.fallback_reason = Some(TransportFallbackReason::UnsupportedUpgrade);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "session-7".into(),
            output: CapturedModelOutput::from_parts("hello", None),
            raw: None,
            ingest,
        };

        write_records_jsonl(
            &path,
            &[captured],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        let row: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(row["metadata"]["benchmark_phase"], "profiling");
        assert_eq!(row["metadata"]["x_correlation_id"], "session-7");
        assert_eq!(row["metadata"]["actual_transport_route"], "http_sse");
        assert_eq!(
            row["metadata"]["transport_fallback_reason"],
            "unsupported_upgrade"
        );
        assert_eq!(row["metrics"]["request_latency"]["value"], 10.0);
        assert_eq!(row["metrics"]["time_to_first_token"]["value"], 5.0);
        assert_eq!(row["metrics"]["inter_token_latency"]["value"], 2.5);
        assert!(row.get("trace_data").is_none());
        assert!(row["error"].is_null());
    }

    /// The per-record `inter_chunk_latency` keeps the observed gap
    /// list in display units (the oracle's `MetricRecordDict.to_display_dict`),
    /// while every other metric stays scalar.
    #[test]
    fn jsonl_inter_chunk_latency_is_the_gap_list_in_display_units() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export.jsonl");
        let mut ingest = RecordIngest::minimal(1_000_000_000, 1_200_000_000, Phase::Profiling);
        ingest.first_token_ns = Some(1_010_000_000);
        ingest.set_token_arrivals(&[1_010_000_000, 1_040_000_000, 1_080_000_000]);
        ingest.tokens = TokenCounts {
            input: Some(8),
            output: Some(3),
            requested_output: Some(3),
            ..TokenCounts::default()
        };
        ingest.transport.actual_route = Some(TransportRoute::HttpSse);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(21),
            x_correlation_id: "session-21".into(),
            output: CapturedModelOutput::from_parts("hello", None),
            raw: None,
            ingest,
        };

        write_records_jsonl(
            &path,
            &[captured],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        let row: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        // Three arrivals yield the two gaps 30 ms and 40 ms, in ms display units.
        assert_eq!(
            row["metrics"]["inter_chunk_latency"],
            serde_json::json!({"value": [30.0, 40.0], "unit": "ms"}),
            "per-record ICL keeps the gap list, not the mean"
        );
        assert_eq!(row["metrics"]["request_latency"]["value"], 200.0);
        // Per-record ITL is the content-bounded latency minus TTFT over the
        // decode-token divisor: (200 ms - 10 ms) / 2 = 95 ms — the scalar mean,
        // distinct from the gap list above.
        assert_eq!(row["metrics"]["inter_token_latency"]["value"], 95.0);
    }

    /// A single content frame has no gaps: the metric is omitted from the
    /// per-record row entirely, matching the oracle's `NoMetricValue` absence.
    #[test]
    fn jsonl_inter_chunk_latency_is_absent_without_gaps() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export.jsonl");
        let mut ingest = RecordIngest::minimal(1_000_000_000, 1_200_000_000, Phase::Profiling);
        ingest.first_token_ns = Some(1_010_000_000);
        ingest.set_token_arrivals(&[1_010_000_000]);
        ingest.tokens = TokenCounts {
            input: Some(8),
            output: Some(1),
            requested_output: Some(1),
            ..TokenCounts::default()
        };
        ingest.transport.actual_route = Some(TransportRoute::HttpSse);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(22),
            x_correlation_id: "session-22".into(),
            output: CapturedModelOutput::from_parts("hello", None),
            raw: None,
            ingest,
        };

        write_records_jsonl(
            &path,
            &[captured],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        let row: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert!(
            row["metrics"].get("inter_chunk_latency").is_none(),
            "a single content frame produces no gap metric: {}",
            row["metrics"]
        );
    }

    /// A canceled record keeps its observed gaps internally, but the per-record
    /// export must pass the same validity gate the summary metric uses — the
    /// oracle omits ICL on canceled streams even when content frames arrived.
    /// The gap-list projection must not bypass `summary.result(...)`.
    #[test]
    fn jsonl_inter_chunk_latency_is_absent_on_a_canceled_record() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export.jsonl");
        let mut ingest = RecordIngest::minimal(1_000_000_000, 1_200_000_000, Phase::Profiling);
        ingest.first_token_ns = Some(1_010_000_000);
        ingest.set_token_arrivals(&[1_010_000_000, 1_040_000_000, 1_080_000_000]);
        ingest.tokens = TokenCounts {
            input: Some(8),
            output: Some(2),
            requested_output: Some(4),
            ..TokenCounts::default()
        };
        ingest.canceled = true;
        ingest.transport.actual_route = Some(TransportRoute::HttpSse);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(23),
            x_correlation_id: "session-23".into(),
            output: CapturedModelOutput::from_parts("hel", None),
            raw: None,
            ingest,
        };

        write_records_jsonl(
            &path,
            &[captured],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        let row: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert!(
            row["metrics"].get("inter_chunk_latency").is_none(),
            "a canceled record exports no ICL even with observed gaps: {}",
            row["metrics"]
        );
    }

    #[test]
    fn profile_metadata_dates_real_clocks_without_trace_and_preserves_monotonic_time() {
        let epoch = 1_700_000_000_000_000_000;
        let anchor = UtcMonotonicAnchor::new(epoch, 10, 0).unwrap();
        let wall_clock = OutputsWallClock::at_run_origin(&anchor, 3_000_000_010).unwrap();
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "dated".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling),
        };
        captured.ingest.admit_ns = Some(500_000);
        captured.ingest.first_token_ns = Some(6_000_000);
        let config = MetricsConfig::default();
        let row = record_json_value(&captured, &config, false, &wall_clock).unwrap();
        let metadata = &row["metadata"];
        assert_eq!(metadata["credit_issued_ns"], epoch + 3_000_500_000);
        assert_eq!(metadata["request_start_ns"], epoch + 3_001_000_000);
        assert_eq!(metadata["request_end_ns"], epoch + 3_011_000_000);
        assert_eq!(metadata["request_start_monotonic_ns"], 1_000_000);
        assert_eq!(metadata["first_token_monotonic_ns"], 6_000_000);
        assert!(
            metadata.get("request_ack_ns").is_none(),
            "first token is not acknowledgement"
        );
        assert!(metadata.get("cancellation_time_ns").is_none());
        assert!(row.get("trace_data").is_none());

        captured.ingest.canceled = true;
        let row = record_json_value(&captured, &config, false, &wall_clock).unwrap();
        assert_eq!(
            row["metadata"]["cancellation_time_ns"],
            epoch + 3_011_000_000
        );
        for clock in [
            OutputsWallClock::Virtual,
            OutputsWallClock::Anchored(UtcMonotonicAnchor::new(0, 20_000_000, 0).unwrap()),
        ] {
            let row = record_json_value(&captured, &config, false, &clock).unwrap();
            for name in ["credit_issued_ns", "request_start_ns", "request_end_ns"] {
                assert!(row["metadata"][name].is_null());
            }
            assert!(row["metadata"].get("cancellation_time_ns").is_none());
            assert_eq!(row["metadata"]["request_end_monotonic_ns"], 11_000_000);
            {
                let parquet = per_record_parquet_row(&captured, &config, false, &clock);
                assert_eq!(parquet.credit_issued_wall_ns, None);
                assert_eq!(parquet.request_start_wall_ns, None);
                assert_eq!(parquet.request_end_wall_ns, None);
                assert_eq!(parquet.cancellation_time_wall_ns, None);
            }
        }
    }

    /// The pinned reference's per-record computation order for a streaming
    /// `chat` run (`MetricRecordProcessor` under `PYTHONHASHSEED=0`, captured
    /// at `62510dc2b2d86a2d7a07be1a4eacdefb03369f89`): valid records, then error
    /// records. A live pinned-oracle run under `PYTHONHASHSEED=0` (harness
    /// scenarios s01 streaming and s07 non-streaming) emitted its
    /// `profile_export.jsonl` metric keys as exactly this order restricted to
    /// the keys it produced.
    const REFERENCE_CHAT_STREAMING_VALID_ORDER: &[&str] = &[
        "spec_decode_draft_acceptance_rate",
        "input_sequence_length",
        "time_to_first_token",
        "http_req_dns_lookup",
        "http_req_connecting",
        "http_req_blocked",
        "request_latency",
        "request_count",
        "usage_prompt_cache_read_tokens",
        "num_images",
        "audio_duration",
        "http_req_data_sent",
        "output_sequence_length",
        "requested_osl",
        "output_token_count",
        "usage_prompt_audio_tokens",
        "usage_tool_use_prompt_tokens",
        "usage_reasoning_tokens",
        "reasoning_token_count",
        "spec_decode_steps",
        "usage_prompt_tokens",
        "http_req_duration",
        "spec_decode_acceptance_length",
        "spec_decode_accepted_draft_tokens",
        "http_req_waiting",
        "usage_total_tokens",
        "usage_rejected_prediction_tokens",
        "http_req_connection_reused",
        "time_to_first_output_token",
        "usage_prompt_audio_seconds",
        "usage_completion_tokens",
        "usage_prompt_cache_write_tokens",
        "http_req_receiving",
        "http_req_sending",
        "http_req_chunks_received",
        "credit_drop_latency",
        "http_req_chunks_sent",
        "usage_accepted_prediction_tokens",
        "http_req_data_received",
        "usage_prompt_cache_miss_tokens",
        "usage_completion_audio_tokens",
        "spec_decode_accepted_per_verified",
        "time_to_second_token",
        "min_request_timestamp",
        "inter_chunk_latency",
        "spec_decode_draft_tokens",
        "prefill_throughput_per_user",
        "http_req_connection_overhead",
        "max_response_timestamp",
        "decode_duration",
        "image_throughput",
        "image_latency",
        "rtfx",
        "inter_token_latency",
        "e2e_output_token_throughput",
        "osl_mismatch_diff_pct",
        "usage_reasoning_tokens_diff_pct",
        "usage_prompt_tokens_diff_pct",
        "usage_completion_tokens_diff_pct",
        "http_req_total",
        "output_token_throughput_per_user",
        "osl_mismatch_count",
        "usage_discrepancy_count",
    ];
    const REFERENCE_CHAT_STREAMING_ERROR_ORDER: &[&str] =
        &["error_request_count", "error_isl", "context_overflow_count"];

    /// Reference metrics the oracle tip (`a56e9873`) registers but the
    /// pin-captured order tables above do not name: the full-response family
    /// was added to the reference registry between the pin (`62510dc2b`) and
    /// the tip (`a56e9873`) by `80662af4f`, so it is a reference metric with no
    /// captured position. It therefore trails every pinned metric and precedes
    /// every native-only one, and it must never be classified native-only.
    const POST_PIN_REFERENCE_METRICS: &[&str] = &[
        "full_decode_duration",
        "full_response_inter_token_latency",
        "full_response_output_token_throughput_per_user",
    ];

    fn chat_streaming_config() -> MetricsConfig {
        use aiperf_core::model::metrics::capabilities::Capabilities;
        MetricsConfig {
            run_capabilities: Capabilities::STREAMING
                | Capabilities::OUTPUT_TOKENS
                | Capabilities::REASONING
                | Capabilities::TOKENIZES_INPUT
                | Capabilities::AUDIO_INPUT
                | Capabilities::IMAGE_INPUT,
            ..MetricsConfig::default()
        }
    }

    /// A record row's metric keys split into the three classes the export order
    /// distinguishes, in the order the row emits them.
    struct RecordOrderBuckets<'a> {
        /// Reference metrics the pin-captured order names, in that order.
        pinned: Vec<&'a str>,
        /// Reference metrics the oracle tip registers but the pin's tables do
        /// not name ([`POST_PIN_REFERENCE_METRICS`]).
        post_pin: Vec<&'a str>,
        /// Metrics only the native implementation emits.
        native_only: Vec<&'a str>,
    }

    /// Splits `keys` into the three buckets: the pinned reference order as a
    /// prefix (restricted to the keys both emit), then the run of recognized
    /// post-pin reference metrics, then everything else.
    fn classify_record_order<'a>(keys: &[&'a str], reference: &[&str]) -> RecordOrderBuckets<'a> {
        let pinned: Vec<&'a str> = keys
            .iter()
            .copied()
            .take_while(|key| reference.contains(key))
            .collect();
        let expected: Vec<&str> = reference
            .iter()
            .copied()
            .filter(|tag| pinned.contains(tag))
            .collect();
        assert_eq!(pinned, expected, "{keys:?}");
        let rest = &keys[pinned.len()..];
        let post_pin_len = rest
            .iter()
            .take_while(|key| POST_PIN_REFERENCE_METRICS.contains(key))
            .count();
        let (post_pin, native_only) = rest.split_at(post_pin_len);
        RecordOrderBuckets {
            pinned,
            post_pin: post_pin.to_vec(),
            native_only: native_only.to_vec(),
        }
    }

    /// Asserts the row's metric keys are the pinned reference order, then the
    /// recognized post-pin reference metrics, then only native-only metrics;
    /// returns the three buckets.
    fn assert_reference_order<'a>(row: &'a Value, reference: &[&str]) -> RecordOrderBuckets<'a> {
        let keys: Vec<&'a str> = row["metrics"]
            .as_object()
            .expect("metrics object")
            .keys()
            .map(String::as_str)
            .collect();
        let buckets = classify_record_order(&keys, reference);
        for key in &buckets.native_only {
            assert!(
                aiperf_core::model::metrics::export_order::is_native_only_metric(key),
                "{key} is neither in the pinned reference order nor a recognized \
                 post-pin reference metric nor native-only: {keys:?}"
            );
        }
        buckets
    }

    #[test]
    fn jsonl_metric_keys_follow_the_reference_computation_order() {
        let mut ingest = RecordIngest::minimal(1_000_000, 21_000_000, Phase::Profiling);
        ingest.admit_ns = Some(500_000);
        ingest.first_token_ns = Some(5_000_000);
        ingest.second_token_ns = Some(6_000_000);
        ingest.first_output_token_ns = Some(5_000_000);
        ingest.last_content_ns = Some(20_000_000);
        ingest.set_token_arrivals(&[5_000_000, 6_000_000, 20_000_000]);
        ingest.tokens = TokenCounts {
            input: Some(64),
            client_input: Some(64),
            output: Some(3),
            requested_output: Some(3),
            ..TokenCounts::default()
        };
        ingest.http.stream_setup_ns = Some(1_000_000);
        ingest.http.last_response_ns = Some(19_500_000);
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(11),
            x_correlation_id: "ordered".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let config = chat_streaming_config();
        let row = record_json_value(&captured, &config, false, &OutputsWallClock::Virtual).unwrap();
        // Three buckets, in emission order: the pin's named metrics, the
        // post-pin reference family, then native-only metrics.
        let buckets = assert_reference_order(&row, REFERENCE_CHAT_STREAMING_VALID_ORDER);
        assert!(buckets.pinned.len() >= 8, "{:?}", buckets.pinned);
        assert_eq!(buckets.post_pin, POST_PIN_REFERENCE_METRICS);
        assert!(
            buckets.native_only.is_empty(),
            "a chat streaming record emits no native-only metric: {:?}",
            buckets.native_only
        );

        // The classifier is a closed set: a key that is neither pinned nor
        // post-pin nor native-only is reported, not absorbed into a bucket.
        let synthetic = ["request_latency", "full_decode_duration", "not_a_metric"];
        let classified = classify_record_order(&synthetic, REFERENCE_CHAT_STREAMING_VALID_ORDER);
        assert_eq!(classified.pinned, ["request_latency"]);
        assert_eq!(classified.post_pin, ["full_decode_duration"]);
        assert_eq!(classified.native_only, ["not_a_metric"]);
        assert!(!aiperf_core::model::metrics::export_order::is_native_only_metric("not_a_metric"));

        captured.ingest.errored = true;
        captured.ingest.error_details = Some(
            aiperf_core::model::exchange::measure::ErrorDetails::http(500, "internal error"),
        );
        let row = record_json_value(&captured, &config, false, &OutputsWallClock::Virtual).unwrap();
        let buckets = assert_reference_order(&row, REFERENCE_CHAT_STREAMING_ERROR_ORDER);
        assert!(!buckets.pinned.is_empty(), "{:?}", buckets.pinned);
        // The error row carries the same post-pin family (the full-response
        // block is not error-gated), and nothing else trails the pinned prefix.
        let present: Vec<&str> = POST_PIN_REFERENCE_METRICS
            .iter()
            .copied()
            .filter(|tag| row["metrics"].get(*tag).is_some())
            .collect();
        assert_eq!(buckets.post_pin, present);
        assert!(
            buckets.native_only.is_empty(),
            "an error record emits no native-only metric: {:?}",
            buckets.native_only
        );
    }

    /// A streamed record whose content, usage-only chunk, `[DONE]`, and
    /// connection close arrive at distinct instants: `request_end_ns` follows
    /// the last raw response (`[DONE]`), latency stays content-based, and
    /// `request_ack_ns` (2xx headers) survives a later stream failure.
    #[test]
    fn profile_metadata_ack_and_end_follow_the_raw_response_stream() {
        let epoch = 1_700_000_000_000_000_000;
        let anchor = UtcMonotonicAnchor::new(epoch, 0, 0).unwrap();
        let wall_clock = OutputsWallClock::at_run_origin(&anchor, 0).unwrap();
        // start 1 ms; 2xx headers 3 ms; last content 8 ms; usage chunk 10 ms;
        // `[DONE]` 12 ms; connection close 20 ms.
        let mut ingest = RecordIngest::minimal(1_000_000, 20_000_000, Phase::Profiling);
        ingest.first_token_ns = Some(5_000_000);
        ingest.last_content_ns = Some(8_000_000);
        ingest.http.stream_setup_ns = Some(2_000_000);
        ingest.http.last_response_ns = Some(11_000_000);
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(9),
            x_correlation_id: "raw-stream".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let config = MetricsConfig::default();

        let row = record_json_value(&captured, &config, false, &wall_clock).unwrap();
        assert_eq!(row["metadata"]["request_ack_ns"], epoch + 3_000_000);
        assert_eq!(row["metadata"]["request_end_ns"], epoch + 12_000_000);
        assert_eq!(row["metrics"]["request_latency"]["value"], 7.0);
        {
            let parquet = per_record_parquet_row(&captured, &config, false, &wall_clock);
            assert_eq!(parquet.request_ack_wall_ns, Some(epoch + 3_000_000));
            assert_eq!(parquet.request_end_wall_ns, Some(epoch + 12_000_000));
        }

        // 200 headers, then the stream fails: the acknowledgement stays.
        captured.ingest.errored = true;
        captured.ingest.error_details = Some(
            aiperf_core::model::exchange::measure::ErrorDetails::sse("stream reset by peer"),
        );
        let row = record_json_value(&captured, &config, false, &wall_clock).unwrap();
        assert!(!row["error"].is_null(), "{row}");
        assert_eq!(row["metadata"]["request_ack_ns"], epoch + 3_000_000);
        assert_eq!(row["metadata"]["request_end_ns"], epoch + 12_000_000);
        {
            let parquet = per_record_parquet_row(&captured, &config, false, &wall_clock);
            assert_eq!(parquet.request_ack_wall_ns, Some(epoch + 3_000_000));
            assert_eq!(parquet.request_end_wall_ns, Some(epoch + 12_000_000));
        }

        // No raw response timing (a transport that records none): fall back
        // to the last content response, then to the transport terminal.
        captured.ingest.http.last_response_ns = None;
        let row = record_json_value(&captured, &config, false, &wall_clock).unwrap();
        assert_eq!(row["metadata"]["request_end_ns"], epoch + 8_000_000);
        captured.ingest.last_content_ns = None;
        let row = record_json_value(&captured, &config, false, &wall_clock).unwrap();
        assert_eq!(row["metadata"]["request_end_ns"], epoch + 20_000_000);
    }

    /// One record carrying a retained rich trace in the run-origin-relative
    /// domain (as the observer's rebase leaves it), exercising every
    /// projection branch: TLS-inclusive connect, one-element chunk lists,
    /// header maps, socket facts, and three absent fields
    /// (`error_timestamp_ns`, `connection_reused_ns`, `dns_cache_hit_ns`).
    fn rich_trace_record() -> CapturedRecord {
        let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ingest.session_num = 7;
        ingest.turn_index = 0;
        ingest.first_token_ns = Some(6_000_000);
        ingest.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
        ingest.tokens = TokenCounts {
            input: Some(8),
            output: Some(3),
            requested_output: Some(3),
            ..TokenCounts::default()
        };
        ingest.trace_data = Some(Box::new(RichTraceData {
            trace: aiperf_core::model::exchange::measure::TraceData {
                connection_pool_wait_start_ns: Some(100_000),
                connection_pool_wait_end_ns: Some(300_000),
                tcp_connect_start_ns: Some(400_000),
                tcp_connect_end_ns: Some(700_000),
                tls_connect_start_ns: Some(700_000),
                tls_connect_end_ns: Some(950_000),
                dns_cache_miss_ns: Some(50_000),
                dns_lookup_start_ns: Some(60_000),
                dns_lookup_end_ns: Some(90_000),
                request_send_start_ns: Some(1_000_000),
                request_headers_sent_ns: Some(1_050_000),
                request_send_end_ns: Some(1_200_000),
                request_chunks_count: 1,
                request_bytes_total: 42,
                request_chunks: vec![(1_200_000, 42)],
                response_status_code: Some(200),
                response_reason: Some("OK".into()),
                response_receive_start_ns: Some(6_000_000),
                response_headers_received_ns: Some(5_900_000),
                response_chunks_count: 2,
                response_bytes_total: 7,
                response_chunks: vec![(6_000_000, 2), (11_000_000, 5)],
                response_receive_end_ns: Some(11_000_000),
                local_ip: Some("10.0.0.8".into()),
                local_port: Some(51_000),
                remote_ip: Some("10.0.0.9".into()),
                remote_port: Some(443),
                ..Default::default()
            },
            request_headers: Some(BTreeMap::from([
                ("authorization".into(), "[REDACTED]".into()),
                ("content-type".into(), "application/json".into()),
            ])),
            response_headers: Some(BTreeMap::from([(
                "content-type".into(),
                "text/event-stream".into(),
            )])),
        }));
        CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "session-7".into(),
            output: CapturedModelOutput::from_parts("hi", None),
            raw: None,
            ingest,
        }
    }

    #[test]
    fn profile_jsonl_zero_dns_metrics_do_not_fabricate_rich_trace_durations() {
        for (cached, reused) in [(false, false), (true, false), (false, true)] {
            for export_trace in [false, true] {
                let mut captured = rich_trace_record();
                let trace = &mut captured.ingest.trace_data.as_deref_mut().unwrap().trace;
                trace.dns_lookup_start_ns = None;
                trace.dns_lookup_end_ns = None;
                trace.dns_cache_hit_ns = cached.then_some(50_000);
                trace.connection_reused_ns = reused.then_some(100_000);
                captured.ingest.http = aiperf_core::model::exchange::measure::RequestTrace {
                    dns_lookup_ns: trace.dns_lookup(),
                    connection_reused: Some(trace.connection_reused_ns.is_some()),
                    ..Default::default()
                };
                if !export_trace {
                    captured.ingest.trace_data = None;
                }
                let mut bytes = Vec::new();
                write_record_jsonl_row(
                    &mut bytes,
                    &captured,
                    &MetricsConfig::default(),
                    export_trace,
                    &test_outputs_wall_clock(),
                )
                .unwrap();
                let row: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(
                    row["metrics"]["http_req_dns_lookup"],
                    json!({"value": 0.0, "unit": "ms"})
                );
                if export_trace {
                    assert!(row["trace_data"].get("dns_lookup_ns").is_none(), "{row}");
                } else {
                    assert!(row.get("trace_data").is_none(), "{row}");
                }
            }
        }
    }

    #[test]
    fn rich_trace_blocked_duration_preserves_absence_without_completed_wait() {
        for (start, end, metric, exported) in [
            (None, None, Some(0), None),
            (Some(100_000), None, None, None),
            (Some(100_000), Some(300_000), Some(200_000), Some(200_000)),
        ] {
            let mut captured = rich_trace_record();
            let rich = captured.ingest.trace_data.as_deref_mut().unwrap();
            rich.trace.connection_pool_wait_start_ns = start;
            rich.trace.connection_pool_wait_end_ns = end;
            assert_eq!(rich.trace.blocked(), metric);
            let row = record_json_value(
                &captured,
                &MetricsConfig::default(),
                true,
                &test_outputs_wall_clock(),
            )
            .unwrap();
            let trace = row["trace_data"].as_object().unwrap();
            match exported {
                Some(value) => assert_eq!(trace["blocked_ns"], value),
                None => assert!(!trace.contains_key("blocked_ns"), "{trace:?}"),
            }
        }
    }

    /// The rich `trace_data` projection is the oracle's `AioHttpTraceDataExport`
    /// shape: the pinned key order (pinned ai-dynamo/aiperf @ 62510dc2b, order
    /// verified against an executed `model_dump(exclude_none=True)` probe),
    /// every timestamp
    /// projected to wall-clock epoch nanoseconds, chunk lists as
    /// `[timestamp_ns, size]` pairs, `None` fields omitted, and the computed
    /// k6/HAR durations last.
    #[test]
    fn rich_trace_data_projects_the_oracle_shape() {
        const ANCHOR_UTC_NS: i64 = 1_700_000_000_000_000_000;
        let captured = rich_trace_record();
        let mut line = Vec::new();
        write_record_jsonl_row(
            &mut line,
            &captured,
            &MetricsConfig::default(),
            true,
            &test_outputs_wall_clock(),
        )
        .unwrap();
        let row: Value = serde_json::from_slice(&line).unwrap();
        let trace = row["trace_data"].as_object().unwrap();

        let expected_order: [&str; 35] = [
            "trace_type",
            "request_send_start_ns",
            "request_headers",
            "request_headers_sent_ns",
            "request_chunks",
            "request_send_end_ns",
            "request_chunks_count",
            "request_bytes_total",
            "response_status_code",
            "response_reason",
            "response_receive_start_ns",
            "response_headers",
            "response_headers_received_ns",
            "response_chunks",
            "response_chunks_count",
            "response_bytes_total",
            "response_receive_end_ns",
            "connection_pool_wait_start_ns",
            "connection_pool_wait_end_ns",
            "tcp_connect_start_ns",
            "tcp_connect_end_ns",
            "dns_cache_miss_ns",
            "dns_lookup_start_ns",
            "dns_lookup_end_ns",
            "local_ip",
            "local_port",
            "remote_ip",
            "remote_port",
            "sending_ns",
            "waiting_ns",
            "receiving_ns",
            "duration_ns",
            "blocked_ns",
            "dns_lookup_ns",
            "connecting_ns",
        ];
        let actual_order: Vec<&str> = trace.keys().map(String::as_str).collect();
        assert_eq!(actual_order, expected_order);

        assert_eq!(trace["trace_type"], "aiperf-transport-http");
        // Absolute timestamps projected onto the test anchor.
        assert_eq!(
            trace["request_send_start_ns"],
            Value::from(ANCHOR_UTC_NS + 1_000_000)
        );
        assert_eq!(
            trace["request_headers_sent_ns"],
            Value::from(ANCHOR_UTC_NS + 1_050_000)
        );
        assert_eq!(
            trace["request_send_end_ns"],
            Value::from(ANCHOR_UTC_NS + 1_200_000)
        );
        assert_eq!(
            trace["response_receive_start_ns"],
            Value::from(ANCHOR_UTC_NS + 6_000_000)
        );
        assert_eq!(
            trace["response_headers_received_ns"],
            Value::from(ANCHOR_UTC_NS + 5_900_000)
        );
        assert_eq!(
            trace["response_receive_end_ns"],
            Value::from(ANCHOR_UTC_NS + 11_000_000)
        );
        assert_eq!(
            trace["connection_pool_wait_start_ns"],
            Value::from(ANCHOR_UTC_NS + 100_000)
        );
        assert_eq!(
            trace["connection_pool_wait_end_ns"],
            Value::from(ANCHOR_UTC_NS + 300_000)
        );
        assert_eq!(
            trace["tcp_connect_start_ns"],
            Value::from(ANCHOR_UTC_NS + 400_000)
        );
        // TLS-inclusive, matching the oracle's aiohttp span.
        assert_eq!(
            trace["tcp_connect_end_ns"],
            Value::from(ANCHOR_UTC_NS + 950_000)
        );
        assert_eq!(
            trace["dns_cache_miss_ns"],
            Value::from(ANCHOR_UTC_NS + 50_000)
        );
        assert_eq!(
            trace["dns_lookup_start_ns"],
            Value::from(ANCHOR_UTC_NS + 60_000)
        );
        assert_eq!(
            trace["dns_lookup_end_ns"],
            Value::from(ANCHOR_UTC_NS + 90_000)
        );
        // Chunk lists as [timestamp_ns, size] pairs.
        assert_eq!(
            trace["request_chunks"],
            json!([[ANCHOR_UTC_NS + 1_200_000, 42]])
        );
        assert_eq!(
            trace["response_chunks"],
            json!([
                [ANCHOR_UTC_NS + 6_000_000, 2],
                [ANCHOR_UTC_NS + 11_000_000, 5]
            ])
        );
        // Counts, sizes, status, socket facts, and redacted headers.
        assert_eq!(trace["request_chunks_count"], 1);
        assert_eq!(trace["request_bytes_total"], 42);
        assert_eq!(trace["response_chunks_count"], 2);
        assert_eq!(trace["response_bytes_total"], 7);
        assert_eq!(trace["response_status_code"], 200);
        assert_eq!(trace["response_reason"], "OK");
        assert_eq!(trace["local_ip"], "10.0.0.8");
        assert_eq!(trace["local_port"], 51_000);
        assert_eq!(trace["remote_ip"], "10.0.0.9");
        assert_eq!(trace["remote_port"], 443);
        assert_eq!(
            trace["request_headers"],
            json!({"authorization": "[REDACTED]", "content-type": "application/json"})
        );
        assert_eq!(
            trace["response_headers"],
            json!({"content-type": "text/event-stream"})
        );
        // Computed k6/HAR durations from the relative values.
        assert_eq!(trace["sending_ns"], 200_000);
        assert_eq!(trace["waiting_ns"], 4_800_000);
        assert_eq!(trace["receiving_ns"], 5_000_000);
        assert_eq!(trace["duration_ns"], 10_000_000);
        assert_eq!(trace["blocked_ns"], 200_000);
        assert_eq!(trace["dns_lookup_ns"], 30_000);
        assert_eq!(trace["connecting_ns"], 550_000);
    }

    /// Under a virtual clock the projection omits every wall-clock timestamp
    /// and both chunk lists rather than fabricating an instant, while the
    /// relative-invariant facts (counts, sizes, headers, status, socket facts,
    /// durations) remain.
    #[test]
    fn rich_trace_data_virtual_clock_omits_wall_clock_fields() {
        let captured = rich_trace_record();
        let mut line = Vec::new();
        write_record_jsonl_row(
            &mut line,
            &captured,
            &MetricsConfig::default(),
            true,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let row: Value = serde_json::from_slice(&line).unwrap();
        let trace = row["trace_data"].as_object().unwrap();

        for key in [
            "request_send_start_ns",
            "request_headers_sent_ns",
            "request_chunks",
            "request_send_end_ns",
            "response_receive_start_ns",
            "response_headers_received_ns",
            "response_chunks",
            "response_receive_end_ns",
            "error_timestamp_ns",
            "connection_pool_wait_start_ns",
            "connection_pool_wait_end_ns",
            "tcp_connect_start_ns",
            "tcp_connect_end_ns",
            "connection_reused_ns",
            "dns_cache_hit_ns",
            "dns_cache_miss_ns",
            "dns_lookup_start_ns",
            "dns_lookup_end_ns",
        ] {
            assert!(
                !trace.contains_key(key),
                "{key} must be omitted under a virtual clock"
            );
        }
        assert_eq!(trace["trace_type"], "aiperf-transport-http");
        assert_eq!(trace["request_chunks_count"], 1);
        assert_eq!(trace["request_bytes_total"], 42);
        assert_eq!(trace["response_chunks_count"], 2);
        assert_eq!(trace["response_bytes_total"], 7);
        assert_eq!(trace["response_status_code"], 200);
        assert_eq!(trace["response_reason"], "OK");
        assert_eq!(trace["local_port"], 51_000);
        assert_eq!(trace["remote_port"], 443);
        assert_eq!(trace["request_headers"]["authorization"], "[REDACTED]");
        assert_eq!(
            trace["response_headers"]["content-type"],
            "text/event-stream"
        );
        assert_eq!(trace["sending_ns"], 200_000);
        assert_eq!(trace["waiting_ns"], 4_800_000);
        assert_eq!(trace["receiving_ns"], 5_000_000);
        assert_eq!(trace["duration_ns"], 10_000_000);
        assert_eq!(trace["blocked_ns"], 200_000);
        assert_eq!(trace["dns_lookup_ns"], 30_000);
        assert_eq!(trace["connecting_ns"], 550_000);
    }

    /// The oracle's `exclude_none` dump omits absent header maps (a
    /// restricted-transient turn retains none) and the zero-chunk
    /// `receiving_ns`, while an EMPTY chunk list and zero counts are still
    /// emitted — the oracle never drops those.
    #[test]
    fn rich_trace_data_omits_absent_headers_but_keeps_empty_chunk_lists() {
        let mut captured = rich_trace_record();
        let rich = captured.ingest.trace_data.as_deref_mut().unwrap();
        rich.request_headers = None;
        rich.response_headers = None;
        rich.trace.request_chunks = Vec::new();
        rich.trace.request_chunks_count = 0;
        rich.trace.request_bytes_total = 0;
        rich.trace.response_chunks = Vec::new();
        rich.trace.response_chunks_count = 0;
        rich.trace.response_bytes_total = 0;

        let mut line = Vec::new();
        write_record_jsonl_row(
            &mut line,
            &captured,
            &MetricsConfig::default(),
            true,
            &test_outputs_wall_clock(),
        )
        .unwrap();
        let row: Value = serde_json::from_slice(&line).unwrap();
        let trace = row["trace_data"].as_object().unwrap();

        assert!(!trace.contains_key("request_headers"));
        assert!(!trace.contains_key("response_headers"));
        // Zero response chunks: `receiving_ns` is absent (the oracle's
        // truthiness guard), not zero.
        assert!(!trace.contains_key("receiving_ns"));
        assert_eq!(trace["request_chunks"], json!([]));
        assert_eq!(trace["response_chunks"], json!([]));
        assert_eq!(trace["request_chunks_count"], 0);
        assert_eq!(trace["request_bytes_total"], 0);
        assert_eq!(trace["response_chunks_count"], 0);
        assert_eq!(trace["response_bytes_total"], 0);
    }

    #[test]
    fn artifact_tree_observable_is_exact_jcs_with_trailing_newline() {
        const CONTENT_BLAKE3: &str =
            "blake3:6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85";
        const EXPECTED: &[u8] = b"[{\"blake3\":\"blake3:6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85\",\"kind\":\"regular_file\",\"length\":3,\"path\":\"a.jsonl\"}]\n";
        const EXPECTED_BLAKE3: &str =
            "bc5f0183cc1eb643a0e12a0d0a7cd841c4a5cf786f1df525937ca97ae8506afa";

        let bytes = artifact_tree_observable_bytes(ArtifactTreeEntry {
            path: "a.jsonl",
            kind: "regular_file",
            length: 3,
            blake3: CONTENT_BLAKE3,
        });

        assert_eq!(bytes, EXPECTED);
        assert_eq!(blake3::hash(&bytes).to_hex().as_str(), EXPECTED_BLAKE3);
    }

    #[test]
    fn exporter_allocation_interval_excludes_large_post_export_allocation() {
        let exporter_work = || {
            let allocation = vec![7_u8; 4 * 1024];
            std::hint::black_box(allocation);
        };
        let (_, baseline, ()) = measure_exporter_interval(exporter_work, || (), || (), |_| 0);
        let (_, with_post_export, post_export) =
            measure_exporter_interval(exporter_work, || vec![11_u8; 8 * 1024 * 1024], || (), |_| 0);
        std::hint::black_box(post_export);

        assert_eq!(with_post_export, baseline);
    }

    #[test]
    fn exporter_interval_uses_injected_time_and_excludes_post_export() {
        let ticks = std::cell::Cell::new(11_u64);
        let (elapsed, _, post_export) = measure_exporter_interval(
            || ticks.set(18),
            || {
                ticks.set(1_000);
                ticks.get()
            },
            || ticks.get(),
            |start| ticks.get() - start,
        );
        assert_eq!(elapsed, 7);
        assert_eq!(post_export, 1_000);
    }

    #[test]
    fn jsonl_surfaces_canonical_spec_decode_data_and_all_record_metrics() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export.jsonl");
        let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ingest.last_content_ns = Some(ingest.end_ns);
        ingest.spec_decode_acceptance = Some(ObservedSpecDecodeAcceptance {
            engine: "vllm".to_string(),
            mean_acceptance_length: 3.25,
            draft_acceptance_rate: 0.5625,
            acceptance_histogram: BTreeMap::from([(0, 1), (1, 1), (2, 2), (3, 3), (4, 1)]),
            num_accepted_draft_tokens: 18,
            num_draft_tokens: 32,
            num_spec_steps: 8,
            num_spec_tokens: Some(4),
            completion_tokens: Some(26),
            per_step_accepted: Some(vec![2, 3, 1, 4, 2, 0, 3, 3]),
            per_step_drafted: Some(vec![4; 8]),
        });
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(13),
            x_correlation_id: "session-13".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };

        write_records_jsonl(
            &path,
            &[captured],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        let row: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(row["spec_decode_acceptance"]["engine"], "vllm");
        assert_eq!(
            row["spec_decode_acceptance"]["acceptance_histogram"],
            serde_json::json!({"0": 1, "1": 1, "2": 2, "3": 3, "4": 1})
        );
        let expected = [
            ("spec_decode_acceptance_length", 3.25),
            ("spec_decode_draft_acceptance_rate", 56.25),
            ("spec_decode_accepted_per_verified", 0.65),
            ("spec_decode_steps", 8.0),
            ("spec_decode_accepted_draft_tokens", 18.0),
            ("spec_decode_draft_tokens", 32.0),
        ];
        for (tag, value) in expected {
            assert_eq!(row["metrics"][tag]["value"], value);
        }
    }

    #[test]
    fn jsonl_omits_spec_decode_data_and_metrics_when_absent() {
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(14),
            x_correlation_id: "session-14".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling),
        };

        let row = record_json_value(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        assert!(row.get("spec_decode_acceptance").is_none());
        assert!(
            row["metrics"]
                .as_object()
                .unwrap()
                .keys()
                .all(|name| !name.starts_with("spec_decode_"))
        );
    }

    #[test]
    fn jsonl_surfaces_load_report_when_present() {
        let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ingest.load_report = Some(ObservedLoadReport {
            raw: "TEXT cpu_utilization=0.25, rps_fractional=12.5, named_metrics.kv_cache=0.5"
                .to_string(),
            cpu_utilization: Some(0.25),
            mem_utilization: None,
            application_utilization: None,
            rps_fractional: Some(12.5),
            eps: None,
            named_metrics: BTreeMap::from([("kv_cache".to_string(), 0.5)]),
            utilization: BTreeMap::new(),
        });
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(15),
            x_correlation_id: "session-15".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };

        let row = record_json_value(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        assert_eq!(row["load_report"]["cpu_utilization"], 0.25);
        assert_eq!(row["load_report"]["rps_fractional"], 12.5);
        assert_eq!(
            row["load_report"]["named_metrics"],
            serde_json::json!({"kv_cache": 0.5})
        );
    }

    #[test]
    fn jsonl_omits_load_report_when_absent() {
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(16),
            x_correlation_id: "session-16".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling),
        };

        let row = record_json_value(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        assert!(row.get("load_report").is_none());
    }

    /// Pinned-oracle parity:
    /// the pre-transport error paths never stamp `root_correlation_id` and the
    /// `exclude_none` writers omit it — even for a DAG branch child whose
    /// lineage root was registered on the ingest. Both the records row and the
    /// raw row omit it identically.
    #[test]
    fn pre_transport_fallback_record_omits_root_correlation_id() {
        let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ingest.errored = true;
        ingest.root_correlation_id = Some("trace:root".to_string());
        ingest.synthesized_pre_transport = true;
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(21),
            x_correlation_id: "session-21".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };

        let row = record_json_value(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        assert!(row["metadata"].get("root_correlation_id").is_none());
        let raw_row = serde_json::to_value(raw_record_row(&captured, None)).unwrap();
        assert!(raw_row["metadata"].get("root_correlation_id").is_none());
    }

    /// Control for the pre-transport gate: without the flag the oracle's
    /// `root or x_correlation_id` fallback still applies — a registered
    /// lineage root wins, else the record's own `x_correlation_id`.
    #[test]
    fn transport_reached_record_keeps_root_correlation_id_fallback() {
        let captured = |root: Option<&str>| {
            let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
            ingest.root_correlation_id = root.map(str::to_string);
            CapturedRecord {
                uuid: Uuid::from_u128(22),
                x_correlation_id: "session-22".into(),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            }
        };

        let row = record_json_value(
            &captured(None),
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        assert_eq!(row["metadata"]["root_correlation_id"], "session-22");
        let row = record_json_value(
            &captured(Some("trace:root")),
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        assert_eq!(row["metadata"]["root_correlation_id"], "trace:root");
    }

    #[test]
    fn parquet_sidecar_mirrors_jsonl_records() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export.parquet");

        let mut ok = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ok.first_token_ns = Some(6_000_000);
        ok.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
        ok.tokens = TokenCounts {
            input: Some(8),
            output: Some(3),
            requested_output: Some(3),
            ..TokenCounts::default()
        };
        ok.transport.actual_route = Some(TransportRoute::Websocket);
        let success = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "session-7".into(),
            output: CapturedModelOutput::from_parts("hello", None),
            raw: None,
            ingest: ok,
        };

        let mut cancel = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
        cancel.canceled = true;
        cancel.tokens.input = Some(128);
        let cancelled = CapturedRecord {
            uuid: Uuid::from_u128(3),
            x_correlation_id: "session-3".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: cancel,
        };

        // The mapped rows agree with the JSONL projection for the same records.
        let success_row = per_record_parquet_row(
            &success,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        );
        assert_eq!(success_row.benchmark_phase, "profiling");
        assert_eq!(
            success_row.actual_transport_route.as_deref(),
            Some("websocket")
        );
        assert_eq!(
            success_row.metrics.get("request_latency").copied(),
            Some(10.0)
        );
        assert!(success_row.error_code.is_none());

        let cancelled_row = per_record_parquet_row(
            &cancelled,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        );
        assert!(cancelled_row.was_cancelled);
        assert_eq!(cancelled_row.error_code, Some(499));
        assert_eq!(
            cancelled_row.error_type.as_deref(),
            Some("RequestCancellationError")
        );
        assert!(!cancelled_row.metrics.contains_key("request_latency"));

        write_records_parquet(
            &path,
            &[success, cancelled],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        assert!(path.exists());
        assert!(std::fs::metadata(&path).unwrap().len() > 0);

        // Empty record sets write no file.
        let empty = directory.path().join("empty.parquet");
        write_records_parquet(
            &empty,
            &[],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        assert!(!empty.exists());
    }

    /// Cross-crate drift gate: the per-record Parquet projection must
    /// carry the versioned JSONL [`RecordRow`] surface field-for-field —
    /// every [`RecordMetadata`] key in JSONL key order as the head columns, one
    /// column per projected metric, the top-level `spec_decode_acceptance` /
    /// `load_report` subtrees as JSON-identical Utf8 cells, the full `error`
    /// object, and the `trace_data` fields as `trace_*` columns — and no
    /// undocumented extra columns. The JSONL side of every assertion is derived
    /// from the serialized row itself (never a hand-copied list), so a field
    /// added to one side without the other fails this test.
    #[test]
    fn parquet_projection_never_drifts_from_the_jsonl_record_row() {
        use arrow::array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let config = MetricsConfig::default();

        // Fully-populated record: every `RecordMetadata` field present (including
        // the cancellation pair, via `canceled`), both top-level nested objects,
        // a retained transport error with a wrapped cause, and HTTP trace
        // timings so `include_trace` emits the trace tail.
        let mut ingest = RecordIngest::minimal(1_000_000, 12_000_000, Phase::Profiling);
        ingest.session_num = 7;
        ingest.conversation_id = Some("conv-7".into());
        ingest.turn_index = 2;
        ingest.agent_depth = 1;
        ingest.parent_correlation_id = Some("session-parent".into());
        ingest.root_correlation_id = Some("session-root".into());
        ingest.agent = Some(Box::new(
            aiperf_core::model::metrics::ingest::AgentRecordFields {
                request_class: Some("compaction".into()),
                compaction_operation_id: Some("op-7".into()),
                compaction_attempt: Some(1),
                // A planned abort, so every agent column — including
                // `cancelled_by_plan` — is populated and the parquet head stays
                // aligned with the JSONL metadata keys.
                compaction_expected_effect: Some("no_mutation_aborted".into()),
                input_trigger: Some("user_prompt".into()),
                tool_classes: Some(vec!["read".into()]),
                planned_input_tokens: Some(8),
                planned_output_tokens: Some(3),
                predecessor_failed: Some(false),
            },
        ));
        ingest.admit_ns = Some(500_000);
        ingest.first_token_ns = Some(6_000_000);
        ingest.set_token_arrivals(&[6_000_000, 9_000_000, 12_000_000]);
        ingest.tokens = TokenCounts {
            input: Some(8),
            output: Some(3),
            requested_output: Some(3),
            ..TokenCounts::default()
        };
        ingest.worker_id = Some("rust-0".into());
        ingest.transport.actual_route = Some(TransportRoute::HttpSse);
        ingest.transport.fallback_reason = Some(TransportFallbackReason::NetworkConnect);
        ingest.global_dispatch_index = Some(42);
        ingest.worker_assignment_index = Some(9);
        ingest.phase_index = Some(1);
        ingest.phase_name = Some("steady".into());
        ingest.phase_kind = Some("profiling".into());
        ingest.profiling_index = Some(0);
        ingest.canceled = true;
        ingest.is_prewarm = true;
        // Both slice keys set so the JSONL row emits them (a real loop record
        // carries one or the other) and the parquet head stays aligned.
        ingest.outside_slice = true;
        ingest.slice_lane = Some(3);
        ingest.source_kind = Some("weka_replay".into());
        ingest.replay_source = Some(aiperf_core::model::exchange::replay_source::ReplaySource {
            trace_id: "original-trace".into(),
            outer_index: 17,
            inner_index: Some(9),
            kind: "weka_replay".into(),
        });
        ingest.spec_decode_acceptance = Some(ObservedSpecDecodeAcceptance {
            engine: "vllm".into(),
            mean_acceptance_length: 2.5,
            draft_acceptance_rate: 0.6,
            acceptance_histogram: BTreeMap::from([(1, 4), (2, 6)]),
            num_accepted_draft_tokens: 12,
            num_draft_tokens: 20,
            num_spec_steps: 10,
            num_spec_tokens: Some(2),
            completion_tokens: Some(22),
            per_step_accepted: Some(vec![1, 2]),
            per_step_drafted: Some(vec![2, 2]),
        });
        ingest.load_report = Some(ObservedLoadReport {
            raw: "cpu=0.5".into(),
            cpu_utilization: Some(0.5),
            mem_utilization: None,
            application_utilization: None,
            rps_fractional: Some(12.5),
            eps: None,
            named_metrics: BTreeMap::from([("cost".to_string(), 1.5)]),
            utilization: BTreeMap::new(),
        });
        ingest.http.duration_ns = Some(11_000_000);
        ingest.http.stream_setup_ns = Some(2_000_000);
        ingest.http.connection_reused = Some(true);
        ingest.http.data_received_bytes = Some(4096);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "session-7".into(),
            output: CapturedModelOutput::from_parts("hello", None),
            raw: Some(CapturedHttpExchange {
                request_payload: bytes::Bytes::new(),
                record: RequestRecord {
                    start_ns: 1_000_000,
                    end_ns: Some(12_000_000),
                    error: Some(
                        aiperf_core::model::exchange::measure::ErrorDetails::http(
                            503,
                            "service unavailable",
                        )
                        .caused_by("hyper::Error", "connection reset by peer"),
                    ),
                    ..RequestRecord::default()
                },
            }),
            ingest,
        };

        // JSONL truth: the serialized row itself.
        let wall_clock = OutputsWallClock::Anchored(
            UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0).unwrap(),
        );
        let jsonl = record_json_value(&captured, &config, true, &wall_clock).unwrap();

        // Parquet side: a real file through the records-side writer, read back.
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export.parquet");
        write_records_parquet(&path, &[captured], &config, true, &wall_clock).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let kv: std::collections::HashMap<String, String> = builder
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|entry| entry.value.clone().map(|value| (entry.key.clone(), value)))
                    .collect()
            })
            .unwrap_or_default();
        let schema = builder.schema().clone();
        let mut reader = builder.build().unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert!(
            reader.next().is_none(),
            "one record must read back as one batch"
        );
        assert_eq!(batch.num_rows(), 1);

        // (1) One shared schema-version stamp for the per-record artifact family.
        assert_eq!(
            kv.get("aiperf.schema_version").map(String::as_str),
            Some(aiperf_core::model::metrics::RECORDS_SCHEMA_VERSION),
        );

        let metadata = jsonl["metadata"].as_object().unwrap();
        let metadata_keys: Vec<&str> = metadata.keys().map(String::as_str).collect();
        let field_names: Vec<&str> = schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect();

        // Version-bound field-set lock: changing JSONL and Parquet together
        // must not bypass the public artifact schema token.
        let mut locked_fields = field_names.clone();
        locked_fields.sort_unstable();
        use sha2::{Digest, Sha256};
        let digest = format!("{:x}", Sha256::digest(locked_fields.join("\n").as_bytes()));
        let expected_digest = match aiperf_core::model::metrics::RECORDS_SCHEMA_VERSION {
            "aiperf-records.v4" => {
                "034305cacd2e6c01215f2cc09bbefb18bf205303a96afe3bbd4dede5fdb5ec46"
            }
            // v5 adds the nine flattened `AgentRecordColumns` to `RecordMetadata`,
            // so the sorted field set gains those nine names and the digest
            // changes with it.
            "aiperf-records.v5" => {
                "39825bbf0781f84b3470b3846a6b1934a8bc496de50032a2a5c3bf1c88bdc676"
            }
            // v6 adds the loop-scenario `outside_slice` and `slice_lane`
            // metadata columns.
            "aiperf-records.v6" => {
                "de50a92b1f1727e49987ee74cf7572ef9dffdfd5add00d000056e3a1b86135a6"
            }
            other => panic!(
                "add a new immutable field-set lock for schema {other}; the current \
                 field set hashes to {digest}"
            ),
        };
        assert_eq!(
            digest, expected_digest,
            "record fields changed: bump RECORDS_SCHEMA_VERSION and add its field-set lock; do not rewrite an existing version's lock"
        );

        // (2) Head identity: the leading parquet columns ARE the JSONL metadata
        // keys, in the same order.
        assert_eq!(
            &field_names[..metadata_keys.len()],
            metadata_keys.as_slice(),
            "parquet head must be the JSONL `RecordMetadata` keys in wire order"
        );

        // (3) Head cell values agree with the JSONL metadata values.
        for (name, column) in metadata_keys.iter().zip(batch.columns().iter()) {
            let expected = &metadata[*name];
            match expected {
                Value::Bool(value) => assert_eq!(
                    column
                        .as_any()
                        .downcast_ref::<BooleanArray>()
                        .unwrap()
                        .value(0),
                    *value,
                    "head column {name} disagrees with the JSONL metadata"
                ),
                Value::Number(value) => assert_eq!(
                    column
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(0),
                    value.as_i64().unwrap(),
                    "head column {name} disagrees with the JSONL metadata"
                ),
                Value::String(value) => assert_eq!(
                    column
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .unwrap()
                        .value(0),
                    value,
                    "head column {name} disagrees with the JSONL metadata"
                ),
                // List-valued metadata (`tool_classes`) is a JSON-array cell.
                Value::Array(_) => assert_eq!(
                    column
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .unwrap()
                        .value(0),
                    serde_json::to_string(expected).unwrap(),
                    "head column {name} disagrees with the JSONL metadata"
                ),
                other => panic!("fully-populated fixture has no null metadata cell: {other}"),
            }
        }

        // (4) Metrics: every JSONL metric key is a parquet column whose cell
        // equals the JSONL value — for the gap-list metric, the
        // JSONL row carries the observed list while the Parquet column carries
        // its scalar representative (the list's mean).
        let metrics = jsonl["metrics"].as_object().unwrap();
        for (tag, metric) in metrics {
            let index = schema
                .index_of(tag)
                .unwrap_or_else(|_| panic!("missing parquet metric column {tag}"));
            let column = batch
                .column(index)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            assert!(column.is_valid(0), "metric {tag} must have a value cell");
            // List metrics (`inter_chunk_latency`) keep their per-record mean
            // as the Parquet cell.
            let expected = match &metric["value"] {
                Value::Array(items) => {
                    items.iter().filter_map(Value::as_f64).sum::<f64>() / items.len() as f64
                }
                value => value.as_f64().unwrap(),
            };
            assert_eq!(
                column.value(0),
                expected,
                "metric {tag} cell disagrees with the JSONL value"
            );
        }

        let string_cell = |name: &str| -> Option<String> {
            let index = schema.index_of(name).unwrap();
            let column = batch
                .column(index)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            column.is_valid(0).then(|| column.value(0).to_string())
        };

        // (5) Top-level nested objects: the Utf8 cell parses to the JSONL subtree.
        for name in ["spec_decode_acceptance", "load_report"] {
            let cell: Value = serde_json::from_str(
                &string_cell(name).unwrap_or_else(|| panic!("{name} cell must be present")),
            )
            .unwrap();
            assert_eq!(&cell, &jsonl[name], "{name} cell must be the JSONL subtree");
        }

        // (6) Error tail: code/type/message/cause/cause_chain map field-for-field
        // onto the JSONL `error` object.
        let error = jsonl["error"].as_object().unwrap();
        let error_code = batch
            .column(schema.index_of("error_code").unwrap())
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(error_code.value(0), error["code"].as_i64().unwrap());
        for (column_name, error_key) in [
            ("error_type", "type"),
            ("error_message", "message"),
            ("error_cause", "cause"),
        ] {
            assert_eq!(
                string_cell(column_name).as_deref(),
                error[error_key].as_str(),
                "{column_name} must equal the JSONL error.{error_key}"
            );
        }
        let chain: Value =
            serde_json::from_str(&string_cell("error_cause_chain").unwrap()).unwrap();
        assert_eq!(&chain, &error["cause_chain"]);

        // (7) Trace tail: every JSONL `trace_data` field except the constant
        // `trace_type` tag is a `trace_*` column carrying the same value.
        let trace = jsonl["trace_data"].as_object().unwrap();
        for (key, value) in trace {
            if key == "trace_type" {
                continue; // constant format tag, intentionally not columnarized
            }
            let name = format!("trace_{key}");
            let index = schema
                .index_of(&name)
                .unwrap_or_else(|_| panic!("missing parquet trace column {name}"));
            let column = batch.column(index);
            match value {
                Value::Null => assert!(column.is_null(0), "trace column {name} must be null"),
                Value::Bool(expected) => assert_eq!(
                    column
                        .as_any()
                        .downcast_ref::<BooleanArray>()
                        .unwrap()
                        .value(0),
                    *expected,
                    "trace column {name} disagrees with the JSONL trace_data"
                ),
                Value::Number(expected) => assert_eq!(
                    column
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(0),
                    expected.as_i64().unwrap(),
                    "trace column {name} disagrees with the JSONL trace_data"
                ),
                other => panic!("unexpected trace_data value {other}"),
            }
        }

        // (8) Reverse coverage: every parquet column is a JSONL-surface field —
        // no column may exist that the `RecordRow` surface does not explain.
        // Metric columns are documented by the shared catalog projection (the
        // same `record_metric_columns` set the JSONL metric keys come from), so
        // a row whose JSONL omits a metric still treats that column as covered.
        let catalog_tags: std::collections::BTreeSet<String> =
            aiperf_core::model::metrics::record_metric_columns(
                aiperf_core::model::metrics::RecordMetricPolicy::of(&config),
            )
            .iter()
            .map(|column| column.tag.clone())
            .collect();
        for name in &field_names {
            let documented = metadata.contains_key(*name)
                || catalog_tags.contains(*name)
                || matches!(*name, "spec_decode_acceptance" | "load_report")
                || name
                    .strip_prefix("error_")
                    .is_some_and(|key| error.contains_key(key))
                || name
                    .strip_prefix("trace_")
                    .is_some_and(|key| trace.contains_key(key));
            assert!(
                documented,
                "parquet column {name} has no JSONL `RecordRow` field"
            );
        }
    }

    /// RFC 4180 counts a bare carriage return as a line break alongside the
    /// newline, so every one of the four trigger characters must quote.
    #[test]
    fn csv_escape_quotes_every_rfc4180_line_break() {
        assert_eq!(csv_escape("plain"), "plain");
        assert_eq!(csv_escape("a,b"), "\"a,b\"");
        assert_eq!(csv_escape("a\"b"), "\"a\"\"b\"");
        assert_eq!(csv_escape("a\nb"), "\"a\nb\"");
        assert_eq!(csv_escape("a\rb"), "\"a\rb\"");
        assert_eq!(csv_escape("a\r\nb"), "\"a\r\nb\"");
    }

    /// The error path neutralises a carriage return before it reaches the file:
    /// `redact_error_detail` maps every C0/C1 control byte to a space except
    /// `\n` and `\t`. The row therefore stays a single record, and
    /// `csv_escape`'s `\r` arm is defence in depth for cells that do not pass
    /// through that sanitizer.
    #[test]
    fn records_csv_neutralises_a_carriage_return_before_escaping() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export_records.csv");

        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.errored = true;
        ingest.error_details = Some(ErrorDetails::http(500, "upstream said\rbad thing"));
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(9),
            x_correlation_id: "session-9".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };

        write_records_csv(&path, &[captured], &MetricsConfig::default(), false).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            !text.contains('\r'),
            "no carriage return may reach the CSV: {text:?}"
        );
        let mut lines = text.lines();
        assert!(lines.next().unwrap().starts_with("session_num,"));
        let row = lines.next().expect("one data row");
        assert!(
            row.ends_with(",500,HttpError,upstream said bad thing"),
            "the carriage return is neutralised, not persisted: {row:?}"
        );
        assert!(lines.next().is_none(), "exactly one data row: {text:?}");
    }

    /// The exported error `type` is endpoint-controlled free-form text (an HTTP
    /// status-line reason phrase or an AWS eventstream exception label). A
    /// comma in that phrase must be quoted like the message, or the CSV row
    /// splits and shifts every later column.
    #[test]
    fn records_csv_escapes_a_comma_in_the_endpoint_supplied_error_type() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export_records.csv");

        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.errored = true;
        ingest.error_details = Some(ErrorDetails::http_with_reason(
            502,
            "Bad, Gateway",
            "upstream failed",
        ));
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(11),
            x_correlation_id: "session-11".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };

        write_records_csv(&path, &[captured], &MetricsConfig::default(), false).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let mut lines = text.lines();
        assert!(lines.next().unwrap().starts_with("session_num,"));
        let row = lines.next().expect("one data row");
        assert!(
            row.ends_with(",502,\"Bad, Gateway\",upstream failed"),
            "the endpoint-supplied type is quoted, not split: {row:?}"
        );
        assert!(lines.next().is_none(), "exactly one data row: {text:?}");
    }

    #[test]
    fn records_csv_has_metadata_metric_and_error_columns() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export_records.csv");

        let mut ok = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
        ok.session_num = 7;
        ok.first_token_ns = Some(6_000_000);
        ok.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
        ok.tokens = TokenCounts {
            input: Some(8),
            output: Some(3),
            requested_output: Some(3),
            ..TokenCounts::default()
        };
        ok.transport.actual_route = Some(TransportRoute::HttpSse);
        ok.transport.fallback_reason = Some(TransportFallbackReason::NetworkConnect);
        let success = CapturedRecord {
            uuid: Uuid::from_u128(7),
            x_correlation_id: "session-7".into(),
            output: CapturedModelOutput::from_parts("hello", None),
            raw: None,
            ingest: ok,
        };

        let mut cancel = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
        cancel.session_num = 3;
        cancel.canceled = true;
        cancel.tokens.input = Some(128);
        let cancelled = CapturedRecord {
            uuid: Uuid::from_u128(3),
            x_correlation_id: "session-3".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: cancel,
        };

        write_records_csv(
            &path,
            &[success, cancelled],
            &MetricsConfig::default(),
            false,
        )
        .unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().unwrap().split(',').collect();
        // Metadata + one column per metric (unit in the header, summary-CSV style)
        // + error columns are all present.
        for column in [
            "session_num",
            "x_request_id",
            "actual_transport_route",
            "transport_fallback_reason",
            "benchmark_phase",
            "was_cancelled",
            "Request Latency (ms)",
            "error_code",
            "error_type",
            "error_message",
        ] {
            assert!(
                header.contains(&column),
                "header missing {column}: {header:?}"
            );
        }
        // Units live in the header, not in a separate per-metric unit column.
        assert!(!header.iter().any(|c| c.ends_with("_unit")));
        // No trace columns when trace is disabled.
        assert!(!header.iter().any(|c| c.starts_with("trace_")));

        let idx = |name: &str| header.iter().position(|c| *c == name).unwrap();
        let rows: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
        assert_eq!(rows.len(), 2);

        let ok_row = &rows[0];
        assert_eq!(ok_row[idx("session_num")], "7");
        assert_eq!(ok_row[idx("benchmark_phase")], "profiling");
        assert_eq!(ok_row[idx("actual_transport_route")], "http_sse");
        assert_eq!(ok_row[idx("transport_fallback_reason")], "network_connect");
        assert_eq!(ok_row[idx("was_cancelled")], "false");
        assert_eq!(ok_row[idx("Request Latency (ms)")], "10");
        assert_eq!(ok_row[idx("error_code")], "");
        assert_eq!(ok_row[idx("error_type")], "");

        let cancel_row = &rows[1];
        assert_eq!(cancel_row[idx("session_num")], "3");
        assert_eq!(cancel_row[idx("was_cancelled")], "true");
        assert_eq!(cancel_row[idx("error_code")], "499");
        assert_eq!(cancel_row[idx("error_type")], "RequestCancellationError");
        // The cancelled request produced no latency -> empty metric cell.
        assert_eq!(cancel_row[idx("Request Latency (ms)")], "");

        // Empty input writes no file.
        let empty = directory.path().join("empty_records.csv");
        write_records_csv(&empty, &[], &MetricsConfig::default(), false).unwrap();
        assert!(!empty.exists());
    }

    #[test]
    fn cancelled_record_projects_http_499_and_cancellation_type() {
        let mut ingest = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
        ingest.canceled = true;
        // Client-side ISL is computed only when `use_server_token_count` is off;
        // with server token counts the observer does not emit it, matching the
        // pinned oracle parser. Set both fields to different values so this
        // pins which field the projection reads.
        ingest.tokens.client_input = Some(128);
        ingest.tokens.input = Some(999);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(3),
            x_correlation_id: "session-3".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };

        let row = record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::Full,
        );
        let value = serde_json::to_value(&row).unwrap();
        assert_eq!(value["metadata"]["was_cancelled"], true);
        assert_eq!(value["error"]["code"], 499);
        assert_eq!(value["error"]["type"], "RequestCancellationError");
        // error_isl is still computed for the cancelled request's input tokens,
        // from the client-tokenized count rather than the mode-gated one.
        assert_eq!(value["metrics"]["error_isl"]["value"].as_f64(), Some(128.0));

        let errors = group_record_errors(std::slice::from_ref(&captured));
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].code, Some(499));
        assert_eq!(errors[0].error_type, "RequestCancellationError");
        assert_eq!(errors[0].count, 1);
    }

    /// A fired planned abort is excluded from the retained-record error
    /// summary, as the accumulator excludes it from the folded one. An
    /// abort-bearing attempt that failed for another reason stays grouped.
    #[test]
    fn group_record_errors_excludes_fired_planned_aborts() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let abort_row = |uuid: u128, configure: &dyn Fn(&mut RecordIngest)| {
            let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
            ingest.phase_index = Some(0);
            ingest.agent = Some(Box::new(
                aiperf_core::model::metrics::ingest::AgentRecordFields {
                    compaction_expected_effect: Some("no_mutation_aborted".into()),
                    ..aiperf_core::model::metrics::ingest::AgentRecordFields::default()
                },
            ));
            ingest.errored = true;
            configure(&mut ingest);
            CapturedRecord {
                uuid: Uuid::from_u128(uuid),
                x_correlation_id: format!("session-{uuid}"),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            }
        };
        let records = vec![
            // Fired in the HTTP 499 shape: excluded.
            abort_row(1, &|ingest| {
                ingest.cancellation_observed_ns = Some(1_500_000)
            }),
            // Failed with a 500 before its deadline: a real error.
            abort_row(2, &|ingest| {
                ingest.error_details = Some(ErrorDetails::http(500, "server error"));
            }),
        ];

        let errors = group_record_errors(&records);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!((errors[0].code, errors[0].count), (Some(500), 1));

        let by_phase = group_record_errors_by_phase(&records);
        assert_eq!(by_phase[&0].len(), 1);
        assert_eq!(by_phase[&0][0].code, Some(500));

        let carrier = terminal_phase_error_groups(&records).unwrap();
        assert_eq!(carrier.len(), 1);
        assert_eq!(carrier[0].code, Some(500));
    }

    /// Group order is the oracle's `ErrorTracker` order — first seen wins the
    /// slot — not key-sorted order.
    #[test]
    fn group_record_errors_keeps_first_seen_order() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let errored = |uuid: u128, code: u16, message: &str| {
            let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
            ingest.errored = true;
            ingest.error_details = Some(ErrorDetails::http(code, message));
            CapturedRecord {
                uuid: Uuid::from_u128(uuid),
                x_correlation_id: format!("session-{uuid}"),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            }
        };
        // Insertion order is 503-then-500; key-sorted would emit 500 first.
        let records = vec![
            errored(1, 503, "z-last-alphabetically"),
            errored(2, 500, "a-first-alphabetically"),
            errored(3, 503, "z-last-alphabetically"),
        ];
        let errors = group_record_errors(&records);
        assert_eq!(errors.len(), 2);
        assert_eq!(
            (errors[0].code, errors[0].count),
            (Some(503), 2),
            "the 503 group was seen first and keeps its slot (with the summed count)"
        );
        assert_eq!(
            (errors[1].code, errors[1].count),
            (Some(500), 1),
            "the 500 group follows in first-seen order, not sorted order"
        );
    }

    /// The terminal carrier groups errors per phase with the same population,
    /// identity, and redacted first-seen projection as the report path, and
    /// yields identical groups from the full retained set and the fold path's
    /// errored-only retention — warmup phases included.
    #[test]
    fn terminal_phase_error_groups_are_retention_invariant_across_phases() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let errored = |uuid: u128,
                       phase_index: usize,
                       end_ns: i64,
                       ordinal: usize,
                       code: u16,
                       message: &str| {
            let mut ingest = RecordIngest::minimal(
                1_000_000,
                end_ns,
                if phase_index == 0 {
                    Phase::Warmup
                } else {
                    Phase::Profiling
                },
            );
            ingest.request_index = Some(ordinal);
            ingest.global_dispatch_index = Some(ordinal);
            ingest.phase_index = Some(phase_index);
            ingest.errored = true;
            ingest.error_details = Some(ErrorDetails::http(code, message));
            CapturedRecord {
                uuid: Uuid::from_u128(uuid),
                x_correlation_id: format!("session-{uuid}"),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            }
        };
        let mut clean_ingest = RecordIngest::minimal(500_000, 1_500_000, Phase::Profiling);
        clean_ingest.phase_index = Some(1);
        let clean = CapturedRecord {
            uuid: Uuid::from_u128(99),
            x_correlation_id: "session-99".to_owned(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: clean_ingest,
        };
        let full = vec![
            errored(1, 0, 2_000_000, 0, 503, "warmup-fail"),
            clean,
            errored(2, 1, 3_000_000, 1, 500, "profiling-fail"),
            errored(3, 1, 4_000_000, 2, 500, "profiling-fail"),
        ];
        // The fold path retains exactly the errored/cancelled population.
        let folded: Vec<_> = full
            .iter()
            .filter(|captured| captured.ingest.errored || captured.ingest.canceled)
            .cloned()
            .collect();

        for records in [&full, &folded] {
            let groups = terminal_phase_error_groups(records).unwrap();
            assert_eq!(
                groups.len(),
                2,
                "warmup and profiling groups, no clean record"
            );
            assert_eq!(groups[0].phase_index, 0);
            assert_eq!(groups[0].code, Some(503));
            assert_eq!(groups[0].count, 1);
            assert_eq!(groups[1].phase_index, 1);
            assert_eq!(groups[1].code, Some(500));
            assert_eq!(groups[1].count, 2);
            assert_eq!(groups[1].representative_end_ns, 3_000_000);
            assert_eq!(groups[1].representative_global_dispatch_index, Some(1));
            assert_eq!(groups[1].representative_uuid, Uuid::from_u128(2));
        }
    }

    /// First-seen means COMPLETION order, not slice (dispatch) order. The
    /// retained capture path drains records in dispatch order while the fold
    /// path observes completion order; sorting by
    /// `(end_ns, global_dispatch_index, uuid)` before grouping makes the
    /// artifact bytes identical under either retention mode.
    #[test]
    fn group_record_errors_orders_groups_by_completion_not_dispatch() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let errored = |uuid: u128, request_index: usize, end_ns: i64, code: u16, message: &str| {
            let mut ingest = RecordIngest::minimal(1_000_000, end_ns, Phase::Profiling);
            ingest.request_index = Some(request_index);
            ingest.errored = true;
            ingest.error_details = Some(ErrorDetails::http(code, message));
            CapturedRecord {
                uuid: Uuid::from_u128(uuid),
                x_correlation_id: format!("session-{uuid}"),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            }
        };
        // Dispatch order (request_index 0,1,2) is 503-then-500; completion
        // order (end_ns) is 500-then-503 — the 500 finished first.
        let dispatch_order = vec![
            errored(1, 0, 3_000_000, 503, "slow-unavailable"),
            errored(2, 1, 2_000_000, 500, "fast-internal"),
            errored(3, 2, 4_000_000, 503, "slow-unavailable"),
        ];
        // The retained path hands the same records over in completion order.
        let mut completion_order_slice = dispatch_order.clone();
        completion_order_slice.sort_by_key(|captured| captured.ingest.end_ns);

        for records in [&dispatch_order, &completion_order_slice] {
            let errors = group_record_errors(records);
            assert_eq!(
                errors
                    .iter()
                    .map(|error| (error.code, error.count))
                    .collect::<Vec<_>>(),
                vec![(Some(500), 1), (Some(503), 2)],
                "group order follows completion, not the input slice order"
            );
            let mut phase_records = records.clone();
            for captured in &mut phase_records {
                captured.ingest.phase_index = Some(0);
            }
            let by_phase = group_record_errors_by_phase(&phase_records);
            assert_eq!(
                by_phase[&0]
                    .iter()
                    .map(|error| (error.code, error.count))
                    .collect::<Vec<_>>(),
                vec![(Some(500), 1), (Some(503), 2)],
                "per-phase order also follows completion, not dispatch"
            );
        }
    }

    /// An equal-`end_ns` tie must not order differently across retention modes.
    /// A fold-and-drop shard renumbers `request_index` store-locally while the
    /// retained path keeps the global stamp, so a `request_index` tie key would
    /// flip the grouping between modes; the retention-invariant
    /// `global_dispatch_index` tie key keeps both modes on the same order even
    /// when the uuid order conflicts with dispatch order.
    #[test]
    fn group_record_errors_breaks_completion_ties_retention_invariantly() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let errored = |uuid: u128,
                       request_index: Option<usize>,
                       global_dispatch_index: usize,
                       code: u16,
                       message: &str| {
            let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
            ingest.request_index = request_index;
            ingest.global_dispatch_index = Some(global_dispatch_index);
            ingest.errored = true;
            ingest.error_details = Some(ErrorDetails::http(code, message));
            CapturedRecord {
                uuid: Uuid::from_u128(uuid),
                x_correlation_id: format!("session-{uuid}"),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            }
        };
        // Both records complete at the SAME end_ns. The 500 has the earlier
        // global dispatch ordinal (2) but the LARGER uuid (10); the 503 has
        // the later ordinal (5) and smaller uuid (3) — so a uuid tiebreak and
        // a dispatch tiebreak disagree, and either one must win identically
        // in both views.
        let folded_view = vec![
            // Fold-and-drop shards renumber request_index store-locally: both
            // records are row 0 of their own shard's store.
            errored(10, Some(0), 2, 500, "fast-internal"),
            errored(3, Some(0), 5, 503, "slow-unavailable"),
        ];
        let retained_view = vec![
            // The retained path keeps the global request_index stamp and
            // drains in dispatch order.
            errored(10, Some(2), 2, 500, "fast-internal"),
            errored(3, Some(5), 5, 503, "slow-unavailable"),
        ];
        for records in [&folded_view, &retained_view] {
            let errors = group_record_errors(records);
            assert_eq!(
                errors
                    .iter()
                    .map(|error| (error.code, error.count))
                    .collect::<Vec<_>>(),
                vec![(Some(500), 1), (Some(503), 1)],
                "an equal-end_ns tie must group identically in folded and retained views"
            );
            let mut phase_records = records.clone();
            for captured in &mut phase_records {
                captured.ingest.phase_index = Some(0);
            }
            let by_phase = group_record_errors_by_phase(&phase_records);
            assert_eq!(
                by_phase[&0]
                    .iter()
                    .map(|error| (error.code, error.count))
                    .collect::<Vec<_>>(),
                vec![(Some(500), 1), (Some(503), 1)],
                "per-phase completion ties are retention-invariant too"
            );
        }
    }

    #[test]
    fn phase_errors_preserve_completion_first_cause_and_uuid_fallback() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let mut records = Vec::new();
        for (uuid, phase_index, phase, message, cause) in [
            (4, Some(0), Phase::Warmup, "z-first", "later cause"),
            (
                2,
                Some(1),
                Phase::Profiling,
                "profiling-only",
                "profiling cause",
            ),
            (3, Some(0), Phase::Warmup, "a-second", "second cause"),
            (1, Some(0), Phase::Warmup, "z-first", "first cause"),
            (5, None, Phase::Profiling, "unattributed", "no phase"),
        ] {
            let mut ingest = RecordIngest::minimal(1, 2, phase);
            ingest.phase_index = phase_index;
            // Equal completion times and absent global ordinals fall back to UUID,
            // never the mutable storage row or the concatenated shard slice order.
            ingest.request_index = Some(records.len());
            ingest.errored = true;
            let mut error = ErrorDetails::other(message);
            error.cause = Some(cause.into());
            error.cause_chain = Some(vec![cause.into()]);
            ingest.error_details = Some(error);
            records.push(CapturedRecord {
                uuid: Uuid::from_u128(uuid),
                x_correlation_id: "phase-error-fixture".into(),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            });
        }
        // Skip-path context overflows are excluded just like run-level errors.
        let mut skipped = records[3].clone();
        skipped.uuid = Uuid::nil();
        skipped.ingest.context_overflow_skip = true;
        records.push(skipped);
        let mut prewarm = records[3].clone();
        prewarm.uuid = Uuid::from_u128(6);
        prewarm.ingest.is_prewarm = true;
        records.push(prewarm);
        let mut detail_only = records[3].clone();
        detail_only.uuid = Uuid::from_u128(7);
        detail_only.ingest.errored = false;
        records.push(detail_only);
        for reverse in [false, true] {
            if reverse {
                records.reverse();
            }
            let by_phase = group_record_errors_by_phase(&records);
            let errors = &by_phase[&0];
            assert_eq!(
                errors
                    .iter()
                    .map(|e| e.message.as_str())
                    .collect::<Vec<_>>(),
                ["z-first", "a-second"]
            );
            assert_eq!(errors[0].count, 2);
            assert_eq!(errors[0].cause.as_deref(), Some("first cause"));
            assert_eq!(
                errors[0].cause_chain.as_deref(),
                Some(["first cause".to_owned()].as_slice())
            );
            assert_eq!(by_phase[&1][0].message, "profiling-only");
            assert_eq!(by_phase.len(), 2);
        }
    }

    /// Pins the completion-order rule: absent ordinals precede present ones at
    /// equal completion times.
    #[test]
    fn phase_error_mixed_ordinals_put_absence_before_presence() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        for (absent_uuid, present_uuid) in [(1, 2), (2, 1)] {
            let make = |uuid, ordinal, message| {
                let mut ingest = RecordIngest::minimal(1, 2, Phase::Profiling);
                ingest.phase_index = Some(0);
                ingest.global_dispatch_index = ordinal;
                ingest.errored = true;
                ingest.error_details = Some(ErrorDetails::other(message));
                CapturedRecord {
                    uuid: Uuid::from_u128(uuid),
                    x_correlation_id: "mixed-ordinal".into(),
                    output: CapturedModelOutput::default(),
                    raw: None,
                    ingest,
                }
            };
            let mut records = vec![
                make(absent_uuid, None, "absent"),
                make(present_uuid, Some(0), "present"),
            ];
            for _ in 0..2 {
                let groups = group_record_errors_by_phase(&records);
                assert_eq!(
                    groups[&0]
                        .iter()
                        .map(|e| e.message.as_str())
                        .collect::<Vec<_>>(),
                    ["absent", "present"]
                );
                records.reverse();
            }
        }
    }

    #[test]
    fn run_and_phase_summaries_share_the_terminal_error_population() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let mut ingest = RecordIngest::minimal(1, 2, Phase::Profiling);
        ingest.phase_index = Some(0);
        ingest.errored = true;
        ingest.error_details = Some(ErrorDetails::other("terminal"));
        let terminal = CapturedRecord {
            uuid: Uuid::from_u128(1),
            x_correlation_id: "summary-population".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let mut prewarm = terminal.clone();
        prewarm.uuid = Uuid::from_u128(2);
        prewarm.ingest.is_prewarm = true;
        let mut detail_only = terminal.clone();
        detail_only.uuid = Uuid::from_u128(3);
        detail_only.ingest.errored = false;
        let mut canceled = terminal.clone();
        canceled.uuid = Uuid::from_u128(4);
        canceled.ingest.errored = false;
        canceled.ingest.canceled = true;
        canceled.ingest.error_details = None;
        let records = [terminal, prewarm, detail_only, canceled];
        let run = group_record_errors(&records);
        let phases = group_record_errors_by_phase(&records);
        assert_eq!(
            serde_json::to_value(&run).unwrap(),
            serde_json::to_value(&phases[&0]).unwrap()
        );
        assert_eq!(run.iter().map(|e| e.count).sum::<usize>(), 2);
        assert_eq!(run[1].code, Some(499));
    }

    /// A cancelled record with no raw transport error exports the synthetic
    /// classification without the cause keys, matching the oracle's direct
    /// `ErrorDetails(code=499, type=RequestCancellationError)` construction.
    #[test]
    fn cancelled_record_error_omits_cause_keys() {
        let mut ingest = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
        ingest.canceled = true;
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(31),
            x_correlation_id: "session-31".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let value = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::Full,
        ))
        .unwrap();
        assert_eq!(value["error"]["code"], 499);
        assert!(value["error"].get("cause").is_none());
        assert!(value["error"].get("cause_chain").is_none());
    }

    /// A cancelled request whose end precedes its start (no explicit error) is
    /// outside the timestamp domain, yet cancellation still decides its type:
    /// HTTP 499 `RequestCancellationError`, never a synthesized invalid result.
    #[test]
    fn cancellation_keeps_cancellation_error_over_timestamp_error() {
        let mut ingest = RecordIngest::minimal(1_000_000, 500_000, Phase::Profiling);
        ingest.canceled = true;
        assert!(
            ingest.invalid_timestamp_error().is_some(),
            "the witness must sit outside the timestamp domain"
        );
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(33),
            x_correlation_id: "session-33".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let value = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::Full,
        ))
        .unwrap();
        assert_eq!(value["error"]["code"], 499);
        assert_eq!(value["error"]["type"], "RequestCancellationError");
        let errors = group_record_errors(std::slice::from_ref(&captured));
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].error_type, "RequestCancellationError");
        assert_eq!(errors[0].code, Some(499));
    }

    /// Flag-only cancellations retain their native group without inventing a
    /// reference exception origin.
    #[test]
    fn repeated_cancellation_keeps_native_vocabulary_unmapped() {
        let cancelled = |uuid: u128| {
            let mut ingest = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
            ingest.canceled = true;
            CapturedRecord {
                uuid: Uuid::from_u128(uuid),
                x_correlation_id: format!("session-{uuid}"),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            }
        };
        let records = [cancelled(41), cancelled(42)];
        let errors = group_record_errors(&records);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].count, 2);
        assert_eq!(errors[0].projection_parts.len(), 1);
        assert_eq!(errors[0].projection_parts[0].condition, None);
        assert_eq!(errors[0].error_type, "RequestCancellationError");
        assert_eq!(errors[0].code, Some(499));
        assert_eq!(errors[0].projection_parts[0].count, 2);
    }

    /// A lookalike error whose text mentions cancellation but whose typed kind
    /// is not `Cancelled` never earns the cancellation projection condition.
    #[test]
    fn cancellation_lookalike_without_typed_kind_stays_unmapped() {
        let mut ingest = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
        ingest.errored = true;
        ingest.error_details = Some(aiperf_core::model::exchange::measure::ErrorDetails::http(
            499,
            "client cancelled mid-flight",
        ));
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(43),
            x_correlation_id: "session-43".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let errors = group_record_errors(std::slice::from_ref(&captured));
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].projection_parts.len(), 1);
        assert_eq!(errors[0].projection_parts[0].condition, None);
    }

    /// The selected `agentx-1.0.12` contract omits non-2xx bodies from raw rows
    /// (the pinned oracle's error-record population) while the native contract
    /// retains the captured body; only the responses projection differs.
    #[test]
    fn agentx_selected_raw_row_omits_non_2xx_bodies_while_native_retains() {
        let mut ingest = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
        ingest.errored = true;
        ingest.error_details = Some(aiperf_core::model::exchange::measure::ErrorDetails::http(
            500,
            "upstream exploded".to_owned(),
        ));
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(77),
            x_correlation_id: "session-77".into(),
            output: CapturedModelOutput::default(),
            raw: Some(CapturedHttpExchange {
                request_payload: bytes::Bytes::from_static(b"{}"),
                record: RequestRecord {
                    status: Some(500),
                    end_ns: Some(12),
                    responses: vec![Response::Text(TextResponse {
                        perf_ns: 10,
                        body: bytes::Bytes::from_static(b"upstream exploded"),
                        text: "upstream exploded".into(),
                        content_type: Some("text/plain".into()),
                    })],
                    ..Default::default()
                },
            }),
            ingest,
        };
        let wall_clock = test_outputs_wall_clock();
        let native = raw_record_row_projected(
            &captured,
            None,
            false,
            ProfileArtifactContract::Native,
            &wall_clock,
        );
        assert_eq!(
            native.responses.len(),
            1,
            "native raw rows retain the exact non-2xx body"
        );
        let selected = raw_record_row_projected(
            &captured,
            None,
            false,
            ProfileArtifactContract::AgentX1_0_12,
            &wall_clock,
        );
        assert!(
            selected.responses.is_empty(),
            "selected agentx-1.0.12 raw rows omit non-2xx bodies"
        );
        assert!(
            selected.error.is_some(),
            "the classified error still projects into the row"
        );
        assert_eq!(
            native.metadata.request_end_ns, selected.metadata.request_end_ns,
            "body omission never moves the projected request end"
        );
        let directory = tempfile::tempdir().unwrap();
        for contract in [
            ProfileArtifactContract::Native,
            ProfileArtifactContract::AgentX1_0_12,
        ] {
            let mut streamed = Vec::new();
            write_raw_record_jsonl_row(&mut streamed, &captured, contract, &wall_clock).unwrap();
            let path = directory
                .path()
                .join(format!("{}.jsonl", contract.as_str()));
            write_raw_records_jsonl(
                &path,
                std::slice::from_ref(&captured),
                contract,
                &wall_clock,
            )
            .unwrap();
            assert_eq!(std::fs::read(path).unwrap(), streamed);
            let row: Value = serde_json::from_slice(&streamed).unwrap();
            assert_eq!(row["status"], 500);
            assert_eq!(row["error"]["message"], "upstream exploded");
            assert_eq!(
                row["responses"].as_array().unwrap().len(),
                usize::from(contract.is_native())
            );
        }
        let mut suite = Vec::new();
        write_suite_raw_record_jsonl_row(&mut suite, &captured, &wall_clock).unwrap();
        let suite: Value = serde_json::from_slice(&suite).unwrap();
        assert_eq!(suite["responses"].as_array().unwrap().len(), 1);
        assert_eq!(captured.raw.as_ref().unwrap().record.responses.len(), 1);

        captured.ingest.error_details =
            Some(aiperf_core::model::exchange::measure::ErrorDetails::other(
                "response content parsing produced no supported response content",
            ));
        for status in [Some(200), None] {
            captured.raw.as_mut().unwrap().record.status = status;
            let selected = raw_record_row_projected(
                &captured,
                None,
                false,
                ProfileArtifactContract::AgentX1_0_12,
                &wall_clock,
            );
            assert_eq!(selected.responses.len(), 1, "status {status:?}");
            assert!(selected.error.is_some());
        }
    }

    #[test]
    fn content_failure_details_survive_capture_and_missing_details_do_not_invent_stage() {
        let message = "response content parsing produced no supported response content";
        let mut ingest = RecordIngest::minimal(2, 12, Phase::Profiling);
        ingest.errored = true;
        ingest.error_details = Some(aiperf_core::model::exchange::measure::ErrorDetails::other(
            message,
        ));
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(2291),
            x_correlation_id: "parse-miss".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        for retained in [false, true] {
            captured.raw = retained.then(|| CapturedHttpExchange {
                request_payload: bytes::Bytes::from_static(b"{}"),
                record: RequestRecord {
                    status: Some(200),
                    end_ns: Some(12),
                    responses: vec![Response::Text(TextResponse {
                        perf_ns: 10,
                        body: bytes::Bytes::from_static(b"{}"),
                        text: "{}".into(),
                        content_type: Some("application/json".into()),
                    })],
                    ..Default::default()
                },
            });
            for expected in [message, GENERIC_REQUEST_FAILURE_MESSAGE] {
                let standard = serde_json::to_value(record_row(
                    &captured,
                    &MetricsConfig::default(),
                    false,
                    &OutputsWallClock::Virtual,
                    RecordErrorProjection::Full,
                ))
                .unwrap();
                let raw = serde_json::to_value(raw_record_row(&captured, None)).unwrap();
                assert_eq!(standard["error"]["message"], expected);
                assert_eq!(raw["error"]["message"], expected);
                assert_eq!(
                    group_record_errors(std::slice::from_ref(&captured))[0].message,
                    expected
                );
                let mut distributed = MetricsAccumulator::new();
                distributed.process_record(&captured.ingest);
                assert_eq!(
                    distributed.error_summary().keys().next().unwrap().2,
                    expected
                );
                captured.ingest.error_details = None;
            }
            captured.ingest.error_details = Some(
                aiperf_core::model::exchange::measure::ErrorDetails::other(message),
            );
        }
    }

    #[test]
    fn record_error_prefers_and_redacts_ingest_detail_over_raw_detail() {
        let error = aiperf_core::model::exchange::measure::ErrorDetails::http(
            401,
            concat!(
                "authentication rejected //private-user:private-credential'tail@host.test/http://other.test?next=https://other.test&opaque='private-query with quoted-query-tail' ",
                "https://split-user:private-prefix\nsplit-secret@host.test/v1 ",
                "?opaque='private-query\nmultiline-query-tail' ",
                "password=\"prefix\\\" escaped-secret-tail\" ",
                "Cookie: first=cookie-secret-a; second=cookie-secret-b\n",
                "Host: host.test",
            ),
        )
        .caused_by("cause-type", "//host.test/v1?opaque=private-cause");
        let expected = error.clone().into_redacted();
        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.errored = true;
        ingest.error_details = Some(error);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(401),
            x_correlation_id: "session-401".into(),
            output: CapturedModelOutput::default(),
            raw: Some(CapturedHttpExchange {
                request_payload: b"private-payload".to_vec().into(),
                record: RequestRecord {
                    error: Some(aiperf_core::model::exchange::measure::ErrorDetails::http(
                        503,
                        "raw detail",
                    )),
                    ..RequestRecord::default()
                },
            }),
            ingest,
        };
        let value = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::Full,
        ))
        .unwrap();
        assert_eq!(value["error"]["code"], 401);
        assert_eq!(value["error"]["message"], expected.message);
        assert_eq!(value["error"]["cause"], expected.cause.unwrap());
        let groups = group_record_errors(std::slice::from_ref(&captured));
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].code, Some(401));
        assert_eq!(groups[0].message, expected.message);
        let serialized = serde_json::to_string(&value).unwrap();
        for secret in [
            "private-user",
            "private-credential",
            "private-query",
            "quoted-query-tail",
            "'tail",
            "private-cause",
            "private-payload",
            "split-user",
            "private-prefix",
            "split-secret",
            "multiline-query-tail",
            "escaped-secret-tail",
            "cookie-secret-a",
            "cookie-secret-b",
        ] {
            assert!(!serialized.contains(secret));
        }
    }

    #[test]
    fn eval_run_record_row_preserves_native_content_failure_kind() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        for error in [
            ErrorDetails::content_parse_miss(),
            ErrorDetails::invalid_inference_result(0),
            ErrorDetails::invalid_inference_result(1),
        ] {
            let mut ingest = RecordIngest::minimal(2, 12, Phase::Profiling);
            ingest.errored = true;
            ingest.error_details = Some(error);
            let captured = CapturedRecord {
                uuid: Uuid::from_u128(2799),
                x_correlation_id: "content-failure".into(),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            };
            let mut bytes = Vec::new();
            write_suite_record_jsonl_row(
                &mut bytes,
                &captured,
                &MetricsConfig::default(),
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
            assert_eq!(bytes.last(), Some(&b'\n'));
            let row: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(row["error"]["type"], "InvalidInferenceResultError");
            assert_eq!(
                row["error"]["message"],
                "response produced no valid inference result"
            );
            assert!(row["error"].get("code").is_none());
            assert!(row["error"].get("cause").is_none());
            assert!(row["error"].get("cause_chain").is_none());
        }
    }

    #[test]
    fn eval_run_record_row_keeps_other_transport_and_missing_detail_fallbacks() {
        use aiperf_core::model::exchange::measure::ErrorDetails;

        let mut other = ErrorDetails::other("untrusted diagnostic");
        other.report_type_override = Some(
            aiperf_core::model::exchange::measure::error::ReportTypeOverride::Endpoint(
                "InvalidInferenceResultError".to_owned(),
            ),
        );
        for (details, expected_type, expected_message) in [
            (
                Some(other),
                "TransportError",
                GENERIC_TRANSPORT_FAILURE_MESSAGE,
            ),
            (None, "NativeRequestError", GENERIC_REQUEST_FAILURE_MESSAGE),
        ] {
            let mut ingest = RecordIngest::minimal(2, 12, Phase::Profiling);
            ingest.errored = true;
            ingest.error_details = details;
            let captured = CapturedRecord {
                uuid: Uuid::from_u128(2799),
                x_correlation_id: "failed".into(),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            };
            let mut bytes = Vec::new();
            write_suite_record_jsonl_row(
                &mut bytes,
                &captured,
                &MetricsConfig::default(),
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
            let row: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(row["error"]["type"], expected_type);
            assert_eq!(row["error"]["message"], expected_message);
            assert!(
                !String::from_utf8(bytes)
                    .unwrap()
                    .contains("untrusted diagnostic")
            );
        }
    }

    /// Suite-owned artifacts never carry the provider's free-form error text:
    /// the typed classification (code and stable type) survives, the message
    /// projects as the generic native-transport failure text, and the cause
    /// chain is omitted. Secret-free provider bodies are still withheld —
    /// redaction cannot neutralize arbitrary endpoint-controlled content.
    #[test]
    fn eval_run_record_row_withholds_transport_error_text() {
        let error = aiperf_core::model::exchange::measure::ErrorDetails::http(
            503,
            "{\"error\":\"secret-free-provider-body\"}",
        )
        .caused_by("cause-type", "transport internals");
        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.errored = true;
        ingest.error_details = Some(error);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(503),
            x_correlation_id: "session-503".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let value = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::EvalRunTypedOnly,
        ))
        .unwrap();
        assert_eq!(value["error"]["code"], 503);
        assert_eq!(value["error"]["type"], "HttpError");
        assert_eq!(value["error"]["message"], GENERIC_TRANSPORT_FAILURE_MESSAGE);
        assert!(value["error"].get("cause").is_none());
        assert!(value["error"].get("cause_chain").is_none());
        let serialized = serde_json::to_string(&value).unwrap();
        assert!(!serialized.contains("secret-free-provider-body"));
        assert!(!serialized.contains("transport internals"));
        // The full profile projection of the same record keeps the full detail.
        let full = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::Full,
        ))
        .unwrap();
        assert_eq!(
            full["error"]["message"],
            "{\"error\":\"secret-free-provider-body\"}"
        );
        assert_eq!(full["error"]["cause"], "cause-type('transport internals')");
    }

    /// An AWS eventstream `error`/`exception` frame's `:exception-type`/
    /// `:error-code` label is arbitrary endpoint-controlled text carried as
    /// `report_type_override` (core `transport_http_wire`'s `aws_eventstream.rs`
    /// `error_from_frame` -> `aws_error` -> `ErrorDetails::aws_eventstream`).
    /// The suite projection withholds it and exports only the deterministic
    /// kind name; the profile projection keeps the provider label so the
    /// error table groups distinct server-side failures.
    #[test]
    fn eval_run_record_row_withholds_provider_report_type_override() {
        let error = aiperf_core::model::exchange::measure::ErrorDetails::aws_eventstream(
            "AwsEventStreamError('AWS eventstream exception (ThrottlingException): Rate exceeded')",
            Some("ThrottlingException"),
        );
        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.errored = true;
        ingest.error_details = Some(error);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(906),
            x_correlation_id: "session-906".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let value = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::EvalRunTypedOnly,
        ))
        .unwrap();
        assert_eq!(value["error"]["type"], "AwsEventStreamError");
        assert_eq!(value["error"]["message"], GENERIC_TRANSPORT_FAILURE_MESSAGE);
        assert!(value["error"].get("code").is_none());
        assert!(value["error"].get("cause").is_none());
        assert!(value["error"].get("cause_chain").is_none());
        let serialized = serde_json::to_string(&value).unwrap();
        assert!(!serialized.contains("ThrottlingException"));
        // The full profile projection of the same record keeps the provider
        // label and message.
        let full = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::Full,
        ))
        .unwrap();
        assert_eq!(full["error"]["type"], "ThrottlingException");
        assert!(
            full["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Rate exceeded")
        );
    }

    /// The fixed cancellation and generic-failure messages are already
    /// endpoint-independent, so the suite projection keeps them verbatim
    /// rather than degrading a 499 cancellation to the transport-failure text.
    #[test]
    fn eval_run_record_row_keeps_cancellation_classification() {
        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.canceled = true;
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(499),
            x_correlation_id: "session-499".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let value = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::EvalRunTypedOnly,
        ))
        .unwrap();
        assert_eq!(value["error"]["code"], 499);
        assert_eq!(value["error"]["type"], "RequestCancellationError");
        assert_eq!(
            value["error"]["message"],
            "request was cancelled by benchmark policy"
        );
    }

    /// A transport-backed cancellation carries `ErrorDetails::cancelled`
    /// (e.g. a phase-stop abort raised by the transport) whose message is
    /// free-form transport text.
    /// The suite row must keep the 499/RequestCancellationError
    /// classification with the fixed deterministic cancellation message —
    /// never the provider/transport text and never the generic failure
    /// wording; the profile projection keeps the transport's message.
    #[test]
    fn eval_run_record_row_keeps_detailed_cancellation_classification() {
        let error = aiperf_core::model::exchange::measure::ErrorDetails::cancelled(
            "model listener exchange aborted at phase stop",
        );
        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.canceled = true;
        ingest.error_details = Some(error);
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(498),
            x_correlation_id: "session-498".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };
        let value = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::EvalRunTypedOnly,
        ))
        .unwrap();
        assert_eq!(value["error"]["code"], 499);
        assert_eq!(value["error"]["type"], "RequestCancellationError");
        assert_eq!(value["error"]["message"], CANCELLED_BY_POLICY_MESSAGE);
        assert!(value["error"].get("cause").is_none());
        assert!(value["error"].get("cause_chain").is_none());
        let serialized = serde_json::to_string(&value).unwrap();
        assert!(!serialized.contains("phase stop"));
        // The full profile projection keeps the transport's message.
        let full = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::Full,
        ))
        .unwrap();
        assert_eq!(
            full["error"]["message"],
            "model listener exchange aborted at phase stop"
        );
    }

    /// Raw-record error projection: oracle-shaped cause fields.
    ///
    /// A wrapped transport error exports `cause` and a two-element
    /// `cause_chain` ([self type, cause type]); a direct HTTP status error and
    /// the SSE `event: error` path match the oracle's constructions — the HTTP
    /// error omits both keys, the SSE error carries the single-element
    /// `["SSEResponseError"]` chain with no `cause`.
    #[test]
    fn raw_jsonl_error_projects_oracle_shaped_cause_chain() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export_raw.jsonl");
        let captured =
            |id: u128, error: aiperf_core::model::exchange::measure::ErrorDetails| CapturedRecord {
                uuid: Uuid::from_u128(id),
                x_correlation_id: format!("session-{id}"),
                output: CapturedModelOutput::default(),
                raw: Some(CapturedHttpExchange {
                    request_payload: br#"{"model":"m"}"#.to_vec().into(),
                    record: RequestRecord {
                        start_ns: 2_000_000,
                        end_ns: Some(12_000_000),
                        error: Some(error),
                        ..RequestRecord::default()
                    },
                }),
                ingest: RecordIngest::minimal(2_000_000, 12_000_000, Phase::Profiling),
            };
        let records = vec![
            captured(
                1,
                aiperf_core::model::exchange::measure::ErrorDetails::other(
                    "send: connection reset",
                )
                .caused_by("hyper::Error", "connection reset by peer"),
            ),
            captured(
                2,
                aiperf_core::model::exchange::measure::ErrorDetails::http(
                    503,
                    "service unavailable",
                ),
            ),
            captured(
                3,
                aiperf_core::model::exchange::measure::ErrorDetails::sse(
                    "Error occurred in SSE response: boom",
                ),
            ),
        ];
        write_raw_records_jsonl(
            &path,
            &records,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        let bytes = std::fs::read(&path).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let rows: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 3);

        let wrapped = &rows[0]["error"];
        assert_eq!(wrapped["type"], "TransportError");
        assert_eq!(wrapped["cause"], "hyper::Error('connection reset by peer')");
        assert_eq!(
            wrapped["cause_chain"],
            json!(["TransportError", "hyper::Error"])
        );

        let http = &rows[1]["error"];
        assert_eq!(http["code"], 503);
        assert_eq!(http["type"], "HttpError");
        assert!(http.get("cause").is_none());
        assert!(http.get("cause_chain").is_none());

        let sse = &rows[2]["error"];
        assert_eq!(sse["code"], 502);
        assert_eq!(sse["type"], "SSEResponseError");
        assert!(sse.get("cause").is_none());
        assert_eq!(sse["cause_chain"], json!(["SSEResponseError"]));
    }

    #[test]
    fn raw_jsonl_labels_retention_omission_separately_from_no_exchange() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("raw.jsonl");
        let mut omitted = CapturedRecord {
            uuid: Uuid::from_u128(42),
            x_correlation_id: "omitted".into(),
            output: CapturedModelOutput::default(),
            raw: Some(CapturedHttpExchange {
                request_payload: bytes::Bytes::new(),
                record: RequestRecord {
                    raw_omitted_due_to_resource_limit: true,
                    status: Some(200),
                    ..RequestRecord::default()
                },
            }),
            ingest: RecordIngest::minimal(0, 1, Phase::Profiling),
        };
        let mut absent = omitted.clone();
        absent.uuid = Uuid::from_u128(43);
        absent.raw = None;
        write_raw_records_jsonl(
            &path,
            &[omitted.clone(), absent],
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let rows: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0]["payload_omission_reason"],
            "raw_capture_resource_exhausted"
        );
        assert_eq!(rows[0]["status"], 200);
        assert!(rows[0].get("payload").is_none());
        assert!(rows[1].get("payload").is_none());
        assert!(rows[1].get("payload_omission_reason").is_none());

        // Both empty and malformed unlabelled captures remain invalid JSON.
        let raw = omitted.raw.as_mut().unwrap();
        raw.record.raw_omitted_due_to_resource_limit = false;
        for payload in [b"".as_slice(), b"not-json".as_slice()] {
            omitted.raw.as_mut().unwrap().request_payload = bytes::Bytes::copy_from_slice(payload);
            let mut bytes = Vec::new();
            assert!(
                write_raw_record_jsonl_row(
                    &mut bytes,
                    &omitted,
                    ProfileArtifactContract::Native,
                    &OutputsWallClock::Virtual,
                )
                .is_err()
            );
            assert!(
                bytes.is_empty(),
                "invalid rows must not be partially written"
            );
        }
        // An omission marker cannot legitimize a malformed nonempty payload.
        omitted
            .raw
            .as_mut()
            .unwrap()
            .record
            .raw_omitted_due_to_resource_limit = true;
        assert!(
            write_raw_record_jsonl_row(
                &mut Vec::new(),
                &omitted,
                ProfileArtifactContract::Native,
                &OutputsWallClock::Virtual,
            )
            .is_err()
        );
    }

    /// `cancelled_by_plan` is present only on planned-abort rows and answers
    /// whether the client cancellation actually fired: `true` for the abort in
    /// the shape the HTTP boundary settles it (a `Failed` 499 with a
    /// transport-observed cancellation instant), `false` for an attempt that
    /// was meant to abort but completed, and absent on every other agent row.
    #[test]
    fn cancelled_by_plan_projects_fired_unfired_and_absent() {
        let row = |expected_effect: &str, configure: &dyn Fn(&mut RecordIngest)| {
            let mut ingest = RecordIngest::minimal(2_000_000, 12_000_000, Phase::Profiling);
            ingest.agent = Some(Box::new(
                aiperf_core::model::metrics::ingest::AgentRecordFields {
                    request_class: Some("compaction".into()),
                    compaction_operation_id: Some("op-1".into()),
                    compaction_attempt: Some(1),
                    compaction_expected_effect: Some(expected_effect.into()),
                    ..aiperf_core::model::metrics::ingest::AgentRecordFields::default()
                },
            ));
            configure(&mut ingest);
            let captured = CapturedRecord {
                uuid: Uuid::from_u128(43),
                x_correlation_id: "session-43".into(),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            };
            serde_json::to_value(record_row(
                &captured,
                &MetricsConfig::default(),
                false,
                &OutputsWallClock::Virtual,
                RecordErrorProjection::Full,
            ))
            .unwrap()
        };

        let fired = row("no_mutation_aborted", &|ingest| {
            ingest.errored = true;
            ingest.cancellation_observed_ns = Some(7_000_000);
        });
        assert_eq!(fired["metadata"]["cancelled_by_plan"], json!(true));

        // The attempt was planned to abort, but the response completed before
        // the deadline: the row says so rather than omitting the column.
        let unfired = row("no_mutation_aborted", &|_| {});
        assert_eq!(unfired["metadata"]["cancelled_by_plan"], json!(false));
        assert_eq!(
            unfired["metadata"]["compaction_expected_effect"],
            json!("no_mutation_aborted")
        );

        let apply_once = row("apply_once", &|_| {});
        assert!(
            apply_once["metadata"].get("cancelled_by_plan").is_none(),
            "a non-abort attempt carries no cancelled_by_plan column: {apply_once}"
        );
    }

    /// The records-side `error` object carries the same cause fields as the
    /// raw export, sourced from the retained transport error.
    #[test]
    fn record_row_error_carries_cause_chain_from_raw_transport_error() {
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(41),
            x_correlation_id: "session-41".into(),
            output: CapturedModelOutput::default(),
            raw: Some(CapturedHttpExchange {
                request_payload: bytes::Bytes::new(),
                record: RequestRecord {
                    start_ns: 2_000_000,
                    end_ns: Some(12_000_000),
                    error: Some(
                        aiperf_core::model::exchange::measure::ErrorDetails::other(
                            "dns: no such host",
                        )
                        .caused_by("std::io::Error", "failed to lookup address"),
                    ),
                    ..RequestRecord::default()
                },
            }),
            ingest: {
                let mut ingest = RecordIngest::minimal(2_000_000, 12_000_000, Phase::Profiling);
                ingest.errored = true;
                ingest
            },
        };
        let value = serde_json::to_value(record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::Full,
        ))
        .unwrap();
        assert_eq!(value["error"]["type"], "TransportError");
        assert_eq!(
            value["error"]["cause"],
            "std::io::Error('failed to lookup address')"
        );
        assert_eq!(
            value["error"]["cause_chain"],
            json!(["TransportError", "std::io::Error"])
        );
    }

    #[test]
    fn records_jsonl_exports_good_request_count_zero_and_one() {
        let config = MetricsConfig {
            slos: vec![
                aiperf_core::model::metrics::accumulator::SloThreshold::native(
                    MetricTagId::RequestLatency,
                    150.0,
                ),
            ],
            ..MetricsConfig::default()
        };
        let records: Vec<_> = [100_i64, 200]
            .into_iter()
            .enumerate()
            .map(|(index, end_ns)| {
                let mut ingest = RecordIngest::minimal(0, end_ns, Phase::Profiling);
                ingest.last_content_ns = Some(end_ns);
                ingest.session_num = index as u64;
                CapturedRecord {
                    uuid: Uuid::from_u128(index as u128 + 1),
                    x_correlation_id: format!("goodput-{index}"),
                    output: CapturedModelOutput::default(),
                    raw: None,
                    ingest,
                }
            })
            .collect();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("records.jsonl");
        write_records_jsonl(&path, &records, &config, false, &OutputsWallClock::Virtual).unwrap();

        let rows: Vec<Value> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["metrics"]["good_request_count"]["value"], 1);
        assert_eq!(rows[1]["metrics"]["good_request_count"]["value"], 0);

        // CSV and Parquet project the same per-record value as JSONL.
        let csv_path = directory.path().join("records.csv");
        write_records_csv(&csv_path, &records, &config, false).unwrap();
        let csv = std::fs::read_to_string(csv_path).unwrap();
        let mut lines = csv.lines();
        let header: Vec<&str> = lines.next().unwrap().split(',').collect();
        let column = header
            .iter()
            .position(|name| *name == "Good Request Count")
            .expect("SLO runs carry a good-request CSV column");
        let csv_values: Vec<f64> = lines
            .map(|line| line.split(',').nth(column).unwrap().parse().unwrap())
            .collect();
        assert_eq!(csv_values, [1.0, 0.0]);

        let parquet_path = directory.path().join("profile_export.parquet");
        write_records_parquet(
            &parquet_path,
            &records,
            &config,
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let batch = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
            std::fs::File::open(&parquet_path).unwrap(),
        )
        .unwrap()
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
        let parquet_values = batch
            .column_by_name("good_request_count")
            .expect("SLO runs carry a good-request Parquet column")
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(parquet_values, [1.0, 0.0]);

        // Without SLOs the metric is absent from every column set.
        let no_slos = MetricsConfig::default();
        assert!(
            !aiperf_core::model::metrics::record_metric_columns(
                aiperf_core::model::metrics::RecordMetricPolicy::of(&no_slos)
            )
            .iter()
            .any(|column| column.tag == "good_request_count")
        );
    }

    #[test]
    fn prewarm_record_surfaces_is_prewarm_in_jsonl_csv_and_parquet_metadata() {
        let mut ingest = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
        ingest.tokens.input = Some(128);
        ingest.is_prewarm = true;
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(4),
            x_correlation_id: "session-4".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        };

        // JSONL metadata projection
        let row = record_row(
            &captured,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
            RecordErrorProjection::Full,
        );
        let value = serde_json::to_value(&row).unwrap();
        assert_eq!(value["metadata"]["is_prewarm"], true);

        // Raw JSONL metadata projection
        let raw_row_values = [serde_json::to_value(raw_record_row(&captured, None)).unwrap()];
        let raw_value = &raw_row_values[0];
        assert_eq!(raw_value["metadata"]["is_prewarm"], true);

        // Parquet projection (gated on the same feature as the function)
        {
            let parquet = per_record_parquet_row(
                &captured,
                &MetricsConfig::default(),
                false,
                &OutputsWallClock::Virtual,
            );
            assert!(parquet.is_prewarm);
        }

        // CSV column list includes is_prewarm
        assert!(CSV_METADATA_COLUMNS.contains(&"is_prewarm"));
    }

    /// Python's raw and `outputs.json` writers are worker-side observers that
    /// never check `context_overflow_skip`, so a skipped overflow keeps its raw
    /// row (flag in metadata, after the cancellation fields) while the
    /// records-side JSONL/CSV and the error summary drop it.
    #[test]
    fn context_overflow_skip_stays_raw_but_leaves_records_side_artifacts() {
        let captured = |id: u128, skip: bool| {
            let mut ingest = RecordIngest::minimal(1_000_000, 5_000_000, Phase::Profiling);
            ingest.errored = true;
            ingest.context_overflow = skip;
            ingest.context_overflow_skip = skip;
            CapturedRecord {
                uuid: Uuid::from_u128(id),
                x_correlation_id: format!("session-{id}"),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            }
        };
        let records = [captured(1, true), captured(2, false)];

        let raw = serde_json::to_string(&raw_record_row(&records[0], None)).unwrap();
        let value: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(value["metadata"]["context_overflow_skip"], true);
        assert!(
            raw.find("\"was_cancelled\"").unwrap() < raw.find("\"context_overflow_skip\"").unwrap()
                && raw.find("\"context_overflow_skip\"").unwrap()
                    < raw.find("\"agent_depth\"").unwrap(),
            "{raw}"
        );
        let plain = serde_json::to_value(raw_record_row(&records[1], None)).unwrap();
        assert_eq!(plain["metadata"]["context_overflow_skip"], false);

        let directory = tempfile::tempdir().unwrap();
        let jsonl = directory.path().join("records.jsonl");
        write_records_jsonl(
            &jsonl,
            &records,
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let rows = std::fs::read_to_string(&jsonl).unwrap();
        assert_eq!(rows.lines().count(), 1);
        assert!(rows.contains("session-2") && !rows.contains("session-1"));
        let raw_path = directory.path().join("raw.jsonl");
        write_raw_records_jsonl(
            &raw_path,
            &records,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(&raw_path).unwrap().lines().count(),
            2
        );
        let csv = directory.path().join("records.csv");
        write_records_csv(&csv, &records, &MetricsConfig::default(), false).unwrap();
        let csv = std::fs::read_to_string(&csv).unwrap();
        assert!(
            csv.contains("session-2") && !csv.contains("session-1"),
            "{csv}"
        );

        let errors = group_record_errors(&records);
        assert_eq!(errors.iter().map(|error| error.count).sum::<usize>(), 1);
    }

    #[test]
    fn outputs_json_end_follows_last_response_without_changing_metrics_or_terminal() {
        let epoch = 1_700_000_000_000_000_000_i64;
        let anchor = UtcMonotonicAnchor::new(epoch, 0, 0).unwrap();
        let wall_clock = OutputsWallClock::at_run_origin(&anchor, 0).unwrap();
        let config = MetricsConfig::default();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("outputs.json");
        let mut mismatches = Vec::new();

        // Start 1 ms, content 8 ms, last raw response 12 ms, terminal 20 ms.
        // Raw response timing is an offset; content and terminal are run-relative.
        for (name, phase, canceled, content, response_offset, expected_end) in [
            (
                "last_raw_response",
                Phase::Profiling,
                false,
                Some(8_000_000),
                Some(11_000_000),
                12_000_000,
            ),
            (
                "content_fallback",
                Phase::Warmup,
                false,
                Some(8_000_000),
                None,
                8_000_000,
            ),
            (
                "no_response",
                Phase::Profiling,
                false,
                None,
                None,
                20_000_000,
            ),
            (
                "cancel_after_response",
                Phase::Profiling,
                true,
                Some(8_000_000),
                Some(11_000_000),
                12_000_000,
            ),
            (
                "cancel_before_response",
                Phase::Warmup,
                true,
                None,
                None,
                20_000_000,
            ),
            (
                "response_offset_overflow",
                Phase::Profiling,
                false,
                Some(8_000_000),
                Some(i64::MAX),
                8_000_000,
            ),
        ] {
            let mut ingest = RecordIngest::minimal(1_000_000, 20_000_000, phase);
            ingest.first_token_ns = content.map(|_| 5_000_000);
            ingest.last_content_ns = content;
            ingest.http.last_response_ns = response_offset;
            ingest.canceled = canceled;
            ingest.errored = content.is_none() && !canceled;
            ingest.tokens.output = Some(3);
            ingest.tokens.requested_output = Some(3);
            let captured = CapturedRecord {
                uuid: Uuid::from_u128(9),
                x_correlation_id: name.into(),
                output: if content.is_some() {
                    CapturedModelOutput::from_parts("answer", None)
                } else {
                    CapturedModelOutput::default()
                },
                raw: None,
                ingest,
            };
            let expected_wall_end = epoch + expected_end;
            assert_eq!(
                request_end_wall_ns(&captured.ingest, &wall_clock),
                Some(expected_wall_end),
                "{name}: fixed helper contract"
            );
            let record = record_json_value(&captured, &config, false, &wall_clock).unwrap();
            assert_eq!(record["metadata"]["request_end_ns"], expected_wall_end);

            write_outputs_json(&path, std::slice::from_ref(&captured), &config, &wall_clock)
                .unwrap();
            let document: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            assert_eq!(document["schema_version"], "1.1");
            let array = if phase == Phase::Warmup {
                "warmup"
            } else {
                "data"
            };
            let row = &document[array][0];
            assert_eq!(row["request_start_ns"], epoch + 1_000_000);
            assert_eq!(row["request_start_monotonic_ns"], 1_000_000);
            assert_eq!(row["request_end_monotonic_ns"], 20_000_000);
            let (stream_phase, entry) =
                outputs_entry_indented(&captured, &config, &wall_clock).unwrap();
            assert_eq!(stream_phase, phase);
            assert_eq!(serde_json::from_str::<Value>(&entry).unwrap(), *row);
            for (tag, value) in row["metrics"].as_object().unwrap() {
                assert_eq!(
                    value.as_f64(),
                    record["metrics"][tag]["value"].as_f64(),
                    "{name}: {tag} remains on its existing metric boundary"
                );
            }
            if canceled {
                assert!(row["metrics"].get("request_latency").is_none(), "{name}");
            } else if content.is_some() {
                assert_eq!(row["metrics"]["request_latency"], 7.0, "{name}");
            }
            if expected_end != 20_000_000 {
                assert_ne!(expected_wall_end, epoch + 20_000_000);
            }
            if row["request_end_ns"].as_i64() != Some(expected_wall_end) {
                mismatches.push((name, row["request_end_ns"].clone(), expected_wall_end));
            }
            let virtual_row =
                serde_json::to_value(output_row(&captured, &config, &OutputsWallClock::Virtual))
                    .unwrap();
            assert!(virtual_row["request_end_ns"].is_null(), "{name}");
            assert_eq!(virtual_row["request_end_monotonic_ns"], 20_000_000);
            assert_eq!(virtual_row["metrics"], row["metrics"]);
        }
        assert!(
            mismatches.is_empty(),
            "outputs epoch end must follow the last-response/content/terminal fallback, not unconditional transport termination: {mismatches:?}"
        );
    }

    /// `outputs_entry_indented` must emit exactly what `serde_json`'s pretty
    /// formatter renders for the same row, shifted right by four spaces on every
    /// line. The streaming lane's bytes are compared against the batch document,
    /// so the custom formatter has to match `to_string_pretty` + re-indent
    /// byte-for-byte.
    #[test]
    fn outputs_entry_indented_matches_pretty_shifted_by_four_spaces() {
        let config = MetricsConfig::default();
        let mut captured = rich_trace_record();
        // An array-valued field exercises the nested array indentation.
        captured.output.output_token_ids = Some(vec![11, 22, 33]);
        for clock in [
            OutputsWallClock::Virtual,
            OutputsWallClock::Anchored(
                UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0).unwrap(),
            ),
        ] {
            let (phase, entry) = outputs_entry_indented(&captured, &config, &clock).unwrap();
            assert_eq!(phase, Phase::Profiling);
            let pretty =
                serde_json::to_string_pretty(&output_row(&captured, &config, &clock)).unwrap();
            let mut expected = String::new();
            for (index, line) in pretty.lines().enumerate() {
                if index > 0 {
                    expected.push('\n');
                }
                expected.push_str("    ");
                expected.push_str(line);
            }
            assert_eq!(entry, expected);
        }
    }

    #[test]
    fn outputs_json_empty_document_preserves_native_phase_arrays() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("outputs.json");
        write_outputs_json(
            &path,
            &[],
            &MetricsConfig::default(),
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(
            document,
            serde_json::json!({"schema_version": "1.1", "data": [], "warmup": []})
        );
    }

    #[test]
    fn outputs_json_fifty_thousand_retain_rows_emit_no_memory_warning() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("outputs.json");
        let records: Vec<_> = (0..50_000_u64)
            .map(|session| {
                let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
                ingest.session_num = session;
                CapturedRecord {
                    uuid: Uuid::from_u128(u128::from(session)),
                    x_correlation_id: format!("session-{session}"),
                    output: CapturedModelOutput::default(),
                    raw: None,
                    ingest,
                }
            })
            .collect();
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            write_outputs_json(
                &path,
                &records,
                &MetricsConfig::default(),
                &OutputsWallClock::Virtual,
            )
        });
        result.unwrap();
        assert!(!logs.contains("sorts"), "{logs}");
        assert!(!logs.contains("held in memory"), "{logs}");
        assert!(!logs.contains("--no-export-outputs-json"), "{logs}");
    }

    /// The native `1.1` document stands in the
    /// documented relationship to the pinned oracle's real
    /// `OutputsJsonExporter` output over equivalent inputs (golden captured by
    /// the live exporter over fragment files, including a corrupt line and a
    /// non-object line that the oracle skips). Same envelope token and key order,
    /// same sorted profiling/warmup partition, exact per-row key vectors with the
    /// native-only fields in their documented positions, oracle allowlist metric
    /// ordering, and equal shared values.
    #[test]
    fn outputs_json_matches_oracle_envelope_and_shared_row_values() {
        let fixture: Value =
            serde_json::from_str(include_str!("golden/oracle_outputs.json.fixture.json")).unwrap();
        assert_eq!(
            fixture["provenance"]["oracle_revision"].as_str().unwrap(),
            "62510dc2b2d86a2d7a07be1a4eacdefb03369f89",
            "the outputs golden was not captured from the pinned oracle"
        );
        let golden_text = include_str!("golden/oracle_outputs.json");
        let golden: Value = serde_json::from_str(golden_text).unwrap();
        assert_eq!(golden["schema_version"], "1.1", "oracle envelope token");

        // Rebuild the fixture's emitted rows. Anchor math mirrors
        // outputs_json_splits_phases_sorted_with_native_schema_and_selected_metrics:
        // epoch = 1.7e18 + raw + 100_000.
        let wall = OutputsWallClock::at_run_origin(
            &UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 400_000, 0).unwrap(),
            500_000,
        )
        .unwrap();
        let capture = |id: u128,
                       session: u64,
                       turn: u32,
                       phase: Phase,
                       has_conversation: bool,
                       start: i64,
                       end: i64,
                       input: Option<u64>,
                       output: Option<u64>,
                       text: &str| {
            let mut ingest = RecordIngest::minimal(start, end, phase);
            ingest.session_num = session;
            ingest.turn_index = turn;
            ingest.conversation_id = has_conversation.then(|| format!("session-{session}"));
            ingest.last_content_ns = Some(end);
            ingest.tokens.input = input;
            ingest.tokens.output = output;
            ingest.tokens.requested_output = output;
            CapturedRecord {
                uuid: Uuid::from_u128(id),
                x_correlation_id: format!("session-{session}"),
                output: CapturedModelOutput::from_parts(text, None),
                raw: None,
                ingest,
            }
        };
        let config = MetricsConfig {
            run_capabilities: MetricsConfig::default()
                .run_capabilities
                .union(aiperf_core::model::metrics::capabilities::Capabilities::TOKENIZES_INPUT),
            ..MetricsConfig::default()
        };
        let records = [
            capture(
                9,
                9,
                0,
                Phase::Warmup,
                true,
                250_000,
                500_000,
                None,
                None,
                "warmup reply",
            ),
            capture(
                2,
                2,
                1,
                Phase::Profiling,
                true,
                2_000_000,
                12_000_000,
                None,
                Some(3),
                "second answer",
            ),
            capture(
                1,
                1,
                0,
                Phase::Profiling,
                true,
                1_000_000,
                5_000_000,
                Some(8),
                Some(4),
                "first answer",
            ),
            capture(
                3,
                3,
                0,
                Phase::Profiling,
                false,
                3_000_000,
                4_000_000,
                None,
                None,
                "third answer",
            ),
            capture(
                18,
                2,
                0,
                Phase::Profiling,
                true,
                2_500_000,
                8_500_000,
                None,
                Some(5),
                "second answer turn zero",
            ),
            capture(
                7,
                7,
                0,
                Phase::Warmup,
                true,
                100_000,
                400_000,
                None,
                None,
                "earlier warmup reply",
            ),
        ];
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("outputs.json");
        write_outputs_json(&path, &records, &config, &wall).unwrap();
        let native_text = std::fs::read_to_string(&path).unwrap();
        let native: Value = serde_json::from_str(&native_text).unwrap();
        let native_text: &str = native_text.as_str();

        // Envelope: identical schema token and key order, no trailing newline
        // on either side.
        for document in [native_text, golden_text] {
            let version = document.find("\"schema_version\"").unwrap();
            let data = document.find("\"data\"").unwrap();
            let warmup = document.find("\"warmup\"").unwrap();
            assert!(version < data && data < warmup, "envelope key order");
            assert!(
                document.contains(OUTPUTS_SCHEMA_VERSION),
                "schema token must match the oracle"
            );
            assert!(document.ends_with('}'), "no trailing newline");
        }
        assert!(
            !golden_text.contains("monotonic"),
            "oracle rows are wall-only"
        );
        assert!(!golden_text.contains("reasoning_text"));

        // Same sorted partition: data sorted by (session_num, turn_index),
        // warmup separated, on both sides.
        // Provenance binding: the committed golden bytes and the committed
        // oracle source manifest must match the digests the capture recorded,
        // so a stale or hand-edited golden fails here rather than comparing
        // against nothing.
        use sha2::Digest;
        let provenance = &fixture["provenance"];
        assert_eq!(
            format!("{:x}", sha2::Sha256::digest(golden_text.as_bytes())),
            provenance["golden_sha256"].as_str().unwrap(),
            "oracle_outputs.json drifted from its recorded digest; regenerate with \
             generate_output_artifact_goldens.py"
        );
        let manifest_text = include_str!("../../../../contracts/oracle-62510dc2b-manifest.json");
        assert_eq!(
            format!("{:x}", sha2::Sha256::digest(manifest_text.as_bytes())),
            provenance["oracle_source_manifest_sha256"]
                .as_str()
                .unwrap(),
            "the committed oracle source manifest does not match the capture's"
        );

        let golden_data = golden["data"].as_array().unwrap();
        let native_data = native["data"].as_array().unwrap();
        assert_eq!(golden_data.len(), 4);
        assert_eq!(native_data.len(), 4);
        let golden_warmup = golden["warmup"].as_array().unwrap();
        let native_warmup = native["warmup"].as_array().unwrap();
        assert_eq!(golden_warmup.len(), 2);
        assert_eq!(native_warmup.len(), 2);

        // Complete ordered key vectors per row (this crate's serde_json keeps
        // document order): the oracle's nine keys keep their order; the native
        // row inserts the monotonic pair after request_end_ns and
        // reasoning_text after response_text; output_token_ids stays absent.
        let oracle_keys = [
            "session_num",
            "conversation_id",
            "turn_index",
            "x_request_id",
            "benchmark_phase",
            "request_start_ns",
            "request_end_ns",
            "metrics",
            "response_text",
        ];
        let native_keys = [
            "session_num",
            "conversation_id",
            "turn_index",
            "x_request_id",
            "benchmark_phase",
            "request_start_ns",
            "request_end_ns",
            "request_start_monotonic_ns",
            "request_end_monotonic_ns",
            "metrics",
            "response_text",
            "reasoning_text",
        ];
        // The six-key outputs allowlist in the oracle producer's insertion order.
        let allowlist_order = [
            "input_sequence_length",
            "output_token_count",
            "output_sequence_length",
            "request_latency",
            "time_to_first_token",
            "inter_token_latency",
        ];
        // The golden carries no streaming rows, so it pins only the first four
        // positions through its rows; pin the whole allowlist here, including
        // `time_to_first_token` and `inter_token_latency`, against the oracle's
        // `OutputsJsonRecordProcessor._METRIC_ALLOWLIST`
        // (`outputs_json_record_processor.py:64-71` @ 62510dc2b).
        assert_eq!(
            super::OUTPUT_METRICS,
            &allowlist_order[..],
            "OUTPUT_METRICS must mirror the oracle's _METRIC_ALLOWLIST order"
        );
        for (oracle_row, native_row) in golden_data
            .iter()
            .chain(golden_warmup)
            .zip(native_data.iter().chain(native_warmup))
        {
            let oracle_row_keys: Vec<&str> = oracle_row
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(oracle_row_keys, oracle_keys, "oracle row key order");
            let native_row_keys: Vec<&str> = native_row
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(native_row_keys, native_keys, "native row key order");

            let oracle_metric_keys: Vec<&str> = oracle_row["metrics"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            let expected_oracle: Vec<&str> = allowlist_order
                .into_iter()
                .filter(|key| oracle_metric_keys.contains(key))
                .collect();
            assert_eq!(
                oracle_metric_keys, expected_oracle,
                "oracle keeps allowlist insertion order"
            );
            let native_metric_keys: Vec<&str> = native_row["metrics"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(
                native_metric_keys, expected_oracle,
                "native must preserve the oracle allowlist order"
            );

            // Shared values agree per row (metrics objects compare order-free).
            for key in [
                "session_num",
                "turn_index",
                "x_request_id",
                "benchmark_phase",
                "request_start_ns",
                "request_end_ns",
                "response_text",
            ] {
                assert_eq!(
                    native_row[key], oracle_row[key],
                    "row {key} must equal the oracle's"
                );
            }
            assert_eq!(
                native_row["metrics"], oracle_row["metrics"],
                "row metrics must equal the oracle's (order-free)"
            );
            // Absent conversation id: both write "".
            if oracle_row["session_num"] == 3 {
                assert_eq!(oracle_row["conversation_id"], "");
            }
            assert_eq!(native_row["conversation_id"], oracle_row["conversation_id"]);
            // The documented native-only fields.
            assert!(native_row["request_start_monotonic_ns"].is_i64());
            assert!(native_row["request_end_monotonic_ns"].is_i64());
            assert!(native_row["reasoning_text"].is_null());
            assert!(native_row.get("output_token_ids").is_none());
        }
    }

    /// Exercise all six allowlisted metrics through the batch (`values=None`)
    /// row serializer, then prove one shard's merge preserves their order rather
    /// than merely preserving the row and its values. Exact-fold record-lane
    /// parity is covered elsewhere; this is not multi-shard or empty-merge coverage.
    #[test]
    fn outputs_json_six_metric_order_survives_single_shard_merge() {
        let expected_order = [
            "input_sequence_length",
            "output_token_count",
            "output_sequence_length",
            "request_latency",
            "time_to_first_token",
            "inter_token_latency",
        ];
        fn metric_keys(document: &Value) -> Vec<&str> {
            document["data"][0]["metrics"]
                .as_object()
                .expect("outputs data[0].metrics must be an object")
                .keys()
                .map(String::as_str)
                .collect()
        }

        let directory = tempfile::tempdir().unwrap();
        let shard = directory.path().join("shard.json");
        let captured = rich_trace_record();
        write_outputs_json(
            &shard,
            std::slice::from_ref(&captured),
            &chat_streaming_config(),
            &test_outputs_wall_clock(),
        )
        .unwrap();
        let produced: Value = serde_json::from_slice(&std::fs::read(&shard).unwrap()).unwrap();
        assert_eq!(
            metric_keys(&produced),
            expected_order,
            "the batch-projected row must emit every metric in allowlist order"
        );

        let merged_path = directory.path().join("merged.json");
        crate::records::native_outputs::merge_outputs_json(
            std::slice::from_ref(&shard),
            &merged_path,
        )
        .unwrap();
        let merged: Value = serde_json::from_slice(&std::fs::read(&merged_path).unwrap()).unwrap();
        assert_eq!(
            metric_keys(&merged),
            metric_keys(&produced),
            "the merged row must retain the production metric-key order"
        );
        assert_eq!(metric_keys(&merged), expected_order);
    }

    #[test]
    fn outputs_json_splits_phases_sorted_with_native_schema_and_selected_metrics() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("outputs.json");
        let mut second = RecordIngest::minimal(2_000_000, 12_000_000, Phase::Profiling);
        second.session_num = 2;
        second.turn_index = 1;
        second.conversation_id = Some("conversation-2".into());
        second.last_content_ns = Some(second.end_ns);
        second.tokens.output = Some(3);
        second.tokens.requested_output = Some(3);
        let mut first = RecordIngest::minimal(1_000_000, 9_000_000, Phase::Profiling);
        first.session_num = 1;
        first.last_content_ns = Some(first.end_ns);
        let mut warmup = RecordIngest::minimal(1_000_000, 3_000_000, Phase::Warmup);
        warmup.session_num = 9;
        warmup.last_content_ns = Some(warmup.end_ns);

        write_outputs_json(
            &path,
            &[
                CapturedRecord {
                    uuid: Uuid::from_u128(2),
                    x_correlation_id: "session-2".into(),
                    output: CapturedModelOutput::from_parts("whyanswer", Some("why")),
                    raw: None,
                    ingest: second,
                },
                CapturedRecord {
                    uuid: Uuid::from_u128(9),
                    x_correlation_id: "session-9".into(),
                    output: CapturedModelOutput::from_parts("warmup", None),
                    raw: None,
                    ingest: warmup,
                },
                CapturedRecord {
                    uuid: Uuid::from_u128(1),
                    x_correlation_id: "session-1".into(),
                    output: CapturedModelOutput::from_parts("first", None),
                    raw: None,
                    ingest: first,
                },
            ],
            &MetricsConfig::default(),
            &OutputsWallClock::at_run_origin(
                &UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 400_000, 0).unwrap(),
                500_000,
            )
            .unwrap(),
        )
        .unwrap();

        let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(document["schema_version"], "1.1");
        assert!(
            OUTPUTS_PREFIX.contains(OUTPUTS_SCHEMA_VERSION),
            "the streaming prefix and the schema token must not drift apart"
        );
        let mut top_keys: Vec<&str> = document
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        top_keys.sort_unstable();
        assert_eq!(top_keys, ["data", "schema_version", "warmup"]);

        // Profiling rows land in `data`, sorted by (session_num, turn_index).
        let data = document["data"].as_array().unwrap();
        assert_eq!(data.len(), 2);
        assert_eq!(data[0]["session_num"], 1);
        assert_eq!(data[1]["session_num"], 2);
        assert_eq!(data[1]["turn_index"], 1);
        assert_eq!(data[0]["benchmark_phase"], "profiling");
        assert_eq!(data[1]["benchmark_phase"], "profiling");

        // Warmup rows land in their own array, phase-labeled.
        let warmup_rows = document["warmup"].as_array().unwrap();
        assert_eq!(warmup_rows.len(), 1);
        assert_eq!(warmup_rows[0]["session_num"], 9);
        assert_eq!(warmup_rows[0]["benchmark_phase"], "warmup");
        assert_eq!(warmup_rows[0]["response_text"], "warmup");

        let row = &data[1];
        assert_eq!(row["conversation_id"], "conversation-2");
        assert_eq!(row["response_text"], "whyanswer");
        assert_eq!(row["reasoning_text"], "why");
        assert_eq!(row["metrics"]["request_latency"], 10.0);
        assert_eq!(row["metrics"]["output_token_count"], 3.0);
        assert!(row["metrics"].get("time_to_first_token").is_none());

        // Python parity: `request_start_ns` / `request_end_ns` are wall-clock epoch
        // nanoseconds. The anchor pairs raw clock reading 400_000 with UTC
        // 1.7e18; the run origin is raw reading 500_000, so a record 2 ms after
        // the origin sits at raw 2_500_000, i.e. UTC 1.7e18 + 2_100_000. The
        // run-origin-relative monotonic pair is kept alongside. No absent token
        // IDs, and an exact row key set.
        assert_eq!(row["request_start_monotonic_ns"], 2_000_000);
        assert_eq!(row["request_end_monotonic_ns"], 12_000_000);
        assert_eq!(row["request_start_ns"], 1_700_000_000_002_100_000_i64);
        assert_eq!(row["request_end_ns"], 1_700_000_000_012_100_000_i64);
        assert!(row.get("output_token_ids").is_none());
        let mut row_keys: Vec<&str> = row
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        row_keys.sort_unstable();
        assert_eq!(
            row_keys,
            [
                "benchmark_phase",
                "conversation_id",
                "metrics",
                "reasoning_text",
                "request_end_monotonic_ns",
                "request_end_ns",
                "request_start_monotonic_ns",
                "request_start_ns",
                "response_text",
                "session_num",
                "turn_index",
                "x_request_id",
            ]
        );
    }

    /// The bounded spool must be byte-identical to the materialized
    /// `Vec<OutputRow>` document it replaced, including stable arrival order.
    #[test]
    fn outputs_json_streaming_serializer_matches_materialized_document() {
        #[derive(Serialize)]
        struct MaterializedDocument<'a> {
            schema_version: &'static str,
            data: Vec<OutputRow<'a>>,
            warmup: Vec<OutputRow<'a>>,
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("outputs.json");
        let config = MetricsConfig::default();
        let wall = test_outputs_wall_clock();

        let make = |id: u128, session: u64, turn: u32, phase: Phase, text: &str| {
            let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, phase);
            ingest.session_num = session;
            ingest.turn_index = turn;
            ingest.conversation_id = Some(format!("conversation-{session}"));
            ingest.last_content_ns = Some(ingest.end_ns);
            CapturedRecord {
                uuid: Uuid::from_u128(id),
                x_correlation_id: format!("session-{session}"),
                output: CapturedModelOutput::from_parts(text, Some(text)),
                raw: None,
                ingest,
            }
        };
        // Deliberately out of order, with one warmup record.
        let records = vec![
            make(2, 2, 1, Phase::Profiling, "second"),
            make(9, 9, 0, Phase::Warmup, "warmup"),
            make(1, 1, 0, Phase::Profiling, "first"),
        ];

        let mut data = Vec::new();
        let mut warmup = Vec::new();
        for captured in &records {
            let row = output_row(captured, &config, &wall);
            match captured.ingest.phase {
                Phase::Warmup => warmup.push(row),
                Phase::Profiling => data.push(row),
            }
        }
        data.sort_by_key(|row| (row.session_num, row.turn_index));
        warmup.sort_by_key(|row| (row.session_num, row.turn_index));
        let mut expected = Vec::new();
        serde_json::to_writer_pretty(
            &mut expected,
            &MaterializedDocument {
                schema_version: OUTPUTS_SCHEMA_VERSION,
                data,
                warmup,
            },
        )
        .unwrap();

        write_outputs_json(&path, &records, &config, &wall).unwrap();
        let actual = std::fs::read(&path).unwrap();
        assert_eq!(
            String::from_utf8(actual).unwrap(),
            String::from_utf8(expected).unwrap(),
            "streamed outputs.json must match the materialized document byte for byte"
        );
    }

    #[test]
    fn outputs_json_wall_clock_is_null_under_a_virtual_clock() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("outputs.json");
        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
        ingest.last_content_ns = Some(ingest.end_ns);
        write_outputs_json(
            &path,
            &[CapturedRecord {
                uuid: Uuid::from_u128(1),
                x_correlation_id: "session-1".into(),
                output: CapturedModelOutput::from_parts("answer", None),
                raw: None,
                ingest,
            }],
            &MetricsConfig::default(),
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let row = &document["data"][0];
        assert!(row["request_start_ns"].is_null(), "{row}");
        assert!(row["request_end_ns"].is_null(), "{row}");
        assert_eq!(row["request_start_monotonic_ns"], 1_000_000);
    }

    #[test]
    fn outputs_wall_clock_projects_from_the_run_origin_and_never_fails_a_row() {
        // Anchor on the raw clock timeline; the run origin is 3 s later (e.g. a
        // readiness wait between anchor capture and run start).
        let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 10, 0).unwrap();
        let wall = OutputsWallClock::at_run_origin(&anchor, 3_000_000_010).unwrap();
        assert_eq!(wall.project(0), Some(1_700_000_003_000_000_000));
        assert_eq!(wall.project(5), Some(1_700_000_003_000_000_005));
        // A relative instant that would precede the Unix epoch projects to null
        // instead of failing the whole document.
        assert_eq!(wall.project(-1_800_000_000_000_000_000), None);
        assert_eq!(OutputsWallClock::Virtual.project(5), None);
    }

    #[test]
    fn raw_jsonl_request_only_errors_preserve_ingest_metadata_and_standard_rows() {
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(19),
            x_correlation_id: "request-only".into(),
            output: CapturedModelOutput::default(),
            raw: Some(CapturedHttpExchange {
                request_payload: bytes::Bytes::from_static(b"{}"),
                record: RequestRecord {
                    start_ns: 2,
                    ..Default::default()
                },
            }),
            ingest: RecordIngest::minimal(2, 12, Phase::Profiling),
        };
        captured.ingest.errored = true;
        let standard = |captured: &CapturedRecord| {
            let mut bytes = Vec::new();
            write_record_jsonl_row(
                &mut bytes,
                captured,
                &MetricsConfig::default(),
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
            bytes
        };
        let before = standard(&captured);
        let row = serde_json::to_value(raw_record_row(&captured, None)).unwrap();
        assert_eq!(
            row["error"],
            json!({
                "type": "TransportError",
                "message": "completed transport exchange unavailable for retained request"
            })
        );
        captured.raw.as_mut().unwrap().record.cancellation_ns = Some(9);
        let row = serde_json::to_value(raw_record_row(&captured, None)).unwrap();
        assert_eq!(
            row["error"],
            json!({
                "code": 499, "type": "RequestCancellationError",
                "message": "request cancelled before a completed transport exchange was retained"
            })
        );
        assert_eq!(row["metadata"]["was_cancelled"], false);
        assert!(
            row["metadata"]
                .get("cancellation_time_monotonic_ns")
                .is_none()
        );
        assert_eq!(row["metadata"]["request_end_monotonic_ns"], 12);
        assert_eq!(row["responses"], json!([]));
        assert!(row.get("status").is_none());
        assert_eq!(
            standard(&captured),
            before,
            "raw evidence does not rewrite standard rows"
        );
    }

    #[test]
    fn raw_jsonl_absorbed_errors_keep_the_existing_projection_bytes() {
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(20),
            x_correlation_id: "absorbed".into(),
            output: CapturedModelOutput::default(),
            raw: Some(CapturedHttpExchange {
                request_payload: bytes::Bytes::from_static(b"{}"),
                record: RequestRecord {
                    end_ns: Some(12),
                    cancellation_ns: Some(9),
                    ..Default::default()
                },
            }),
            ingest: RecordIngest::minimal(2, 12, Phase::Profiling),
        };
        captured.ingest.errored = true;
        for error in [
            None,
            Some(aiperf_core::model::exchange::measure::ErrorDetails::decode(
                "invalid endpoint body",
            )),
            Some(
                aiperf_core::model::exchange::measure::ErrorDetails::cancelled(
                    "transport cancellation",
                ),
            ),
        ] {
            captured.raw.as_mut().unwrap().record.error = error.clone();
            let mut previous = raw_record_row(&captured, None);
            previous.error = error
                .as_ref()
                .map(error_value)
                .or_else(|| native_error_value(&captured.ingest, false));
            let expected = serde_json::to_vec(&previous).unwrap();
            let actual = serde_json::to_vec(&raw_record_row(&captured, None)).unwrap();
            assert_eq!(actual, expected, "absorbed row: {error:?}");
        }
        // Retained explicit transport evidence also wins without an end stamp.
        captured.raw.as_mut().unwrap().record.end_ns = None;
        let row = serde_json::to_value(raw_record_row(&captured, None)).unwrap();
        assert_eq!(row["error"]["message"], "transport cancellation");
    }

    #[test]
    fn raw_projection_keeps_dto_keys_and_removes_semantic_delta_secrets() {
        let scope = aiperf_core::model::exchange::redact::SecretValues::new([
            "canary".into(),
            "status".into(),
        ]);
        let mut row = json!({"status":200, "metadata":{"benchmark_phase":"profiling", "worker_id":"canary"},
            "payload":{"metadata":{"status":"status"}},
            "responses":[
                {"perf_ns":1,"packets":[{"name":"data","value":"{\"type\":\"response.output_text.delta\",\"delta\":\"can\"}"}]},
                {"perf_ns":2,"packets":[{"name":"data","value":"{\"type\":\"response.output_text.delta\",\"delta\":\"ary\"}"}]}]});
        assert!(redact_raw_record_projection(&scope, &mut row));
        assert_eq!(row["status"], 200);
        assert_eq!(row["metadata"]["benchmark_phase"], "profiling");
        assert_eq!(
            row["metadata"]["worker_id"],
            aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
        );
        for response in row["responses"].as_array().unwrap() {
            let document: Value =
                serde_json::from_str(response["packets"][0]["value"].as_str().unwrap()).unwrap();
            assert_eq!(
                document["delta"],
                aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
            );
            assert_eq!(document["type"], "response.output_text.delta");
        }
    }

    #[test]
    fn observed_one_byte_cut_preserves_raw_uuid_and_typed_provider_controls() {
        use aiperf_core::model::exchange::wire::ChatMessage;
        use aiperf_core::model::exchange::wire::ChatRole;
        use aiperf_core::model::exchange::wire::ToolCallKind;
        let fragment =
            aiperf_core::model::exchange::redact::SecretValues::new(["ab-private".into()])
                .fragments_at_cut(b"a", 1)
                .unwrap();
        let mut captured = captured_with_response_body(
            10,
            br#"{"role":"assistant","content":"a"}"#.to_vec(),
            Some("application/json"),
        );
        captured.uuid = Uuid::from_u128(10);
        captured.x_correlation_id = "a".into();
        let raw = captured.raw.as_mut().unwrap();
        raw.request_payload = bytes::Bytes::from_static(br#"{"messages":[{"role":"assistant","content":"a","tool_calls":[{"id":"c0","type":"function","function":{"name":"bash","arguments":"{\"value\":\"a\"}"}}]}],"temperature":1.0,"max_tokens":1}"#);
        raw.record.secret_values = fragment;
        let original_payload = raw.request_payload.clone();
        let mut output = Vec::new();
        write_raw_record_jsonl_row(
            &mut output,
            &captured,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let projected: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(
            projected["metadata"]["x_request_id"],
            captured.uuid.to_string()
        );
        let id: Uuid =
            serde_json::from_value(projected["metadata"]["x_request_id"].clone()).unwrap();
        assert_eq!(id, captured.uuid);
        assert_eq!(
            projected["metadata"]["x_correlation_id"],
            aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
        );
        let message: ChatMessage =
            serde_json::from_value(projected["payload"]["messages"][0].clone()).unwrap();
        assert_eq!(message.role, ChatRole::Assistant);
        assert_eq!(message.tool_calls[0].kind, ToolCallKind::Function);
        assert_eq!(
            message.content.as_deref(),
            Some(aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE)
        );
        assert_eq!(projected["payload"]["temperature"], 1.0);
        assert_eq!(projected["payload"]["max_tokens"], 1);
        assert_eq!(
            captured.raw.as_ref().unwrap().request_payload,
            original_payload
        );
    }

    #[test]
    fn raw_jsonl_binary_secret_redaction_preserves_url_safe_encoding() {
        let body = [
            b"\xfb\xff".as_slice(),
            b"canary-account-123",
            b"\xff".as_slice(),
        ]
        .concat();
        let mut captured = captured_with_response_body(9, body, Some("application/octet-stream"));
        captured.raw.as_mut().unwrap().record.secret_values =
            aiperf_core::model::exchange::redact::SecretValues::new(["canary-account-123".into()]);
        let mut bytes = Vec::new();
        write_raw_record_jsonl_row(
            &mut bytes,
            &captured,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let row: Value = serde_json::from_slice(&bytes).unwrap();
        let decoded = BASE64_URL_SAFE
            .decode(row["responses"][0]["raw_bytes"].as_str().unwrap())
            .unwrap();
        assert_eq!(
            decoded,
            [
                b"\xfb\xff".as_slice(),
                aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE.as_bytes(),
                b"\xff".as_slice()
            ]
            .concat()
        );
    }

    #[test]
    fn raw_jsonl_env_secret_provenance_redacts_custom_headers_and_provider_echoes() {
        let secret = "canary-account-123";
        let mut captured = captured_with_response_body(
            9,
            format!("provider echoed {secret}").into_bytes(),
            Some("text/plain"),
        );
        let raw = captured.raw.as_mut().unwrap();
        raw.record.secret_values =
            aiperf_core::model::exchange::redact::SecretValues::new([secret.to_owned()]);
        raw.record
            .request_headers
            .insert("chatgpt-account-id".into(), secret.into());
        raw.record
            .request_headers
            .insert("x-ordinary-name".into(), secret.into());
        raw.record
            .response_headers
            .insert("content-type".into(), format!("echo/{secret}"));
        raw.record.error = Some(aiperf_core::model::exchange::measure::ErrorDetails::other(
            format!("error echoed {secret}"),
        ));
        assert!(!format!("{:?}", raw.record.secret_values).contains(secret));
        let mut bytes = Vec::new();
        write_raw_record_jsonl_row(
            &mut bytes,
            &captured,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let text = String::from_utf8(bytes.clone()).unwrap();
        assert!(!text.contains(secret));
        let row: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            row["request_headers"]["chatgpt-account-id"],
            "[REDACTED:env-sourced]"
        );
        assert_eq!(
            row["request_headers"]["x-ordinary-name"],
            "[REDACTED:env-sourced]"
        );
        // The oracle's raw writer suppresses response headers outright, so the
        // echoed secret they carried never reaches the artifact at all.
        assert!(
            row.get("response_headers").is_none(),
            "raw rows must not persist response headers: {row}"
        );
        assert!(
            row["responses"][0]["text"]
                .as_str()
                .unwrap()
                .contains("[REDACTED:env-sourced]")
        );
    }

    #[test]
    fn raw_jsonl_preserves_payload_frames_request_headers_and_redaction() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export_raw.jsonl");
        let payload = br#"{"model":"m",  "messages": []}"#.to_vec();
        let transport_record = RequestRecord {
            start_ns: 2_000_000,
            end_ns: Some(12_000_000),
            request_headers: BTreeMap::from([
                ("Authorization".into(), "Bearer super-secret".into()),
                ("X-Custom-Tracking".into(), "trace-123".into()),
            ]),
            status: Some(200),
            response_headers: BTreeMap::from([("content-type".into(), "text/event-stream".into())]),
            cleanup_error: Some(aiperf_core::model::exchange::measure::ErrorDetails::other(
                "gRPC operation cleanup failed",
            )),
            responses: vec![
                Response::Sse(SseMessage::parse(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}",
                    6_000_000,
                )),
                Response::Sse(SseMessage::parse("data: [DONE]", 12_000_000)),
            ],
            ..RequestRecord::default()
        };
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(9),
            x_correlation_id: "session-9".into(),
            output: CapturedModelOutput::from_parts("hi", None),
            raw: Some(CapturedHttpExchange {
                request_payload: payload.clone().into(),
                record: transport_record,
            }),
            ingest: RecordIngest::minimal(2_000_000, 12_000_000, Phase::Profiling),
        };
        captured.ingest.cache_bust_marker = Some("cache-marker".into());
        captured.ingest.cache_bust_target = Some("system_prefix".into());

        write_raw_records_jsonl(
            &path,
            &[captured],
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        let bytes = std::fs::read(path).unwrap();
        assert!(bytes.windows(payload.len()).any(|window| window == payload));
        assert!(
            !bytes
                .windows(b"super-secret".len())
                .any(|window| window == b"super-secret")
        );
        let row: Value = serde_json::from_slice(&bytes).unwrap();
        let keys: Vec<&str> = row
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys[keys.len() - 3..],
            ["cache_bust_marker", "cache_bust_target", "payload"],
            "the oracle appends the spliced payload after the cache fields"
        );
        assert_eq!(row["metadata"]["benchmark_phase"], "profiling");
        assert_eq!(row["payload"]["model"], "m");
        assert_eq!(row["request_headers"]["Authorization"], "<redacted>");
        assert_eq!(row["request_headers"]["X-Custom-Tracking"], "trace-123");
        assert!(
            row.get("response_headers").is_none(),
            "the oracle's raw writer suppresses response headers: {row}"
        );
        assert_eq!(row["responses"].as_array().unwrap().len(), 2);
        assert_eq!(row["responses"][0]["packets"][0]["name"], "data");
        assert!(row.get("error").is_none());
        assert_eq!(
            row["cleanup_error"]["message"],
            "gRPC operation cleanup failed"
        );
    }

    /// The raw metadata carries the reference epoch keys
    /// (`credit_issued_ns`/`request_start_ns`/`request_ack_ns`/
    /// `request_end_ns`/`cancellation_time_ns`) with wall-clock values
    /// identical to the per-record JSONL metadata for the same record, plus
    /// the native run-origin monotonic companions. A virtual clock omits
    /// every epoch key rather than fabricating one.
    #[test]
    fn raw_metadata_restores_epoch_keys_alongside_monotonic_companions() {
        let epoch = 1_700_000_000_000_000_000;
        let anchor = UtcMonotonicAnchor::new(epoch, 10, 0).unwrap();
        let wall_clock = OutputsWallClock::at_run_origin(&anchor, 3_000_000_010).unwrap();
        let mut captured = CapturedRecord {
            uuid: Uuid::from_u128(12),
            x_correlation_id: "epoch-raw".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling),
        };
        captured.ingest.admit_ns = Some(500_000);
        captured.ingest.first_token_ns = Some(6_000_000);
        captured.ingest.last_content_ns = Some(8_000_000);
        captured.ingest.http.stream_setup_ns = Some(2_000_000);
        // Start-relative last raw response instant: 1 ms + 9.5 ms = 10.5 ms,
        // deliberately distinct from the 11 ms transport terminal so the
        // epoch `request_end_ns` anchor is pinned apart from the monotonic
        // terminal.
        captured.ingest.http.last_response_ns = Some(9_500_000);
        captured.ingest.cancellation_observed_ns = Some(9_000_000);

        let raw = serde_json::to_value(raw_record_row_projected(
            &captured,
            None,
            false,
            ProfileArtifactContract::Native,
            &wall_clock,
        ))
        .unwrap();
        let metadata = &raw["metadata"];
        // The reference keys carry wall-clock epoch nanoseconds...
        assert_eq!(metadata["credit_issued_ns"], epoch + 3_000_500_000);
        assert_eq!(metadata["request_start_ns"], epoch + 3_001_000_000);
        assert_eq!(metadata["request_ack_ns"], epoch + 3_003_000_000);
        assert_eq!(metadata["request_end_ns"], epoch + 3_010_500_000);
        assert_eq!(metadata["cancellation_time_ns"], epoch + 3_009_000_000);
        // ...identical to the per-record JSONL metadata for the same record...
        let standard =
            record_json_value(&captured, &MetricsConfig::default(), false, &wall_clock).unwrap();
        for key in [
            "credit_issued_ns",
            "request_start_ns",
            "request_ack_ns",
            "request_end_ns",
            "cancellation_time_ns",
        ] {
            assert_eq!(metadata[key], standard["metadata"][key], "{key}");
        }
        // ...and the monotonic companions persist alongside.
        assert_eq!(metadata["credit_issued_monotonic_ns"], 500_000);
        assert_eq!(metadata["request_start_monotonic_ns"], 1_000_000);
        assert_eq!(metadata["first_token_monotonic_ns"], 6_000_000);
        assert_eq!(metadata["request_end_monotonic_ns"], 11_000_000);
        assert_eq!(metadata["cancellation_time_monotonic_ns"], 9_000_000);

        // A virtual clock omits every epoch key rather than fabricating one.
        let virtual_row = serde_json::to_value(raw_record_row(&captured, None)).unwrap();
        let virtual_metadata = &virtual_row["metadata"];
        for key in [
            "credit_issued_ns",
            "request_start_ns",
            "request_ack_ns",
            "request_end_ns",
            "cancellation_time_ns",
        ] {
            assert!(
                virtual_metadata.get(key).is_none(),
                "{key}: {virtual_metadata}"
            );
        }
        assert_eq!(virtual_metadata["request_start_monotonic_ns"], 1_000_000);
    }

    /// Security posture, fail closed: the oracle's raw writer hardcodes
    /// `RawRecordInfo.response_headers=None`
    /// (`raw_record_writer_processor._build_export_record`), so no response
    /// header value — sensitive or not — may reach any raw JSONL artifact,
    /// through the batch writer, the streaming row writer, or the suite row
    /// writer. The transport keeps the headers in memory; the artifact omits
    /// the key entirely.
    #[test]
    fn raw_jsonl_never_persists_response_headers() {
        let mut captured = captured_with_response_body(11, b"ok".to_vec(), Some("text/plain"));
        captured.raw.as_mut().unwrap().record.response_headers = BTreeMap::from([
            ("content-type".into(), "text/event-stream".into()),
            ("set-cookie".into(), "session=raw-canary".into()),
        ]);

        let mut streamed = Vec::new();
        write_raw_record_jsonl_row(
            &mut streamed,
            &captured,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let mut suite = Vec::new();
        write_suite_raw_record_jsonl_row(&mut suite, &captured, &OutputsWallClock::Virtual)
            .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let batch_path = directory.path().join("profile_export_raw.jsonl");
        write_raw_records_jsonl(
            &batch_path,
            std::slice::from_ref(&captured),
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let batch = std::fs::read(&batch_path).unwrap();

        for (path, bytes) in [
            ("streaming row", streamed),
            ("suite row", suite),
            ("batch file", batch),
        ] {
            let text = String::from_utf8(bytes).unwrap();
            let row: Value = serde_json::from_str(text.trim_end()).unwrap();
            assert!(
                row.get("response_headers").is_none(),
                "{path}: raw rows must not persist response headers: {row}"
            );
            assert!(
                !text.contains("raw-canary"),
                "{path}: a response header value reached the artifact: {text}"
            );
            assert!(
                !text.contains("text/event-stream"),
                "{path}: a response header value reached the artifact: {text}"
            );
        }
    }

    /// Build a raw capture from a normalized media type. An absent media type stays
    /// absent and selects the binary response variant; no default media-type string
    /// is supplied.
    fn captured_with_response_body(
        uuid: u128,
        body: Vec<u8>,
        content_type: Option<&str>,
    ) -> CapturedRecord {
        let transport_record = RequestRecord {
            start_ns: 2_000_000,
            end_ns: Some(12_000_000),
            status: Some(200),
            responses: vec![if content_type.is_none_or(|value| {
                value == "application/octet-stream"
                    || ["image/", "audio/", "video/"]
                        .iter()
                        .any(|prefix| value.starts_with(prefix))
            }) {
                Response::Binary(BinaryResponse {
                    perf_ns: 9_000_000,
                    raw_bytes: bytes::Bytes::from(body),
                    content_type: content_type.map(str::to_owned),
                })
            } else {
                Response::Text(TextResponse {
                    perf_ns: 9_000_000,
                    text: String::from_utf8_lossy(&body).into_owned(),
                    body: bytes::Bytes::from(body),
                    content_type: content_type.map(str::to_string),
                })
            }],
            ..RequestRecord::default()
        };
        CapturedRecord {
            uuid: Uuid::from_u128(uuid),
            x_correlation_id: format!("session-{uuid}"),
            output: CapturedModelOutput::from_parts("out", None),
            raw: Some(CapturedHttpExchange {
                request_payload: br#"{"model":"m"}"#.to_vec().into(),
                record: transport_record,
            }),
            ingest: RecordIngest::minimal(2_000_000, 12_000_000, Phase::Profiling),
        }
    }

    /// Sorted key set of the first response object: stable regardless of the
    /// serde_json map flavor (insertion-ordered under `preserve_order`, sorted
    /// otherwise).
    fn sorted_response_keys(row: &Value) -> Vec<String> {
        let mut keys: Vec<String> = row["responses"][0]
            .as_object()
            .expect("response is an object")
            .keys()
            .cloned()
            .collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn raw_jsonl_binary_bodies_are_always_url_safe_padded_base64() {
        for (body, expected) in [
            ((0..=255).collect::<Vec<u8>>(), None),
            (Vec::new(), Some("")),
            (b"valid utf-8".to_vec(), Some("dmFsaWQgdXRmLTg=")),
            (vec![0xff, 0xfe], Some("__4=")),
            (vec![0xfb, 0xff], Some("-_8=")),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("profile_export_raw.jsonl");
            let captured =
                captured_with_response_body(21, body.clone(), Some("application/octet-stream"));
            write_raw_records_jsonl(
                &path,
                &[captured],
                ProfileArtifactContract::Native,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
            let content = std::fs::read_to_string(&path).unwrap();
            let row: Value = serde_json::from_str(&content).unwrap();
            let response = &row["responses"][0];
            assert_eq!(
                sorted_response_keys(&row),
                ["content_type", "perf_ns", "raw_bytes"]
            );
            assert_eq!(response["content_type"], "application/octet-stream");
            assert_eq!(
                BASE64_URL_SAFE
                    .decode(response["raw_bytes"].as_str().unwrap())
                    .unwrap(),
                body
            );
            if let Some(expected) = expected {
                assert_eq!(response["raw_bytes"], expected);
            }
            assert!(content.contains("\"perf_ns\":9000000,\"raw_bytes\":"));
        }
    }

    #[test]
    fn raw_jsonl_utf8_body_keeps_text_only_shape() {
        let response = TextResponse {
            perf_ns: 7,
            text: "hello".into(),
            body: bytes::Bytes::from_static(b"hello"),
            content_type: Some("text/plain".into()),
        };
        assert_eq!(
            text_response_value(&response).to_string(),
            r#"{"perf_ns":7,"text":"hello","content_type":"text/plain"}"#
        );
    }

    #[test]
    fn raw_jsonl_secret_redaction_keeps_valueless_sse_fields_null() {
        let secret = "canary-account-123";
        let mut captured = captured_with_response_body(9, Vec::new(), Some("text/plain"));
        let raw = captured.raw.as_mut().unwrap();
        raw.record.secret_values =
            aiperf_core::model::exchange::redact::SecretValues::new([secret.to_owned()]);
        // An actual redaction (the header) forces the secret-aware rewritten row.
        raw.record
            .request_headers
            .insert("x-ordinary-name".into(), secret.into());
        raw.record.responses = vec![
            Response::Sse(SseMessage::parse("event\nid\ndata: {\"ok\":1}", 6_000_000)),
            Response::Sse(SseMessage::parse("event: custom\nid: 7", 7_000_000)),
            // A leading bare `data` field must not strand the valued payload that follows.
            Response::Sse(SseMessage::parse("data\ndata: {\"ok\":1}", 8_000_000)),
        ];
        let mut single = Vec::new();
        write_raw_record_jsonl_row(
            &mut single,
            &captured,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export_raw.jsonl");
        write_raw_records_jsonl(
            &path,
            &[captured],
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        let batch = std::fs::read(path).unwrap();

        for (writer, bytes) in [("row", single), ("batch", batch)] {
            let text = String::from_utf8(bytes.clone()).unwrap();
            assert!(!text.contains(secret), "{writer}: secret leaked: {text}");
            let row: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                row["request_headers"]["x-ordinary-name"], "[REDACTED:env-sourced]",
                "{writer}: the redaction must actually have run: {text}"
            );
            let responses = row["responses"].as_array().unwrap();
            assert_eq!(responses.len(), 3, "{writer}: {text}");
            let valueless = &responses[0]["packets"];
            assert_eq!(
                valueless[0],
                json!({"name": "event", "value": null}),
                "{writer}: {text}"
            );
            assert_eq!(
                valueless[1],
                json!({"name": "id", "value": null}),
                "{writer}: {text}"
            );
            assert_eq!(valueless[2]["name"], "data", "{writer}: {text}");
            assert!(valueless[2].get("value").is_some(), "{writer}: {text}");
            // Valued event/id fields keep their `value` through redaction.
            let valued = &responses[1]["packets"];
            assert_eq!(valued[0]["name"], "event", "{writer}: {text}");
            assert!(valued[0].get("value").is_some(), "{writer}: {text}");
            assert_eq!(
                valued[1],
                json!({"name": "id", "value": "7"}),
                "{writer}: {text}"
            );
            // The bare leading `data` packet keeps its explicit null and the payload
            // survives in its own packet rather than moving into the bare packet.
            let bare = &responses[2]["packets"];
            assert_eq!(
                bare[0],
                json!({"name": "data", "value": null}),
                "{writer}: {text}"
            );
            assert_eq!(bare[1]["name"], "data", "{writer}: {text}");
            assert!(
                bare[1]["value"].to_string().contains("ok"),
                "{writer}: the valued data payload was lost: {text}"
            );
        }
    }

    #[test]
    fn raw_response_projections_retain_null_optional_members() {
        // The oracle annotates responses with SerializeAsAny over stdlib dataclasses.
        // Pydantic infers their fields directly, so the outer exclude_none setting
        // never drops these members (ai-dynamo/aiperf 62510dc2b, pydantic-core 2.46.4).
        assert_eq!(
            sse_response_value(&SseMessage::parse("event", 7)),
            json!({"perf_ns": 7, "packets": [{"name": "event", "value": null}]})
        );
        assert_eq!(
            sse_response_value(&SseMessage::parse("data: payload", 8)),
            json!({"perf_ns": 8, "packets": [{"name": "data", "value": "payload"}]})
        );

        let text = TextResponse {
            perf_ns: 9,
            text: "hello".into(),
            body: bytes::Bytes::from_static(b"hello"),
            content_type: None,
        };
        assert_eq!(
            text_response_value(&text),
            json!({"perf_ns": 9, "text": "hello", "content_type": null})
        );

        let binary = BinaryResponse {
            perf_ns: 10,
            raw_bytes: bytes::Bytes::from_static(&[0xff, 0xfe]),
            content_type: None,
        };
        assert_eq!(
            binary_response_value(&binary),
            json!({"perf_ns": 10, "raw_bytes": "__4=", "content_type": null})
        );
    }

    #[test]
    fn raw_jsonl_mixed_corpus_preserves_record_order_and_bytes() {
        // Deterministic ordering is an existing export contract and must hold
        // across text-only and binary rows alike: one JSON line per record, in
        // capture order, with binary rows individually recoverable.
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile_export_raw.jsonl");
        let binary_a = vec![0x00, 0xFF, 0x10, 0x80];
        let binary_b = vec![0xDE, 0xAD, 0xBE, 0xEF];
        let records = vec![
            captured_with_response_body(31, b"alpha".to_vec(), Some("text/plain")),
            captured_with_response_body(32, binary_a.clone(), Some("image/png")),
            captured_with_response_body(33, b"gamma".to_vec(), Some("text/plain")),
            captured_with_response_body(34, binary_b.clone(), Some("audio/wav")),
        ];

        write_raw_records_jsonl(
            &path,
            &records,
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        let content = std::fs::read_to_string(&path).unwrap();
        let rows: Vec<Value> = content
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 4);
        let ids: Vec<&str> = rows
            .iter()
            .map(|row| row["metadata"]["x_request_id"].as_str().unwrap())
            .collect();
        let expected: Vec<String> = [31u128, 32, 33, 34]
            .into_iter()
            .map(|id| Uuid::from_u128(id).to_string())
            .collect();
        assert_eq!(ids, expected);
        assert_eq!(
            sorted_response_keys(&rows[0]),
            ["content_type", "perf_ns", "text"]
        );
        assert_eq!(
            sorted_response_keys(&rows[2]),
            ["content_type", "perf_ns", "text"]
        );
        for (row, expected_body) in [(&rows[1], &binary_a), (&rows[3], &binary_b)] {
            let decoded = BASE64_URL_SAFE
                .decode(row["responses"][0]["raw_bytes"].as_str().unwrap())
                .unwrap();
            assert_eq!(&decoded, expected_body);
        }
    }

    /// Every per-record output metric resolves in the catalog.
    ///
    /// `OUTPUT_METRICS` names catalog spellings; an unresolvable entry silently
    /// emits no column rather than failing.
    #[test]
    fn output_metrics_resolve_in_the_catalog() {
        for id in super::OUTPUT_METRICS {
            assert!(
                aiperf_core::model::report::metric_tag::MetricTagId::resolve(id).is_some(),
                "OUTPUT_METRICS entry {id:?} is not a catalog metric id"
            );
        }
    }

    /// The raw record exports exact successful-body EOF separately from the
    /// last raw response and the transport terminal.
    ///
    /// A last-SSE alias would make the EOF and last-response anchors equal; the
    /// offset below proves the export reads the captured body boundary while
    /// `request_end_ns` keeps its last-response meaning and no wall-clock
    /// projection of the exact EOF is emitted.
    #[test]
    fn raw_record_exports_exact_body_eof_distinct_from_last_response() {
        // Last raw event (a trailing `[DONE]`/usage frame) landed 100 ms earlier.
        let trace = aiperf_core::model::exchange::measure::TraceData {
            response_body_eof_ns: Some(12_500_000),
            ..Default::default()
        };
        let captured = CapturedRecord {
            uuid: Uuid::from_u128(1401),
            x_correlation_id: "session-1401".into(),
            output: CapturedModelOutput::default(),
            raw: Some(CapturedHttpExchange {
                request_payload: b"{}".to_vec().into(),
                record: RequestRecord {
                    start_ns: 1_000_000,
                    end_ns: Some(12_600_000),
                    trace: Some(trace),
                    ..RequestRecord::default()
                },
            }),
            ingest: {
                let mut ingest = RecordIngest::minimal(1_000_000, 12_600_000, Phase::Profiling);
                ingest.http = aiperf_core::model::exchange::measure::RequestTrace {
                    last_response_ns: Some(2_500_000),
                    ..Default::default()
                };
                ingest
            },
        };

        let wall_clock = OutputsWallClock::Anchored(UtcMonotonicAnchor::new(0, 0, 0).unwrap());
        let raw_row = |captured: &CapturedRecord| {
            serde_json::to_value(raw_record_row_projected(
                captured,
                None,
                false,
                ProfileArtifactContract::Native,
                &wall_clock,
            ))
            .unwrap()
        };
        let row = raw_row(&captured);
        assert_eq!(row["start_perf_ns"], 1_000_000);
        assert_eq!(row["response_body_eof_perf_ns"], 12_500_000);
        // Existing anchors keep their meanings.
        assert_eq!(row["metadata"]["request_end_monotonic_ns"], 12_600_000);
        assert_eq!(
            row["metadata"]["request_end_ns"], 3_500_000,
            "last-response anchor (start + last_response offset), unchanged"
        );
        // The field is native-only: the pinned AgentX 1.0.12 artifact contract
        // must not gain it.
        let agentx = serde_json::to_value(raw_record_row_projected(
            &captured,
            None,
            false,
            ProfileArtifactContract::AgentX1_0_12,
            &wall_clock,
        ))
        .unwrap();
        assert_eq!(agentx["start_perf_ns"], 1_000_000);
        assert!(
            agentx.get("response_body_eof_perf_ns").is_none(),
            "AgentX 1.0.12 parity must not gain the native field"
        );

        // An exchange that never drained a body exports no EOF at all.
        let mut captured = captured;
        captured
            .raw
            .as_mut()
            .unwrap()
            .record
            .trace
            .as_mut()
            .unwrap()
            .response_body_eof_ns = None;
        let row = raw_row(&captured);
        assert!(row.get("response_body_eof_perf_ns").is_none());
    }

    /// The streamed `inputs.json` writer must emit exactly the bytes the
    /// whole-document `to_writer_pretty` render did: same two-space nesting,
    /// same four-space row indent inside `data`, same separators, and no
    /// trailing newline. A streaming rewrite that silently changed the artifact
    /// would break every consumer that reads the oracle shape.
    #[test]
    fn streamed_inputs_json_matches_the_whole_document_render() {
        #[derive(Serialize)]
        struct Document<'a> {
            data: Vec<Row<'a>>,
        }
        #[derive(Serialize)]
        struct Row<'a> {
            session_id: &'a str,
            payloads: Vec<Value>,
        }

        let payloads: [&str; 3] = [
            r#"{"model":"m","messages":[{"role":"user","content":"hi \"there\""}],"n":1}"#,
            r#"{"model":"m","messages":[{"role":"assistant","content":"ok"}],"temperature":0.25}"#,
            r#"{"model":"m","messages":[],"nested":{"a":[1,2,{"b":null}]},"unicode":"héllo"}"#,
        ];
        let sessions = vec![
            InputSession {
                session_id: "session-a".to_owned(),
                payloads: vec![bytes::Bytes::from_static(payloads[0].as_bytes())],
            },
            InputSession {
                session_id: "session-b".to_owned(),
                payloads: vec![
                    bytes::Bytes::from_static(payloads[1].as_bytes()),
                    bytes::Bytes::from_static(payloads[2].as_bytes()),
                ],
            },
        ];

        let expected = {
            let data = sessions
                .iter()
                .map(|session| Row {
                    session_id: &session.session_id,
                    payloads: session
                        .payloads
                        .iter()
                        .map(|payload| serde_json::from_slice::<Value>(payload.as_ref()).unwrap())
                        .collect(),
                })
                .collect();
            let mut bytes = Vec::new();
            serde_json::to_writer_pretty(&mut bytes, &Document { data }).unwrap();
            bytes
        };

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        write_inputs_json(&path, &sessions).unwrap();
        let actual = std::fs::read(&path).unwrap();
        assert_eq!(
            String::from_utf8_lossy(&actual),
            String::from_utf8_lossy(&expected)
        );

        // An empty corpus still renders the oracle's empty-array document.
        let empty_path = directory.path().join("empty.json");
        write_inputs_json(&empty_path, &[]).unwrap();
        let empty = std::fs::read_to_string(&empty_path).unwrap();
        assert_eq!(empty, "{\n  \"data\": []\n}");
    }

    fn publication_records() -> Vec<CapturedRecord> {
        (0..2)
            .map(|index| {
                let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
                ingest.session_num = index;
                ingest.first_token_ns = Some(6_000_000);
                ingest.last_content_ns = Some(11_000_000);
                ingest.tokens = TokenCounts {
                    input: Some(8),
                    output: Some(3),
                    ..TokenCounts::default()
                };
                CapturedRecord {
                    uuid: Uuid::from_u128(u128::from(index) + 1),
                    x_correlation_id: format!("publication-{index}"),
                    output: CapturedModelOutput::default(),
                    raw: None,
                    ingest,
                }
            })
            .collect()
    }

    type RecordTextExporter = fn(&Path, &[CapturedRecord]) -> Result<()>;

    fn record_text_exporters() -> [(&'static str, RecordTextExporter); 3] {
        [
            ("records-jsonl", |path, records| {
                write_records_jsonl(
                    path,
                    records,
                    &MetricsConfig::default(),
                    false,
                    &OutputsWallClock::Virtual,
                )
            }),
            ("raw-jsonl", |path, records| {
                write_raw_records_jsonl(
                    path,
                    records,
                    ProfileArtifactContract::Native,
                    &OutputsWallClock::Virtual,
                )
            }),
            ("records-csv", |path, records| {
                write_records_csv(path, records, &MetricsConfig::default(), false)
            }),
        ]
    }

    #[test]
    fn failed_record_text_exports_never_publish_a_partial_generation() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_record_text_export_failure_for_test(false);
            }
        }

        let records = publication_records();
        let previous = b"previous complete generation\n".as_slice();
        let mut observed = Vec::new();
        let mut expected = Vec::new();
        for (name, export) in record_text_exporters() {
            for prior in [None, Some(previous)] {
                let directory = tempfile::tempdir().unwrap();
                let path = directory.path().join("profile_export");
                if let Some(bytes) = prior {
                    std::fs::write(&path, bytes).unwrap();
                }
                set_record_text_export_failure_for_test(true);
                let _reset = Reset;
                let result = export(&path, &records);
                let actual = std::fs::read(&path).ok();
                let mut entries: Vec<_> = std::fs::read_dir(directory.path())
                    .unwrap()
                    .map(|entry| entry.unwrap().file_name())
                    .collect();
                entries.sort();
                let label = format!("{name}/prior={}", prior.is_some());
                observed.push((label.clone(), result.is_err(), actual, entries));
                expected.push((
                    label,
                    true,
                    prior.map(|bytes| bytes.to_vec()),
                    prior
                        .map(|_| vec![std::ffi::OsString::from("profile_export")])
                        .unwrap_or_default(),
                ));
            }
        }
        assert_eq!(observed, expected);
    }

    #[cfg(unix)]
    #[test]
    fn record_text_exports_reject_final_symlinks_without_touching_targets() {
        use std::os::unix::fs::symlink;

        let records = publication_records();
        let mut observed = Vec::new();
        for (name, export) in record_text_exporters() {
            let directory = tempfile::tempdir().unwrap();
            let outside = directory.path().join("outside");
            let path = directory.path().join("profile_export");
            std::fs::write(&outside, b"outside must survive").unwrap();
            symlink(&outside, &path).unwrap();
            let result = export(&path, &records);
            observed.push((
                name,
                result.is_err(),
                std::fs::read(&outside).unwrap(),
                std::fs::symlink_metadata(&path)
                    .unwrap()
                    .file_type()
                    .is_symlink(),
            ));
        }
        assert_eq!(
            observed,
            vec![
                (
                    "records-jsonl",
                    true,
                    b"outside must survive".to_vec(),
                    true
                ),
                ("raw-jsonl", true, b"outside must survive".to_vec(), true),
                ("records-csv", true, b"outside must survive".to_vec(), true),
            ]
        );
    }

    #[test]
    fn empty_record_run_keeps_intentional_jsonl_files_and_removes_stale_empty_only_files() {
        let directory = tempfile::tempdir().unwrap();
        let records_path = directory.path().join("profile_export.jsonl");
        let raw_path = directory.path().join("profile_export_raw.jsonl");
        let csv_path = directory.path().join("profile_export_records.csv");
        let parquet_path = directory.path().join("profile_export.parquet");
        for path in [&records_path, &raw_path, &csv_path, &parquet_path] {
            std::fs::write(path, b"stale prior generation").unwrap();
        }

        write_records_jsonl(
            &records_path,
            &[],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        write_raw_records_jsonl(
            &raw_path,
            &[],
            ProfileArtifactContract::Native,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        write_records_csv(&csv_path, &[], &MetricsConfig::default(), false).unwrap();
        write_records_parquet(
            &parquet_path,
            &[],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap();

        assert_eq!(std::fs::read(&records_path).unwrap(), b"");
        assert_eq!(std::fs::read(&raw_path).unwrap(), b"");
        assert!(
            !csv_path.exists(),
            "an empty CSV run must not retain a prior generation"
        );
        assert!(
            !parquet_path.exists(),
            "an empty Parquet run must not retain a prior generation"
        );
    }

    /// A payload that fails validation must leave no `inputs.json` behind: a
    /// downstream reader cannot tell a truncated document from a complete one.
    /// The bad payload sits in a later session so a writer that streamed the
    /// earlier rows straight to the final path would already have created it.
    #[test]
    fn invalid_inputs_json_payload_leaves_no_artifact() {
        let sessions = vec![
            InputSession {
                session_id: "session-ok".to_owned(),
                payloads: vec![bytes::Bytes::from_static(
                    br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
                )],
            },
            InputSession {
                session_id: "session-bad".to_owned(),
                payloads: vec![bytes::Bytes::from_static(b"{\"model\":")],
            },
        ];

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        let error = write_inputs_json(&path, &sessions).unwrap_err();
        assert!(
            format!("{error:#}").contains("session-bad"),
            "error should name the failing conversation: {error:#}"
        );
        assert!(!path.exists(), "a failed export left {}", path.display());
        let leftovers: Vec<_> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert!(
            leftovers.is_empty(),
            "a failed export left files behind: {leftovers:?}"
        );
    }

    fn one_input_session() -> Vec<InputSession> {
        vec![InputSession {
            session_id: "session-1".to_owned(),
            payloads: vec![bytes::Bytes::from_static(br#"{"model":"m"}"#)],
        }]
    }

    /// Replacement is one atomic publication even when the destination already
    /// exists. Windows uses the retained-handle rename and keeps failure cleanup
    /// pinned to the staged object; core covers replacement with an open reader.
    #[test]
    fn inputs_publication_replaces_an_existing_destination() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        std::fs::write(&path, b"previous complete document").unwrap();

        publish_inputs_json(&path, |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    /// Exercise the production staging mask, not a separately supplied core
    /// mask. A read-data callsite mutant must make the denied read succeed.
    #[cfg(windows)]
    #[test]
    fn inputs_production_staging_handle_denies_reads() {
        use std::io::{Read as _, Seek as _, SeekFrom};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        let name = std::ffi::OsStr::new("inputs.json");
        let (staging_name, mut file, parent) =
            create_inputs_staged(directory.path(), name).unwrap();
        file.write_all(b"probe").unwrap();
        file.seek(SeekFrom::Start(0)).unwrap();
        assert_eq!(
            file.read(&mut [0_u8; 1]).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied,
            "the actual production staging handle must not grant read-data access"
        );
        write_inputs_staged(
            &directory.path().join(staging_name),
            &path,
            &parent,
            name,
            file,
            |writer| {
                writer.write_all(b"replacement")?;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn inputs_destination_probe_errors_preserve_old_document_and_clean_staging() {
        use std::io::ErrorKind;

        for (attribute_error, kind) in [
            (false, ErrorKind::PermissionDenied),
            (false, ErrorKind::Other),
            (true, ErrorKind::PermissionDenied),
            (true, ErrorKind::NotFound),
            (true, ErrorKind::Other),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("inputs.json");
            std::fs::write(&path, b"previous").unwrap();
            if attribute_error {
                inject_inputs_destination_attributes_failure(kind);
            } else {
                inject_inputs_destination_open_failure(kind);
            }
            let error = publish_inputs_json(&path, |writer| {
                writer.write_all(b"replacement")?;
                Ok(())
            })
            .expect_err("destination admission errors must prevent the rename");
            assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().kind(), kind);
            assert_eq!(std::fs::read(&path).unwrap(), b"previous");
            assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
        }
    }

    #[cfg(windows)]
    #[test]
    fn inputs_publication_needs_destination_attributes_but_not_contents() {
        use aiperf_core::fsio::windows_nt;
        use aiperf_test_support::windows_acl::{
            TraverseOnlyImpersonation, assert_acl_only_user, set_acl,
        };
        use std::process::Command;

        struct Restore(std::path::PathBuf);
        impl Drop for Restore {
            fn drop(&mut self) {
                // Best effort during unwind; the fixture parent still permits
                // cleanup even if the old destination no longer exists.
                let _ = Command::new("icacls").arg(&self.0).arg("/reset").output();
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        std::fs::write(&path, b"previous").unwrap();
        let identity = Command::new("whoami").output().unwrap();
        assert!(identity.status.success());
        let user = String::from_utf8(identity.stdout).unwrap();
        let user = user.trim();
        assert!(!user.is_empty());
        let restore = Restore(path.clone());
        // Replacing only this user's grant leaves other explicit grants intact.
        // Reset first, verify the sole trustee, and remove elevated privileges
        // exactly as the native core ACL controls do. A successful grant alone
        // does not establish that the effective token cannot read the file.
        set_acl(&path, user, "RA,S");
        assert_acl_only_user(&path, user);
        let impersonation = TraverseOnlyImpersonation::new().unwrap();
        let parent = windows_nt::open_directory_path_for_children(directory.path()).unwrap();
        let name = std::ffi::OsStr::new("inputs.json");
        let access = windows_nt::FILE_READ_ATTRIBUTES | windows_nt::SYNCHRONIZE_ACCESS;
        let (attributes_only, _) = windows_nt::open_relative(
            &parent,
            name,
            access,
            windows_nt::FILE_OPEN,
            0,
            windows_nt::FILE_ATTRIBUTE_NORMAL,
        )
        .expect("the existing destination grants the production admission mask");
        assert!(
            !windows_nt::attributes(&attributes_only)
                .unwrap()
                .is_directory()
        );
        drop(attributes_only);
        assert_eq!(
            windows_nt::open_relative(
                &parent,
                name,
                access | windows_nt::FILE_READ_DATA,
                windows_nt::FILE_OPEN,
                0,
                windows_nt::FILE_ATTRIBUTE_NORMAL,
            )
            .expect_err("adding only read-data access must be denied by the destination ACL")
            .kind(),
            std::io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            std::fs::read(&path).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied
        );
        drop(parent);
        publish_inputs_json(&path, |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .expect("attribute-readable destination must not require reading its contents");
        drop(restore);
        drop(impersonation);
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn inputs_publication_replaces_a_file_symlink_without_following_it() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("outside.json");
        let path = directory.path().join("inputs.json");
        std::fs::write(&target, b"outside must survive").unwrap();
        std::os::windows::fs::symlink_file(&target, &path).unwrap();
        publish_inputs_json(&path, |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"outside must survive");
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        let metadata = std::fs::symlink_metadata(&path).unwrap();
        assert!(metadata.is_file());
        assert!(!metadata.file_type().is_symlink());
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 2);
    }

    #[cfg(windows)]
    #[test]
    fn inputs_publication_preserves_old_reader_and_retries_after_admission() {
        use std::io::Read as _;
        use std::os::windows::fs::OpenOptionsExt as _;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        std::fs::write(&path, b"previous").unwrap();
        let mut reader = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1 | 2 | 4) // FILE_SHARE_READ | WRITE | DELETE
            .open(&path)
            .unwrap();
        publish_inputs_json(&path, |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .unwrap();
        let mut previous = Vec::new();
        reader.read_to_end(&mut previous).unwrap();
        assert_eq!(previous, b"previous");
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        drop(reader);

        // A classic retry must run after the admission handle has been dropped.
        let (result, forced) = aiperf_core::fsio::windows_nt::with_unsupported_rename_class(|| {
            publish_inputs_json(&path, |writer| {
                writer.write_all(b"classic replacement")?;
                Ok(())
            })
        });
        assert_eq!(
            forced, 1,
            "the real production Ex attempt must be refused once"
        );
        result.expect("classic retry must succeed after destination admission");
        assert_eq!(std::fs::read(&path).unwrap(), b"classic replacement");
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[cfg(windows)]
    fn link_junction(alias: &Path, target: &Path) {
        let status = std::process::Command::new("cmd.exe")
            .args(["/c", "mklink", "/J"])
            .arg(alias)
            .arg(target)
            .status()
            .expect("create junction");
        assert!(status.success(), "create junction: {status}");
    }

    /// An authored parent alias is resolved once and retained for replacement,
    /// even if a later alias points somewhere else.
    #[cfg(windows)]
    #[test]
    fn inputs_publication_preserves_authored_parent_junction() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target");
        std::fs::create_dir_all(&target).unwrap();
        let alias = directory.path().join("alias");
        link_junction(&alias, &target);
        let path = alias.join("inputs.json");
        publish_inputs_json(&path, |writer| {
            writer.write_all(b"first")?;
            Ok(())
        })
        .unwrap();
        publish_inputs_json(&path, |writer| {
            writer.write_all(b"second")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second");

        let (staging_name, file, parent_directory) =
            create_inputs_staged(&alias, std::ffi::OsStr::new("inputs.json")).unwrap();
        let staging = alias.join(staging_name);
        let replacement = directory.path().join("replacement");
        std::fs::create_dir_all(&replacement).unwrap();
        let status = std::process::Command::new("cmd.exe")
            .args(["/c", "rmdir"])
            .arg(&alias)
            .status()
            .expect("remove old parent junction");
        assert!(status.success(), "remove old parent junction: {status}");
        link_junction(&alias, &replacement);
        write_inputs_staged(
            &staging,
            &path,
            &parent_directory,
            std::ffi::OsStr::new("inputs.json"),
            file,
            |writer| {
                writer.write_all(b"third")?;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(std::fs::read(target.join("inputs.json")).unwrap(), b"third");
        assert!(
            !replacement.join("inputs.json").exists(),
            "replacement must not follow the later parent alias"
        );
    }

    /// A drive-relative destination uses that drive's current directory, not
    /// its root. The root itself must remain untouched.
    #[cfg(windows)]
    #[test]
    fn inputs_drive_relative_destination_uses_drive_current_directory() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::inputs_drive_relative_destination_uses_drive_current_directory"
            ),
            &[],
        ) {
            return;
        }
        struct CurrentDirRestore(std::path::PathBuf);
        impl Drop for CurrentDirRestore {
            fn drop(&mut self) {
                std::env::set_current_dir(&self.0).expect("restore test working directory");
            }
        }
        let fixture = tempfile::tempdir().unwrap();
        let directory = std::path::absolute(fixture.path()).unwrap();
        let restore = CurrentDirRestore(std::env::current_dir().unwrap());
        let drive = match directory.components().next() {
            Some(std::path::Component::Prefix(prefix)) => match prefix.kind() {
                std::path::Prefix::Disk(drive) | std::path::Prefix::VerbatimDisk(drive) => {
                    char::from(drive)
                }
                other => panic!("drive-relative control requires a disk path, got {other:?}"),
            },
            _ => panic!("drive-relative control requires a disk-prefixed tempdir"),
        };
        std::env::set_current_dir(&directory).unwrap();
        let root = std::path::PathBuf::from(format!("{drive}:\\inputs.json"));
        let relative = std::path::PathBuf::from(format!("{drive}:inputs.json"));
        let before = std::fs::read(&root).ok();
        publish_inputs_json(&relative, |writer| {
            writer.write_all(b"drive-current")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            std::fs::read(directory.join("inputs.json")).unwrap(),
            b"drive-current"
        );
        assert_eq!(std::fs::read(root).ok(), before);
        drop(restore);
        fixture
            .close()
            .expect("restore the working directory and remove the drive-relative fixture");
    }

    /// A final junction is a directory, not a replaceable file destination.
    /// Publication must fail closed without following it or leaving staging.
    #[cfg(windows)]
    #[test]
    fn inputs_publication_refuses_a_junction_leaf_without_following_it() {
        use std::os::windows::fs::MetadataExt as _;

        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("outside");
        std::fs::create_dir_all(&target).unwrap();
        let target_payload = target.join("must-survive.json");
        std::fs::write(&target_payload, b"outside must survive").unwrap();
        let path = directory.path().join("inputs.json");
        link_junction(&path, &target);

        publish_inputs_json(&path, |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .expect_err("a directory junction must fail closed");

        assert_eq!(
            std::fs::read(target_payload).unwrap(),
            b"outside must survive"
        );
        let metadata = std::fs::symlink_metadata(&path).unwrap();
        assert!(metadata.file_type().is_symlink());
        const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        assert_ne!(metadata.file_attributes() & FILE_ATTRIBUTE_DIRECTORY, 0);
        assert_ne!(metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT, 0);
        assert_eq!(
            std::fs::read_dir(directory.path()).unwrap().count(),
            2,
            "only the refused junction and its untouched target may remain"
        );

        std::fs::remove_dir(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let inside = path.join("must-survive.json");
        std::fs::write(&inside, b"directory must survive").unwrap();
        publish_inputs_json(&path, |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .expect_err("an ordinary directory must also fail closed");
        assert_eq!(std::fs::read(&inside).unwrap(), b"directory must survive");
        assert!(std::fs::symlink_metadata(&path).unwrap().is_dir());
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 2);
    }

    /// A final symlink is a directory entry to replace, never a target to write
    /// through. This is the Unix no-follow counterpart of the handle-relative
    /// Windows replacement used by the publisher.
    #[cfg(unix)]
    #[test]
    fn inputs_publication_replaces_a_symlink_leaf_without_following_it() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("outside.json");
        let path = directory.path().join("inputs.json");
        std::fs::write(&target, b"outside must survive").unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();

        publish_inputs_json(&path, |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .unwrap();

        assert_eq!(std::fs::read(&target).unwrap(), b"outside must survive");
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        assert!(std::fs::symlink_metadata(&path).unwrap().is_file());
    }

    /// A same-pid staged name held by another writer is skipped, never truncated
    /// or renamed. Include a predictable same-pid name as a control: the
    /// allocator must leave that foreign file untouched as well.
    #[test]
    fn inputs_staging_forced_collisions_preserve_held_files() {
        use aiperf_core::fsio::staging_name::{force_ordinals_from, staging_name};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nested/inputs.json");
        let parent = path.parent().unwrap();
        std::fs::create_dir_all(parent).unwrap();
        let pid = std::process::id();
        for ordinal in 70..73 {
            std::fs::write(
                parent.join(staging_name("inputs.json", pid, ordinal)),
                format!("foreign-{ordinal}"),
            )
            .unwrap();
        }
        let former_predictable = parent.join(format!(".inputs.json.{pid}.partial"));
        std::fs::write(&former_predictable, b"foreign-predictable").unwrap();

        let forced = force_ordinals_from(70);
        publish_inputs_json(&path, |writer| {
            writer.write_all(br#"{"data":[]}"#)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(forced.next_ordinal(), 74, "three collisions and one create");
        drop(forced);

        assert_eq!(std::fs::read(&path).unwrap(), br#"{"data":[]}"#);
        for ordinal in 70..73 {
            assert_eq!(
                std::fs::read(parent.join(staging_name("inputs.json", pid, ordinal))).unwrap(),
                format!("foreign-{ordinal}").as_bytes()
            );
        }
        assert_eq!(
            std::fs::read(&former_predictable).unwrap(),
            b"foreign-predictable"
        );
        assert_eq!(std::fs::read_dir(parent).unwrap().count(), 5);
    }

    /// Force two publishers to overlap around one another's rename. The first
    /// writer resumes only after the second publish returns, so a shared
    /// same-pid staging name would deterministically lose its path and let the
    /// first writer modify the already-public inode. Exclusive staging makes both
    /// publishes succeed and the first one's complete document wins last.
    #[test]
    fn inputs_two_publishers_never_share_a_staging_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        let (first_started_tx, first_started_rx) = std::sync::mpsc::channel();
        let (second_done_tx, second_done_rx) = std::sync::mpsc::channel();

        let (first_result, second_result) = std::thread::scope(|scope| {
            let first_path = path.clone();
            let first = scope.spawn(move || {
                publish_inputs_json(&first_path, |writer| {
                    writer.write_all(b"first")?;
                    first_started_tx.send(()).unwrap();
                    second_done_rx.recv().unwrap();
                    writer.write_all(b"-second")?;
                    Ok(())
                })
            });
            let second_path = path.clone();
            let second = scope.spawn(move || {
                let result = publish_inputs_json(&second_path, |writer| {
                    first_started_rx.recv().unwrap();
                    writer.write_all(b"replacement")?;
                    Ok(())
                });
                second_done_tx.send(()).unwrap();
                result
            });
            (first.join().unwrap(), second.join().unwrap())
        });

        first_result.unwrap();
        second_result.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"first-second");
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    /// The staged file is fsynced before the rename: an injected file-sync
    /// failure must therefore leave the destination untouched. The failpoint
    /// lives inside the production sync helper, so deleting that helper call
    /// also removes the injected failure and makes this test fail.
    #[test]
    fn inputs_file_sync_failure_occurs_before_the_rename() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                inject_inputs_file_sync_failure(false);
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        std::fs::write(&path, b"previous complete document").unwrap();
        inject_inputs_file_sync_failure(true);
        let _reset = Reset;
        let error = write_inputs_json(&path, &one_input_session()).unwrap_err();
        assert!(
            format!("{error:#}").contains("injected inputs file sync failure"),
            "{error:#}"
        );
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"previous complete document",
            "the sync failure must precede the rename, so the previous document survives"
        );
        let siblings: Vec<_> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(
            siblings,
            [std::ffi::OsString::from("inputs.json")],
            "the post-sync, pre-rename failure must remove the staging sibling"
        );
    }

    /// Once the rename completes, failure cleanup must never delete the
    /// destination it just published, even if a later fallible step returns.
    #[test]
    fn inputs_post_rename_failure_never_deletes_destination() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                inject_inputs_after_rename_failure(false);
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        std::fs::write(&path, b"previous complete document").unwrap();
        inject_inputs_after_rename_failure(true);
        let _reset = Reset;
        let error = publish_inputs_json(&path, |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("injected post-rename failure"),
            "{error:#}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    /// A directory-sync failure after the rename is reported distinctly: the
    /// document is already published, so the caller must not read the error as
    /// "no artifact".
    #[test]
    fn inputs_directory_sync_failure_reports_published_but_unconfirmed() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::results_layout::inject_directory_sync_failure(false);
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        crate::results_layout::inject_directory_sync_failure(true);
        let _reset = Reset;
        let error = write_inputs_json(&path, &one_input_session()).unwrap_err();
        let state = error
            .downcast_ref::<InputsCommitStateError>()
            .expect("a post-rename directory-sync failure must be distinguishable");
        assert!(state.destination_may_exist);
        assert_eq!(state.inputs_path, path);
        assert!(
            path.exists(),
            "the rename already published the document before the directory sync"
        );
    }

    /// The engine call sites continue past a published-but-unsynced document:
    /// the helper consumes `InputsCommitStateError` and returns `Ok`, while any
    /// other error still propagates so a real publication failure fails the run.
    #[test]
    fn unconfirmed_publication_is_degraded_and_other_errors_propagate() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::results_layout::inject_directory_sync_failure(false);
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inputs.json");
        crate::results_layout::inject_directory_sync_failure(true);
        let _reset = Reset;
        let error = write_inputs_json(&path, &one_input_session()).unwrap_err();
        assert!(error.is::<InputsCommitStateError>());
        let (tolerated, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            tolerate_unconfirmed_inputs_publication(error, "test")
        });
        tolerated.expect("a published-but-unsynced document must not fail the caller");
        assert!(path.exists(), "the document stays published");
        assert!(logs.contains("context=\"test\""), "{logs}");
        assert!(logs.contains(&path.display().to_string()), "{logs}");
        assert!(logs.contains("injected directory sync failure"), "{logs}");

        // A genuine publication failure is not swallowed.
        let error = anyhow::anyhow!("real publish failure");
        let propagated = tolerate_unconfirmed_inputs_publication(error, "test")
            .expect_err("an unrelated error must propagate");
        assert!(format!("{propagated:#}").contains("real publish failure"));
    }
}

#[cfg(test)]
#[path = "../../benches/records/support/exporter_measurement.rs"]
mod exporter_measurement;
