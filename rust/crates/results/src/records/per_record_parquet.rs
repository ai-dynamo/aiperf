// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wide per-request Parquet artifact.
//!
//! The runner writes row-oriented per-request `profile_export.jsonl`, one object
//! per request with the shape `{metadata, metrics{tag:{value,unit}},
//! trace_data?, error}`. That shape is fine for streaming/replay but awkward for
//! analytical queries over millions of records. This module writes the same data
//! columnarly: one Parquet row per request, one nullable
//! `Float64` column per catalog record-metric, so a run can be analyzed
//! column-wise without reshaping the JSONL.
//!
//! # Module boundary
//! This module is the Parquet half of the `records` module, which owns
//! the per-record artifacts. The runner maps each of its `CapturedRecord`s into
//! the shared
//! [`PerRecordRow`](crate::records::per_record_parquet::PerRecordRow) and calls
//! [`write_per_record_parquet`](crate::records::per_record_parquet::write_per_record_parquet);
//! no metric or error logic is duplicated across the boundary.
//!
//! # Schema
//! Byte identity is not a target. The target is a correct, stable, self-describing
//! schema that is a faithful projection of the versioned per-record JSONL row
//! (`records`' `RecordRow`): a fixed metadata head carrying every
//! `RecordMetadata` field under its JSONL wire name and in JSONL key order, one
//! metric column per
//! [`record_metric_columns`](aiperf_core::model::metrics::record_metric_columns)
//! entry (catalog order, null when the request produced no finite value), the
//! top-level `spec_decode_acceptance` / `load_report` objects as JSON-encoded
//! Utf8 columns (their subtrees are map/vector-shaped, so a flat column per leaf
//! would be mostly-null noise; the JSON cell is byte-identical to the JSONL
//! subtree), a fixed error tail covering the full JSONL `error` object, and —
//! only when `include_trace` — flat `trace_*` HTTP-timing columns matching the
//! JSONL `trace_data` fields. Per-metric units are
//! constant, so they live in the `aiperf.units` file metadata rather than a
//! redundant per-row column.
//!
//! Both per-record artifacts stamp one shared schema version,
//! [`RECORDS_SCHEMA_VERSION`](aiperf_core::model::metrics::RECORDS_SCHEMA_VERSION): the
//! Parquet file carries it as `aiperf.schema_version` key-value metadata, and
//! the records side treats it as the `RecordRow` wire-shape version. A
//! cross-module drift test in `records` writes both artifacts for a
//! fully-populated record and fails when the two projections diverge, so a
//! field added to one side without the other is a build failure, not a silent
//! skew.
//!
//! Metric columns follow
//! [`record_metric_columns`](aiperf_core::model::metrics::record_metric_columns) in
//! catalog order; metadata and trace fields use fixed columns.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow::array::{ArrayRef, BooleanArray, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;

use aiperf_core::model::exchange::dispatch::ObservedLoadReport;
use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
use aiperf_core::model::metrics::RECORDS_SCHEMA_VERSION;

use crate::records::parquet_util::{float_column, string_column, writer_properties};

// The per-record metric column set is shared with the records CSV writer and is
// derived from the catalog, so it lives (ungated) in `aiperf_core::model::metrics`. Re-exported
// here as `PerRecordMetricColumn`.
pub(crate) use aiperf_core::model::metrics::RecordMetricColumn as PerRecordMetricColumn;

/// Flat HTTP-timing fields shared with `records.rs::trace_value`. Present on a
/// [`PerRecordRow`] only when
/// trace capture is enabled; every field is nullable in the emitted columns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PerRecordTrace {
    pub stream_setup_ns: Option<i64>,
    pub blocked_ns: Option<i64>,
    pub dns_lookup_ns: Option<i64>,
    pub connecting_ns: Option<i64>,
    pub sending_ns: Option<i64>,
    pub waiting_ns: Option<i64>,
    pub receiving_ns: Option<i64>,
    pub duration_ns: Option<i64>,
    pub connection_reused: Option<bool>,
    pub data_sent_bytes: Option<i64>,
    pub data_received_bytes: Option<i64>,
    pub chunks_sent: Option<i64>,
    pub chunks_received: Option<i64>,
}

/// One request's wide row prior to columnarization.
///
/// Crate-neutral: the runner fills this from its `CapturedRecord` (metadata +
/// projected metrics + classified error), and this module owns the arrow/parquet
/// assembly. The field set is the per-record JSONL `RecordRow` surface,
/// field-for-field under the JSONL wire names: every `RecordMetadata` member,
/// the top-level `spec_decode_acceptance` / `load_report` objects, and the full
/// `error` object including `cause` / `cause_chain`. The cross-crate drift test
/// in `records` fails when either side grows a field the other lacks.
/// `metrics` maps a catalog metric tag to its finite value; a tag absent
/// from the map becomes a null cell in that metric's column, matching the JSONL's
/// metric-absence semantics.
#[derive(Debug, Clone, Default)]
pub struct PerRecordRow {
    pub session_num: u64,
    pub x_request_id: String,
    pub x_correlation_id: String,
    pub conversation_id: Option<String>,
    pub turn_index: u32,
    /// Oracle `agent_depth` (0 for root sessions and non-DAG records, parent
    /// depth + 1 for branch children), matching the JSONL `metadata.agent_depth`.
    pub agent_depth: u32,
    /// Lineage parent's correlation id on post-turn FORK/SPAWN branch records.
    pub parent_correlation_id: Option<String>,
    /// Lineage root's correlation id (a root session's own), matching the JSONL
    /// `metadata.root_correlation_id`.
    pub root_correlation_id: Option<String>,
    /// Planned agent-workload facts (`generated_agent` only), matching the
    /// JSONL `metadata.agent_request_class` .. `metadata.predecessor_failed`
    /// keys; `tool_classes` is a JSON-array cell. The planned output budget is
    /// not a column.
    pub agent: Option<aiperf_core::model::metrics::ingest::AgentRecordFields>,
    pub credit_issued_ns: Option<i64>,
    pub request_start_ns: i64,
    pub first_token_ns: Option<i64>,
    pub request_end_ns: i64,
    /// UTC epoch metadata; null under a virtual clock or failed projection.
    pub credit_issued_wall_ns: Option<i64>,
    pub request_start_wall_ns: Option<i64>,
    /// UTC epoch at which the 2xx response was established, matching the
    /// JSONL `metadata.request_ack_ns`.
    pub request_ack_wall_ns: Option<i64>,
    /// UTC epoch of the last content response (transport terminal when none),
    /// matching the JSONL `metadata.request_end_ns`.
    pub request_end_wall_ns: Option<i64>,
    /// Identity of the worker that executed the request, matching the JSONL
    /// `metadata.worker_id`.
    pub worker_id: String,
    /// Stable selected inference route, when reported by the transport.
    pub actual_transport_route: Option<String>,
    /// Stable pre-application fallback reason, when an alternative route ran.
    pub transport_fallback_reason: Option<String>,
    /// Dense global dispatch ordinal, matching the JSONL
    /// `metadata.global_dispatch_index`. `None` for a record the workload assigned
    /// no ordinal, which becomes a null cell rather than a fabricated position.
    pub global_dispatch_index: Option<i64>,
    /// Owning worker's per-worker assignment ordinal, matching the JSONL
    /// `metadata.worker_assignment_index`.
    pub worker_assignment_index: Option<i64>,
    /// Identity of the processor that produced the record, matching the JSONL
    /// `metadata.record_processor_id`.
    pub record_processor_id: String,
    /// Serialized [`aiperf_core::model::metrics::Phase`] (`"warmup"` / `"profiling"`).
    pub benchmark_phase: &'static str,
    /// Ordinal of the phase this record ran in, when the run declared phases.
    pub phase_index: Option<i64>,
    /// Author-declared phase name, when the run declared phases.
    pub phase_name: Option<String>,
    /// Phase kind label (e.g. warmup/steady), when the run declared phases.
    pub phase_kind: Option<String>,
    /// Per-phase profiling ordinal, when the run declared phases.
    pub profiling_index: Option<i64>,
    pub was_cancelled: bool,
    pub cancellation_time_ns: Option<i64>,
    pub cancellation_time_wall_ns: Option<i64>,
    /// JSONL `metadata.outside_slice`: a loop scenario sent this request for
    /// load, not for measurement. The JSONL row omits a `false`; the column
    /// always carries the value.
    pub outside_slice: bool,
    /// JSONL `metadata.slice_lane`: the loop lane whose slice holds this
    /// request; null outside a slice.
    pub slice_lane: Option<i64>,
    /// JSONL `metadata.context_overflow_skip`; always `false` on records-side
    /// rows (flagged records never reach either per-record artifact).
    pub context_overflow_skip: bool,
    /// Whether this request was a non-generating prewarm (authored `generate: false`).
    /// Excluded from every aggregate.
    pub is_prewarm: bool,
    /// Loader-specific origin label (Weka reconstruction kind, SPEED-Bench
    /// category), matching the JSONL `metadata.source_kind`.
    pub source_kind: Option<String>,
    /// Original trace identifier, distinct from the runtime conversation id.
    pub source_trace_id: Option<String>,
    /// Original outer request position, not the replay turn index.
    pub source_outer_idx: Option<i64>,
    /// Original nested request position, when present.
    pub source_inner_idx: Option<i64>,
    /// Metric tag → finite value. Missing tag ⇒ null cell in that column.
    pub metrics: BTreeMap<String, f64>,
    /// Engine-neutral speculative-decoding acceptance facts, matching the JSONL
    /// top-level `spec_decode_acceptance` object. Columnarized as one JSON-encoded
    /// Utf8 cell, byte-identical to the JSONL subtree.
    pub spec_decode_acceptance: Option<ObservedSpecDecodeAcceptance>,
    /// Server-reported ORCA endpoint load, matching the JSONL top-level
    /// `load_report` object; columnarized as one JSON-encoded Utf8 cell.
    pub load_report: Option<ObservedLoadReport>,
    /// HTTP or pseudo-status code; `Some(499)` for post-send cancellation.
    pub error_code: Option<u16>,
    /// Stable error type shared with the JSONL row (the AWS eventstream
    /// reader's free-form labels make this non-static).
    pub error_type: Option<String>,
    pub error_message: Option<String>,
    /// Wrapped root cause's display text, matching the JSONL `error.cause`.
    pub error_cause: Option<String>,
    /// Error-type names from this error's type to the root cause's type,
    /// matching the JSONL `error.cause_chain`; columnarized as a JSON array cell.
    pub error_cause_chain: Option<Vec<String>>,
    /// Flat HTTP timing; `Some` only when trace capture is enabled.
    pub trace: Option<PerRecordTrace>,
}

/// Write the wide per-record Parquet file.
///
/// `columns` is the ordered metric column set (typically
/// `record_metric_columns`);
/// `include_trace` toggles the trailing `trace_*` columns (schema-affecting, so it
/// must match how the rows were built). An empty `rows` writes no file. Zstd compression matches
/// the sibling server-metrics sink.
pub fn write_per_record_parquet(
    path: &Path,
    rows: &[PerRecordRow],
    columns: &[PerRecordMetricColumn],
    include_trace: bool,
) -> Result<()> {
    if rows.is_empty() {
        return crate::records::writers::discard_previous_record_artifact(
            path,
            "per-record parquet",
        );
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| {
            format!("creating per-record parquet directory {}", parent.display())
        })?;
    }
    let schema = build_schema(columns, include_trace);
    let batch = build_record_batch(&schema, rows, columns, include_trace)?;
    write_parquet(path, schema, &batch)
        .with_context(|| format!("writing per-record parquet {}", path.display()))
}

/// Build the arrow schema: fixed metadata head in JSONL `RecordMetadata` key
/// order (under the JSONL wire names), metric columns, the top-level
/// `spec_decode_acceptance` / `load_report` JSON columns, the fixed error tail,
/// and (when requested) the trace tail. All metric/error/trace/optional columns
/// are nullable. The `aiperf.units` and `aiperf.schema_version` metadata is
/// attached here.
fn build_schema(columns: &[PerRecordMetricColumn], include_trace: bool) -> Arc<Schema> {
    let mut fields = vec![
        Field::new("session_num", DataType::Int64, false),
        Field::new("x_request_id", DataType::Utf8, false),
        Field::new("x_correlation_id", DataType::Utf8, false),
        Field::new("conversation_id", DataType::Utf8, true),
        Field::new("turn_index", DataType::Int64, false),
        Field::new("source_kind", DataType::Utf8, true),
        Field::new("source_trace_id", DataType::Utf8, true),
        Field::new("source_outer_idx", DataType::Int64, true),
        Field::new("source_inner_idx", DataType::Int64, true),
        Field::new("credit_issued_ns", DataType::Int64, true),
        Field::new("request_start_ns", DataType::Int64, true),
        Field::new("request_ack_ns", DataType::Int64, true),
        Field::new("request_end_ns", DataType::Int64, true),
        Field::new("worker_id", DataType::Utf8, false),
        Field::new("record_processor_id", DataType::Utf8, false),
        Field::new("benchmark_phase", DataType::Utf8, false),
        Field::new("phase_index", DataType::Int64, true),
        Field::new("profiling_index", DataType::Int64, true),
        Field::new("phase_name", DataType::Utf8, true),
        Field::new("phase_kind", DataType::Utf8, true),
        Field::new("was_cancelled", DataType::Boolean, false),
        Field::new("cancellation_time_ns", DataType::Int64, true),
        Field::new("outside_slice", DataType::Boolean, false),
        Field::new("slice_lane", DataType::Int64, true),
        Field::new("context_overflow_skip", DataType::Boolean, false),
        Field::new("agent_depth", DataType::Int64, false),
        Field::new("parent_correlation_id", DataType::Utf8, true),
        Field::new("root_correlation_id", DataType::Utf8, true),
        Field::new("agent_request_class", DataType::Utf8, true),
        Field::new("compaction_operation_id", DataType::Utf8, true),
        Field::new("compaction_attempt", DataType::Int64, true),
        Field::new("compaction_expected_effect", DataType::Utf8, true),
        Field::new("input_trigger", DataType::Utf8, true),
        Field::new("tool_classes", DataType::Utf8, true),
        Field::new("planned_input_tokens", DataType::Int64, true),
        Field::new("predecessor_failed", DataType::Boolean, true),
        Field::new("cancelled_by_plan", DataType::Boolean, true),
        Field::new("credit_issued_monotonic_ns", DataType::Int64, true),
        Field::new("request_start_monotonic_ns", DataType::Int64, false),
        Field::new("first_token_monotonic_ns", DataType::Int64, true),
        Field::new("request_end_monotonic_ns", DataType::Int64, false),
        Field::new("cancellation_time_monotonic_ns", DataType::Int64, true),
        Field::new("actual_transport_route", DataType::Utf8, true),
        Field::new("transport_fallback_reason", DataType::Utf8, true),
        Field::new("global_dispatch_index", DataType::Int64, true),
        Field::new("worker_assignment_index", DataType::Int64, true),
        Field::new("is_prewarm", DataType::Boolean, false),
    ];
    for column in columns {
        fields.push(Field::new(&column.tag, DataType::Float64, true));
    }
    fields.extend([
        Field::new("spec_decode_acceptance", DataType::Utf8, true),
        Field::new("load_report", DataType::Utf8, true),
        Field::new("error_code", DataType::Int64, true),
        Field::new("error_type", DataType::Utf8, true),
        Field::new("error_message", DataType::Utf8, true),
        Field::new("error_cause", DataType::Utf8, true),
        Field::new("error_cause_chain", DataType::Utf8, true),
    ]);
    if include_trace {
        for name in TRACE_INT_COLUMNS {
            fields.push(Field::new(*name, DataType::Int64, true));
        }
        fields.push(Field::new(
            "trace_connection_reused",
            DataType::Boolean,
            true,
        ));
    }

    Arc::new(Schema::new_with_metadata(fields, build_metadata(columns)))
}

/// Int64 trace columns in emission order. `trace_connection_reused` (Boolean) is
/// appended after these by the schema/batch builders.
const TRACE_INT_COLUMNS: &[&str] = &[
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
];

/// File key-value metadata: schema version, crate version, and the constant
/// per-metric units map (units are per-metric constant, so they belong here rather
/// than in a redundant per-row column).
fn build_metadata(columns: &[PerRecordMetricColumn]) -> HashMap<String, String> {
    let units: BTreeMap<&str, &str> = columns
        .iter()
        .map(|column| (column.tag.as_str(), column.unit.as_str()))
        .collect();
    let mut metadata = HashMap::new();
    metadata.insert(
        "aiperf.schema_version".to_string(),
        RECORDS_SCHEMA_VERSION.to_string(),
    );
    metadata.insert(
        "aiperf.version".to_string(),
        env!("CARGO_PKG_VERSION").to_string(),
    );
    metadata.insert(
        "aiperf.units".to_string(),
        serde_json::to_string(&units).unwrap_or_else(|_| "{}".to_string()),
    );
    metadata
}

/// Columnarize the rows against the schema, in the schema's column order.
fn build_record_batch(
    schema: &Arc<Schema>,
    rows: &[PerRecordRow],
    columns: &[PerRecordMetricColumn],
    include_trace: bool,
) -> Result<RecordBatch> {
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());

    // Fixed metadata head, in the schema's (JSONL wire) order.
    //
    // Every string column borrows from the row: `string_column` copies into the
    // Arrow values buffer, so an owned `String` per row per column would be a
    // wasted allocation on every row-group flush.
    arrays.push(int_column(rows.iter().map(|r| Some(r.session_num as i64))));
    arrays.push(string_column(
        rows.iter().map(|r| Some(r.x_request_id.as_str())),
    ));
    arrays.push(string_column(
        rows.iter().map(|r| Some(r.x_correlation_id.as_str())),
    ));
    arrays.push(string_column(
        rows.iter().map(|r| r.conversation_id.as_deref()),
    ));
    arrays.push(int_column(rows.iter().map(|r| Some(r.turn_index as i64))));
    arrays.push(string_column(rows.iter().map(|r| r.source_kind.as_deref())));
    arrays.push(string_column(
        rows.iter().map(|r| r.source_trace_id.as_deref()),
    ));
    arrays.push(int_column(rows.iter().map(|r| r.source_outer_idx)));
    arrays.push(int_column(rows.iter().map(|r| r.source_inner_idx)));
    arrays.push(int_column(rows.iter().map(|r| r.credit_issued_wall_ns)));
    arrays.push(int_column(rows.iter().map(|r| r.request_start_wall_ns)));
    arrays.push(int_column(rows.iter().map(|r| r.request_ack_wall_ns)));
    arrays.push(int_column(rows.iter().map(|r| r.request_end_wall_ns)));
    arrays.push(string_column(
        rows.iter().map(|r| Some(r.worker_id.as_str())),
    ));
    arrays.push(string_column(
        rows.iter().map(|r| Some(r.record_processor_id.as_str())),
    ));
    arrays.push(string_column(rows.iter().map(|r| Some(r.benchmark_phase))));
    arrays.push(int_column(rows.iter().map(|r| r.phase_index)));
    arrays.push(int_column(rows.iter().map(|r| r.profiling_index)));
    arrays.push(string_column(rows.iter().map(|r| r.phase_name.as_deref())));
    arrays.push(string_column(rows.iter().map(|r| r.phase_kind.as_deref())));
    arrays.push(bool_column(rows.iter().map(|r| Some(r.was_cancelled))));
    arrays.push(int_column(rows.iter().map(|r| r.cancellation_time_wall_ns)));
    arrays.push(bool_column(rows.iter().map(|r| Some(r.outside_slice))));
    arrays.push(int_column(rows.iter().map(|r| r.slice_lane)));
    arrays.push(bool_column(
        rows.iter().map(|r| Some(r.context_overflow_skip)),
    ));
    arrays.push(int_column(rows.iter().map(|r| Some(r.agent_depth as i64))));
    arrays.push(string_column(
        rows.iter().map(|r| r.parent_correlation_id.as_deref()),
    ));
    arrays.push(string_column(
        rows.iter().map(|r| r.root_correlation_id.as_deref()),
    ));
    // A fn, not a closure: a closure cannot tie its return lifetime to its
    // argument's.
    fn agent(r: &PerRecordRow) -> Option<&aiperf_core::model::metrics::ingest::AgentRecordFields> {
        r.agent.as_ref()
    }
    arrays.push(string_column(
        rows.iter()
            .map(|r| agent(r).and_then(|a| a.request_class.as_deref())),
    ));
    arrays.push(string_column(rows.iter().map(|r| {
        agent(r).and_then(|a| a.compaction_operation_id.as_deref())
    })));
    arrays.push(int_column(rows.iter().map(|r| {
        agent(r)
            .and_then(|a| a.compaction_attempt)
            .map(|value| i64::try_from(value).unwrap_or(i64::MAX))
    })));
    arrays.push(string_column(rows.iter().map(|r| {
        agent(r).and_then(|a| a.compaction_expected_effect.as_deref())
    })));
    arrays.push(string_column(
        rows.iter()
            .map(|r| agent(r).and_then(|a| a.input_trigger.as_deref())),
    ));
    let tool_class_cells = rows
        .iter()
        .map(|r| {
            agent(r)
                .and_then(|a| a.tool_classes.as_ref())
                .map(serde_json::to_string)
                .transpose()
                .context("encoding tool_classes column cell")
        })
        .collect::<Result<Vec<_>>>()?;
    arrays.push(string_column(
        tool_class_cells.iter().map(|cell| cell.as_deref()),
    ));
    arrays.push(int_column(rows.iter().map(|r| {
        agent(r)
            .and_then(|a| a.planned_input_tokens)
            .map(|value| i64::try_from(value).unwrap_or(i64::MAX))
    })));
    arrays.push(bool_column(
        rows.iter()
            .map(|r| agent(r).and_then(|a| a.predecessor_failed)),
    ));
    arrays.push(bool_column(rows.iter().map(|r| {
        agent(r)
            .is_some_and(aiperf_core::model::metrics::ingest::AgentRecordFields::is_planned_abort)
            .then_some(r.was_cancelled)
    })));
    arrays.push(int_column(rows.iter().map(|r| r.credit_issued_ns)));
    arrays.push(int_column(rows.iter().map(|r| Some(r.request_start_ns))));
    arrays.push(int_column(rows.iter().map(|r| r.first_token_ns)));
    arrays.push(int_column(rows.iter().map(|r| Some(r.request_end_ns))));
    arrays.push(int_column(rows.iter().map(|r| r.cancellation_time_ns)));
    arrays.push(string_column(
        rows.iter().map(|r| r.actual_transport_route.as_deref()),
    ));
    arrays.push(string_column(
        rows.iter().map(|r| r.transport_fallback_reason.as_deref()),
    ));
    arrays.push(int_column(rows.iter().map(|r| r.global_dispatch_index)));
    arrays.push(int_column(rows.iter().map(|r| r.worker_assignment_index)));
    arrays.push(bool_column(rows.iter().map(|r| Some(r.is_prewarm))));

    for column in columns {
        arrays.push(float_column(
            rows.iter().map(|r| r.metrics.get(&column.tag).copied()),
        ));
    }

    // Top-level nested objects: JSON-encoded at the column edge with the same
    // serde_json serializer the JSONL writer uses, so the cell is the identical
    // subtree. Encoding is fallible (a non-finite float in a report map fails
    // exactly as it would on the JSONL side), so collect before columnizing.
    let spec_decode_cells = rows
        .iter()
        .map(|r| {
            r.spec_decode_acceptance
                .as_ref()
                .map(serde_json::to_string)
                .transpose()
                .context("encoding spec_decode_acceptance column cell")
        })
        .collect::<Result<Vec<_>>>()?;
    arrays.push(string_column(
        spec_decode_cells.iter().map(|cell| cell.as_deref()),
    ));
    let load_report_cells = rows
        .iter()
        .map(|r| {
            r.load_report
                .as_ref()
                .map(serde_json::to_string)
                .transpose()
                .context("encoding load_report column cell")
        })
        .collect::<Result<Vec<_>>>()?;
    arrays.push(string_column(
        load_report_cells.iter().map(|cell| cell.as_deref()),
    ));

    arrays.push(int_column(rows.iter().map(|r| r.error_code.map(i64::from))));
    arrays.push(string_column(rows.iter().map(|r| r.error_type.as_deref())));
    arrays.push(string_column(
        rows.iter().map(|r| r.error_message.as_deref()),
    ));
    arrays.push(string_column(rows.iter().map(|r| r.error_cause.as_deref())));
    let cause_chain_cells = rows
        .iter()
        .map(|r| {
            r.error_cause_chain
                .as_ref()
                .map(serde_json::to_string)
                .transpose()
                .context("encoding error_cause_chain column cell")
        })
        .collect::<Result<Vec<_>>>()?;
    arrays.push(string_column(
        cause_chain_cells.iter().map(|cell| cell.as_deref()),
    ));

    if include_trace {
        // Absent trace ⇒ null across every trace column for that row.
        let trace_int = |select: fn(&PerRecordTrace) -> Option<i64>| -> ArrayRef {
            int_column(rows.iter().map(|r| r.trace.as_ref().and_then(select)))
        };
        arrays.push(trace_int(|t| t.stream_setup_ns));
        arrays.push(trace_int(|t| t.blocked_ns));
        arrays.push(trace_int(|t| t.dns_lookup_ns));
        arrays.push(trace_int(|t| t.connecting_ns));
        arrays.push(trace_int(|t| t.sending_ns));
        arrays.push(trace_int(|t| t.waiting_ns));
        arrays.push(trace_int(|t| t.receiving_ns));
        arrays.push(trace_int(|t| t.duration_ns));
        arrays.push(trace_int(|t| t.data_sent_bytes));
        arrays.push(trace_int(|t| t.data_received_bytes));
        arrays.push(trace_int(|t| t.chunks_sent));
        arrays.push(trace_int(|t| t.chunks_received));
        arrays.push(bool_column(
            rows.iter()
                .map(|r| r.trace.as_ref().and_then(|t| t.connection_reused)),
        ));
    }

    RecordBatch::try_new(schema.clone(), arrays)
        .context("assembling per-record parquet record batch")
}

/// Build a nullable Int64 column.
fn int_column<I: Iterator<Item = Option<i64>>>(values: I) -> ArrayRef {
    Arc::new(Int64Array::from_iter(values)) as ArrayRef
}

/// Build a nullable Boolean column.
fn bool_column<I: Iterator<Item = Option<bool>>>(values: I) -> ArrayRef {
    Arc::new(BooleanArray::from_iter(values)) as ArrayRef
}

/// Write the record batch to Parquet with Zstd compression and file-level
/// key-value metadata copied from the schema.
fn write_parquet(path: &Path, schema: Arc<Schema>, batch: &RecordBatch) -> Result<()> {
    crate::records::parquet_util::write_parquet_table(path, schema, batch, "per-record parquet")
}

/// Default row-group row bound for the incremental streaming writer. Each buffer
/// of up to this many rows is flushed as one Parquet row group and dropped, so
/// peak writer memory is O(bound) rather than O(records).
pub const DEFAULT_ROW_GROUP_ROWS: usize = 4096;

/// Incremental, bounded-memory sibling of
/// [`write_per_record_parquet`].
///
/// The one-shot
/// [`write_per_record_parquet`]
/// columnarizes ALL rows into one
/// in-memory `RecordBatch`, which requires the caller to retain every record
/// until run end. This writer instead buffers a bounded window of
/// [`PerRecordRow`]s, flushes
/// each full window as one Parquet **row group** via a
/// held-open [`ArrowWriter`], and clears the buffer — so a fold-and-drop caller
/// can push each record at completion and immediately drop it, bounding peak
/// memory at the buffer size.
///
/// The emitted schema, per-metric column set, Zstd codec, and file metadata are
/// byte-for-byte the same builders
/// [`write_per_record_parquet`]
/// uses; only the
/// physical row-group chunking differs (an internal detail with no bearing on the
/// logical row set — see the parity test). Rows are appended in the order they are
/// pushed (completion order for the fold path), which is the accepted decision for
/// streamed per-record artifacts.
///
/// File creation is lazy: an instance that is finished without a single pushed row
/// leaves no file, matching
/// [`write_per_record_parquet`]'s
/// empty-rows contract.
pub struct StreamingPerRecordParquetWriter {
    path: PathBuf,
    schema: Arc<Schema>,
    columns: Vec<PerRecordMetricColumn>,
    include_trace: bool,
    buffer: Vec<PerRecordRow>,
    row_group_rows: usize,
    writer: Option<ArrowWriter<File>>,
    publication: Option<File>,
}

impl StreamingPerRecordParquetWriter {
    /// Build a streaming writer for `path` over the ordered metric `columns`
    /// (typically
    /// `record_metric_columns`);
    /// `include_trace` toggles the trailing
    /// `trace_*` columns (schema-affecting, so it must match how rows are built).
    /// `row_group_rows` bounds each row group; it is clamped to at least 1. No file
    /// is created until the first row is flushed.
    pub fn new(
        path: PathBuf,
        columns: Vec<PerRecordMetricColumn>,
        include_trace: bool,
        row_group_rows: usize,
    ) -> Self {
        let schema = build_schema(&columns, include_trace);
        Self {
            path,
            schema,
            columns,
            include_trace,
            buffer: Vec::new(),
            row_group_rows: row_group_rows.max(1),
            writer: None,
            publication: None,
        }
    }

    /// Append one row, flushing a row group once the buffer reaches the bound.
    pub fn push(&mut self, row: PerRecordRow) -> Result<()> {
        self.buffer.push(row);
        if self.buffer.len() >= self.row_group_rows {
            self.flush_row_group()?;
        }
        Ok(())
    }

    /// Flush the buffered rows as one row group and clear the buffer. Creates the
    /// file + [`ArrowWriter`] on the first non-empty flush. A no-op when the buffer
    /// is empty, so it is safe to call on `finish` with nothing pending.
    fn flush_row_group(&mut self) -> Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let writer = match self.writer.take() {
            Some(writer) => self.writer.insert(writer),
            None => {
                let file = crate::records::writers::create_staged_record_file(
                    &self.path,
                    "per-record parquet directory",
                    "streaming per-record parquet",
                )?;
                self.publication = Some(file.try_clone().with_context(|| {
                    format!(
                        "cloning staged streaming per-record parquet {}",
                        self.path.display()
                    )
                })?);
                let props = writer_properties(&self.schema);
                self.writer.insert(
                    ArrowWriter::try_new(file, self.schema.clone(), Some(props)).with_context(
                        || {
                            format!(
                                "constructing streaming per-record parquet writer {}",
                                self.path.display()
                            )
                        },
                    )?,
                )
            }
        };
        let batch = build_record_batch(
            &self.schema,
            &self.buffer,
            &self.columns,
            self.include_trace,
        )?;
        writer.write(&batch).with_context(|| {
            format!(
                "writing streaming per-record parquet row group {}",
                self.path.display()
            )
        })?;
        // `ArrowWriter::write` coalesces successive batches into a row group sized by
        // `max_row_group_size` (default ~1M rows), so without an explicit flush every
        // buffered window would land in ONE row group and defeat the bounded-memory
        // goal. Flushing here closes the current row group, so each buffered window is
        // its own group and the encoded column pages for it can be released.
        writer.flush().with_context(|| {
            format!(
                "flushing streaming per-record parquet row group {}",
                self.path.display()
            )
        })?;
        #[cfg(test)]
        crate::records::parquet_util::inject_parquet_failure_after_batch_for_test(
            writer,
            "streaming per-record parquet",
        )?;
        self.buffer.clear();
        Ok(())
    }

    /// Flush the final partial buffer and close the file. A writer that never saw a
    /// row leaves no file (matching the batch writer's empty-rows contract).
    pub fn finish(mut self) -> Result<()> {
        self.flush_row_group()?;
        match (self.writer.take(), self.publication.take()) {
            (Some(writer), Some(mut publication)) => {
                writer.close().with_context(|| {
                    format!(
                        "finalizing streaming per-record parquet file {}",
                        self.path.display()
                    )
                })?;
                crate::records::writers::publish_staged_record_file(
                    &self.path,
                    "streaming per-record parquet",
                    &mut publication,
                )
            }
            (None, None) => crate::records::writers::discard_previous_record_artifact(
                &self.path,
                "streaming per-record parquet",
            ),
            _ => anyhow::bail!("streaming per-record parquet staging state is incomplete"),
        }
    }
}

/// Concatenate several per-shard per-record Parquet files into one combined file.
///
/// Each thread-per-core shard streams its own
/// [`StreamingPerRecordParquetWriter`] to a per-shard temp file, so the coordinator
/// must fuse those into the single final `profile_export.parquet`. Because every
/// shard file was produced by the same `build_schema`/`writer_properties`
/// builders (identical `columns` and `include_trace`), they share one schema and
/// one `aiperf.units`/`aiperf.schema_version`/`aiperf.version` metadata set; this
/// reader-to-writer copy reads each shard's row groups back as [`RecordBatch`]es and
/// re-emits them into a fresh combined file carrying that same schema and file KV
/// metadata. Row order across shards is completion order (the accepted streamed
/// decision) — the logical row set is the union of the shard rows, which is exactly
/// what the batch writer over the union produces.
///
/// Only shard paths that exist are read (a shard that saw no displayable row left no
/// file, matching the empty-rows contract); if NONE exist, no combined file is
/// written (the whole run had zero displayable rows). The combined file's schema and
/// KV metadata are taken from the first existing shard file, so the empty-tail
/// (`ARROW:schema` + `aiperf.*`) round-trips unchanged.
pub fn concat_per_record_parquet(shard_paths: &[PathBuf], final_path: &Path) -> Result<()> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let existing: Vec<&PathBuf> = shard_paths.iter().filter(|path| path.exists()).collect();
    if existing.is_empty() {
        return crate::records::writers::discard_previous_record_artifact(
            final_path,
            "combined per-record parquet",
        );
    }
    // The combined writer and its publication handle, seeded from the first
    // existing shard.
    let mut seeded: Option<(ArrowWriter<File>, File)> = None;
    let mut has_rows = false;
    for shard in existing {
        let file = File::open(shard)
            .with_context(|| format!("opening shard per-record parquet {}", shard.display()))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).with_context(|| {
            format!(
                "reading shard per-record parquet metadata {}",
                shard.display()
            )
        })?;
        // Every shard shares one schema + KV metadata (same columns/include_trace);
        // seed the combined writer from the first shard so its `ARROW:schema` and
        // `aiperf.*` file metadata round-trip verbatim.
        let (sink, _) = match seeded.take() {
            Some(existing) => seeded.insert(existing),
            None => {
                let schema = builder.schema().clone();
                let out = crate::records::writers::create_staged_record_file(
                    final_path,
                    "combined per-record parquet directory",
                    "combined per-record parquet",
                )?;
                let publication = out.try_clone().with_context(|| {
                    format!(
                        "cloning staged combined per-record parquet {}",
                        final_path.display()
                    )
                })?;
                let props = writer_properties(&schema);
                let writer = ArrowWriter::try_new(out, schema, Some(props)).with_context(|| {
                    format!(
                        "constructing combined per-record parquet writer {}",
                        final_path.display()
                    )
                })?;
                seeded.insert((writer, publication))
            }
        };
        let reader = builder.build().with_context(|| {
            format!(
                "opening shard per-record parquet reader {}",
                shard.display()
            )
        })?;
        for batch in reader {
            let batch = batch.with_context(|| {
                format!("reading shard per-record parquet batch {}", shard.display())
            })?;
            has_rows |= batch.num_rows() != 0;
            sink.write(&batch).with_context(|| {
                format!(
                    "writing combined per-record parquet batch {}",
                    final_path.display()
                )
            })?;
            #[cfg(test)]
            crate::records::parquet_util::inject_parquet_failure_after_batch_for_test(
                sink,
                "combined per-record parquet",
            )?;
        }
    }
    // Rows only come from a shard read after seeding, so `has_rows` implies a
    // seeded writer.
    let Some((writer, mut publication)) = seeded.filter(|_| has_rows) else {
        return crate::records::writers::discard_previous_record_artifact(
            final_path,
            "combined per-record parquet",
        );
    };
    writer.close().with_context(|| {
        format!(
            "finalizing combined per-record parquet {}",
            final_path.display()
        )
    })?;
    crate::records::writers::publish_staged_record_file(
        final_path,
        "combined per-record parquet",
        &mut publication,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::record_metric_columns;
    use arrow::array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    fn read_back(path: &Path) -> (RecordBatch, HashMap<String, String>) {
        let file = File::open(path).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let metadata: HashMap<String, String> = builder
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .map(|kv| {
                kv.iter()
                    .filter_map(|entry| entry.value.clone().map(|value| (entry.key.clone(), value)))
                    .collect()
            })
            .unwrap_or_default();
        let mut reader = builder.build().unwrap();
        let batch = reader.next().unwrap().unwrap();
        (batch, metadata)
    }

    fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> &'a T {
        let idx = batch.schema().index_of(name).unwrap();
        batch
            .column(idx)
            .as_any()
            .downcast_ref::<T>()
            .expect("column type mismatch")
    }

    fn success_row() -> PerRecordRow {
        PerRecordRow {
            session_num: 7,
            x_request_id: "req-7".into(),
            x_correlation_id: "session-7".into(),
            conversation_id: Some("conv-7".into()),
            turn_index: 1,
            agent_depth: 1,
            parent_correlation_id: Some("session-7-parent".into()),
            root_correlation_id: Some("session-7-root".into()),
            request_start_ns: 1_000_000,
            request_end_ns: 11_000_000,
            worker_id: "rust-0".into(),
            actual_transport_route: Some("http_sse".into()),
            transport_fallback_reason: Some("unsupported_upgrade".into()),
            global_dispatch_index: Some(7),
            worker_assignment_index: Some(3),
            record_processor_id: "rust-0".into(),
            benchmark_phase: "profiling",
            phase_index: Some(1),
            phase_name: Some("steady".into()),
            phase_kind: Some("steady".into()),
            profiling_index: Some(4),
            source_kind: Some("weka_replay".into()),
            source_trace_id: Some("original-trace".into()),
            source_outer_idx: Some(17),
            source_inner_idx: Some(9),
            metrics: BTreeMap::from([
                ("request_latency".to_string(), 10.0),
                ("time_to_first_token".to_string(), 5.0),
                ("time_to_last_round_trip".to_string(), 300.0),
                ("avg_round_trip_time".to_string(), 250.0),
            ]),
            spec_decode_acceptance: Some(ObservedSpecDecodeAcceptance {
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
            }),
            load_report: Some(ObservedLoadReport {
                raw: "cpu=0.5".into(),
                cpu_utilization: Some(0.5),
                mem_utilization: None,
                application_utilization: None,
                rps_fractional: Some(12.5),
                eps: None,
                named_metrics: BTreeMap::from([("cost".to_string(), 1.5)]),
                utilization: BTreeMap::new(),
            }),
            ..PerRecordRow::default()
        }
    }

    fn cancelled_row() -> PerRecordRow {
        PerRecordRow {
            session_num: 3,
            x_request_id: "req-3".into(),
            x_correlation_id: "session-3".into(),
            turn_index: 0,
            request_start_ns: 1_000_000,
            request_end_ns: 5_000_000,
            // A different worker and no assigned ordinal: both are per-row values,
            // never file-wide constants.
            worker_id: "rust-3".into(),
            global_dispatch_index: None,
            record_processor_id: "rust-3".into(),
            benchmark_phase: "profiling",
            was_cancelled: true,
            cancellation_time_ns: Some(5_000_000),
            error_code: Some(499),
            error_type: Some("RequestCancellationError".to_owned()),
            error_message: Some("request was cancelled by benchmark policy".into()),
            error_cause: Some("upstream closed the stream".into()),
            error_cause_chain: Some(vec![
                "RequestCancellationError".to_string(),
                "ConnectionError".to_string(),
            ]),
            // Deliberately missing request_latency to exercise null metric cells.
            metrics: BTreeMap::from([("error_isl".to_string(), 128.0)]),
            ..PerRecordRow::default()
        }
    }

    #[test]
    fn authored_phase_coordinates_survive_parquet_without_synthetic_identity() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("phase-identities.parquet");
        let identities = [
            (None, None),
            (Some(0), Some(0)),
            (Some(0), None),
            (Some(1), Some(0)),
            (Some(2), Some(1)),
        ];
        let rows: Vec<_> = identities
            .iter()
            .map(|&(authored, profiling)| {
                let mut row = success_row();
                row.phase_index = authored;
                row.profiling_index = profiling;
                row.phase_name = authored.map(|index| format!("phase-{index}"));
                row
            })
            .collect();
        let columns = record_metric_columns(Default::default());
        write_per_record_parquet(&path, &rows, &columns, false).unwrap();
        let (batch, _) = read_back(&path);
        let authored = column::<Int64Array>(&batch, "phase_index");
        let profiling = column::<Int64Array>(&batch, "profiling_index");
        let names = column::<StringArray>(&batch, "phase_name");
        for (index, (expected_authored, expected_profiling)) in identities.into_iter().enumerate() {
            assert_eq!(
                (!authored.is_null(index)).then(|| authored.value(index)),
                expected_authored
            );
            assert_eq!(
                (!profiling.is_null(index)).then(|| profiling.value(index)),
                expected_profiling
            );
            assert_eq!(names.is_null(index), expected_authored.is_none());
        }
    }

    #[test]
    fn metric_columns_match_the_jsonl_record_filter() {
        let columns = record_metric_columns(Default::default());
        let tags: Vec<&str> = columns.iter().map(|c| c.tag.as_str()).collect();
        // Common per-record metrics are present; hidden/aggregate ones are not.
        assert!(tags.contains(&"request_latency"));
        assert!(tags.contains(&"time_to_first_token"));
        assert!(tags.contains(&"time_to_last_round_trip"));
        assert!(tags.contains(&"avg_round_trip_time"));
        // request_count is an aggregate (not a Record metric) — never a column.
        assert!(!tags.contains(&"request_count"));
        // Every metric carries a non-empty unit for the aiperf.units metadata.
        assert!(columns.iter().all(|c| !c.unit.is_empty()));
    }

    /// Two exports of the same rows must be byte-identical.
    ///
    /// `Schema` metadata is a `HashMap` with a per-instance random seed, so
    /// copying it in iteration order wrote the same key/value pairs in a
    /// different order on each export and made the footer bytes differ. Each
    /// call below builds its own schema, which is what a second export does.
    #[test]
    fn identical_rows_export_to_identical_parquet_bytes() {
        let columns = record_metric_columns(Default::default());
        // The writer's key/value entries are emitted in sorted key order, which
        // is what makes the footer independent of the schema's HashMap seed.
        let properties =
            crate::records::parquet_util::writer_properties(&build_schema(&columns, false));
        let keys: Vec<&str> = properties
            .key_value_metadata()
            .expect("schema metadata reaches the writer")
            .iter()
            .map(|entry| entry.key.as_str())
            .collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(keys, sorted, "footer key/value metadata must be key-sorted");
        let rows = sample_rows(4);
        let directory = tempfile::tempdir().unwrap();
        let first = directory.path().join("first.parquet");
        let second = directory.path().join("second.parquet");
        write_per_record_parquet(&first, &rows, &columns, false).unwrap();
        write_per_record_parquet(&second, &rows, &columns, false).unwrap();
        let first_bytes = std::fs::read(&first).unwrap();
        let second_bytes = std::fs::read(&second).unwrap();
        assert_eq!(
            first_bytes.len(),
            second_bytes.len(),
            "identical exports must have the same length"
        );
        assert!(
            first_bytes == second_bytes,
            "identical exports must be byte-identical; first difference at offset {:?}",
            first_bytes
                .iter()
                .zip(second_bytes.iter())
                .position(|(left, right)| left != right)
        );
    }

    #[test]
    fn empty_rows_writes_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profile_export.parquet");
        write_per_record_parquet(
            &path,
            &[],
            &record_metric_columns(Default::default()),
            false,
        )
        .unwrap();
        assert!(!path.exists());
    }

    #[test]
    fn wide_schema_values_nulls_and_units_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profile_export.parquet");
        let columns = record_metric_columns(Default::default());
        let mut success = success_row();
        let acceptance = success
            .spec_decode_acceptance
            .as_mut()
            .expect("fixture carries spec decode acceptance");
        acceptance.num_spec_tokens = None;
        acceptance.per_step_accepted = None;
        acceptance.per_step_drafted = None;
        write_per_record_parquet(&path, &[success, cancelled_row()], &columns, false).unwrap();

        let (batch, metadata) = read_back(&path);
        assert_eq!(batch.num_rows(), 2);

        // Fixed metadata columns.
        let session = column::<Int64Array>(&batch, "session_num");
        assert_eq!(session.value(0), 7);
        assert_eq!(session.value(1), 3);
        let phase = column::<StringArray>(&batch, "benchmark_phase");
        assert_eq!(phase.value(0), "profiling");
        let worker = column::<StringArray>(&batch, "worker_id");
        assert_eq!(worker.value(0), "rust-0");
        assert_eq!(
            worker.value(1),
            "rust-3",
            "worker_id must be the row's executing worker, not a file-wide constant"
        );
        let processor = column::<StringArray>(&batch, "record_processor_id");
        assert_eq!(processor.value(0), "rust-0");
        assert_eq!(
            processor.value(1),
            "rust-3",
            "record_processor_id must be the row's processing worker, not a file-wide constant"
        );
        let route = column::<StringArray>(&batch, "actual_transport_route");
        assert_eq!(route.value(0), "http_sse");
        assert!(route.is_null(1));
        let fallback = column::<StringArray>(&batch, "transport_fallback_reason");
        assert_eq!(fallback.value(0), "unsupported_upgrade");
        assert!(fallback.is_null(1));
        let dispatch_index = column::<Int64Array>(&batch, "global_dispatch_index");
        assert_eq!(dispatch_index.value(0), 7);
        assert!(
            dispatch_index.is_null(1),
            "an unassigned dispatch ordinal must be null, never a fabricated position"
        );
        let conv = column::<StringArray>(&batch, "conversation_id");
        assert!(conv.is_valid(0));
        assert!(conv.is_null(1));
        let cancelled = column::<BooleanArray>(&batch, "was_cancelled");
        assert!(!cancelled.value(0));
        assert!(cancelled.value(1));

        // Newer JSONL-surface head columns: populated on the success row, at
        // their defaults on the cancelled row.
        let depth = column::<Int64Array>(&batch, "agent_depth");
        assert_eq!(depth.value(0), 1);
        assert_eq!(depth.value(1), 0);
        let parent = column::<StringArray>(&batch, "parent_correlation_id");
        assert_eq!(parent.value(0), "session-7-parent");
        assert!(parent.is_null(1));
        let root = column::<StringArray>(&batch, "root_correlation_id");
        assert_eq!(root.value(0), "session-7-root");
        assert!(root.is_null(1));
        let assignment = column::<Int64Array>(&batch, "worker_assignment_index");
        assert_eq!(assignment.value(0), 3);
        assert!(assignment.is_null(1));
        let phase_index = column::<Int64Array>(&batch, "phase_index");
        assert_eq!(phase_index.value(0), 1);
        assert!(phase_index.is_null(1));
        let phase_name = column::<StringArray>(&batch, "phase_name");
        assert_eq!(phase_name.value(0), "steady");
        assert!(phase_name.is_null(1));
        let profiling = column::<Int64Array>(&batch, "profiling_index");
        assert_eq!(profiling.value(0), 4);
        assert!(profiling.is_null(1));
        let overflow = column::<BooleanArray>(&batch, "context_overflow_skip");
        assert!(!overflow.value(0));
        assert!(!overflow.value(1));
        let source_kind = column::<StringArray>(&batch, "source_kind");
        assert_eq!(source_kind.value(0), "weka_replay");
        assert!(source_kind.is_null(1));
        let source_trace = column::<StringArray>(&batch, "source_trace_id");
        assert_eq!(source_trace.value(0), "original-trace");
        assert!(source_trace.is_null(1));
        let source_outer = column::<Int64Array>(&batch, "source_outer_idx");
        assert_eq!(source_outer.value(0), 17);
        assert!(source_outer.is_null(1));
        let source_inner = column::<Int64Array>(&batch, "source_inner_idx");
        assert_eq!(source_inner.value(0), 9);
        assert!(source_inner.is_null(1));

        // Top-level nested objects: JSON-encoded cells, byte-identical to what the
        // JSONL serializer emits for the same subtree.
        let spec_decode = column::<StringArray>(&batch, "spec_decode_acceptance");
        // Independent oracle-shaped expectation: recursive exclude_none omission
        // must survive the JSONL-to-Parquet cell boundary, not just agree with a
        // second call to the serializer under test.
        let expected_spec = concat!(
            r#"{"engine":"vllm","mean_acceptance_length":2.5,"draft_acceptance_rate":0.6,"#,
            r#""acceptance_histogram":{"1":4,"2":6},"num_accepted_draft_tokens":12,"#,
            r#""num_draft_tokens":20,"num_spec_steps":10,"completion_tokens":22}"#
        );
        assert_eq!(spec_decode.value(0), expected_spec);
        assert!(spec_decode.is_null(1));
        let load_report = column::<StringArray>(&batch, "load_report");
        let expected_load = serde_json::to_string(
            success_row()
                .load_report
                .as_ref()
                .expect("fixture carries a load report"),
        )
        .unwrap();
        assert_eq!(load_report.value(0), expected_load);
        assert!(load_report.is_null(1));

        // Metric columns: present ⇒ value, absent ⇒ null.
        let latency = column::<Float64Array>(&batch, "request_latency");
        assert_eq!(latency.value(0), 10.0);
        assert!(latency.is_null(1), "cancelled row has no request_latency");
        let last = column::<Float64Array>(&batch, "time_to_last_round_trip");
        assert_eq!(last.value(0), 300.0);
        assert!(last.is_null(1));
        let average = column::<Float64Array>(&batch, "avg_round_trip_time");
        assert_eq!(average.value(0), 250.0);
        assert!(average.is_null(1));

        // Error tail.
        let code = column::<Int64Array>(&batch, "error_code");
        assert!(code.is_null(0));
        assert_eq!(code.value(1), 499);
        let etype = column::<StringArray>(&batch, "error_type");
        assert!(etype.is_null(0));
        assert_eq!(etype.value(1), "RequestCancellationError");
        let cause = column::<StringArray>(&batch, "error_cause");
        assert!(cause.is_null(0));
        assert_eq!(cause.value(1), "upstream closed the stream");
        let cause_chain = column::<StringArray>(&batch, "error_cause_chain");
        assert!(cause_chain.is_null(0));
        assert_eq!(
            cause_chain.value(1),
            r#"["RequestCancellationError","ConnectionError"]"#
        );

        // File metadata: the shared per-record-artifact schema version.
        assert_eq!(
            metadata.get("aiperf.schema_version").unwrap(),
            RECORDS_SCHEMA_VERSION
        );
        let units: BTreeMap<String, String> =
            serde_json::from_str(metadata.get("aiperf.units").unwrap()).unwrap();
        assert_eq!(units.get("request_latency").map(String::as_str), Some("ms"));

        // No trace columns when include_trace is false.
        assert!(batch.schema().index_of("trace_duration_ns").is_err());
    }

    /// Read a Parquet file back as a single coalesced `RecordBatch` (batch size >=
    /// row count coalesces across row groups), returning the number of physical row
    /// groups, the one batch, and the file metadata. Used to compare the streaming
    /// writer against the one-shot writer independent of row-group chunking.
    fn read_coalesced(path: &Path) -> (usize, RecordBatch, HashMap<String, String>) {
        let file = File::open(path).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let num_row_groups = builder.metadata().num_row_groups();
        let total_rows: usize = builder
            .metadata()
            .row_groups()
            .iter()
            .map(|rg| rg.num_rows() as usize)
            .sum();
        let metadata: HashMap<String, String> = builder
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .map(|kv| {
                kv.iter()
                    .filter_map(|entry| entry.value.clone().map(|value| (entry.key.clone(), value)))
                    .collect()
            })
            .unwrap_or_default();
        let mut reader = builder.with_batch_size(total_rows.max(1)).build().unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert!(
            reader.next().is_none(),
            "batch_size >= total rows must coalesce to a single batch"
        );
        (num_row_groups, batch, metadata)
    }

    /// A larger deterministic slice: `n` alternating success/cancelled rows with
    /// distinct session numbers, so a small row-group bound forces several groups.
    fn sample_rows(n: usize) -> Vec<PerRecordRow> {
        (0..n)
            .map(|i| {
                let mut row = if i % 2 == 0 {
                    success_row()
                } else {
                    cancelled_row()
                };
                row.session_num = i as u64;
                row.x_request_id = format!("req-{i}");
                row
            })
            .collect()
    }

    /// The streaming writer and the one-shot writer produce the identical schema,
    /// file metadata, and logical row set (not byte identity — the streaming file
    /// has several row groups where the one-shot has one).
    fn assert_streaming_matches_batch(rows: &[PerRecordRow], bound: usize, include_trace: bool) {
        let columns = record_metric_columns(Default::default());
        let dir = tempfile::tempdir().unwrap();
        let stream_path = dir.path().join("stream.parquet");
        let batch_path = dir.path().join("batch.parquet");

        let mut writer = StreamingPerRecordParquetWriter::new(
            stream_path.clone(),
            columns.clone(),
            include_trace,
            bound,
        );
        for row in rows {
            writer.push(row.clone()).unwrap();
        }
        writer.finish().unwrap();

        write_per_record_parquet(&batch_path, rows, &columns, include_trace).unwrap();

        let (stream_groups, stream_batch, stream_meta) = read_coalesced(&stream_path);
        let (batch_groups, batch_batch, batch_meta) = read_coalesced(&batch_path);

        // Streaming flushes produce ceil(rows / bound) row groups, while the
        // one-shot writer produces one.
        assert_eq!(batch_groups, 1, "one-shot writer emits one row group");
        assert_eq!(
            stream_groups,
            rows.len().div_ceil(bound),
            "streaming writer emits one row group per buffered window"
        );

        // Identical schema (fields + metadata), identical file KV metadata, identical
        // logical rows in identical order.
        assert_eq!(stream_batch.schema(), batch_batch.schema());
        assert_eq!(stream_meta, batch_meta);
        assert_eq!(stream_batch.num_rows(), batch_batch.num_rows());
        for (name, stream_col, batch_col) in stream_batch
            .schema()
            .fields()
            .iter()
            .zip(stream_batch.columns())
            .zip(batch_batch.columns())
            .map(|((field, s), b)| (field.name(), s, b))
        {
            assert_eq!(
                stream_col.to_data(),
                batch_col.to_data(),
                "column {name} differs between streaming and one-shot writers"
            );
        }
    }

    #[test]
    fn streaming_matches_batch_multiple_row_groups() {
        // bound 2 over 5 rows -> 3 row groups (2, 2, 1) exercising a trailing
        // partial flush.
        assert_streaming_matches_batch(&sample_rows(5), 2, false);
        assert_streaming_matches_batch(&sample_rows(5), 2, true);
    }

    #[test]
    fn streaming_matches_batch_single_partial_batch() {
        // Fewer rows than the bound -> one partial row group flushed on finish.
        assert_streaming_matches_batch(&sample_rows(3), 4096, false);
    }

    #[test]
    fn streaming_matches_batch_exact_multiple_of_bound() {
        // rows is an exact multiple of the bound -> every group full, nothing left
        // for the finish flush.
        assert_streaming_matches_batch(&sample_rows(4), 2, false);
    }

    /// Streaming disjoint shard slices through per-shard writers then
    /// concatenating them yields the identical schema, file KV metadata, and logical
    /// row SET as one batch writer over the union — proving the coordinator's
    /// per-shard parquet fusion is set-equivalent to the retain path. A shard with no
    /// rows leaves no file and contributes nothing; an all-empty set writes no file.
    #[test]
    fn concat_shards_matches_batch_over_union() {
        let columns = record_metric_columns(Default::default());
        let dir = tempfile::tempdir().unwrap();
        let rows = sample_rows(7);
        // Three disjoint shard slices, one deliberately empty (no file).
        let shard_slices: [&[PerRecordRow]; 3] = [&rows[0..3], &[], &rows[3..7]];
        let mut shard_paths = Vec::new();
        for (id, slice) in shard_slices.iter().enumerate() {
            let path = dir.path().join(format!("shard-{id}.parquet"));
            let mut writer =
                StreamingPerRecordParquetWriter::new(path.clone(), columns.clone(), false, 2);
            for row in *slice {
                writer.push(row.clone()).unwrap();
            }
            writer.finish().unwrap();
            shard_paths.push(path);
        }
        // The empty shard left no file.
        assert!(
            !shard_paths[1].exists(),
            "an empty shard leaves no parquet file"
        );

        let combined = dir.path().join("combined.parquet");
        concat_per_record_parquet(&shard_paths, &combined).unwrap();

        let batch_path = dir.path().join("batch.parquet");
        write_per_record_parquet(&batch_path, &rows, &columns, false).unwrap();

        let (_, combined_batch, combined_meta) = read_coalesced(&combined);
        let (_, batch_batch, batch_meta) = read_coalesced(&batch_path);

        assert_eq!(combined_batch.schema(), batch_batch.schema());
        assert_eq!(combined_meta, batch_meta);
        assert_eq!(combined_batch.num_rows(), batch_batch.num_rows());

        // Key each row by session_num (unique per sample row) and
        // compare the request-latency cell, independent of cross-shard row order.
        let latency_by_session = |batch: &RecordBatch| -> BTreeMap<i64, Option<i64>> {
            let session = column::<Int64Array>(batch, "session_num");
            let latency = column::<Float64Array>(batch, "request_latency");
            (0..batch.num_rows())
                .map(|i| {
                    let value = latency.is_valid(i).then(|| latency.value(i) as i64);
                    (session.value(i), value)
                })
                .collect()
        };
        assert_eq!(
            latency_by_session(&combined_batch),
            latency_by_session(&batch_batch)
        );
    }

    /// An all-empty shard set (every shard saw zero rows) writes no combined file,
    /// matching the batch writer's empty-rows contract.
    #[test]
    fn concat_all_empty_shards_writes_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let missing = vec![
            dir.path().join("shard-0.parquet"),
            dir.path().join("shard-1.parquet"),
        ];
        let combined = dir.path().join("combined.parquet");
        concat_per_record_parquet(&missing, &combined).unwrap();
        assert!(!combined.exists());
    }

    #[test]
    fn streaming_empty_writes_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stream.parquet");
        let writer = StreamingPerRecordParquetWriter::new(
            path.clone(),
            record_metric_columns(Default::default()),
            false,
            2,
        );
        writer.finish().unwrap();
        assert!(!path.exists(), "a streamed run with no rows leaves no file");
    }

    #[test]
    fn failed_streaming_parquet_write_never_publishes_a_partial_generation() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::records::parquet_util::set_parquet_failure_after_batch_for_test(false);
            }
        }

        let columns = record_metric_columns(Default::default());
        let previous = b"previous complete parquet generation".as_slice();
        let mut observed = Vec::new();
        let mut expected = Vec::new();
        for prior in [None, Some(previous)] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("stream.parquet");
            if let Some(bytes) = prior {
                std::fs::write(&path, bytes).unwrap();
            }
            crate::records::parquet_util::set_parquet_failure_after_batch_for_test(true);
            let _reset = Reset;
            let mut writer =
                StreamingPerRecordParquetWriter::new(path.clone(), columns.clone(), false, 1);
            let result = writer.push(success_row());
            drop(writer);
            let actual = std::fs::read(&path).ok();
            let mut entries: Vec<_> = std::fs::read_dir(directory.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            entries.sort();
            observed.push((prior.is_some(), result.is_err(), actual, entries));
            expected.push((
                prior.is_some(),
                true,
                prior.map(|bytes| bytes.to_vec()),
                prior
                    .map(|_| vec![std::ffi::OsString::from("stream.parquet")])
                    .unwrap_or_default(),
            ));
        }
        assert_eq!(observed, expected);
    }

    #[test]
    fn malformed_later_concat_shard_never_publishes_a_partial_combined_file() {
        let columns = record_metric_columns(Default::default());
        let previous = b"previous complete parquet generation".as_slice();
        let mut observed = Vec::new();
        let mut expected = Vec::new();
        for prior in [None, Some(previous)] {
            let directory = tempfile::tempdir().unwrap();
            let valid = directory.path().join("valid.parquet");
            let malformed = directory.path().join("malformed.parquet");
            let combined = directory.path().join("combined.parquet");
            write_per_record_parquet(&valid, &[success_row()], &columns, false).unwrap();
            std::fs::write(&malformed, b"not parquet").unwrap();
            if let Some(bytes) = prior {
                std::fs::write(&combined, bytes).unwrap();
            }

            let result = concat_per_record_parquet(&[valid, malformed], &combined);
            let actual = std::fs::read(&combined).ok();
            observed.push((prior.is_some(), result.is_err(), actual));
            expected.push((prior.is_some(), true, prior.map(|bytes| bytes.to_vec())));
        }
        assert_eq!(observed, expected);
    }

    #[cfg(unix)]
    #[test]
    fn streaming_and_concat_reject_final_symlinks_without_touching_targets() {
        use std::os::unix::fs::symlink;

        let columns = record_metric_columns(Default::default());
        let mut observed = Vec::new();
        for name in ["streaming", "concat"] {
            let directory = tempfile::tempdir().unwrap();
            let outside = directory.path().join("outside");
            let path = directory.path().join("combined.parquet");
            std::fs::write(&outside, b"outside must survive").unwrap();
            symlink(&outside, &path).unwrap();
            let result = if name == "streaming" {
                let mut writer =
                    StreamingPerRecordParquetWriter::new(path.clone(), columns.clone(), false, 1);
                writer.push(success_row()).and_then(|()| writer.finish())
            } else {
                let shard = directory.path().join("shard.parquet");
                write_per_record_parquet(&shard, &[success_row()], &columns, false).unwrap();
                concat_per_record_parquet(&[shard], &path)
            };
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
                ("streaming", true, b"outside must survive".to_vec(), true),
                ("concat", true, b"outside must survive".to_vec(), true),
            ]
        );
    }

    #[test]
    fn empty_parquet_sinks_remove_stale_generations() {
        let directory = tempfile::tempdir().unwrap();
        let batch = directory.path().join("batch.parquet");
        let streamed = directory.path().join("stream.parquet");
        let combined = directory.path().join("combined.parquet");
        let zero_row_combined = directory.path().join("zero-row-combined.parquet");
        for path in [&batch, &streamed, &combined, &zero_row_combined] {
            std::fs::write(path, b"stale prior generation").unwrap();
        }
        let columns = record_metric_columns(Default::default());

        write_per_record_parquet(&batch, &[], &columns, false).unwrap();
        StreamingPerRecordParquetWriter::new(streamed.clone(), columns.clone(), false, 1)
            .finish()
            .unwrap();
        concat_per_record_parquet(&[directory.path().join("missing.parquet")], &combined).unwrap();

        let zero_row_shard = directory.path().join("zero-row-shard.parquet");
        let schema = build_schema(&columns, false);
        let file = File::create(&zero_row_shard).unwrap();
        let mut writer =
            ArrowWriter::try_new(file, schema.clone(), Some(writer_properties(&schema))).unwrap();
        writer.write(&RecordBatch::new_empty(schema)).unwrap();
        writer.close().unwrap();
        concat_per_record_parquet(&[zero_row_shard], &zero_row_combined).unwrap();

        for path in [batch, streamed, combined, zero_row_combined] {
            assert!(
                !path.exists(),
                "an empty Parquet result retained stale {}",
                path.display()
            );
        }
    }

    #[test]
    fn trace_columns_present_and_nullable_when_enabled() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profile_export.parquet");
        let mut with_trace = success_row();
        with_trace.trace = Some(PerRecordTrace {
            duration_ns: Some(9_000_000),
            connection_reused: Some(true),
            data_received_bytes: Some(4096),
            ..PerRecordTrace::default()
        });
        // Second row has no trace ⇒ all trace columns null.
        write_per_record_parquet(
            &path,
            &[with_trace, cancelled_row()],
            &record_metric_columns(Default::default()),
            true,
        )
        .unwrap();

        let (batch, _) = read_back(&path);
        let duration = column::<Int64Array>(&batch, "trace_duration_ns");
        assert_eq!(duration.value(0), 9_000_000);
        assert!(duration.is_null(1));
        let reused = column::<BooleanArray>(&batch, "trace_connection_reused");
        assert!(reused.value(0));
        assert!(reused.is_null(1));
    }
}
