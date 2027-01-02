// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The deterministic view model one validated trajectory renders through.
//!
//! The model is pure: same records in, same view out, on every host. All
//! three formats (text, JSON, HTML) render this one model, so the formats can
//! never disagree about what happened. Payloads render by their read-time
//! status: verified payloads as their text, elided payloads by their length,
//! and references a summary-mode log never retained by their length.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::{Map, Value};

use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_engine::kernel::agent::read::{PayloadStatus, ReadTrajectory};

/// One payload's rendered state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PayloadView {
    /// A verified payload: its UTF-8-lossy text and exact byte length.
    Full {
        /// Exact payload byte length.
        bytes: u64,
        /// The payload text (lossy: invalid UTF-8 is replaced).
        text: String,
    },
    /// An elided payload (a redacted record): only its length survives.
    Elided {
        /// The elided payload's byte length.
        bytes: u64,
    },
    /// A stored reference whose payload the directory never retained (a
    /// summary-mode log).
    NotRetained {
        /// The referenced payload's byte length.
        bytes: u64,
    },
}

impl PayloadView {
    /// Project one blob through its read-time status.
    fn of(blob: &Blob, read: &ReadTrajectory) -> Self {
        let reference = blob.reference();
        let len = match reference {
            aiperf_core::model::agent::trajectory::BlobRef::Stored { len, .. }
            | aiperf_core::model::agent::trajectory::BlobRef::Elided { len } => len,
        };
        match read.payload_status(&reference) {
            PayloadStatus::Resolved => match blob.payload() {
                Some(payload) => PayloadView::Full {
                    bytes: len,
                    text: String::from_utf8_lossy(payload).into_owned(),
                },
                // A resolved store attaches every referenced payload; a miss
                // here would be a reader defect, so render it honestly rather
                // than inventing content.
                None => PayloadView::NotRetained { bytes: len },
            },
            PayloadStatus::Elided => PayloadView::Elided { bytes: len },
            PayloadStatus::NotRetained => PayloadView::NotRetained { bytes: len },
        }
    }
}

/// One timeline row: the record plus its stable label and summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ViewRow {
    /// The sink-assigned dense sequence number.
    pub seq: u64,
    /// Nanoseconds from the first record's timestamp.
    pub offset_ns: i64,
    /// The session's delegation path (`[]` is the root session).
    pub path: String,
    /// The event's wire kind name.
    pub kind: &'static str,
    /// A stable one-line summary built from labels, counts, and enum kinds —
    /// never payload text.
    pub summary: String,
    /// The record's payload projections, in contract order.
    pub payloads: Vec<PayloadRow>,
}

/// One named payload within a row.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PayloadRow {
    /// The payload's role in the event (`appended[0]`, `tools`, `sampling`,
    /// `message`, `tool_calls[1].args`, `args`, `output`; a format error's
    /// retained assembly renders as `rejected message` /
    /// `rejected tool_calls[1].args`).
    pub role: String,
    /// Its rendered state.
    pub payload: PayloadView,
}

/// The fixed header above the timeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ViewHeader {
    /// `sensitive` for full/summary data, a non-byte-exact Sensitive label for
    /// selective persistence, or `redacted` for blanket/explicit redaction.
    pub sensitivity: &'static str,
    /// The inspected trial's identity (its selector or directory name).
    pub identity: String,
    /// Lowercase hex SHA-256 of the exact `trajectory.jsonl` bytes.
    pub trajectory_sha256: String,
    /// The number of records in the log.
    pub record_count: u64,
    /// Whether the trial's seal (`trial.json`) verified the log's digest
    /// and count.
    pub sealed: bool,
    /// Sessions observed (root plus delegated children).
    pub sessions: u64,
    /// Model calls that settled successfully.
    pub model_calls_completed: u64,
    /// Model calls that failed with a typed provider class.
    pub model_calls_failed: u64,
    /// Model outputs rejected as malformed.
    pub format_errors: u64,
    /// Tool calls that terminated.
    pub tool_calls_completed: u64,
    /// Uncached input tokens charged.
    pub uncached_input_tokens: u64,
    /// Cached input tokens observed.
    pub cached_input_tokens: u64,
    /// Output tokens generated.
    pub output_tokens: u64,
    /// The root session's stop reason, in its wire form, when it stopped.
    pub stop: Option<String>,
    /// The root session's folded wall time, when it stopped.
    pub wall_time_ns: Option<u64>,
}

/// The complete view one trajectory renders.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TrajectoryView {
    /// The output document's format tag, so consumers can detect a format
    /// change. Always `aiperf.eval.inspect/1`.
    pub format: &'static str,
    /// The fixed header.
    pub header: ViewHeader,
    /// One row per record, in log order (the sink's sequence is the order).
    pub rows: Vec<ViewRow>,
    /// Per-call deltas from trajectory events, not transport-plane metrics.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub model_call_timing: Vec<ModelCallTiming>,
    /// The native client raw-capture lane's label, read from
    /// trial.json when the trial ran with `capture.raw`; not
    /// trajectory-sealed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client_capture: Option<Value>,
}

/// One model call's observed event deltas in its session's trajectory clock.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelCallTiming {
    /// Delegation path; together with call this identifies a session-local call.
    pub path: String,
    /// Dense session-local model-call index.
    pub call: u32,
    /// Provenance of the deltas (no UTC or listener-clock claim).
    pub clock: &'static str,
    /// Event-derived observations, not profile transport metrics.
    pub fidelity: &'static str,
    /// Completed minus planned: event settlement, not request latency. Absent
    /// without both valid timestamps. First-token markers are settlement-written
    /// but stamped at the client-observed arrival; this view derives no TTFT.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event_settlement_ns: Option<u64>,
    /// All declared tool-call IDs, preserving parallel-call attribution.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_call_ids: Vec<String>,
}

/// Fold by session path AND call index: concurrent delegated sessions may
/// reuse an index. Checked deltas never fabricate zero on regression/overflow.
fn model_call_timing(records: &[TrajectoryRecord]) -> Vec<ModelCallTiming> {
    let mut calls = Vec::<ModelCallTiming>::new();
    let mut planned = BTreeMap::new();
    for record in records {
        let path = record.path.to_string();
        match &record.event {
            TrajectoryEvent::ModelCallPlanned(event) => {
                let index = calls.len();
                planned.insert((path.clone(), event.call.get()), (record.at_ns, index));
                calls.push(ModelCallTiming {
                    path,
                    call: event.call.get(),
                    clock: "trajectory_clock",
                    fidelity: "event_settlement_not_request_latency",
                    event_settlement_ns: None,
                    tool_call_ids: Vec::new(),
                });
            }
            TrajectoryEvent::ModelCallCompleted(event) => {
                if let Some(&(start, index)) = planned.get(&(path, event.call.get())) {
                    calls[index].event_settlement_ns = checked_delta(start, record.at_ns);
                    calls[index].tool_call_ids = event
                        .tool_calls
                        .iter()
                        .map(|tool| tool.call_id.as_str().to_owned())
                        .collect();
                }
            }
            _ => {}
        }
    }
    calls
}

fn checked_delta(start: i64, end: i64) -> Option<u64> {
    end.checked_sub(start)
        .and_then(|delta| u64::try_from(delta).ok())
}

/// A stable label for a serde-wire value: the bare string for unit variants,
/// the compact JSON form for data-carrying variants.
fn wire_label(value: &impl Serialize) -> String {
    let json = serde_json::to_string(value).unwrap_or_else(|_| "\"<unprintable>\"".to_owned());
    if json.starts_with('"') && json.ends_with('"') && json.len() >= 2 {
        json[1..json.len() - 1].to_owned()
    } else {
        json
    }
}

/// Build the view over validated records (already redacted when `--redact`
/// applies — the view never sees a payload the projection removed).
pub fn build_view(
    read: &ReadTrajectory,
    records: &[TrajectoryRecord],
    identity: &str,
    sealed: bool,
    redacted: bool,
) -> TrajectoryView {
    let origin_ns = records.first().map(|record| record.at_ns).unwrap_or(0);
    let mut rows = Vec::with_capacity(records.len());
    let mut sessions = 0_u64;
    let mut model_calls_completed = 0_u64;
    let mut model_calls_failed = 0_u64;
    let mut format_errors = 0_u64;
    let mut tool_calls_completed = 0_u64;
    let mut root_stop = None;
    let mut root_wall_time_ns = None;
    let mut root_counters = None;

    for record in records {
        match &record.event {
            TrajectoryEvent::Started(_) => sessions += 1,
            TrajectoryEvent::ModelCallCompleted(_) => model_calls_completed += 1,
            TrajectoryEvent::ModelCallFailed(_) => model_calls_failed += 1,
            TrajectoryEvent::FormatError(_) => format_errors += 1,
            TrajectoryEvent::ToolCallCompleted(_) => tool_calls_completed += 1,
            TrajectoryEvent::Stopped(stopped) if record.path.is_root() => {
                root_stop = Some(wire_label(&stopped.stop));
                root_wall_time_ns = Some(stopped.ledger.wall_time_ns);
                root_counters = Some(stopped.counters);
            }
            _ => {}
        }
        rows.push(ViewRow {
            seq: record.seq,
            // Untrusted timestamps: never panic or wrap on a hostile at_ns.
            offset_ns: record.at_ns.saturating_sub(origin_ns),
            path: record.path.to_string(),
            kind: record.event.kind_name(),
            summary: summarize(record),
            payloads: payload_rows(record, read),
        });
    }

    // The folded root counters are the truth when the session sealed its log;
    // a partial log (no terminal record) sums the completed calls instead.
    let (uncached_input_tokens, cached_input_tokens, output_tokens) = match root_counters {
        Some(counters) => (
            counters.uncached_input_tokens,
            counters.cached_input_tokens,
            counters.output_tokens,
        ),
        None => {
            let mut uncached = 0_u64;
            let mut cached = 0_u64;
            let mut output = 0_u64;
            for record in records {
                if let TrajectoryEvent::ModelCallCompleted(completed) = &record.event {
                    // Untrusted counters saturate instead of wrapping.
                    uncached = uncached
                        .saturating_add(u64::from(completed.usage.uncached_prompt_tokens()));
                    cached = cached.saturating_add(u64::from(completed.usage.cached_prompt_tokens));
                    output = output.saturating_add(u64::from(completed.usage.completion_tokens));
                }
            }
            (uncached, cached, output)
        }
    };

    let view = TrajectoryView {
        format: "aiperf.eval.inspect/1",
        header: ViewHeader {
            sensitivity: if redacted {
                "redacted"
            } else if records.iter().any(|record| record.persistence.is_some()) {
                "env_sourced_redacted_non_byte_exact_sensitive"
            } else {
                "sensitive"
            },
            identity: identity.to_owned(),
            trajectory_sha256: read.sha256.clone(),
            record_count: records.len() as u64,
            sealed,
            sessions,
            model_calls_completed,
            model_calls_failed,
            format_errors,
            tool_calls_completed,
            uncached_input_tokens,
            cached_input_tokens,
            output_tokens,
            stop: root_stop,
            wall_time_ns: root_wall_time_ns,
        },
        rows,
        model_call_timing: model_call_timing(records),
        client_capture: None,
    };
    tracing::debug!(
        records = view.header.record_count,
        rows = view.rows.len(),
        payload_bytes = read.payload_bytes,
        redacted,
        "eval inspect: view built"
    );
    view
}

fn numeric_fields(value: &Value, keys: &[&str]) -> Map<String, Value> {
    keys.iter()
        .filter_map(|key| {
            let field = value.get(*key)?;
            (field.is_i64() || field.is_u64()).then(|| ((*key).to_owned(), field.clone()))
        })
        .collect()
}

fn copy_label(value: &Value, out: &mut Map<String, Value>, key: &str, labels: &[&str]) {
    if let Some(text) = value.get(key).and_then(Value::as_str)
        && labels.contains(&text)
    {
        out.insert(key.to_owned(), Value::String(text.to_owned()));
    }
}

/// The `client_capture` label's Protected projection: the plane,
/// artifact state and status are closed labels and the row counts numeric;
/// the artifact path and digest are free-form strings, so they are
/// suppressed under redaction like every other Sensitive string.
pub(super) fn project_client_capture(value: Value, redacted: bool) -> Value {
    if !redacted {
        return value;
    }
    let mut out = Map::new();
    copy_label(&value, &mut out, "plane", &["client"]);
    copy_label(&value, &mut out, "raw_bytes", &["absent"]);
    copy_label(
        &value,
        &mut out,
        "in_container_model_calls",
        &["impossible", "not_observed"],
    );
    if let Some(reconciliation) = value.get("reconciliation") {
        let mut projected = numeric_fields(
            reconciliation,
            &[
                "model_calls",
                "records",
                "raw_rows",
                "rows_skipped",
                "request_only_rows",
                "completed_calls",
            ],
        );
        copy_label(
            reconciliation,
            &mut projected,
            "status",
            &["matched", "mismatched"],
        );
        if let Some(reasons) = reconciliation.get("reasons").and_then(Value::as_array) {
            projected.insert(
                "reasons".to_owned(),
                Value::Array(
                    reasons
                        .iter()
                        .filter(|reason| {
                            reason.as_str().is_some_and(|text| {
                                [
                                    "model_call_count",
                                    "record_identity",
                                    "raw_count",
                                    "raw_identity",
                                    "completed_identity",
                                    "usage",
                                    "usage_unavailable",
                                    "trajectory_unavailable",
                                    "artifact_unavailable",
                                ]
                                .contains(&text)
                            })
                        })
                        .cloned()
                        .collect(),
                ),
            );
        }
        out.insert("reconciliation".to_owned(), Value::Object(projected));
    }
    if let Some(raw) = value.get("raw") {
        let mut projected = numeric_fields(raw, &["rows", "rows_skipped"]);
        copy_label(raw, &mut projected, "status", &["complete", "partial"]);
        if let Some(reasons) = raw.get("partial_reasons").and_then(Value::as_array) {
            projected.insert(
                "partial_reasons".to_owned(),
                Value::Array(
                    reasons
                        .iter()
                        .filter(|reason| {
                            reason.as_str().is_some_and(|text| {
                                [
                                    "write_failed",
                                    "payload_missing",
                                    "raw_capture_resource_exhausted",
                                    "directory_sync_failed",
                                    "exchange_incomplete",
                                    "reconciliation_mismatch",
                                ]
                                .contains(&text)
                            })
                        })
                        .cloned()
                        .collect(),
                ),
            );
        }
        out.insert("raw".to_owned(), Value::Object(projected));
    }
    Value::Object(out)
}

/// One row's payload projections, in the event's contract order.
fn payload_rows(record: &TrajectoryRecord, read: &ReadTrajectory) -> Vec<PayloadRow> {
    let mut rows = Vec::new();
    match &record.event {
        TrajectoryEvent::ModelCallPlanned(planned) => {
            for (index, blob) in planned.appended.iter().enumerate() {
                rows.push(PayloadRow {
                    role: format!("appended[{index}]"),
                    payload: PayloadView::of(blob, read),
                });
            }
            if let Some(tools) = &planned.tools {
                rows.push(PayloadRow {
                    role: "tools".to_owned(),
                    payload: PayloadView::of(tools, read),
                });
            }
            rows.push(PayloadRow {
                role: "sampling".to_owned(),
                payload: PayloadView::of(&planned.sampling, read),
            });
        }
        TrajectoryEvent::ModelCallCompleted(completed) => {
            rows.push(PayloadRow {
                role: "message".to_owned(),
                payload: PayloadView::of(&completed.message, read),
            });
            for (index, call) in completed.tool_calls.iter().enumerate() {
                rows.push(PayloadRow {
                    role: format!("tool_calls[{index}].args"),
                    payload: PayloadView::of(&call.args, read),
                });
            }
        }
        TrajectoryEvent::FormatError(error) => {
            // The retained rejected assembly renders, labeled as rejected:
            // never omitted unlabeled, never mistaken for a completion's
            // payloads.
            if let Some(message) = &error.message {
                rows.push(PayloadRow {
                    role: "rejected message".to_owned(),
                    payload: PayloadView::of(message, read),
                });
            }
            for (index, call) in error.tool_calls.iter().enumerate() {
                rows.push(PayloadRow {
                    role: format!("rejected tool_calls[{index}].args"),
                    payload: PayloadView::of(&call.args, read),
                });
            }
        }
        TrajectoryEvent::ToolCallPlanned(planned) => rows.push(PayloadRow {
            role: "args".to_owned(),
            payload: PayloadView::of(&planned.args, read),
        }),
        TrajectoryEvent::ToolCallCompleted(completed) => rows.push(PayloadRow {
            role: "output".to_owned(),
            payload: PayloadView::of(&completed.output, read),
        }),
        _ => {}
    }
    rows
}

/// The stable one-line summary of one record, built from labels, counts, and
/// enum kinds — never payload text.
fn summarize(record: &TrajectoryRecord) -> String {
    match &record.event {
        TrajectoryEvent::Started(started) => format!(
            "session {} started; program {}; model-call limit {}",
            started.session_id,
            started.program.as_str(),
            started.limits.model_calls
        ),
        TrajectoryEvent::ModelCallPlanned(planned) => format!(
            "call {} planned: {} new messages, {}",
            planned.call,
            planned.appended.len(),
            planned.max_output_tokens.map_or_else(
                || "output tokens: server default".to_owned(),
                |cap| format!("max {cap} output tokens"),
            )
        ),
        TrajectoryEvent::ModelCallFirstToken(first) => {
            format!(
                "call {} first token observed (at_ns is the client-observed arrival)",
                first.call
            )
        }
        TrajectoryEvent::ModelCallCompleted(completed) => {
            let tool_calls = if completed.tool_calls.is_empty() {
                String::new()
            } else {
                format!(", {} tool calls", completed.tool_calls.len())
            };
            format!(
                "call {} completed: {}; {} in ({} cached) / {} out tokens{}",
                completed.call,
                wire_label(&completed.finish),
                completed.usage.prompt_tokens,
                completed.usage.cached_prompt_tokens,
                completed.usage.completion_tokens,
                tool_calls
            )
        }
        TrajectoryEvent::ModelCallFailed(failed) => {
            format!("call {} failed: {}", failed.call, wire_label(&failed.class))
        }
        TrajectoryEvent::FormatError(error) => {
            format!(
                "call {} format error: {}",
                error.call,
                wire_label(&error.kind)
            )
        }
        TrajectoryEvent::BudgetRefused(refused) => {
            let optional = |value: Option<u64>| {
                value.map_or_else(|| "unknown".to_owned(), |value| value.to_string())
            };
            format!(
                "budget refused ({}): unit {}, requested {}, committed {}, limit {}, remaining {}",
                refused.cause,
                refused.unit,
                refused.requested,
                refused.committed,
                optional(refused.limit),
                optional(refused.remaining),
            )
        }
        TrajectoryEvent::ContextCompaction(compaction) => {
            let call = compaction.call.map_or_else(
                || "no issued call".to_owned(),
                |call| format!("call {call}"),
            );
            format!(
                "context compaction ({}): {call} recovered by {} tier; {} messages retained, {} dropped, {} in the post-compaction history; sub-calls {} in / {} out tokens",
                wire_label(&compaction.trigger),
                wire_label(&compaction.tier),
                compaction.retained,
                compaction.dropped,
                compaction.history.len(),
                compaction.usage.prompt_tokens,
                compaction.usage.completion_tokens,
            )
        }
        TrajectoryEvent::ToolCallPlanned(planned) => {
            format!(
                "tool {} ({}) planned",
                planned.tool,
                planned.call_id.as_str()
            )
        }
        TrajectoryEvent::ToolCallCompleted(completed) => format!(
            "tool ({}) {} in {} ns; {} raw bytes",
            completed.call_id.as_str(),
            wire_label(&completed.termination),
            completed.duration_ns,
            completed.raw_output_bytes
        ),
        TrajectoryEvent::Waited(waited) => {
            format!("waited {}: {} ns", wire_label(&waited.kind), waited.ns)
        }
        TrajectoryEvent::ChildStarted(child) => format!(
            "child {} started; program {}",
            child.child,
            child.program.as_str()
        ),
        TrajectoryEvent::ChildStopped(child) => format!(
            "child {} stopped: {}; {} in / {} out tokens",
            child.child,
            wire_label(&child.stop),
            child
                .counters
                .uncached_input_tokens
                .saturating_add(child.counters.cached_input_tokens),
            child.counters.output_tokens
        ),
        TrajectoryEvent::Stopped(stopped) => format!(
            "stopped: {}; wall {} ns; {} in ({} cached) / {} out tokens",
            wire_label(&stopped.stop),
            stopped.ledger.wall_time_ns,
            stopped
                .counters
                .uncached_input_tokens
                .saturating_add(stopped.counters.cached_input_tokens),
            stopped.counters.cached_input_tokens,
            stopped.counters.output_tokens
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::agent::trajectory::AgentPath;
    use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
    use aiperf_core::model::agent::trajectory::ModelCallFirstTokenEvent;
    use aiperf_core::model::agent::trajectory::ModelCallIndex;
    use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
    use aiperf_core::model::agent::trajectory::ToolCallHeader;
    use aiperf_core::model::agent::trajectory::Usage;
    use aiperf_core::model::exchange::measure::FinishReason;
    use aiperf_core::model::exchange::wire::ToolCallId;
    use aiperf_results::agent::redact::TrajectoryRedactor;
    use serde_json::json;

    fn record(path: AgentPath, at_ns: i64, event: TrajectoryEvent) -> TrajectoryRecord {
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path,
            at_ns,
            event,
        }
    }

    fn planned(path: AgentPath, at_ns: i64) -> TrajectoryRecord {
        record(
            path,
            at_ns,
            TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(0),
                appended: Vec::new(),
                policy_records: Vec::new(),
                tools: None,
                sampling: Blob::elided(2),
                max_output_tokens: Some(10),
            }),
        )
    }

    fn completed(path: AgentPath, at_ns: i64) -> TrajectoryRecord {
        record(
            path,
            at_ns,
            TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(0),
                message: Blob::elided(2),
                tool_calls: ["CANARY-tool-a", "CANARY-tool-b"]
                    .iter()
                    .map(|id| ToolCallHeader {
                        call_id: ToolCallId::new(*id).expect("call id"),
                        name: "CANARY-name".to_owned(),
                        args: Blob::elided(2),
                    })
                    .collect(),
                finish: FinishReason::ToolCalls,
                usage: Usage {
                    prompt_tokens: 1,
                    cached_prompt_tokens: 0,
                    completion_tokens: 1,
                },
                record_uuid: uuid::Uuid::nil(),
            }),
        )
    }

    #[test]
    fn settlement_timings_join_by_path_without_inventing_ttft_and_preserve_parallel_tools() {
        let root = AgentPath::root();
        let child = root.child(0);
        let records = vec![
            planned(root.clone(), 100),
            planned(child.clone(), 150),
            record(
                root.clone(),
                295,
                TrajectoryEvent::ModelCallFirstToken(ModelCallFirstTokenEvent {
                    call: ModelCallIndex::new(0),
                }),
            ),
            completed(child, 250),
            completed(root, 300),
        ];
        let timings = model_call_timing(&records);
        assert_eq!(timings[0].event_settlement_ns, Some(200));
        assert_eq!(timings[1].event_settlement_ns, Some(100));
        assert_eq!(timings[0].tool_call_ids, ["CANARY-tool-a", "CANARY-tool-b"]);
        let json = serde_json::to_value(&timings).expect("json");
        assert!(json[0].get("ttft_ns").is_none());
        assert!(json[0].get("latency_ns").is_none());
        assert!(json[1].get("ttft_ns").is_none());
        assert_eq!(json[0]["fidelity"], "event_settlement_not_request_latency");
        assert_eq!(json[0]["clock"], "trajectory_clock");
        assert_eq!(checked_delta(100, 100), Some(0));
        assert_eq!(checked_delta(100, 99), None);
        assert_eq!(checked_delta(i64::MIN, i64::MAX), None);
        assert!(model_call_timing(&[completed(AgentPath::root(), 300)]).is_empty());
    }

    #[test]
    fn all_formats_keep_provenance_and_redact_untrusted_metadata() {
        let root = AgentPath::root();
        let records = vec![planned(root.clone(), 100), completed(root, 300)];
        let read = ReadTrajectory {
            records: records.clone(),
            sha256: "a".repeat(64),
            payload_bytes: 0,
            redacted: true,
            has_store: false,
        };
        let metadata = json!({
            "plane": "client", "raw_bytes": "absent",
            "raw": {"path": "CANARY-path", "digest": "sha256:CANARY-digest", "rows": 3,
                "rows_skipped": 1, "status": "partial", "CANARY-extra": "CANARY-value",
                "partial_reasons": ["payload_missing", "CANARY-reason"]},
            "in_container_model_calls": "not_observed",
            "CANARY-key": "CANARY-value"
        });
        let redactor = TrajectoryRedactor::keyed([7; 32]);
        let records: Vec<_> = records
            .iter()
            .map(|record| redactor.redacted(record))
            .collect();
        let mut view = build_view(&read, &records, "safe", true, true);
        view.client_capture = Some(project_client_capture(metadata.clone(), true));
        for rendered in [
            super::super::render_text(&view),
            super::super::render_html(&view),
            serde_json::to_string(&view).expect("json"),
        ] {
            assert!(!rendered.contains("CANARY"), "{rendered}");
            assert!(rendered.contains("trajectory_clock"));
            assert!(rendered.contains("event_settlement_ns"));
            assert!(!rendered.contains("ttft_ns"));
        }
        let projected = view.client_capture.as_ref().expect("capture");
        assert_eq!(projected["plane"], "client");
        assert_eq!(projected["raw"]["rows"], 3);
        assert_eq!(projected["raw"]["rows_skipped"], 1);
        assert_eq!(projected["raw"]["status"], "partial");
        assert_eq!(
            projected["raw"]["partial_reasons"],
            json!(["payload_missing"])
        );
        assert!(projected["raw"].get("path").is_none());
        assert_eq!(project_client_capture(metadata.clone(), false), metadata);
    }

    #[test]
    fn raw_capture_redacted_projection_keeps_only_closed_labels_and_counts() {
        let metadata = json!({
            "plane": "client", "raw_bytes": "absent", "CANARY-key": "CANARY-value",
            "raw": {"path": "CANARY-path", "digest": "sha256:CANARY-digest", "rows": 3,
                "rows_skipped": 1, "status": "partial", "CANARY-extra": "CANARY-value",
                "partial_reasons": ["payload_missing", "CANARY-reason", "directory_sync_failed", "exchange_incomplete", "reconciliation_mismatch"]},
            "in_container_model_calls": "not_observed",
            "reconciliation": {"status": "mismatched", "model_calls": 4, "records": 3,
                "raw_rows": 3, "rows_skipped": 0, "request_only_rows": 1, "completed_calls": 2,
                "reasons": ["usage", "CANARY-reason"], "CANARY-extra": "CANARY-value"}
        });
        let projected = project_client_capture(metadata.clone(), true);
        assert_eq!(
            projected,
            json!({
                "plane": "client", "raw_bytes": "absent",
                "raw": {"rows": 3, "rows_skipped": 1, "status": "partial",
                    "partial_reasons": ["payload_missing", "directory_sync_failed", "exchange_incomplete", "reconciliation_mismatch"]},
                "in_container_model_calls": "not_observed",
                "reconciliation": {"status": "mismatched", "model_calls": 4, "records": 3,
                    "raw_rows": 3, "rows_skipped": 0, "request_only_rows": 1, "completed_calls": 2,
                    "reasons": ["usage"]}
            })
        );
        assert!(!projected.to_string().contains("CANARY"));
        assert_eq!(project_client_capture(metadata.clone(), false), metadata);
    }

    #[test]
    fn absent_events_and_metadata_emit_no_new_sections() {
        let read = ReadTrajectory {
            records: Vec::new(),
            sha256: "a".repeat(64),
            payload_bytes: 0,
            redacted: false,
            has_store: false,
        };
        let view = build_view(&read, &[], "safe", false, false);
        assert!(!super::super::render_text(&view).contains("client_capture"));
        let json = serde_json::to_value(view).expect("json");
        assert!(json.get("client_capture").is_none());
        assert!(json.get("model_call_timing").is_none());
    }

    /// A format error's retained assembly renders, labeled as the rejected
    /// output — never omitted unlabeled, never reading as a completion's
    /// payloads. A plan-level rejection (no assembly) renders no rows.
    #[test]
    fn a_format_error_row_renders_its_retained_assembly_labeled_rejected() {
        use aiperf_core::model::agent::trajectory::FormatErrorEvent;
        use aiperf_core::model::agent::trajectory::FormatErrorKind;
        let root = AgentPath::root();
        let rejected = record(
            root.clone(),
            100,
            TrajectoryEvent::FormatError(FormatErrorEvent {
                call: ModelCallIndex::new(0),
                kind: FormatErrorKind::NoToolCall,
                usage: Usage::default(),
                message: Some(Blob::stored(
                    0,
                    bytes::Bytes::from_static(b"{\"role\":\"assistant\"}"),
                )),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("bad.0").expect("call id"),
                    name: "mystery".to_owned(),
                    args: Blob::stored(1, bytes::Bytes::from_static(b"{\"q\":1}")),
                }],
                finish: Some(FinishReason::ToolCalls),
                record_uuid: Some(uuid::Uuid::nil()),
            }),
        );
        let plan_level = record(
            root.clone(),
            200,
            TrajectoryEvent::FormatError(FormatErrorEvent {
                call: ModelCallIndex::new(1),
                kind: FormatErrorKind::TooManyToolCalls,
                usage: Usage::default(),
                message: None,
                tool_calls: Vec::new(),
                finish: None,
                // The producer writes the issued request's linkage here too.
                record_uuid: Some(uuid::Uuid::nil()),
            }),
        );
        let read = ReadTrajectory {
            records: vec![rejected.clone(), plan_level.clone()],
            sha256: "a".repeat(64),
            payload_bytes: 0,
            redacted: false,
            has_store: true,
        };
        let view = build_view(&read, &[rejected, plan_level], "safe", false, false);
        let row = &view.rows[0];
        assert_eq!(row.kind, "format_error");
        let roles: Vec<&str> = row.payloads.iter().map(|row| row.role.as_str()).collect();
        assert_eq!(roles, ["rejected message", "rejected tool_calls[0].args"]);
        assert_eq!(
            row.payloads[0].payload,
            PayloadView::Full {
                bytes: 20,
                text: "{\"role\":\"assistant\"}".to_owned()
            }
        );
        assert_eq!(
            row.payloads[1].payload,
            PayloadView::Full {
                bytes: 7,
                text: "{\"q\":1}".to_owned()
            }
        );
        assert!(
            view.rows[1].payloads.is_empty(),
            "a plan-level rejection has no assembly to render: {:?}",
            view.rows[1].payloads
        );
    }
}
