// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Pure view model shared by the HTML renderer and the JSON `inspect` projection.
//!
//! The view model sorts artifact descriptors and all derived groupings by their
//! canonical IDs and preserves ledger sequence for equal offsets, so both
//! renderers emit byte-identical output for an identical bundle.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::playback::bundle::{Bundle, EventDetail, EventKind, PlaybackEventV1};

/// One display row: the event plus a stable, human-readable label.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ViewRow {
    /// The underlying event.
    pub event: PlaybackEventV1,
    /// Stable event-kind label.
    pub kind_label: &'static str,
    /// Stable short summary of the redacted detail.
    pub summary: String,
}

/// The pure, deterministic view model for one bundle.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BundleView {
    /// Manifest-derived summary strip.
    pub summary: SummaryStrip,
    /// Rows in `(offset_ns, sequence)` total order.
    pub rows: Vec<ViewRow>,
    /// Sorted artifact descriptors.
    pub artifacts: Vec<crate::playback::bundle::ArtifactDescriptor>,
    /// Event-kind counts, keyed by stable label.
    pub kind_counts: BTreeMap<&'static str, usize>,
}

/// The fixed summary strip shown above the timeline.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SummaryStrip {
    /// Bundle identity.
    pub bundle_id: String,
    /// Execution identity.
    pub execution_id: String,
    /// Source kind.
    pub source_kind: String,
    /// Frozen result state.
    pub result_state: String,
    /// Frozen integrity state.
    pub integrity_state: String,
    /// Whether the execution is comparable.
    pub comparability: bool,
    /// Applied redaction policy.
    pub redaction_policy: String,
    /// Total event count.
    pub event_count: u64,
}

/// Build the deterministic view model for a validated bundle.
#[must_use]
pub fn build_view(bundle: &Bundle) -> BundleView {
    let mut rows: Vec<ViewRow> = bundle
        .events
        .iter()
        .map(|event| ViewRow {
            event: event.clone(),
            kind_label: kind_label(event.detail.kind()),
            summary: summarize(&event.detail),
        })
        .collect();
    // Stable by (offset_ns, sequence); sequence is already unique and increasing.
    rows.sort_by_key(|row| (row.event.offset_ns, row.event.sequence));

    let mut kind_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for row in &rows {
        *kind_counts.entry(row.kind_label).or_insert(0) += 1;
    }

    let mut artifacts = bundle.artifacts.clone();
    artifacts.sort_by(|a, b| a.digest.cmp(&b.digest));

    BundleView {
        summary: SummaryStrip {
            bundle_id: bundle.manifest.bundle_id.clone(),
            execution_id: bundle.manifest.execution_id.clone(),
            source_kind: bundle.manifest.source_kind.clone(),
            result_state: bundle.manifest.result_state.clone(),
            integrity_state: bundle.manifest.integrity_state.clone(),
            comparability: bundle.manifest.comparability,
            redaction_policy: bundle.manifest.redaction_policy.clone(),
            event_count: bundle.manifest.event_count,
        },
        rows,
        artifacts,
        kind_counts,
    }
}

/// Stable label for a closed event kind.
#[must_use]
pub fn kind_label(kind: EventKind) -> &'static str {
    match kind {
        EventKind::ExecutionStarted => "execution_started",
        EventKind::ExecutionTerminal => "execution_terminal",
        EventKind::ModelCallStarted => "model_call_started",
        EventKind::ModelCallTerminal => "model_call_terminal",
        EventKind::AgentDecision => "agent_decision",
        EventKind::ToolStarted => "tool_started",
        EventKind::ToolTerminal => "tool_terminal",
        EventKind::SandboxTransition => "sandbox_transition",
        EventKind::ArtifactFrozen => "artifact_frozen",
        EventKind::VerifierTerminal => "verifier_terminal",
        EventKind::ScoreSelected => "score_selected",
        EventKind::Warning => "warning",
    }
}

/// Stable short summary of a redacted detail, never raw payload bytes.
#[must_use]
pub fn summarize(detail: &EventDetail) -> String {
    match detail {
        EventDetail::ExecutionStarted { source_kind, .. } => format!("started ({source_kind})"),
        EventDetail::ExecutionTerminal {
            terminal_reason, ..
        } => format!("terminal ({terminal_reason})"),
        EventDetail::ModelCallStarted(call) => format!("model call {} (started)", call.trace_id),
        EventDetail::ModelCallTerminal(call) => {
            format!("model call {} ({})", call.trace_id, call.status_class)
        }
        EventDetail::AgentDecision(decision) => format!("decision ({})", decision.transition_kind),
        EventDetail::ToolStarted(tool) => format!("tool {} (started)", tool.tool_class),
        EventDetail::ToolTerminal(tool) => {
            format!("tool {} ({})", tool.tool_class, tool.status_class)
        }
        EventDetail::SandboxTransition(sandbox) => {
            format!(
                "sandbox {} ({})",
                sandbox.lifecycle_state, sandbox.network_policy_class
            )
        }
        EventDetail::ArtifactFrozen { role, .. } => format!("artifact frozen ({role})"),
        EventDetail::VerifierTerminal(verifier) => format!("verifier {}", verifier.verifier_id),
        EventDetail::ScoreSelected(score) => match (&score.score_name, score.score_value) {
            (Some(name), Some(value)) => format!("score {name} = {value}"),
            (Some(name), None) => format!("score {name} selected"),
            _ => "score selected".to_owned(),
        },
        EventDetail::Warning(warning) => format!("warning ({})", warning.code),
    }
}
