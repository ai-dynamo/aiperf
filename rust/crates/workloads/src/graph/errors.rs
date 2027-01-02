// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Error types for the dataflow runtime.

use crate::graph::channel_store::StoreError;

/// A trace-terminating error: it aborts the trace's remaining node firings.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TraceError {
    /// A channel orphaned (a producer failed and its readers cannot be
    /// satisfied), or another channel-store error.
    #[error("{0}")]
    Store(#[from] StoreError),
    /// A configured client cancellation terminated one node and therefore the trace.
    #[error("{0}")]
    Cancelled(String),
    /// A graph contains a node kind this executor does not implement yet.
    #[error("graph node {node_id:?} has unsupported kind {kind:?}")]
    UnsupportedNode {
        /// Stable graph node identifier.
        node_id: String,
        /// Serialized node-kind label.
        kind: &'static str,
    },
    /// A trace program selected a driver unavailable at this execution boundary.
    #[error("graph trace program has unsupported driver {0:?}")]
    UnsupportedDriver(String),
    /// An ordinary model transport proved provider origin before a decision.
    #[error("model provider failed before a trustworthy decision")]
    ProviderFailure,
    /// A tool-environment infrastructure failure scoped to one trial:
    /// container/image/workspace start, or exec infrastructure during a
    /// measured command. Trial-local under the whole-system replay record —
    /// it fails only its own trace (partial evidence retained) and never
    /// trips the phase's run-fatal latch. Integrity failures (source,
    /// planning, audit join) never take this variant.
    #[error("tool environment {stage} failed: {message}")]
    ToolEnvironment {
        /// The lifecycle stage that failed.
        stage: ToolEnvironmentStage,
        /// The environment layer's own diagnostic (content-free).
        message: String,
    },
    /// Independently owned reporting or retirement failures from one finalizer.
    #[error("{}", display_finalization_failures(.primary, .secondary))]
    Finalization {
        /// The first actual failure remains the error-chain authority.
        #[source]
        primary: Box<TraceError>,
        /// Further typed failures, without replacing or stringifying the first.
        secondary: Vec<TraceError>,
    },
    /// The trace can make no further progress: every node future that is still
    /// alive is parked on an input channel or an in-edge event that no other
    /// node can still produce. Detected deterministically when the runnable part
    /// of the trace has drained, instead of hanging or being truncated away.
    #[error("{}", display_stalled(.trace_id, .parked, .never_scheduled))]
    Stalled {
        /// The stalled trace.
        trace_id: String,
        /// Every parked node with the channels and in-edge events it never got,
        /// in node-id order.
        parked: Vec<StalledNode>,
        /// Declared nodes that were never scheduled because their predecessors
        /// never released them, in node-id order.
        never_scheduled: Vec<String>,
    },
    /// Any other structural error (e.g. an unsupported graph topology or a cycle).
    #[error("{0}")]
    Other(String),
}

/// One node a stalled trace left parked, with what it was still waiting for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StalledNode {
    /// The parked node.
    pub node: String,
    /// The unreached sources: an input channel (with the nodes that would write
    /// it) or an in-edge event (dispatch, first token or completion of a node).
    pub awaiting: Vec<String>,
}

fn display_stalled(trace_id: &str, parked: &[StalledNode], never_scheduled: &[String]) -> String {
    let parked = parked
        .iter()
        .map(|stalled| {
            format!(
                "node {:?} waiting on {}",
                stalled.node,
                stalled.awaiting.join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    let mut text =
        format!("trace {trace_id:?} stalled: no node can make progress; parked nodes: {parked}");
    if !never_scheduled.is_empty() {
        text.push_str("; never scheduled: ");
        text.push_str(
            &never_scheduled
                .iter()
                .map(|node| format!("{node:?}"))
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
    text
}

/// The bounded tool-environment lifecycle stages a trial-local failure
/// can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolEnvironmentStage {
    /// Container image inspect, create, start, or workspace provisioning.
    Start,
    /// Command execution infrastructure inside the environment.
    Exec,
}

impl std::fmt::Display for ToolEnvironmentStage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Start => formatter.write_str("start"),
            Self::Exec => formatter.write_str("exec"),
        }
    }
}

/// Bounded, content-free cause codes for recorded-replay trial failures.
/// These codes are the only failure-cause strings that may cross into
/// replay evidence documents (checkpoints, failures reports): they name the
/// failing stage and never carry prompt, tool, endpoint, or provider text —
/// the whole-system replay record's typed stage + cause diagnostic contract
/// (string-matched classification has no standing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceFailureCause {
    /// The tool environment failed to start (image inspect, container
    /// create/start, workspace provisioning).
    ToolEnvironmentStart,
    /// Command execution infrastructure failed inside the environment.
    ToolEnvironmentExec,
}

impl std::fmt::Display for TraceFailureCause {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ToolEnvironmentStart => formatter.write_str("tool_environment_start"),
            Self::ToolEnvironmentExec => formatter.write_str("tool_environment_exec"),
        }
    }
}

fn display_finalization_failures(primary: &TraceError, secondary: &[TraceError]) -> String {
    std::iter::once(primary)
        .chain(secondary)
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

impl TraceError {
    /// Retain all actual finalization failures without converting their causes to strings.
    pub fn finalization_failures(errors: impl IntoIterator<Item = Self>) -> Option<Self> {
        let mut errors = errors.into_iter();
        let primary = errors.next()?;
        let secondary = errors.collect::<Vec<_>>();
        if secondary.is_empty() {
            Some(primary)
        } else {
            Some(Self::Finalization {
                primary: Box::new(primary),
                secondary,
            })
        }
    }

    /// A short, stable classification of the error kind.
    pub fn kind(&self) -> &'static str {
        match self {
            TraceError::Store(StoreError::Orphaned { .. }) => "orphan",
            TraceError::Store(_) => "store",
            TraceError::Cancelled(_) => "cancelled",
            TraceError::UnsupportedNode { .. } => "unsupported_node",
            TraceError::UnsupportedDriver(_) => "unsupported_driver",
            TraceError::ProviderFailure => "provider_failure",
            TraceError::ToolEnvironment { .. } => "tool_environment",
            TraceError::Finalization { .. } => "finalization_failure",
            TraceError::Stalled { .. } => "stalled",
            TraceError::Other(_) => "other",
        }
    }

    /// Whether this failure is scoped to its own trial and must not trip
    /// the phase's run-fatal latch.
    pub fn is_attempt_local(&self) -> bool {
        matches!(self, TraceError::ToolEnvironment { .. })
    }

    /// Whether this failure is unexpected at run scope and counts toward the
    /// phase's failure record and abort policy: every terminal error except a
    /// configured cancellation or a trial-local tool-environment failure
    /// (the recorded containment semantics). The single predicate shared by
    /// the phase latch, the abort-policy guards, and the failure record.
    pub fn is_run_unexpected(&self) -> bool {
        !matches!(self, TraceError::Cancelled(_)) && !self.is_attempt_local()
    }

    /// The bounded, content-free failure cause for replay evidence, when
    /// this error carries one. Run-fatal kinds return `None`: they fail the
    /// run itself rather than one trial, and the phase's failure records
    /// are their diagnostic surface.
    pub fn failure_cause(&self) -> Option<TraceFailureCause> {
        match self {
            TraceError::ToolEnvironment { stage, .. } => Some(match stage {
                ToolEnvironmentStage::Start => TraceFailureCause::ToolEnvironmentStart,
                ToolEnvironmentStage::Exec => TraceFailureCause::ToolEnvironmentExec,
            }),
            _ => None,
        }
    }
}
