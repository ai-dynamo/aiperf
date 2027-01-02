// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Payload-free observations of original native trajectory records.

use super::{
    AgentPath, ChildStoppedEvent, CompactionTier, CompactionTrigger, FormatErrorKind,
    ModelCallFailedEvent, ModelCallIndex, StoppedEvent, Usage, WaitedEvent,
};
use crate::model::agent::tool::ToolTermination;

/// Non-wire metadata from one original record, without payload access or authority.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrajectoryMetadata {
    /// Original dense trial-wide sequence, not a projection-local counter.
    pub seq: u64,
    /// Original numeric session ancestry, never a raw session identifier.
    pub path: AgentPath,
    /// Original injected-clock event instant; it can precede writer processing.
    pub at_ns: i64,
    /// Typed event facts with all payload and opaque identifier fields removed.
    pub event: TrajectoryMetadataEvent,
}

/// Existing native observations with raw identities, blobs and authored labels removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrajectoryMetadataEvent {
    /// Session open; excludes program, parent-call and session strings.
    Started,
    /// Write-ahead model-call intent, not backend dispatch evidence.
    ModelCallPlanned(ModelCallIndex),
    /// First-token instant, possibly restamped earlier than submission.
    ModelCallFirstToken(ModelCallIndex),
    /// Settled model call with the original normalized usage ledger.
    ModelCallCompleted {
        /// Original session-local model-call index.
        call: ModelCallIndex,
        /// Original ledger values, not proof of optional wire measurements.
        usage: Usage,
    },
    /// Failed model call with its existing content-free classification.
    ModelCallFailed(ModelCallFailedEvent),
    /// Rejected model output without the original assembly or tool headers.
    FormatError {
        /// Original session-local model-call index.
        call: ModelCallIndex,
        /// Closed format-error class.
        kind: FormatErrorKind,
        /// Original normalized token ledger.
        usage: Usage,
    },
    /// Budget reservation refusal, without its raw cause or unit labels.
    BudgetRefused,
    /// Write-ahead tool intent, identified only by the outer record sequence.
    ToolCallPlanned,
    /// A returned tool observation; Running does not prove command termination.
    ToolCallCompleted {
        /// Matching original intent sequence when it was observed by this writer.
        planned_seq: Option<u64>,
        /// Original closed observation/termination classification.
        termination: ToolTermination,
        /// Original call duration, not the writer's processing time.
        duration_ns: u64,
    },
    /// Existing harness-side wait accounting.
    Waited(WaitedEvent),
    /// Delegation admission with only numeric child ancestry.
    ChildStarted(AgentPath),
    /// Settled delegated session with content-free stop/counter facts.
    ChildStopped(ChildStoppedEvent),
    /// A context compaction settled the provider-rejected call (when
    /// present) and replaced the history; content-free trigger, tier and
    /// sub-call usage only.
    ContextCompaction {
        /// The settled call, when a provider rejection triggered recovery.
        call: Option<ModelCallIndex>,
        /// Original trigger classification.
        trigger: CompactionTrigger,
        /// Original recovery-tier classification.
        tier: CompactionTier,
        /// Original summarization sub-call usage ledger.
        usage: Usage,
    },
    /// Agent stop and ledger, never verifier or playback success authority.
    Stopped(Box<StoppedEvent>),
}
