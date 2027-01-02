// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed streaming run identity and progress horizons.
//!
//! These are the truthful-progress values the streaming plane reports at a
//! stage boundary: how far discovery, acquisition, decode, ordering, admission,
//! and terminal settlement have advanced, plus the event-time and session-causal
//! completeness each of those horizons is proven against.

use serde::{Deserialize, Serialize};

use super::{
    identity::{ContentDigest, GlobalSequence, LogicalReplayRunId, SessionCausalFrontier},
    reliability::HandledIssueCut,
    unit::{EventTimeUtc, SourcePosition},
};

/// Stable checked identity of one logical streaming replay run.
///
/// Incarnation identity is deliberately excluded from run authority.
///
/// ```compile_fail,E0308
/// # use aiperf_workloads::streaming::{
/// #     progress::StreamRunIdentity,
/// #     identity::RunIncarnationId,
/// # };
/// let _ = StreamRunIdentity::new(RunIncarnationId::from_bytes([1; 32]));
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StreamRunIdentity(LogicalReplayRunId);

impl StreamRunIdentity {
    /// Construct identity from one stable logical replay run.
    #[must_use]
    pub const fn new(logical_replay_run: LogicalReplayRunId) -> Self {
        Self(logical_replay_run)
    }

    /// Borrow the stable logical replay run identity.
    #[must_use]
    pub const fn logical_replay_run(&self) -> &LogicalReplayRunId {
        &self.0
    }
}

macro_rules! typed_horizon {
    ($(#[$meta:meta])* $name:ident, $inner:ty) => {
        $(#[$meta])*
        #[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name($inner);

        impl $name {
            /// Construct a horizon in this domain.
            #[must_use]
            pub const fn new(value: $inner) -> Self {
                Self(value)
            }

            /// Borrow the domain-specific horizon value.
            #[must_use]
            pub const fn get(&self) -> &$inner {
                &self.0
            }
        }
    };
}

typed_horizon!(
    /// Greatest source position discovered by the source owner.
    DiscoveryHorizon,
    SourcePosition
);
typed_horizon!(
    /// Greatest source position acquired under immutable source identity.
    AcquisitionHorizon,
    SourcePosition
);
typed_horizon!(
    /// Greatest source position represented by decoder and downstream state.
    DecodeHorizon,
    SourcePosition
);
typed_horizon!(
    /// Greatest action assigned a stable global order.
    OrderedActionHorizon,
    GlobalSequence
);
typed_horizon!(
    /// Greatest globally ordered action admitted for execution.
    AdmissionHorizon,
    GlobalSequence
);
typed_horizon!(
    /// Greatest contiguous action with one authoritative terminal fact.
    TerminalActionHorizon,
    GlobalSequence
);

/// Event-time completeness represented by a progress cut.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventTimeWatermark {
    /// The source cannot currently prove event-time completeness.
    Unknown,
    /// No later event can precede this time.
    Hard {
        /// Greatest proven-complete event time.
        through: EventTimeUtc,
    },
    /// Completeness is policy-estimated and bound to the named late-data policy.
    Estimated {
        /// Greatest estimated-complete event time.
        through: EventTimeUtc,
        /// Semantic digest of the late-data policy supporting the estimate.
        late_policy_digest: ContentDigest,
    },
}

/// Complete typed progress cut the streaming plane can truthfully claim.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamProgressCut {
    /// Source discovery progress.
    pub discovered: DiscoveryHorizon,
    /// Immutable source acquisition progress.
    pub acquired: AcquisitionHorizon,
    /// Decoder progress represented by retained state.
    pub decoded: DecodeHorizon,
    /// Stable action-order progress.
    pub ordered: OrderedActionHorizon,
    /// Action-admission progress.
    pub admitted: AdmissionHorizon,
    /// Contiguous terminal-action progress.
    pub terminal: TerminalActionHorizon,
    /// Event-time completeness at this cut.
    pub event_watermark: EventTimeWatermark,
    /// Session-causal completeness at this cut.
    pub causal_frontier: SessionCausalFrontier,
    /// Detailed reliability roots handled by this cut.
    pub handled_issues: HandledIssueCut,
}
