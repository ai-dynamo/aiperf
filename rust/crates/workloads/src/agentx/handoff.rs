// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure warmup→profiling handoff for the canonical AgentX instance scheduler.
//!
//! The cross-phase carrier holds **logical recorded state only**: the realized
//! tree's identity graph (root/member UUIDs), its cache-bust marker digest, the
//! tree replay origin, every live member's ORIGINAL next-turn cursor with all
//! observed join memberships, and the completed turn frontier of every
//! recursively reachable stream. It never carries a built `aiperf_core::dispatch::turn::TurnToSend`,
//! a session backend, request bytes, or a timer; the profiling phase recreates a
//! fresh native session per member from source + original cursor + the retained
//! marker scalar and rebuilds every body under profiling build options (never
//! reusing warmup `max_tokens=1` bytes). The same UUID graph, marker digest, and
//! origin survive the boundary unchanged (oracle `_returned_credit_handoff_state`
//! / `_pending_turn_handoff_state` reusing `x_correlation_id` verbatim, at pin e4bb2f83).
//!
//! Two warmup modes produce the handoff:
//!
//! - [`WarmupHandoffMode::BaselinePrimers`](crate::agentx::handoff::WarmupHandoffMode::BaselinePrimers): ordinary snapshot primers never
//!   advance a member's snapshot cursor, so every member resumes at its initial
//!   `next_turn_index` under the same identity graph.
//! - [`WarmupHandoffMode::Pressure`](crate::agentx::handoff::WarmupHandoffMode::Pressure): accelerated cache-pressure advances the
//!   frontier; live members carry their actual next original index, and
//!   quota-deferred or barrier-retained work survives as the member's pending
//!   logical cursor (its unissued original index — Python
//!   `_pending_turn_handoff_state`).
//!
//! # Dispatch offset
//!
//! A resumed stream's next dispatch offset anchors on the tree's stored replay
//! origin — the sampled t\* for an initial tree, the recycled root's first
//! recorded timestamp for a recycled tree (`_replay_origin_ms_by_root`)
//! — never on drain wall-time:
//! `max(0, original_ts[next] - origin)` when the next timestamp is present and
//! finite, else the recorded end-to-start fallback chain (`_handoff_delay_ms`,
//! 1171-1195): finite recorded `delay_ms` wins (floored at 0), then
//! `next_ts - prev_ts - max(0, prev_api_ms)`, else 0. See
//! [`origin_anchored_offset_ms`](crate::agentx::handoff::origin_anchored_offset_ms) and [`base_delay_ms`](crate::agentx::handoff::base_delay_ms).

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::agentx::replay_gate::ReplayGate;
use crate::agentx::trajectory_snapshot::{BranchRef, JoinMembership};

/// Coerce a recorded value to finite ms, treating non-finite as absent
/// (port of Python `_as_timestamp_ms`).
fn as_timestamp_ms(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite())
}

/// Recorded next-turn/previous-turn metadata a resumed stream needs to compute
/// its fallback dispatch delay (the inputs of Python `_handoff_delay_ms`).
///
/// All fields are already `_as_timestamp_ms`-coerced by the caller: a
/// non-finite or absent source value is `None`. When `next_delay_ms` is
/// `Some`, it wins; otherwise the timestamp fallback applies.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HandoffBaseDelayInputs {
    /// The next turn's recorded relative `delay_ms`, when present and finite.
    pub next_delay_ms: Option<f64>,
    /// The previous turn's absolute `timestamp_ms`.
    pub prev_timestamp_ms: Option<f64>,
    /// The next turn's absolute `timestamp_ms`.
    pub next_timestamp_ms: Option<f64>,
    /// The previous turn's recorded `api_time_ms` (server duration).
    pub prev_api_time_ms: Option<f64>,
}

/// Recorded end-to-start delay from a returned turn to its next turn (port of
/// Python `_handoff_delay_ms`).
///
/// The finite recorded `delay_ms` path wins (floored at 0); a turn-0 resume
/// defers to the caller (0); otherwise `next_ts - prev_ts - max(0, prev_api)`
/// floored at 0, and 0 when either timestamp is absent.
pub fn base_delay_ms(inputs: &HandoffBaseDelayInputs) -> f64 {
    if let Some(delay) = as_timestamp_ms(inputs.next_delay_ms) {
        return delay.max(0.0);
    }
    match (
        as_timestamp_ms(inputs.prev_timestamp_ms),
        as_timestamp_ms(inputs.next_timestamp_ms),
    ) {
        (Some(prev_ts), Some(next_ts)) => {
            let prev_duration = as_timestamp_ms(inputs.prev_api_time_ms)
                .unwrap_or(0.0)
                .max(0.0);
            (next_ts - prev_ts - prev_duration).max(0.0)
        }
        _ => 0.0,
    }
}

/// Residual dispatch offset for a resumed stream: the replay-origin-anchored
/// primary path `max(0, next_ts - origin_ms)` when the next turn's original
/// timestamp is present and finite, else the recorded end-to-start fallback
/// (matches `_handoff_replay_offset_ms` composed with `_handoff_delay_ms` at pin e4bb2f83).
pub fn origin_anchored_offset_ms(
    next_timestamp_ms: Option<f64>,
    origin_ms: f64,
    fallback_base_ms: f64,
) -> f64 {
    match as_timestamp_ms(next_timestamp_ms) {
        Some(next_ts) => (next_ts - origin_ms).max(0.0),
        None => fallback_base_ms,
    }
}

/// A stream's next dispatch offset from its [`HandoffBaseDelayInputs`] plus the
/// tree replay origin: the origin-anchored primary path when
/// `next_timestamp_ms` is available, else the recorded end-to-start fallback.
pub fn handoff_offset_ms(inputs: &HandoffBaseDelayInputs, origin_ms: f64) -> f64 {
    origin_anchored_offset_ms(inputs.next_timestamp_ms, origin_ms, base_delay_ms(inputs))
}

/// Signal an accelerated-warmup drain (port of Python
/// `_finish_accelerated_warmup`): pause the replay
/// barrier gate so no newly ready turn is issued, letting the already-issued
/// requests drain.
///
/// The `mark_sending_complete` half (stop new issuance) is the caller's
/// drain-latch flag; the scheduler arms this via its duration timer.
pub fn finish_accelerated(gate: &RefCell<ReplayGate>) {
    gate.borrow_mut().pause_releases();
}

/// Which warmup execution produced a [`WarmupHandoff`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WarmupHandoffMode {
    /// Ordinary snapshot primers only: member cursors are exactly the initial
    /// snapshot's `next_turn_index` values (primers never advance the cursor).
    #[default]
    BaselinePrimers,
    /// Accelerated cache-pressure: member cursors/advanced frontier reflect the
    /// drained pressure replay, including pending unissued cursors.
    Pressure,
}

/// One live member occurrence's logical resume state.
///
/// Identity is the OCCURRENCE (a repeated child template under one tree
/// realizes once per occurrence); `template_id` is retained for static-fact
/// lookups and replay-gate keys, never as the session-routing key.
#[derive(Debug, Clone, PartialEq)]
pub struct MemberHandoff {
    /// Canonical template conversation id.
    pub template_id: String,
    /// Occurrence ordinal in the tree's canonical member order (root first when
    /// live, then source branch-list and branch child-list order).
    pub occurrence: usize,
    /// This occurrence's instance session UUID (string form), minted at
    /// realization and stable across the phase boundary.
    pub session_uuid: String,
    /// ORIGINAL next turn index (the pending logical cursor). A quota-deferred
    /// or barrier-retained member carries its unissued index here (Python
    /// `_pending_turn_handoff_state`: `next_turn_index = turn.turn_index`).
    pub next_turn_index: usize,
    /// Whether the next dispatch waits on live children at a consuming join.
    pub waiting_on_children: bool,
    /// ALL observed consuming join memberships for this member (Python
    /// `snapshot_annotations`) — never reduced
    /// to the initial snapshot's first membership.
    pub join_memberships: Vec<JoinMembership>,
}

/// One lane's live tree instance at the phase boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeHandoff {
    /// Canonical root template id (real source metadata identity, retained even
    /// for a rootless tree whose root has no live stream).
    pub root_template: String,
    /// Instance root UUID (string form of the uuid4 minted at realization;
    /// synthetic but retained for a rootless tree). Profiling re-opens the
    /// native tree-owner lease under THIS identity.
    pub root_uuid: String,
    /// Tree replay origin in original ms: the lane's sampled t\* for an initial
    /// tree; the root's first recorded timestamp for a recycled tree.
    pub origin_ms: f64,
    /// The instance's bound cache-bust marker digest (the 12-hex session scalar
    /// value); `None` when the run's cache-bust target mints no per-tree marker.
    pub marker_hex: Option<String>,
    /// Full minted cache-bust marker text (whitespace edges included),
    /// retained verbatim for the raw-record export fields; `None` when the
    /// run's cache-bust target mints no per-tree marker.
    pub marker_text: Option<String>,
    /// Live member occurrences in canonical order. Members whose streams fully
    /// completed live on only through `completed_prefixes`.
    pub members: Vec<MemberHandoff>,
    /// Exclusive completed prefix per member template, covering ALL recursively
    /// reachable streams including fully finished ones (Python
    /// `_replay_resume_boundaries`).
    pub completed_prefixes: BTreeMap<String, usize>,
    /// Identity of every branch object already FIRED at the boundary —
    /// snapshot-admitted branches plus every causally fired branch. Resume must
    /// not reconstruct this from completed prefixes alone: a branch admitted at
    /// t\* whose declaring turn is still ahead would otherwise refire and
    /// replay an already-completed child.
    pub fired_branches: Vec<BranchRef>,
}

/// The pure cross-phase warmup→profiling handoff: per-lane realized tree state
/// plus the shared recycle sampler/ledger cursors. Contains no request bodies,
/// session backends, or timers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WarmupHandoff {
    /// Projection of the owning InstanceBook's per-lane root-draw cursors.
    pub lane_recycle_draws: BTreeMap<usize, u64>,
    /// Projection of the owning InstanceBook's lane lifetimes, including
    /// recycling and the warmup-to-profiling generation transition.
    pub lane_generations: BTreeMap<usize, u64>,
    /// Per-lane live tree instance, keyed by absolute lane index. A lane absent
    /// here drained completely and draws a fresh recycle root at resume.
    pub lanes: BTreeMap<usize, TreeHandoff>,
    /// Recycle draws made so far across phases; the shared roots-only
    /// sequential sampler continues from `sampler_draws + recycle_draws`.
    pub recycle_draws: u64,
    /// Base trace id -> highest minted cache-bust recycle pass, shared across
    /// phases so every fresh tree instance mints a distinct digest.
    pub recycle_pass: BTreeMap<String, i64>,
    /// Root identities already admitted by a full pass. This is runtime-only
    /// coverage state, distinct from request ordinals and per-lane draw counts.
    pub full_pass_covered: std::collections::BTreeSet<String>,
    /// Which warmup execution produced this handoff.
    pub mode: WarmupHandoffMode,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(
        next_delay_ms: Option<f64>,
        prev_timestamp_ms: Option<f64>,
        next_timestamp_ms: Option<f64>,
        prev_api_time_ms: Option<f64>,
    ) -> HandoffBaseDelayInputs {
        HandoffBaseDelayInputs {
            next_delay_ms,
            prev_timestamp_ms,
            next_timestamp_ms,
            prev_api_time_ms,
        }
    }

    #[test]
    fn base_delay_prefers_recorded_delay_then_timestamp_fallback() {
        // Recorded delay wins outright (floored at 0).
        assert_eq!(
            base_delay_ms(&inputs(Some(12.5), Some(100.0), Some(140.0), Some(30.0))),
            12.5
        );
        assert_eq!(
            base_delay_ms(&inputs(Some(-3.0), Some(100.0), Some(140.0), None)),
            0.0
        );
        // Timestamp fallback: next_ts - prev_ts - max(0, prev_api), floored.
        assert_eq!(
            base_delay_ms(&inputs(None, Some(100.0), Some(140.0), Some(30.0))),
            10.0
        );
        assert_eq!(
            base_delay_ms(&inputs(None, Some(100.0), Some(105.0), Some(30.0))),
            0.0
        );
        // Negative recorded api durations clamp to zero width.
        assert_eq!(
            base_delay_ms(&inputs(None, Some(100.0), Some(140.0), Some(-5.0))),
            40.0
        );
        // Missing timestamps fall to 0.
        assert_eq!(
            base_delay_ms(&inputs(None, None, Some(140.0), Some(30.0))),
            0.0
        );
        assert_eq!(base_delay_ms(&inputs(None, Some(100.0), None, None)), 0.0);
        // Non-finite inputs are treated as absent.
        assert_eq!(
            base_delay_ms(&inputs(
                Some(f64::NAN),
                Some(100.0),
                Some(150.0),
                Some(20.0)
            )),
            30.0
        );
    }

    #[test]
    fn origin_anchored_offset_prefers_origin_minus_timestamp() {
        // Primary path: next original timestamp minus the tree origin.
        assert_eq!(origin_anchored_offset_ms(Some(800.0), 300.0, 55.0), 500.0);
        // Recorded pre-origin resume clamps at zero.
        assert_eq!(origin_anchored_offset_ms(Some(200.0), 300.0, 55.0), 0.0);
        // Missing timestamp uses the end-to-start fallback verbatim.
        assert_eq!(origin_anchored_offset_ms(None, 300.0, 55.0), 55.0);
        assert_eq!(
            origin_anchored_offset_ms(Some(f64::INFINITY), 300.0, 7.0),
            7.0
        );
    }

    #[test]
    fn handoff_offset_composes_origin_and_fallback() {
        assert_eq!(
            handoff_offset_ms(&inputs(None, Some(100.0), Some(140.0), Some(30.0)), 50.0),
            90.0
        );
        assert_eq!(
            handoff_offset_ms(&inputs(Some(12.0), Some(100.0), None, None), 50.0),
            12.0
        );
    }

    #[test]
    fn handoff_dto_carries_pure_logical_state() {
        let handoff = WarmupHandoff {
            lane_recycle_draws: BTreeMap::from([(2, 7)]),
            lane_generations: BTreeMap::from([(2, 3)]),
            lanes: BTreeMap::from([(
                2,
                TreeHandoff {
                    root_template: "t".into(),
                    root_uuid: "00000000-0000-0000-0000-0000000000aa".into(),
                    origin_ms: 42.5,
                    marker_hex: Some("012345abcdef".into()),
                    marker_text: Some("[rid:012345abcdef]\n\n".into()),
                    members: vec![MemberHandoff {
                        template_id: "t::sa:a".into(),
                        occurrence: 1,
                        session_uuid: "00000000-0000-0000-0000-0000000000bb".into(),
                        next_turn_index: 3,
                        waiting_on_children: false,
                        join_memberships: vec![JoinMembership {
                            parent_template: "t".into(),
                            branch_id: "br:a".into(),
                            target_turn_index: 5,
                        }],
                    }],
                    completed_prefixes: BTreeMap::from([("t".to_string(), 4_usize)]),
                    fired_branches: Vec::new(),
                },
            )]),
            recycle_draws: 7,
            recycle_pass: BTreeMap::from([("t".to_string(), 2_i64)]),
            full_pass_covered: std::collections::BTreeSet::new(),
            mode: WarmupHandoffMode::Pressure,
        };
        let lane = &handoff.lanes[&2];
        assert_eq!(lane.members[0].next_turn_index, 3);
        assert_eq!(lane.members[0].join_memberships.len(), 1);
        assert_eq!(lane.completed_prefixes["t"], 4);
        assert_eq!(handoff.recycle_draws, 7);
        assert_eq!(handoff.lane_recycle_draws[&2], 7);
        assert_eq!(handoff.lane_generations[&2], 3);
        assert_eq!(handoff.mode, WarmupHandoffMode::Pressure);
        assert_eq!(
            WarmupHandoffMode::default(),
            WarmupHandoffMode::BaselinePrimers
        );
    }
}
