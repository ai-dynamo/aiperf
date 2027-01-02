// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal per-phase lifecycle measurement facts carried by distributed
//! worker group partitions.
//!
//! Each worker group running an admitted phase program ships one
//! [`TerminalPhaseLifecycleFacts`]: the member's run-origin UTC instant plus
//! every configured phase's terminal lifecycle fact. The controller validates
//! each accepted member's carrier against the admitted configured identities
//! ([`validate_terminal_phase_lifecycle`]) and merges the accepted set onto
//! one shared timeline ([`merge_terminal_phase_lifecycles`]), producing the
//! run's merged profiling lifecycle window — the same denominator the
//! single-process export context uses.
//!
//! Timeline contract: per-phase bounds sit on the member's own run-origin
//! timeline, the same base as its record rows. Members on unrelated run
//! origins become comparable only after shifting each bound by the member's
//! origin delta from the shared reference (the earliest dated origin) — the
//! identical shift the record/store merge applies to rows, so rows and
//! lifecycle bounds share one coordinate system. A member on a virtual clock
//! carries no origin; undated members already share one simulated timeline
//! and shift by zero. A dated member beside an undated one is rejected
//! rather than silently filtered.
//!
//! Lifecycle semantics mirror the phase driver's terminal snapshots:
//! `start_ns` is the actual phase start (`None` — never started — is not a
//! zero-width phase), `requests_end_ns` is return-drain completion (`None`
//! while unknown), and `sent_end_ns` is the issuance-closed instant, carried
//! only so the accepting side can validate causality; it is never published
//! in a phase manifest. An unstarted phase contributes no concrete bounds; a
//! started phase whose drain never finished keeps an unknown end, which must
//! never become a completed maximum over only the known ends.

use serde::{Deserialize, Serialize};

use crate::model::metrics::window::Phase;

/// The configured identity of one authored phase, composed by the
/// controller's admitted lowerer: the authority a member's terminal carrier
/// is validated against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfiguredPhaseIdentity {
    /// Stable user-authored phase name.
    pub name: String,
    /// Semantic warmup or profiling role.
    pub kind: Phase,
}

/// One configured phase's terminal lifecycle fact, as one worker group
/// member observed it. All bounds are on the member's own run-origin
/// timeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalPhaseLifecycleFact {
    /// Zero-based position in the configured phase program.
    pub phase_index: u32,
    /// Stable configured phase identifier (the authored phase name).
    pub phase_id: String,
    /// Warmup or profiling role.
    pub phase_kind: Phase,
    /// Actual phase start; `None` when the phase never started.
    pub start_ns: Option<i64>,
    /// Issuance-closed instant. Retained on the wire only so the accepting
    /// side can validate bound causality; never rendered into a phase
    /// manifest.
    pub sent_end_ns: Option<i64>,
    /// Return-drain completion; `None` while unknown (a started phase whose
    /// drain never finished keeps an unknown end).
    pub requests_end_ns: Option<i64>,
    /// The run's terminal cancellation latch marked this phase's final
    /// snapshot, including snapshots of phases that completed before the
    /// latch was observed.
    pub was_cancelled: bool,
}

/// One worker group member's terminal lifecycle carrier: its run-origin UTC
/// instant plus every configured phase's terminal fact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalPhaseLifecycleFacts {
    /// UTC instant of this member's run origin; `None` on a virtual clock,
    /// whose members already share one simulated timeline.
    pub origin_utc_ns: Option<i64>,
    /// One fact per configured phase, in strictly ascending configured order
    /// covering exactly `0..configured_len`.
    pub phases: Vec<TerminalPhaseLifecycleFact>,
    /// Whether this member paused request admission at its report-tail budget.
    /// This is run-scoped disclosure carried with the terminal partition, not a
    /// property of any one phase. Older same-version builders default to false.
    #[serde(default)]
    pub request_report_tail_throttled: bool,
}

/// A terminal lifecycle carrier failed validation or merge.
///
/// This is also the shared terminal-phase-facts error type: the phase-error
/// merge ([`crate::model::metrics::phase_errors`]) reuses it (its members shift by the same
/// origin deltas the lifecycle merge validates), rather than aliasing or
/// duplicating the contract.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PhaseLifecycleError {
    /// One member's carrier failed validation.
    #[error("worker group {member}: {source}")]
    Member {
        /// The member whose carrier failed.
        member: u32,
        /// The validation failure.
        source: Box<PhaseLifecycleError>,
    },
    /// The merge was given no accepted member.
    #[error("no accepted worker group contributed terminal phase lifecycle facts")]
    NoMembers,
    /// The carrier does not cover exactly the configured phase set.
    #[error(
        "carrier holds {found} phase facts but the admitted run configured {configured} phases"
    )]
    PhaseCountMismatch {
        /// Facts the carrier holds.
        found: usize,
        /// Phases the admitted run configured.
        configured: usize,
    },
    /// Carrier facts are not in strictly ascending configured order.
    #[error(
        "phase facts not in strictly ascending configured order at position {position}: index {found} follows {previous}"
    )]
    IndicesNotAscending {
        /// Position in the carrier's fact list.
        position: usize,
        /// The preceding fact's index.
        previous: u32,
        /// The offending fact's index.
        found: u32,
    },
    /// A fact names a configured index the run does not have.
    #[error(
        "phase fact names foreign configured index {index} (run configured {configured} phases)"
    )]
    ForeignPhaseIndex {
        /// The foreign index.
        index: u32,
        /// Phases the admitted run configured.
        configured: usize,
    },
    /// A fact's identifier disagrees with the configured identity.
    #[error("phase {index} identity mismatch: configured {expected:?}, carrier claims {found:?}")]
    IdentityMismatch {
        /// The configured index.
        index: u32,
        /// The configured phase name.
        expected: String,
        /// The name the carrier claims.
        found: String,
    },
    /// A fact's role disagrees with the configured identity.
    #[error("phase {index} role mismatch: configured {expected:?}, carrier claims {found:?}")]
    RoleMismatch {
        /// The configured index.
        index: u32,
        /// The configured role.
        expected: Phase,
        /// The role the carrier claims.
        found: Phase,
    },
    /// A fact's bounds violate lifecycle causality.
    #[error("phase {phase_index} has impossible lifecycle bounds: {relation}")]
    ImpossibleBounds {
        /// The configured index.
        phase_index: u32,
        /// Which causality relation failed.
        relation: &'static str,
    },
    /// Dated and undated members were mixed; unrelated clock bases cannot be
    /// merged, and silently dropping the undated members would misalign their
    /// rows against their lifecycle bounds.
    #[error("member origins mix dated and undated timelines; refusing to merge unrelated clocks")]
    MixedOriginDating,
    /// A member origin precedes the shared reference (impossible for a true
    /// minimum; indicates corrupted facts).
    #[error("worker group {member} origin precedes the shared reference (delta overflow)")]
    OriginDeltaOverflow {
        /// The member whose origin underflowed.
        member: u32,
    },
    /// A shifted lifecycle bound overflowed the timeline.
    #[error(
        "worker group {member} phase {phase_index} lifecycle bound overflows the shared timeline"
    )]
    ShiftOverflow {
        /// The member whose bound overflowed.
        member: u32,
        /// The phase whose bound overflowed.
        phase_index: u32,
    },
    /// A merged terminal error group's count overflowed.
    #[error("phase {phase_index} terminal error group count exceeds this platform")]
    ErrorCountOverflow {
        /// The phase whose error group overflowed.
        phase_index: u32,
    },
}

/// Validate one member's carrier against the admitted configured identities.
///
/// Strictly ascending in-range indices covering exactly the configured set,
/// matching configured name and role, and causally ordered bounds whose
/// presence is a prefix (a later bound requires every earlier one).
pub fn validate_terminal_phase_lifecycle(
    facts: &TerminalPhaseLifecycleFacts,
    configured: &[ConfiguredPhaseIdentity],
) -> Result<(), PhaseLifecycleError> {
    if facts.phases.len() != configured.len() {
        return Err(PhaseLifecycleError::PhaseCountMismatch {
            found: facts.phases.len(),
            configured: configured.len(),
        });
    }
    let mut previous: Option<u32> = None;
    for (position, fact) in facts.phases.iter().enumerate() {
        if let Some(previous) = previous
            && fact.phase_index <= previous
        {
            return Err(PhaseLifecycleError::IndicesNotAscending {
                position,
                previous,
                found: fact.phase_index,
            });
        }
        previous = Some(fact.phase_index);
        let index = usize::try_from(fact.phase_index)
            .ok()
            .filter(|index| *index < configured.len())
            .ok_or(PhaseLifecycleError::ForeignPhaseIndex {
                index: fact.phase_index,
                configured: configured.len(),
            })?;
        let identity = &configured[index];
        if fact.phase_id != identity.name {
            return Err(PhaseLifecycleError::IdentityMismatch {
                index: fact.phase_index,
                expected: identity.name.clone(),
                found: fact.phase_id.clone(),
            });
        }
        if fact.phase_kind != identity.kind {
            return Err(PhaseLifecycleError::RoleMismatch {
                index: fact.phase_index,
                expected: identity.kind,
                found: fact.phase_kind,
            });
        }
        let impossible = |relation| PhaseLifecycleError::ImpossibleBounds {
            phase_index: fact.phase_index,
            relation,
        };
        if fact.sent_end_ns.is_some() && fact.start_ns.is_none() {
            return Err(impossible("issuance closed without a phase start"));
        }
        if fact.requests_end_ns.is_some() && fact.sent_end_ns.is_none() {
            return Err(impossible("return drain completed before issuance closed"));
        }
        if let (Some(start), Some(sent_end)) = (fact.start_ns, fact.sent_end_ns)
            && start > sent_end
        {
            return Err(impossible("phase start after issuance closed"));
        }
        if let (Some(sent_end), Some(requests_end)) = (fact.sent_end_ns, fact.requests_end_ns)
            && sent_end > requests_end
        {
            return Err(impossible("issuance closed after return drain completed"));
        }
    }
    Ok(())
}

/// One configured phase's merged terminal lifecycle across every accepted
/// member, with bounds on the shared reference timeline (the earliest dated
/// member origin's run-relative base — the same coordinates the merged
/// record rows use).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergedPhaseLifecycleFact {
    /// Zero-based position in the configured phase program.
    pub phase_index: u32,
    /// Configured phase identifier.
    pub phase_id: String,
    /// Warmup or profiling role.
    pub phase_kind: Phase,
    /// Earliest actual start across the members that started the phase;
    /// `None` when no accepted member started it.
    pub start_ns: Option<i64>,
    /// Latest known return-drain completion across the members that started
    /// the phase; `None` when any started member's drain end is unknown —
    /// never a completed maximum over only the known ends.
    pub requests_end_ns: Option<i64>,
    /// Any member's final snapshot carried the run's cancellation latch.
    pub was_cancelled: bool,
}

/// The accepted members' terminal lifecycle merged onto one shared timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergedPhaseLifecycle {
    /// The shared reference: the earliest dated member origin. `None` when
    /// every member is undated (one shared simulated timeline).
    pub reference_origin_utc_ns: Option<i64>,
    /// One merged fact per configured phase, in configured order.
    pub phases: Vec<MergedPhaseLifecycleFact>,
}

impl MergedPhaseLifecycle {
    /// The run's profiling lifecycle window on the shared timeline: the
    /// earliest actual profiling-phase start through the latest known
    /// profiling drain end. The end is `None` (unknown, never fabricated)
    /// when any started profiling phase's aggregate end is unknown; callers
    /// fall back to the record extent for an open bound exactly like the
    /// single-process export context does.
    pub fn profiling_window(&self) -> (Option<i64>, Option<i64>) {
        let mut start: Option<i64> = None;
        let mut end: Option<i64> = None;
        let mut end_unknown = false;
        for phase in self
            .phases
            .iter()
            .filter(|phase| phase.phase_kind == Phase::Profiling)
        {
            let Some(phase_start) = phase.start_ns else {
                continue;
            };
            start = Some(start.map_or(phase_start, |current| current.min(phase_start)));
            match (phase.requests_end_ns, end_unknown) {
                (Some(phase_end), false) => {
                    end = Some(end.map_or(phase_end, |current| current.max(phase_end)));
                }
                (None, _) => {
                    end_unknown = true;
                    end = None;
                }
                (Some(_), true) => {}
            }
        }
        (start, end)
    }
}

/// Validate and merge every accepted member's carrier onto one shared
/// timeline.
///
/// The reference is the earliest dated member origin; each member's bounds
/// shift by its own origin delta, the same shift the partition record/store
/// merge applies to that member's rows. Mixing dated and undated members is
/// rejected: the undated member's rows would merge unshifted beside dated,
/// shifted rows, and its lifecycle bounds would describe a different clock.
/// When every member is undated they already share one simulated timeline
/// and merge unshifted.
pub fn merge_terminal_phase_lifecycles(
    members: &[(u32, &TerminalPhaseLifecycleFacts)],
    configured: &[ConfiguredPhaseIdentity],
) -> Result<MergedPhaseLifecycle, PhaseLifecycleError> {
    if members.is_empty() {
        return Err(PhaseLifecycleError::NoMembers);
    }
    let mut reference: Option<i64> = None;
    let mut any_undated = false;
    for (member, facts) in members {
        validate_terminal_phase_lifecycle(facts, configured).map_err(|source| {
            PhaseLifecycleError::Member {
                member: *member,
                source: Box::new(source),
            }
        })?;
        match facts.origin_utc_ns {
            Some(origin) => {
                reference = Some(reference.map_or(origin, |current: i64| current.min(origin)));
            }
            None => any_undated = true,
        }
    }
    if any_undated && reference.is_some() {
        return Err(PhaseLifecycleError::MixedOriginDating);
    }
    let mut phases = Vec::with_capacity(configured.len());
    // Each member's checked origin delta is computed once, up front: every
    // phase of a member shifts by the same delta, and a corrupt member fails
    // before any bound moves.
    let member_deltas = members
        .iter()
        .map(|(member, facts)| match (facts.origin_utc_ns, reference) {
            (Some(origin), Some(reference)) => origin
                .checked_sub(reference)
                .ok_or(PhaseLifecycleError::OriginDeltaOverflow { member: *member }),
            _ => Ok(0),
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (index, identity) in configured.iter().enumerate() {
        let mut start_ns: Option<i64> = None;
        let mut requests_end_ns: Option<i64> = None;
        let mut end_unknown = false;
        let mut was_cancelled = false;
        for ((member, facts), delta) in members.iter().zip(&member_deltas) {
            let delta = *delta;
            // Validation guarantees exactly one fact per configured index in
            // ascending order, so position == configured index here.
            let fact = &facts.phases[index];
            let shift = |bound: Option<i64>| match bound {
                Some(ns) => {
                    ns.checked_add(delta)
                        .map(Some)
                        .ok_or(PhaseLifecycleError::ShiftOverflow {
                            member: *member,
                            phase_index: fact.phase_index,
                        })
                }
                None => Ok(None),
            };
            if let Some(start) = shift(fact.start_ns)? {
                start_ns = Some(start_ns.map_or(start, |current| current.min(start)));
            }
            if fact.start_ns.is_some() {
                match (shift(fact.requests_end_ns)?, end_unknown) {
                    (Some(end), false) => {
                        requests_end_ns =
                            Some(requests_end_ns.map_or(end, |current| current.max(end)));
                    }
                    (None, _) => {
                        end_unknown = true;
                        requests_end_ns = None;
                    }
                    (Some(_), true) => {}
                }
            }
            was_cancelled |= fact.was_cancelled;
        }
        phases.push(MergedPhaseLifecycleFact {
            phase_index: u32::try_from(index).map_err(|_| {
                PhaseLifecycleError::ForeignPhaseIndex {
                    index: u32::MAX,
                    configured: configured.len(),
                }
            })?,
            phase_id: identity.name.clone(),
            phase_kind: identity.kind,
            start_ns,
            requests_end_ns,
            was_cancelled,
        });
    }
    Ok(MergedPhaseLifecycle {
        reference_origin_utc_ns: reference,
        phases,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn configured() -> Vec<ConfiguredPhaseIdentity> {
        vec![
            ConfiguredPhaseIdentity {
                name: "warmup".to_owned(),
                kind: Phase::Warmup,
            },
            ConfiguredPhaseIdentity {
                name: "storm".to_owned(),
                kind: Phase::Profiling,
            },
            ConfiguredPhaseIdentity {
                name: "calm".to_owned(),
                kind: Phase::Profiling,
            },
        ]
    }

    fn fact(
        phase_index: u32,
        phase_id: &str,
        phase_kind: Phase,
        bounds: (Option<i64>, Option<i64>, Option<i64>),
        was_cancelled: bool,
    ) -> TerminalPhaseLifecycleFact {
        TerminalPhaseLifecycleFact {
            phase_index,
            phase_id: phase_id.to_owned(),
            phase_kind,
            start_ns: bounds.0,
            sent_end_ns: bounds.1,
            requests_end_ns: bounds.2,
            was_cancelled,
        }
    }

    fn valid_facts(origin_utc_ns: Option<i64>) -> TerminalPhaseLifecycleFacts {
        TerminalPhaseLifecycleFacts {
            origin_utc_ns,
            request_report_tail_throttled: false,
            phases: vec![
                fact(
                    0,
                    "warmup",
                    Phase::Warmup,
                    (Some(0), Some(100), Some(200)),
                    false,
                ),
                fact(
                    1,
                    "storm",
                    Phase::Profiling,
                    (Some(200), Some(500), Some(900)),
                    false,
                ),
                fact(
                    2,
                    "calm",
                    Phase::Profiling,
                    (Some(900), Some(1200), Some(1500)),
                    false,
                ),
            ],
        }
    }

    #[test]
    fn valid_carrier_passes_validation() {
        validate_terminal_phase_lifecycle(&valid_facts(Some(1_000_000)), &configured()).unwrap();
    }

    #[test]
    fn carrier_round_trips_through_messagepack() {
        let facts = valid_facts(Some(1_000_000));
        let bytes = rmp_serde::to_vec(&facts).unwrap();
        let decoded: TerminalPhaseLifecycleFacts = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(decoded, facts);
    }

    #[test]
    fn validation_rejects_a_missing_phase() {
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases.pop();
        assert_eq!(
            validate_terminal_phase_lifecycle(&facts, &configured()),
            Err(PhaseLifecycleError::PhaseCountMismatch {
                found: 2,
                configured: 3,
            })
        );
    }

    #[test]
    fn validation_rejects_out_of_order_and_duplicate_indices() {
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases.swap(1, 2);
        assert!(matches!(
            validate_terminal_phase_lifecycle(&facts, &configured()),
            Err(PhaseLifecycleError::IndicesNotAscending { .. })
        ));
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases[2].phase_index = 1;
        assert!(matches!(
            validate_terminal_phase_lifecycle(&facts, &configured()),
            Err(PhaseLifecycleError::IndicesNotAscending { .. })
        ));
    }

    #[test]
    fn validation_rejects_a_foreign_index() {
        let configured = configured();
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases[2].phase_index = 7;
        // Indices 0,1,7 stay ascending, so the deterministic refusal is the
        // foreign configured index, pinned exactly.
        assert_eq!(
            validate_terminal_phase_lifecycle(&facts, &configured),
            Err(PhaseLifecycleError::ForeignPhaseIndex {
                index: 7,
                configured: 3,
            })
        );
    }

    #[test]
    fn validation_rejects_identity_and_role_mismatches() {
        let configured = configured();
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases[1].phase_id = "hurricane".to_owned();
        assert_eq!(
            validate_terminal_phase_lifecycle(&facts, &configured),
            Err(PhaseLifecycleError::IdentityMismatch {
                index: 1,
                expected: "storm".to_owned(),
                found: "hurricane".to_owned(),
            })
        );
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases[1].phase_kind = Phase::Warmup;
        assert_eq!(
            validate_terminal_phase_lifecycle(&facts, &configured),
            Err(PhaseLifecycleError::RoleMismatch {
                index: 1,
                expected: Phase::Profiling,
                found: Phase::Warmup,
            })
        );
    }

    #[test]
    fn validation_rejects_impossible_bounds() {
        let configured = configured();
        // Issuance closed without a start.
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases[1].start_ns = None;
        assert!(matches!(
            validate_terminal_phase_lifecycle(&facts, &configured),
            Err(PhaseLifecycleError::ImpossibleBounds { .. })
        ));
        // Drain completed before issuance closed.
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases[1].sent_end_ns = None;
        assert!(matches!(
            validate_terminal_phase_lifecycle(&facts, &configured),
            Err(PhaseLifecycleError::ImpossibleBounds { .. })
        ));
        // Start after issuance closed.
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases[1].start_ns = Some(600);
        assert!(matches!(
            validate_terminal_phase_lifecycle(&facts, &configured),
            Err(PhaseLifecycleError::ImpossibleBounds { .. })
        ));
        // Issuance closed after drain completed.
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases[1].sent_end_ns = Some(1600);
        assert!(matches!(
            validate_terminal_phase_lifecycle(&facts, &configured),
            Err(PhaseLifecycleError::ImpossibleBounds { .. })
        ));
    }

    #[test]
    fn merge_shifts_distinct_origins_onto_the_earliest() {
        let configured = configured();
        let member_a = valid_facts(Some(1_000_000));
        let mut member_b = valid_facts(Some(1_000_300));
        member_b.phases[1].requests_end_ns = Some(1000);
        let merged =
            merge_terminal_phase_lifecycles(&[(0, &member_a), (1, &member_b)], &configured)
                .unwrap();
        assert_eq!(merged.reference_origin_utc_ns, Some(1_000_000));
        // Member B starts 300ns later on the shared timeline.
        assert_eq!(merged.phases[1].start_ns, Some(200));
        // ...and its drain end at 1000 local lands at 1300 shared, later than
        // member A's 900.
        assert_eq!(merged.phases[1].requests_end_ns, Some(1300));
        // Phase 2's window: max(1500, 1500+300) = 1800 — the member shift
        // applies to every phase, so the profiling end is 1800, not 1500.
        assert_eq!(merged.profiling_window(), (Some(200), Some(1800)));
    }

    #[test]
    fn merge_keeps_an_unknown_end_open() {
        let configured = configured();
        let member_a = valid_facts(Some(1_000_000));
        let mut member_b = valid_facts(Some(1_000_300));
        // Member B started phase 1 but never drained it: the aggregate end is
        // unknown, not member A's completed 900.
        member_b.phases[1].requests_end_ns = None;
        member_b.phases[1].sent_end_ns = Some(700);
        let merged =
            merge_terminal_phase_lifecycles(&[(0, &member_a), (1, &member_b)], &configured)
                .unwrap();
        assert_eq!(merged.phases[1].start_ns, Some(200));
        assert_eq!(merged.phases[1].requests_end_ns, None);
        // One started profiling phase with an unknown end leaves the run's
        // profiling window end open.
        assert_eq!(merged.profiling_window(), (Some(200), None));
    }

    #[test]
    fn merge_leaves_an_unstarted_phase_without_bounds() {
        let configured = configured();
        let member_a = valid_facts(Some(1_000_000));
        let mut member_b = valid_facts(Some(1_000_300));
        // Phase 2 never started anywhere on member B; member A's bounds stand.
        member_b.phases[2] = fact(2, "calm", Phase::Profiling, (None, None, None), true);
        let merged =
            merge_terminal_phase_lifecycles(&[(0, &member_a), (1, &member_b)], &configured)
                .unwrap();
        assert_eq!(merged.phases[2].start_ns, Some(900));
        assert_eq!(merged.phases[2].requests_end_ns, Some(1500));
        assert!(merged.phases[2].was_cancelled);
        // A phase no member started contributes nothing at all.
        let nobody_started = valid_facts(Some(1_000_000));
        let mut other = valid_facts(Some(1_000_000));
        other.phases[2] = fact(2, "calm", Phase::Profiling, (None, None, None), false);
        let mut first = nobody_started;
        first.phases[2] = fact(2, "calm", Phase::Profiling, (None, None, None), false);
        let merged =
            merge_terminal_phase_lifecycles(&[(0, &first), (1, &other)], &configured).unwrap();
        assert_eq!(merged.phases[2].start_ns, None);
        assert_eq!(merged.phases[2].requests_end_ns, None);
        assert_eq!(merged.profiling_window(), (Some(200), Some(900)));
    }

    #[test]
    fn merge_rejects_mixed_origin_dating() {
        let configured = configured();
        let dated = valid_facts(Some(1_000_000));
        let undated = valid_facts(None);
        assert_eq!(
            merge_terminal_phase_lifecycles(&[(0, &dated), (1, &undated)], &configured),
            Err(PhaseLifecycleError::MixedOriginDating)
        );
    }

    #[test]
    fn merge_accepts_an_all_undated_set_unshifted() {
        let configured = configured();
        let member_a = valid_facts(None);
        let member_b = valid_facts(None);
        let merged =
            merge_terminal_phase_lifecycles(&[(0, &member_a), (1, &member_b)], &configured)
                .unwrap();
        assert_eq!(merged.reference_origin_utc_ns, None);
        assert_eq!(merged.phases[1].start_ns, Some(200));
        assert_eq!(merged.phases[1].requests_end_ns, Some(900));
    }

    #[test]
    fn merge_rejects_an_empty_member_set() {
        assert_eq!(
            merge_terminal_phase_lifecycles(&[], &configured()),
            Err(PhaseLifecycleError::NoMembers)
        );
    }

    #[test]
    fn merge_names_the_member_whose_carrier_fails() {
        let configured = configured();
        let member_a = valid_facts(Some(1_000_000));
        let mut member_b = valid_facts(Some(1_000_300));
        member_b.phases.pop();
        assert!(matches!(
            merge_terminal_phase_lifecycles(&[(0, &member_a), (1, &member_b)], &configured),
            Err(PhaseLifecycleError::Member { member: 1, .. })
        ));
    }

    /// A run cancelled before its profiling phase started ships full
    /// configured coverage with explicit unknown bounds: the merged profiling
    /// window has neither a measured start nor an end, and nothing falls
    /// back to a fabricated zero-width or record-extent window here.
    #[test]
    fn cancelled_before_profiling_keeps_the_profiling_window_unknown() {
        let configured = configured();
        let mut facts = valid_facts(Some(1_000_000));
        facts.phases[1] = fact(1, "storm", Phase::Profiling, (None, None, None), false);
        facts.phases[2] = fact(2, "calm", Phase::Profiling, (None, None, None), false);
        validate_terminal_phase_lifecycle(&facts, &configured).unwrap();
        let merged = merge_terminal_phase_lifecycles(&[(0, &facts)], &configured).unwrap();
        assert_eq!(merged.phases[1].start_ns, None);
        assert_eq!(merged.phases[1].requests_end_ns, None);
        assert!(!merged.phases[1].was_cancelled);
        assert_eq!(merged.profiling_window(), (None, None));
    }

    /// A whole-run cancellation marks even completed phases' snapshots, and
    /// the latch ORs across members.
    #[test]
    fn cancellation_latch_marks_completed_phases_and_merges_across_members() {
        let configured = configured();
        let mut member_a = valid_facts(Some(1_000_000));
        for phase in &mut member_a.phases {
            phase.was_cancelled = true;
        }
        let member_b = valid_facts(Some(1_000_300));
        let merged =
            merge_terminal_phase_lifecycles(&[(0, &member_a), (1, &member_b)], &configured)
                .unwrap();
        assert!(merged.phases.iter().all(|phase| phase.was_cancelled));
        // Cancellation does not invalidate measured bounds; member B's +300
        // origin shift puts phase 2's aligned end at 1800.
        assert_eq!(merged.profiling_window(), (Some(200), Some(1800)));
    }
}
