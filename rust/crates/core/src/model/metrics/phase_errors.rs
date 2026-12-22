// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal per-phase error groups carried by distributed worker group
//! partitions.
//!
//! A member's terminal partition ships its terminal errors pre-grouped by
//! configured phase and `(code, type, message)` identity, each group keeping
//! its first-seen representative's redacted causal projection plus the
//! retention-invariant completion-ordering keys (`end_ns`,
//! `global_dispatch_index` — absent ordinals first — then `uuid`). The fold
//! paths retain exactly the errored/cancelled records this grouping filters
//! to, so a folded store partition and a retained records partition produce
//! identical groups over the same begun-turn population, and warmup-phase
//! errors ride beside profiling ones (the folded store's own global error
//! summary covers profiling only).
//!
//! The controller merge ([`merge_terminal_phase_error_groups`]) sums counts
//! per group and re-establishes first-seen across members on the shared
//! reference timeline: each representative's `end_ns` shifts by its member's
//! origin delta — the same shift the record/store merge applies to that
//! member's rows and the lifecycle merge applies to its phase bounds — before
//! the completion-order comparison. Arrival order never participates.

use std::collections::BTreeMap;

use indexmap::{IndexMap, map::Entry};
use serde::{Deserialize, Serialize};

use crate::model::report::report_output::ReportError;

use crate::model::metrics::phase_lifecycle::{ConfiguredPhaseIdentity, PhaseLifecycleError};

/// One phase-attributed terminal error group as one worker group member
/// observed it.
///
/// The causal fields are the representative's REDACTED projection, produced
/// by the same classification the local report path uses; raw records never
/// cross this boundary. The count is this member's total for the group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalPhaseErrorGroup {
    /// Zero-based position in the configured phase program.
    pub phase_index: u32,
    /// HTTP or application error code.
    pub code: Option<u16>,
    /// Stable error type.
    pub error_type: String,
    /// Representative message.
    pub message: String,
    /// First-seen representative's wrapped root-cause text, when the
    /// transport kept one.
    pub cause: Option<String>,
    /// First-seen representative's error-type chain down to the root cause.
    pub cause_chain: Option<Vec<String>>,
    /// This member's terminal error count for the group.
    pub count: u64,
    /// The representative's completion instant on the member's run-origin
    /// timeline.
    pub representative_end_ns: i64,
    /// The representative's run-wide dispatch ordinal; `None` sorts before
    /// `Some` at equal completion instants, matching the retention-invariant
    /// completion order.
    pub representative_global_dispatch_index: Option<u64>,
    /// The representative's unique id; the final tiebreak that makes the
    /// ordering total.
    pub representative_uuid: uuid::Uuid,
}

/// Merge every accepted member's per-phase error groups onto the shared
/// reference timeline.
///
/// `members` carries each accepted member's resolved run-origin UTC instant
/// (the same origin its lifecycle carrier and rows align by) beside its
/// groups; `reference` is the lifecycle merge's shared reference. A dated
/// member beside an undated reference (or the reverse) is rejected here
/// exactly as in the lifecycle merge. Every group's phase index must name a
/// configured phase. The result keys groups by phase in configured order,
/// each phase's groups ordered by their aligned first-seen representative;
/// counts sum across members and the aligned first-seen representative's
/// redacted cause wins each group.
pub fn merge_terminal_phase_error_groups(
    members: &[(u32, Option<i64>, &[TerminalPhaseErrorGroup])],
    reference: Option<i64>,
    configured: &[ConfiguredPhaseIdentity],
) -> Result<BTreeMap<u32, Vec<ReportError>>, PhaseLifecycleError> {
    /// A terminal error group's identity: `(code, type, message)`.
    type ErrorGroupKey<'a> = (Option<u16>, &'a str, &'a str);
    /// One phase's grouped error accumulators in first-seen insertion order.
    type PhaseGroupAccumulators<'a> = IndexMap<ErrorGroupKey<'a>, GroupAccumulator>;

    struct GroupAccumulator {
        count: u64,
        cause: Option<String>,
        cause_chain: Option<Vec<String>>,
        representative_end_ns: i64,
        representative_global_dispatch_index: Option<u64>,
        representative_uuid: uuid::Uuid,
    }

    let mut by_phase: BTreeMap<u32, PhaseGroupAccumulators<'_>> = BTreeMap::new();
    for (member, origin_utc_ns, groups) in members {
        let delta = match (origin_utc_ns, reference) {
            (Some(origin), Some(reference)) => origin
                .checked_sub(reference)
                .ok_or(PhaseLifecycleError::OriginDeltaOverflow { member: *member })?,
            (None, None) => 0,
            // A dated member beside an undated reference (or the reverse)
            // mixes unrelated clock bases; the lifecycle merge rejects the
            // same set before this merge ever runs, and this merge fails
            // closed rather than trusting its caller.
            _ => return Err(PhaseLifecycleError::MixedOriginDating),
        };
        for group in *groups {
            if usize::try_from(group.phase_index)
                .ok()
                .filter(|index| *index < configured.len())
                .is_none()
            {
                return Err(PhaseLifecycleError::ForeignPhaseIndex {
                    index: group.phase_index,
                    configured: configured.len(),
                });
            }
            let aligned_end = group.representative_end_ns.checked_add(delta).ok_or(
                PhaseLifecycleError::ShiftOverflow {
                    member: *member,
                    phase_index: group.phase_index,
                },
            )?;
            let phase_groups = by_phase.entry(group.phase_index).or_default();
            let key = (
                group.code,
                group.error_type.as_str(),
                group.message.as_str(),
            );
            let representative_order = (
                aligned_end,
                group.representative_global_dispatch_index,
                group.representative_uuid,
            );
            match phase_groups.entry(key) {
                Entry::Occupied(mut entry) => {
                    let existing = entry.get_mut();
                    existing.count = existing.count.checked_add(group.count).ok_or(
                        PhaseLifecycleError::ErrorCountOverflow {
                            phase_index: group.phase_index,
                        },
                    )?;
                    let existing_order = (
                        existing.representative_end_ns,
                        existing.representative_global_dispatch_index,
                        existing.representative_uuid,
                    );
                    if representative_order < existing_order {
                        existing.representative_end_ns = aligned_end;
                        existing.representative_global_dispatch_index =
                            group.representative_global_dispatch_index;
                        existing.representative_uuid = group.representative_uuid;
                        existing.cause = group.cause.clone();
                        existing.cause_chain = group.cause_chain.clone();
                    }
                }
                Entry::Vacant(entry) => {
                    entry.insert(GroupAccumulator {
                        count: group.count,
                        cause: group.cause.clone(),
                        cause_chain: group.cause_chain.clone(),
                        representative_end_ns: aligned_end,
                        representative_global_dispatch_index: group
                            .representative_global_dispatch_index,
                        representative_uuid: group.representative_uuid,
                    });
                }
            }
        }
    }
    by_phase
        .into_iter()
        .map(|(phase_index, mut groups)| {
            // First-seen order across the aligned members, never arrival order.
            groups.sort_by_key(|_, group| {
                (
                    group.representative_end_ns,
                    group.representative_global_dispatch_index,
                    group.representative_uuid,
                )
            });
            let errors = groups
                .into_iter()
                .map(|((code, error_type, message), group)| {
                    Ok(ReportError {
                        projection_parts: Vec::new(),
                        code,
                        error_type: error_type.to_owned(),
                        message: message.to_owned(),
                        cause: group.cause,
                        cause_chain: group.cause_chain,
                        count: usize::try_from(group.count)
                            .map_err(|_| PhaseLifecycleError::ErrorCountOverflow { phase_index })?,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok((phase_index, errors))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn configured() -> Vec<ConfiguredPhaseIdentity> {
        vec![
            ConfiguredPhaseIdentity {
                name: "warmup".to_owned(),
                kind: crate::model::metrics::window::Phase::Warmup,
            },
            ConfiguredPhaseIdentity {
                name: "profiling".to_owned(),
                kind: crate::model::metrics::window::Phase::Profiling,
            },
        ]
    }

    fn group(
        phase_index: u32,
        message: &str,
        count: u64,
        end_ns: i64,
        ordinal: Option<u64>,
        uuid: u128,
    ) -> TerminalPhaseErrorGroup {
        TerminalPhaseErrorGroup {
            phase_index,
            code: Some(500),
            error_type: "NativeRequestError".to_owned(),
            message: message.to_owned(),
            cause: Some(format!("cause-{message}")),
            cause_chain: None,
            count,
            representative_end_ns: end_ns,
            representative_global_dispatch_index: ordinal,
            representative_uuid: uuid::Uuid::from_u128(uuid),
        }
    }

    #[test]
    fn error_groups_round_trip_through_messagepack() {
        let groups = vec![group(1, "boom", 2, 900, Some(3), 42)];
        let bytes = rmp_serde::to_vec(&groups).unwrap();
        let decoded: Vec<TerminalPhaseErrorGroup> = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(decoded, groups);
    }

    #[test]
    fn merge_sums_counts_and_keeps_the_aligned_first_seen_cause() {
        // Distinct causal metadata, and the origins REVERSE the raw order:
        // member 0 (reference) ends raw at 400; member 1 (+300ns) ends raw at
        // 200 — earlier raw, but 500 aligned, so the aligned timeline picks
        // member 0 where raw order would pick member 1.
        let mut member_a = vec![group(1, "boom", 2, 400, Some(1), 1)];
        member_a[0].cause = Some("early-aligned".to_owned());
        member_a[0].cause_chain = Some(vec!["chain-a".to_owned()]);
        let mut member_b = vec![group(1, "boom", 3, 200, Some(2), 2)];
        member_b[0].cause = Some("early-raw".to_owned());
        member_b[0].cause_chain = Some(vec!["chain-b".to_owned()]);
        // Both member orders must produce the same winner.
        for members in [
            vec![
                (0, Some(1_000_000), member_a.as_slice()),
                (1, Some(1_000_300), member_b.as_slice()),
            ],
            vec![
                (1, Some(1_000_300), member_b.as_slice()),
                (0, Some(1_000_000), member_a.as_slice()),
            ],
        ] {
            let merged =
                merge_terminal_phase_error_groups(&members, Some(1_000_000), &configured())
                    .unwrap();
            let errors = &merged[&1];
            assert_eq!(errors.len(), 1);
            assert_eq!(errors[0].count, 5);
            assert_eq!(
                errors[0].cause.as_deref(),
                Some("early-aligned"),
                "the aligned first-seen representative keeps its cause"
            );
            assert_eq!(
                errors[0].cause_chain,
                Some(vec!["chain-a".to_owned()]),
                "the winner's own cause chain, not the raw-order loser's"
            );
        }
    }

    #[test]
    fn merge_orders_absent_ordinals_first_at_equal_completion() {
        // Distinct causes: the winner's causal projection must survive, so
        // the representative selection is actually asserted.
        let mut absent = group(1, "boom", 1, 500, None, 10);
        absent.cause = Some("absent-ordinal-cause".to_owned());
        let mut present = group(1, "boom", 1, 500, Some(3), 3);
        present.cause = Some("ordered-cause".to_owned());
        let merged = merge_terminal_phase_error_groups(
            &[
                (0, Some(1_000_000), std::slice::from_ref(&present)),
                (1, Some(1_000_000), std::slice::from_ref(&absent)),
            ],
            Some(1_000_000),
            &configured(),
        )
        .unwrap();
        assert_eq!(merged[&1][0].count, 2);
        assert_eq!(
            merged[&1][0].cause.as_deref(),
            Some("absent-ordinal-cause"),
            "an absent ordinal sorts before a present one at equal completion"
        );
        // A later aligned completion loses regardless of ordinal presence.
        let mut late = group(1, "boom", 1, 900, None, 20);
        late.cause = Some("late-cause".to_owned());
        let merged = merge_terminal_phase_error_groups(
            &[
                (0, Some(1_000_000), std::slice::from_ref(&late)),
                (1, Some(1_000_000), std::slice::from_ref(&present)),
            ],
            Some(1_000_000),
            &configured(),
        )
        .unwrap();
        assert_eq!(
            merged[&1][0].cause.as_deref(),
            Some("ordered-cause"),
            "the earlier aligned completion wins even against an absent ordinal"
        );
    }

    #[test]
    fn merge_keeps_warmup_and_profiling_groups_apart() {
        let member = vec![
            group(0, "warmup-boom", 1, 100, Some(0), 1),
            group(1, "boom", 1, 900, Some(1), 2),
        ];
        let merged =
            merge_terminal_phase_error_groups(&[(0, None, member.as_slice())], None, &configured())
                .unwrap();
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[&0][0].message, "warmup-boom");
        assert_eq!(merged[&1][0].message, "boom");
    }

    #[test]
    fn merge_preserves_distinct_group_order_and_rejects_count_overflow() {
        let first = vec![
            group(1, "first", 2, 500, None, 1),
            group(1, "second", 1, 500, None, 1),
            group(1, "third", 1, 700, Some(1), 3),
        ];
        let second = vec![
            group(1, "first", 3, 600, Some(1), 2),
            group(1, "third", 4, 100, Some(0), 4),
        ];
        let merged = merge_terminal_phase_error_groups(
            &[(0, None, first.as_slice()), (1, None, second.as_slice())],
            None,
            &configured(),
        )
        .unwrap();
        assert_eq!(
            merged[&1]
                .iter()
                .map(|error| (error.message.as_str(), error.count))
                .collect::<Vec<_>>(),
            vec![("third", 5), ("first", 5), ("second", 1)],
            "earlier representatives win while exact ordering ties keep insertion order"
        );

        let huge = vec![group(1, "overflow", u64::MAX, 100, None, 8)];
        let increment = vec![group(1, "overflow", 1, 200, None, 9)];
        assert!(matches!(
            merge_terminal_phase_error_groups(
                &[(0, None, huge.as_slice()), (1, None, increment.as_slice())],
                None,
                &configured(),
            ),
            Err(PhaseLifecycleError::ErrorCountOverflow { phase_index: 1 })
        ));
    }

    #[test]
    fn merge_rejects_foreign_phase_indices_and_mixed_dating() {
        let groups = vec![group(7, "boom", 1, 100, None, 1)];
        assert!(matches!(
            merge_terminal_phase_error_groups(&[(0, None, groups.as_slice())], None, &configured()),
            Err(PhaseLifecycleError::ForeignPhaseIndex { index: 7, .. })
        ));
        let dated = vec![group(1, "boom", 1, 100, None, 1)];
        let undated = vec![group(1, "boom", 1, 100, None, 2)];
        assert!(matches!(
            merge_terminal_phase_error_groups(
                &[
                    (0, Some(1_000_000), dated.as_slice()),
                    (1, None, undated.as_slice())
                ],
                Some(1_000_000),
                &configured(),
            ),
            Err(PhaseLifecycleError::MixedOriginDating)
        ));
    }
}
