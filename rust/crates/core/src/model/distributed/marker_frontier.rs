// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Marker-only phase floors over the actual autonomous issuer width vector.
//!
//! Group `g` retains its existing address grid `g + G * (t + Wg * k)`.
//! Widths need not agree: different groups remain disjoint modulo `G`.

/// Original, unsliced count bounds of one configured autonomous phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkerPhaseBudget {
    /// Global request bound, before worker-group and thread residue slicing.
    pub requests: Option<u64>,
    /// Global session bound, before worker-group and thread residue slicing.
    pub sessions: Option<u64>,
}

/// Controller-resolved immutable allocation inventory for one autonomous run.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedMarkerFloors {
    /// Actual local issuer widths, indexed by admitted worker-group identity.
    pub widths: Vec<u32>,
    /// Configured phase bases plus the final exclusive allocation floor.
    pub floors: Vec<u64>,
}

impl ResolvedMarkerFloors {
    /// Validate the response against the caller's admitted program and actual width.
    pub fn validate(
        &self,
        groups: u32,
        phases: usize,
        group: u32,
        width: u32,
    ) -> Result<(), MarkerFrontierError> {
        if groups == 0
            || width == 0
            || group >= groups
            || usize::try_from(groups).ok() != Some(self.widths.len())
            || self.widths.contains(&0)
            || self.widths.get(group as usize) != Some(&width)
            || phases.checked_add(1) != Some(self.floors.len())
            || self.floors.first() != Some(&0)
            || self.floors.windows(2).any(|pair| pair[0] > pair[1])
            || self.floors.iter().any(|floor| *floor > i64::MAX as u64 + 1)
        {
            return Err(MarkerFrontierError::InvalidAgreement);
        }
        Ok(())
    }
}

/// A source address or phase floor could not be established truthfully.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MarkerFrontierError {
    /// Every planned group must declare a positive actual local issuer width.
    #[error("marker frontier requires a nonempty positive issuer width vector")]
    InvalidWidths,
    /// Received inventory does not match the admitted run and local execution width.
    #[error("marker floor agreement does not match the admitted execution")]
    InvalidAgreement,
    /// This helper models the already-admitted count-bounded autonomous shapes.
    #[error("autonomous marker phase has no request or session count bound")]
    UnboundedPhase,
    /// Address arithmetic or the existing signed marker ordinal contract overflowed.
    #[error("autonomous marker floor exceeds the marker ordinal contract")]
    OrdinalOverflow,
}

fn owned(total: u64, member: u64, members: u64) -> u64 {
    if member >= total {
        0
    } else {
        1 + (total - 1 - member) / members
    }
}

/// Compute identical program-indexed floors from global budgets and actual widths.
///
/// The result includes the initial zero and the final exclusive floor. It never
/// changes sampler positions or issuer widths. Local sealing is still required:
/// these bounds are allocation reservations, not proof that issuance has stopped.
pub fn common_marker_floors(
    phases: &[MarkerPhaseBudget],
    widths: &[u32],
) -> Result<Vec<u64>, MarkerFrontierError> {
    use MarkerFrontierError::{InvalidWidths, OrdinalOverflow, UnboundedPhase};
    if widths.is_empty() || widths.contains(&0) {
        return Err(InvalidWidths);
    }
    let groups = u64::try_from(widths.len()).map_err(|_| InvalidWidths)?;
    let mut floors = Vec::with_capacity(phases.len().checked_add(1).ok_or(OrdinalOverflow)?);
    let mut base = 0_u64;
    floors.push(base);
    for phase in phases {
        let mut extent = 0;
        for (group, width) in widths.iter().copied().enumerate() {
            let group = u64::try_from(group).map_err(|_| OrdinalOverflow)?;
            let width = u128::from(width);
            let requests = phase
                .requests
                .map(|requests| u128::from(owned(requests, group, groups)).max(width));
            // Keep the larger bound representable until taking the minimum;
            // an irrelevant huge session quota must not reject a small request cap.
            let sessions = phase
                .sessions
                .map(|sessions| {
                    u128::from(owned(sessions, group, groups))
                        .checked_add(width)
                        .ok_or(OrdinalOverflow)
                })
                .transpose()?;
            let local = match (requests, sessions) {
                (Some(requests), Some(sessions)) => requests.min(sessions),
                (Some(bound), None) | (None, Some(bound)) => bound,
                (None, None) => return Err(UnboundedPhase),
            };
            // Positive widths make even a zero-quota source's initial lookahead
            // representable. Map the last local position, not a width sum.
            let end = local
                .checked_sub(1)
                .and_then(|last| last.checked_mul(u128::from(groups)))
                .and_then(|last| last.checked_add(u128::from(group)))
                .and_then(|last| last.checked_add(1))
                .ok_or(OrdinalOverflow)?;
            let end = u64::try_from(end).map_err(|_| OrdinalOverflow)?;
            extent = extent.max(end);
        }
        base = base
            .checked_add(extent)
            .filter(|base| *base <= i64::MAX as u64 + 1)
            .ok_or(OrdinalOverflow)?;
        floors.push(base);
    }
    Ok(floors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agreement_requires_exact_program_and_actual_local_width() {
        let valid = ResolvedMarkerFloors {
            widths: vec![3, 1],
            floors: vec![0, 7, 14],
        };
        valid.validate(2, 2, 0, 3).unwrap();
        valid.validate(2, 2, 1, 1).unwrap();
        for (groups, phases, group, width) in [
            (0, 2, 0, 3),
            (1, 2, 0, 3),
            (2, 1, 0, 3),
            (2, 2, 2, 3),
            (2, 2, 0, 1),
            (2, 2, 0, 0),
        ] {
            assert_eq!(
                valid.validate(groups, phases, group, width),
                Err(MarkerFrontierError::InvalidAgreement)
            );
        }
        for floors in [vec![], vec![1, 7, 14], vec![0, 7, 6], vec![0, 7, u64::MAX]] {
            assert!(
                ResolvedMarkerFloors {
                    widths: valid.widths.clone(),
                    floors
                }
                .validate(2, 2, 0, 3)
                .is_err()
            );
        }
        assert!(
            ResolvedMarkerFloors {
                widths: vec![3, 0],
                floors: valid.floors
            }
            .validate(2, 2, 0, 3)
            .is_err()
        );
    }

    #[test]
    fn request_goldens_and_session_lookahead_keep_separate_marker_floors() {
        let phases = [
            MarkerPhaseBudget {
                requests: Some(10),
                sessions: None,
            },
            MarkerPhaseBudget {
                requests: None,
                sessions: Some(2),
            },
            MarkerPhaseBudget {
                requests: Some(1),
                sessions: None,
            },
        ];
        assert_eq!(
            common_marker_floors(&phases, &[1, 1]).unwrap(),
            [0, 10, 14, 16]
        );
        assert_eq!(common_marker_floors(&phases[..1], &[1]).unwrap(), [0, 10]);
    }

    #[test]
    fn unequal_widths_preserve_existing_residues_instead_of_summing_threads() {
        let phases = [MarkerPhaseBudget {
            requests: None,
            sessions: Some(2),
        }];
        assert_eq!(common_marker_floors(&phases, &[3, 1]).unwrap(), [0, 7]);
        assert_eq!(common_marker_floors(&phases, &[1, 3]).unwrap(), [0, 8]);
    }

    #[test]
    fn equal_widths_reduce_to_the_original_global_count_formula() {
        for groups in 1..=4_u64 {
            for width in 1..=4_u64 {
                let widths = vec![width as u32; groups as usize];
                for requests in [None].into_iter().chain((0..=16).map(Some)) {
                    for sessions in [None].into_iter().chain((0..=16).map(Some)) {
                        if requests.is_none() && sessions.is_none() {
                            continue;
                        }
                        let request_bound = requests.map(|requests| requests.max(groups * width));
                        let session_bound = sessions.map(|sessions| sessions + groups * width);
                        let expected = match (request_bound, session_bound) {
                            (Some(a), Some(b)) => a.min(b),
                            (Some(a), None) | (None, Some(a)) => a,
                            _ => panic!("unexpected test case"),
                        };
                        let phase = MarkerPhaseBudget { requests, sessions };
                        assert_eq!(
                            common_marker_floors(&[phase], &widths).unwrap(),
                            [0, expected]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn unequal_width_formula_bounds_every_per_thread_source_address() {
        for widths in [
            vec![1],
            vec![3],
            vec![3, 1],
            vec![1, 3],
            vec![2, 3, 1],
            vec![3, 1, 2],
        ] {
            let groups = widths.len() as u64;
            for requests in [None].into_iter().chain((0..=12).map(Some)) {
                for sessions in [None].into_iter().chain((0..=12).map(Some)) {
                    if requests.is_none() && sessions.is_none() {
                        continue;
                    }
                    let phase = MarkerPhaseBudget { requests, sessions };
                    let mut last = 0;
                    for (group, width) in widths.iter().copied().enumerate() {
                        let (group, width) = (group as u64, u64::from(width));
                        for thread in 0..width {
                            let request_draws = requests
                                .map(|r| owned(owned(r, group, groups), thread, width).max(1));
                            let session_draws =
                                sessions.map(|s| owned(owned(s, group, groups), thread, width) + 1);
                            let draws = match (request_draws, session_draws) {
                                (Some(a), Some(b)) => a.min(b),
                                (Some(a), None) | (None, Some(a)) => a,
                                _ => panic!("unexpected test case"),
                            };
                            for draw in 0..draws {
                                let address = group + groups * (thread + width * draw);
                                last = last.max(address + 1);
                            }
                        }
                    }
                    assert_eq!(
                        common_marker_floors(&[phase], &widths).unwrap(),
                        [0, last],
                        "{phase:?} {widths:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn phase_positions_remain_distinct_and_include_zero_quota_startup() {
        let phase = MarkerPhaseBudget {
            requests: Some(0),
            sessions: None,
        };
        assert_eq!(
            common_marker_floors(&[phase, phase, phase], &[2, 1]).unwrap(),
            [0, 3, 6, 9]
        );
        assert_eq!(common_marker_floors(&[], &[1]).unwrap(), [0]);
    }

    #[test]
    fn missing_grid_or_count_authority_is_rejected() {
        let bounded = MarkerPhaseBudget {
            requests: Some(1),
            sessions: None,
        };
        assert_eq!(
            common_marker_floors(&[bounded], &[]),
            Err(MarkerFrontierError::InvalidWidths)
        );
        assert_eq!(
            common_marker_floors(&[bounded], &[1, 0]),
            Err(MarkerFrontierError::InvalidWidths)
        );
        let unbounded = MarkerPhaseBudget {
            requests: None,
            sessions: None,
        };
        assert_eq!(
            common_marker_floors(&[unbounded], &[1]),
            Err(MarkerFrontierError::UnboundedPhase)
        );
    }

    #[test]
    fn arithmetic_and_existing_marker_contract_overflow_fail_closed() {
        let sessions = MarkerPhaseBudget {
            requests: None,
            sessions: Some(u64::MAX),
        };
        assert_eq!(
            common_marker_floors(&[sessions], &[1]),
            Err(MarkerFrontierError::OrdinalOverflow)
        );
        let bounded = MarkerPhaseBudget {
            requests: Some(1),
            sessions: Some(u64::MAX),
        };
        assert_eq!(common_marker_floors(&[bounded], &[1]).unwrap(), [0, 1]);
        let bounded = MarkerPhaseBudget {
            requests: Some(u64::MAX),
            sessions: Some(0),
        };
        assert_eq!(common_marker_floors(&[bounded], &[1]).unwrap(), [0, 1]);
        let limit = MarkerPhaseBudget {
            requests: Some(i64::MAX as u64),
            sessions: None,
        };
        let one = MarkerPhaseBudget {
            requests: Some(1),
            sessions: None,
        };
        assert_eq!(
            common_marker_floors(&[limit, one], &[1]).unwrap(),
            [0, i64::MAX as u64, i64::MAX as u64 + 1]
        );
        assert_eq!(
            common_marker_floors(&[limit, one, one], &[1]),
            Err(MarkerFrontierError::OrdinalOverflow)
        );
    }
}
