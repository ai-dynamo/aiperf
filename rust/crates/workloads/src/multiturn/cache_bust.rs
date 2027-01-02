// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-owned scheduled marker minting, independent of worker materialization.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use aiperf_core::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};
use aiperf_core::model::exchange::cache_bust::CacheBustMarker;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;
use anyhow::{Context, Result, ensure};

/// Shared marker identity across a run's phase-specific conversation sources.
///
/// Explicit draw ordinals preserve single-issuer draw-order parity. Stateful
/// independent samplers use disjoint residue lanes instead; their markers are
/// run-unique, not byte-equal across worker topologies.
#[derive(Clone)]
pub struct RunScopedMarkers {
    run: Rc<RefCell<MintState>>,
    phase: Rc<RefCell<PhaseMintState>>,
}

struct MintState {
    benchmark_id: String,
    target: CacheBustTarget,
    offset: u64,
    stride: u64,
    retained: HashMap<String, CacheBustMarker>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AddressFamily {
    Explicit,
    Stateful,
}

struct PhaseMintState {
    draw_origin: u64,
    base: Option<u64>,
    next: u64,
    high_water: u64,
    family: Option<AddressFamily>,
    sealed: bool,
}

impl PhaseMintState {
    fn new(draw_origin: u64, base: Option<u64>) -> Self {
        Self {
            draw_origin,
            base,
            next: 0,
            high_water: base.unwrap_or(0),
            family: None,
            sealed: false,
        }
    }
}

impl RunScopedMarkers {
    /// Create a source-owned mint, never a worker-side replacement for an
    /// externally issued marker. An absent partition means one source lane.
    pub fn new(
        benchmark_id: String,
        target: CacheBustTarget,
        partition: Option<ModuloWorkerGroupPartition>,
    ) -> Self {
        let (offset, stride) = partition
            .map(|partition| {
                (
                    u64::from(partition.worker_group_id()),
                    u64::from(partition.worker_group_count()),
                )
            })
            .unwrap_or((0, 1));
        Self {
            run: Rc::new(RefCell::new(MintState {
                benchmark_id,
                target,
                offset,
                stride,
                retained: HashMap::new(),
            })),
            phase: Rc::new(RefCell::new(PhaseMintState::new(0, Some(0)))),
        }
    }

    /// Create an unactivated phase handle sharing only run identity and retained
    /// caller markers. The sampler origin is not a marker allocation frontier.
    pub fn for_phase(&self, draw_origin: u64) -> Self {
        Self {
            run: self.run.clone(),
            phase: Rc::new(RefCell::new(PhaseMintState::new(draw_origin, None))),
        }
    }

    /// Activate after every predecessor source has sealed its actual mint range.
    pub fn activate(&self, base: u64) -> Result<()> {
        ensure!(
            base <= i64::MAX as u64 + 1,
            "scheduled cache-bust phase base exceeds the marker contract"
        );
        let mut phase = self.phase.borrow_mut();
        ensure!(
            !phase.sealed,
            "scheduled cache-bust phase is already sealed"
        );
        if let Some(previous) = phase.base {
            ensure!(previous == base, "scheduled cache-bust phase base changed");
        } else {
            phase.base = Some(base);
            phase.high_water = base;
        }
        Ok(())
    }

    /// Freeze new roots and return the exclusive high-water mark, including
    /// setup and lookahead mints. Existing caller identities remain reusable.
    pub fn seal(&self) -> Result<u64> {
        let mut phase = self.phase.borrow_mut();
        ensure!(
            phase.base.is_some(),
            "scheduled cache-bust phase is not active"
        );
        phase.sealed = true;
        Ok(phase.high_water)
    }

    pub(super) fn matches_config(
        &self,
        benchmark_id: &str,
        target: CacheBustTarget,
        partition: Option<ModuloWorkerGroupPartition>,
    ) -> bool {
        let state = self.run.borrow();
        let partition = partition.unwrap_or_default();
        state.benchmark_id == benchmark_id
            && state.target == target
            && state.offset == u64::from(partition.worker_group_id())
            && state.stride == u64::from(partition.worker_group_count())
    }

    /// Resolve one newly sampled session. Only caller-supplied correlations
    /// retain a marker; internally generated session UUIDs must not grow a ledger.
    /// Continuation reconstruction must reuse its credit instead of calling this.
    pub fn mint(
        &self,
        conversation_id: &str,
        correlation_id: Option<&str>,
        draw_ordinal: Option<u64>,
    ) -> Result<Option<CacheBustMarker>> {
        let mut state = self.run.borrow_mut();
        if state.target == CacheBustTarget::None {
            return Ok(None);
        }
        if let Some(marker) = correlation_id.and_then(|id| state.retained.get(id)) {
            return Ok(Some(marker.clone()));
        }
        let mut phase = self.phase.borrow_mut();
        ensure!(
            !phase.sealed,
            "scheduled cache-bust phase is already sealed"
        );
        let base = phase
            .base
            .context("scheduled cache-bust phase is not active")?;
        let family = if state.stride > 1 && draw_ordinal.is_some() {
            AddressFamily::Explicit
        } else {
            AddressFamily::Stateful
        };
        ensure!(
            phase.family.is_none_or(|previous| previous == family),
            "scheduled cache-bust phase mixed marker address families"
        );
        let relative = match family {
            AddressFamily::Explicit => draw_ordinal
                .context("scheduled cache-bust explicit address is missing")?
                .checked_sub(phase.draw_origin)
                .context("scheduled cache-bust draw precedes its phase origin")?,
            AddressFamily::Stateful => phase
                .next
                .checked_mul(state.stride)
                .and_then(|ordinal| ordinal.checked_add(state.offset))
                .context("scheduled cache-bust ordinal overflow")?,
        };
        let ordinal = base
            .checked_add(relative)
            .context("scheduled cache-bust ordinal overflow")?;
        let digest_ordinal = i64::try_from(ordinal)
            .context("scheduled cache-bust ordinal exceeds the marker contract")?;
        let high_water = ordinal
            .checked_add(1)
            .context("scheduled cache-bust ordinal overflow")?;
        let next = phase
            .next
            .checked_add(1)
            .context("scheduled cache-bust mint count overflow")?;
        let text = build_cache_bust_marker(
            &state.benchmark_id,
            digest_ordinal,
            digest_ordinal,
            if conversation_id.is_empty() {
                correlation_id.unwrap_or(conversation_id)
            } else {
                conversation_id
            },
            state.target,
        )
        .context("active scheduled cache-bust policy produced no marker")?;
        let marker = CacheBustMarker {
            target: state.target,
            text: text.into(),
        };
        phase.next = next;
        phase.high_water = phase.high_water.max(high_water);
        phase.family = Some(family);
        if let Some(id) = correlation_id {
            state.retained.insert(id.to_owned(), marker.clone());
        }
        Ok(Some(marker))
    }

    /// Whether this caller already owns a run-retained marker.
    pub fn has_retained_marker(&self, correlation_id: &str) -> bool {
        self.run.borrow().retained.contains_key(correlation_id)
    }

    /// Release a caller-scoped identity when that user's session retires.
    pub fn release(&self, correlation_id: &str) {
        self.run.borrow_mut().retained.remove(correlation_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn markers() -> RunScopedMarkers {
        RunScopedMarkers::new("cache-probe".into(), CacheBustTarget::SystemPrefix, None)
    }

    #[test]
    fn scheduled_mint_uses_the_oracle_session_counter_in_both_slots() {
        let markers = markers();
        let first = markers.mint("c0", None, None).unwrap().unwrap();
        assert_eq!(first.text.as_ref(), "[rid:3af359325ea9]\n\n");
        let second = markers.mint("c0", None, None).unwrap().unwrap();
        assert_eq!(
            second.text.as_ref(),
            build_cache_bust_marker("cache-probe", 1, 1, "c0", first.target).unwrap()
        );
        assert_ne!(first, second);
        assert!(markers.run.borrow().retained.is_empty());
    }

    #[test]
    fn caller_identity_survives_phase_handles_until_release() {
        let markers = markers();
        let phase_two = markers.for_phase(100);
        let first = markers.mint("c0", Some("u7"), None).unwrap();
        phase_two.activate(markers.seal().unwrap()).unwrap();
        assert_eq!(phase_two.mint("c0", Some("u7"), None).unwrap(), first);
        assert_eq!(phase_two.phase.borrow().next, 0);
        phase_two.release("u7");
        assert_ne!(phase_two.mint("c0", Some("u7"), None).unwrap(), first);
        assert_eq!(markers.run.borrow().retained.len(), 1);
        assert!(markers.mint("c0", None, None).is_err());
        assert_eq!(markers.seal().unwrap(), 1);
    }

    #[test]
    fn singleton_markers_count_new_mints_not_sampler_positions() {
        let markers = markers();
        let first = markers.mint("c0", None, Some(700)).unwrap().unwrap();
        assert_eq!(first.text.as_ref(), "[rid:3af359325ea9]\n\n");
        let next = markers.for_phase(800);
        next.activate(markers.seal().unwrap()).unwrap();
        let second = next.mint("c0", None, Some(800)).unwrap().unwrap();
        assert_eq!(
            second.text.as_ref(),
            build_cache_bust_marker("cache-probe", 1, 1, "c0", second.target).unwrap()
        );
        assert!(markers.mint("c0", None, None).is_err());
    }

    #[test]
    fn explicit_ordinals_match_one_issuer_and_owned_lanes_are_disjoint() {
        let single = markers();
        let shards = (0..2)
            .map(|id| {
                RunScopedMarkers::new(
                    "cache-probe".into(),
                    CacheBustTarget::SystemPrefix,
                    Some(ModuloWorkerGroupPartition::new(id, 2).unwrap()),
                )
            })
            .collect::<Vec<_>>();
        for ordinal in 0..8 {
            assert_eq!(
                single.mint("c0", None, None).unwrap(),
                shards[(ordinal % 2) as usize]
                    .mint("c0", None, Some(ordinal))
                    .unwrap()
            );
        }
        let base = shards
            .iter()
            .map(|shard| shard.seal().unwrap())
            .max()
            .unwrap();
        let successors = shards
            .iter()
            .map(|shard| {
                let next = shard.for_phase(8);
                next.activate(base).unwrap();
                next
            })
            .collect::<Vec<_>>();
        let left = successors[0].mint("c0", None, None).unwrap();
        let right = successors[1].mint("c0", None, None).unwrap();
        assert_ne!(left, right);
        assert_eq!(
            left.unwrap().text.as_ref(),
            build_cache_bust_marker("cache-probe", 8, 8, "c0", CacheBustTarget::SystemPrefix)
                .unwrap()
        );
        assert_eq!(
            right.unwrap().text.as_ref(),
            build_cache_bust_marker("cache-probe", 9, 9, "c0", CacheBustTarget::SystemPrefix)
                .unwrap()
        );
    }

    #[test]
    fn fixed_then_ordinal_addressed_phases_use_actual_frontier_not_sampler_origin() {
        for lanes in [2, 3] {
            let roots = (0..lanes)
                .map(|id| {
                    RunScopedMarkers::new(
                        "cache-probe".into(),
                        CacheBustTarget::SystemPrefix,
                        Some(ModuloWorkerGroupPartition::new(id, lanes).unwrap()),
                    )
                })
                .collect::<Vec<_>>();
            for position in 0..17 {
                roots[(position % lanes) as usize]
                    .mint("c0", None, None)
                    .unwrap();
            }
            let base = roots.iter().map(|root| root.seal().unwrap()).max().unwrap();
            assert_eq!(base, 17);
            let phases = roots
                .iter()
                .map(|root| {
                    let phase = root.for_phase(500);
                    assert!(phase.mint("c0", None, Some(500)).is_err());
                    phase.activate(base).unwrap();
                    phase
                })
                .collect::<Vec<_>>();
            for relative in 0..5 {
                let marker = phases[(relative % u64::from(lanes)) as usize]
                    .mint("c0", None, Some(500 + relative))
                    .unwrap()
                    .unwrap();
                let ordinal = 17 + relative as i64;
                assert_eq!(
                    marker.text.as_ref(),
                    build_cache_bust_marker("cache-probe", ordinal, ordinal, "c0", marker.target,)
                        .unwrap()
                );
            }
            assert!(phases[0].mint("c0", None, None).is_err());
            assert!(phases[0].mint("c0", None, Some(499)).is_err());
            assert!(phases[0].activate(base + 1).is_err());
        }
    }

    #[test]
    fn empty_phase_and_sparse_explicit_addresses_preserve_frontier() {
        let root = RunScopedMarkers::new(
            "cache-probe".into(),
            CacheBustTarget::SystemPrefix,
            Some(ModuloWorkerGroupPartition::new(0, 3).unwrap()),
        );
        let empty = root.for_phase(50);
        empty.activate(17).unwrap();
        assert_eq!(empty.seal().unwrap(), 17);
        let sparse = root.for_phase(100);
        sparse.activate(17).unwrap();
        sparse.mint("c0", None, Some(109)).unwrap();
        assert_eq!(sparse.seal().unwrap(), 27);
        assert_eq!(sparse.seal().unwrap(), 27);
        assert!(sparse.activate(17).is_err());
        assert!(sparse.mint("c0", None, Some(112)).is_err());
    }

    #[test]
    fn disabled_and_exhausted_mints_do_not_change_retention() {
        let disabled = RunScopedMarkers::new("run".into(), CacheBustTarget::None, None);
        assert!(disabled.mint("c0", Some("u0"), None).unwrap().is_none());
        assert_eq!(disabled.phase.borrow().next, 0);
        assert!(disabled.run.borrow().retained.is_empty());
        let markers = markers().for_phase(0);
        assert!(markers.activate(u64::MAX).is_err());
        assert!(markers.phase.borrow().base.is_none());
        markers.activate(i64::MAX as u64 + 1).unwrap();
        assert!(markers.mint("c0", Some("u0"), None).is_err());
        assert_eq!(markers.phase.borrow().next, 0);
        assert!(markers.run.borrow().retained.is_empty());
    }
}
