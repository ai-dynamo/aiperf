// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Boundary-only marker allocation handoff between scheduled phase sources.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use crate::multiturn::cache_bust::RunScopedMarkers;
use aiperf_core::clock::cancellation::RunCancellation;
use anyhow::{Context, Result, bail, ensure};
use async_trait::async_trait;
use parking_lot::Mutex;
use tokio::sync::Notify;

use crate::scheduling::scheduled::{ScheduledRuntime, UserControlSnapshot, Workload};

pub struct MarkerPhaseFrontiers {
    state: Mutex<FrontierState>,
    ready: Notify,
    cancellation: Option<RunCancellation>,
}

struct FrontierState {
    reports: Vec<Vec<Option<u64>>>,
    bases: Vec<Option<u64>>,
    common_floors: Option<Vec<u64>>,
    aborted: bool,
    retired: bool,
}

impl MarkerPhaseFrontiers {
    pub fn new(
        phases: usize,
        participants: usize,
        cancellation: Option<RunCancellation>,
    ) -> Arc<Self> {
        assert!(participants > 0);
        Arc::new(Self {
            state: Mutex::new(FrontierState {
                reports: vec![vec![None; participants]; phases],
                bases: vec![None; phases],
                common_floors: None,
                aborted: false,
                retired: false,
            }),
            ready: Notify::new(),
            cancellation,
        })
    }

    pub fn configure_common(
        &self,
        agreement: aiperf_core::model::distributed::marker_frontier::ResolvedMarkerFloors,
        groups: u32,
        group: u32,
        width: u32,
    ) -> Result<()> {
        let mut state = self.state.lock();
        agreement.validate(groups, state.reports.len(), group, width)?;
        ensure!(
            state.common_floors.is_none()
                && state.bases.iter().all(Option::is_none)
                && !state.aborted
                && !state.retired,
            "marker agreement must precede source setup"
        );
        state.common_floors = Some(agreement.floors);
        Ok(())
    }

    pub fn abort(&self) {
        self.state.lock().aborted = true;
        self.ready.notify_waiters();
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn is_aborted(&self) -> bool {
        self.state.lock().aborted
    }

    fn is_cancelled(&self) -> bool {
        self.cancellation
            .as_ref()
            .is_some_and(RunCancellation::is_cancelled)
    }

    fn is_retired(&self) -> Result<bool> {
        let state = self.state.lock();
        ensure!(!state.aborted, "marker frontier rendezvous aborted");
        Ok(state.retired || self.is_cancelled())
    }

    fn retire(&self) {
        self.state.lock().retired = true;
        self.ready.notify_waiters();
    }

    async fn base(&self, phase: usize) -> Result<Option<u64>> {
        loop {
            let notified = self.ready.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut state = self.state.lock();
                ensure!(
                    phase < state.reports.len(),
                    "marker frontier phase is out of range"
                );
                ensure!(!state.aborted, "marker frontier rendezvous aborted");
                if state.retired || self.is_cancelled() {
                    return Ok(None);
                }
                let base = if phase == 0 {
                    Some(0)
                } else {
                    state.reports[phase - 1]
                        .iter()
                        .try_fold(0, |high, report| report.map(|value| high.max(value)))
                };
                if let Some(local_high) = base {
                    let base = state
                        .common_floors
                        .as_ref()
                        .map_or(local_high, |floors| floors[phase]);
                    ensure!(
                        local_high <= base,
                        "sealed source exceeded common marker floor"
                    );
                    state.bases[phase] = Some(base);
                    return Ok(Some(base));
                }
            }
            tokio::select! {
                () = &mut notified => {},
                () = async {
                    match &self.cancellation {
                        Some(cancellation) => cancellation.cancelled().await,
                        None => std::future::pending().await,
                    }
                } => {},
            }
        }
    }

    fn publish(&self, phase: usize, participant: usize, high_water: u64) -> Result<()> {
        {
            let mut state = self.state.lock();
            ensure!(!state.aborted, "marker frontier rendezvous aborted");
            if state.retired || self.is_cancelled() {
                state.retired = true;
                drop(state);
                self.ready.notify_waiters();
                return Ok(());
            }
            let base = state
                .bases
                .get(phase)
                .copied()
                .flatten()
                .context("marker frontier phase is not active")?;
            ensure!(high_water >= base, "marker frontier moved backwards");
            if let Some(floors) = &state.common_floors {
                ensure!(
                    high_water <= floors[phase + 1],
                    "sealed source exceeded common marker floor"
                );
            }
            let report = state
                .reports
                .get_mut(phase)
                .and_then(|reports| reports.get_mut(participant))
                .context("marker frontier participant is out of range")?;
            if let Some(previous) = report {
                ensure!(
                    *previous == high_water,
                    "marker frontier report changed after sealing"
                );
            } else {
                *report = Some(high_water);
            }
        }
        self.ready.notify_waiters();
        Ok(())
    }
}

/// Covers launcher/runtime initialization and worker errors, not request paths.
pub struct MarkerFrontierAbortGuard<'a> {
    frontier: &'a MarkerPhaseFrontiers,
    completed: bool,
}

impl<'a> MarkerFrontierAbortGuard<'a> {
    pub fn new(frontier: &'a MarkerPhaseFrontiers) -> Self {
        Self {
            frontier,
            completed: false,
        }
    }

    pub fn complete(&mut self) {
        self.completed = true;
    }
}

impl Drop for MarkerFrontierAbortGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.frontier.abort();
        }
    }
}

pub struct MarkerScopedWorkload {
    inner: Rc<dyn Workload>,
    markers: Option<RunScopedMarkers>,
    frontier: Arc<MarkerPhaseFrontiers>,
    phase: usize,
    participant: usize,
    base: Cell<Option<u64>>,
    setup_complete: Cell<bool>,
}

impl MarkerScopedWorkload {
    pub fn new(
        inner: Rc<dyn Workload>,
        markers: Option<RunScopedMarkers>,
        frontier: Arc<MarkerPhaseFrontiers>,
        phase: usize,
        participant: usize,
    ) -> Self {
        Self {
            inner,
            markers,
            frontier,
            phase,
            participant,
            base: Cell::new(None),
            setup_complete: Cell::new(false),
        }
    }
}

#[async_trait(?Send)]
impl Workload for MarkerScopedWorkload {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    async fn setup(&self) -> Result<()> {
        if self.setup_complete.get() {
            return Ok(());
        }
        let Some(base) = self.frontier.base(self.phase).await? else {
            self.frontier.retire();
            return Ok(());
        };
        if let Some(markers) = &self.markers {
            markers.activate(base)?;
        }
        self.base.set(Some(base));
        self.inner.setup().await?;
        self.setup_complete.set(true);
        Ok(())
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()> {
        self.setup().await?;
        if self.frontier.is_retired()? {
            return Ok(());
        }
        self.inner.execute(runtime).await
    }

    fn sending_sealed(&self) -> Result<()> {
        let retired = self.frontier.is_retired()?;
        self.inner.sending_sealed()?;
        if retired {
            if self.base.get().is_some()
                && let Some(markers) = &self.markers
            {
                markers.seal()?;
            }
            self.frontier.retire();
            return Ok(());
        }
        let Some(base) = self.base.get() else {
            bail!("marker frontier source was sealed before setup");
        };
        let high_water = self
            .markers
            .as_ref()
            .map_or(Ok(base), RunScopedMarkers::seal)?;
        self.frontier
            .publish(self.phase, self.participant, high_water)
    }

    fn session_stats_contract(&self) -> crate::timing::phase::SessionStatsContract {
        self.inner.session_stats_contract()
    }

    fn on_sending_complete(&self) {
        self.inner.on_sending_complete();
    }

    fn on_phase_complete(&self) {
        self.inner.on_phase_complete();
    }

    fn branch_stats_snapshot(
        &self,
    ) -> Option<aiperf_core::model::report::report_output::BranchStats> {
        self.inner.branch_stats_snapshot()
    }

    fn user_control_snapshot(&self) -> Option<UserControlSnapshot> {
        self.inner.user_control_snapshot()
    }

    fn has_credit_timestamps(&self) -> bool {
        self.inner.has_credit_timestamps()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SetupMints {
        markers: RunScopedMarkers,
        count: usize,
        setups: Cell<usize>,
    }

    #[async_trait(?Send)]
    impl Workload for SetupMints {
        fn name(&self) -> &'static str {
            "setup_mints"
        }
        async fn setup(&self) -> Result<()> {
            self.setups.set(self.setups.get() + 1);
            for _ in 0..self.count {
                self.markers.mint("c0", None, None)?;
            }
            Ok(())
        }
        async fn execute(&self, _: Rc<ScheduledRuntime>) -> Result<()> {
            Ok(())
        }
        fn has_credit_timestamps(&self) -> bool {
            false
        }
    }

    #[test]
    fn workload_preserves_inner_lifecycle_and_statistics() {
        struct Lifecycle {
            sending_complete: Cell<usize>,
            phase_complete: Cell<usize>,
        }

        #[async_trait(?Send)]
        impl Workload for Lifecycle {
            fn name(&self) -> &'static str {
                "lifecycle"
            }
            async fn execute(&self, _: Rc<ScheduledRuntime>) -> Result<()> {
                Ok(())
            }
            fn session_stats_contract(&self) -> crate::timing::phase::SessionStatsContract {
                crate::timing::phase::SessionStatsContract::RootCredits
            }
            fn on_sending_complete(&self) {
                self.sending_complete.set(self.sending_complete.get() + 1);
            }
            fn on_phase_complete(&self) {
                self.phase_complete.set(self.phase_complete.get() + 1);
            }
            fn branch_stats_snapshot(
                &self,
            ) -> Option<aiperf_core::model::report::report_output::BranchStats> {
                Some(aiperf_core::model::report::report_output::BranchStats {
                    children_completed: self.phase_complete.get() as u64,
                    ..Default::default()
                })
            }
        }

        let inner = Rc::new(Lifecycle {
            sending_complete: Cell::new(0),
            phase_complete: Cell::new(0),
        });
        let workload = MarkerScopedWorkload::new(
            inner.clone(),
            None,
            MarkerPhaseFrontiers::new(1, 1, None),
            0,
            0,
        );
        assert_eq!(workload.name(), "lifecycle");
        assert_eq!(
            workload.session_stats_contract(),
            crate::timing::phase::SessionStatsContract::RootCredits,
        );
        workload.on_sending_complete();
        workload.on_phase_complete();
        assert_eq!(inner.sending_complete.get(), 1);
        assert_eq!(inner.phase_complete.get(), 1);
        assert_eq!(
            workload.branch_stats_snapshot().unwrap().children_completed,
            1
        );
    }

    #[tokio::test]
    async fn workload_activates_before_setup_and_seals_before_successor_setup() {
        let root = RunScopedMarkers::new(
            "cache-probe".into(),
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
            None,
        );
        let frontier = MarkerPhaseFrontiers::new(2, 1, None);
        let first = root.for_phase(700);
        let second = root.for_phase(900);
        let first_inner = Rc::new(SetupMints {
            markers: first.clone(),
            count: 17,
            setups: Cell::new(0),
        });
        let first_workload = MarkerScopedWorkload::new(
            first_inner.clone(),
            Some(first.clone()),
            frontier.clone(),
            0,
            0,
        );
        let second_inner = Rc::new(SetupMints {
            markers: second.clone(),
            count: 0,
            setups: Cell::new(0),
        });
        let second_workload =
            MarkerScopedWorkload::new(second_inner.clone(), Some(second.clone()), frontier, 1, 0);
        assert!(first.mint("c0", None, None).is_err());
        first_workload.setup().await.unwrap();
        first_workload.setup().await.unwrap();
        assert_eq!(first_inner.setups.get(), 1);
        assert!(!first_workload.has_credit_timestamps());
        let waiting = second_workload.setup();
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        assert_eq!(second_inner.setups.get(), 0);
        first_workload.sending_sealed().unwrap();
        waiting.await.unwrap();
        assert!(first.mint("c0", None, None).is_err());
        let marker = second.mint("c0", None, Some(900)).unwrap().unwrap();
        assert_eq!(
            marker.text.as_ref(),
            aiperf_core::model::exchange::cache_bust::build_cache_bust_marker(
                "cache-probe",
                17,
                17,
                "c0",
                marker.target
            )
            .unwrap()
        );
        second_workload.sending_sealed().unwrap();
        assert_eq!(second.seal().unwrap(), 18);
    }

    #[tokio::test]
    async fn common_floors_preserve_local_seals_across_unequal_groups() {
        use aiperf_core::model::distributed::marker_frontier::ResolvedMarkerFloors;
        let agreement = ResolvedMarkerFloors {
            widths: vec![3, 1],
            floors: vec![0, 7, 14],
        };
        let first = MarkerPhaseFrontiers::new(2, 3, None);
        let second = MarkerPhaseFrontiers::new(2, 1, None);
        first.configure_common(agreement.clone(), 2, 0, 3).unwrap();
        second.configure_common(agreement.clone(), 2, 1, 1).unwrap();
        assert_eq!(first.base(0).await.unwrap(), Some(0));
        assert_eq!(second.base(0).await.unwrap(), Some(0));
        let waiting = first.base(1);
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        first.publish(0, 0, 5).unwrap();
        first.publish(0, 1, 6).unwrap();
        assert!(futures::poll!(&mut waiting).is_pending());
        assert!(first.publish(0, 2, 8).is_err());
        assert!(futures::poll!(&mut waiting).is_pending());
        first.publish(0, 2, 7).unwrap();
        second.publish(0, 0, 2).unwrap();
        assert_eq!(waiting.await.unwrap(), Some(7));
        assert_eq!(second.base(1).await.unwrap(), Some(7));
        assert!(second.configure_common(agreement, 2, 1, 1).is_err());
        first.abort();
        assert!(first.base(1).await.is_err());
    }

    #[tokio::test]
    async fn cancelled_setup_retires_without_binding_or_reporting_success() {
        for cancel_after_setup in [false, true] {
            let cancellation = RunCancellation::new();
            let frontier = MarkerPhaseFrontiers::new(2, 2, Some(cancellation.clone()));
            let markers = RunScopedMarkers::new(
                "cache-probe".into(),
                aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
                None,
            )
            .for_phase(0);
            let inner = Rc::new(SetupMints {
                markers: markers.clone(),
                count: 1,
                setups: Cell::new(0),
            });
            let workload = MarkerScopedWorkload::new(
                inner.clone(),
                Some(markers.clone()),
                frontier.clone(),
                0,
                0,
            );
            if cancel_after_setup {
                workload.setup().await.unwrap();
            }
            cancellation.cancel();
            workload.setup().await.unwrap();
            workload.sending_sealed().unwrap();
            assert_eq!(inner.setups.get(), usize::from(cancel_after_setup));
            assert!(markers.mint("c0", None, None).is_err());
            assert!(
                frontier
                    .state
                    .lock()
                    .reports
                    .iter()
                    .flatten()
                    .all(Option::is_none)
            );
            assert_eq!(frontier.base(1).await.unwrap(), None);
            frontier.abort();
            assert!(workload.sending_sealed().is_err());
        }
    }

    #[tokio::test]
    async fn cancellation_between_setup_and_publication_does_not_report_success() {
        let cancellation = RunCancellation::new();
        let frontier = MarkerPhaseFrontiers::new(2, 1, Some(cancellation.clone()));
        assert_eq!(frontier.base(0).await.unwrap(), Some(0));
        cancellation.cancel();
        frontier.publish(0, 0, 7).unwrap();
        assert!(frontier.state.lock().reports[0][0].is_none());
        assert_eq!(frontier.base(1).await.unwrap(), None);
    }

    #[tokio::test]
    async fn successor_waits_for_every_participant_and_uses_actual_high_water() {
        let frontier = MarkerPhaseFrontiers::new(3, 3, None);
        assert_eq!(frontier.base(0).await.unwrap(), Some(0));
        frontier.publish(0, 0, 17).unwrap();
        frontier.publish(0, 1, 11).unwrap();
        let waiting = frontier.base(1);
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        frontier.publish(0, 2, 0).unwrap();
        assert_eq!(waiting.await.unwrap(), Some(17));
        for participant in 0..3 {
            frontier.publish(1, participant, 17).unwrap();
        }
        assert_eq!(frontier.base(2).await.unwrap(), Some(17));
        assert!(frontier.publish(1, 0, 16).is_err());
        assert!(frontier.publish(1, 0, 18).is_err());
        assert!(frontier.publish(1, 3, 17).is_err());
        assert!(frontier.base(3).await.is_err());
    }

    #[tokio::test]
    async fn retired_participant_wakes_waiters_without_success_report() {
        let frontier = MarkerPhaseFrontiers::new(2, 2, None);
        frontier.base(0).await.unwrap();
        frontier.publish(0, 0, 7).unwrap();
        let waiting = frontier.base(1);
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        frontier.retire();
        assert_eq!(waiting.await.unwrap(), None);
        assert!(frontier.state.lock().reports[0][1].is_none());
        frontier.abort();
        assert!(frontier.base(1).await.is_err());
    }

    #[tokio::test]
    async fn dropped_launcher_guard_aborts_instead_of_stranding_peers() {
        let frontier = MarkerPhaseFrontiers::new(2, 2, None);
        frontier.base(0).await.unwrap();
        let waiting = frontier.base(1);
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        drop(MarkerFrontierAbortGuard::new(&frontier));
        assert!(waiting.await.is_err());
        let healthy = MarkerPhaseFrontiers::new(1, 1, None);
        let mut guard = MarkerFrontierAbortGuard::new(&healthy);
        guard.complete();
        drop(guard);
        assert_eq!(healthy.base(0).await.unwrap(), Some(0));
    }
}
