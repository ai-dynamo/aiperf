// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Concrete live fan-out: one seam for record-driven consumers that observe a
//! completed request while the run is still going, and one authoring surface for
//! sinks that write incrementally.
//!
//! One struct holds every live consumer; two entry points (record and phase)
//! fan out from it. Each consumer keeps the mechanism it already has; nothing
//! is erased or re-homed. The typed `live_publisher` is the sole live feed for
//! `--execute-v2`; native realtime text rendering has no consumer here.

use std::rc::Rc;
use std::sync::Arc;

use anyhow::Result;

use crate::capture::execute::live_publisher::LivePublisherHandle;
use crate::capture::execute::sharded_live::ShardLiveHandle;
use crate::capture::live_streaming::LiveResultsSink;
use crate::kernel::output_worker::OutputProducer;
use aiperf_core::clock::Clock;
use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::protocol::runner_v2::event::SnapshotScopeV2;
use aiperf_workloads::adaptive::SharedWindowSampler;
use uuid::Uuid;
use {
    aiperf_core::model::metrics::captured::CapturedHttpExchange,
    aiperf_core::model::metrics::captured::CapturedModelOutput,
    aiperf_core::model::metrics::captured::CapturedRecord,
};
use {
    aiperf_workloads::timing::PhaseBranchStats, aiperf_workloads::timing::PhaseConfig,
    aiperf_workloads::timing::PhaseObserver, aiperf_workloads::timing::PhaseStats,
};

// ---------------------------------------------------------------------------
// Demand
// ---------------------------------------------------------------------------

/// What data a consumer declared it needs from each completed record.
///
/// The union of attached consumers' demands supplies the live-consumer term of
/// `exact_fold_eligible`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Demand {
    pub ingest: bool,
    pub output_text: bool,
    pub raw_exchange: bool,
    pub dispatch_ordinal: bool,
    pub retained_record: bool,
}

impl Demand {
    pub const NONE: Self = Demand {
        ingest: false,
        output_text: false,
        raw_exchange: false,
        dispatch_ordinal: false,
        retained_record: false,
    };

    pub const INGEST_ONLY: Self = Demand {
        ingest: true,
        output_text: false,
        raw_exchange: false,
        dispatch_ordinal: false,
        retained_record: false,
    };

    pub const RETAINED: Self = Demand {
        ingest: true,
        output_text: true,
        raw_exchange: true,
        dispatch_ordinal: true,
        retained_record: true,
    };

    fn union(self, other: Self) -> Self {
        Demand {
            ingest: self.ingest || other.ingest,
            output_text: self.output_text || other.output_text,
            raw_exchange: self.raw_exchange || other.raw_exchange,
            dispatch_ordinal: self.dispatch_ordinal || other.dispatch_ordinal,
            retained_record: self.retained_record || other.retained_record,
        }
    }

    pub fn contains(self, flag: Demand) -> bool {
        (!flag.ingest || self.ingest)
            && (!flag.output_text || self.output_text)
            && (!flag.raw_exchange || self.raw_exchange)
            && (!flag.dispatch_ordinal || self.dispatch_ordinal)
            && (!flag.retained_record || self.retained_record)
    }
}

// ---------------------------------------------------------------------------
// RecordView
// ---------------------------------------------------------------------------

/// A borrowed view of one completed record, built by the capture processor
/// and passed to [`LiveFanout::on_record`].
pub struct RecordView<'a> {
    /// Frozen execution identity for live counters, not the artifact's authored index.
    /// Absence leaves the record unattributed; it never selects the current phase.
    pub execution_phase_index: Option<usize>,
    pub ingest: &'a RecordIngest,
    pub output: Option<&'a CapturedModelOutput>,
    pub raw: Option<&'a CapturedHttpExchange>,
    // No current consumer declares `Demand::dispatch_ordinal`; exercised by the
    // scoping tests below to keep the accessor's under-declared-read guarantee covered.
    #[cfg_attr(not(test), allow(dead_code))]
    pub dispatch_ordinal: Option<usize>,
    pub uuid: Uuid,
    pub x_correlation_id: &'a str,
}

/// A consumer-scoped view of one completed record. Accessor methods return
/// `Err` naming the consumer and the missing flag when the consumer reads a
/// field it did not declare — even if another consumer declared it and the
/// union retained it.
pub struct ScopedRecordView<'a> {
    caller: &'static str,
    demand: Demand,
    inner: &'a RecordView<'a>,
}

impl RecordView<'_> {
    /// Scope this view to a consumer's declared demand.
    pub fn scoped(&self, caller: &'static str, demand: Demand) -> ScopedRecordView<'_> {
        ScopedRecordView {
            caller,
            demand,
            inner: self,
        }
    }
}

impl ScopedRecordView<'_> {
    pub fn ingest(&self) -> &RecordIngest {
        self.inner.ingest
    }

    pub fn output(&self) -> Result<&CapturedModelOutput> {
        match self.inner.output {
            Some(output) if self.demand.output_text => Ok(output),
            _ => Err(anyhow::anyhow!(
                "{} read output_text but did not declare it in DEMAND",
                self.caller
            )),
        }
    }

    pub fn raw(&self) -> Result<&CapturedHttpExchange> {
        match self.inner.raw {
            Some(raw) if self.demand.raw_exchange => Ok(raw),
            _ => Err(anyhow::anyhow!(
                "{} read raw_exchange but did not declare it in DEMAND",
                self.caller
            )),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn dispatch_ordinal(&self) -> Result<usize> {
        match self.inner.dispatch_ordinal {
            Some(ordinal) if self.demand.dispatch_ordinal => Ok(ordinal),
            _ => Err(anyhow::anyhow!(
                "{} read dispatch_ordinal but did not declare it in DEMAND",
                self.caller
            )),
        }
    }

    /// Build a `CapturedRecord` from the scoped view. Returns `Err` when the
    /// consumer's demand doesn't cover the required fields.
    pub fn to_captured_record(&self) -> Result<CapturedRecord> {
        Ok(CapturedRecord {
            uuid: self.inner.uuid,
            x_correlation_id: self.inner.x_correlation_id.to_string(),
            output: self.output()?.clone(),
            raw: self.raw().ok().cloned(),
            ingest: self.inner.ingest.clone(),
        })
    }
}

/// Owned cross-thread projection of only the fields demanded by record consumers.
/// Aggregate consumers receive separate ordinal-aware presentation partitions.
pub struct ForwardedRecord {
    execution_phase_index: Option<usize>,
    ingest: RecordIngest,
    output: Option<CapturedModelOutput>,
    raw: Option<CapturedHttpExchange>,
    dispatch_ordinal: Option<usize>,
    uuid: Uuid,
    x_correlation_id: Option<String>,
}

impl ForwardedRecord {
    pub fn project(view: &RecordView<'_>, demand: Demand) -> Self {
        Self {
            execution_phase_index: view.execution_phase_index,
            ingest: view.ingest.clone(),
            output: demand.output_text.then(|| view.output.cloned()).flatten(),
            raw: demand.raw_exchange.then(|| view.raw.cloned()).flatten(),
            dispatch_ordinal: demand
                .dispatch_ordinal
                .then_some(view.dispatch_ordinal)
                .flatten(),
            uuid: view.uuid,
            x_correlation_id: demand
                .retained_record
                .then(|| view.x_correlation_id.to_owned()),
        }
    }

    fn view(&self) -> RecordView<'_> {
        RecordView {
            execution_phase_index: self.execution_phase_index,
            ingest: &self.ingest,
            output: self.output.as_ref(),
            raw: self.raw.as_ref(),
            dispatch_ordinal: self.dispatch_ordinal,
            uuid: self.uuid,
            x_correlation_id: self.x_correlation_id.as_deref().unwrap_or_default(),
        }
    }
}

// ---------------------------------------------------------------------------
// LiveFanout
// ---------------------------------------------------------------------------

/// Concrete fan-out for the run's live consumers. Each field is optional; the
/// fan-out's `demand()` is the union of present consumers' declared demands.
///
/// Two entry points:
///
/// - `on_record(&self, &RecordView)` — called once per completed request from
///   [`CapturePhaseProcessor`], feeds each present consumer with a view
///   scoped to its own `DEMAND`.
/// - [`PhaseObserver`] — called on phase boundaries.
pub struct LiveFanout {
    live_sink: Option<Rc<dyn LiveResultsSink>>,
    record_lane: Option<OutputProducer>,
    adaptive: Option<SharedWindowSampler>,
    live_publisher: Option<LivePublisherHandle>,
    /// The thread-per-core sharded path's equivalent of `live_publisher`: sends
    /// a lightweight heartbeat to the coordinator instead of publishing a
    /// `MetricsSnapshotV2` directly from this (shard) thread. Exactly one of
    /// `live_publisher`/`shard_live` is ever `Some` for a given run -- see
    /// `sharded_live`'s module docs.
    shard_live: Option<ShardLiveHandle>,
    centralized_phase: Option<ShardLiveHandle>,
    worker_group_live: Option<Arc<super::worker_group_live::WorkerGroupLiveObserver>>,
    forwarded: Option<(tokio::sync::mpsc::UnboundedSender<ForwardedRecord>, Demand)>,
    clock: Rc<dyn Clock>,
    origin_ns: i64,
}

impl LiveFanout {
    const LIVE_SINK_DEMAND: Demand = Demand::RETAINED;
    const RECORD_LANE_DEMAND: Demand = Demand::RETAINED;
    const ADAPTIVE_DEMAND: Demand = Demand::INGEST_ONLY;
    const LIVE_PUBLISHER_DEMAND: Demand = Demand::INGEST_ONLY;
    const SHARD_LIVE_DEMAND: Demand = Demand::INGEST_ONLY;
    const WORKER_GROUP_LIVE_DEMAND: Demand = Demand::INGEST_ONLY;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        live_sink: Option<Rc<dyn LiveResultsSink>>,
        record_lane: Option<OutputProducer>,
        adaptive: Option<SharedWindowSampler>,
        live_publisher: Option<LivePublisherHandle>,
        shard_live: Option<ShardLiveHandle>,
        worker_group_live: Option<Arc<super::worker_group_live::WorkerGroupLiveObserver>>,
        clock: Rc<dyn Clock>,
        origin_ns: i64,
    ) -> Self {
        let mut demand = Demand::NONE;
        if live_sink.is_some() {
            demand = demand.union(Self::LIVE_SINK_DEMAND);
        }
        if record_lane.is_some() {
            demand = demand.union(Self::RECORD_LANE_DEMAND);
        }
        if adaptive.is_some() {
            demand = demand.union(Self::ADAPTIVE_DEMAND);
        }
        if live_publisher.is_some() {
            demand = demand.union(Self::LIVE_PUBLISHER_DEMAND);
        }
        if shard_live.is_some() {
            demand = demand.union(Self::SHARD_LIVE_DEMAND);
        }
        if worker_group_live.is_some() {
            demand = demand.union(Self::WORKER_GROUP_LIVE_DEMAND);
        }
        // Over-declaration visible at construction. Native live sinks enqueue
        // ingests before fold/retention, so this fanout demand does not by itself
        // mean exact-fold was disqualified.
        if demand.contains(Demand::RETAINED) {
            tracing::info!(
                demand = ?demand,
                "LiveFanout demand includes full record retention"
            );
        }
        Self {
            live_sink,
            record_lane,
            adaptive,
            live_publisher,
            shard_live,
            centralized_phase: None,
            worker_group_live,
            forwarded: None,
            clock,
            origin_ns,
        }
    }

    /// Per-record consumers that stay coordinator-owned after capture moves.
    pub fn forwarding_demand(&self) -> Demand {
        let mut demand = Demand::NONE;
        if self.live_sink.is_some() {
            demand = demand.union(Self::LIVE_SINK_DEMAND);
        }
        if self.adaptive.is_some() {
            demand = demand.union(Self::ADAPTIVE_DEMAND);
        }
        demand
    }

    /// Build only the processor-to-coordinator record projection boundary.
    pub fn forwarding(
        sender: tokio::sync::mpsc::UnboundedSender<ForwardedRecord>,
        demand: Demand,
        clock: Rc<dyn Clock>,
        origin_ns: i64,
    ) -> Self {
        let mut fanout = Self::new(None, None, None, None, None, None, clock, origin_ns);
        fanout.forwarded = Some((sender, demand));
        fanout
    }

    /// Attach a processor-local aggregate owner without forwarding its records twice.
    pub fn with_shard_live(mut self, live: ShardLiveHandle) -> Self {
        self.shard_live = Some(live);
        self
    }

    /// Keep scheduler mirrors separate from residual record metrics. The record
    /// handle remains record-only whenever this phase owner is installed.
    pub fn with_centralized_phase(mut self, phase: ShardLiveHandle) -> Self {
        self.centralized_phase = Some(phase);
        self
    }

    pub fn flush_records(&self) {
        if let Some(live) = &self.shard_live {
            live.flush();
        }
    }

    /// Feed only forwarded per-record consumers, never aggregate presentation.
    pub fn on_forwarded(&self, record: &ForwardedRecord) {
        let view = record.view();
        if let Some(adaptive) = &self.adaptive {
            adaptive.borrow_mut().on_record(view.ingest);
        }
        if let Some(sink) = &self.live_sink {
            match view
                .scoped("live_sink", Self::LIVE_SINK_DEMAND)
                .to_captured_record()
            {
                Ok(record) => sink.emit_record(&record),
                Err(_) => sink.emit_ingest(view.ingest),
            }
        }
    }

    /// Whether an attached consumer materializes the full retained record —
    /// model-output text (and, for a record lane, the raw exchange) — rather than
    /// only its ingest facts.
    ///
    /// [`Self::on_record`] takes a borrowed view and so copies nothing extra.
    /// A caller that assembles an owned [`CapturedRecord`] itself (the retained
    /// path, whose record is later handed to the batch writer) uses this to skip
    /// deep-copying response text no consumer reads. `forwarded` counts too: a
    /// processor-side fan-out with no local sink still has to carry the output
    /// text its coordinator-side sink declared.
    pub fn consumes_retained_record(&self) -> bool {
        self.live_sink.is_some()
            || self.record_lane.is_some()
            || self
                .forwarded
                .as_ref()
                .is_some_and(|(_, demand)| demand.output_text)
    }

    /// Feed one completed record to every attached consumer. Each consumer
    /// receives a view scoped to its own declared demand, never the union.
    pub fn on_record(&self, view: &RecordView<'_>) -> Result<()> {
        if let Some((sender, demand)) = &self.forwarded {
            sender
                .send(ForwardedRecord::project(view, *demand))
                .map_err(|_| anyhow::anyhow!("coordinator live record forwarding closed"))?;
        }
        if let Some(adaptive) = &self.adaptive {
            let scoped = view.scoped("adaptive", Self::ADAPTIVE_DEMAND);
            adaptive.borrow_mut().on_record(scoped.ingest());
        }
        if let Some(live_publisher) = &self.live_publisher {
            let scoped = view.scoped("live_publisher", Self::LIVE_PUBLISHER_DEMAND);
            live_publisher.observe_record(scoped.ingest(), view.execution_phase_index);
        }
        if let Some(shard_live) = &self.shard_live {
            let scoped = view.scoped("shard_live", Self::SHARD_LIVE_DEMAND);
            shard_live.observe_record_at(
                scoped.ingest(),
                view.execution_phase_index,
                view.dispatch_ordinal.or(view.ingest.global_dispatch_index),
            );
        }
        if let Some(worker_group_live) = &self.worker_group_live {
            let now = self.clock.now_ns();
            worker_group_live.observe_record(
                view.ingest,
                view.execution_phase_index,
                now.saturating_sub(self.origin_ns),
                now,
            );
        }
        // Both retained consumers declare `Demand::RETAINED`, so one
        // materialization serves both: the live sink borrows it and the record
        // lane takes it, avoiding a second copy of the response text and the
        // per-frame gap list for every completed record.
        if self.live_sink.is_some() || self.record_lane.is_some() {
            let captured = view
                .scoped("record_lane", Self::RECORD_LANE_DEMAND)
                .to_captured_record();
            if let Some(sink) = &self.live_sink {
                match &captured {
                    Ok(captured) => sink.emit_record(captured),
                    // Fold-and-drop path: only ingest is available.
                    Err(_) => sink.emit_ingest(view.ingest),
                }
            }
            if let Some(lane) = &self.record_lane {
                lane.submit(captured?, None)
                    .map_err(|rejected| rejected.failure)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// PhaseObserver
// ---------------------------------------------------------------------------

/// `LiveFanout` implements [`PhaseObserver`] directly. Both cadences (record
/// and phase) fan out from one table.
impl PhaseObserver for LiveFanout {
    fn on_phase_start(&self, config: &PhaseConfig, stats: PhaseStats) {
        self.emit_phase(&stats, config.concurrency, false);
    }

    fn on_progress(&self, stats: PhaseStats) {
        self.emit_phase(&stats, None, false);
    }

    fn on_sending_complete(&self, stats: PhaseStats) {
        self.emit_phase(&stats, None, false);
    }

    fn on_phase_complete(&self, stats: PhaseStats, _branch_stats: Option<PhaseBranchStats>) {
        self.emit_phase(&stats, None, true);
    }

    fn wants_live_counters(&self) -> bool {
        // Sharded coordinators (duplex presentation and distributed worker
        // groups alike) merge shard progress at one instant from the mirrors;
        // the single-thread path reads its own consistent `PhaseStats`. A
        // centralized worker group reads its heartbeat counts from them.
        self.shard_live.is_some()
            || self.centralized_phase.is_some()
            || self.worker_group_live.is_some()
    }

    fn on_live_counters(
        &self,
        phase_index: usize,
        counters: Arc<aiperf_workloads::timing::PhaseLiveCounters>,
    ) {
        if let Some(worker_group_live) = &self.worker_group_live {
            worker_group_live.attach_live_counters(phase_index, Arc::clone(&counters));
        }
        if let Some(phase) = self.centralized_phase.as_ref().or(self.shard_live.as_ref()) {
            phase.attach_live_counters(phase_index, counters);
        }
    }
}

impl LiveFanout {
    fn emit_phase(&self, stats: &PhaseStats, concurrency_limit: Option<usize>, is_terminal: bool) {
        let observed_at_ns = self.clock.now_ns().saturating_sub(self.origin_ns);
        if let Some(sink) = &self.live_sink {
            sink.emit_phase(stats, observed_at_ns, self.origin_ns);
        }
        if let Some(live_publisher) = &self.live_publisher {
            // Lifecycle and progress publish on every phase callback (the
            // runner's progress cadence plus each transition); snapshots stay
            // gated on the live statistics interval. Phase-scoped identity
            // comes straight from this call's own `PhaseStats`.
            live_publisher.observe_phase(stats);
            live_publisher.maybe_snapshot(SnapshotScopeV2::Run);
            live_publisher.maybe_snapshot(SnapshotScopeV2::Phase {
                phase_index: stats.phase_index as u32,
                phase_name: stats.phase_id.clone(),
            });
        }
        if let Some(phase) = self.centralized_phase.as_ref().or(self.shard_live.as_ref()) {
            phase.observe_phase(stats, concurrency_limit, is_terminal);
        }
        if let Some(worker_group_live) = &self.worker_group_live {
            worker_group_live.observe_phase(
                stats,
                observed_at_ns,
                self.clock.now_ns(),
                concurrency_limit,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use aiperf_core::model::exchange::measure::RequestRecord;
    use aiperf_core::model::metrics::Phase;

    use super::*;

    fn sample_ingest() -> RecordIngest {
        RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling)
    }

    fn sample_output() -> CapturedModelOutput {
        CapturedModelOutput::from_parts("hi", None)
    }

    fn sample_raw() -> CapturedHttpExchange {
        CapturedHttpExchange {
            request_payload: b"{}".to_vec().into(),
            record: RequestRecord::default(),
        }
    }

    #[test]
    fn forwarded_projection_copies_only_declared_payloads_and_fails_closed() {
        fn assert_send<T: Send>() {}
        assert_send::<ForwardedRecord>();
        let ingest = sample_ingest();
        let output = sample_output();
        let raw = sample_raw();
        let view = RecordView {
            execution_phase_index: Some(2),
            ingest: &ingest,
            output: Some(&output),
            raw: Some(&raw),
            dispatch_ordinal: Some(19),
            uuid: Uuid::from_u128(7),
            x_correlation_id: "session",
        };
        let minimal = ForwardedRecord::project(&view, Demand::INGEST_ONLY);
        assert!(minimal.output.is_none());
        assert!(minimal.raw.is_none());
        assert!(minimal.dispatch_ordinal.is_none());
        assert!(minimal.x_correlation_id.is_none());
        let complete = ForwardedRecord::project(&view, Demand::RETAINED);
        assert!(complete.output.is_some());
        assert!(complete.raw.is_some());
        assert_eq!(complete.dispatch_ordinal, Some(19));
        assert_eq!(complete.x_correlation_id.as_deref(), Some("session"));
        assert_eq!(complete.view().execution_phase_index, Some(2));
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let fanout = LiveFanout::forwarding(
            sender,
            Demand::INGEST_ONLY,
            Rc::new(aiperf_core::clock::SimClock::new()),
            0,
        );
        fanout.on_record(&view).unwrap();
        assert_eq!(receiver.try_recv().unwrap().uuid, view.uuid);
        drop(receiver);
        assert!(fanout.on_record(&view).is_err());
        assert_eq!(fanout.forwarding_demand(), Demand::NONE);
        // A projection delivered to a fanout with no per-record consumers must
        // not accidentally feed any aggregate consumer.
        fanout.on_forwarded(&complete);
    }

    #[test]
    fn centralized_fanout_keeps_scheduler_and_residual_handles_disjoint() {
        use aiperf_core::clock::SimClock;
        use aiperf_core::model::metrics::MetricsConfig;
        use {
            aiperf_workloads::timing::PhaseKind, aiperf_workloads::timing::PhaseLifecycle,
            aiperf_workloads::timing::PhaseProgress, aiperf_workloads::timing::StopConfig,
        };

        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let handle = |index, metrics| {
            ShardLiveHandle::new(
                index,
                clock.clone(),
                std::time::Duration::from_secs(1),
                0,
                sender.clone(),
                Default::default(),
                metrics,
            )
        };
        let fanout = LiveFanout::new(
            None,
            None,
            None,
            None,
            Some(handle(3, Some(MetricsConfig::default())).with_absolute_ordinals()),
            None,
            clock.clone(),
            0,
        )
        .with_centralized_phase(handle(2, None));
        let config = PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default());
        let mut lifecycle = PhaseLifecycle::new(clock, &config);
        lifecycle.start().unwrap();
        let mut stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
        stats.requests_sent = 7;
        fanout.on_phase_start(&config, stats);
        let scheduler = receiver.try_recv().unwrap();
        assert_eq!(scheduler.shard_id, 2);
        assert!(scheduler.presentation.is_none());
        assert!(scheduler.facts.records.is_empty());
        assert!(receiver.try_recv().is_err());
        let ingest = sample_ingest();
        fanout
            .on_record(&RecordView {
                execution_phase_index: Some(0),
                ingest: &ingest,
                output: None,
                raw: None,
                dispatch_ordinal: Some(19),
                uuid: Uuid::from_u128(19),
                x_correlation_id: "residual",
            })
            .unwrap();
        fanout.flush_records();
        let updates = std::iter::from_fn(|| receiver.try_recv().ok()).collect::<Vec<_>>();
        assert!(!updates.is_empty());
        assert!(updates.iter().all(|update| update.shard_id == 3));
        assert!(
            updates
                .iter()
                .all(|update| update.facts.phase_stats.is_empty())
        );
        assert_eq!(
            updates
                .iter()
                .flat_map(|update| update
                    .presentation
                    .as_ref()
                    .unwrap()
                    .ordinals
                    .as_ref()
                    .unwrap())
                .copied()
                .collect::<Vec<_>>(),
            vec![19]
        );
    }

    #[test]
    fn contains_scopes_by_individual_flag() {
        // A view scoped to INGEST_ONLY does not contain RETAINED (which
        // requires every flag).
        assert!(!Demand::INGEST_ONLY.contains(Demand::RETAINED));

        // RETAINED contains every individual flag.
        assert!(Demand::RETAINED.contains(Demand::INGEST_ONLY));
        assert!(Demand::RETAINED.contains(Demand {
            output_text: true,
            ..Demand::NONE
        }));
        assert!(Demand::RETAINED.contains(Demand {
            raw_exchange: true,
            ..Demand::NONE
        }));
        assert!(Demand::RETAINED.contains(Demand {
            dispatch_ordinal: true,
            ..Demand::NONE
        }));
        assert!(Demand::RETAINED.contains(Demand {
            retained_record: true,
            ..Demand::NONE
        }));

        // NONE contains nothing but itself.
        assert!(Demand::NONE.contains(Demand::NONE));
        assert!(!Demand::NONE.contains(Demand::INGEST_ONLY));
    }

    #[test]
    fn ingest_always_succeeds_regardless_of_demand() {
        let ingest = sample_ingest();
        let output = sample_output();
        let raw = sample_raw();
        let view = RecordView {
            execution_phase_index: Some(0),
            ingest: &ingest,
            output: Some(&output),
            raw: Some(&raw),
            dispatch_ordinal: Some(3),
            uuid: Uuid::from_u128(1),
            x_correlation_id: "corr-1",
        };

        // Even a NONE demand can read ingest: it has no gate.
        let scoped = view.scoped("nobody", Demand::NONE);
        assert!(std::ptr::eq(scoped.ingest(), &ingest));
    }

    #[test]
    fn under_declared_reads_fail_naming_caller_and_field() {
        let ingest = sample_ingest();
        let output = sample_output();
        let raw = sample_raw();
        let view = RecordView {
            execution_phase_index: Some(0),
            ingest: &ingest,
            output: Some(&output),
            raw: Some(&raw),
            dispatch_ordinal: Some(3),
            uuid: Uuid::from_u128(1),
            x_correlation_id: "corr-1",
        };

        let heartbeat_scoped = view.scoped("heartbeat", Demand::INGEST_ONLY);
        let err = heartbeat_scoped.output().unwrap_err().to_string();
        assert!(err.contains("heartbeat"));
        assert!(err.contains("output_text"));

        let adaptive_scoped = view.scoped("adaptive", Demand::INGEST_ONLY);
        let err = adaptive_scoped.raw().unwrap_err().to_string();
        assert!(err.contains("adaptive"));
        assert!(err.contains("raw_exchange"));

        let adaptive2_scoped = view.scoped("adaptive2", Demand::INGEST_ONLY);
        let err = adaptive2_scoped.dispatch_ordinal().unwrap_err().to_string();
        assert!(err.contains("adaptive2"));
        assert!(err.contains("dispatch_ordinal"));
    }

    #[test]
    fn shared_view_does_not_leak_one_consumers_declaration_to_another() {
        // One consumer's RETAINED declaration on a shared record must not
        // mask another consumer's INGEST_ONLY omission on the same record.
        let ingest = sample_ingest();
        let output = sample_output();
        let raw = sample_raw();
        let view = RecordView {
            execution_phase_index: Some(0),
            ingest: &ingest,
            output: Some(&output),
            raw: Some(&raw),
            dispatch_ordinal: Some(3),
            uuid: Uuid::from_u128(42),
            x_correlation_id: "corr-42",
        };

        let live_sink_scoped = view.scoped("live_sink", Demand::RETAINED);
        assert!(live_sink_scoped.output().is_ok());
        assert!(live_sink_scoped.raw().is_ok());

        let heartbeat_scoped = view.scoped("heartbeat", Demand::INGEST_ONLY);
        assert!(heartbeat_scoped.output().is_err());
        assert!(heartbeat_scoped.raw().is_err());
    }

    #[test]
    fn to_captured_record_succeeds_when_retained_and_present() {
        let ingest = sample_ingest();
        let output = sample_output();
        let raw = sample_raw();
        let uuid = Uuid::from_u128(7);
        let view = RecordView {
            execution_phase_index: Some(0),
            ingest: &ingest,
            output: Some(&output),
            raw: Some(&raw),
            dispatch_ordinal: Some(3),
            uuid,
            x_correlation_id: "corr-7",
        };

        let captured = view
            .scoped("live_sink", Demand::RETAINED)
            .to_captured_record()
            .expect("output and raw both present under RETAINED demand");

        assert_eq!(captured.uuid, uuid);
        assert_eq!(captured.x_correlation_id, "corr-7");
        assert_eq!(captured.output, output);
        assert_eq!(
            captured.raw.as_ref().map(|r| &r.request_payload),
            Some(&raw.request_payload)
        );
        assert_eq!(captured.ingest, ingest);
    }

    #[test]
    fn to_captured_record_fails_on_fold_and_drop_output_none() {
        // Matches capture.rs's `output: None` construction: a consumer that
        // declares RETAINED still fails to build a CapturedRecord when the
        // upstream view has no output (fold-and-drop path), because
        // to_captured_record requires output() to succeed.
        let ingest = sample_ingest();
        let raw = sample_raw();
        let view = RecordView {
            execution_phase_index: Some(0),
            ingest: &ingest,
            output: None,
            raw: Some(&raw),
            dispatch_ordinal: Some(3),
            uuid: Uuid::from_u128(9),
            x_correlation_id: "corr-9",
        };

        let result = view
            .scoped("live_sink", Demand::RETAINED)
            .to_captured_record();
        assert!(result.is_err());
    }
}
