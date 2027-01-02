// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The bounded projection publisher behind the local live web server.
//!
//! One [`Shared`] serves exactly one observed identity, whose subject is
//! either a run or a sweep. A run subject owns one [`Reducer`], one canonical
//! encoded update per applied event, a bounded retained-diff window for
//! cursor resume, and one bounded broadcast ring for live fanout; the
//! [`crate::live::observation::LiveObservation`] callbacks fold validated
//! protocol-v2 events into the reducer here, and WebSocket subscribers
//! bootstrap from a paged snapshot and then receive the same pre-encoded
//! diff frames. A sweep subject owns one [`SweepReducer`] fed by controller
//! [`SweepObservation`]s; it has no diff chain, so a joining subscriber
//! bootstraps from the snapshot frames and every published observation
//! arrives as a fresh atomic snapshot cut over the same ring.
//!
//! Bounds (contract: `aiperf_results::live_view::bounds`):
//!
//! - retained revisions: [`MAX_RETAINED_REVISIONS`] frames *and* at most
//!   [`MAX_RETAINED_DIFF_BYTES`] bytes, whichever evicts first — a client whose
//!   base cursor fell out of the window gets a typed `Reset`;
//! - live fanout: a [`SUBSCRIBER_QUEUE_FRAMES`]-deep broadcast ring; a
//!   subscriber that falls behind is resynchronized, never allowed to stall
//!   ingestion;
//! - snapshot delivery: paged under [`MAX_SNAPSHOT_PART_BYTES`] per part and
//!   [`MAX_SNAPSHOT_PARTS`] parts, installed atomically by the client.
//!
//! The reducer never reads a clock; the publisher supplies the host clock
//! sample (the CLI owns host clocks) on every applied event so terminal
//! receipt can be timestamped without inventing producer facts.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio_tungstenite::tungstenite::Utf8Bytes;

use aiperf_core::protocol::runner_v2::event::RunEventV2;
use aiperf_core::protocol::sweep_run_event::{
    SweepCellConvergenceV2, SweepCooldownScopeV2, SweepEventV2, SweepLifecyclePhaseV2,
    SweepObjectiveDirectionV2, SweepParameterValueV2, SweepRunChildV2, SweepRunDispositionV2,
    SweepRunMetricsV2, SweepStoreProvenanceV2, decode_sweep_event,
};
use aiperf_results::live_view::bounds::{
    MAX_RETAINED_REVISIONS, MAX_SNAPSHOT_PART_BYTES, MAX_SNAPSHOT_PARTS,
};
use aiperf_results::live_view::diff::{DiffBatch, DiffOp};
use aiperf_results::live_view::envelope::{
    DiffFrame, LiveFrame, ResetFrame, SnapshotBegin, SnapshotEnd, SnapshotPart, SnapshotPayload,
};
use aiperf_results::live_view::error::LiveViewError;
use aiperf_results::live_view::identity::{LiveIdentity, SubjectKind};
use aiperf_results::live_view::reducer::Reducer;
use aiperf_results::live_view::schema::LIVE_VIEW_SCHEMA;
use aiperf_results::live_view::sweep::{
    BestTrial, BoundarySummary, HostObservedBest, Objective, ObjectiveDirection, PlannerVerdict,
    SlaFilter, SweepMeta, SweepObservation, SweepPhase, SweepReducer, SweepRunOutcome, SweepSource,
    SweepSpec, SweepView,
};
use aiperf_results::live_view::value::{DecimalI64, DecimalU64};
use aiperf_results::live_view::view::RunView;

/// Live-fanout ring depth per projection, in frames.
///
/// A subscriber that falls more than this many frames behind receives a typed
/// reset instead of backpressuring the reducer. With the contract's
/// [`aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES`] frame budget the ring holds at most
/// `32 * 256 KiB` of encoded updates in total (the ring is shared, not
/// per-subscriber).
const SUBSCRIBER_QUEUE_FRAMES: usize = 32;

/// Byte cap on the retained diff window, alongside the revision-count cap
/// [`MAX_RETAINED_REVISIONS`]. Both are eviction triggers; the retained window
/// stays a contiguous chain ending at the current revision.
const MAX_RETAINED_DIFF_BYTES: usize = 8 * 1024 * 1024;

/// Headroom left under [`MAX_SNAPSHOT_PART_BYTES`] when packing one snapshot
/// part, covering the constant `SnapshotPart`/`LiveFrame` envelope wrapped
/// around the measured `RunView`. Setting a measured part's `lossy` flag
/// afterwards only shrinks it (`true` encodes one byte shorter than `false`),
/// so that needs no headroom. Every per-entry contribution is charged as an
/// upper bound on its encoded size (see [`encoded_entry_len`]), so this margin
/// does not need to absorb escaping or punctuation. The final encode of every
/// part is verified against the real budget, so a packing underestimate fails
/// closed instead of emitting an oversized frame.
pub(super) const SNAPSHOT_PACK_MARGIN_BYTES: usize = 1024;

/// Shared content budget for a snapshot part and the canonical run-diff view.
/// Both use [`MAX_SNAPSHOT_PART_BYTES`], which is also the run diff frame cap.
const SNAPSHOT_CONTENT_BUDGET_BYTES: usize = MAX_SNAPSHOT_PART_BYTES - SNAPSHOT_PACK_MARGIN_BYTES;

/// One encoded frame ready to fan out: the canonical wire bytes plus the
/// cursor bookkeeping retained-replay and reset handling need.
///
/// The body is a shared, already-UTF-8 handle: a fan-out to N subscribers
/// clones the handle, not the frame body, and the socket write takes it
/// without re-validating or copying it.
pub(super) struct Prepared {
    /// The encoded [`LiveFrame`].
    pub(super) wire: Utf8Bytes,
    /// For a diff, the exact base cursor it applies from.
    pub(super) base_cursor: u64,
    /// The projection revision after this frame.
    pub(super) cursor: u64,
    /// Whether this frame is a reset (subscribers close and resnapshot).
    pub(super) is_reset: bool,
}

/// The view a base-less bootstrap cuts, typed by the projection's subject so
/// the frame builder can emit the matching [`SnapshotPayload`].
#[allow(clippy::large_enum_variant)]
pub(super) enum SubjectView {
    /// One benchmark run's view.
    Run(RunView),
    /// One sweep's view.
    Sweep(SweepView),
}

/// What a joining subscriber with base cursor `base` is owed.
///
/// The bootstrap variant carries a whole subject view beside the receiver, so
/// the variants differ in size; the enum is short-lived (constructed once per
/// join and matched immediately), so the difference costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub(super) enum Resume {
    /// Bootstrap from a fresh snapshot cut, plus the receiver queued before
    /// the cut was captured so no concurrent update is missed.
    Bootstrap {
        receiver: tokio::sync::broadcast::Receiver<Arc<Prepared>>,
        view: SubjectView,
    },
    /// The client already holds exactly the current revision; join live.
    LiveOnly {
        receiver: tokio::sync::broadcast::Receiver<Arc<Prepared>>,
    },
    /// Replay the retained diff chain from `base` forward, then live frames.
    Replay {
        receiver: tokio::sync::broadcast::Receiver<Arc<Prepared>>,
        frames: Vec<Arc<Prepared>>,
    },
    /// The cursor cannot be served; the client must discard and resnapshot.
    Reset(aiperf_results::live_view::cursor::ResyncReason),
}

/// One projection's publisher state: the subject's reducer, the retained
/// window, and the fanout ring.
pub(super) struct Shared {
    identity: LiveIdentity,
    state: Mutex<ProjectionState>,
    broadcast: tokio::sync::broadcast::Sender<Arc<Prepared>>,
    /// The ordered `aiperf_info` labels the Prometheus exposition carries.
    /// Empty on a sweep projection, which has no run identity to describe.
    info_labels: crate::live::web::prometheus::InfoLabels,
}

struct ProjectionState {
    reducer: Reducer,
    /// The view content as of the last published frame.
    published: RunView,
    /// The retained diff window: a contiguous chain
    /// (`retained[i].cursor == retained[i + 1].base_cursor`) ending at the
    /// current revision, for cursor resume.
    retained: VecDeque<Arc<Prepared>>,
    retained_bytes: usize,
    /// The highest upstream sequence any callback has carried, used to fold a
    /// received terminal without fabricating a sequence the observation
    /// contract does not hand us (`ObservedTerminal` carries outcome only).
    last_sequence: u64,
    /// Complete reliable profiling table, sealed by its own event sequence.
    /// Kept separately so later all-phase heartbeats cannot overwrite the cut.
    final_profiling_rows: Option<Vec<aiperf_results::live_view::view::MetricRow>>,
    /// The sweep subject's reducer: present exactly when the served identity
    /// is a sweep. A sweep projection never touches the run fields above —
    /// they stay constructed so the run path is one code path, never a
    /// special case — and a run projection never constructs this.
    sweep: Option<SweepReducer>,
}

impl Shared {
    /// A projection for `identity`, serving the subject the identity names: a
    /// run identity folds protocol-v2 events into a run reducer; a sweep
    /// identity folds controller observations into a sweep reducer.
    pub(super) fn new(
        identity: LiveIdentity,
        info_labels: crate::live::web::prometheus::InfoLabels,
    ) -> Self {
        let (broadcast, _) = tokio::sync::broadcast::channel(SUBSCRIBER_QUEUE_FRAMES);
        Self {
            state: Mutex::new(ProjectionState {
                reducer: Reducer::new(identity.clone()),
                published: RunView::new(identity.clone()),
                retained: VecDeque::new(),
                retained_bytes: 0,
                last_sequence: 0,
                final_profiling_rows: None,
                sweep: (identity.subject == SubjectKind::Sweep)
                    .then(|| SweepReducer::new(identity.clone())),
            }),
            broadcast,
            identity,
            info_labels,
        }
    }

    /// The ordered `aiperf_info` labels of the served run.
    pub(super) fn info_labels(&self) -> &crate::live::web::prometheus::InfoLabels {
        &self.info_labels
    }

    /// The identity this projection serves.
    pub(super) fn identity(&self) -> &LiveIdentity {
        &self.identity
    }

    pub(super) fn subscriber_count(&self) -> usize {
        self.broadcast.receiver_count()
    }

    pub(super) fn subscribe_changes(&self) -> tokio::sync::broadcast::Receiver<Arc<Prepared>> {
        self.broadcast.subscribe()
    }

    /// Complete run-scope metric rows, excluding phase rows that would collide
    /// with the run's metric names. Live rows come from the reducer rather than
    /// the last published cut, which can omit oversized rows.
    ///
    /// A sealed profiling table becomes authoritative only after host
    /// finalization. Otherwise return the current explicitly live rows. The
    /// finality flag and complete table are captured under the same lock.
    pub(super) fn run_metric_snapshot(
        &self,
    ) -> (bool, Vec<aiperf_results::live_view::view::MetricRow>) {
        let state = self.lock();
        let view = state.reducer.view();
        if matches!(
            view.run.terminal,
            aiperf_results::live_view::view::TerminalState::Finalized { .. }
        ) && let Some(rows) = &state.final_profiling_rows
        {
            return (true, rows.clone());
        }
        (
            false,
            view.metrics
                .values()
                .filter(|row| row.scope == aiperf_results::live_view::view::MetricScope::Run)
                .cloned()
                .collect(),
        )
    }

    /// The retained host clock and complete phase rows from one reducer cut.
    ///
    /// Controller adapters read these rather than a paged snapshot: snapshot
    /// paging may omit rows under its frame budget, and an adapter response
    /// carries no loss signal.
    pub(super) fn run_phase_snapshot(
        &self,
    ) -> (Option<i64>, Vec<aiperf_results::live_view::view::PhaseRow>) {
        let state = self.lock();
        let view = state.reducer.view();
        (
            view.run.host_clock_ns.map(|clock| clock.0),
            view.phases.values().cloned().collect(),
        )
    }

    fn lock(&self) -> MutexGuard<'_, ProjectionState> {
        // A poisoned mutex means a panicked publisher; observation is a
        // side-channel, so recover the state rather than taking the reader
        // thread down with it.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Install a direct hostile run view for boundary tests, bypassing reducer
    /// sanitation so the production snapshot/refusal path must handle it.
    #[cfg(all(test, unix, feature = "distributed"))]
    pub(super) fn replace_run_view_for_test(&self, view: RunView) {
        let mut state = self.lock();
        *state.reducer.view_mut() = view;
    }

    /// Install a direct hostile view for boundary tests, bypassing reducer
    /// sanitation so the production snapshot/refusal path must handle it.
    #[cfg(feature = "test-util")]
    #[expect(
        clippy::panic,
        reason = "test-util fixture: installing a sweep view on a run projection is a broken test setup"
    )]
    pub(super) fn replace_sweep_view_for_test(&self, view: SweepView) {
        let mut state = self.lock();
        let Some(sweep) = state.sweep.as_mut() else {
            panic!("a hostile sweep view requires a sweep projection");
        };
        *sweep.view_mut() = view;
    }

    /// Folds one validated event and publishes the canonical encoded diff.
    ///
    /// Never blocks on I/O and never panics: a reducer refusal marks the
    /// projection lossy instead of failing the run.
    pub(super) fn apply_event(&self, event: &RunEventV2) {
        // Warnings are emitted AFTER the lock is released: a blocked sink
        // must not hold the projection mutex (the reader's terminal
        // observation takes it on the same path).
        let warning: Option<String>;
        {
            let mut state = self.lock();
            if state.sweep.is_some() {
                // A sweep projection folds controller observations; a run
                // event reaching it is a wiring error — dropped, never folded
                // into the unused run reducer where it would claim coverage
                // the sweep did not observe.
                warning =
                    Some("a run event reached a sweep live projection; dropping it".to_owned());
            } else if matches!(event, RunEventV2::LiveMetrics(table)
                if table.profiling_final_sequence.is_some()
                    && (!table.is_final_profiling_cut()
                        || table.sequence <= state.last_sequence
                        || state.final_profiling_rows.is_some()
                        || matches!(state.reducer.view().run.terminal,
                            aiperf_results::live_view::view::TerminalState::Finalized { .. })))
            {
                state.reducer.mark_lossy();
                warning = Some(
                    "invalid or replayed final profiling metric seal; dropping table".to_owned(),
                );
            } else {
                state.last_sequence = state.last_sequence.max(event.sequence());
                state.reducer.note_host_clock(host_clock_ns());
                if let Err(error) = state.reducer.apply(event) {
                    // A refused observation (contradictory phase identity, a
                    // bounded section overflowing) is coverage loss, not a
                    // run failure.
                    state.reducer.mark_lossy();
                    warning = Some(format!("live view reducer refused an observation: {error}"));
                } else {
                    if let RunEventV2::LiveMetrics(table) = event
                        && table.is_final_profiling_cut()
                    {
                        // Select only this sealed table's tags: reducer rows
                        // absent from the final table belong to earlier cuts.
                        state.final_profiling_rows = Some(
                            table
                                .metrics
                                .iter()
                                .filter_map(|metric| {
                                    state.reducer.view().metrics.get(&metric.tag).cloned()
                                })
                                .collect(),
                        );
                    }
                    warning = self.publish_locked(&mut state);
                }
            }
        }
        if let Some(message) = warning {
            tracing::warn!(%message);
        }
    }

    /// Marks the projection as having lost observations. The flag rides the
    /// next published diff (the reducer deliberately does not spend a revision
    /// on it) and every fresh snapshot.
    pub(super) fn mark_lossy(&self) {
        let mut state = self.lock();
        if state.sweep.is_some() {
            // The sweep observation vocabulary has no loss marker the reducer
            // accepts; say so rather than silently claiming completeness.
            tracing::warn!(
                "observation loss reached a sweep live projection, which cannot mark it"
            );
            return;
        }
        state.reducer.mark_lossy();
    }

    /// Records the host-validated outcome and publishes it.
    pub(super) fn finalize(&self, success: bool) {
        let warning = {
            let mut state = self.lock();
            if state.sweep.is_some() {
                // A run's verified outcome is not a sweep fact; the
                // controller's own `Finished` observation is the sweep's
                // terminal.
                Some("a run finalize reached a sweep live projection; dropping it".to_owned())
            } else {
                state.reducer.note_host_clock(host_clock_ns());
                state.reducer.finalize(success);
                self.publish_locked(&mut state)
            }
        };
        if let Some(message) = warning {
            tracing::warn!(%message);
        }
    }

    /// Folds one controller sweep observation and, when the revision
    /// advanced, broadcasts the fresh snapshot frames as the live update.
    ///
    /// The sweep subject has no diff chain: every live update is the complete
    /// atomic snapshot cut a fresh bootstrap would serve, encoded by the same
    /// [`super::sweep_snapshot_frames`] the snapshot routes use. An
    /// observation reaching a run projection is a wiring error and is
    /// dropped; an encoding failure is coverage loss, never a panic.
    pub(super) fn apply_sweep_observation(&self, observation: &SweepObservation) {
        let mut state = self.lock();
        let Some(sweep) = &mut state.sweep else {
            tracing::warn!("a sweep observation reached a run live projection; dropping it");
            return;
        };
        let base = sweep.revision();
        sweep.apply(observation);
        let cursor = sweep.revision();
        if cursor == base {
            return;
        }
        let frames = match super::sweep_snapshot_frames(&self.identity, sweep.view()) {
            Ok(frames) => frames,
            Err(error) => {
                tracing::warn!(
                    error = super::bounded_snapshot_detail(&error),
                    "the sweep live view snapshot could not be encoded"
                );
                // The reducer has already advanced, so an existing subscriber
                // cannot install this cut. Refuse and close it explicitly rather
                // than leaving it connected to a stale view.
                if let Ok(bytes) = super::snapshot_unavailable_refusal(&error).encode() {
                    let _ = self.broadcast.send(Arc::new(Prepared {
                        wire: Utf8Bytes::from(String::from_utf8_lossy(&bytes).into_owned()),
                        base_cursor: base,
                        cursor,
                        is_reset: true,
                    }));
                }
                return;
            }
        };
        for wire in frames {
            // Lagging receivers miss the update and are resynchronized by
            // their connection task; the send itself never blocks.
            let _ = self.broadcast.send(Arc::new(Prepared {
                wire: Utf8Bytes::from(wire),
                base_cursor: base,
                cursor,
                is_reset: false,
            }));
        }
    }

    /// Whether a decoded `SweepTerminal` actually reached the projection.
    /// Producer intent, queue capacity, and drain survival are separate facts;
    /// listener retention starts only when this is true after ingest drains.
    pub(super) fn sweep_finished(&self) -> bool {
        self.lock()
            .sweep
            .as_ref()
            .is_some_and(|sweep| sweep.view().finished)
    }

    /// The highest upstream sequence folded so far.
    ///
    /// Test-only: the terminal fold carries the terminal's own producer
    /// sequence, so only tests read this accessor.
    #[cfg(test)]
    pub(super) fn last_sequence(&self) -> u64 {
        self.lock().last_sequence
    }

    /// Captures a fresh snapshot cut for a base-less subscriber, with the
    /// receiver subscribed under the same lock so no later frame is missed.
    pub(super) fn bootstrap(
        &self,
    ) -> (tokio::sync::broadcast::Receiver<Arc<Prepared>>, SubjectView) {
        let state = self.lock();
        let receiver = self.broadcast.subscribe();
        let view = match &state.sweep {
            Some(sweep) => SubjectView::Sweep(sweep.view().clone()),
            None => SubjectView::Run(state.reducer.view().clone()),
        };
        (receiver, view)
    }

    /// Captures a bootstrap plan for a new subscriber.
    ///
    /// Subscribing and cutting happen under the same lock, so a frame
    /// published between the two cannot be missed: it lands in the receiver's
    /// queue.
    pub(super) fn subscribe(&self, base: Option<u64>) -> Resume {
        let Some(base) = base else {
            let (receiver, view) = self.bootstrap();
            return Resume::Bootstrap { receiver, view };
        };
        let state = self.lock();
        let receiver = self.broadcast.subscribe();
        if let Some(sweep) = &state.sweep {
            // A sweep has no retained diff chain: a base-less join bootstraps
            // from a fresh cut (`bootstrap`), a base exactly at the current
            // revision joins live (the next observation arrives as a fresh
            // snapshot), and anything else is a typed reset — never a replay.
            let current = sweep.revision();
            if base == current {
                return Resume::LiveOnly { receiver };
            }
            if base > current {
                return Resume::Reset(aiperf_results::live_view::cursor::ResyncReason::CursorAhead);
            }
            return Resume::Reset(aiperf_results::live_view::cursor::ResyncReason::CursorExpired);
        }
        let current = state.reducer.revision();
        if base == current {
            return Resume::LiveOnly { receiver };
        }
        if base > current {
            return Resume::Reset(aiperf_results::live_view::cursor::ResyncReason::CursorAhead);
        }
        let oldest_base = state.retained.front().map(|frame| frame.base_cursor);
        match oldest_base {
            Some(oldest_base) if base >= oldest_base => {
                let frames: Vec<Arc<Prepared>> = state
                    .retained
                    .iter()
                    .filter(|frame| frame.base_cursor >= base)
                    .cloned()
                    .collect();
                debug_assert!(
                    frames
                        .windows(2)
                        .all(|pair| pair[0].cursor == pair[1].base_cursor),
                    "the retained diff window is a contiguous cursor chain"
                );
                Resume::Replay { receiver, frames }
            }
            _ => Resume::Reset(aiperf_results::live_view::cursor::ResyncReason::CursorExpired),
        }
    }

    /// Computes, encodes, retains, and broadcasts the diff between the
    /// published view and the canonical degraded view derived from the reducer,
    /// when the revision advanced, then advances the published view by that
    /// same diff. Runs entirely under the projection lock: bounded CPU only,
    /// never a socket write.
    fn publish_locked(&self, state: &mut ProjectionState) -> Option<String> {
        let base = state.published.revision.get();
        let cursor = state.reducer.revision();
        if cursor == base {
            return None;
        }
        let prepared = diff_base_view(state.reducer.view(), &state.published).and_then(|next| {
            if state
                .published
                .series
                .keys()
                .any(|tag| !next.series.contains_key(tag))
            {
                // The diff vocabulary has no series-removal operation. A row
                // that became oversized after publication needs one resnapshot
                // to remove the client's old value; subsequent diffs then stay
                // on the same degraded base without a repeated reset.
                return Err(LiveViewError::Unrepresentable {
                    detail: "a published series became oversized and requires resnapshot"
                        .to_owned(),
                });
            }
            let frame = diff_frame(&self.identity, &state.published, next.as_ref());
            frame.and_then(|mut frame| {
                if let LiveFrame::Diff(diff) = &frame {
                    diff.batch.validate()?;
                }
                let bytes = frame.encode()?;
                // The encoder emits JSON, so its bytes are UTF-8 by construction.
                // If that ever stops holding, fail closed rather than handing a
                // subscriber a frame that decodes as valid JSON meaning "nothing".
                let wire =
                    Utf8Bytes::try_from(bytes).map_err(|error| LiveViewError::Unrepresentable {
                        detail: format!("encoded frame is not UTF-8: {error}"),
                    })?;
                // The encoded batch is exactly the delta between the published
                // view and the degraded next view, so applying it advances
                // `published` without deep-copying every row the event did not
                // touch. Rows are moved out of the batch, not cloned.
                if let LiveFrame::Diff(diff) = &mut frame {
                    apply_diff_ops(&mut state.published, next.as_ref(), &mut diff.batch.ops);
                }
                state.published.revision = DecimalU64(cursor);
                debug_assert_eq!(
                    &state.published,
                    next.as_ref(),
                    "applying a diff batch must reproduce the degraded next view exactly"
                );
                Ok(Prepared {
                    wire,
                    base_cursor: base,
                    cursor,
                    is_reset: false,
                })
            })
        });
        let prepared = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                // A diff that cannot be encoded inside the frame budget can
                // never resume a client across this revision: reset every
                // subscriber and restart the retained window here. Snapshots
                // (paged, with a far larger total budget) are the recovery.
                // The warning is returned, not logged: the caller emits it
                // after the projection lock is released.
                let warning =
                    format!("live view diff could not be encoded; resetting subscribers: {error}");
                let reset = LiveFrame::Reset(ResetFrame {
                    schema: LIVE_VIEW_SCHEMA.to_owned(),
                    identity: self.identity.clone(),
                    reason: aiperf_results::live_view::cursor::ResyncReason::CursorExpired,
                });
                if let Ok(bytes) = reset.encode()
                    && let Ok(wire) = Utf8Bytes::try_from(bytes)
                {
                    let _ = self.broadcast.send(Arc::new(Prepared {
                        wire,
                        base_cursor: base,
                        cursor,
                        is_reset: true,
                    }));
                }
                state.retained.clear();
                state.retained_bytes = 0;
                state.published = diff_base_view(state.reducer.view(), &state.published)
                    .map(Cow::into_owned)
                    .unwrap_or_else(|_| state.reducer.view().clone());
                return Some(warning);
            }
        };
        let prepared = Arc::new(prepared);
        state.retained_bytes += prepared.wire.len();
        state.retained.push_back(Arc::clone(&prepared));
        while state.retained.len() > MAX_RETAINED_REVISIONS
            || state.retained_bytes > MAX_RETAINED_DIFF_BYTES
        {
            if let Some(evicted) = state.retained.pop_front() {
                state.retained_bytes = state.retained_bytes.saturating_sub(evicted.wire.len());
            }
        }
        // Lagging receivers miss the frame and are resynchronized by their
        // connection task; the send itself never blocks.
        let _ = self.broadcast.send(prepared);
        None
    }
}

/// Frames queued between the local sweep producer and the projection's
/// drain. The drain folds continuously (one reduction per frame), so this
/// bound is only reached by a consumer that has stopped draining; a full or
/// disconnected channel drops the frame instead of ever blocking the sweep
/// loop — the same bounded-transport discipline as the eval frame channel.
pub(super) const SWEEP_FRAME_CHANNEL_CAPACITY: usize = 4096;

/// Why one sweep frame never reached the projection.
///
/// The sweep host has no journal, so there is no repair-class axis: every
/// loss is a typed gap, counted and logged, never reconstructed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SweepFrameDropReason {
    /// The bounded ingest queue was full — the drain stopped keeping up.
    Full,
    /// The drain end is gone (the server is shutting down).
    Disconnected,
    /// The producer's own encode-time validation refused the frame.
    Refused,
    /// The frame exceeded the contract's frame bound at encode.
    Oversized,
    /// A queued frame failed strict decode at the drain.
    Malformed,
    /// A decoded frame carried a fact the projection cannot reduce without
    /// inventing (for example a trial whose cell frame never arrived).
    Untranslatable,
}

/// The transport's drop counters: one cell per drop reason.
#[derive(Debug, Default)]
pub(super) struct SweepFrameDrops {
    full: AtomicU64,
    disconnected: AtomicU64,
    refused: AtomicU64,
    oversized: AtomicU64,
    malformed: AtomicU64,
    untranslatable: AtomicU64,
}

impl SweepFrameDrops {
    pub(super) fn note(&self, reason: SweepFrameDropReason) {
        let cell = match reason {
            SweepFrameDropReason::Full => &self.full,
            SweepFrameDropReason::Disconnected => &self.disconnected,
            SweepFrameDropReason::Refused => &self.refused,
            SweepFrameDropReason::Oversized => &self.oversized,
            SweepFrameDropReason::Malformed => &self.malformed,
            SweepFrameDropReason::Untranslatable => &self.untranslatable,
        };
        cell.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(super) fn snapshot(&self) -> SweepFrameDropCounts {
        let load = |cell: &AtomicU64| cell.load(Ordering::Relaxed);
        SweepFrameDropCounts {
            full: load(&self.full),
            disconnected: load(&self.disconnected),
            refused: load(&self.refused),
            oversized: load(&self.oversized),
            malformed: load(&self.malformed),
            untranslatable: load(&self.untranslatable),
        }
    }
}

/// A read of the sweep transport's drop accounting: how many frames never
/// reached the projection, by reason.
///
/// The counts themselves are test-only — a test proves nothing was lost — but
/// the losses are not invisible in production: every one of the six reasons is
/// logged where it is detected. `Full` and `Disconnected` are logged at
/// `SweepFrameSender::emit` and at the shut-down ingest in
/// `LiveWebServer::emit_sweep_frame`, `Refused`/`Oversized` at the producer's
/// encode, and `Malformed`/`Untranslatable` at the drain. A new reason that
/// counts without logging would make a loss silent, so add its line with its
/// counter.
#[cfg(any(test, feature = "test-util"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SweepFrameDropCounts {
    /// Frames dropped because the bounded queue was full.
    pub full: u64,
    /// Frames dropped because the drain was gone.
    pub disconnected: u64,
    /// Frames the producer reported as refused by the contract's own
    /// validation at encode.
    pub refused: u64,
    /// Frames the producer reported as over the contract's frame bound.
    pub oversized: u64,
    /// Queued frames that failed strict decode at the drain.
    pub malformed: u64,
    /// Decoded frames the projection could not reduce without inventing a
    /// fact.
    pub untranslatable: u64,
}

/// The producer end of the sweep frame channel. Emission never blocks: a
/// full or disconnected queue is a counted observation loss, exactly as a
/// producer-side encode refusal is.
pub(super) struct SweepFrameSender {
    frames: SyncSender<String>,
    drops: Arc<SweepFrameDrops>,
}

impl SweepFrameSender {
    /// Queue one encoded `SweepEventV2` frame, or count and report the drop.
    ///
    /// The two transport reasons are logged here rather than at the counting
    /// site, because this is the only place that knows which of them
    /// happened. A full queue is the condition the bound exists to catch —
    /// the drain stopped keeping up — and a sweep emits a handful of frames
    /// per trial, so a full 4096-frame queue is hundreds of trials of
    /// unprocessed observation: a line each is proportionate, not a flood.
    pub(super) fn emit(&self, frame: String) {
        match self.frames.try_send(frame) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                tracing::warn!(
                    capacity = SWEEP_FRAME_CHANNEL_CAPACITY,
                    "the sweep frame ingest queue is full; the frame is a counted loss"
                );
                self.drops.note(SweepFrameDropReason::Full);
            }
            Err(TrySendError::Disconnected(_)) => {
                tracing::warn!("the sweep frame drain is gone; the frame is a counted loss");
                self.drops.note(SweepFrameDropReason::Disconnected);
            }
        }
    }

    /// The shared drop accounting.
    pub(super) fn drops(&self) -> Arc<SweepFrameDrops> {
        Arc::clone(&self.drops)
    }
}

/// A bounded channel of encoded sweep frames, `capacity` frames deep.
pub(super) fn sweep_frame_channel(capacity: usize) -> (SweepFrameSender, Receiver<String>) {
    let (frames, receiver) = sync_channel(capacity);
    (
        SweepFrameSender {
            frames,
            drops: Arc::new(SweepFrameDrops::default()),
        },
        receiver,
    )
}

/// Spawns the sweep frame drain: one thread decoding every queued frame and
/// folding its observations into the projection in emission order. The drain
/// exits when every sender has dropped. A frame that fails strict decode is
/// a counted gap, never a panic and never a partial fold.
pub(super) fn spawn_sweep_frame_drain(
    shared: Arc<Shared>,
    frames: Receiver<String>,
    drops: Arc<SweepFrameDrops>,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("aiperf-live-sweep-drain".to_owned())
        .spawn(move || {
            // Static sweep startup reaches this thread before the first trial
            // installs the profile signal owner. Block here rather than changing
            // the caller's mask so startup cannot take default SIGINT/SIGTERM death.
            crate::signals::block_shutdown_signals();
            let mut translator = SweepFrameTranslator::new(shared.identity().id.clone(), drops);
            while let Ok(frame) = frames.recv() {
                match decode_sweep_event(frame.as_bytes()) {
                    Ok(event) => {
                        for observation in translator.translate(&event) {
                            shared.apply_sweep_observation(&observation);
                        }
                    }
                    Err(error) => {
                        tracing::warn!(%error, "a queued sweep frame failed strict decode");
                        translator.drops.note(SweepFrameDropReason::Malformed);
                    }
                }
            }
        })
}

/// Reduce a batch of encoded `SweepEventV2` frames into a fresh sweep
/// reducer through the same decode + translate pipeline the live drain runs.
///
/// This is the request-time ingest a re-publisher over stored rows (the
/// results index's cluster sweep fold) drives: the producer encodes the
/// frames, and the serving side never sees the producer's own values — only
/// what the contract decoded and validated, exactly as for the live drain. A
/// frame that fails strict decode is a counted, logged gap, never a partial
/// fold; a decoded frame whose facts cannot be reduced without inventing one
/// is counted by the translator the same way.
#[cfg(feature = "kube")]
pub(crate) fn reduce_sweep_frames(identity: &LiveIdentity, frames: &[String]) -> SweepReducer {
    let mut reducer = SweepReducer::new(identity.clone());
    let drops = Arc::new(SweepFrameDrops::default());
    let mut translator = SweepFrameTranslator::new(identity.id.clone(), drops);
    for frame in frames {
        match decode_sweep_event(frame.as_bytes()) {
            Ok(event) => {
                for observation in translator.translate(&event) {
                    reducer.apply(&observation);
                }
            }
            Err(error) => {
                tracing::warn!(%error, "a produced sweep frame failed strict decode");
            }
        }
    }
    reducer
}

/// The cell facts a `sweep_cell` frame established, so a later `sweep_trial`
/// frame naming the cell by identity can be placed at its plan ordinal.
struct TranslatedCell {
    ordinal: u32,
}

/// The serving-side reduction of decoded `SweepEventV2` frames back into the
/// renderer-neutral [`SweepObservation`] vocabulary.
///
/// The translator holds the sweep's accumulated meta (a `Meta` observation
/// replaces the meta wholesale, so each frame re-states every declared field
/// it has observed) and the declared cells (a trial frame names its cell by
/// the cell's opaque identity, so the ordinal is recalled from the cell
/// frame). Facts the local projection vocabulary has no slot for — a
/// pending or not-run trial, a cell-scoped cooldown, a cell's authoritative
/// wire statistics (the projection computes its own aggregates from the
/// reduced trial rows and never trusts them off the wire) — are not
/// translated; the local producer never emits them. A frame whose facts
/// cannot be reduced without inventing one (a trial whose cell frame never
/// arrived, a cell without its declared label or planned count, a trial
/// without an observed child identity) is a counted untranslatable gap.
struct SweepFrameTranslator {
    meta: SweepMeta,
    cells: HashMap<String, TranslatedCell>,
    drops: Arc<SweepFrameDrops>,
}

impl SweepFrameTranslator {
    fn new(sweep_id: String, drops: Arc<SweepFrameDrops>) -> Self {
        Self {
            meta: SweepMeta::new(sweep_id),
            cells: HashMap::new(),
            drops,
        }
    }

    /// One counted untranslatable gap: a decoded frame carrying a fact the
    /// projection cannot reduce without inventing one. The frame's
    /// observations are dropped rather than guessed at.
    fn gap(&mut self, what: &'static str) {
        tracing::warn!(
            what,
            "a sweep frame could not be reduced without inventing a fact"
        );
        self.drops.note(SweepFrameDropReason::Untranslatable);
    }

    /// The ordinal of the cell a trial frame names, or a counted gap.
    ///
    /// A trial frame names its cell by the cell's opaque identity, so a frame
    /// whose cell frame never arrived has no coordinate the projection can
    /// use. Inventing one would attribute the trial — its per-cell counters
    /// and, through its headline, its measurements — to a cell that never ran
    /// it, so the frame is a gap instead. This is the same rule for an
    /// admission and for a terminal: both name a cell, and neither may be
    /// placed without one.
    fn cell_ordinal(&mut self, cell_id: &str) -> Option<u32> {
        match self.cells.get(cell_id) {
            Some(cell) => Some(cell.ordinal),
            None => {
                self.gap("a trial whose cell frame never arrived");
                None
            }
        }
    }

    /// Reduce one decoded frame to the observations it carries, in
    /// application order.
    fn translate(&mut self, event: &SweepEventV2) -> Vec<SweepObservation> {
        match event {
            SweepEventV2::SweepStarted(started) => {
                self.meta.model = started.model.clone();
                self.meta.total_variations = started.total_variations;
                self.meta.runs_planned = started.runs_planned;
                // A re-publisher declares which stores its fold merged; a host
                // leaves the store absent and the source stays unstated.
                if let Some(store) = started.store {
                    self.meta.source = Some(match store {
                        SweepStoreProvenanceV2::Live => SweepSource::Live,
                        SweepStoreProvenanceV2::Archived => SweepSource::Archived,
                        SweepStoreProvenanceV2::Both => SweepSource::Both,
                    });
                }
                vec![
                    SweepObservation::Meta {
                        meta: Box::new(self.meta.clone()),
                    },
                    SweepObservation::Plan {
                        params: started
                            .parameters
                            .iter()
                            .map(|parameter| parameter.name.clone())
                            .collect(),
                        order: started
                            .execution
                            .ordering
                            .map(|ordering| ordering.as_str().to_owned()),
                        trials_per_cell: started.execution.trials_per_cell,
                    },
                ]
            }
            SweepEventV2::SweepSpec(spec) => vec![SweepObservation::Spec {
                spec: Box::new(SweepSpec {
                    sweep_type: spec.sweep_type.clone(),
                    objectives: spec
                        .objectives
                        .iter()
                        .map(|objective| Objective {
                            tag: objective.tag.clone(),
                            stat: objective.stat.clone(),
                            direction: match objective.direction {
                                SweepObjectiveDirectionV2::Higher => ObjectiveDirection::Higher,
                                SweepObjectiveDirectionV2::Lower => ObjectiveDirection::Lower,
                            },
                        })
                        .collect(),
                    sla_filters: spec
                        .sla_filters
                        .iter()
                        .map(|filter| SlaFilter {
                            tag: filter.tag.clone(),
                            stat: filter.stat.clone(),
                            op: filter.op.clone(),
                            threshold: filter.threshold,
                        })
                        .collect(),
                    stop_kind: spec.stop_kind.clone(),
                }),
            }],
            SweepEventV2::SweepPhase(phase) => {
                self.meta.phase = match phase.phase {
                    SweepLifecyclePhaseV2::Pending => SweepPhase::Pending,
                    SweepLifecyclePhaseV2::Running => SweepPhase::Running,
                    SweepLifecyclePhaseV2::Aggregating => SweepPhase::Aggregating,
                    SweepLifecyclePhaseV2::Succeeded => SweepPhase::Succeeded,
                    SweepLifecyclePhaseV2::Failed => SweepPhase::Failed,
                    SweepLifecyclePhaseV2::PartiallyFailed => SweepPhase::PartiallyFailed,
                    SweepLifecyclePhaseV2::Cancelled => SweepPhase::Cancelled,
                    SweepLifecyclePhaseV2::Archived => SweepPhase::Archived,
                    SweepLifecyclePhaseV2::Unknown => SweepPhase::Unknown,
                };
                // A stamp the frame does not carry stays as previously
                // observed; absence never erases an earlier observation.
                if let Some(started) = phase.started_at_ns {
                    self.meta.started_at_ns = Some(DecimalI64(started));
                }
                if let Some(finished) = phase.finished_at_ns {
                    self.meta.finished_at_ns = Some(DecimalI64(finished));
                }
                let mut observations = vec![SweepObservation::Meta {
                    meta: Box::new(self.meta.clone()),
                }];
                // A terminal phase IS the producer's declaration that the
                // sweep's lifecycle closed: the view's `finished` flag means
                // exactly that declaration, so it follows the phase. This is
                // what lets a re-publisher's store-recorded `archived` close
                // the view — the family has no honest sweep outcome for a
                // store that recorded only the archival, so no
                // `sweep_terminal` can carry it.
                if phase.phase.is_terminal() {
                    observations.push(SweepObservation::Finished);
                }
                observations
            }
            SweepEventV2::SweepCell(cell) => {
                let values: BTreeMap<String, String> = cell
                    .parameters
                    .iter()
                    .map(|assignment| {
                        let rendered = match &assignment.value {
                            SweepParameterValueV2::Int { value } => value.to_string(),
                            SweepParameterValueV2::Float { value } => value.to_string(),
                            SweepParameterValueV2::Bool { value } => value.to_string(),
                            SweepParameterValueV2::Text { value } => value.clone(),
                        };
                        (assignment.name.clone(), rendered)
                    })
                    .collect();
                let (Some(label), Some(trials_planned)) = (cell.label.clone(), cell.trials_planned)
                else {
                    self.gap("a cell without its declared label or planned trial count");
                    return Vec::new();
                };
                self.cells.insert(
                    cell.cell.cell_id.clone(),
                    TranslatedCell {
                        ordinal: cell.cell.ordinal,
                    },
                );
                vec![SweepObservation::Cell {
                    index: cell.cell.ordinal,
                    label,
                    values,
                    trials_planned,
                }]
            }
            SweepEventV2::SweepRun(trial) => {
                let Some(child) = &trial.child else {
                    self.gap("a trial without an observed child identity");
                    return Vec::new();
                };
                let id = match child {
                    SweepRunChildV2::Local { benchmark_id } => benchmark_id.clone(),
                    SweepRunChildV2::Kubernetes { uid, .. } => uid.clone(),
                    // A re-publisher's archived child is the index's own
                    // (job id, epoch) record, and a childless recorded trial
                    // its synthetic row identity: the projection keys the
                    // trial row by exactly that identity, never a minted one.
                    SweepRunChildV2::IndexRecord { job_id, .. } => job_id.clone(),
                    SweepRunChildV2::Recorded { row_id } => row_id.clone(),
                };
                let mut observations = Vec::new();
                match trial.disposition {
                    SweepRunDispositionV2::Admitted {} => {
                        let Some(cell_index) = self.cell_ordinal(&trial.trial.cell_id) else {
                            return Vec::new();
                        };
                        observations.push(SweepObservation::TrialAdmitted {
                            id: id.clone(),
                            cell_index,
                            trial: trial.trial.repetition_index,
                        });
                    }
                    SweepRunDispositionV2::Running {} => {
                        observations.push(SweepObservation::TrialExecuting {
                            id: id.clone(),
                            started_at_ns: trial.started_at_ns,
                        });
                    }
                    SweepRunDispositionV2::CancelRequested {} => {
                        // A request the producer observed after an execution
                        // start carries that start; it is still never a
                        // terminal.
                        if trial.started_at_ns.is_some() {
                            observations.push(SweepObservation::TrialExecuting {
                                id: id.clone(),
                                started_at_ns: trial.started_at_ns,
                            });
                        }
                        observations
                            .push(SweepObservation::TrialCancelRequested { id: id.clone() });
                    }
                    SweepRunDispositionV2::Completed {} => {
                        // The cell resolves before anything is pushed: a
                        // terminal the projection cannot place contributes no
                        // observation at all, not a start without a home.
                        let Some(cell_index) = self.cell_ordinal(&trial.trial.cell_id) else {
                            return Vec::new();
                        };
                        if trial.started_at_ns.is_some() {
                            observations.push(SweepObservation::TrialExecuting {
                                id: id.clone(),
                                started_at_ns: trial.started_at_ns,
                            });
                        }
                        observations.push(SweepObservation::TrialTerminal {
                            id: id.clone(),
                            cell_index,
                            trial: trial.trial.repetition_index,
                            outcome: SweepRunOutcome::Succeeded,
                            ended_at_ns: trial.finished_at_ns,
                        });
                    }
                    SweepRunDispositionV2::Failed {} => {
                        let Some(cell_index) = self.cell_ordinal(&trial.trial.cell_id) else {
                            return Vec::new();
                        };
                        if trial.started_at_ns.is_some() {
                            observations.push(SweepObservation::TrialExecuting {
                                id: id.clone(),
                                started_at_ns: trial.started_at_ns,
                            });
                        }
                        observations.push(SweepObservation::TrialTerminal {
                            id: id.clone(),
                            cell_index,
                            trial: trial.trial.repetition_index,
                            outcome: SweepRunOutcome::Failed,
                            ended_at_ns: trial.finished_at_ns,
                        });
                    }
                    SweepRunDispositionV2::Cancelled {} => {
                        let Some(cell_index) = self.cell_ordinal(&trial.trial.cell_id) else {
                            return Vec::new();
                        };
                        if trial.started_at_ns.is_some() {
                            observations.push(SweepObservation::TrialExecuting {
                                id: id.clone(),
                                started_at_ns: trial.started_at_ns,
                            });
                        }
                        observations.push(SweepObservation::TrialTerminal {
                            id: id.clone(),
                            cell_index,
                            trial: trial.trial.repetition_index,
                            outcome: SweepRunOutcome::Cancelled,
                            ended_at_ns: trial.finished_at_ns,
                        });
                    }
                    // The local projection has no row fact for a
                    // plan-declared, unclassifiable, or never-run trial; the
                    // local producer never emits them.
                    SweepRunDispositionV2::Pending {}
                    | SweepRunDispositionV2::Unknown {}
                    | SweepRunDispositionV2::NotRun { .. } => {}
                }
                // A headline rides the terminal's own frame as observed
                // metrics — or, from a store read, the recorded partial
                // statistics of a trial the store still shows in flight.
                // `unavailable`/`erroneous` need no observation — the view's
                // `summary_pending` already states a missing summary, never a
                // zero-valued success.
                if let Some(SweepRunMetricsV2::Observed { values, .. }) = &trial.metrics {
                    observations.push(SweepObservation::TrialHeadline {
                        id,
                        values: values
                            .iter()
                            .map(|metric| (metric.name.clone(), metric.value))
                            .collect(),
                    });
                }
                observations
            }
            SweepEventV2::SweepCellComplete(complete) => {
                // Only an early convergence maps to the projection's
                // `converged` flag; a cell that reached its ceiling or was
                // stopped by a sweep-level stop has no such row fact.
                match complete.convergence {
                    SweepCellConvergenceV2::Converged => vec![SweepObservation::CellConverged {
                        index: complete.cell.ordinal,
                    }],
                    SweepCellConvergenceV2::CeilingReached | SweepCellConvergenceV2::Stopped => {
                        Vec::new()
                    }
                }
            }
            SweepEventV2::SweepCooldown(cooldown) => match &cooldown.scope {
                // The projection's cooldown fact is the host-global interval
                // only; a cell-scoped cooldown has no row fact.
                SweepCooldownScopeV2::Sweep {} => vec![SweepObservation::Cooldown {
                    seconds: cooldown.duration_ns as f64 / 1e9,
                }],
                SweepCooldownScopeV2::Cell { .. } => Vec::new(),
            },
            SweepEventV2::SweepCooldownEnd(end) => match &end.scope {
                SweepCooldownScopeV2::Sweep {} => vec![SweepObservation::CooldownEnded],
                SweepCooldownScopeV2::Cell { .. } => Vec::new(),
            },
            SweepEventV2::SweepVerdict(verdict) => {
                let mut observations = vec![SweepObservation::Verdict {
                    verdict: Box::new(PlannerVerdict {
                        // A planner that published no recommendation list leaves
                        // the view's list empty; the view never synthesizes one
                        // from trial rows either way.
                        best_trials: verdict
                            .best_trials
                            .as_ref()
                            .map(|trials| {
                                trials
                                    .iter()
                                    .map(|trial| BestTrial {
                                        iteration: trial.iteration,
                                        values: trial
                                            .values
                                            .iter()
                                            .map(|value| (value.name.clone(), value.value.clone()))
                                            .collect(),
                                        objectives: trial
                                            .objectives
                                            .iter()
                                            .map(|objective| {
                                                (objective.name.clone(), objective.value)
                                            })
                                            .collect(),
                                        feasible: trial.feasible,
                                        feasible_count: trial.feasible_count,
                                    })
                                    .collect()
                            })
                            .unwrap_or_default(),
                        best_trials_truncated: verdict.best_trials_truncated.unwrap_or(false),
                        sla_filter_count: verdict.sla_filter_count,
                        stop_kind: verdict.stop_kind.clone(),
                        convergence_reason: verdict.convergence_reason.clone(),
                        iteration_count: verdict.iteration_count,
                        boundary: verdict.boundary.as_ref().map(|boundary| BoundarySummary {
                            swept_dim_path: boundary.swept_dim_path.clone(),
                            feasible_max: boundary.feasible_max,
                            infeasible_min: boundary.infeasible_min,
                            boundary_type: boundary.boundary_type.clone(),
                            binding_constraint: boundary.binding_constraint.clone(),
                        }),
                    }),
                }];
                // The host's own observed best rides beside the planner's
                // verdict as its own fact; it never fills the planner's
                // recommendation list.
                if let Some(best) = &verdict.host_observed_best {
                    observations.push(SweepObservation::HostObservedBest {
                        best: Box::new(HostObservedBest {
                            values: best
                                .values
                                .iter()
                                .map(|value| (value.name.clone(), value.value.clone()))
                                .collect(),
                            objectives: best
                                .objectives
                                .iter()
                                .map(|objective| (objective.name.clone(), objective.value))
                                .collect(),
                        }),
                    });
                }
                observations
            }
            SweepEventV2::SweepTerminal(_) => vec![SweepObservation::Finished],
        }
    }
}

/// The host clock sample the reducer asks its caller for. The CLI owns host
/// clocks; the reducer never reads one itself. A pre-epoch reading clamps to
/// zero rather than failing.
fn host_clock_ns() -> i64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    i64::try_from(nanos).unwrap_or(i64::MAX)
}

/// Computes the keyed diff between two revisions of one view.
///
/// Every section is compared by key: changed or new rows are replaced, rows
/// absent from `next` are removed. Series entries are never removed (the
/// reducer never drops a tag); metric coverage and the omitted-GPU count are
/// singleton replacements, emitted whenever they changed so they cannot go
/// stale across diffs.
///
/// A frame is produced even for a content-identical revision bump: the
/// published cursor chain must stay contiguous so a resumed client's exact
/// base-cursor check keeps holding. (In practice the per-event host clock and
/// upstream coverage always change, so the batch is never empty.)
fn diff_frame(
    identity: &LiveIdentity,
    base: &RunView,
    next: &RunView,
) -> Result<LiveFrame, LiveViewError> {
    let mut ops = Vec::new();
    if base.run != next.run {
        ops.push(DiffOp::ReplaceRun {
            row: Box::new(next.run.clone()),
        });
    }
    if base.records != next.records {
        ops.push(DiffOp::ReplaceRecords {
            row: Box::new(next.records.clone()),
        });
    }
    diff_section(
        &base.phases,
        &next.phases,
        &mut ops,
        |key, row| DiffOp::ReplacePhase {
            key,
            row: Box::new(row),
        },
        |key| DiffOp::RemovePhase { key },
    );
    diff_section(
        &base.metrics,
        &next.metrics,
        &mut ops,
        |key, row| DiffOp::ReplaceMetric {
            key,
            row: Box::new(row),
        },
        |key| DiffOp::RemoveMetric { key },
    );
    for (tag, series) in &next.series {
        if base.series.get(tag) != Some(series) {
            ops.push(DiffOp::ReplaceSeries {
                tag: tag.clone(),
                series: Box::new(series.clone()),
            });
        }
    }
    diff_section(
        &base.workers,
        &next.workers,
        &mut ops,
        |key, row| DiffOp::ReplaceWorker {
            key,
            row: Box::new(row),
        },
        |key| DiffOp::RemoveWorker { key },
    );
    diff_section(
        &base.gpus,
        &next.gpus,
        &mut ops,
        |key, row| DiffOp::ReplaceGpu {
            key,
            row: Box::new(row),
        },
        |key| DiffOp::RemoveGpu { key },
    );
    if base.coverage != next.coverage {
        ops.push(DiffOp::ReplaceCoverage {
            coverage: Box::new(next.coverage.clone()),
        });
    }
    if base.metrics_coverage != next.metrics_coverage {
        ops.push(DiffOp::ReplaceMetricsCoverage {
            coverage: Box::new(next.metrics_coverage.clone()),
        });
    }
    if base.omitted_gpus != next.omitted_gpus {
        ops.push(DiffOp::ReplaceOmittedGpus {
            omitted_gpus: next.omitted_gpus,
        });
    }
    Ok(LiveFrame::Diff(DiffFrame {
        schema: LIVE_VIEW_SCHEMA.to_owned(),
        identity: identity.clone(),
        base_cursor: DecimalU64(base.revision.get()),
        cursor: DecimalU64(next.revision.get()),
        batch: DiffBatch { ops },
    }))
}

fn diff_section<Row: Clone + PartialEq>(
    base: &std::collections::BTreeMap<String, Row>,
    next: &std::collections::BTreeMap<String, Row>,
    ops: &mut Vec<DiffOp>,
    replace: impl Fn(String, Row) -> DiffOp,
    remove: impl Fn(String) -> DiffOp,
) {
    for (key, row) in next {
        if base.get(key) != Some(row) {
            ops.push(replace(key.clone(), row.clone()));
        }
    }
    for key in base.keys() {
        if !next.contains_key(key) {
            ops.push(remove(key.clone()));
        }
    }
}

/// Applies a run diff's operations to `view` in place, moving each row out of
/// the batch rather than cloning it.
///
/// The batch is the delta [`diff_frame`] computed between `view` and `next`,
/// so applying it makes `view` that view without copying the rows the event did
/// not touch. Series entries have no removal operation because the reducer
/// never drops a tag; a view that did drop one (an upstream reseed) is
/// reconciled against `next` here rather than left stale.
fn apply_diff_ops(view: &mut RunView, next: &RunView, ops: &mut Vec<DiffOp>) {
    for op in ops.drain(..) {
        match op {
            DiffOp::ReplaceRun { row } => view.run = *row,
            DiffOp::ReplaceRecords { row } => view.records = *row,
            DiffOp::ReplacePhase { key, row } => {
                view.phases.insert(key, *row);
            }
            DiffOp::RemovePhase { key } => {
                view.phases.remove(&key);
            }
            DiffOp::ReplaceMetric { key, row } => {
                view.metrics.insert(key, *row);
            }
            DiffOp::RemoveMetric { key } => {
                view.metrics.remove(&key);
            }
            DiffOp::ReplaceSeries { tag, series } => {
                view.series.insert(tag, *series);
            }
            DiffOp::ReplaceWorker { key, row } => {
                view.workers.insert(key, *row);
            }
            DiffOp::RemoveWorker { key } => {
                view.workers.remove(&key);
            }
            DiffOp::ReplaceGpu { key, row } => {
                view.gpus.insert(key, *row);
            }
            DiffOp::RemoveGpu { key } => {
                view.gpus.remove(&key);
            }
            DiffOp::ReplaceCoverage { coverage } => view.coverage = *coverage,
            DiffOp::ReplaceMetricsCoverage { coverage } => view.metrics_coverage = *coverage,
            DiffOp::ReplaceOmittedGpus { omitted_gpus } => view.omitted_gpus = omitted_gpus,
            // A run diff never carries a sweep operation: the sweep subject
            // publishes snapshots, not diffs.
            DiffOp::ReplaceSweepCell { .. }
            | DiffOp::RemoveSweepCell { .. }
            | DiffOp::ReplaceSweepRun { .. }
            | DiffOp::RemoveSweepRun { .. }
            | DiffOp::ReplaceSweepPlan { .. }
            | DiffOp::ReplaceSweepMeta { .. }
            | DiffOp::ReplaceSweepSpec { .. }
            | DiffOp::ReplaceSweepVerdict { .. } => {}
        }
    }
    // Every series tag `next` holds has been replaced above, so the only way
    // the two can differ is a tag `view` holds that `next` does not — which no
    // diff operation can express. The length check keeps this O(1) on the path
    // where nothing was dropped.
    //
    // The wire protocol has no series-removal op. `publish_locked` resnapshots
    // when canonical degradation retracts a previously published tag; this
    // retain is the defensive repair for any other future reducer reseed path.
    if view.series.len() != next.series.len() {
        view.series.retain(|tag, _| next.series.contains_key(tag));
    }
}

/// Builds the `snapshot_begin` → `snapshot_part`* → `snapshot_end` frame
/// sequence for one frozen cut of `view`, encoded and bounded.
///
/// The parts compose by the client's rule: keyed sections union in part
/// order, and the singleton facts (run meta, records, coverage, metrics
/// coverage, omitted GPUs) ride the first part, which always exists — even an
/// empty view bootstraps as exactly one part. `snapshot_end` repeats the
/// begin cursor exactly.
///
/// # Errors
///
/// - [`LiveViewError::Oversize`] when the first part still exceeds its byte
///   budget after its degradable singletons (the benchmark id and the stale
///   worker groups) are dropped — for example because of the identity it
///   repeats — or when an encoded frame exceeds its byte budget;
/// - [`LiveViewError::BoundExceeded`] when the cut needs more than
///   [`MAX_SNAPSHOT_PARTS`] parts.
pub(super) fn snapshot_frames(view: &RunView) -> Result<Vec<String>, LiveViewError> {
    let parts = pack_parts(view)?;
    let cursor = view.revision;
    let mut coverage = view.coverage.clone();
    coverage.lossy |= parts.iter().any(|part| part.coverage.lossy);
    let mut frames = Vec::with_capacity(parts.len() + 2);
    let encode_snapshot_frame = |frame: &LiveFrame| -> Result<String, LiveViewError> {
        let text = encode_text(frame)?;
        if text.len() > MAX_SNAPSHOT_PART_BYTES {
            return Err(LiveViewError::Oversize {
                bytes: text.len(),
                limit: MAX_SNAPSHOT_PART_BYTES,
            });
        }
        Ok(text)
    };
    let begin = LiveFrame::SnapshotBegin(SnapshotBegin {
        schema: LIVE_VIEW_SCHEMA.to_owned(),
        identity: view.identity.clone(),
        cursor,
        coverage,
        parts_total: parts.len() as u32,
    });
    frames.push(encode_snapshot_frame(&begin)?);
    for (index, part) in parts.into_iter().enumerate() {
        let frame = LiveFrame::SnapshotPart(SnapshotPart {
            index: index as u32,
            payload: SnapshotPayload::Run {
                view: Box::new(part),
            },
        });
        frames.push(encode_snapshot_frame(&frame)?);
    }
    frames.push(encode_snapshot_frame(&LiveFrame::SnapshotEnd(
        SnapshotEnd { cursor },
    ))?);
    Ok(frames)
}

fn encode_text(frame: &LiveFrame) -> Result<String, LiveViewError> {
    let bytes = frame.encode()?;
    String::from_utf8(bytes).map_err(|error| LiveViewError::Unrepresentable {
        detail: format!("encoded frame is not UTF-8: {error}"),
    })
}

/// Builds the singleton-only first part, omitting unbounded fields that cannot
/// fit together while preserving every bounded fact and marking the loss.
fn degraded_singleton_part(
    view: &RunView,
    content_budget: usize,
) -> Result<RunView, LiveViewError> {
    let mut current = fresh_part(&view.identity, view.revision);
    current.run = view.run.clone();
    current.records = view.records.clone();
    current.metrics_coverage = view.metrics_coverage.clone();
    current.coverage = view.coverage.clone();
    current.omitted_gpus = view.omitted_gpus;

    let mut current_bytes = encoded_len(&current)?;
    while current_bytes > content_budget {
        let benchmark_id_bytes = current
            .run
            .benchmark_id
            .as_ref()
            .map(encoded_len)
            .transpose()?
            .unwrap_or(0);
        let stale_worker_groups_bytes = if current.metrics_coverage.stale_worker_groups.is_empty() {
            0
        } else {
            encoded_len(&current.metrics_coverage.stale_worker_groups)?
        };
        if benchmark_id_bytes == 0 && stale_worker_groups_bytes == 0 {
            return Err(LiveViewError::Oversize {
                bytes: current_bytes,
                limit: content_budget,
            });
        }
        // Only these singleton fields are unbounded. Drop the larger offender
        // first, preserving every bounded fact and the other field when it fits.
        if benchmark_id_bytes >= stale_worker_groups_bytes {
            current.run.benchmark_id = None;
        } else {
            current.metrics_coverage.stale_worker_groups.clear();
        }
        current.coverage.lossy = true;
        current_bytes = encoded_len(&current)?;
    }
    Ok(current)
}

/// Returns the canonical content used as the base and next state for run diffs.
/// The reducer retains complete observations, while the published view applies
/// the same singleton and indivisible-row degradation as a snapshot. Consequently
/// a degraded bootstrap cannot reintroduce an omitted fact on a later event.
///
/// A row already identical in `published` fit the preceding revision's budget.
/// Only new or changed rows need fresh JSON size accounting unless the current
/// fresh-part overhead grew (notably when the decimal revision gains a digit),
/// which revalidates every retained row against the smaller remaining budget.
fn diff_base_view<'a>(
    view: &'a RunView,
    published: &RunView,
) -> Result<Cow<'a, RunView>, LiveViewError> {
    let empty_part_bytes = encoded_len(&fresh_part(&view.identity, view.revision))?;
    let published_empty_part_bytes =
        encoded_len(&fresh_part(&published.identity, published.revision))?;
    let revalidate_retained = empty_part_bytes > published_empty_part_bytes;
    let singleton = degraded_singleton_part(view, SNAPSHOT_CONTENT_BUDGET_BYTES)?;
    let singleton_degraded =
        singleton.run != view.run || singleton.metrics_coverage != view.metrics_coverage;
    if !singleton_degraded
        && !section_has_changed_oversized_row(
            &published.phases,
            &view.phases,
            "phases",
            empty_part_bytes,
            revalidate_retained,
        )?
        && !section_has_changed_oversized_row(
            &published.metrics,
            &view.metrics,
            "metrics",
            empty_part_bytes,
            revalidate_retained,
        )?
        && !section_has_changed_oversized_row(
            &published.series,
            &view.series,
            "series",
            empty_part_bytes,
            revalidate_retained,
        )?
        && !section_has_changed_oversized_row(
            &published.workers,
            &view.workers,
            "workers",
            empty_part_bytes,
            revalidate_retained,
        )?
        && !section_has_changed_oversized_row(
            &published.gpus,
            &view.gpus,
            "gpus",
            empty_part_bytes,
            revalidate_retained,
        )?
    {
        return Ok(Cow::Borrowed(view));
    }

    let mut next = view.clone();
    if singleton_degraded {
        next.run = singleton.run;
        next.metrics_coverage = singleton.metrics_coverage;
        next.coverage.lossy = true;
    }
    let mut keyed_degraded = drop_changed_oversized_rows(
        &published.phases,
        &mut next.phases,
        "phases",
        empty_part_bytes,
        revalidate_retained,
    )?;
    keyed_degraded |= drop_changed_oversized_rows(
        &published.metrics,
        &mut next.metrics,
        "metrics",
        empty_part_bytes,
        revalidate_retained,
    )?;
    keyed_degraded |= drop_changed_oversized_rows(
        &published.series,
        &mut next.series,
        "series",
        empty_part_bytes,
        revalidate_retained,
    )?;
    keyed_degraded |= drop_changed_oversized_rows(
        &published.workers,
        &mut next.workers,
        "workers",
        empty_part_bytes,
        revalidate_retained,
    )?;
    keyed_degraded |= drop_changed_oversized_rows(
        &published.gpus,
        &mut next.gpus,
        "gpus",
        empty_part_bytes,
        revalidate_retained,
    )?;
    next.coverage.lossy |= keyed_degraded;
    Ok(Cow::Owned(next))
}

fn section_has_changed_oversized_row<Row: PartialEq + serde::Serialize>(
    published: &BTreeMap<String, Row>,
    section: &BTreeMap<String, Row>,
    section_name: &str,
    empty_part_bytes: usize,
    revalidate_retained: bool,
) -> Result<bool, LiveViewError> {
    for (key, row) in section {
        if (revalidate_retained || published.get(key) != Some(row))
            && row_exceeds_diff_budget(section_name, key, row, empty_part_bytes)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn drop_changed_oversized_rows<Row: PartialEq + serde::Serialize>(
    published: &BTreeMap<String, Row>,
    section: &mut BTreeMap<String, Row>,
    section_name: &str,
    empty_part_bytes: usize,
    revalidate_retained: bool,
) -> Result<bool, LiveViewError> {
    let previous = std::mem::take(section);
    let mut dropped = false;
    for (key, row) in previous {
        if (revalidate_retained || published.get(&key) != Some(&row))
            && row_exceeds_diff_budget(section_name, &key, &row, empty_part_bytes)?
        {
            dropped = true;
            continue;
        }
        section.insert(key, row);
    }
    Ok(dropped)
}

fn row_exceeds_diff_budget<Row: serde::Serialize>(
    section: &str,
    key: &str,
    row: &Row,
    empty_part_bytes: usize,
) -> Result<bool, LiveViewError> {
    let row_bytes = encoded_entry_len(section, key, row)?;
    Ok(empty_part_bytes + row_bytes > SNAPSHOT_CONTENT_BUDGET_BYTES)
}

/// Pages one view into bounded parts: part 0 carries the singleton facts,
/// keyed rows pack greedily behind it in deterministic (BTreeMap) order. Every
/// charge is an upper bound on the bytes it contributes to the encoded part:
/// the singleton facts and identity are measured by serializing the part
/// itself, and each keyed entry is measured through [`encoded_entry_len`],
/// which accounts for JSON escaping of the key. A row that does not fit beside
/// what the current part holds starts a new part, even when the current part
/// is the singleton-only first part. Only a degradable singleton, or a keyed
/// row that cannot fit even an otherwise empty part, is omitted and marked
/// through `coverage.lossy`; the remaining facts still bootstrap the client.
/// The real frame budget is enforced by the caller (`snapshot_frames`), which
/// encodes every part into the frame it ships.
fn pack_parts(view: &RunView) -> Result<Vec<RunView>, LiveViewError> {
    let content_budget = SNAPSHOT_CONTENT_BUDGET_BYTES;
    let mut parts: Vec<RunView> = Vec::new();
    let mut current = degraded_singleton_part(view, content_budget)?;
    let mut current_bytes = encoded_len(&current)?;

    // Every part after the first starts as this identity-and-revision shell,
    // so a row that cannot fit beside it cannot fit any part.
    let fresh_part_bytes = encoded_len(&fresh_part(&view.identity, view.revision))?;
    macro_rules! pack_section {
        ($field:ident) => {
            for (key, row) in &view.$field {
                let row_bytes = encoded_entry_len(stringify!($field), key, row)?;
                if fresh_part_bytes + row_bytes > content_budget {
                    // Omit only the indivisible row. The snapshot header and
                    // this part both report the loss to the client.
                    current.coverage.lossy = true;
                    continue;
                }
                if current_bytes + row_bytes > content_budget {
                    // The row fits a fresh part, so page rather than omit it;
                    // this also flushes a singleton-only first part.
                    parts.push(std::mem::replace(
                        &mut current,
                        fresh_part(&view.identity, view.revision),
                    ));
                    current_bytes = fresh_part_bytes;
                }
                current_bytes += row_bytes;
                current.$field.insert(key.clone(), row.clone());
            }
        };
    }
    pack_section!(phases);
    pack_section!(metrics);
    pack_section!(series);
    pack_section!(workers);
    pack_section!(gpus);

    parts.push(current);
    if parts.len() > MAX_SNAPSHOT_PARTS as usize {
        return Err(LiveViewError::BoundExceeded {
            bound: "snapshot parts",
        });
    }
    // The parts are encoded into their shipped frames by `snapshot_frames`,
    // which refuses an oversized part there. Re-encoding a clone of every part
    // here would only repeat that check on a second copy of the same bytes.
    Ok(parts)
}

fn fresh_part(identity: &LiveIdentity, revision: DecimalU64) -> RunView {
    let mut part = RunView::new(identity.clone());
    part.revision = revision;
    part
}

/// The encoded byte length of `value`, without materializing the encoding.
///
/// `serde_json::to_writer` produces the same bytes `serde_json::to_vec` would,
/// so a row can be measured for the packing budget without allocating a buffer
/// whose only product is its length.
pub(super) fn encoded_len<T: serde::Serialize + ?Sized>(value: &T) -> Result<usize, LiveViewError> {
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    if let Err(error) = serde_json::to_writer(&mut counter, value) {
        // The counting writer is the normal path. Allocate and track a path
        // only when the value has already proved unrepresentable.
        let mut bytes = Vec::new();
        let mut serializer = serde_json::Serializer::new(&mut bytes);
        let path = match serde_path_to_error::serialize(value, &mut serializer) {
            Ok(()) => "<unknown>".to_owned(),
            Err(path_error) => path_error.path().to_string(),
        };
        const PATH_SEPARATOR: &str = "; at ";
        const MAX_PATH_CHARS: usize = 96;
        let path = aiperf_results::live_view::value::bounded_diagnostic_text_with_limit(
            &path,
            MAX_PATH_CHARS,
        );
        let cause_budget = aiperf_results::live_view::value::DIAGNOSTIC_SUFFIX_CHARS
            - PATH_SEPARATOR.len()
            - path.chars().count();
        let cause = aiperf_results::live_view::value::bounded_diagnostic_text_with_limit(
            &error.to_string(),
            cause_budget,
        );
        return Err(LiveViewError::Unrepresentable {
            // Bound the path first, then give the cause the remaining shared
            // suffix. Short realistic paths preserve their complete metric
            // names; two oversized keys still cannot displace cause or path.
            detail: format!("{cause}{PATH_SEPARATOR}{path}"),
        });
    }
    Ok(counter.0)
}

/// Upper bound on the bytes one keyed map entry adds to an encoded part.
///
/// A `BTreeMap<String, R>` entry encodes as `"<key>":<row>` plus one separating
/// comma for every entry after the first. The key is JSON-escaped (a control
/// character becomes a six-byte `\u00XX` escape and `"`/`\` become two bytes),
/// so the key's raw `len()` is not a bound on its encoded size. Serializing the
/// `(key, row)` pair as a JSON array yields `["<encoded key>",<encoded row>]`,
/// which is exactly the encoded key plus the encoded row plus three punctuation
/// bytes — one byte more than the entry and its separator — so it is a strict
/// upper bound on the entry's contribution to the part.
pub(super) fn encoded_entry_len<K, R>(
    section: &str,
    key: &K,
    row: &R,
) -> Result<usize, LiveViewError>
where
    K: serde::Serialize + ?Sized,
    R: serde::Serialize + ?Sized,
{
    encoded_len(&(key, row)).map_err(|error| {
        let encoded_key = serde_json::to_string(key).unwrap_or_else(|_| "\"<unknown>\"".to_owned());
        let bounded_key = if encoded_key.chars().count() > 256 {
            serde_json::from_str::<String>(&encoded_key)
                .map(|key| aiperf_results::live_view::value::bounded_json_key(&key))
                .unwrap_or_else(|_| "\"<truncated>\"".to_owned())
        } else {
            encoded_key
        };
        match error {
            LiveViewError::Unrepresentable { detail } => LiveViewError::Unrepresentable {
                detail: format!("{section} entry {bounded_key}: {detail}"),
            },
            other => other,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::protocol::runner_v2::event::{
        LiveMetricV2, LiveMetricsV2, PhaseKindV2, PhaseProgressStatsV2, PhaseProgressV2,
        RunEventKindV2, RunStartedV2, SnapshotCoverageV2, SnapshotScopeV2,
    };
    use aiperf_core::protocol::runner_v2::{PROTOCOL_V2, RunOutcomeV2, RunTerminalV2};
    use aiperf_results::live_view::bounds::MAX_DIFF_FRAME_BYTES;
    use aiperf_results::live_view::identity::SubjectKind;

    fn identity() -> LiveIdentity {
        LiveIdentity {
            subject: SubjectKind::Run,
            id: "run-test".to_owned(),
            incarnation: DecimalU64(1),
        }
    }

    fn progress(sequence: u64, completed: u64) -> RunEventV2 {
        RunEventV2::PhaseProgress(PhaseProgressV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::PhaseProgress,
            sequence,
            benchmark_id: "bench".to_owned(),
            phase_index: 0,
            phase_name: "profiling".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: sequence,
            observed_at_ns: 1_700_000_000_000_000_000,
            stats: PhaseProgressStatsV2 {
                requests_completed: completed,
                ..PhaseProgressStatsV2::default()
            },
        })
    }

    fn started_with_oversized_id() -> RunEventV2 {
        RunEventV2::RunStarted(RunStartedV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunStarted,
            sequence: 1,
            benchmark_id: "b".repeat(MAX_SNAPSHOT_PART_BYTES),
            started_at_ns: 123,
        })
    }

    fn oversized_live_metrics(sequence: u64) -> RunEventV2 {
        RunEventV2::LiveMetrics(LiveMetricsV2 {
            profiling_final_sequence: None,
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::LiveMetrics,
            sequence,
            benchmark_id: "b".repeat(MAX_SNAPSHOT_PART_BYTES),
            scope: SnapshotScopeV2::Run,
            revision: sequence,
            observed_at_ns: 1_700_000_000_000_000_000,
            coverage: SnapshotCoverageV2 {
                worker_groups_observed: 1,
                worker_groups_expected: 1,
                stale_worker_groups: vec![7; MAX_SNAPSHOT_PART_BYTES],
            },
            metrics: vec![LiveMetricV2 {
                tag: "\\".repeat(MAX_SNAPSHOT_PART_BYTES),
                header: "oversized".to_owned(),
                unit: "ms".to_owned(),
                avg: Some(1.0),
                min: None,
                max: None,
                p1: None,
                p5: None,
                p10: None,
                p25: None,
                p50: None,
                p75: None,
                p90: None,
                p95: None,
                p99: None,
                std: None,
                count: None,
                sum: None,
                current: None,
            }],
        })
    }

    #[test]
    fn applied_events_publish_contiguous_diffs() {
        let shared = Shared::new(identity(), crate::live::web::prometheus::InfoLabels::new());
        let mut receiver = shared.broadcast.subscribe();
        shared.apply_event(&progress(1, 5));
        shared.apply_event(&progress(2, 9));
        let first = receiver.try_recv().expect("the first diff");
        let second = receiver.try_recv().expect("the second diff");
        assert_eq!((first.base_cursor, first.cursor), (0, 1));
        assert_eq!((second.base_cursor, second.cursor), (1, 2));
        let decoded = LiveFrame::decode(second.wire.as_bytes()).expect("decodes");
        let LiveFrame::Diff(diff) = decoded else {
            panic!("expected a diff frame");
        };
        assert!(diff.batch.ops.iter().any(|op| matches!(
            op,
            DiffOp::ReplacePhase { key, row } if key == "0" && row.stats.requests_completed == 9
        )));
        // Coverage changes on every event, so it always ships in the diff.
        assert!(
            diff.batch
                .ops
                .iter()
                .any(|op| matches!(op, DiffOp::ReplaceCoverage { .. }))
        );
    }

    #[test]
    fn retained_window_replays_and_expires() {
        let shared = Shared::new(identity(), crate::live::web::prometheus::InfoLabels::new());
        for sequence in 1..=4 {
            shared.apply_event(&progress(sequence, sequence));
        }
        // A current cursor joins live without replay.
        assert!(matches!(shared.subscribe(Some(4)), Resume::LiveOnly { .. }));
        // A retained base replays the exact remaining chain.
        let Resume::Replay { frames, .. } = shared.subscribe(Some(2)) else {
            panic!("a retained base replays");
        };
        assert_eq!(frames.len(), 2);
        assert_eq!((frames[0].base_cursor, frames[0].cursor), (2, 3));
        assert_eq!((frames[1].base_cursor, frames[1].cursor), (3, 4));
        // A future cursor and an evicted base are typed resets.
        assert!(matches!(
            shared.subscribe(Some(9)),
            Resume::Reset(aiperf_results::live_view::cursor::ResyncReason::CursorAhead)
        ));
        let expired = Shared::new(identity(), crate::live::web::prometheus::InfoLabels::new());
        for sequence in 1..=(MAX_RETAINED_REVISIONS as u64 + 4) {
            expired.apply_event(&progress(sequence, sequence));
        }
        assert!(matches!(
            expired.subscribe(Some(0)),
            Resume::Reset(aiperf_results::live_view::cursor::ResyncReason::CursorExpired)
        ));
        expired.mark_lossy();
        assert!(expired.lock().reducer.view().coverage.lossy);
    }

    #[test]
    fn snapshot_frames_compose_one_atomic_cut() {
        let shared = Shared::new(identity(), crate::live::web::prometheus::InfoLabels::new());
        shared.apply_event(&progress(1, 5));
        let view = shared.lock().reducer.view().clone();
        let frames = snapshot_frames(&view).expect("the snapshot encodes");
        assert!(frames.len() >= 3);
        let begin = LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes");
        let LiveFrame::SnapshotBegin(begin) = begin else {
            panic!("the first frame opens the snapshot");
        };
        assert_eq!(begin.parts_total as usize + 2, frames.len());
        let end = LiveFrame::decode(frames.last().expect("end").as_bytes()).expect("end decodes");
        let LiveFrame::SnapshotEnd(end) = end else {
            panic!("the last frame closes the snapshot");
        };
        assert_eq!(end.cursor, begin.cursor);
        for frame in &frames[1..frames.len() - 1] {
            let LiveFrame::SnapshotPart(part) =
                LiveFrame::decode(frame.as_bytes()).expect("part decodes")
            else {
                panic!("interior frames are snapshot parts");
            };
            let SnapshotPayload::Run { view } = &part.payload else {
                panic!("a run projection ships run views");
            };
            assert!(view.identity.matches(&identity()));
            // The browser client resyncs on any part whose revision differs
            // from the cut's cursor, so a part stamped from another view would
            // loop every healthy run through resyncs.
            assert_eq!(view.revision, begin.cursor);
        }
    }

    #[test]
    fn snapshot_error_names_the_metric_section_key_and_stat() {
        let mut view = RunView::new(identity());
        view.metrics.insert(
            "request_latency".to_owned(),
            aiperf_results::live_view::view::MetricRow {
                tag: "request_latency".to_owned(),
                header: "Request Latency".to_owned(),
                unit: "ms".to_owned(),
                scope: aiperf_results::live_view::view::MetricScope::Run,
                observed_at_ns: DecimalI64(0),
                avg: Some(f64::NAN),
                min: None,
                max: None,
                p1: None,
                p5: None,
                p10: None,
                p25: None,
                p50: None,
                p75: None,
                p90: None,
                p95: None,
                p99: None,
                std: None,
                count: None,
                sum: None,
                current: None,
            },
        );

        let error = snapshot_frames(&view).expect_err("the direct hostile view must be refused");
        assert!(
            matches!(&error, LiveViewError::Unrepresentable { detail }
                if detail.contains("metrics entry \"request_latency\"")
                    && detail.contains("[1].avg")
                    && detail.contains("view statistics must be finite or absent")
            ),
            "the production snapshot error must name the metric and stat: {error}"
        );
    }

    #[test]
    fn oversized_run_metric_key_keeps_the_typed_refusal_bounded() {
        let oversized = "request_latency.".to_owned() + &"x".repeat(MAX_DIFF_FRAME_BYTES + 1024);
        let mut view = RunView::new(identity());
        view.metrics.insert(
            oversized.clone(),
            aiperf_results::live_view::view::MetricRow {
                tag: oversized.clone(),
                header: "Request Latency".to_owned(),
                unit: "ms".to_owned(),
                scope: aiperf_results::live_view::view::MetricScope::Run,
                observed_at_ns: DecimalI64(0),
                avg: Some(f64::NAN),
                min: None,
                max: None,
                p1: None,
                p5: None,
                p10: None,
                p25: None,
                p50: None,
                p75: None,
                p90: None,
                p95: None,
                p99: None,
                std: None,
                count: None,
                sum: None,
                current: None,
            },
        );

        let error =
            snapshot_frames(&view).expect_err("the direct hostile run view must be refused");
        let detail = crate::live::web::bounded_snapshot_detail(&error);
        assert!(detail.chars().count() <= 256, "{detail}");
        assert!(!detail.contains(&oversized));
        assert!(
            detail.contains("metrics entry")
                && detail.contains(".avg")
                && detail.contains("view statistics must be finite or absent"),
            "the bounded diagnostic must retain the section, stat and cause: {detail}"
        );
        let bytes = crate::live::web::snapshot_unavailable_refusal(&error)
            .encode()
            .expect("the bounded refusal still encodes");
        assert!(bytes.len() <= MAX_DIFF_FRAME_BYTES);
        let LiveFrame::Refusal(refusal) = LiveFrame::decode(&bytes).expect("refusal decodes")
        else {
            panic!("not a refusal");
        };
        assert_eq!(
            refusal.reason,
            aiperf_results::live_view::cursor::ResyncReason::SnapshotUnavailable
        );
        assert!(
            refusal.detail.as_deref().is_some_and(|detail| {
                detail.contains("metrics entry")
                    && detail.contains(".avg")
                    && detail.contains("view statistics must be finite or absent")
            }),
            "the WebSocket refusal must retain the section, stat and cause: {:?}",
            refusal.detail
        );
    }

    #[test]
    fn oversized_sweep_keys_keep_the_stat_path_and_cause() {
        let oversized_trial = "trial.".to_owned() + &"t".repeat(MAX_DIFF_FRAME_BYTES + 1024);
        let oversized_metric =
            "request_latency.".to_owned() + &"m".repeat(MAX_DIFF_FRAME_BYTES + 1024);
        let mut view = SweepView::new(LiveIdentity {
            subject: SubjectKind::Sweep,
            id: "sweep-test".to_owned(),
            incarnation: DecimalU64(1),
        });
        view.trials.insert(
            oversized_trial.clone(),
            aiperf_results::live_view::sweep::SweepRunRow {
                id: oversized_trial.clone(),
                cell_index: 0,
                trial: 0,
                state: aiperf_results::live_view::sweep::SweepRunState::Executing,
                outcome: None,
                started_at_ns: None,
                ended_at_ns: None,
                headline: std::collections::BTreeMap::from([(oversized_metric.clone(), f64::NAN)]),
                summary_pending: false,
                progress_percent: None,
                workers_ready: None,
                workers_total: None,
                model: None,
            },
        );

        let error = super::super::sweep_snapshot_frames(&view.identity, &view)
            .expect_err("the direct hostile sweep view must be refused");
        let detail = crate::live::web::bounded_snapshot_detail(&error);
        assert!(detail.chars().count() <= 256, "{detail}");
        assert!(!detail.contains(&oversized_trial));
        assert!(!detail.contains(&oversized_metric));
        assert!(
            detail.contains(".headline")
                && detail.contains("view statistics must be finite or absent"),
            "nested keys must not displace the stat path or cause: {detail}"
        );

        let bytes = crate::live::web::snapshot_unavailable_refusal(&error)
            .encode()
            .expect("the bounded refusal still encodes");
        let LiveFrame::Refusal(refusal) = LiveFrame::decode(&bytes).expect("refusal decodes")
        else {
            panic!("not a refusal");
        };
        assert!(
            refusal.detail.as_deref().is_some_and(|detail| {
                detail.contains(".headline")
                    && detail.contains("view statistics must be finite or absent")
            }),
            "the sweep refusal must retain the stat path and cause: {:?}",
            refusal.detail
        );
    }

    #[test]
    fn realistic_nested_diagnostic_preserves_the_complete_metric_name() {
        let trial_id = "01234567-89ab-cdef-0123-456789abcdef".to_owned();
        let metric = "output_token_throughput_per_user".to_owned();
        let row = aiperf_results::live_view::sweep::SweepRunRow {
            id: trial_id.clone(),
            cell_index: 0,
            trial: 0,
            state: aiperf_results::live_view::sweep::SweepRunState::Executing,
            outcome: None,
            started_at_ns: None,
            ended_at_ns: None,
            headline: std::collections::BTreeMap::from([(metric.clone(), f64::NAN)]),
            summary_pending: false,
            progress_percent: None,
            workers_ready: None,
            workers_total: None,
            model: None,
        };

        let error = encoded_entry_len("trials", &trial_id, &row)
            .expect_err("the non-finite headline must be refused");
        let detail = crate::live::web::bounded_snapshot_detail(&error);
        assert!(
            detail.contains(&metric) && detail.contains("trials entry"),
            "a realistic diagnostic must not truncate its metric or section: {detail}"
        );
    }

    #[test]
    fn oversized_cell_and_metric_keys_keep_the_stat_path_and_cause() {
        let oversized_cell = "cell.".to_owned() + &"c".repeat(MAX_DIFF_FRAME_BYTES + 1024);
        let oversized_metric =
            "request_latency.".to_owned() + &"m".repeat(MAX_DIFF_FRAME_BYTES + 1024);
        let mut view = SweepView::new(LiveIdentity {
            subject: SubjectKind::Sweep,
            id: "sweep-test".to_owned(),
            incarnation: DecimalU64(1),
        });
        view.cells.insert(
            oversized_cell.clone(),
            aiperf_results::live_view::sweep::CellRow {
                index: 0,
                label: "cell".to_owned(),
                values: std::collections::BTreeMap::new(),
                trials_planned: 0,
                trials_completed: 0,
                trials_failed: 0,
                trials_cancelled: 0,
                authoritative: std::collections::BTreeMap::from([(
                    oversized_metric.clone(),
                    aiperf_results::live_view::sweep::CellStat {
                        value: f64::NAN,
                        cv: None,
                        std: None,
                        n: None,
                    },
                )]),
                provisional: std::collections::BTreeMap::new(),
                converged: false,
            },
        );

        let error = super::super::sweep_snapshot_frames(&view.identity, &view)
            .expect_err("the direct hostile sweep view must be refused");
        let detail = crate::live::web::bounded_snapshot_detail(&error);
        assert!(detail.chars().count() <= 256, "{detail}");
        assert!(!detail.contains(&oversized_cell));
        assert!(!detail.contains(&oversized_metric));
        assert!(
            detail.contains(".value")
                && detail.contains("view statistics must be finite or absent"),
            "nested map paths must not displace the stat path or cause: {detail}"
        );

        let bytes = crate::live::web::snapshot_unavailable_refusal(&error)
            .encode()
            .expect("the bounded refusal still encodes");
        let LiveFrame::Refusal(refusal) = LiveFrame::decode(&bytes).expect("refusal decodes")
        else {
            panic!("not a refusal");
        };
        assert!(
            refusal.detail.as_deref().is_some_and(|detail| {
                detail.contains(".value")
                    && detail.contains("view statistics must be finite or absent")
            }),
            "the nested-map refusal must retain the stat path and cause: {:?}",
            refusal.detail
        );
    }

    #[test]
    fn failing_sweep_update_refuses_existing_subscribers() {
        let mut sweep_identity = identity();
        sweep_identity.subject = SubjectKind::Sweep;
        let shared = Shared::new(
            sweep_identity.clone(),
            crate::live::web::prometheus::InfoLabels::new(),
        );
        let Resume::Bootstrap {
            mut receiver,
            view: SubjectView::Sweep(view),
        } = shared.subscribe(None)
        else {
            panic!("a sweep bootstrap installs a snapshot");
        };
        let bootstrap = crate::live::web::sweep_snapshot_frames(&sweep_identity, &view)
            .expect("the initial snapshot bootstraps");
        assert!(!bootstrap.is_empty());

        let mut oversized_meta = SweepMeta::new("ignored-by-projection".to_owned());
        oversized_meta.model = Some("m".repeat(MAX_SNAPSHOT_PART_BYTES));
        shared.apply_sweep_observation(&SweepObservation::Meta {
            meta: Box::new(oversized_meta),
        });
        let prepared = receiver
            .try_recv()
            .expect("the failed live update must notify the existing subscriber");
        let text = prepared.wire.as_str();
        assert!(
            prepared.is_reset,
            "the refusal must close the subscription: {text}"
        );
        assert_eq!((prepared.base_cursor, prepared.cursor), (0, 1));
        assert!(
            text.contains(r#""reason":"snapshot_unavailable""#),
            "{text}"
        );
        assert!(!text.contains("cursor_expired"), "{text}");
        let LiveFrame::Refusal(refusal) =
            LiveFrame::decode(prepared.wire.as_bytes()).expect("the live-update refusal decodes")
        else {
            panic!("not a refusal: {text}");
        };
        assert_eq!(
            refusal.reason,
            aiperf_results::live_view::cursor::ResyncReason::SnapshotUnavailable
        );
    }

    #[test]
    fn oversized_snapshot_content_degrades_with_lossy_coverage() {
        // Use the production constructor: clearing the singleton fields cannot
        // repair an unbounded identity repeated in the begin and every part.
        let benchmark_id = "b".repeat(MAX_SNAPSHOT_PART_BYTES);
        let production_identity = crate::live::web::run_identity(&benchmark_id);
        let mut view = RunView::new(production_identity.clone());
        view.run.benchmark_id = Some(benchmark_id);
        view.run.started_at_ns = Some(DecimalI64(123));
        view.metrics_coverage.worker_groups_observed = 1;
        view.metrics_coverage.worker_groups_expected = 2;
        view.metrics_coverage.stale_worker_groups = vec![7; MAX_SNAPSHOT_PART_BYTES];
        view.series.insert(
            "kept".to_owned(),
            aiperf_results::live_view::view::Series {
                truncated: true,
                ..Default::default()
            },
        );
        view.series.insert(
            "k".repeat(MAX_SNAPSHOT_PART_BYTES),
            aiperf_results::live_view::view::Series::default(),
        );

        let frames = snapshot_frames(&view).expect("oversized facts degrade instead of refusing");
        assert!(
            frames
                .iter()
                .all(|frame| frame.len() <= MAX_SNAPSHOT_PART_BYTES),
            "snapshot_frames enforces the real encoded byte budget"
        );
        let LiveFrame::SnapshotBegin(begin) =
            LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes")
        else {
            panic!("the first frame opens the snapshot");
        };
        assert!(begin.coverage.lossy);
        assert!(begin.identity.matches(&production_identity));

        let mut saw_kept = false;
        let mut saw_oversized = false;
        let mut saw_lossy_part = false;
        for frame in &frames[1..frames.len() - 1] {
            let LiveFrame::SnapshotPart(part) =
                LiveFrame::decode(frame.as_bytes()).expect("part decodes")
            else {
                panic!("interior frames are snapshot parts");
            };
            let SnapshotPayload::Run { view: part_view } = &part.payload else {
                panic!("a run projection ships run views");
            };
            saw_lossy_part |= part_view.coverage.lossy;
            assert!(part_view.identity.matches(&production_identity));
            saw_kept |= part_view.series.contains_key("kept");
            saw_oversized |= part_view.series.keys().any(|key| key.len() > 1_000);
            if part.index == 0 {
                assert_eq!(part_view.run.benchmark_id, None);
                assert_eq!(part_view.run.started_at_ns, Some(DecimalI64(123)));
                assert_eq!(part_view.metrics_coverage.worker_groups_observed, 1);
                assert_eq!(part_view.metrics_coverage.worker_groups_expected, 2);
                assert!(part_view.metrics_coverage.stale_worker_groups.is_empty());
            }
        }
        assert!(saw_lossy_part);
        assert!(saw_kept);
        assert!(!saw_oversized);
    }

    /// A newline key encodes at about twice its raw length; two such keys that
    /// each fit one part must page across parts rather than overflow one.
    #[test]
    fn escaped_series_keys_page_instead_of_failing_the_snapshot() {
        let mut view = RunView::new(identity());
        for prefix in ["a", "b"] {
            let key = format!("{prefix}{}", "\n".repeat(125_000));
            let encoded = encoded_len(&key).expect("the key encodes");
            assert!(
                encoded >= key.len() + 125_000,
                "the encoded key is roughly double its raw length: {encoded} vs {}",
                key.len()
            );
            view.series
                .insert(key, aiperf_results::live_view::view::Series::default());
        }

        let frames = snapshot_frames(&view).expect("escaped keys page instead of refusing");
        assert!(
            frames
                .iter()
                .all(|frame| frame.len() <= MAX_SNAPSHOT_PART_BYTES),
            "every frame stays inside the real encoded budget"
        );
        // The keys are large but legal, so they page across parts rather than
        // being dropped: the snapshot still bootstraps every series.
        let mut retained = 0;
        let mut saw_lossy = false;
        for frame in &frames[1..frames.len() - 1] {
            let LiveFrame::SnapshotPart(part) =
                LiveFrame::decode(frame.as_bytes()).expect("part decodes")
            else {
                panic!("interior frames are snapshot parts");
            };
            let SnapshotPayload::Run { view: part_view } = &part.payload else {
                panic!("a run projection ships run views");
            };
            saw_lossy |= part_view.coverage.lossy;
            retained += part_view.series.len();
        }
        assert_eq!(
            retained, 2,
            "both escaped keys page rather than being dropped"
        );
        assert!(
            !saw_lossy,
            "the escaped keys fit once charged at encoded size"
        );
    }

    /// A large but legal benchmark id fills the singleton-only first part; a
    /// row that does not fit beside it but fits a fresh part must page into
    /// the next part, not be omitted as indivisible.
    #[test]
    fn row_that_fits_a_fresh_part_pages_past_a_full_singleton_part() {
        let mut view = RunView::new(identity());
        view.run.benchmark_id = Some("b".repeat(250_000));
        let key = "k".repeat(20_000);
        let content_budget = MAX_SNAPSHOT_PART_BYTES - SNAPSHOT_PACK_MARGIN_BYTES;
        let entry_bytes = encoded_entry_len(
            "series",
            &key,
            &aiperf_results::live_view::view::Series::default(),
        )
        .expect("the entry encodes");
        let first_part_bytes = encoded_len(&view).expect("the view encodes");
        assert!(
            first_part_bytes <= content_budget && first_part_bytes + entry_bytes > content_budget,
            "the fixture must fill the first part without degrading it: {first_part_bytes} + {entry_bytes}"
        );
        view.series.insert(
            key.clone(),
            aiperf_results::live_view::view::Series::default(),
        );

        let frames = snapshot_frames(&view).expect("the cut pages");
        assert!(
            frames
                .iter()
                .all(|frame| frame.len() <= MAX_SNAPSHOT_PART_BYTES),
            "every frame stays inside the real encoded budget"
        );
        let LiveFrame::SnapshotBegin(begin) =
            LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes")
        else {
            panic!("the first frame opens the snapshot");
        };
        assert_eq!(begin.parts_total, 2, "the row pages into a second part");
        assert!(!begin.coverage.lossy, "nothing was omitted");
        let mut parts = Vec::new();
        for frame in &frames[1..frames.len() - 1] {
            let LiveFrame::SnapshotPart(part) =
                LiveFrame::decode(frame.as_bytes()).expect("part decodes")
            else {
                panic!("interior frames are snapshot parts");
            };
            let SnapshotPayload::Run { view: part_view } = part.payload else {
                panic!("a run projection ships run views");
            };
            assert!(!part_view.coverage.lossy);
            parts.push(*part_view);
        }
        assert_eq!(parts[0].run.benchmark_id, view.run.benchmark_id);
        assert!(parts[0].series.is_empty());
        assert!(parts[1].series.contains_key(&key));
    }

    #[test]
    fn degraded_bootstrap_and_following_diffs_share_one_bounded_view() {
        let shared = Shared::new(identity(), crate::live::web::prometheus::InfoLabels::new());
        shared.apply_event(&started_with_oversized_id());
        shared.apply_event(&oversized_live_metrics(2));

        let (mut receiver, view) = match shared.subscribe(None) {
            Resume::Bootstrap { receiver, view } => (receiver, view),
            _ => panic!("a base-less join bootstraps"),
        };
        let SubjectView::Run(view) = view else {
            panic!("the run fixture produces a run view");
        };
        let frames = snapshot_frames(&view).expect("the degraded snapshot encodes");
        for frame in &frames {
            LiveFrame::decode(frame.as_bytes()).expect("every snapshot frame is bounded");
        }
        let LiveFrame::SnapshotBegin(begin) =
            LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes")
        else {
            panic!("the first frame opens the snapshot");
        };
        assert!(begin.coverage.lossy);
        for frame in &frames[1..frames.len() - 1] {
            let LiveFrame::SnapshotPart(part) =
                LiveFrame::decode(frame.as_bytes()).expect("part decodes")
            else {
                panic!("interior frames are snapshot parts");
            };
            let SnapshotPayload::Run { view } = &part.payload else {
                panic!("a run snapshot carries run views");
            };
            assert!(view.coverage.lossy);
            assert!(view.series.keys().all(|key| key.len() < 1_000));
            assert!(view.metrics.keys().all(|key| key.len() < 1_000));
            if part.index == 0 {
                assert_eq!(view.run.benchmark_id, None);
                assert!(view.metrics_coverage.stale_worker_groups.is_empty());
            }
        }

        let assert_bounded_diff = |prepared: &Arc<Prepared>| {
            assert!(!prepared.is_reset, "degraded content must not reset again");
            let frame = LiveFrame::decode(prepared.wire.as_bytes()).expect("diff is bounded");
            let LiveFrame::Diff(diff) = frame else {
                panic!("an ordinary publication is a diff");
            };
            for op in &diff.batch.ops {
                match op {
                    DiffOp::ReplaceRun { row } => assert_eq!(row.benchmark_id, None),
                    DiffOp::ReplaceMetricsCoverage { coverage } => {
                        assert!(coverage.stale_worker_groups.is_empty());
                    }
                    DiffOp::ReplaceMetric { key, .. } | DiffOp::ReplaceSeries { tag: key, .. } => {
                        assert!(key.len() < 1_000, "an omitted key returned in a diff");
                    }
                    _ => {}
                }
            }
            assert!(diff.batch.ops.iter().any(|op| matches!(
                op,
                DiffOp::ReplaceCoverage { coverage } if coverage.lossy
            )));
        };

        shared.apply_event(&progress(3, 5));
        let update = receiver.try_recv().expect("the post-bootstrap diff");
        assert_bounded_diff(&update);
        shared.apply_event(&oversized_live_metrics(4));
        let update = receiver
            .try_recv()
            .expect("the repeated oversized publication");
        assert_bounded_diff(&update);
    }

    #[test]
    fn a_snapshot_row_that_only_fits_a_fresh_part_is_paged_not_dropped() {
        let mut view = RunView::new(identity());
        let content_budget = SNAPSHOT_CONTENT_BUDGET_BYTES;
        view.run.benchmark_id = Some(String::new());
        let empty_id_bytes = encoded_len(
            &degraded_singleton_part(&view, content_budget).expect("empty benchmark ID fits"),
        )
        .expect("singleton size");
        view.run.benchmark_id = Some("b".repeat(content_budget - empty_id_bytes));
        assert_eq!(
            encoded_len(&degraded_singleton_part(&view, content_budget).expect("singleton fits"))
                .expect("padded singleton size"),
            content_budget
        );
        view.series.insert(
            "only".to_owned(),
            aiperf_results::live_view::view::Series {
                truncated: true,
                ..Default::default()
            },
        );

        let empty_publication = RunView::new(identity());
        let next = diff_base_view(&view, &empty_publication).expect("the row fits a fresh part");
        assert!(next.series.contains_key("only"));
        let frames = snapshot_frames(&view).expect("the row pages instead of degrading");
        let LiveFrame::SnapshotBegin(begin) =
            LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes")
        else {
            panic!("the first frame opens the snapshot");
        };
        assert!(!begin.coverage.lossy);
        assert_eq!(begin.parts_total, 2);

        let mut assembled = RunView::new(identity());
        assembled.revision = view.revision;
        for frame in &frames[1..frames.len() - 1] {
            let LiveFrame::SnapshotPart(part) =
                LiveFrame::decode(frame.as_bytes()).expect("part decodes")
            else {
                panic!("interior frames are snapshot parts");
            };
            let SnapshotPayload::Run { view: part_view } = &part.payload else {
                panic!("a run snapshot carries run views");
            };
            if part.index == 0 {
                assembled.run = part_view.run.clone();
                assembled.records = part_view.records.clone();
                assembled.coverage = part_view.coverage.clone();
                assembled.metrics_coverage = part_view.metrics_coverage.clone();
                assembled.omitted_gpus = part_view.omitted_gpus;
            }
            assembled.phases.extend(part_view.phases.clone());
            assembled.metrics.extend(part_view.metrics.clone());
            assembled.series.extend(part_view.series.clone());
            assembled.workers.extend(part_view.workers.clone());
            assembled.gpus.extend(part_view.gpus.clone());
        }
        assert_eq!(assembled, view);

        view.series
            .get_mut("only")
            .expect("the published series")
            .truncated = false;
        view.revision = DecimalU64(2);
        view.coverage.last_sequence = Some(DecimalU64(2));
        let next = diff_base_view(&view, &assembled).expect("the changed row remains bounded");
        let frame = diff_frame(&view.identity, &assembled, next.as_ref()).expect("diff constructs");
        let encoded = frame.encode().expect("the following diff is bounded");
        let LiveFrame::Diff(diff) = LiveFrame::decode(&encoded).expect("diff decodes") else {
            panic!("the following frame is a diff");
        };
        assert!(diff.batch.ops.iter().any(|op| matches!(
            op,
            DiffOp::ReplaceSeries { tag, series } if tag == "only" && !series.truncated
        )));
    }

    #[test]
    fn snapshot_and_diff_share_the_fresh_part_overhead_boundary() {
        let mut view = RunView::new(identity());
        let content_budget = SNAPSHOT_CONTENT_BUDGET_BYTES;
        let empty_part_bytes =
            encoded_len(&fresh_part(&view.identity, view.revision)).expect("empty part size");
        let row = aiperf_results::live_view::view::Series::default();
        let empty_key_entry_bytes =
            encoded_entry_len("series", "", &row).expect("empty-key entry size");
        let key_len = content_budget - empty_part_bytes + 1 - empty_key_entry_bytes;
        view.series.insert("k".repeat(key_len), row);
        let (key, row) = view.series.first_key_value().expect("the boundary row");
        let row_bytes = encoded_entry_len("series", key, row).expect("entry size");
        assert_eq!(empty_part_bytes + row_bytes, content_budget + 1);
        assert!(
            row_bytes <= content_budget,
            "fresh-part overhead distinguishes this control"
        );

        let empty_publication = RunView::new(identity());
        let next = diff_base_view(&view, &empty_publication).expect("the row degrades");
        assert!(next.series.is_empty());
        assert!(next.coverage.lossy);

        let frames = snapshot_frames(&view).expect("the same row degrades from the snapshot");
        let LiveFrame::SnapshotBegin(begin) =
            LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes")
        else {
            panic!("the first frame opens the snapshot");
        };
        assert!(begin.coverage.lossy);
        for frame in &frames[1..frames.len() - 1] {
            let LiveFrame::SnapshotPart(part) =
                LiveFrame::decode(frame.as_bytes()).expect("part decodes")
            else {
                panic!("interior frames are snapshot parts");
            };
            let SnapshotPayload::Run { view: part_view } = &part.payload else {
                panic!("a run snapshot carries run views");
            };
            assert!(part_view.series.is_empty());
        }
    }

    #[test]
    fn revision_growth_revalidates_an_unchanged_boundary_row() {
        let mut published = RunView::new(identity());
        published.revision = DecimalU64(9);
        let content_budget = SNAPSHOT_CONTENT_BUDGET_BYTES;
        let empty_part_bytes = encoded_len(&fresh_part(&published.identity, published.revision))
            .expect("revision-nine empty part size");
        let row = aiperf_results::live_view::view::Series::default();
        let empty_key_entry_bytes =
            encoded_entry_len("series", "", &row).expect("empty-key entry size");
        let key_len = content_budget - empty_part_bytes - empty_key_entry_bytes;
        published.series.insert("k".repeat(key_len), row);

        let mut current = published.clone();
        current.revision = DecimalU64(10);
        assert_eq!(
            encoded_len(&fresh_part(&current.identity, current.revision))
                .expect("revision-ten empty part size"),
            empty_part_bytes + 1
        );
        let next = diff_base_view(&current, &published).expect("the unchanged row is revalidated");
        assert!(next.series.is_empty());
        assert!(next.coverage.lossy);

        let frames = snapshot_frames(&current).expect("snapshot uses the same revised budget");
        let LiveFrame::SnapshotBegin(begin) =
            LiveFrame::decode(frames[0].as_bytes()).expect("begin decodes")
        else {
            panic!("the first frame opens the snapshot");
        };
        assert!(begin.coverage.lossy);
        for frame in &frames[1..frames.len() - 1] {
            let LiveFrame::SnapshotPart(part) =
                LiveFrame::decode(frame.as_bytes()).expect("part decodes")
            else {
                panic!("interior frames are snapshot parts");
            };
            let SnapshotPayload::Run { view: part_view } = &part.payload else {
                panic!("a run snapshot carries run views");
            };
            assert!(part_view.series.is_empty());
        }
    }

    #[test]
    fn an_oversized_published_series_retracts_with_exactly_one_reset() {
        let shared = Shared::new(identity(), crate::live::web::prometheus::InfoLabels::new());
        let mut receiver = shared.broadcast.subscribe();
        shared.apply_event(&oversized_live_metrics(1));
        assert!(!receiver.try_recv().expect("initial diff").is_reset);

        // Current series-point bounds cannot grow a real row to the wire limit.
        // Seed its earlier bounded publication to exercise the retraction guard
        // against the reducer's now-oversized row directly.
        let oversized_tag = "\\".repeat(MAX_SNAPSHOT_PART_BYTES);
        shared.lock().published.series.insert(
            oversized_tag.clone(),
            aiperf_results::live_view::view::Series::default(),
        );
        shared.apply_event(&progress(2, 5));
        assert!(receiver.try_recv().expect("retraction reset").is_reset);
        assert!(!shared.lock().published.series.contains_key(&oversized_tag));

        shared.apply_event(&progress(3, 6));
        let update = receiver.try_recv().expect("post-retraction diff");
        assert!(!update.is_reset, "the same omission must not reset twice");
        assert_eq!((update.base_cursor, update.cursor), (2, 3));
    }

    #[test]
    fn terminal_folds_without_a_fabricated_sequence() {
        let shared = Shared::new(identity(), crate::live::web::prometheus::InfoLabels::new());
        shared.apply_event(&progress(1, 5));
        let terminal = RunEventV2::RunTerminal(RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: shared.last_sequence(),
            benchmark_id: Some("bench".to_owned()),
            outcome: RunOutcomeV2::Succeeded,
            success: true,
            report_path: None,
            summary_observation: None,
            stage: None,
            errors: Vec::new(),
            diagnostic_artifacts: Vec::new(),
            run_metadata: Default::default(),
        });
        shared.apply_event(&terminal);
        shared.finalize(true);
        let view = shared.lock().reducer.view().clone();
        assert_eq!(
            view.run.terminal,
            aiperf_results::live_view::view::TerminalState::Finalized { success: true }
        );
        assert_eq!(view.coverage.last_sequence, Some(DecimalU64(1)));
    }
}
