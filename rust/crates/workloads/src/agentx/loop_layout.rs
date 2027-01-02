// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evenly spaced replay lanes on one loop of recorded sessions (AgentPerf v2).
//!
//! Port of the oracle `TrajectorySource` loop mode (`LoopLane`,
//! `_build_loop_trajectories`, `loop_slice_ms`, `loop_ramp_ms`,
//! `_loop_progress_ms`, `in_slice`, `past_slice`, `next_loop_root`). Roots sit
//! end to end on the timeline set by their turn timestamps; each of `N` lanes
//! replays one equal slice of that loop after an unmeasured burn-in, so the
//! lanes together replay every request once. Low concurrencies use a shorter
//! loop of the first sessions (a nested set) so one lane's slice still fits
//! the scenario's longest pass.
//!
//! [`LoopLayout`] is immutable and serializable so it can travel with the lane
//! plan; each lane's advancing position is a separate [`LoopLaneCursor`].
//! Arithmetic follows the oracle's float expression order exactly so lane
//! entries and slice membership are bit-identical.

#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

use crate::agentx::loader::ReconstructedConversation;
use crate::agentx::scenario::LoopRules;
use crate::agentx::trajectory_snapshot::{CanonicalTraceIndex, LaneSnapshot, SnapshotError};

const MILLIS_PER_SECOND: f64 = 1_000.0;
const MILLIS_PER_HOUR: f64 = 3_600_000.0;

/// Why a loop layout cannot be built or restored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopLayoutError {
    /// The dataset has no root conversations to place on the loop.
    EmptyPool,
    /// A root conversation, including its reachable children, has no finite
    /// turn timestamp, so it has no place on the loop.
    UntimedRoot(String),
    /// A loop needs at least one lane.
    ZeroConcurrency,
    /// The selected roots end where they start, so the loop has no length.
    ZeroLengthLoop,
    /// No loop root has a live snapshot at its own start.
    NoLiveRoot,
    /// The canonical source could not be indexed or snapshotted.
    Snapshot(SnapshotError),
    /// A restored layout violates a structural invariant.
    InvalidLayout(&'static str),
}

impl std::fmt::Display for LoopLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyPool => f.write_str("loop has no root sessions to lay out"),
            Self::UntimedRoot(root) => write!(f, "Loop root {root:?} has no turn timestamps."),
            Self::ZeroConcurrency => f.write_str("loop needs a concurrency of at least one lane"),
            Self::ZeroLengthLoop => f.write_str("loop roots span no time, so the loop is empty"),
            Self::NoLiveRoot => f.write_str("no loop root has a live session at its start"),
            Self::Snapshot(error) => error.fmt(f),
            Self::InvalidLayout(reason) => write!(f, "invalid loop layout: {reason}"),
        }
    }
}

impl std::error::Error for LoopLayoutError {}

impl From<SnapshotError> for LoopLayoutError {
    fn from(error: SnapshotError) -> Self {
        Self::Snapshot(error)
    }
}

/// Where one lane starts on the loop (oracle `LoopLane` at construction).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoopLaneEntry {
    /// Loop time this lane starts replaying at, burn-in included.
    pub entry_ms: f64,
    /// Position in the loop of the root this lane starts replaying.
    pub root_index: usize,
    /// Times this lane passed the end of the loop before its first root.
    pub laps: u64,
}

/// One lane's mutable position on the loop (oracle `LoopLane` after
/// construction). Created by [`LoopLayout::cursor`] and advanced by
/// [`LoopLayout::next_root`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopLaneCursor {
    lane: usize,
    entry_ms: f64,
    root_index: usize,
    laps: u64,
}

impl LoopLaneCursor {
    /// Absolute lane index.
    #[must_use]
    pub fn lane(&self) -> usize {
        self.lane
    }

    /// Position in the loop of the root this lane is replaying.
    #[must_use]
    pub fn root_index(&self) -> usize {
        self.root_index
    }

    /// Times this lane has passed the end of the loop.
    #[must_use]
    pub fn laps(&self) -> u64 {
        self.laps
    }
}

/// One root on the loop timeline: its id and the recorded bounds of its tree
/// (root plus every reachable child), in absolute milliseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopRootBounds<'a> {
    /// Root conversation id.
    pub id: &'a str,
    /// Earliest recorded timestamp in the root's tree.
    pub start_ms: f64,
    /// Latest recorded timestamp in the root's tree.
    pub end_ms: f64,
}

/// Immutable loop of root sessions and the lanes spaced along it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, try_from = "LoopLayoutWire")]
pub struct LoopLayout {
    roots: Vec<String>,
    total_roots: usize,
    origin_ms: f64,
    loop_ms: f64,
    burn_in_ms: f64,
    ramp_ms: f64,
    lanes: Vec<LoopLaneEntry>,
}

/// Unchecked wire shape; [`LoopLayout`] deserializes through its invariants.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LoopLayoutWire {
    roots: Vec<String>,
    total_roots: usize,
    origin_ms: f64,
    loop_ms: f64,
    burn_in_ms: f64,
    ramp_ms: f64,
    lanes: Vec<LoopLaneEntry>,
}

impl TryFrom<LoopLayoutWire> for LoopLayout {
    type Error = LoopLayoutError;

    fn try_from(wire: LoopLayoutWire) -> Result<Self, Self::Error> {
        let invalid = LoopLayoutError::InvalidLayout;
        if wire.roots.is_empty() || wire.roots.len() > wire.total_roots {
            return Err(invalid("roots must be a non-empty prefix of the pool"));
        }
        if !(wire.origin_ms.is_finite() && wire.loop_ms.is_finite() && wire.loop_ms > 0.0) {
            return Err(invalid("origin and loop length must be finite, length > 0"));
        }
        if !(wire.burn_in_ms.is_finite()
            && wire.burn_in_ms >= 0.0
            && wire.ramp_ms.is_finite()
            && wire.ramp_ms >= 0.0)
        {
            return Err(invalid("burn-in and ramp must be finite and >= 0"));
        }
        if wire.lanes.is_empty() {
            return Err(LoopLayoutError::ZeroConcurrency);
        }
        if wire.lanes.iter().any(|lane| {
            !(lane.entry_ms.is_finite()
                && lane.entry_ms >= 0.0
                // `rem_euclid` of a tiny negative value rounds up to the length.
                && lane.entry_ms <= wire.loop_ms
                && lane.root_index < wire.roots.len()
                && lane.laps <= 1)
        }) {
            return Err(invalid("lane entry outside the loop"));
        }
        Ok(Self {
            roots: wire.roots,
            total_roots: wire.total_roots,
            origin_ms: wire.origin_ms,
            loop_ms: wire.loop_ms,
            burn_in_ms: wire.burn_in_ms,
            ramp_ms: wire.ramp_ms,
            lanes: wire.lanes,
        })
    }
}

impl LoopLayout {
    /// Lay `concurrency` lanes out on the loop of `conversations`' roots
    /// (oracle `_build_loop_trajectories`).
    ///
    /// Roots (conversations without a parent) are ordered by their recorded
    /// `(start, end)` bounds, root and reachable children included, then by
    /// id. Each `set_hours` entry nominates the shortest prefix whose end is
    /// closest to that many hours; the whole pool is always a candidate. The
    /// longest candidate whose loop gives each lane at most
    /// `longest_pass_seconds` wins, else the shortest candidate. Lane `i`
    /// enters at `(i * slice - burn_in) mod loop`; a lane whose entry falls
    /// after its root's last live turn starts at the next root, wrapping to
    /// the first root with one lap.
    pub fn build(
        conversations: &[ReconstructedConversation],
        rules: &LoopRules,
        concurrency: usize,
    ) -> Result<(Self, Vec<LaneSnapshot>), LoopLayoutError> {
        if concurrency == 0 {
            return Err(LoopLayoutError::ZeroConcurrency);
        }
        let index = CanonicalTraceIndex::build(conversations)?;
        let mut roots = Vec::new();
        for root in conversations
            .iter()
            .filter(|conversation| conversation.parent_conversation_id.is_none())
        {
            let (start_ms, end_ms) = index
                .time_bounds(&root.session_id)?
                .ok_or_else(|| LoopLayoutError::UntimedRoot(root.session_id.clone()))?;
            roots.push(LoopRootBounds {
                id: root.session_id.as_str(),
                start_ms,
                end_ms,
            });
        }
        Self::build_timeline(roots, rules, concurrency, |root, instant_ms| {
            index
                .snapshot_at(root, instant_ms)
                .map_err(LoopLayoutError::from)
        })
    }

    /// Lay `concurrency` lanes out on a loop of timed roots, independent of
    /// how a root's live state at an instant is represented.
    ///
    /// This is the arithmetic of [`Self::build`] over plain root bounds:
    /// `snapshot_at(root, instant_ms)` returns the root's live state at the
    /// absolute recorded instant, or `None` when nothing of the root is live
    /// then. The returned snapshots are in lane order; each is taken at the
    /// lane's entry instant, or at its root's own start when the lane moved
    /// on to the next root. Callers whose engine replays a different root
    /// representation (the graph runtime) supply their own `snapshot_at`.
    pub fn build_timeline<'a, S, E>(
        roots: impl IntoIterator<Item = LoopRootBounds<'a>>,
        rules: &LoopRules,
        concurrency: usize,
        mut snapshot_at: impl FnMut(&str, f64) -> Result<Option<S>, E>,
    ) -> Result<(Self, Vec<S>), E>
    where
        E: From<LoopLayoutError>,
    {
        if concurrency == 0 {
            return Err(LoopLayoutError::ZeroConcurrency.into());
        }
        let mut timed: Vec<((f64, f64), &'a str)> = roots
            .into_iter()
            .map(|root| ((root.start_ms, root.end_ms), root.id))
            .collect();
        // Python tuple order: start, then end, then id (code-point order,
        // which UTF-8 byte order preserves). Bounds are finite.
        timed.sort_by(|((a_start, a_end), a_id), ((b_start, b_end), b_id)| {
            a_start
                .total_cmp(b_start)
                .then(a_end.total_cmp(b_end))
                .then(a_id.cmp(b_id))
        });
        let origin_ms = timed.first().ok_or(LoopLayoutError::EmptyPool)?.0.0;
        let starts: Vec<f64> = timed
            .iter()
            .map(|((start, _), _)| start - origin_ms)
            .collect();
        let ends: Vec<f64> = timed.iter().map(|((_, end), _)| end - origin_ms).collect();

        let mut sizes: Vec<usize> = rules
            .set_hours()
            .iter()
            .map(|hours| closest_end(&ends, hours * MILLIS_PER_HOUR) + 1)
            .collect();
        sizes.push(ends.len());
        let longest_pass_ms = rules.longest_pass_seconds() * MILLIS_PER_SECOND;
        let lanes_f = concurrency as f64;
        let size = sizes
            .iter()
            .copied()
            .filter(|k| ends[k - 1] / lanes_f <= longest_pass_ms)
            .max()
            .or_else(|| sizes.iter().copied().min())
            .ok_or(LoopLayoutError::EmptyPool)?;
        let loop_ms = ends[size - 1];
        if loop_ms <= 0.0 {
            return Err(LoopLayoutError::ZeroLengthLoop.into());
        }
        let roots: Vec<String> = timed[..size]
            .iter()
            .map(|(_, root)| (*root).to_owned())
            .collect();
        let burn_in_ms = rules.burn_in_seconds() * MILLIS_PER_SECOND;
        let slice_ms = loop_ms / lanes_f;

        let mut lanes = Vec::with_capacity(concurrency);
        let mut snapshots = Vec::with_capacity(concurrency);
        for lane in 0..concurrency {
            let entry_ms = (lane as f64 * slice_ms - burn_in_ms).rem_euclid(loop_ms);
            let mut root_index = starts[..size]
                .partition_point(|start| *start <= entry_ms)
                .saturating_sub(1);
            let mut laps = 0;
            let mut snapshot = snapshot_at(&roots[root_index], entry_ms + origin_ms)?;
            // Past the last live turn of a root, so the lane begins at the next
            // one. The oracle loops unbounded; one full pass proves no root is
            // live at its own start.
            let mut steps = 0;
            let snapshot = loop {
                if let Some(snapshot) = snapshot {
                    break snapshot;
                }
                steps += 1;
                if steps > size {
                    return Err(LoopLayoutError::NoLiveRoot.into());
                }
                root_index += 1;
                if root_index == size {
                    root_index = 0;
                    laps = 1;
                }
                snapshot = snapshot_at(&roots[root_index], starts[root_index] + origin_ms)?;
            };
            lanes.push(LoopLaneEntry {
                entry_ms,
                root_index,
                laps,
            });
            snapshots.push(snapshot);
        }
        let layout = Self {
            roots,
            total_roots: ends.len(),
            origin_ms,
            loop_ms,
            burn_in_ms,
            ramp_ms: rules.ramp_seconds() * MILLIS_PER_SECOND,
            lanes,
        };
        tracing::info!(
            roots_used = size,
            roots_total = layout.total_roots,
            loop_hours = loop_ms / MILLIS_PER_HOUR,
            lanes = concurrency,
            slice_minutes = layout.slice_ms() / 60_000.0,
            "Loop: {} of {} roots, {:.1} hours, {} lanes, {:.1} minute slices.",
            size,
            layout.total_roots,
            loop_ms / MILLIS_PER_HOUR,
            concurrency,
            layout.slice_ms() / 60_000.0,
        );
        Ok((layout, snapshots))
    }

    /// Loop time each lane measures (oracle `loop_slice_ms`).
    #[must_use]
    pub fn slice_ms(&self) -> f64 {
        self.loop_ms / self.lanes.len() as f64
    }

    /// Time over which priming requests are spread (oracle `loop_ramp_ms`).
    #[must_use]
    pub fn ramp_ms(&self) -> f64 {
        self.ramp_ms
    }

    /// Unmeasured loop time each lane replays before its slice.
    #[must_use]
    pub fn burn_in_ms(&self) -> f64 {
        self.burn_in_ms
    }

    /// Length of the loop, from the first root's start to the last root's end.
    #[must_use]
    pub fn loop_ms(&self) -> f64 {
        self.loop_ms
    }

    /// Recorded timestamp the loop starts at.
    #[must_use]
    #[cfg(test)]
    pub fn origin_ms(&self) -> f64 {
        self.origin_ms
    }

    /// Roots on the loop, in loop order.
    #[must_use]
    pub fn roots(&self) -> &[String] {
        &self.roots
    }

    /// Number of roots in the dataset, including any beyond the selected set.
    #[must_use]
    pub fn total_roots(&self) -> usize {
        self.total_roots
    }

    /// Initial lane entries in absolute lane order.
    #[must_use]
    pub fn lanes(&self) -> &[LoopLaneEntry] {
        &self.lanes
    }

    /// A fresh cursor at `lane`'s initial position, or `None` past the last lane.
    #[must_use]
    pub fn cursor(&self, lane: usize) -> Option<LoopLaneCursor> {
        self.lanes.get(lane).map(|entry| LoopLaneCursor {
            lane,
            entry_ms: entry.entry_ms,
            root_index: entry.root_index,
            laps: entry.laps,
        })
    }

    /// `lane`'s cursor after `advances` calls to [`Self::next_root`] from its
    /// initial position, or `None` past the last lane or on overflow.
    ///
    /// The runtime counts each lane's loop advances and derives the cursor
    /// from that count, so the position survives the warmup-to-profiling
    /// handoff without a second piece of state.
    #[must_use]
    pub fn cursor_after(&self, lane: usize, advances: u64) -> Option<LoopLaneCursor> {
        let mut cursor = self.cursor(lane)?;
        let len = self.roots.len() as u64;
        let steps = (cursor.root_index as u64).checked_add(advances)?;
        cursor.root_index = usize::try_from(steps % len).ok()?;
        cursor.laps = cursor.laps.checked_add(steps / len)?;
        Some(cursor)
    }

    /// Advance `cursor` to the root after its current one and return that
    /// root, counting a lap when it wraps (oracle `next_loop_root`).
    pub fn next_root(&self, cursor: &mut LoopLaneCursor) -> &str {
        cursor.root_index += 1;
        if cursor.root_index >= self.roots.len() {
            cursor.root_index = 0;
            cursor.laps += 1;
        }
        &self.roots[cursor.root_index]
    }

    /// Whether a request recorded at `timestamp_ms` falls in the cursor lane's
    /// measured slice (oracle `in_slice`).
    ///
    /// Each place on the loop belongs to one slice, so a request cannot be
    /// measured twice at the seam where the loop's end meets its start; the
    /// progress window rules out burn-in and later laps, which reach the same
    /// places when one lane covers the whole loop. A non-finite timestamp has
    /// no place and is never in a slice.
    #[must_use]
    pub fn in_slice(&self, cursor: &LoopLaneCursor, timestamp_ms: f64) -> bool {
        if !timestamp_ms.is_finite() {
            return false;
        }
        let slice_ms = self.slice_ms();
        let place_ms = (timestamp_ms - self.origin_ms).rem_euclid(self.loop_ms);
        // `as` truncates toward zero like Python `int()`; `place_ms >= 0`.
        let slice_index = ((place_ms / slice_ms) as usize).min(self.lanes.len() - 1);
        if slice_index != cursor.lane {
            return false;
        }
        let progress_ms = self.progress_ms(cursor, timestamp_ms);
        self.burn_in_ms - 1.0 <= progress_ms && progress_ms < self.burn_in_ms + slice_ms
    }

    /// Whether a request recorded at `timestamp_ms` is beyond the cursor lane's
    /// slice (oracle `past_slice`).
    #[must_use]
    pub fn past_slice(&self, cursor: &LoopLaneCursor, timestamp_ms: f64) -> bool {
        self.progress_ms(cursor, timestamp_ms) >= self.burn_in_ms + self.slice_ms()
    }

    /// Loop time the lane has replayed since its entry (oracle `_loop_progress_ms`).
    fn progress_ms(&self, cursor: &LoopLaneCursor, timestamp_ms: f64) -> f64 {
        let loop_ms = timestamp_ms - self.origin_ms;
        loop_ms + cursor.laps as f64 * self.loop_ms - cursor.entry_ms
    }
}

/// First index whose end is closest to `target_ms` (Python `min` keeps the
/// first of equal keys).
fn closest_end(ends: &[f64], target_ms: f64) -> usize {
    let mut best = 0;
    for (k, end) in ends.iter().enumerate().skip(1) {
        if (end - target_ms).abs() < (ends[best] - target_ms).abs() {
            best = k;
        }
    }
    best
}
