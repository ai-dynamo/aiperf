// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Per-trace channel state for the async-dataflow executor.
//!
//! A versioned append-only log per channel; writes are linearized by a single
//! monotonic sequence counter (`last_seq`); readers capture per-channel versions and reducers
//! consume them in `(write_seq, writer_node_id)` order. Values are stored as
//! cloned [`ChanVal`]s, never mutated in place.

use crate::graph::reducers::{ChanVal, ReducerError, apply_reducer};
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::graph::model::{ChannelSpec, Count, ReducerName};
use serde_json::Value;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::rc::Rc;
use tokio::sync::Notify;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreError {
    UnknownChannel(String),
    Orphaned {
        channel: String,
        reason: String,
    },
    /// A trace seeded initial state into a channel whose declaration marks it
    /// `unused_output`: a seeded payload contradicts the compiler's claim that
    /// no value consumer exists, so construction fails closed.
    UnusedOutputSeeded {
        channel: String,
    },
    /// A value observer requested a payload that was deliberately elided.
    UnusedOutputRead {
        channel: String,
    },
    Reducer(ReducerError),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::UnknownChannel(c) => write!(f, "unknown channel: {c:?}"),
            StoreError::Orphaned { channel, reason } => {
                write!(f, "channel {channel:?} orphaned: {reason}")
            }
            StoreError::UnusedOutputSeeded { channel } => {
                write!(
                    f,
                    "channel {channel:?} is declared unused_output but the trace seeds it"
                )
            }
            StoreError::UnusedOutputRead { channel } => {
                write!(
                    f,
                    "channel {channel:?} is declared unused_output; payload reads are unsupported"
                )
            }
            StoreError::Reducer(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for StoreError {}

impl From<ReducerError> for StoreError {
    fn from(e: ReducerError) -> Self {
        StoreError::Reducer(e)
    }
}

/// One committed write to a value channel.
#[derive(Debug, Clone)]
struct LogEntry {
    write_seq: i64,
    writer_node_id: String,
    value: ChanVal,
}

/// Canonical reducer-consumption order for two log entries: by `write_seq`, then
/// by `writer_node_id` as a stable tie-break for same-seq concurrent writes.
fn entry_order(a: &LogEntry, b: &LogEntry) -> Ordering {
    a.write_seq
        .cmp(&b.write_seq)
        .then_with(|| a.writer_node_id.cmp(&b.writer_node_id))
}

/// Immutable snapshot of which channel versions count for one firing.
#[derive(Debug, Clone, Default)]
pub struct VersionCapture {
    pub captured_seqs: Vec<i64>,
}

/// Immutable reduced channel owners captured at one firing gate.
pub type ChannelSnapshot = BTreeMap<String, Rc<ChanVal>>;

fn record_value_owner(value: &Rc<ChanVal>, tracker: &mut MemoryTracker) {
    if tracker.enter_local(value) {
        tracker.inline_value("graph.channel.value_owner", value.as_ref());
        value.record_memory(tracker);
    }
}

pub(crate) fn record_snapshot(snapshot: &ChannelSnapshot, tracker: &mut MemoryTracker) {
    record_keys("graph.channel.capture", snapshot, tracker);
    for value in snapshot.values() {
        record_value_owner(value, tracker);
    }
}

fn record_keys<T>(name: &str, map: &BTreeMap<String, T>, tracker: &mut MemoryTracker) {
    tracker.btree(name, map);
    for key in map.keys() {
        tracker.string("graph.channel.map_keys", key);
    }
}

fn record_error(error: &StoreError, tracker: &mut MemoryTracker) {
    match error {
        StoreError::UnknownChannel(value) => tracker.string("graph.channel.error", value),
        StoreError::Orphaned { channel, reason } => {
            tracker.string("graph.channel.error", channel);
            tracker.string("graph.channel.error", reason);
        }
        StoreError::UnusedOutputSeeded { channel } | StoreError::UnusedOutputRead { channel } => {
            tracker.string("graph.channel.error", channel);
        }
        StoreError::Reducer(error) => match error {
            ReducerError::OverwriteConflict(value) | ReducerError::UnknownReducer(value) => {
                tracker.string("graph.channel.error", value)
            }
            ReducerError::NonListMessages { writer_id, got } => {
                tracker.string("graph.channel.error", writer_id);
                tracker.string("graph.channel.error", got);
            }
            ReducerError::InvalidEncodedMessages { .. }
            | ReducerError::InvalidEncodedMessageForms => {}
        },
    }
}

struct StoreInner {
    /// Channel definitions, owned by this per-trace store. Streaming windowed
    /// replay grows this set mid-life via [`VersionedChannelStore::add_channels`]
    /// as new nodes (and therefore new output channels) arrive in a later
    /// window, so it cannot stay a run-wide `Rc`-shared snapshot fixed at
    /// construction.
    specs: BTreeMap<String, ChannelSpec>,
    logs: BTreeMap<String, Vec<LogEntry>>,
    /// Only the latest reduced owner is retained; in-flight captures pin older ones.
    latest: BTreeMap<String, Result<Rc<ChanVal>, StoreError>>,
    arrival_count: BTreeMap<String, i64>,
    producers_remaining: BTreeMap<String, i64>,
    /// Declared producer counts, owned like `specs` for the same reason.
    producers_declared: BTreeMap<String, i64>,
    /// The last committed write sequence number (0 when only init seeds exist).
    last_seq: i64,
    /// One `Notify` per channel; readers park on it and re-check their arrival
    /// count / orphan state on wake. `notify_waiters` wakes all parked readers
    /// of a channel (single-threaded, so a notify can't be lost between a
    /// reader's synchronous check and its `.await`).
    notifiers: BTreeMap<String, Rc<Notify>>,
    orphaned: BTreeMap<String, String>,
    overwrite_writer: BTreeMap<String, String>,
}

/// How a reader parked on a node's input requirements stands, as observed by
/// [`VersionedChannelStore::input_wait`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputWait {
    /// Every requirement is already met.
    Satisfied,
    /// The wait will end in a typed store error (unknown, orphaned or
    /// unsatisfiable channel).
    WillFail,
    /// Parked on the first of these channels, whose count has not been reached
    /// yet; the rest are its later requirements that are also unmet.
    Blocked(Vec<String>),
}

/// Per-trace channel store backed by per-channel append-only logs.
pub struct VersionedChannelStore {
    inner: RefCell<StoreInner>,
}

impl MemoryFootprintSource for VersionedChannelStore {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        let inner = self.inner.borrow();
        record_keys("graph.channel.specs", &inner.specs, tracker);
        record_keys("graph.channel.logs", &inner.logs, tracker);
        for entries in inner.logs.values() {
            tracker.vector("graph.channel.log_entries", entries);
            for entry in entries {
                tracker.string("graph.channel.writer_id", &entry.writer_node_id);
                entry.value.record_memory(tracker);
            }
        }
        record_keys("graph.channel.latest", &inner.latest, tracker);
        for value in inner.latest.values() {
            match value {
                Ok(value) => record_value_owner(value, tracker),
                Err(error) => record_error(error, tracker),
            }
        }
        record_keys("graph.channel.arrival_count", &inner.arrival_count, tracker);
        record_keys(
            "graph.channel.producers_remaining",
            &inner.producers_remaining,
            tracker,
        );
        record_keys(
            "graph.channel.producers_declared",
            &inner.producers_declared,
            tracker,
        );
        record_keys("graph.channel.notifiers", &inner.notifiers, tracker);
        for notify in inner.notifiers.values() {
            if tracker.enter_local(notify) {
                tracker.inline_value("graph.channel.notifier_owner", notify.as_ref());
            }
        }
        record_keys("graph.channel.orphaned", &inner.orphaned, tracker);
        record_keys(
            "graph.channel.overwrite_writer",
            &inner.overwrite_writer,
            tracker,
        );
        for value in inner
            .orphaned
            .values()
            .chain(inner.overwrite_writer.values())
        {
            tracker.string("graph.channel.map_values", value);
        }
    }
}

impl VersionedChannelStore {
    /// Build a per-trace store over the given channel `specs` and
    /// `producers_declared`, cloned once into this store's own owned maps so
    /// they can grow later via [`Self::add_channels`] without disturbing any
    /// other trace's store.
    pub fn new(
        initial: &BTreeMap<String, Value>,
        specs: &BTreeMap<String, ChannelSpec>,
        producers_declared: &BTreeMap<String, i64>,
    ) -> Result<Self, StoreError> {
        let mut logs: BTreeMap<String, Vec<LogEntry>> =
            specs.keys().map(|c| (c.clone(), Vec::new())).collect();
        let arrival_count: BTreeMap<String, i64> = specs.keys().map(|c| (c.clone(), 0)).collect();
        let producers_remaining: BTreeMap<String, i64> = specs
            .keys()
            .map(|c| (c.clone(), *producers_declared.get(c).unwrap_or(&0)))
            .collect();
        let notifiers: BTreeMap<String, Rc<Notify>> = specs
            .keys()
            .map(|c| (c.clone(), Rc::new(Notify::new())))
            .collect();

        // Seed initial state at write_seq 0 (reducer seed; not an arrival).
        for (ch, value) in initial {
            if !specs.contains_key(ch) {
                return Err(StoreError::UnknownChannel(ch.clone()));
            }
            if specs[ch].unused_output {
                return Err(StoreError::UnusedOutputSeeded {
                    channel: ch.clone(),
                });
            }
            let value = channel_value(&specs[ch], value);
            // `logs` was seeded from `specs.keys()` above, so every channel
            // name checked against `specs` (just above) has a log entry.
            let Some(log) = logs.get_mut(ch) else {
                return Err(StoreError::UnknownChannel(ch.clone()));
            };
            log.push(LogEntry {
                write_seq: 0,
                writer_node_id: "__init__".to_string(),
                value,
            });
        }

        let latest = logs
            .iter()
            .filter_map(|(channel, entries)| {
                entries
                    .first()
                    .map(|entry| (channel.clone(), Ok(Rc::new(entry.value.clone()))))
            })
            .collect();
        Ok(VersionedChannelStore {
            inner: RefCell::new(StoreInner {
                specs: specs.clone(),
                logs,
                latest,
                arrival_count,
                producers_remaining,
                producers_declared: producers_declared.clone(),
                last_seq: 0,
                notifiers,
                orphaned: BTreeMap::new(),
                overwrite_writer: BTreeMap::new(),
            }),
        })
    }

    /// Admit channels this store did not know about at construction.
    ///
    /// Windowed streaming replay introduces brand-new channels mid-life (e.g. a
    /// later window's request node has its own output channel that didn't exist
    /// in the original trace's channel set). For each name in `new_specs` not
    /// already known to this store, seeds empty `logs`/`arrival_count: 0`/a
    /// fresh `Notify`/`producers_remaining` from `new_producers_declared`
    /// (default 0) — exactly mirroring what [`Self::new`] does for the initial
    /// channel set. A channel name already known to this store is a no-op for
    /// that channel: existing logs, counts, and notifiers are left completely
    /// untouched, so a catch-up/re-extend call over an overlapping channel set
    /// is always safe to repeat.
    pub fn add_channels(
        &self,
        new_specs: &BTreeMap<String, ChannelSpec>,
        new_producers_declared: &BTreeMap<String, i64>,
    ) -> Result<(), StoreError> {
        let mut inner = self.inner.borrow_mut();
        for (name, spec) in new_specs {
            if inner.specs.contains_key(name) {
                continue;
            }
            let declared = *new_producers_declared.get(name).unwrap_or(&0);
            inner.specs.insert(name.clone(), spec.clone());
            inner.logs.insert(name.clone(), Vec::new());
            inner.arrival_count.insert(name.clone(), 0);
            inner.producers_remaining.insert(name.clone(), declared);
            inner.producers_declared.insert(name.clone(), declared);
            inner.notifiers.insert(name.clone(), Rc::new(Notify::new()));
        }
        Ok(())
    }

    // ---- write ----------------------------------------------------------

    /// Commit `value` to every channel in `channel_names`.
    pub fn write(
        &self,
        channel_names: &[String],
        value: &Value,
        writer_node_id: &str,
    ) -> Result<(), StoreError> {
        if channel_names.is_empty() {
            return Ok(());
        }
        {
            let inner = self.inner.borrow();
            for ch in channel_names {
                validate_write_channel(&inner, ch, writer_node_id)?;
            }
        }
        for ch in channel_names {
            let value = {
                let inner = self.inner.borrow();
                channel_value(&inner.specs[ch], value)
            };
            {
                let mut inner = self.inner.borrow_mut();
                commit_write_channel(&mut inner, ch, &value, writer_node_id);
            }
            self.notify_channel(ch);
        }
        Ok(())
    }

    /// Commit a value that already retains encoded message wires.
    pub fn write_channel_value(
        &self,
        channel_names: &[&str],
        value: &ChanVal,
        writer_node_id: &str,
    ) -> Result<(), StoreError> {
        if channel_names.is_empty() {
            return Ok(());
        }
        {
            let inner = self.inner.borrow();
            for &channel in channel_names {
                validate_write_channel(&inner, channel, writer_node_id)?;
            }
        }
        for &channel in channel_names {
            {
                let mut inner = self.inner.borrow_mut();
                commit_write_channel(&mut inner, channel, value, writer_node_id);
            }
            self.notify_channel(channel);
        }
        Ok(())
    }

    // ---- await_inputs ---------------------------------------------------

    /// Block until every requirement is satisfied; return frozen captures.
    ///
    /// Requirements are borrowed as `(channel, count)` pairs so callers can hand
    /// in an iterator over their node's declared inputs without cloning each
    /// channel string and `Count` on the per-fire hot path.
    pub async fn await_inputs<'a, I>(
        &self,
        requirements: I,
    ) -> Result<BTreeMap<String, VersionCapture>, StoreError>
    where
        I: IntoIterator<Item = (&'a str, &'a Count)>,
    {
        let mut captures: BTreeMap<String, VersionCapture> = BTreeMap::new();
        for (channel, count) in requirements {
            {
                let inner = self.inner.borrow();
                if !inner.specs.contains_key(channel) {
                    return Err(StoreError::UnknownChannel(channel.to_string()));
                }
                if let Some(reason) = inner.orphaned.get(channel) {
                    return Err(StoreError::Orphaned {
                        channel: channel.to_string(),
                        reason: reason.clone(),
                    });
                }
            }
            let target = self.resolve_count(channel, count);
            self.await_count(channel, target).await?;
            captures.insert(channel.to_string(), self.capture(channel, target));
        }
        Ok(captures)
    }

    /// Writes that have arrived on `channel` so far (the count every reader's
    /// requirement is compared with).
    pub(crate) fn arrival_count(&self, channel: &str) -> usize {
        usize::try_from(*self.inner.borrow().arrival_count.get(channel).unwrap_or(&0)).unwrap_or(0)
    }

    /// What a reader parked in [`Self::await_inputs`] is waiting for, evaluated
    /// without blocking and by exactly the rules the wait uses.
    ///
    /// `Blocked` lists EVERY requirement not yet met, in declaration order, not
    /// only the one the reader is parked on (it awaits them one after another):
    /// the first is the channel it is parked on and the rest are what it would
    /// wait for next, so a caller deciding whether the reader can ever proceed
    /// sees all of its dependencies. `Satisfied` and `WillFail` mean the reader
    /// has been (or is about to be) woken to proceed or to fail with its typed
    /// store error, so it is not part of a stall. A requirement that will fail
    /// only after an earlier one is met is listed as unmet rather than failing
    /// the whole wait now.
    pub fn input_wait<'a, I>(&self, requirements: I) -> InputWait
    where
        I: IntoIterator<Item = (&'a str, &'a Count)>,
    {
        let mut unmet: Vec<String> = Vec::new();
        for (channel, count) in requirements {
            let inner = self.inner.borrow();
            if !inner.specs.contains_key(channel) || inner.orphaned.contains_key(channel) {
                if unmet.is_empty() {
                    return InputWait::WillFail;
                }
                unmet.push(channel.to_string());
                continue;
            }
            drop(inner);
            let target = self.resolve_count(channel, count);
            if target <= 0 {
                continue;
            }
            let inner = self.inner.borrow();
            let arrival = *inner.arrival_count.get(channel).unwrap_or(&0);
            if arrival >= target {
                continue;
            }
            let remaining = *inner.producers_remaining.get(channel).unwrap_or(&0);
            if arrival + remaining < target && unmet.is_empty() {
                return InputWait::WillFail;
            }
            unmet.push(channel.to_string());
        }
        if unmet.is_empty() {
            InputWait::Satisfied
        } else {
            InputWait::Blocked(unmet)
        }
    }

    fn resolve_count(&self, channel: &str, count: &Count) -> i64 {
        match count.as_int() {
            Some(n) => n,
            None => *self
                .inner
                .borrow()
                .producers_declared
                .get(channel)
                .unwrap_or(&0),
        }
    }

    async fn await_count(&self, channel: &str, target: i64) -> Result<(), StoreError> {
        if target <= 0 {
            return Ok(());
        }
        loop {
            // Check-then-park. Single-threaded: nothing runs between this
            // synchronous check and the `.notified().await` below, so a
            // `notify_waiters` from a concurrent writer can't be lost.
            let notify = {
                let inner = self.inner.borrow();
                if *inner.arrival_count.get(channel).unwrap_or(&0) >= target {
                    return Ok(());
                }
                if let Some(reason) = inner.orphaned.get(channel) {
                    return Err(StoreError::Orphaned {
                        channel: channel.to_string(),
                        reason: reason.clone(),
                    });
                }
                let arrival = *inner.arrival_count.get(channel).unwrap_or(&0);
                let remaining = *inner.producers_remaining.get(channel).unwrap_or(&0);
                // This reader's count cannot be met: orphan THIS reader
                // only (a lower-count reader on the same channel may still be
                // satisfiable, so the channel itself is not poisoned here).
                if arrival + remaining < target {
                    return Err(StoreError::Orphaned {
                        channel: channel.to_string(),
                        reason: "insufficient_producers_remaining".to_string(),
                    });
                }
                inner
                    .notifiers
                    .get(channel)
                    .cloned()
                    .ok_or_else(|| StoreError::UnknownChannel(channel.to_string()))?
            };
            notify.notified().await;
        }
    }

    fn capture(&self, channel: &str, target: i64) -> VersionCapture {
        if target <= 0 {
            return VersionCapture::default();
        }
        let inner = self.inner.borrow();
        let entries = &inner.logs[channel];
        // A channel's log is appended in strictly increasing `write_seq` order
        // (every commit takes a fresh store-wide sequence), so `entry_order`
        // already holds and the first `target` arrivals can be taken lazily
        // without materializing or sorting the whole log.
        VersionCapture {
            captured_seqs: entries
                .iter()
                .filter(|entry| entry.write_seq != 0)
                .take(target as usize)
                .map(|entry| entry.write_seq)
                .collect(),
        }
    }

    /// Wake every reader parked on `channel`; each re-checks its own count and
    /// orphan state and either proceeds or re-parks.
    fn notify_channel(&self, channel: &str) {
        let notify = self.inner.borrow().notifiers.get(channel).cloned();
        if let Some(n) = notify {
            n.notify_waiters();
        }
    }

    // ---- read -----------------------------------------------------------

    /// Return the reduced value per channel at the captured versions.
    pub fn read(
        &self,
        requirements: &[(String, Count)],
        capture: &BTreeMap<String, VersionCapture>,
    ) -> Result<BTreeMap<String, ChanVal>, StoreError> {
        let inner = self.inner.borrow();
        let mut out = BTreeMap::new();
        for (channel, _count) in requirements {
            if !inner.specs.contains_key(channel) {
                return Err(StoreError::UnknownChannel(channel.clone()));
            }
            validate_value_read(&inner, channel)?;
            let cap = capture.get(channel).ok_or_else(|| {
                StoreError::UnknownChannel(format!("no capture for channel {channel:?}"))
            })?;
            out.insert(
                channel.clone(),
                reduce_value_channel(&inner, channel, &cap.captured_seqs)?,
            );
        }
        Ok(out)
    }

    // ---- snapshots ------------------------------------------------------

    /// Final user-visible view of every channel.
    pub fn snapshot(&self) -> Result<BTreeMap<String, ChanVal>, StoreError> {
        let inner = self.inner.borrow();
        let mut out = BTreeMap::new();
        for ch in inner.specs.keys() {
            validate_value_read(&inner, ch)?;
            let entries = &inner.logs[ch];
            if entries.is_empty() {
                out.insert(ch.clone(), ChanVal::Unset);
                continue;
            }
            out.insert(ch.clone(), reduce_all(&inner, ch, entries)?);
        }
        Ok(out)
    }

    /// Latest committed write sequence number (0 when only init seeds exist).
    pub fn current_seq(&self) -> i64 {
        self.inner.borrow().last_seq
    }

    /// Whether any declared channel carries the compiler-proven `unused_output`
    /// (no value consumer) marker. Such a trace must never produce an
    /// observable channel snapshot: marked payloads are elided, so a snapshot
    /// would misreport them as never-written.
    pub fn has_unused_output_channels(&self) -> bool {
        self.inner
            .borrow()
            .specs
            .values()
            .any(|spec| spec.unused_output)
    }

    /// Reduce every channel considering only entries with `write_seq <= max_seq`.
    /// Unset channels are omitted from the result (absent == unwritten).
    pub fn snapshot_at_seq(&self, max_seq: i64) -> Result<BTreeMap<String, ChanVal>, StoreError> {
        let inner = self.inner.borrow();
        let mut out = BTreeMap::new();
        for ch in inner.specs.keys() {
            validate_value_read(&inner, ch)?;
            if let Some(value) = reduce_channel_at_seq(&inner, ch, max_seq)? {
                out.insert(ch.clone(), value);
            }
        }
        Ok(out)
    }

    /// Reduce only the named channels considering entries with `write_seq <= max_seq`.
    ///
    /// This is the executor's per-node input snapshot: a node materializes its
    /// prompt from just its `PromptItem::Splice` channels, so reducing every
    /// channel in the store on every fire is O(channels × history) wasted work on
    /// the profiled allocation hot path. The result over the covered channels is
    /// identical to [`Self::snapshot_at_seq`] restricted to those keys — reducers are
    /// strictly per-channel, and a splice key that is not declared state (or has
    /// no visible write) is omitted here exactly as the full-store snapshot omits
    /// it, so the materializer's `.get(key)` sees the same value or the same
    /// absence. Repeated keys are reduced once.
    pub fn snapshot_selected_at_seq<'a>(
        &self,
        channels: impl IntoIterator<Item = &'a str>,
        max_seq: i64,
    ) -> Result<BTreeMap<String, ChanVal>, StoreError> {
        let inner = self.inner.borrow();
        let mut out = BTreeMap::new();
        for ch in channels {
            validate_value_read(&inner, ch)?;
            // Only declared channels have a log; the full-store snapshot iterates
            // `specs`, so an undeclared splice key is absent there too.
            if !inner.specs.contains_key(ch) || out.contains_key(ch) {
                continue;
            }
            if let Some(value) = reduce_channel_at_seq(&inner, ch, max_seq)? {
                out.insert(ch.to_string(), value);
            }
        }
        Ok(out)
    }

    /// Pin selected values at the current gate without cloning message fragments.
    /// Reduction and encoding happen at publication, never while capturing a prompt.
    pub fn capture_selected<'a>(
        &self,
        channels: impl IntoIterator<Item = &'a str>,
    ) -> Result<ChannelSnapshot, StoreError> {
        let inner = self.inner.borrow();
        let mut captured = BTreeMap::new();
        for channel in channels {
            validate_value_read(&inner, channel)?;
            if captured.contains_key(channel) {
                continue;
            }
            if let Some(value) = inner.latest.get(channel) {
                match value {
                    Ok(value) => {
                        captured.insert(channel.to_owned(), value.clone());
                    }
                    Err(error) => return Err(error.clone()),
                }
            }
        }
        Ok(captured)
    }

    // ---- producer accounting / orphan propagation ----------------------

    /// Inform the store that one producer of `channel` has terminated.
    pub fn mark_producer_done(&self, channel: &str, success: bool) -> Result<(), StoreError> {
        {
            let mut inner = self.inner.borrow_mut();
            if !inner.specs.contains_key(channel) {
                return Err(StoreError::UnknownChannel(channel.to_string()));
            }
            if let Some(remaining) = inner.producers_remaining.get_mut(channel)
                && *remaining > 0
            {
                *remaining -= 1;
            }
            let arrival = *inner.arrival_count.get(channel).unwrap_or(&0);
            let remaining = *inner.producers_remaining.get(channel).unwrap_or(&0);
            let has_init_seed = inner
                .logs
                .get(channel)
                .map(|es| es.iter().any(|e| e.write_seq == 0))
                .unwrap_or(false);
            // The channel is truly dead — no producer will ever write, nothing
            // was written, no init seed — so poison it: every reader errors.
            if !success && remaining == 0 && arrival == 0 && !has_init_seed {
                inner
                    .orphaned
                    .insert(channel.to_string(), "all_producers_cancelled".to_string());
            }
        }
        // Wake parked readers: an over-target reader re-checks reachability and
        // orphans itself; a lower-count reader re-parks or proceeds.
        self.notify_channel(channel);
        Ok(())
    }

    /// Abort every parked reader in this trace and wake it to observe the abort.
    ///
    /// Fail-fast can prevent a downstream producer from ever being scheduled.
    /// Static producer accounting cannot decrement a node that never started,
    /// so poisoning every channel is the only complete trace-wide wakeup edge.
    pub fn abort_all(&self, reason: impl Into<String>) {
        let reason = reason.into();
        let channels = {
            let mut inner = self.inner.borrow_mut();
            let channels = inner.specs.keys().cloned().collect::<Vec<_>>();
            for channel in &channels {
                inner
                    .orphaned
                    .entry(channel.clone())
                    .or_insert_with(|| reason.clone());
            }
            channels
        };
        for channel in channels {
            self.notify_channel(&channel);
        }
    }
}

fn validate_value_read(inner: &StoreInner, channel: &str) -> Result<(), StoreError> {
    if inner
        .specs
        .get(channel)
        .is_some_and(|spec| spec.unused_output)
    {
        return Err(StoreError::UnusedOutputRead {
            channel: channel.to_owned(),
        });
    }
    Ok(())
}

fn validate_write_channel(
    inner: &StoreInner,
    channel: &str,
    writer_node_id: &str,
) -> Result<(), StoreError> {
    let spec = inner
        .specs
        .get(channel)
        .ok_or_else(|| StoreError::UnknownChannel(channel.to_string()))?;
    if spec.reducer != ReducerName::Overwrite {
        return Ok(());
    }
    if let Some(prior) = inner.overwrite_writer.get(channel) {
        return Err(StoreError::Reducer(ReducerError::OverwriteConflict(
            format!("{prior} already; rejecting second writer {writer_node_id}"),
        )));
    }
    Ok(())
}

#[expect(
    clippy::unwrap_used,
    reason = "invariant: `validate_write_channel` admits only channels in `specs`, and `logs`/`arrival_count` are keyed from the same `specs.keys()`"
)]
fn commit_write_channel(
    inner: &mut StoreInner,
    channel: &str,
    value: &ChanVal,
    writer_node_id: &str,
) {
    inner.last_seq += 1;
    let seq = inner.last_seq;
    // `channel` is validated against `inner.specs` by `validate_write_channel`
    // before this is called, and `logs`/`arrival_count` are keyed from the
    // same `specs.keys()` set, so both lookups here are guaranteed present.
    // A channel declared `unused_output` has no value consumer by compiler
    // proof: keep full readiness/accounting (sequence, arrival count,
    // single-writer rule) but retain no payload — the entry and the reduced
    // latest both hold the never-written sentinel instead of the written value.
    let stored = if inner.specs[channel].unused_output {
        ChanVal::Unset
    } else {
        match value {
            ChanVal::Val(value) => channel_value(&inner.specs[channel], value),
            encoded => encoded.clone(),
        }
    };
    inner.logs.get_mut(channel).unwrap().push(LogEntry {
        write_seq: seq,
        writer_node_id: writer_node_id.to_string(),
        value: stored,
    });
    *inner.arrival_count.get_mut(channel).unwrap() += 1;
    if inner.specs[channel].reducer == ReducerName::Overwrite {
        inner
            .overwrite_writer
            .entry(channel.to_string())
            .or_insert_with(|| writer_node_id.to_string());
    }
    let reduced = reduce_all(inner, channel, &inner.logs[channel]).map(Rc::new);
    inner.latest.insert(channel.to_owned(), reduced);
}

fn reduce_value_channel(
    inner: &StoreInner,
    channel: &str,
    captured_seqs: &[i64],
) -> Result<ChanVal, StoreError> {
    let spec = &inner.specs[channel];
    let entries = &inner.logs[channel];
    let init = entries.iter().find(|e| e.write_seq == 0);
    let current = match init {
        Some(e) => e.value.clone(),
        None => ChanVal::Unset,
    };
    if captured_seqs.is_empty() {
        return Ok(current);
    }
    let seq_set: std::collections::HashSet<i64> = captured_seqs.iter().copied().collect();
    let mut chosen: Vec<&LogEntry> = entries
        .iter()
        .filter(|e| seq_set.contains(&e.write_seq))
        .collect();
    chosen.sort_by(|a, b| entry_order(a, b));
    let tuples: Vec<(String, ChanVal)> = chosen
        .iter()
        .map(|e| (e.writer_node_id.clone(), e.value.clone()))
        .collect();
    Ok(apply_reducer(spec.reducer, &current, &tuples)?)
}

/// Reduce one channel over just the entries with `write_seq <= max_seq`, reading
/// the log by reference.
///
/// Uses [`reduce_all`]'s ordering and init/tuple split, but folds the
/// sequence filter in and never materializes an intermediate `Vec<LogEntry>` — it
/// borrows each entry and clones only the reducer inputs the reducer consumes.
/// Returns `None` when no entry is visible at `max_seq` (the caller omits the
/// channel, matching `snapshot_at_seq`'s empty-skip).
fn reduce_channel_at_seq(
    inner: &StoreInner,
    channel: &str,
    max_seq: i64,
) -> Result<Option<ChanVal>, StoreError> {
    let mut sorted: Vec<&LogEntry> = inner.logs[channel]
        .iter()
        .filter(|e| e.write_seq <= max_seq)
        .collect();
    if sorted.is_empty() {
        return Ok(None);
    }
    sorted.sort_by(|a, b| entry_order(a, b));
    let init = sorted.iter().find(|e| e.write_seq == 0);
    let current = match init {
        Some(e) => e.value.clone(),
        None => ChanVal::Unset,
    };
    let tuples: Vec<(String, ChanVal)> = sorted
        .iter()
        .filter(|e| e.write_seq != 0)
        .map(|e| (e.writer_node_id.clone(), e.value.clone()))
        .collect();
    let spec = &inner.specs[channel];
    if tuples.is_empty() {
        Ok(Some(current))
    } else {
        Ok(Some(apply_reducer(spec.reducer, &current, &tuples)?))
    }
}

fn reduce_all(
    inner: &StoreInner,
    channel: &str,
    entries: &[LogEntry],
) -> Result<ChanVal, StoreError> {
    let mut sorted: Vec<&LogEntry> = entries.iter().collect();
    sorted.sort_by(|a, b| entry_order(a, b));
    let init = sorted.iter().find(|e| e.write_seq == 0);
    let current = match init {
        Some(e) => e.value.clone(),
        None => ChanVal::Unset,
    };
    let tuples: Vec<(String, ChanVal)> = sorted
        .iter()
        .filter(|e| e.write_seq != 0)
        .map(|e| (e.writer_node_id.clone(), e.value.clone()))
        .collect();
    let spec = &inner.specs[channel];
    if tuples.is_empty() {
        Ok(current)
    } else {
        Ok(apply_reducer(spec.reducer, &current, &tuples)?)
    }
}

fn channel_value(_spec: &ChannelSpec, value: &Value) -> ChanVal {
    if let Value::Array(messages) = value {
        return ChanVal::encoded_messages(
            messages
                .iter()
                .map(|message| {
                    // `Value`'s `Display` is its compact JSON serialization.
                    let wire = message.to_string().into_bytes();
                    (message.clone(), bytes::Bytes::from(wire))
                })
                .collect(),
        );
    }
    ChanVal::Val(value.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::graph::model::{ChannelType, Count, ReducerName};
    use serde_json::json;

    fn spec(reducer: ReducerName) -> ChannelSpec {
        ChannelSpec {
            channel_type: ChannelType::Text,
            reducer,
            unused_output: false,
        }
    }

    /// An `unused_output` overwrite channel: the compiler-proven unread shape
    /// emitted for every recorded-trace node output.
    fn unused_output_spec() -> ChannelSpec {
        ChannelSpec {
            channel_type: ChannelType::Text,
            reducer: ReducerName::Overwrite,
            unused_output: true,
        }
    }

    #[test]
    fn array_values_are_encoded_before_prompt_capture_for_every_channel_type() {
        let value = json!([{"role":"user","content":"seed"}]);
        for channel_type in [ChannelType::Messages, ChannelType::Text] {
            let specs = BTreeMap::from([(
                "messages".into(),
                ChannelSpec {
                    channel_type,
                    reducer: ReducerName::Overwrite,
                    unused_output: false,
                },
            )]);
            let initial = BTreeMap::from([("messages".into(), value.clone())]);
            let store = VersionedChannelStore::new(&initial, &specs, &BTreeMap::new()).unwrap();
            let inner = store.inner.borrow();
            let ChanVal::EncodedMessages { wires, .. } = &inner.logs["messages"][0].value else {
                panic!("initial arrays must retain encoded wires")
            };
            assert_eq!(wires[0].as_ref(), br#"{"role":"user","content":"seed"}"#);
            drop(inner);
            store
                .write_channel_value(&["messages"], &ChanVal::Val(value.clone()), "writer")
                .unwrap();
            assert!(matches!(
                &store.inner.borrow().logs["messages"][1].value,
                ChanVal::EncodedMessages { .. }
            ));
        }
    }

    #[test]
    fn capture_takes_only_the_leading_arrivals_for_a_small_target() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let specs = BTreeMap::from([("messages".into(), spec(ReducerName::AddMessages))]);
            let producers = BTreeMap::from([("messages".into(), 4)]);
            let store = VersionedChannelStore::new(&BTreeMap::new(), &specs, &producers).unwrap();
            for index in 0..4 {
                store
                    .write(
                        &["messages".to_string()],
                        &json!([{"role": "user", "content": format!("m{index}")}]),
                        &format!("w{index}"),
                    )
                    .unwrap();
            }
            // Every commit takes a fresh store-wide sequence, so a channel's log
            // is already in reducer order and a small target captures the
            // leading arrivals without materializing or sorting the log.
            let captures = store
                .await_inputs([("messages", &Count::N(2))])
                .await
                .unwrap();
            assert_eq!(captures["messages"].captured_seqs, vec![1, 2]);
        }));
    }

    #[test]
    fn captured_channel_forms_remain_pinned_across_later_reductions() {
        for reducer in [ReducerName::Overwrite, ReducerName::AddMessages] {
            let first = json!([{"id":"a", "role":"user", "content":null}]);
            let original = bytes::Bytes::from(serde_json::to_vec(&first[0]).unwrap());
            // Overwrite permits only one writer; seed the prior value before
            // that writer arrives, rather than testing a forbidden second write.
            let store = VersionedChannelStore::new(
                &BTreeMap::from([("messages".into(), first)]),
                &BTreeMap::from([("messages".into(), spec(reducer))]),
                &BTreeMap::new(),
            )
            .unwrap();
            let captured = store.capture_selected(["messages"]).unwrap();
            let ChanVal::EncodedMessages {
                forms: old_forms, ..
            } = captured["messages"].as_ref()
            else {
                panic!("captured channel retains canonical forms")
            };
            let old_form = old_forms.entries()[0].clone();
            let replacement_wire = bytes::Bytes::from_static(
                br#"{ "id":"a", "role":"system", "content":"replacement" }"#,
            );
            let replacement = ChanVal::encoded_messages(vec![(
                serde_json::from_slice(&replacement_wire).unwrap(),
                replacement_wire.clone(),
            )]);
            store
                .write_channel_value(&["messages"], &replacement, "second")
                .unwrap();
            let latest = store.capture_selected(["messages"]).unwrap();
            let ChanVal::EncodedMessages { wires, forms, .. } = latest["messages"].as_ref() else {
                panic!("latest channel retains canonical forms")
            };
            assert_eq!(wires, &[replacement_wire]);
            assert_eq!(forms.canonical().unwrap().first_role("system"), Some(0));
            assert!(!std::sync::Arc::ptr_eq(&forms.entries()[0], &old_form));
            let ChanVal::EncodedMessages { wires, forms, .. } = captured["messages"].as_ref()
            else {
                panic!("old captured channel remains valid")
            };
            assert_eq!(wires, &[original]);
            assert_eq!(forms.canonical().unwrap().first_role("user"), Some(0));
            assert!(std::sync::Arc::ptr_eq(&forms.entries()[0], &old_form));
        }
    }

    #[test]
    fn selected_iterator_matches_full_snapshot_at_each_sequence() {
        let specs = BTreeMap::from([
            ("messages".into(), spec(ReducerName::AddMessages)),
            ("text".into(), spec(ReducerName::Overwrite)),
            ("unwritten".into(), spec(ReducerName::Overwrite)),
        ]);
        let initial = BTreeMap::from([(
            "messages".into(),
            json!([{"id":"seed","role":"user","content":"seed"}]),
        )]);
        let store = VersionedChannelStore::new(&initial, &specs, &BTreeMap::new()).unwrap();
        store
            .write(&["text".into()], &json!("written"), "text-writer")
            .unwrap();
        store
            .write(
                &["messages".into()],
                &json!([{"id":"reply","role":"assistant","content":"reply"}]),
                "reply-writer",
            )
            .unwrap();
        for sequence in 0..=2 {
            let full = store.snapshot_at_seq(sequence).unwrap();
            let selected = store
                .snapshot_selected_at_seq(
                    ["messages", "missing", "text", "unwritten", "messages"],
                    sequence,
                )
                .unwrap();
            assert_eq!(selected, full);
            let ChanVal::EncodedMessages {
                wires: selected_wires,
                ..
            } = &selected["messages"]
            else {
                panic!("selected messages must preserve encoded wires")
            };
            let ChanVal::EncodedMessages {
                wires: full_wires, ..
            } = &full["messages"]
            else {
                panic!("full snapshot must preserve encoded wires")
            };
            assert_eq!(selected_wires, full_wires);
        }
        assert!(
            store
                .snapshot_selected_at_seq(std::iter::empty(), 2)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn captured_owners_preserve_gate_bytes_and_retire_after_later_publication() {
        for reducer in [ReducerName::Overwrite, ReducerName::AddMessages] {
            let specs = BTreeMap::from([("messages".into(), spec(reducer))]);
            let seed = json!([{"id":"a","role":"user","content":"seed"}]);
            let store = VersionedChannelStore::new(
                &BTreeMap::from([("messages".into(), seed)]),
                &specs,
                &BTreeMap::new(),
            )
            .unwrap();
            let captured = store
                .capture_selected(["messages", "messages", "missing"])
                .unwrap();
            assert_eq!(captured.len(), 1);
            let old = Rc::downgrade(&captured["messages"]);
            let old_bytes = serde_json::to_vec(captured["messages"].as_ref()).unwrap();
            assert_eq!(
                old_bytes,
                serde_json::to_vec(&store.snapshot_at_seq(0).unwrap()["messages"]).unwrap()
            );
            store.write(&["messages".into()], &json!([{"id":"a","role":"user","content":"replacement"},{"id":"b","role":"assistant","content":"new"}]), "writer").unwrap();
            let current = store.capture_selected(["messages"]).unwrap();
            assert!(!Rc::ptr_eq(&captured["messages"], &current["messages"]));
            assert_eq!(
                serde_json::to_vec(current["messages"].as_ref()).unwrap(),
                serde_json::to_vec(
                    &store.snapshot_at_seq(store.current_seq()).unwrap()["messages"]
                )
                .unwrap()
            );
            assert_eq!(
                serde_json::to_vec(captured["messages"].as_ref()).unwrap(),
                old_bytes
            );
            drop(captured);
            assert!(old.upgrade().is_none());
        }
    }

    #[test]
    fn add_channels_admits_a_reader_parked_before_the_write() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let store = Rc::new(
                VersionedChannelStore::new(&BTreeMap::new(), &BTreeMap::new(), &BTreeMap::new())
                    .unwrap(),
            );

            let mut new_specs = BTreeMap::new();
            new_specs.insert("late_ch".to_string(), spec(ReducerName::Overwrite));
            let mut new_producers = BTreeMap::new();
            new_producers.insert("late_ch".to_string(), 1);
            store.add_channels(&new_specs, &new_producers).unwrap();

            // Reader parks on the newly admitted channel before it is written.
            let reader_store = store.clone();
            let reader = tokio::task::spawn_local(async move {
                reader_store.await_inputs([("late_ch", &Count::N(1))]).await
            });
            // Give the reader task a chance to run and park.
            tokio::task::yield_now().await;

            store
                .write(&["late_ch".to_string()], &json!("hello"), "writer")
                .unwrap();

            let captures = reader.await.unwrap().unwrap();
            let read = store
                .read(&[("late_ch".to_string(), Count::N(1))], &captures)
                .unwrap();
            assert_eq!(read["late_ch"].as_value(), Some(&json!("hello")));
        }));
    }

    #[test]
    fn add_channels_is_idempotent_for_already_known_channels() {
        let mut specs = BTreeMap::new();
        specs.insert("c".to_string(), spec(ReducerName::Overwrite));
        let store = VersionedChannelStore::new(&BTreeMap::new(), &specs, &BTreeMap::new()).unwrap();
        store
            .write(&["c".to_string()], &json!("first"), "writer-1")
            .unwrap();

        // Re-adding an already-known channel must not reset its log/arrival state.
        store.add_channels(&specs, &BTreeMap::new()).unwrap();

        assert_eq!(store.inner.borrow().arrival_count["c"], 1);
        let snapshot = store.snapshot().unwrap();
        assert_eq!(snapshot["c"].as_value(), Some(&json!("first")));
    }

    #[test]
    fn unused_output_channels_keep_readiness_without_retaining_payloads() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            let specs = BTreeMap::from([
                ("a_out".into(), unused_output_spec()),
                ("kept_out".into(), spec(ReducerName::Overwrite)),
            ]);
            let producers = BTreeMap::from([("a_out".into(), 1), ("kept_out".into(), 1)]);
            let store = VersionedChannelStore::new(&BTreeMap::new(), &specs, &producers).unwrap();
            let payload = json!({"role":"assistant","content":"x".repeat(4096)});

            store
                .write(&["a_out".to_string()], &payload, "node-a")
                .unwrap();
            store
                .write(&["kept_out".to_string()], &payload, "node-b")
                .unwrap();

            // Readiness/arrival accounting is fully preserved on both channels.
            let captures = store
                .await_inputs([("a_out", &Count::N(1)), ("kept_out", &Count::N(1))])
                .await
                .unwrap();
            assert_eq!(captures["a_out"].captured_seqs, vec![1]);
            assert_eq!(captures["kept_out"].captured_seqs, vec![2]);

            // Tombstones preserve accounting but must not masquerade as values.
            // The unmarked control retains the full payload.
            assert_eq!(store.inner.borrow().logs["a_out"][0].value, ChanVal::Unset);
            assert_eq!(
                store.inner.borrow().logs["kept_out"][0].value,
                ChanVal::Val(payload.clone())
            );
            assert!(matches!(
                store.read(&[("a_out".to_string(), Count::N(1))], &captures),
                Err(StoreError::UnusedOutputRead { .. })
            ));
            assert!(matches!(
                store.snapshot(),
                Err(StoreError::UnusedOutputRead { .. })
            ));
            assert!(matches!(
                store.snapshot_at_seq(2),
                Err(StoreError::UnusedOutputRead { .. })
            ));
            assert!(matches!(
                store.snapshot_selected_at_seq(["a_out"], 2),
                Err(StoreError::UnusedOutputRead { .. })
            ));
            assert!(matches!(
                store.capture_selected(["a_out", "kept_out"]),
                Err(StoreError::UnusedOutputRead { .. })
            ));
            let snapshot = store.snapshot_selected_at_seq(["kept_out"], 2).unwrap();
            assert_eq!(snapshot["kept_out"].as_value(), Some(&payload));
            let pinned = store.capture_selected(["kept_out"]).unwrap();
            assert_eq!(pinned["kept_out"].as_ref().as_value(), Some(&payload));

            // Producer completion and the single-writer rule are unchanged.
            store.mark_producer_done("a_out", true).unwrap();
            assert!(matches!(
                store.write(&["a_out".to_string()], &json!("second"), "node-c"),
                Err(StoreError::Reducer(ReducerError::OverwriteConflict(_)))
            ));
        }));
    }

    #[test]
    fn unused_output_channel_census_counts_no_payload_bytes() {
        // Deterministic retained-bytes control: the unmarked arm retains every
        // payload; the marked arm must account zero JSON payload bytes for
        // identical writes.
        let payload = json!({"role":"assistant","content":"y".repeat(8192)});
        let build_and_write = |spec: ChannelSpec| {
            let specs = BTreeMap::from([("node_out".into(), spec)]);
            let store =
                VersionedChannelStore::new(&BTreeMap::new(), &specs, &BTreeMap::new()).unwrap();
            store
                .write(&["node_out".to_string()], &payload, "node")
                .unwrap();
            store
        };
        let retained = build_and_write(spec(ReducerName::Overwrite));
        let elided = build_and_write(unused_output_spec());

        let component_bytes = |store: &VersionedChannelStore, name: &str| {
            store
                .memory_footprint()
                .components
                .iter()
                .filter(|row| row.name.starts_with(name))
                .map(|row| row.accounted_bytes)
                .sum::<u64>()
        };
        assert!(
            component_bytes(&retained, "graph.channel.json.") >= 8192,
            "control arm must retain the payload"
        );
        assert_eq!(
            component_bytes(&elided, "graph.channel.json."),
            0,
            "marked channel must retain no payload bytes"
        );
    }

    #[test]
    fn unused_output_seed_is_rejected() {
        let specs = BTreeMap::from([("a_out".into(), unused_output_spec())]);
        let initial = BTreeMap::from([("a_out".into(), json!("seeded"))]);
        let result = VersionedChannelStore::new(&initial, &specs, &BTreeMap::new());
        assert!(
            matches!(
                result,
                Err(StoreError::UnusedOutputSeeded { ref channel }) if channel == "a_out"
            ),
            "seeding an unused_output channel must fail closed"
        );
    }
}
