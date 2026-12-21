// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Coordinator-owned, single-threaded credit-routing state machine.
//!
//! [`RouterState`] owns every container needed to implement Python's
//! `StickyCreditRouter` transition semantics: worker
//! registration/dispatchability, per-worker heartbeat state, minimum-load
//! selection, per-worker active-credit reservations, sticky root/alias
//! bindings with FORK refcounts, per-credit cancellation flags, a deferred
//! `no_request` FIFO, and worker-loss reclamation.
//!
//! This module deliberately implements only the *mechanics*: insert, look
//! up, account for a load change, remove, and report what was removed. It
//! does not decide tie-break order among min-load candidates, when to create
//! or evict a sticky root, or the exact FORK refcount registration/release
//! rules — that Python-parity transition policy lives in
//! [`crate::routing::transitions`], built on top of the primitives here. Every
//! mutation takes `&mut self` and is synchronous; the caller is responsible
//! for single-threading calls into one coordinator loop. There is no
//! `Arc<Mutex<_>>`, no atomic, and no cross-thread lock anywhere in this
//! crate.
//!
//! # Worker storage: a sorted slot vector plus a load-keyed bucket index
//!
//! Worker records live in a single [`Vec`] kept sorted by [`WorkerId`],
//! looked up by binary search. Beside it sits `load_buckets`, a
//! `BTreeMap<u64, Vec<BucketEntry>>` mapping each load level to the
//! **dispatchable** workers currently at that load. This is a direct port of
//! Python `StickyCreditRouter`'s `_workers_by_load` index, and it exists for
//! the reason Python's comment gives: so minimum-load selection never has to
//! look at a worker that is not a candidate.
//!
//! ## Why an index at all, when scanning allocates less
//!
//! Deriving the minimum by scanning every slot would make a load change a
//! pure in-place field update that touches no allocator, buying a literally
//! zero-allocation warm path. The cost is least-loaded selection that is
//! `O(W)` in the *total* worker count on every non-sticky route —
//! categorically worse than the Python reference it ports, which is `O(1)`
//! amortized. Allocation count is not the property this crate is optimizing;
//! selection complexity is. The bucket transitions the index performs on each
//! load change are the accepted, bounded cost of it.
//!
//! ## What the index costs and guarantees
//!
//! - A bucket key exists **iff** at least one dispatchable worker sits at
//!   that load. Empty buckets are pruned on removal, so
//!   `load_buckets.first_key_value()` is exactly the current minimum load
//!   with no staleness and no skip-over-empties walk.
//! - Python must cache `_min_load` separately and
//!   maintain it through three separate update rules, because a Python
//!   `dict` has no ordering to read a minimum out of. A [`BTreeMap`] does,
//!   so this port omits the cached field: the ordered map *is* the cached
//!   minimum, exact by construction. That removes Python's one genuinely
//!   `O(W)` operation (the `min(...)` rescan `_unregister_worker` falls back
//!   to when the removed worker vacated the
//!   minimum bucket) and, more importantly, removes the entire class of
//!   defect where a cached scalar and the container it summarizes disagree.
//!   The cost is `O(log D)` rather than `O(1)` for a minimum lookup, where
//!   `D` is the number of *distinct load levels currently occupied* —
//!   bounded by the worker count, in practice one or two.
//! - Buckets hold entries in ascending [`WorkerId`] order (insertion is a
//!   binary-search splice), so the deterministic candidate order that
//!   [`RouterState::tiebreak_candidates_at_load`] promises, and the lowest-id final
//!   tie-break built on it, are preserved exactly as when the scan walked
//!   ascending slot order.
//! - A bucket entry carries a copy of its worker's tie-break key, so the
//!   candidate pass needs no per-candidate slot lookup. See `BucketEntry`
//!   for why that duplication is worth its four maintenance points.
//! - Only dispatchable workers are members. A draining worker is removed
//!   from its bucket by [`RouterState::set_dispatchable`] and re-inserted at its
//!   current load when it becomes dispatchable again, mirroring how Python
//!   admits a worker to `_workers`/`_workers_by_load` only once it is
//!   dispatchable. The
//!   alternative — hold every registered worker and filter at selection time
//!   — would make "the first bucket key" no longer mean "the minimum
//!   candidate load" and force selection to walk buckets until it found one
//!   with a dispatchable occupant. Filtering at the membership boundary
//!   keeps the invariant a single sentence.
//!
//! Every operation that changes a worker's load, dispatchability, or
//! tie-break key updates the index in the same call, so it can never drift
//! from the slot vector: [`RouterState::register_worker`],
//! [`RouterState::set_dispatchable`], [`RouterState::dispatch_credit`],
//! [`RouterState::settle_credit`], [`RouterState::worker_loss`],
//! [`RouterState::increment_active_sessions`], and
//! [`RouterState::decrement_active_sessions`] are the complete set.
//! `state::tests::bucket_index_agrees_with_a_full_scan_across_every_mutation`
//! holds them to it by replaying all of them against a brute-force oracle.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use crate::routing::error::RouterError;
use crate::routing::events::CreditReservation;
use crate::routing::ids::{CorrelationId, CreditId, Tick, WorkerId};

#[derive(Debug)]
struct WorkerRecord {
    /// The worker's own identity. Held here so a slot scan can yield ids
    /// without a second container to keep in step.
    id: WorkerId,
    dispatchable: bool,
    active_credits: HashMap<CreditId, CreditReservation>,
    last_heartbeat: Option<Tick>,
    registered_at: Tick,
    /// Fairness tie-break counter (Python `virtual_sent_credits`):
    /// initialized to the average across live workers on registration so a
    /// late joiner does not win every tie-break by starting at zero.
    virtual_sent_credits: u64,
    /// Count of sticky sessions currently pinned to this worker (Python
    /// `active_sessions`); gates least-loaded tie-break priority 1.
    active_sessions: u32,
    /// Tick of the most recent dispatch to this worker (Python
    /// `last_sent_at_ns`); gates least-loaded tie-break priority 3
    /// ("oldest wins").
    last_sent_at: Tick,
}

impl WorkerRecord {
    fn load(&self) -> u64 {
        self.active_credits.len() as u64
    }

    fn tiebreak(&self) -> (u32, u64, Tick) {
        (
            self.active_sessions,
            self.virtual_sent_credits,
            self.last_sent_at,
        )
    }
}

/// One dispatchable worker's membership in a load bucket.
///
/// Carries a copy of the worker's least-loaded tie-break key alongside its
/// id. The copy is deliberate duplication, and it is what makes the
/// candidate pass a single contiguous walk: reading the key back off the
/// slot vector instead would cost an `O(log W)` binary search over
/// `Arc<str>` content *per candidate*, which is a worse inner loop than the
/// full-vector scan this index replaced and would have handed back most of
/// the win on the common shape where many workers sit at the same load.
///
/// Only four operations can change a key — [`RouterState::dispatch_credit`]
/// (which is already a bucket move), and
/// [`RouterState::increment_active_sessions`] /
/// [`RouterState::decrement_active_sessions`] / a dispatchability change
/// (which write it through) — so the duplication has a small, enumerable
/// set of maintenance points rather than an open-ended one.
#[derive(Clone, Debug, Eq, PartialEq)]
struct BucketEntry {
    id: WorkerId,
    tiebreak: (u32, u64, Tick),
}

#[derive(Debug)]
struct StickyRootEntry {
    worker: WorkerId,
    ref_count: u32,
    /// Whether the owning (root) session's own final turn has been
    /// observed. Gates FORK-child eviction (`release_child_routing`,
    /// `evict_unclaimed_sticky`) exactly as Python's `parent_final_seen`.
    parent_final_seen: bool,
}

/// Everything a worker owned at the moment it was removed.
///
/// Ids are sorted (not hash-iteration order) so the outcome is deterministic
/// regardless of internal container layout.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WorkerLossOutcome {
    /// The removed worker.
    pub worker: Option<WorkerId>,
    /// Credits that were active on the worker and are now orphaned; the
    /// caller must settle these as worker-loss terminal returns.
    pub active_credits: Vec<CreditReservation>,
    /// Sticky roots that were bound to the worker and are now evicted.
    pub evicted_sticky_roots: Vec<CorrelationId>,
}

/// Single-threaded credit-routing state container.
///
/// All mutation is synchronous `&mut self`; there is no interior mutability,
/// no locking, and no thread-safety machinery. Callers single-thread access
/// from one coordinator loop.
#[derive(Debug, Default)]
pub struct RouterState {
    /// Worker slots in ascending [`WorkerId`] order. Only registration and
    /// worker loss change this vector's length or ordering; load changes
    /// mutate a record in place.
    workers: Vec<WorkerRecord>,
    /// Load level -> the dispatchable workers at that load, in ascending
    /// [`WorkerId`] order. A key is present iff its bucket is non-empty, so
    /// the first key is the current minimum candidate load. See this
    /// module's header for the full invariant and why it replaces Python's
    /// cached `_min_load`.
    load_buckets: BTreeMap<u64, Vec<BucketEntry>>,
    sticky_roots: HashMap<CorrelationId, StickyRootEntry>,
    cancelled_credits: HashSet<CreditId>,
    deferred_no_request: VecDeque<WorkerId>,
    deferred_no_request_set: HashSet<WorkerId>,
    /// Deadline through which a cancellation drain is still expected to be
    /// in progress, or `None` when no drain window is open. See
    /// [`Self::request_cancellation`] for why this is a bounded window and
    /// not a latched flag.
    cancellation_window_until: Option<Tick>,
    /// Set once the run has issued and retired every credit it intends to
    /// (Python `_credits_complete`). Genuinely once-per-run: unlike
    /// cancellation there is no "un-completing" a finished run.
    credits_complete: bool,
    /// Workers whose loss has already been reported as terminal, so a late
    /// re-announcement must not restore them to routing
    /// (Python `_terminally_lost_workers`).
    terminally_lost: HashSet<WorkerId>,
    /// Consecutive-sweep strike counts for stale candidates
    /// (Python `_stale_worker_strikes`). Bounded by
    /// the number of workers currently *past* the staleness cutoff, which is
    /// a subset of the worker population and is pruned on every sweep.
    stale_strikes: HashMap<WorkerId, u32>,
    /// Tick of the previous stale sweep, or `None` when no sweep has run
    /// since the last suppression (Python `_last_stale_sweep_ns`).
    last_stale_sweep: Option<Tick>,
}

/// Whether a stale sweep may proceed, from [`RouterState::begin_stale_sweep`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StaleSweepAdmission {
    /// The sweep arrived on schedule; staleness observations are trustworthy.
    Proceed,
    /// The sweep's own tick was late by `gap_ticks`, beyond the caller's
    /// tolerance. Every worker looks stale at once under this condition
    /// purely because nothing consumed their heartbeats, so the round is
    /// forgiven and accumulated strikes are dropped.
    DelayedByOwnLoop {
        /// Observed gap since the previous sweep, in the caller's tick unit.
        gap_ticks: u64,
    },
}

impl RouterState {
    /// Construct an empty router state.
    pub fn new() -> Self {
        Self::default()
    }

    // ---------------------------------------------------------------
    // Slot lookup
    //
    // `workers` is sorted by `WorkerId`, so every lookup is a binary
    // search over string content. These helpers are the only places that
    // know that; nothing else indexes the vector directly.
    // ---------------------------------------------------------------

    fn slot(&self, worker: &WorkerId) -> Result<usize, usize> {
        self.workers
            .binary_search_by(|record| record.id.cmp(worker))
    }

    fn record(&self, worker: &WorkerId) -> Option<&WorkerRecord> {
        self.slot(worker).ok().map(|index| &self.workers[index])
    }

    fn record_mut(&mut self, worker: &WorkerId) -> Option<&mut WorkerRecord> {
        self.slot(worker).ok().map(|index| &mut self.workers[index])
    }

    // ---------------------------------------------------------------
    // Load-bucket index maintenance
    //
    // The only four functions that touch `load_buckets`. Each is
    // idempotent, so a caller that is unsure whether a worker is already a
    // member cannot corrupt the index by asking twice. Every one of them
    // must be skipped for a non-dispatchable worker, which is deliberately
    // not a bucket member at all; calling them anyway would insert one.
    // ---------------------------------------------------------------

    /// Add a worker to the `load` bucket with the tie-break key it holds
    /// right now, creating the bucket if needed and keeping it in ascending
    /// [`WorkerId`] order. Overwrites the key if the worker is somehow
    /// already a member, so the entry can never go stale by a double add.
    fn bucket_insert(&mut self, load: u64, entry: BucketEntry) {
        let bucket = self.load_buckets.entry(load).or_default();
        match bucket.binary_search_by(|member| member.id.cmp(&entry.id)) {
            Ok(position) => bucket[position] = entry,
            Err(position) => bucket.insert(position, entry),
        }
    }

    /// Remove `worker` from the `load` bucket, pruning the bucket entirely
    /// when it empties. Pruning is what makes "first key" mean "minimum
    /// occupied load" without a skip-over-empties walk.
    fn bucket_remove(&mut self, load: u64, worker: &WorkerId) {
        let Some(bucket) = self.load_buckets.get_mut(&load) else {
            return;
        };
        if let Ok(position) = bucket.binary_search_by(|member| member.id.cmp(worker)) {
            bucket.remove(position);
        }
        if bucket.is_empty() {
            self.load_buckets.remove(&load);
        }
    }

    /// Move a worker from the `from` bucket to the `to` bucket, refreshing
    /// its tie-break key on the way. Mirrors Python's paired
    /// `discard`/`add` on every load change.
    fn bucket_move(&mut self, from: u64, to: u64, entry: BucketEntry) {
        self.bucket_remove(from, &entry.id);
        self.bucket_insert(to, entry);
    }

    /// Write a worker's current tie-break key through to its bucket entry,
    /// for the changes that move the key without moving the load
    /// ([`Self::increment_active_sessions`],
    /// [`Self::decrement_active_sessions`]). A no-op if the worker is not a
    /// member, which is exactly the draining case.
    fn bucket_refresh_key(&mut self, load: u64, worker: &WorkerId, tiebreak: (u32, u64, Tick)) {
        let Some(bucket) = self.load_buckets.get_mut(&load) else {
            return;
        };
        if let Ok(position) = bucket.binary_search_by(|member| member.id.cmp(worker)) {
            bucket[position].tiebreak = tiebreak;
        }
    }

    // ---------------------------------------------------------------
    // Worker registration / dispatchability
    // ---------------------------------------------------------------

    /// Register a new, dispatchable worker with zero load.
    ///
    /// `virtual_sent_credits` is initialized to the average across
    /// currently-live workers (0 if none), matching Python's
    /// thundering-herd guard for late joiners: a fresh worker must not win
    /// every least-loaded tie-break by starting at zero while established
    /// workers have already sent many credits. `last_sent_at` is
    /// initialized to `at` for the same reason (Python stamps
    /// `time.perf_counter_ns()`; this crate uses the injected tick).
    ///
    /// A duplicate registration is rejected with a typed error and performs
    /// no mutation (unlike Python's silent no-op). The policy layer treats
    /// that error as success, so registration stays idempotent end to end
    /// ([`crate::routing::transitions::worker_ready`]).
    pub fn register_worker(&mut self, worker: WorkerId, at: Tick) -> Result<(), RouterError> {
        let Err(insert_at) = self.slot(&worker) else {
            return Err(RouterError::DuplicateWorker(worker));
        };
        let avg_virtual_sent_credits = if self.workers.is_empty() {
            0
        } else {
            let total: u64 = self.workers.iter().map(|r| r.virtual_sent_credits).sum();
            total / self.workers.len() as u64
        };
        self.workers.insert(
            insert_at,
            WorkerRecord {
                id: worker.clone(),
                dispatchable: true,
                active_credits: HashMap::new(),
                last_heartbeat: None,
                registered_at: at,
                virtual_sent_credits: avg_virtual_sent_credits,
                active_sessions: 0,
                last_sent_at: at,
            },
        );
        // A fresh worker has zero load, and zero is the absolute minimum, so
        // this insertion also establishes the new global minimum with no
        // recomputation — Python cheats the same way. Here it falls out of the
        // ordered map rather than needing an explicit `_min_load = 0`.
        self.bucket_insert(
            0,
            BucketEntry {
                id: worker,
                tiebreak: (0, avg_virtual_sent_credits, at),
            },
        );
        Ok(())
    }

    /// Whether `worker` is currently registered.
    pub fn is_registered(&self, worker: &WorkerId) -> bool {
        self.slot(worker).is_ok()
    }

    /// Whether `worker` is registered and currently eligible for new
    /// dispatch (i.e. not draining).
    pub fn is_dispatchable(&self, worker: &WorkerId) -> bool {
        self.record(worker)
            .is_some_and(|record| record.dispatchable)
    }

    /// Mark a registered worker dispatchable or not. A non-dispatchable
    /// worker keeps its active credits and load accounting; it is simply
    /// dropped from the load-bucket index, so [`Self::min_load`] and
    /// [`Self::workers_at_load`] cannot see it and it never becomes a
    /// selection candidate. Becoming dispatchable again re-inserts it at
    /// whatever load it drained to in the meantime.
    ///
    /// Each transition is one bucket move, `O(log D + k)`; setting the flag
    /// to the value it already holds does nothing at all.
    pub fn set_dispatchable(
        &mut self,
        worker: &WorkerId,
        dispatchable: bool,
    ) -> Result<(), RouterError> {
        let Ok(slot) = self.slot(worker) else {
            return Err(RouterError::UnknownWorker(worker.clone()));
        };
        let record = &self.workers[slot];
        if record.dispatchable == dispatchable {
            return Ok(());
        }
        let load = record.load();
        let entry = BucketEntry {
            id: record.id.clone(),
            tiebreak: record.tiebreak(),
        };
        self.workers[slot].dispatchable = dispatchable;
        if dispatchable {
            self.bucket_insert(load, entry);
        } else {
            self.bucket_remove(load, &entry.id);
        }
        Ok(())
    }

    // ---------------------------------------------------------------
    // Heartbeat state
    // ---------------------------------------------------------------

    /// Record a liveness heartbeat (or first-token signal) for a worker.
    pub fn record_heartbeat(&mut self, worker: &WorkerId, at: Tick) -> Result<(), RouterError> {
        let record = self
            .record_mut(worker)
            .ok_or_else(|| RouterError::UnknownWorker(worker.clone()))?;
        record.last_heartbeat = Some(at);
        Ok(())
    }

    /// The last recorded heartbeat tick for a worker, if any.
    pub fn last_heartbeat(&self, worker: &WorkerId) -> Option<Tick> {
        self.record(worker)?.last_heartbeat
    }

    /// The tick at which a worker was registered.
    pub fn registered_at(&self, worker: &WorkerId) -> Result<Tick, RouterError> {
        self.record(worker)
            .map(|record| record.registered_at)
            .ok_or_else(|| RouterError::UnknownWorker(worker.clone()))
    }

    // ---------------------------------------------------------------
    // Minimum-load selection
    //
    // Served from the load-bucket index, never by scanning the worker
    // population. Every function here costs `O(log D + k)` at worst, where
    // `D` is the number of occupied load levels and `k` the size of the one
    // bucket being read — never `O(W)` in the total worker count. See this
    // module's header.
    // ---------------------------------------------------------------

    /// The lowest active-credit load among dispatchable workers, or `None`
    /// if no worker is currently dispatchable.
    ///
    /// `O(log D)`: the index prunes empty buckets, so the first key *is* the
    /// minimum and the absence of any key *is* "nothing is dispatchable".
    pub fn min_load(&self) -> Option<u64> {
        self.load_buckets.keys().next().copied()
    }

    /// The dispatchable workers at exactly `load`, in deterministic
    /// (lexicographic `WorkerId`) order.
    ///
    /// Yields borrowed ids straight out of the bucket; nothing is collected
    /// and nothing is allocated by the read itself.
    pub fn workers_at_load(&self, load: u64) -> impl Iterator<Item = &WorkerId> {
        self.bucket(load).map(|entry| &entry.id)
    }

    /// The raw bucket at `load`, empty if no dispatchable worker is there.
    fn bucket(&self, load: u64) -> impl Iterator<Item = &BucketEntry> {
        self.load_buckets.get(&load).into_iter().flatten()
    }

    /// The dispatchable workers at the current minimum load, in
    /// deterministic order. Empty if no worker is dispatchable.
    pub fn min_loaded_workers(&self) -> impl Iterator<Item = &WorkerId> {
        self.load_buckets
            .first_key_value()
            .into_iter()
            .flat_map(|(_, bucket)| bucket.iter())
            .map(|entry| &entry.id)
    }

    /// The dispatchable workers at exactly `load`, each paired with its
    /// least-loaded tie-break key (see [`Self::tiebreak_key`]), in
    /// deterministic (lexicographic `WorkerId`) order.
    ///
    /// This is the shape least-loaded selection actually wants: `O(k)` over
    /// the `k` candidates in that one bucket and nothing else. Because each
    /// `BucketEntry` carries its own copy of the key, the pass is one walk
    /// over contiguous memory with no per-candidate lookup — strictly
    /// cheaper per element than the full-population scan this index
    /// replaced, on a strictly smaller set. Python's equivalent loop pays a
    /// dictionary lookup per candidate that this does not.
    pub fn tiebreak_candidates_at_load(
        &self,
        load: u64,
    ) -> impl Iterator<Item = (&WorkerId, (u32, u64, Tick))> {
        self.bucket(load).map(|entry| (&entry.id, entry.tiebreak))
    }

    /// Current active-credit load for a worker.
    pub fn load(&self, worker: &WorkerId) -> Result<u64, RouterError> {
        self.record(worker)
            .map(WorkerRecord::load)
            .ok_or_else(|| RouterError::UnknownWorker(worker.clone()))
    }

    // ---------------------------------------------------------------
    // Active-credit sets
    // ---------------------------------------------------------------

    /// Reserve a credit as active on its worker, raising its load and
    /// updating its fairness tie-break counters (`virtual_sent_credits`,
    /// `last_sent_at`) atomically with the load change. Errors if the worker
    /// is unknown or the credit id is already active on that worker.
    ///
    /// The load change also moves the worker from its old bucket to the next
    /// one up, exactly as Python's `_track_credit_sent`. That transition may
    /// allocate — a bucket the index had pruned is rebuilt — and that cost is
    /// accepted deliberately: it is what keeps selection off an `O(W)` scan.
    /// It is bounded by the number of bucket transitions, which is one per
    /// dispatch regardless of how many workers exist.
    pub fn dispatch_credit(&mut self, reservation: CreditReservation) -> Result<(), RouterError> {
        let Ok(slot) = self.slot(&reservation.worker) else {
            return Err(RouterError::UnknownWorker(reservation.worker));
        };
        let record = &mut self.workers[slot];
        let credit = reservation.credit;
        if record.active_credits.contains_key(&credit) {
            return Err(RouterError::DuplicateCredit(reservation.worker, credit));
        }
        let old_load = record.load();
        record.virtual_sent_credits += 1;
        record.last_sent_at = reservation.dispatched_at;
        record.active_credits.insert(credit, reservation);
        let dispatchable = record.dispatchable;
        let entry = BucketEntry {
            id: record.id.clone(),
            tiebreak: record.tiebreak(),
        };
        if dispatchable {
            self.bucket_move(old_load, old_load + 1, entry);
        }
        Ok(())
    }

    /// Settle (remove) an active credit reservation, returning it. Returns
    /// `Ok(None)` if the credit was not active on the worker (a duplicate
    /// return); this is not an error, only an idempotent no-op.
    ///
    /// A real settlement moves the worker down one bucket, mirroring
    /// Python's `_track_credit_returned`. A
    /// duplicate return moves nothing, which is also why it cannot drive the
    /// index below the load the slot actually reports.
    pub fn settle_credit(
        &mut self,
        worker: &WorkerId,
        credit: CreditId,
    ) -> Result<Option<CreditReservation>, RouterError> {
        let Ok(slot) = self.slot(worker) else {
            return Err(RouterError::UnknownWorker(worker.clone()));
        };
        let record = &mut self.workers[slot];
        let old_load = record.load();
        let Some(reservation) = record.active_credits.remove(&credit) else {
            return Ok(None);
        };
        let dispatchable = record.dispatchable;
        let entry = BucketEntry {
            id: record.id.clone(),
            tiebreak: record.tiebreak(),
        };
        if dispatchable {
            // `remove` returned `Some`, so the map held at least one entry
            // and `old_load >= 1`; the decrement cannot underflow.
            self.bucket_move(old_load, old_load - 1, entry);
        }
        Ok(Some(reservation))
    }

    /// Whether a credit is currently active on a worker.
    pub fn is_active(&self, worker: &WorkerId, credit: CreditId) -> bool {
        self.record(worker)
            .is_some_and(|record| record.active_credits.contains_key(&credit))
    }

    /// Number of active credits on a worker.
    pub fn active_credit_count(&self, worker: &WorkerId) -> Result<usize, RouterError> {
        self.record(worker)
            .map(|record| record.active_credits.len())
            .ok_or_else(|| RouterError::UnknownWorker(worker.clone()))
    }

    /// Every currently-registered worker id, in ascending `WorkerId` order.
    ///
    /// Deterministic by construction: the slot vector is kept sorted, so a
    /// caller that needs a stable snapshot (e.g. a cancellation sweep) does
    /// not have to re-sort.
    pub fn worker_ids(&self) -> impl Iterator<Item = &WorkerId> {
        self.workers.iter().map(|record| &record.id)
    }

    /// Whether `worker` currently holds `credit` as an active reservation.
    pub fn holds_credit(&self, worker: &WorkerId, credit: CreditId) -> bool {
        self.record(worker)
            .is_some_and(|record| record.active_credits.contains_key(&credit))
    }

    /// The credit ids currently active on a worker, sorted for deterministic
    /// output regardless of internal hash-set layout.
    pub fn active_credit_ids(&self, worker: &WorkerId) -> Result<Vec<CreditId>, RouterError> {
        let record = self
            .record(worker)
            .ok_or_else(|| RouterError::UnknownWorker(worker.clone()))?;
        let mut ids: Vec<CreditId> = record.active_credits.keys().copied().collect();
        ids.sort();
        Ok(ids)
    }

    // ---------------------------------------------------------------
    // Sticky root / alias entries
    // ---------------------------------------------------------------

    /// Bind a session root correlation id to a worker with an initial
    /// refcount of 1 (the root request itself). Errors if the root already
    /// has a live binding or the worker is unknown.
    pub fn bind_sticky_root(
        &mut self,
        root: CorrelationId,
        worker: WorkerId,
    ) -> Result<(), RouterError> {
        if !self.is_registered(&worker) {
            return Err(RouterError::UnknownWorker(worker));
        }
        if self.sticky_roots.contains_key(&root) {
            return Err(RouterError::DuplicateStickyRoot(root));
        }
        self.sticky_roots.insert(
            root,
            StickyRootEntry {
                worker,
                ref_count: 1,
                parent_final_seen: false,
            },
        );
        Ok(())
    }

    /// Rebind an existing sticky root entry to a newly selected worker,
    /// leaving its refcount and `parent_final_seen` flag untouched. This is
    /// the "stale sticky worker" repair path: the entry's previously bound
    /// worker is no longer registered. Returns the previously bound
    /// worker id. Errors if the root has no entry or the new worker is
    /// unknown.
    pub fn rebind_sticky_root(
        &mut self,
        root: &CorrelationId,
        worker: WorkerId,
    ) -> Result<WorkerId, RouterError> {
        if !self.is_registered(&worker) {
            return Err(RouterError::UnknownWorker(worker));
        }
        let entry = self
            .sticky_roots
            .get_mut(root)
            .ok_or_else(|| RouterError::UnknownStickyRoot(root.clone()))?;
        Ok(std::mem::replace(&mut entry.worker, worker))
    }

    /// Whether a sticky root's owning session has had its own final turn
    /// observed (Python `parent_final_seen`).
    pub fn parent_final_seen(&self, root: &CorrelationId) -> Result<bool, RouterError> {
        self.sticky_roots
            .get(root)
            .map(|entry| entry.parent_final_seen)
            .ok_or_else(|| RouterError::UnknownStickyRoot(root.clone()))
    }

    /// Mark a sticky root's owning session final turn as observed.
    pub fn set_parent_final_seen(&mut self, root: &CorrelationId) -> Result<(), RouterError> {
        let entry = self
            .sticky_roots
            .get_mut(root)
            .ok_or_else(|| RouterError::UnknownStickyRoot(root.clone()))?;
        entry.parent_final_seen = true;
        Ok(())
    }

    /// The worker a sticky root is bound to, if the root has a live binding.
    pub fn sticky_root_worker(&self, root: &CorrelationId) -> Option<&WorkerId> {
        self.sticky_roots.get(root).map(|entry| &entry.worker)
    }

    /// The current FORK refcount for a sticky root.
    pub fn sticky_refcount(&self, root: &CorrelationId) -> Result<u32, RouterError> {
        self.sticky_roots
            .get(root)
            .map(|entry| entry.ref_count)
            .ok_or_else(|| RouterError::UnknownStickyRoot(root.clone()))
    }

    /// Increment a sticky root's FORK-child refcount. Purely mechanical:
    /// this crate does not decide when incrementing is valid under Python's
    /// transition rules, only performs the increment.
    pub fn increment_sticky_refcount(&mut self, root: &CorrelationId) -> Result<u32, RouterError> {
        let entry = self
            .sticky_roots
            .get_mut(root)
            .ok_or_else(|| RouterError::UnknownStickyRoot(root.clone()))?;
        entry.ref_count = entry.ref_count.saturating_add(1);
        Ok(entry.ref_count)
    }

    /// Decrement a sticky root's FORK-child refcount (saturating at zero).
    /// Does not evict the root; eviction timing belongs to the transition
    /// policy in [`crate::routing::transitions`], driven by
    /// [`Self::remove_sticky_root`].
    pub fn decrement_sticky_refcount(&mut self, root: &CorrelationId) -> Result<u32, RouterError> {
        let entry = self
            .sticky_roots
            .get_mut(root)
            .ok_or_else(|| RouterError::UnknownStickyRoot(root.clone()))?;
        entry.ref_count = entry.ref_count.saturating_sub(1);
        Ok(entry.ref_count)
    }

    /// Remove a sticky root binding, returning the worker it was bound to.
    pub fn remove_sticky_root(&mut self, root: &CorrelationId) -> Option<WorkerId> {
        Some(self.sticky_roots.remove(root)?.worker)
    }

    // ---------------------------------------------------------------
    // Fairness tie-break / active-session accounting
    // ---------------------------------------------------------------

    /// The least-loaded tie-break key for a worker, in Python's exact
    /// priority order: `(active_sessions, virtual_sent_credits,
    /// last_sent_at)`, lower wins. A stable, deterministic worker-identity
    /// tie-break beyond this tuple is the caller's responsibility (this
    /// crate never reaches for a wall clock or an unordered iteration to
    /// resolve a true tie).
    pub fn tiebreak_key(&self, worker: &WorkerId) -> Result<(u32, u64, Tick), RouterError> {
        self.record(worker)
            .map(WorkerRecord::tiebreak)
            .ok_or_else(|| RouterError::UnknownWorker(worker.clone()))
    }

    /// Current sticky-session count pinned to a worker.
    pub fn active_sessions(&self, worker: &WorkerId) -> Result<u32, RouterError> {
        self.record(worker)
            .map(|record| record.active_sessions)
            .ok_or_else(|| RouterError::UnknownWorker(worker.clone()))
    }

    /// Pin one more sticky session to a worker, raising tie-break priority 1
    /// (Python `active_sessions`).
    ///
    /// Takes no routing key: worker-loss reclamation reports evicted roots
    /// straight from `sticky_roots`, which is authoritative, so a per-worker
    /// mirror of those keys would be a second copy to keep in step and a
    /// `CorrelationId` clone on the routing path for nothing.
    pub fn increment_active_sessions(&mut self, worker: &WorkerId) -> Result<(), RouterError> {
        let record = self
            .record_mut(worker)
            .ok_or_else(|| RouterError::UnknownWorker(worker.clone()))?;
        record.active_sessions += 1;
        let (load, dispatchable, tiebreak) =
            (record.load(), record.dispatchable, record.tiebreak());
        if dispatchable {
            self.bucket_refresh_key(load, worker, tiebreak);
        }
        Ok(())
    }

    /// Unpin one sticky session from a worker (saturating decrement,
    /// mirroring Python's unchecked `-= 1` which this crate never allows to
    /// go negative).
    pub fn decrement_active_sessions(&mut self, worker: &WorkerId) -> Result<(), RouterError> {
        let record = self
            .record_mut(worker)
            .ok_or_else(|| RouterError::UnknownWorker(worker.clone()))?;
        record.active_sessions = record.active_sessions.saturating_sub(1);
        let (load, dispatchable, tiebreak) =
            (record.load(), record.dispatchable, record.tiebreak());
        if dispatchable {
            self.bucket_refresh_key(load, worker, tiebreak);
        }
        Ok(())
    }

    // ---------------------------------------------------------------
    // Cancellation state
    // ---------------------------------------------------------------

    /// Open (or extend) the drain window during which a worker loss carrying
    /// active work is treated as an expected consequence of cancellation
    /// rather than an anomaly. Mirrors Python's `_begin_cancellation_window`,
    /// called from `cancel_all_credits`.
    ///
    /// # Why a window and not a latch
    ///
    /// Suppression is **time-bounded rather than latched**, and that is the
    /// whole point of this shape. Cancellation is global — a sweep cancels
    /// every in-flight credit regardless of phase — while a phase boundary is
    /// per-phase, so under seamless phase overlap a warmup drain that cancels
    /// *after* profiling has already begun would latch suppression for the
    /// entire remaining run, silently disabling anomaly reporting exactly
    /// when it matters most. Python states this failure mode verbatim as the
    /// reason for the window.
    ///
    /// `drain_ticks` is expressed in the **caller's own tick unit**, and this
    /// is one of the four functions in the crate (with [`Self::stale_workers`],
    /// [`Self::begin_stale_sweep`], and
    /// [`crate::routing::transitions::sweep_stale_workers`]) that treat a [`Tick`]
    /// difference as an elapsed quantity rather than as pure ordering. A
    /// clock-backed caller
    /// passes a real duration; a caller whose ticks are a plain operation
    /// counter passes an operation budget, which still bounds the window and
    /// still prevents the latch, but is not elapsed time. See [`Tick`].
    pub fn request_cancellation(&mut self, at: Tick, drain_ticks: u64) {
        self.cancellation_window_until = Some(Tick(at.0.saturating_add(drain_ticks)));
    }

    /// Close the cancellation drain window immediately, the way Python's
    /// `begin_phase` does at the start of every phase.
    ///
    /// Python's own comment explains why closing it is safe even while a
    /// previous phase is still draining: suppression is time-bounded rather
    /// than per-phase state, so clearing it only re-enables reporting the
    /// draining phase would have earned anyway.
    ///
    /// Python's paired `end_phase` is
    /// deliberately not ported: it is an empty hook there, kept only because
    /// its runner sequences it against a return-drain wait. This crate holds
    /// no per-phase state either, so porting it would add a public no-op with
    /// no caller.
    pub fn begin_phase(&mut self) {
        self.cancellation_window_until = None;
    }

    /// Whether a cancellation drain is still expected to be in progress as of
    /// `now` (Python's `_cancellation_pending` property).
    pub fn is_cancellation_pending(&self, now: Tick) -> bool {
        self.cancellation_window_until
            .is_some_and(|until| now < until)
    }

    /// Mark that the run has issued and retired every credit it intends to,
    /// so an ordinary teardown removal of a worker that still owns sticky
    /// state is not reported as a loss (Python `mark_credits_complete`).
    pub fn mark_credits_complete(&mut self) {
        self.credits_complete = true;
    }

    /// Whether the run's credits are already complete.
    pub fn is_credits_complete(&self) -> bool {
        self.credits_complete
    }

    /// Whether either teardown condition — a cancellation drain in progress,
    /// or the run's credits already complete — is currently in force.
    ///
    /// The two are always consulted together in Python; pairing them here
    /// keeps a caller from porting only one of them.
    pub fn is_teardown_expected(&self, now: Tick) -> bool {
        self.credits_complete || self.is_cancellation_pending(now)
    }

    // ---------------------------------------------------------------
    // Terminally-lost workers
    // ---------------------------------------------------------------

    /// Record that a worker's loss has been reported as terminal.
    ///
    /// Python adds to `_terminally_lost_workers` exactly when
    /// `_unregister_worker` concludes real work was lost.
    pub fn mark_terminally_lost(&mut self, worker: WorkerId) {
        self.terminally_lost.insert(worker);
    }

    /// Whether a worker has already been reported as terminally lost.
    ///
    /// Python refuses to re-register such a worker for the reason its
    /// `note_worker_heartbeat` docstring gives: the worker's sticky
    /// aliases have been discarded and its loss has been reported, so a late
    /// announcement cannot safely restore it to routing. That is stronger
    /// here than in Python, because this crate has already emitted real
    /// terminal returns for every credit the worker held.
    pub fn is_terminally_lost(&self, worker: &WorkerId) -> bool {
        self.terminally_lost.contains(worker)
    }

    /// Mark a credit as cancellation-requested.
    pub fn mark_cancelled(&mut self, credit: CreditId) {
        self.cancelled_credits.insert(credit);
    }

    /// Whether a credit has a pending cancellation request.
    ///
    /// The flag itself is live: [`crate::routing::transitions::cancel_all_credits`]
    /// sets it and [`crate::routing::transitions::settle_credit`] clears it, both on
    /// production paths. This *query* has no consumer outside this crate's
    /// tests — nothing yet asks "is this particular credit cancelled?" between
    /// the sweep and the return. It is retained with the rest of the
    /// cancellation surface; see the FORK-refcount note in
    /// [`crate::routing::transitions`].
    pub fn is_cancelled(&self, credit: CreditId) -> bool {
        self.cancelled_credits.contains(&credit)
    }

    /// Clear a credit's cancellation-requested flag (e.g. once its return
    /// has been observed). Returns whether the flag had been set.
    pub fn clear_cancelled(&mut self, credit: CreditId) -> bool {
        self.cancelled_credits.remove(&credit)
    }

    // ---------------------------------------------------------------
    // Deferred no_request
    // ---------------------------------------------------------------

    /// Defer a worker that asked for work when none was available. Returns
    /// whether the worker was newly deferred (idempotent: a worker already
    /// in the queue is not enqueued twice).
    pub fn defer_no_request(&mut self, worker: WorkerId) -> Result<bool, RouterError> {
        if !self.is_registered(&worker) {
            return Err(RouterError::UnknownWorker(worker));
        }
        if !self.deferred_no_request_set.insert(worker.clone()) {
            return Ok(false);
        }
        self.deferred_no_request.push_back(worker);
        Ok(true)
    }

    /// Pop the earliest-deferred worker (FIFO), if any.
    pub fn take_deferred(&mut self) -> Option<WorkerId> {
        let worker = self.deferred_no_request.pop_front()?;
        self.deferred_no_request_set.remove(&worker);
        Some(worker)
    }

    /// Whether a worker is currently in the deferred `no_request` queue.
    pub fn is_deferred(&self, worker: &WorkerId) -> bool {
        self.deferred_no_request_set.contains(worker)
    }

    /// Remove a specific worker from the deferred queue, if present.
    pub fn cancel_deferred(&mut self, worker: &WorkerId) -> bool {
        if !self.deferred_no_request_set.remove(worker) {
            return false;
        }
        self.deferred_no_request.retain(|w| w != worker);
        true
    }

    /// Workers whose most recent liveness signal (heartbeat, or
    /// registration if no heartbeat has ever been observed) is strictly
    /// older than `threshold_ticks` relative to `now`. Sorted by `WorkerId`
    /// for deterministic eviction order.
    ///
    /// Read-only: evicts nothing. This is Python's
    /// `_stale_worker_candidates`, split out
    /// for the same reason Python splits it — so the periodic sweep can see
    /// who *would* be evicted and apply its own two-strike confirmation
    /// before removing anyone. The caller
    /// drives eviction through the same [`Self::worker_loss`] path as an
    /// explicit unregister, so there is only one worker-removal mechanism.
    ///
    /// The "no heartbeat yet" case reads `registered_at` rather than
    /// disabling the check, which is Python's own fix: leaving the baseline at
    /// the epoch made a worker that died inside its first heartbeat interval
    /// immortal, and the run hung waiting for returns that could not arrive.
    ///
    /// # The caller must supply time-like ticks
    ///
    /// This is one of four functions in the crate that treat a *difference
    /// between* two [`Tick`]s as an elapsed quantity rather than as pure
    /// ordering: the other three are [`Self::begin_stale_sweep`],
    /// [`Self::request_cancellation`], and
    /// [`crate::routing::transitions::sweep_stale_workers`] (which wraps this one).
    /// `Tick` is otherwise an opaque monotonic ordinal, and two of this repository's
    /// three consumers legitimately mint it from a plain sequence counter —
    /// see [`Tick`]'s own documentation. Such a counter must never reach here:
    /// `now - baseline` would then be "credits routed since registration",
    /// silently compared against a wall-clock threshold. Only a caller whose
    /// ticks come from a real clock (as `aiperf_engine::distributed`'s
    /// `ControllerCreditRouter` does) may call this.
    pub fn stale_workers(&self, now: Tick, threshold_ticks: u64) -> Vec<WorkerId> {
        // Slot order is already ascending `WorkerId` order, so the result
        // comes out sorted without a second pass.
        self.workers
            .iter()
            .filter(|record| {
                let baseline = record.last_heartbeat.unwrap_or(record.registered_at);
                now.0.saturating_sub(baseline.0) > threshold_ticks
            })
            .map(|record| record.id.clone())
            .collect()
    }

    /// Open one periodic stale sweep at `now`, applying Python's
    /// delayed-sweep guard.
    ///
    /// Staleness is silence measured by *this* loop, so a stall in the
    /// router's own loop makes every worker look stale simultaneously even
    /// though all of them are alive and heartbeating. When the gap since the
    /// previous sweep exceeds `max_gap_ticks`, the round is forgiven outright
    /// and accumulated strikes are dropped, so a recovering loop starts its
    /// two-strike confirmation from scratch rather than evicting the whole
    /// pool on its first catch-up tick.
    ///
    /// `max_gap_ticks` is in the caller's own tick unit and must be
    /// meaningful as elapsed time; a caller with no periodic schedule to be
    /// late against has nothing to compare and should not drive this at all.
    /// The first sweep after construction or after a suppressed round has no
    /// previous sweep to measure and always proceeds, which is why
    /// [`Self::suppress_stale_sweep`] exists.
    pub fn begin_stale_sweep(&mut self, now: Tick, max_gap_ticks: u64) -> StaleSweepAdmission {
        let previous = self.last_stale_sweep.replace(now);
        let Some(previous) = previous else {
            return StaleSweepAdmission::Proceed;
        };
        let gap_ticks = now.0.saturating_sub(previous.0);
        if gap_ticks > max_gap_ticks {
            self.stale_strikes.clear();
            return StaleSweepAdmission::DelayedByOwnLoop { gap_ticks };
        }
        StaleSweepAdmission::Proceed
    }

    /// Record that a sweep was skipped for teardown, so the *next* sweep does
    /// not read the suppressed span as a stalled loop.
    pub fn suppress_stale_sweep(&mut self) {
        self.last_stale_sweep = None;
    }

    /// Apply two-strike (or `confirmations`-strike) confirmation to one
    /// sweep's stale candidates, returning the workers whose eviction is now
    /// confirmed.
    ///
    /// A worker that has heartbeated since the last sweep is no longer a
    /// candidate and loses its strike outright, so a later stall starts
    /// fresh. A worker still past the cutoff accrues one strike per sweep and
    /// is returned only once it reaches `confirmations`, at which point its
    /// strike record is cleared.
    ///
    /// This exists because the router has no process ground truth — it runs
    /// in a different process than any service watchdog — so persistence
    /// across two independent sweeps is the closest in-process approximation
    /// of a watchdog's "the process is still there" check. It matters more
    /// here than in Python: this port's fail-fast divergence terminates every
    /// credit an evicted worker held rather than reassigning them, so a
    /// first-sweep eviction of a worker that was only briefly stalled is
    /// strictly worse than Python's.
    ///
    /// `confirmations <= 1` evicts on the first sweep, i.e. disables the
    /// guard. Cost is `O(c + s)` in the candidate count `c` and the retained
    /// strike count `s`, both bounded by the worker population and neither
    /// touching the load-bucket index.
    pub fn confirm_stale_candidates(
        &mut self,
        candidates: &[WorkerId],
        confirmations: u32,
    ) -> Vec<WorkerId> {
        // Set-membership rather than a linear `contains` per retained entry:
        // one sweep can legitimately nominate every worker at once (that is
        // precisely the delayed-loop shape above), and an `O(strikes ×
        // candidates)` prune would be quadratic in the worker count on the
        // one sweep where it is least affordable.
        let nominated: HashSet<&WorkerId> = candidates.iter().collect();
        self.stale_strikes
            .retain(|worker, _| nominated.contains(worker));
        let mut confirmed = Vec::new();
        for worker in candidates {
            let strikes = self
                .stale_strikes
                .get(worker)
                .copied()
                .unwrap_or(0)
                .saturating_add(1);
            if strikes < confirmations.max(1) {
                self.stale_strikes.insert(worker.clone(), strikes);
                continue;
            }
            self.stale_strikes.remove(worker);
            confirmed.push(worker.clone());
        }
        confirmed
    }

    /// Whether a worker currently carries an unconfirmed staleness strike.
    pub fn has_stale_strike(&self, worker: &WorkerId) -> bool {
        self.stale_strikes.contains_key(worker)
    }

    // ---------------------------------------------------------------
    // Worker loss
    // ---------------------------------------------------------------

    /// Remove a worker and reclaim everything it owned: its slot,
    /// active-credit reservations, sticky root bindings, and any deferred
    /// `no_request` entry. Returns what was reclaimed so the caller can
    /// settle orphaned credits as worker-loss terminal returns; the
    /// settlement policy itself lives in [`crate::routing::transitions`].
    ///
    /// A no-op (empty outcome) if the worker was never registered — worker
    /// loss must be safe to report more than once.
    ///
    /// Removing the slot shifts every higher slot down one position, which
    /// keeps the vector sorted without re-sorting it. This is one of the two
    /// operations (with [`Self::register_worker`]) that change the worker
    /// count at all, and neither is on the routing hot path.
    ///
    /// Dropping the worker's bucket membership is a single `O(log D + k)`
    /// removal, and pruning an emptied bucket is what re-establishes the new
    /// minimum. Python needs a fallback `min(...)` rescan over its whole
    /// worker cache here when the removed worker vacated the minimum bucket;
    /// an ordered index has nothing to recompute, so even this infrequent path
    /// never becomes `O(W)`.
    pub fn worker_loss(&mut self, worker: &WorkerId) -> WorkerLossOutcome {
        let Ok(slot) = self.slot(worker) else {
            return WorkerLossOutcome::default();
        };
        let record = self.workers.remove(slot);
        if record.dispatchable {
            self.bucket_remove(record.active_credits.len() as u64, worker);
        }
        self.cancel_deferred(worker);
        // A removed worker can no longer be a stale candidate, so its strike
        // record would otherwise outlive it and mis-seed a re-registration.
        self.stale_strikes.remove(worker);

        let mut active_credits: Vec<CreditReservation> =
            record.active_credits.into_values().collect();
        active_credits.sort_by_key(|reservation| reservation.credit);
        for reservation in &active_credits {
            self.cancelled_credits.remove(&reservation.credit);
        }

        let mut evicted_sticky_roots: Vec<CorrelationId> = self
            .sticky_roots
            .iter()
            .filter(|(_, entry)| &entry.worker == worker)
            .map(|(root, _)| root.clone())
            .collect();
        evicted_sticky_roots.sort();
        for root in &evicted_sticky_roots {
            self.sticky_roots.remove(root);
        }
        WorkerLossOutcome {
            worker: Some(worker.clone()),
            active_credits,
            evicted_sticky_roots,
        }
    }
}

#[cfg(test)]
impl RouterState {
    /// Test-only: detach a sticky root's worker pointer without going
    /// through worker removal, so `transitions` tests can exercise the
    /// "stale sticky worker" repair branch in [`crate::routing::transitions`].
    ///
    /// [`Self::worker_loss`] always evicts every sticky root it owns in the
    /// same step, so a live entry pointing at an unregistered worker cannot
    /// arise through the public API. Python has the same property (its
    /// `_unregister_worker` also pops owned sessions) but still guards
    /// against it defensively (`sticky_worker_id in self._workers`); this
    /// backdoor exists purely so that ported defensive branch has real unit
    /// coverage instead of being untestable dead code.
    pub(crate) fn test_only_detach_sticky_root_worker(&mut self, root: &CorrelationId) {
        if let Some(entry) = self.sticky_roots.get_mut(root) {
            entry.worker = WorkerId::from("unregistered-ghost-for-test");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reservation(
        worker: &WorkerId,
        credit: u64,
        correlation: &str,
        at: u64,
    ) -> CreditReservation {
        CreditReservation {
            worker: worker.clone(),
            credit: CreditId(credit),
            correlation_id: CorrelationId::from(correlation),
            dispatched_at: Tick(at),
        }
    }

    /// The oracle the bucket index is judged against: the `O(W)` full scan
    /// the implementation does not perform, kept here because a
    /// brute-force answer is exactly what a test should compare an index to.
    /// Asserts the complete index invariant — key set, per-bucket membership,
    /// ascending id order within a bucket, no empty buckets — plus the three
    /// public readers derived from it.
    fn assert_index_matches_scan(state: &RouterState) {
        let mut expected: BTreeMap<u64, Vec<BucketEntry>> = BTreeMap::new();
        for record in &state.workers {
            if record.dispatchable {
                expected
                    .entry(record.load())
                    .or_default()
                    .push(BucketEntry {
                        id: record.id.clone(),
                        tiebreak: record.tiebreak(),
                    });
            }
        }
        for bucket in expected.values_mut() {
            bucket.sort_by(|left, right| left.id.cmp(&right.id));
        }
        assert_eq!(
            state.load_buckets, expected,
            "load-bucket index disagrees with a full scan of the worker slots"
        );
        assert!(
            state.load_buckets.values().all(|bucket| !bucket.is_empty()),
            "an empty bucket would break `first_key_value` as the minimum"
        );

        let scanned_min = state
            .workers
            .iter()
            .filter(|record| record.dispatchable)
            .map(WorkerRecord::load)
            .min();
        assert_eq!(state.min_load(), scanned_min);
        let expected_min_workers: Vec<&WorkerId> = scanned_min
            .map(|load| expected[&load].iter().map(|entry| &entry.id).collect())
            .unwrap_or_default();
        assert_eq!(
            state.min_loaded_workers().collect::<Vec<_>>(),
            expected_min_workers
        );
        for (&load, bucket) in &expected {
            assert_eq!(
                state.workers_at_load(load).collect::<Vec<_>>(),
                bucket.iter().map(|entry| &entry.id).collect::<Vec<_>>()
            );
            assert_eq!(
                state.tiebreak_candidates_at_load(load).collect::<Vec<_>>(),
                bucket
                    .iter()
                    .map(|entry| (&entry.id, entry.tiebreak))
                    .collect::<Vec<_>>(),
                "candidates must stay ascending by WorkerId and carry live tie-break keys"
            );
            // The duplicated key must equal what the slot itself reports;
            // this is the drift the `BucketEntry` copy could otherwise hide.
            for entry in bucket {
                assert_eq!(state.tiebreak_key(&entry.id).unwrap(), entry.tiebreak);
            }
        }
    }

    #[test]
    fn register_worker_is_idempotent_rejecting_and_starts_at_zero_load() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");

        assert!(!state.is_registered(&worker));
        state.register_worker(worker.clone(), Tick(7)).unwrap();
        assert!(state.is_registered(&worker));
        assert!(state.is_dispatchable(&worker));
        assert_eq!(state.load(&worker).unwrap(), 0);
        assert_eq!(state.min_loaded_workers().count(), 1);
        assert_eq!(state.registered_at(&worker).unwrap(), Tick(7));

        let err = state.register_worker(worker.clone(), Tick(1)).unwrap_err();
        assert_eq!(err, RouterError::DuplicateWorker(worker));
    }

    #[test]
    fn unregistered_worker_queries_error_or_report_false_not_panic() {
        let state = RouterState::new();
        let worker = WorkerId::from("ghost");
        assert!(!state.is_registered(&worker));
        assert!(!state.is_dispatchable(&worker));
        assert_eq!(
            state.load(&worker).unwrap_err(),
            RouterError::UnknownWorker(worker)
        );
    }

    #[test]
    fn worker_loss_removes_load_bucket_membership_and_is_idempotent() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();
        assert_eq!(state.min_loaded_workers().count(), 1);

        let outcome = state.worker_loss(&worker);
        assert_eq!(outcome.worker, Some(worker.clone()));
        assert!(outcome.active_credits.is_empty());
        assert!(outcome.evicted_sticky_roots.is_empty());
        assert!(!state.is_registered(&worker));
        assert!(state.min_loaded_workers().next().is_none());

        // Reporting the same loss twice is a safe no-op, not an error.
        let second = state.worker_loss(&worker);
        assert_eq!(second, WorkerLossOutcome::default());
    }

    #[test]
    fn min_load_bucket_membership_tracks_dispatch_and_settle() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();

        // Both start at load 0.
        assert_eq!(state.min_load(), Some(0));
        assert_eq!(state.min_loaded_workers().collect::<Vec<_>>(), vec![&a, &b]);

        // Dispatching to `a` moves it to the load-1 bucket; `b` is now the
        // sole minimum.
        state
            .dispatch_credit(reservation(&a, 1, "root-1", 0))
            .unwrap();
        assert_eq!(state.load(&a).unwrap(), 1);
        assert_eq!(state.min_load(), Some(0));
        assert_eq!(state.min_loaded_workers().collect::<Vec<_>>(), vec![&b]);
        assert_eq!(state.workers_at_load(1).collect::<Vec<_>>(), vec![&a]);

        // A duplicate credit id on the same worker is rejected and does not
        // perturb load.
        let err = state
            .dispatch_credit(reservation(&a, 1, "root-2", 1))
            .unwrap_err();
        assert_eq!(err, RouterError::DuplicateCredit(a.clone(), CreditId(1)));
        assert_eq!(state.load(&a).unwrap(), 1);

        // Settling `a`'s credit returns it to the shared minimum bucket.
        let settled = state.settle_credit(&a, CreditId(1)).unwrap().unwrap();
        assert_eq!(settled.correlation_id, CorrelationId::from("root-1"));
        assert_eq!(state.load(&a).unwrap(), 0);
        assert_eq!(state.min_load(), Some(0));
        assert_eq!(state.min_loaded_workers().collect::<Vec<_>>(), vec![&a, &b]);

        // Settling an already-settled (duplicate) credit is a no-op, not an
        // error.
        assert_eq!(state.settle_credit(&a, CreditId(1)).unwrap(), None);
    }

    #[test]
    fn non_dispatchable_worker_is_excluded_from_min_load_selection() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();

        // Load up `b` so `a` alone is the minimum once drained.
        state
            .dispatch_credit(reservation(&b, 1, "root", 0))
            .unwrap();
        assert_eq!(state.min_loaded_workers().collect::<Vec<_>>(), vec![&a]);

        state.set_dispatchable(&a, false).unwrap();
        assert!(!state.is_dispatchable(&a));
        // `a` no longer at 0 for selection purposes even though `b`'s only
        // presence is the load-1 bucket: no dispatchable worker remains at
        // load 0, so the minimum reported is now `b`'s bucket.
        assert_eq!(state.min_load(), Some(1));
        assert_eq!(state.min_loaded_workers().collect::<Vec<_>>(), vec![&b]);

        state.set_dispatchable(&a, true).unwrap();
        assert_eq!(state.min_load(), Some(0));
        assert_eq!(state.min_loaded_workers().collect::<Vec<_>>(), vec![&a]);
    }

    /// The index must survive a long interleaving of every operation that
    /// touches it, judged against the answer a full scan would have given.
    /// This is the direct replacement for trusting a single flat scan: the
    /// scan is now only the test oracle, not the implementation.
    #[test]
    fn bucket_index_agrees_with_a_full_scan_across_every_mutation() {
        let workers: Vec<WorkerId> = (0..8)
            .map(|index| WorkerId::from(format!("worker-{index:02}")))
            .collect();
        let mut state = RouterState::new();
        for worker in &workers {
            state.register_worker(worker.clone(), Tick(0)).unwrap();
        }

        // A deterministic, deliberately lumpy script: dispatches and settles
        // that leave several distinct load levels occupied, dispatchability
        // toggled under load, and a worker lost while it is the sole
        // occupant of the minimum bucket.
        let mut credit = 0u64;
        let mut live: Vec<(WorkerId, CreditId)> = Vec::new();
        for (index, worker) in workers.iter().enumerate() {
            for _ in 0..index {
                credit += 1;
                state
                    .dispatch_credit(reservation(worker, credit, "script", credit))
                    .unwrap();
                live.push((worker.clone(), CreditId(credit)));
            }
            assert_index_matches_scan(&state);
        }

        // Session pinning moves a worker's tie-break key without moving its
        // load, which is the one way the duplicated key in a bucket entry
        // could go stale.
        state.increment_active_sessions(&workers[3]).unwrap();
        assert_index_matches_scan(&state);
        state.increment_active_sessions(&workers[3]).unwrap();
        assert_index_matches_scan(&state);
        state.decrement_active_sessions(&workers[3]).unwrap();
        assert_index_matches_scan(&state);

        state.set_dispatchable(&workers[0], false).unwrap();
        assert_index_matches_scan(&state);
        state.set_dispatchable(&workers[1], false).unwrap();
        assert_index_matches_scan(&state);
        // Re-marking an already-non-dispatchable worker must not double-remove
        // or resurrect bucket membership.
        state.set_dispatchable(&workers[1], false).unwrap();
        assert_index_matches_scan(&state);
        state.set_dispatchable(&workers[0], true).unwrap();
        assert_index_matches_scan(&state);
        // A key change while draining must not resurrect bucket membership,
        // and must still be live once the worker rejoins.
        state.increment_active_sessions(&workers[1]).unwrap();
        assert_index_matches_scan(&state);

        // Settle everything back down, including on a draining worker whose
        // load must still be tracked while it holds no bucket membership.
        for (worker, credit) in live.drain(..) {
            state.settle_credit(&worker, credit).unwrap();
            assert_index_matches_scan(&state);
        }

        // The draining worker rejoins at the load it drained to.
        state.set_dispatchable(&workers[1], true).unwrap();
        assert_index_matches_scan(&state);

        // Worker loss, including the case the index must handle without a
        // rescan: the removed worker is the sole occupant of the minimum.
        state
            .dispatch_credit(reservation(&workers[2], 900, "loss", 900))
            .unwrap();
        for worker in workers.iter().skip(3) {
            state
                .dispatch_credit(reservation(worker, 901 + credit, "loss", 901))
                .unwrap();
            credit += 1;
        }
        assert_index_matches_scan(&state);
        for worker in &workers {
            state.worker_loss(worker);
            assert_index_matches_scan(&state);
        }
        assert_eq!(state.min_load(), None);
    }

    /// Selection must consult only the minimum-load bucket, never the whole
    /// worker population. Proven by construction rather than by timing: the
    /// candidate set the tie-break sees is exactly the bucket, so it stays
    /// the same size as the worker count grows by two orders of magnitude.
    #[test]
    fn selection_candidate_set_does_not_grow_with_the_total_worker_count() {
        fn candidates_at_min(total: usize) -> usize {
            let mut state = RouterState::new();
            let workers: Vec<WorkerId> = (0..total)
                .map(|index| WorkerId::from(format!("worker-{index:05}")))
                .collect();
            for worker in &workers {
                state.register_worker(worker.clone(), Tick(0)).unwrap();
            }
            // Push every worker but the first two up to load 1, leaving a
            // two-occupant minimum bucket no matter how large `total` is.
            for (index, worker) in workers.iter().enumerate().skip(2) {
                state
                    .dispatch_credit(reservation(worker, index as u64, "spread", 0))
                    .unwrap();
            }
            assert_eq!(state.min_load(), Some(0));
            state.tiebreak_candidates_at_load(0).count()
        }

        assert_eq!(candidates_at_min(8), 2);
        assert_eq!(candidates_at_min(64), 2);
        assert_eq!(candidates_at_min(512), 2);
    }

    #[test]
    fn sticky_root_insertion_and_lookup() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();

        let root = CorrelationId::from("root-session");
        state
            .bind_sticky_root(root.clone(), worker.clone())
            .unwrap();
        assert_eq!(state.sticky_root_worker(&root), Some(&worker));
        assert_eq!(state.sticky_refcount(&root).unwrap(), 1);

        // Binding a root twice is rejected.
        let err = state
            .bind_sticky_root(root.clone(), worker.clone())
            .unwrap_err();
        assert_eq!(err, RouterError::DuplicateStickyRoot(root.clone()));

        // Binding a root to an unregistered worker is rejected.
        let ghost = WorkerId::from("ghost");
        let err2 = state
            .bind_sticky_root(CorrelationId::from("other"), ghost.clone())
            .unwrap_err();
        assert_eq!(err2, RouterError::UnknownWorker(ghost));

        // Refcount increments/decrements are mechanical and saturate at 0.
        assert_eq!(state.increment_sticky_refcount(&root).unwrap(), 2);
        assert_eq!(state.decrement_sticky_refcount(&root).unwrap(), 1);
        assert_eq!(state.decrement_sticky_refcount(&root).unwrap(), 0);
        assert_eq!(state.decrement_sticky_refcount(&root).unwrap(), 0);

        assert_eq!(state.remove_sticky_root(&root), Some(worker.clone()));
        assert_eq!(state.remove_sticky_root(&root), None);

        let unknown = CorrelationId::from("never-bound");
        assert_eq!(
            state.sticky_refcount(&unknown).unwrap_err(),
            RouterError::UnknownStickyRoot(unknown)
        );
    }

    #[test]
    fn worker_loss_removes_owned_active_credits_and_sticky_roots() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();

        state
            .dispatch_credit(reservation(&a, 1, "root-1", 0))
            .unwrap();
        state
            .dispatch_credit(reservation(&a, 2, "root-1", 1))
            .unwrap();
        state
            .dispatch_credit(reservation(&b, 3, "root-2", 2))
            .unwrap();

        let root1 = CorrelationId::from("root-1");
        let root2 = CorrelationId::from("root-2");
        state.bind_sticky_root(root1.clone(), a.clone()).unwrap();
        state.bind_sticky_root(root2.clone(), b.clone()).unwrap();
        state.mark_cancelled(CreditId(1));

        let outcome = state.worker_loss(&a);
        assert_eq!(outcome.worker, Some(a.clone()));
        assert_eq!(
            outcome
                .active_credits
                .iter()
                .map(|r| r.credit)
                .collect::<Vec<_>>(),
            vec![CreditId(1), CreditId(2)]
        );
        assert_eq!(outcome.evicted_sticky_roots, vec![root1.clone()]);

        // Everything `a` owned is gone; `b` and its state are untouched.
        assert!(!state.is_registered(&a));
        assert_eq!(state.sticky_root_worker(&root1), None);
        assert!(!state.is_cancelled(CreditId(1)));
        assert_eq!(state.sticky_root_worker(&root2), Some(&b));
        assert!(state.is_active(&b, CreditId(3)));
        assert_eq!(state.active_credit_count(&b).unwrap(), 1);
    }

    #[test]
    fn cancellation_flags_are_set_queried_and_cleared() {
        let mut state = RouterState::new();
        let credit = CreditId(42);
        assert!(!state.is_cancelled(credit));
        state.mark_cancelled(credit);
        assert!(state.is_cancelled(credit));
        assert!(state.clear_cancelled(credit));
        assert!(!state.is_cancelled(credit));
        assert!(!state.clear_cancelled(credit));
    }

    #[test]
    fn deferred_no_request_queue_is_fifo_deduped_and_worker_loss_safe() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();

        assert!(state.defer_no_request(a.clone()).unwrap());
        assert!(state.defer_no_request(b.clone()).unwrap());
        // Re-deferring an already-deferred worker is a no-op.
        assert!(!state.defer_no_request(a.clone()).unwrap());
        assert!(state.is_deferred(&a));

        assert_eq!(state.take_deferred(), Some(a.clone()));
        assert!(!state.is_deferred(&a));
        assert_eq!(state.take_deferred(), Some(b.clone()));
        assert_eq!(state.take_deferred(), None);

        // A worker lost while deferred is cleanly dropped from the queue.
        state.defer_no_request(a.clone()).unwrap();
        state.worker_loss(&a);
        assert!(!state.is_deferred(&a));

        let ghost = WorkerId::from("ghost");
        assert_eq!(
            state.defer_no_request(ghost.clone()).unwrap_err(),
            RouterError::UnknownWorker(ghost)
        );
    }

    /// The regression Python's own hardening commit names: a cancellation
    /// opened in one phase must not suppress reporting for the rest of the
    /// run.
    #[test]
    fn the_cancellation_window_expires_and_a_phase_boundary_closes_it_early() {
        let mut state = RouterState::new();
        assert!(!state.is_cancellation_pending(Tick(0)));

        state.request_cancellation(Tick(100), 50);
        assert!(state.is_cancellation_pending(Tick(100)));
        assert!(state.is_cancellation_pending(Tick(149)));
        // The deadline itself is past the window: suppression covers exactly
        // the drain the caller waits out, not one tick more.
        assert!(!state.is_cancellation_pending(Tick(150)));
        assert!(!state.is_cancellation_pending(Tick(10_000)));

        // A second cancellation extends the window from its own instant.
        state.request_cancellation(Tick(200), 50);
        assert!(state.is_cancellation_pending(Tick(240)));

        // A phase boundary closes it immediately, mid-window.
        state.begin_phase();
        assert!(!state.is_cancellation_pending(Tick(240)));
    }

    #[test]
    fn credits_complete_is_a_separate_teardown_condition_from_cancellation() {
        let mut state = RouterState::new();
        assert!(!state.is_teardown_expected(Tick(0)));
        state.mark_credits_complete();
        assert!(state.is_credits_complete());
        assert!(state.is_teardown_expected(Tick(0)));
        // Unlike the cancellation window, completion does not expire, and a
        // phase boundary does not clear it.
        state.begin_phase();
        assert!(state.is_teardown_expected(Tick(u64::MAX)));
    }

    #[test]
    fn a_terminally_lost_worker_is_remembered_across_removal() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();
        assert!(!state.is_terminally_lost(&worker));
        state.worker_loss(&worker);
        state.mark_terminally_lost(worker.clone());
        assert!(state.is_terminally_lost(&worker));
    }

    /// Two-strike confirmation, including the "recovered between sweeps"
    /// case that is the whole reason the guard exists.
    #[test]
    fn stale_confirmation_needs_two_consecutive_sweeps_and_recovery_clears_it() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();

        // Sweep 1: both look stale, neither is confirmed.
        let candidates = vec![a.clone(), b.clone()];
        assert!(state.confirm_stale_candidates(&candidates, 2).is_empty());
        assert!(state.has_stale_strike(&a));
        assert!(state.has_stale_strike(&b));

        // Sweep 2: `b` heartbeated in between and is no longer nominated, so
        // it loses its strike; `a` is confirmed.
        assert_eq!(
            state.confirm_stale_candidates(std::slice::from_ref(&a), 2),
            vec![a.clone()]
        );
        assert!(
            !state.has_stale_strike(&a),
            "a confirmed strike is consumed"
        );
        assert!(!state.has_stale_strike(&b), "recovery drops the strike");

        // `b` stalling again starts from zero rather than resuming at one.
        assert!(
            state
                .confirm_stale_candidates(std::slice::from_ref(&b), 2)
                .is_empty()
        );

        // One confirmation means evict on sight.
        assert_eq!(
            state.confirm_stale_candidates(std::slice::from_ref(&b), 1),
            vec![b.clone()]
        );
    }

    #[test]
    fn a_stale_strike_does_not_survive_the_worker_it_belongs_to() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();
        assert!(
            state
                .confirm_stale_candidates(std::slice::from_ref(&worker), 2)
                .is_empty()
        );
        assert!(state.has_stale_strike(&worker));
        state.worker_loss(&worker);
        assert!(!state.has_stale_strike(&worker));
    }

    /// The delayed-sweep guard: a sweep whose own tick was late forgives the
    /// round outright, so a stalled router loop cannot evict a healthy pool.
    #[test]
    fn a_late_sweep_forgives_the_round_and_drops_accumulated_strikes() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();

        // The first sweep has no predecessor to be late against.
        assert_eq!(
            state.begin_stale_sweep(Tick(1_000), 300),
            StaleSweepAdmission::Proceed
        );
        assert!(
            state
                .confirm_stale_candidates(std::slice::from_ref(&worker), 2)
                .is_empty()
        );
        assert!(state.has_stale_strike(&worker));

        // An on-schedule sweep proceeds and would confirm.
        assert_eq!(
            state.begin_stale_sweep(Tick(1_200), 300),
            StaleSweepAdmission::Proceed
        );
        assert!(state.has_stale_strike(&worker));

        // A late one does not, and clears the strike so confirmation restarts.
        assert_eq!(
            state.begin_stale_sweep(Tick(9_000), 300),
            StaleSweepAdmission::DelayedByOwnLoop { gap_ticks: 7_800 }
        );
        assert!(!state.has_stale_strike(&worker));

        // A suppressed round must not read as a stalled loop on resume: the
        // next sweep has no predecessor and proceeds however long the gap.
        state.suppress_stale_sweep();
        assert_eq!(
            state.begin_stale_sweep(Tick(1_000_000), 300),
            StaleSweepAdmission::Proceed
        );
    }

    #[test]
    fn heartbeat_state_is_recorded_per_worker() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();
        assert_eq!(state.last_heartbeat(&worker), None);

        state.record_heartbeat(&worker, Tick(5)).unwrap();
        assert_eq!(state.last_heartbeat(&worker), Some(Tick(5)));
        state.record_heartbeat(&worker, Tick(9)).unwrap();
        assert_eq!(state.last_heartbeat(&worker), Some(Tick(9)));

        let ghost = WorkerId::from("ghost");
        assert_eq!(
            state.record_heartbeat(&ghost, Tick(1)).unwrap_err(),
            RouterError::UnknownWorker(ghost)
        );
    }
}
