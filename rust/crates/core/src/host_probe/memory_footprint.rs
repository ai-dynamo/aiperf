// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retained structure accounting, distinct from OS residency and allocator overhead.
//!
//! Vector/box capacities are requested allocation sizes. Standard hash/B-tree
//! internals and opaque shared byte backing capacities are not public, so those
//! rows are explicit lower bounds. Addresses are used only for local deduplication
//! and are never exposed in serialized diagnostics.
//!
//! [`MemorySnapshotDiagnostic`] pairs one exact scope's retained inventory with
//! a separately self-labelled kernel residency arm, keeping requested lower
//! bounds and physical residency as separate, labelled fields that are never
//! summed.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::host_probe::process_memory::{
    ProcessMemoryScope, ProcessMemorySnapshot, ScopedMemorySample,
};

/// What an accounted byte total actually establishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryBasis {
    /// The value's inline layout, not necessarily stack memory.
    InlineLayout,
    /// Requested Vec/String/Box capacity, excluding allocator bookkeeping.
    RequestedCapacity,
    /// Public map capacity/length times entry size; bucket/node overhead excluded.
    TableCapacityLowerBound,
    /// Unique visible shared-byte address ranges; opaque backing slack excluded.
    SharedVisibleLowerBound,
}

/// One stable component row, aggregated across equivalent owned structures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryComponent {
    /// Owning structure and field name.
    pub name: String,
    /// Inline element size used for these rows.
    pub element_bytes: u64,
    /// Sum of live elements/references before shared deduplication.
    pub elements: u64,
    /// Sum of reserved elements, or the explicitly labelled public lower bound.
    pub capacity: u64,
    /// Bytes occupied by live elements before shared deduplication.
    pub live_bytes: u64,
    /// Capacity bytes, with visible shared ranges counted only on first sight.
    pub accounted_bytes: u64,
    /// Exact layout/capacity versus a labelled lower bound.
    pub basis: MemoryBasis,
}

/// A retained-structure inventory; it is not a replacement for RSS or PSS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryFootprint {
    /// Stable component rows, sorted by name, basis, then element size.
    pub components: Vec<MemoryComponent>,
    /// Sum of accounted rows; absent if arithmetic overflowed.
    pub accounted_bytes: Option<u64>,
    /// Owners lacking a concrete diagnostic implementation, never hidden as zero.
    pub untracked_owners: Vec<String>,
    /// Count of distinct shared objects traversed, excluding byte-range aliases.
    pub shared_objects: usize,
    /// Whether a counter exceeded its representable range.
    pub overflowed: bool,
    /// Allocator headers, size-class slack and fragmentation are not counted.
    pub allocator_overhead_included: bool,
    /// Diagnostic collector allocations are not part of the measured structures.
    pub diagnostic_allocations_included: bool,
}

/// The exact owner a [`MemorySnapshotDiagnostic`] measures: the coordinator's
/// retained census, one OS process, one worker, or the owned OS process tree.
/// Consumers aggregate across per-scope snapshots; a scope is never widened
/// after sampling.
///
/// Decode is fail-closed through per-arm payload helpers that reject unknown
/// fields. The derived internally tagged decode is not strict here for two
/// separate reasons, neither of which is that serde ignores the attribute:
/// this enum sets no `deny_unknown_fields`, and a unit arm ignores extras
/// regardless. serde's internally tagged derive *does* honour
/// `deny_unknown_fields` for struct variants — it omits the ignore arm and
/// passes `None` as the field-identifier fallthrough (serde_derive 1.0.229
/// `de/struct_.rs:277-283`, `:580-591`, `:682-687`) — but the unit-variant arm
/// routes through `InternallyTaggedUnitVisitor`, whose `visit_map` drains with
/// `IgnoredAny` (serde 1.0.229 `src/private/de.rs:2989-2995`) and accepts any
/// field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MemorySnapshotScope {
    /// The coordinator's retained census (graph bundle, plans, store) — a
    /// retained-structure axis only, independent of OS process ownership.
    /// `Root` is never a total-tree RAM claim; residency coverage is named by
    /// the [`MemorySnapshotDiagnostic::process`] arm, and an owned-tree
    /// residency sample carries its own anchor identity.
    Root,
    /// One OS process.
    Process {
        /// Numeric process identifier, as read from `/proc`.
        pid: u32,
    },
    /// One worker execution unit inside a process, identified the same way as
    /// `WorkerStatusEntryV2::worker_id` on the protocol-v2 event stream.
    Worker {
        /// Stable worker identity for this run.
        worker_id: String,
    },
    /// The owned OS process tree, anchored by the native parent's PID-reuse-safe
    /// identity, for residency-anchored tree publications. Residency rides
    /// [`ProcessMemoryAvailability::SampledOwnedTree`], whose sample resolves
    /// membership by walking this anchor's `/proc` PPID chain — descendants
    /// that called `setsid` remain owned members — with per-member
    /// pid/start-ticks validation. Retained censuses use `Root`, `Process`, or
    /// `Worker`; a tree-wide retained total is an aggregate of per-scope
    /// snapshots, never one footprint.
    OwnedTree {
        /// Native parent's process id at the sample instant.
        pid: u32,
        /// Native parent's `/proc/<pid>/stat` start-time ticks, pinning the
        /// identity across PID reuse.
        start_ticks: u64,
    },
}

/// Strict wire payload for the `process` scope arm.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProcessScopeWire {
    pid: u32,
}

/// Strict wire payload for the `worker` scope arm.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerScopeWire {
    worker_id: String,
}

/// Strict wire payload for the `owned_tree` scope arm.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OwnedTreeScopeWire {
    pid: u32,
    start_ticks: u64,
}

/// Strict empty arm payload: any presented field is unknown.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyArmWire {}

/// Tagged wire form of [`MemorySnapshotScope`]; see the enum's docs for why
/// the derived internally tagged decode cannot be strict on its own.
#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum MemorySnapshotScopeWire {
    Root(EmptyArmWire),
    Process(ProcessScopeWire),
    Worker(WorkerScopeWire),
    OwnedTree(OwnedTreeScopeWire),
}

impl From<MemorySnapshotScopeWire> for MemorySnapshotScope {
    fn from(wire: MemorySnapshotScopeWire) -> Self {
        match wire {
            MemorySnapshotScopeWire::Root(EmptyArmWire {}) => Self::Root,
            MemorySnapshotScopeWire::Process(payload) => Self::Process { pid: payload.pid },
            MemorySnapshotScopeWire::Worker(payload) => Self::Worker {
                worker_id: payload.worker_id,
            },
            MemorySnapshotScopeWire::OwnedTree(payload) => Self::OwnedTree {
                pid: payload.pid,
                start_ticks: payload.start_ticks,
            },
        }
    }
}

impl<'de> Deserialize<'de> for MemorySnapshotScope {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(MemorySnapshotScopeWire::deserialize(deserializer)?.into())
    }
}

/// Kernel residency for one scope, or the explicit reason it is absent.
/// Absence is labelled, never rendered as zero bytes.
///
/// Decode is fail-closed through the same per-arm payload-helper mechanism as
/// [`MemorySnapshotScope`]; the derived internally tagged decode is not strict
/// here (see that enum's docs for why), so the helpers carry the rejection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ProcessMemoryAvailability {
    /// Read from the kernel for one process scope.
    Sampled {
        /// Point-in-time residency; a per-field `None` means the kernel did
        /// not expose that row. `peak_rss_kib` is the kernel high-water mark
        /// for RSS only; there is no kernel peak PSS, and a sampled maximum
        /// must never be labelled as one.
        snapshot: ProcessMemorySnapshot,
    },
    /// Read across the producer's kernel session. Membership is the session
    /// id from
    /// [`crate::host_probe::process_memory::ProcessMemoryScope::for_current_session`]:
    /// engine process-GROUP subgroups inside that session are included, and a
    /// descendant that called `setsid` is excluded. This coincides with the
    /// owned benchmark tree only when the launcher created a dedicated session
    /// for the run; under an interactive login the session is shared and the
    /// sample then counts processes the benchmark does not own, so it is never
    /// a substitute for [`ProcessMemoryAvailability::SampledOwnedTree`]. Member
    /// identity, completeness, and per-field availability are preserved by the
    /// sample itself; totals stay absent whenever the sample is incomplete
    /// rather than being partially summed.
    SampledSession {
        /// Every process in the kernel session at the sample instant.
        sample: ScopedMemorySample,
    },
    /// Read across the exact owned benchmark tree. The sample's own scope
    /// carries the native parent's pid/start-ticks anchor, and membership was
    /// resolved by walking that anchor's `/proc` PPID chain — descendants
    /// that called `setsid` remain owned members — with per-member identity
    /// validation around each read. A root that cannot be established is a
    /// `ReadFailed` publication, never an empty tree and never a session
    /// fallback.
    SampledOwnedTree {
        /// Every owned-tree member at the sample instant.
        sample: ScopedMemorySample,
    },
    /// The platform exposes no proportional-residency interface (non-Linux).
    Unsupported,
    /// The kernel read failed; the diagnostic continues without residency.
    ReadFailed {
        /// Bounded human-readable failure, safe for diagnostics.
        reason: String,
    },
}

/// Strict wire payload for the `sampled` availability arm.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SampledWire {
    snapshot: ProcessMemorySnapshot,
}

/// Strict wire payload for the `sampled_session` availability arm.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SampledSessionWire {
    sample: ScopedMemorySample,
}

/// Strict wire payload for the `sampled_owned_tree` availability arm.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SampledOwnedTreeWire {
    sample: ScopedMemorySample,
}

/// Strict wire payload for the `read_failed` availability arm.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadFailedWire {
    reason: String,
}

/// Tagged wire form of [`ProcessMemoryAvailability`]; see
/// [`MemorySnapshotScope`]'s docs for why the derived internally tagged decode
/// cannot be strict on its own.
#[derive(Debug, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum ProcessMemoryAvailabilityWire {
    Sampled(SampledWire),
    SampledSession(SampledSessionWire),
    SampledOwnedTree(SampledOwnedTreeWire),
    Unsupported(EmptyArmWire),
    ReadFailed(ReadFailedWire),
}

impl From<ProcessMemoryAvailabilityWire> for ProcessMemoryAvailability {
    fn from(wire: ProcessMemoryAvailabilityWire) -> Self {
        match wire {
            ProcessMemoryAvailabilityWire::Sampled(payload) => Self::Sampled {
                snapshot: payload.snapshot,
            },
            ProcessMemoryAvailabilityWire::SampledSession(payload) => Self::SampledSession {
                sample: payload.sample,
            },
            ProcessMemoryAvailabilityWire::SampledOwnedTree(payload) => Self::SampledOwnedTree {
                sample: payload.sample,
            },
            ProcessMemoryAvailabilityWire::Unsupported(EmptyArmWire {}) => Self::Unsupported,
            ProcessMemoryAvailabilityWire::ReadFailed(payload) => Self::ReadFailed {
                reason: payload.reason,
            },
        }
    }
}

impl<'de> Deserialize<'de> for ProcessMemoryAvailability {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(ProcessMemoryAvailabilityWire::deserialize(deserializer)?.into())
    }
}

/// One point-in-time memory diagnostic for an exact scope.
///
/// Two measurement families travel together but are never combined:
/// `footprint` is retained-structure accounting (inline layout, requested
/// capacities, and labelled lower bounds — not physical memory), while
/// `process` is kernel residency, which includes allocator slack and pages
/// retained accounting deliberately excludes. `accounted_bytes` is a
/// requested lower bound and must never be presented as RSS or PSS, and RSS
/// or PSS must never be presented as retained structure size.
///
/// Scope and residency arm are independent axes with fail-closed pairing,
/// rejected at decode: `Worker` owns no OS process and must carry
/// `process: None`; a `Process` scope never carries a multi-process sample
/// (`SampledSession`/`SampledOwnedTree`); an `OwnedTree` scope pairs only
/// with `SampledOwnedTree` or an explicit absence, and then only when the
/// sample's own anchor agrees exactly (`pid`/`start_ticks` against
/// `root_pid`/`root_start_ticks`). Each multi-process arm also requires the
/// sample's own scope to match its claim: a kernel-session sample inside the
/// owned-tree arm — or an owned-tree sample inside the session arm — is
/// rejected, never reinterpreted. `Root` may pair with any arm, and the arm
/// — never the scope — names the residency coverage. Producers construct
/// values directly, so construction discipline is on the producer; the wire
/// boundary enforces the matrix above.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "MemorySnapshotDiagnosticWire")]
pub struct MemorySnapshotDiagnostic {
    /// Exactly which owner this snapshot measures.
    pub scope: MemorySnapshotScope,
    /// Injected sample instant as Unix epoch nanoseconds, matching the
    /// protocol-v2 `observed_at_ns` convention. Callers thread a clock in;
    /// this type never reads one itself.
    pub sampled_at_unix_ns: i64,
    /// Retained-structure inventory for the scope. `None` means no traversal
    /// ran for this snapshot — never an invented zero. Overflow and untracked
    /// owners are preserved inside the footprint itself.
    pub footprint: Option<MemoryFootprint>,
    /// Kernel residency for scopes that map to OS processes; `None` for
    /// scopes that own no process of their own, such as a worker inside the
    /// current one. The arm is self-describing: `Sampled` covers one process,
    /// `SampledSession` the producer's kernel session, and `SampledOwnedTree`
    /// the identity-validated owned tree.
    pub process: Option<ProcessMemoryAvailability>,
    /// Component rows dropped from `footprint.components` to fit a transport
    /// frame budget; zero means the inventory is complete. When nonzero,
    /// `components` holds a stable prefix and `accounted_bytes` still covers
    /// every row, including the omitted ones.
    pub omitted_components: u64,
}

/// Strict wire form of [`MemorySnapshotDiagnostic`]: unknown fields are
/// rejected here, and `TryFrom` rejects scope/residency pairings that would
/// misattribute coverage.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemorySnapshotDiagnosticWire {
    scope: MemorySnapshotScope,
    sampled_at_unix_ns: i64,
    footprint: Option<MemoryFootprint>,
    process: Option<ProcessMemoryAvailability>,
    /// Absence is the intentional omission semantic: the row set is complete.
    #[serde(default)]
    omitted_components: u64,
}

impl MemorySnapshotDiagnostic {
    /// Fail-closed scope/residency pairing rules, enforced at the wire
    /// boundary by the `TryFrom` below.
    fn check_pairing(&self) -> Result<(), String> {
        match (&self.scope, &self.process) {
            (MemorySnapshotScope::Worker { worker_id }, Some(_)) => Err(format!(
                "worker scope {worker_id} owns no OS process; residency must be absent"
            )),
            (
                MemorySnapshotScope::Process { pid },
                Some(
                    ProcessMemoryAvailability::SampledSession { .. }
                    | ProcessMemoryAvailability::SampledOwnedTree { .. },
                ),
            ) => Err(format!(
                "process scope {pid} cannot carry a multi-process residency sample"
            )),
            (
                MemorySnapshotScope::OwnedTree { pid, start_ticks },
                Some(ProcessMemoryAvailability::SampledOwnedTree { sample }),
            ) => match sample.scope {
                ProcessMemoryScope::OwnedTree {
                    root_pid,
                    root_start_ticks,
                } if root_pid == *pid && root_start_ticks == *start_ticks => Ok(()),
                ProcessMemoryScope::OwnedTree { .. } => Err(format!(
                    "owned-tree scope anchor {pid}/{start_ticks} disagrees with the sample's anchor"
                )),
                _ => {
                    Err("sampled_owned_tree requires the sample's own owned-tree scope".to_owned())
                }
            },
            (
                MemorySnapshotScope::OwnedTree { pid, .. },
                Some(
                    ProcessMemoryAvailability::Sampled { .. }
                    | ProcessMemoryAvailability::SampledSession { .. },
                ),
            ) => Err(format!(
                "owned-tree scope {pid} requires the identity-validated owned-tree sample"
            )),
            (_, Some(ProcessMemoryAvailability::SampledOwnedTree { sample }))
                if !matches!(sample.scope, ProcessMemoryScope::OwnedTree { .. }) =>
            {
                Err("sampled_owned_tree requires the sample's own owned-tree scope".to_owned())
            }
            (_, Some(ProcessMemoryAvailability::SampledSession { sample }))
                if !matches!(sample.scope, ProcessMemoryScope::Session(_)) =>
            {
                Err("sampled_session requires the sample's own kernel-session scope".to_owned())
            }
            _ => Ok(()),
        }
    }
}

impl TryFrom<MemorySnapshotDiagnosticWire> for MemorySnapshotDiagnostic {
    type Error = String;

    fn try_from(wire: MemorySnapshotDiagnosticWire) -> Result<Self, Self::Error> {
        let diagnostic = Self {
            scope: wire.scope,
            sampled_at_unix_ns: wire.sampled_at_unix_ns,
            footprint: wire.footprint,
            process: wire.process,
            omitted_components: wire.omitted_components,
        };
        diagnostic.check_pairing()?;
        Ok(diagnostic)
    }
}

/// Owning crates expose their private allocation graph through this visitor.
pub trait MemoryFootprintSource {
    /// Record owned allocations; the caller has already counted this value inline.
    fn record_memory(&self, tracker: &mut MemoryTracker);

    /// Measure a standalone owner and all instrumented retained children.
    fn memory_footprint(&self) -> MemoryFootprint {
        let mut tracker = MemoryTracker::default();
        tracker.inline_value("root", self);
        self.record_memory(&mut tracker);
        tracker.finish()
    }
}

/// One diagnostic traversal sharing object and byte-range deduplication state.
#[derive(Default)]
pub struct MemoryTracker {
    components: BTreeMap<(String, MemoryBasis, usize), MemoryComponent>,
    shared_objects: HashSet<usize>,
    shared_ranges: BTreeMap<usize, usize>,
    untracked: BTreeSet<String>,
    overflowed: bool,
}

impl MemoryTracker {
    /// Record an inline owner not already included in another container's slots.
    pub fn inline_value<T: ?Sized>(&mut self, name: &str, value: &T) {
        self.record(
            name,
            1,
            1,
            size_of_val(value),
            size_of_val(value),
            MemoryBasis::InlineLayout,
        );
    }

    /// Record a Vec allocation, including spare capacity but not its inline header.
    pub fn vector<T>(&mut self, name: &str, values: &Vec<T>) {
        let bytes = self.capacity_bytes(values.capacity(), size_of::<T>());
        self.record(
            name,
            values.len(),
            values.capacity(),
            size_of::<T>(),
            bytes,
            MemoryBasis::RequestedCapacity,
        );
    }

    /// Record SmallVec occupancy and capacity. Inline slots are already part of
    /// the parent's layout; only spilled storage adds accounted bytes.
    pub fn small_vector<A: smallvec::Array>(&mut self, name: &str, values: &smallvec::SmallVec<A>) {
        let (bytes, basis) = if values.spilled() {
            (
                self.capacity_bytes(values.capacity(), size_of::<A::Item>()),
                MemoryBasis::RequestedCapacity,
            )
        } else {
            (0, MemoryBasis::InlineLayout)
        };
        self.record(
            name,
            values.len(),
            values.capacity(),
            size_of::<A::Item>(),
            bytes,
            basis,
        );
    }

    /// Record a boxed allocation, excluding the pointer stored by its owner.
    pub fn boxed<T>(&mut self, name: &str, values: &[T]) {
        self.record(
            name,
            values.len(),
            values.len(),
            size_of::<T>(),
            size_of_val(values),
            MemoryBasis::RequestedCapacity,
        );
    }

    /// Record an owned String's bytes and spare capacity.
    pub fn string(&mut self, name: &str, value: &String) {
        self.record(
            name,
            value.len(),
            value.capacity(),
            1,
            value.capacity(),
            MemoryBasis::RequestedCapacity,
        );
    }

    /// Record public HashMap capacity without inventing bucket/control-byte sizes.
    pub fn hash_map<K, V, S>(&mut self, name: &str, values: &HashMap<K, V, S>) {
        self.table(name, values.len(), values.capacity(), size_of::<(K, V)>());
    }

    /// Record B-tree live entry storage; node slack and links remain a lower bound.
    pub fn btree<K, V>(&mut self, name: &str, values: &BTreeMap<K, V>) {
        self.table(name, values.len(), values.len(), size_of::<(K, V)>());
    }

    /// Record an opaque table's public entries as a lower bound.
    pub fn table(&mut self, name: &str, len: usize, capacity: usize, element_bytes: usize) {
        let bytes = self.capacity_bytes(capacity, element_bytes);
        self.record(
            name,
            len,
            capacity,
            element_bytes,
            bytes,
            MemoryBasis::TableCapacityLowerBound,
        );
    }

    /// Record retained JSON containers and strings without serializing or
    /// cloning them. The root Value's inline slot belongs to its parent owner.
    /// Object-map node/bucket storage is a lower bound because serde hides it.
    pub fn json(&mut self, name: &str, value: &serde_json::Value) {
        let arrays = format!("{name}.arrays");
        let objects = format!("{name}.objects");
        let keys = format!("{name}.keys");
        let strings = format!("{name}.strings");
        let mut pending = vec![value];
        while let Some(value) = pending.pop() {
            match value {
                serde_json::Value::Array(values) => {
                    self.vector(&arrays, values);
                    pending.extend(values);
                }
                serde_json::Value::Object(values) => {
                    self.table(
                        &objects,
                        values.len(),
                        values.len(),
                        size_of::<(String, serde_json::Value)>(),
                    );
                    for (key, value) in values {
                        self.string(&keys, key);
                        pending.push(value);
                    }
                }
                serde_json::Value::String(value) => self.string(&strings, value),
                serde_json::Value::Null
                | serde_json::Value::Bool(_)
                | serde_json::Value::Number(_) => {}
            }
        }
    }

    /// Traverse an Arc's pointee once across the entire diagnostic traversal.
    /// The owner counts Arc handle slots; callers count the pointee's inline
    /// layout only when this returns true. Arc control blocks are allocator-side
    /// overhead and are not represented as exact public layout.
    pub fn enter_shared<T: ?Sized>(&mut self, value: &Arc<T>) -> bool {
        self.shared_objects
            .insert(Arc::as_ptr(value).cast::<()>() as usize)
    }

    /// Traverse a worker-local Rc pointee once, excluding its control block.
    /// This shares the same address deduplication scope as [`Self::enter_shared`].
    pub fn enter_local<T: ?Sized>(&mut self, value: &Rc<T>) -> bool {
        self.shared_objects
            .insert(Rc::as_ptr(value).cast::<()>() as usize)
    }

    /// Record a visible byte range once, including overlapping Bytes slices.
    /// This does not claim knowledge of opaque backing-allocation capacity.
    pub fn shared_bytes(&mut self, name: &str, bytes: &[u8]) {
        if bytes.is_empty() {
            self.record(name, 0, 0, 1, 0, MemoryBasis::SharedVisibleLowerBound);
            return;
        }
        let start = bytes.as_ptr() as usize;
        let Some(end) = start.checked_add(bytes.len()) else {
            self.overflowed = true;
            return;
        };
        let mut merged_start = start;
        let mut merged_end = end;
        let mut overlap = 0;
        if let Some((&prior_start, &prior_end)) = self.shared_ranges.range(..=start).next_back()
            && prior_end >= start
        {
            overlap += prior_end.min(end).saturating_sub(start);
            merged_start = prior_start;
            merged_end = merged_end.max(prior_end);
            self.shared_ranges.remove(&prior_start);
        }
        while let Some((&next_start, &next_end)) =
            self.shared_ranges.range(merged_start..=merged_end).next()
        {
            overlap += next_end.min(end).saturating_sub(next_start.max(start));
            merged_end = merged_end.max(next_end);
            self.shared_ranges.remove(&next_start);
        }
        self.shared_ranges.insert(merged_start, merged_end);
        self.record(
            name,
            bytes.len(),
            bytes.len(),
            1,
            bytes.len().saturating_sub(overlap),
            MemoryBasis::SharedVisibleLowerBound,
        );
    }

    /// Keep missing instrumentation explicit rather than reporting a false zero.
    pub fn unknown(&mut self, name: &str) {
        self.untracked.insert(name.to_owned());
    }

    fn capacity_bytes(&mut self, capacity: usize, element_bytes: usize) -> usize {
        match capacity.checked_mul(element_bytes) {
            Some(bytes) => bytes,
            None => {
                self.overflowed = true;
                usize::MAX
            }
        }
    }

    fn record(
        &mut self,
        name: &str,
        len: usize,
        capacity: usize,
        element_bytes: usize,
        accounted: usize,
        basis: MemoryBasis,
    ) {
        let live = (len as u64).checked_mul(element_bytes as u64);
        let row = self
            .components
            .entry((name.to_owned(), basis, element_bytes))
            .or_insert_with(|| MemoryComponent {
                name: name.to_owned(),
                element_bytes: element_bytes as u64,
                elements: 0,
                capacity: 0,
                live_bytes: 0,
                accounted_bytes: 0,
                basis,
            });
        for (counter, increment) in [
            (&mut row.elements, Some(len as u64)),
            (&mut row.capacity, Some(capacity as u64)),
            (&mut row.live_bytes, live),
            (&mut row.accounted_bytes, Some(accounted as u64)),
        ] {
            match increment.and_then(|value| counter.checked_add(value)) {
                Some(value) => *counter = value,
                None => {
                    self.overflowed = true;
                    *counter = u64::MAX;
                }
            }
        }
    }

    /// Finish without exposing addresses or confusing capacity totals with RSS.
    pub fn finish(mut self) -> MemoryFootprint {
        let total = self
            .components
            .values()
            .try_fold(0_u64, |total, row| total.checked_add(row.accounted_bytes));
        self.overflowed |= total.is_none();
        MemoryFootprint {
            components: self.components.into_values().collect(),
            accounted_bytes: if self.overflowed { None } else { total },
            untracked_owners: self.untracked.into_iter().collect(),
            shared_objects: self.shared_objects.len(),
            overflowed: self.overflowed,
            allocator_overhead_included: false,
            diagnostic_allocations_included: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_probe::process_memory::{
        ProcessMemoryScope, ScopedMemoryError, ScopedMemoryTotals, ScopedProcessMemory,
    };

    #[test]
    fn inline_smallvec_slots_and_overflow_are_explicit() {
        let mut tracker = MemoryTracker::default();
        let mut values = smallvec::SmallVec::<[u64; 2]>::new();
        values.push(1);
        tracker.small_vector("inline", &values);
        values.extend([2, 3]);
        tracker.small_vector("spilled", &values);
        let report = tracker.finish();
        assert_eq!(report.components[0].accounted_bytes, 0);
        assert_eq!(report.accounted_bytes, Some((values.capacity() * 8) as u64));
        let mut tracker = MemoryTracker::default();
        tracker.table("overflow", 1, usize::MAX, 2);
        let report = tracker.finish();
        assert!(report.overflowed);
        assert_eq!(report.accounted_bytes, None);
    }

    #[test]
    fn local_owners_are_counted_once_across_cloned_handles() {
        let owner = Rc::new(vec![1_u64; 32]);
        let clone = owner.clone();
        let mut tracker = MemoryTracker::default();
        assert!(tracker.enter_local(&owner));
        tracker.inline_value("owner", owner.as_ref());
        tracker.vector("slots", &owner);
        assert!(!tracker.enter_local(&clone));
        assert_eq!(
            tracker.finish().accounted_bytes,
            Some((size_of::<Vec<u64>>() + 32 * size_of::<u64>()) as u64)
        );
    }

    #[test]
    fn capacities_and_shared_subranges_are_not_double_counted() {
        let mut tracker = MemoryTracker::default();
        let values = Vec::<u64>::with_capacity(32);
        tracker.vector("slots", &values);
        let bytes = Arc::new(vec![0_u8; 100]);
        assert!(tracker.enter_shared(&bytes));
        assert!(!tracker.enter_shared(&bytes.clone()));
        tracker.shared_bytes("whole", &bytes);
        tracker.shared_bytes("slice", &bytes[20..80]);
        let report = tracker.finish();
        assert_eq!(report.accounted_bytes, Some(32 * 8 + 100));
        assert_eq!(
            report
                .components
                .iter()
                .find(|row| row.name == "slice")
                .unwrap()
                .accounted_bytes,
            0
        );
        assert_eq!(report.shared_objects, 1);
    }

    #[test]
    fn joining_visible_ranges_counts_only_new_bytes() {
        let bytes = vec![0_u8; 100];
        let mut tracker = MemoryTracker::default();
        tracker.shared_bytes("parts", &bytes[20..40]);
        tracker.shared_bytes("parts", &bytes[60..80]);
        tracker.shared_bytes("parts", &bytes[10..90]);
        tracker.shared_bytes("parts", &bytes);
        tracker.unknown("custom store");
        let report = tracker.finish();
        assert_eq!(report.accounted_bytes, Some(100));
        assert_eq!(report.untracked_owners, ["custom store"]);
        assert!(!serde_json::to_string(&report).unwrap().contains("0x"));
    }

    #[test]
    fn snapshot_scope_names_the_exact_owner() {
        assert_eq!(
            serde_json::to_value(MemorySnapshotScope::Root).unwrap(),
            serde_json::json!({"kind": "root"})
        );
        assert_eq!(
            serde_json::from_value::<MemorySnapshotScope>(serde_json::json!({"kind": "root"}))
                .unwrap(),
            MemorySnapshotScope::Root
        );
        let owned_tree = serde_json::to_value(MemorySnapshotScope::OwnedTree {
            pid: 1000,
            start_ticks: 55,
        })
        .unwrap();
        assert_eq!(
            owned_tree,
            serde_json::json!({"kind": "owned_tree", "pid": 1000, "start_ticks": 55})
        );
        assert_eq!(
            serde_json::from_value::<MemorySnapshotScope>(owned_tree).unwrap(),
            MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55
            }
        );
        assert_eq!(
            serde_json::to_value(MemorySnapshotScope::Process { pid: 42 }).unwrap(),
            serde_json::json!({"kind": "process", "pid": 42})
        );
        let worker = serde_json::to_value(MemorySnapshotScope::Worker {
            worker_id: "worker-0".to_owned(),
        })
        .unwrap();
        assert_eq!(
            worker,
            serde_json::json!({"kind": "worker", "worker_id": "worker-0"})
        );
        let decoded: MemorySnapshotScope = serde_json::from_value(worker).unwrap();
        assert_eq!(
            decoded,
            MemorySnapshotScope::Worker {
                worker_id: "worker-0".to_owned()
            }
        );
    }

    #[test]
    fn process_memory_availability_keeps_absence_explicit() {
        assert_eq!(
            serde_json::to_value(ProcessMemoryAvailability::Unsupported).unwrap(),
            serde_json::json!({"status": "unsupported"})
        );
        assert_eq!(
            serde_json::to_value(ProcessMemoryAvailability::ReadFailed {
                reason: "rollup omitted PSS".to_owned()
            })
            .unwrap(),
            serde_json::json!({"status": "read_failed", "reason": "rollup omitted PSS"})
        );
        let sampled = serde_json::to_value(ProcessMemoryAvailability::Sampled {
            snapshot: ProcessMemorySnapshot {
                rss_kib: Some(8),
                pss_kib: Some(4),
                ..ProcessMemorySnapshot::default()
            },
        })
        .unwrap();
        assert_eq!(sampled["status"], "sampled");
        assert_eq!(sampled["snapshot"]["rss_kib"], 8);
        assert_eq!(sampled["snapshot"]["pss_kib"], 4);
        // Kernel rows the platform did not expose stay absent, never zero.
        assert_eq!(sampled["snapshot"]["pss_anon_kib"], serde_json::Value::Null);
        let session = serde_json::to_value(ProcessMemoryAvailability::SampledSession {
            sample: ScopedMemorySample {
                scope: ProcessMemoryScope::Session(1000),
                members: vec![ScopedProcessMemory {
                    pid: 1000,
                    start_ticks: 55,
                    memory: ProcessMemorySnapshot {
                        pss_kib: Some(2048),
                        ..ProcessMemorySnapshot::default()
                    },
                }],
                totals: ScopedMemoryTotals {
                    pss_kib: Some(2048),
                    ..ScopedMemoryTotals::default()
                },
                errors: Vec::new(),
                membership_scan_errors: 0,
                complete: true,
            },
        })
        .unwrap();
        assert_eq!(session["status"], "sampled_session");
        assert_eq!(session["sample"]["totals"]["pss_kib"], 2048);
        assert_eq!(session["sample"]["members"][0]["pid"], 1000);
        // A kernel peak is per-process and is intentionally absent from totals.
        assert_eq!(
            session["sample"]["totals"]["peak_rss_kib"],
            serde_json::Value::Null
        );
        let tree = serde_json::to_value(ProcessMemoryAvailability::SampledOwnedTree {
            sample: ScopedMemorySample {
                scope: ProcessMemoryScope::OwnedTree {
                    root_pid: 1000,
                    root_start_ticks: 55,
                },
                members: Vec::new(),
                totals: ScopedMemoryTotals::default(),
                errors: Vec::new(),
                membership_scan_errors: 0,
                complete: false,
            },
        })
        .unwrap();
        assert_eq!(tree["status"], "sampled_owned_tree");
        // The sample is self-describing: the owned-tree anchor rides inside it.
        assert_eq!(tree["sample"]["scope"]["owned_tree"]["root_pid"], 1000);
        assert_eq!(
            tree["sample"]["scope"]["owned_tree"]["root_start_ticks"],
            55
        );
    }

    #[test]
    fn snapshot_diagnostic_never_conflates_retained_bounds_with_residency() {
        let mut tracker = MemoryTracker::default();
        tracker.table("lower bound", 2, 4, 16);
        tracker.unknown("opaque store");
        let diagnostic = MemorySnapshotDiagnostic {
            scope: MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55,
            },
            sampled_at_unix_ns: 1_700_000_000_000_000_000,
            footprint: Some(tracker.finish()),
            process: Some(ProcessMemoryAvailability::SampledOwnedTree {
                sample: ScopedMemorySample {
                    scope: ProcessMemoryScope::OwnedTree {
                        root_pid: 1000,
                        root_start_ticks: 55,
                    },
                    members: vec![ScopedProcessMemory {
                        pid: 1000,
                        start_ticks: 55,
                        memory: ProcessMemorySnapshot {
                            pss_kib: Some(4096),
                            ..ProcessMemorySnapshot::default()
                        },
                    }],
                    totals: ScopedMemoryTotals {
                        pss_kib: Some(4096),
                        ..ScopedMemoryTotals::default()
                    },
                    errors: Vec::new(),
                    membership_scan_errors: 0,
                    complete: true,
                },
            }),
            omitted_components: 0,
        };
        let value = serde_json::to_value(&diagnostic).unwrap();
        // Two families, two distinct subtrees: requested lower bound versus
        // physical residency. Nothing sums them.
        assert_eq!(value["footprint"]["accounted_bytes"], 64);
        assert_eq!(value["process"]["sample"]["totals"]["pss_kib"], 4096);
        assert_eq!(
            value["process"]["sample"]["scope"]["owned_tree"]["root_pid"],
            1000
        );
        assert_eq!(
            value["footprint"]["untracked_owners"],
            serde_json::json!(["opaque store"])
        );
        assert_eq!(value["scope"]["kind"], "owned_tree");
        assert_eq!(value["scope"]["pid"], 1000);
        assert_eq!(value["scope"]["start_ticks"], 55);
        assert_eq!(value["sampled_at_unix_ns"], 1_700_000_000_000_000_000_i64);
        // Addresses never leak into serialized diagnostics.
        assert!(!serde_json::to_string(&diagnostic).unwrap().contains("0x"));
    }

    #[test]
    fn snapshot_diagnostic_preserves_overflow_and_unknown() {
        let mut tracker = MemoryTracker::default();
        tracker.table("overflow", 1, usize::MAX, 2);
        let diagnostic = MemorySnapshotDiagnostic {
            scope: MemorySnapshotScope::Worker {
                worker_id: "worker-1".to_owned(),
            },
            sampled_at_unix_ns: 0,
            footprint: Some(tracker.finish()),
            process: None,
            omitted_components: 0,
        };
        let value = serde_json::to_value(&diagnostic).unwrap();
        // Overflow keeps the total absent rather than clamped or zeroed.
        assert_eq!(
            value["footprint"]["accounted_bytes"],
            serde_json::Value::Null
        );
        assert_eq!(value["footprint"]["overflowed"], true);
        // A worker scope owns no OS process: residency stays absent.
        assert_eq!(value["process"], serde_json::Value::Null);
        assert_eq!(
            value["scope"],
            serde_json::json!({"kind": "worker", "worker_id": "worker-1"})
        );
    }

    #[test]
    fn snapshot_diagnostic_marks_frame_omissions_explicitly() {
        let diagnostic = MemorySnapshotDiagnostic {
            scope: MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55,
            },
            sampled_at_unix_ns: 7,
            footprint: None,
            process: None,
            omitted_components: 168,
        };
        let value = serde_json::to_value(&diagnostic).unwrap();
        assert_eq!(value["omitted_components"], 168);
        // Absence is the intentional omission semantic: a payload without the
        // marker carries the complete row set.
        let mut unmarked = value.clone();
        unmarked
            .as_object_mut()
            .unwrap()
            .remove("omitted_components");
        let decoded: MemorySnapshotDiagnostic = serde_json::from_value(unmarked).unwrap();
        assert_eq!(decoded.omitted_components, 0);
        assert_eq!(
            decoded.scope,
            MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55
            }
        );
        assert_eq!(decoded.sampled_at_unix_ns, 7);
    }

    #[test]
    fn snapshot_diagnostic_round_trips_every_arm_through_typed_decode() {
        let mut tracker = MemoryTracker::default();
        tracker.table("rows", 2, 4, 16);
        tracker.unknown("opaque store");
        let footprint = tracker.finish();
        let session_sample = ScopedMemorySample {
            scope: ProcessMemoryScope::Session(1000),
            members: vec![ScopedProcessMemory {
                pid: 1000,
                start_ticks: 55,
                memory: ProcessMemorySnapshot {
                    rss_kib: Some(8),
                    pss_kib: Some(4),
                    ..ProcessMemorySnapshot::default()
                },
            }],
            totals: ScopedMemoryTotals {
                pss_kib: Some(4),
                ..ScopedMemoryTotals::default()
            },
            errors: vec![ScopedMemoryError {
                pid: 4242,
                error: "process exited mid-scan".to_owned(),
            }],
            membership_scan_errors: 0,
            complete: false,
        };
        let tree_sample = ScopedMemorySample {
            scope: ProcessMemoryScope::OwnedTree {
                root_pid: 1000,
                root_start_ticks: 55,
            },
            members: vec![ScopedProcessMemory {
                pid: 1000,
                start_ticks: 55,
                memory: ProcessMemorySnapshot {
                    pss_kib: Some(2048),
                    ..ProcessMemorySnapshot::default()
                },
            }],
            totals: ScopedMemoryTotals {
                pss_kib: Some(2048),
                ..ScopedMemoryTotals::default()
            },
            errors: Vec::new(),
            membership_scan_errors: 0,
            complete: true,
        };
        for diagnostic in [
            MemorySnapshotDiagnostic {
                scope: MemorySnapshotScope::Root,
                sampled_at_unix_ns: 1_700_000_000_000_000_000,
                footprint: Some(footprint.clone()),
                process: Some(ProcessMemoryAvailability::SampledSession {
                    sample: session_sample,
                }),
                omitted_components: 3,
            },
            MemorySnapshotDiagnostic {
                scope: MemorySnapshotScope::OwnedTree {
                    pid: 1000,
                    start_ticks: 55,
                },
                sampled_at_unix_ns: 11,
                footprint: None,
                process: Some(ProcessMemoryAvailability::SampledOwnedTree {
                    sample: tree_sample,
                }),
                omitted_components: 0,
            },
            MemorySnapshotDiagnostic {
                scope: MemorySnapshotScope::Process { pid: 42 },
                sampled_at_unix_ns: 0,
                footprint: None,
                process: Some(ProcessMemoryAvailability::Sampled {
                    snapshot: ProcessMemorySnapshot {
                        pss_kib: Some(4096),
                        ..ProcessMemorySnapshot::default()
                    },
                }),
                omitted_components: 0,
            },
            MemorySnapshotDiagnostic {
                scope: MemorySnapshotScope::Worker {
                    worker_id: "worker-0".to_owned(),
                },
                sampled_at_unix_ns: 5,
                footprint: Some(footprint),
                process: None,
                omitted_components: 0,
            },
            MemorySnapshotDiagnostic {
                scope: MemorySnapshotScope::Process { pid: 7 },
                sampled_at_unix_ns: 9,
                footprint: None,
                process: Some(ProcessMemoryAvailability::Unsupported),
                omitted_components: 0,
            },
            MemorySnapshotDiagnostic {
                scope: MemorySnapshotScope::Process { pid: 8 },
                sampled_at_unix_ns: 10,
                footprint: None,
                process: Some(ProcessMemoryAvailability::ReadFailed {
                    reason: "rollup omitted PSS".to_owned(),
                }),
                omitted_components: 0,
            },
        ] {
            let encoded = serde_json::to_string(&diagnostic).unwrap();
            let decoded: MemorySnapshotDiagnostic = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, diagnostic, "{encoded}");
            // Addresses never leak into serialized diagnostics.
            assert!(!encoded.contains("0x"));
        }
    }

    #[test]
    fn snapshot_diagnostic_decode_fails_closed_on_unknown_content() {
        let mut tracker = MemoryTracker::default();
        tracker.table("rows", 1, 1, 8);
        let diagnostic = MemorySnapshotDiagnostic {
            scope: MemorySnapshotScope::Process { pid: 42 },
            sampled_at_unix_ns: 1,
            footprint: Some(tracker.finish()),
            process: None,
            omitted_components: 0,
        };
        let value = serde_json::to_value(&diagnostic).unwrap();

        let mut extra_top = value.clone();
        extra_top
            .as_object_mut()
            .unwrap()
            .insert("surprise".into(), serde_json::Value::Null);
        assert!(serde_json::from_value::<MemorySnapshotDiagnostic>(extra_top).is_err());

        let mut bad_kind = value.clone();
        bad_kind["scope"]["kind"] = serde_json::json!("everything");
        assert!(serde_json::from_value::<MemorySnapshotDiagnostic>(bad_kind).is_err());

        // Unknown fields INSIDE a tagged arm are rejected: this enum's derived
        // internally tagged decode is not strict (it sets no
        // `deny_unknown_fields`, and a unit arm would ignore extras anyway),
        // so both enums decode through strict per-arm payload helpers instead.
        // See `internally_tagged_deny_unknown_fields_refuses_struct_variant_extras`
        // for the serde behavior this rests on.
        let mut bad_scope_field = value.clone();
        bad_scope_field["scope"]["extra"] = serde_json::json!(1);
        assert!(serde_json::from_value::<MemorySnapshotDiagnostic>(bad_scope_field).is_err());

        let mut busy_root = value.clone();
        busy_root["scope"] = serde_json::json!({"kind": "root", "extra": 1});
        assert!(serde_json::from_value::<MemorySnapshotDiagnostic>(busy_root).is_err());

        let mut busy_arm = value.clone();
        busy_arm["process"] = serde_json::json!({"status": "unsupported", "extra": 1});
        assert!(serde_json::from_value::<MemorySnapshotDiagnostic>(busy_arm).is_err());

        let mut bad_status = value.clone();
        bad_status["process"] = serde_json::json!({"status": "sampled_zero"});
        assert!(serde_json::from_value::<MemorySnapshotDiagnostic>(bad_status).is_err());

        let mut bad_row = value.clone();
        bad_row["footprint"]["components"][0]["extra"] = serde_json::json!(true);
        assert!(serde_json::from_value::<MemorySnapshotDiagnostic>(bad_row).is_err());
    }

    /// Pins the serde behavior the strict wire helpers above rest on, so the
    /// rationale in [`MemorySnapshotScope`]'s docs cannot silently rot.
    ///
    /// An internally tagged enum WITH `deny_unknown_fields` does refuse an
    /// unknown field inside a struct-variant payload: the derive omits the
    /// ignore arm and passes `None` as the field-identifier fallthrough
    /// (serde_derive 1.0.229 `de/struct_.rs:277-283`, `:580-591`, `:682-687`).
    /// The unit-variant arm is the exception — it routes through
    /// `InternallyTaggedUnitVisitor`, whose `visit_map` drains with
    /// `IgnoredAny` (serde 1.0.229 `src/private/de.rs:2989-2995`) — which is
    /// exactly why the unit arms still need `EmptyArmWire` rather than the
    /// attribute alone.
    #[test]
    fn internally_tagged_deny_unknown_fields_refuses_struct_variant_extras() {
        #[derive(Debug, serde::Deserialize)]
        #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
        enum Strict {
            Unit,
            Payload { pid: u32 },
        }

        assert!(matches!(
            serde_json::from_value::<Strict>(serde_json::json!({"kind": "payload", "pid": 1})),
            Ok(Strict::Payload { pid: 1 })
        ));
        // The struct-variant payload refuses an unknown key...
        assert!(
            serde_json::from_value::<Strict>(
                serde_json::json!({"kind": "payload", "pid": 1, "extra": 2})
            )
            .is_err()
        );
        // ...while the unit arm still swallows one, so the attribute alone
        // would leave `Root`/`Unsupported` permissive.
        assert!(
            serde_json::from_value::<Strict>(serde_json::json!({"kind": "unit", "extra": 2}))
                .is_ok()
        );
    }

    #[test]
    fn snapshot_diagnostic_rejects_scope_residency_mismatches() {
        let sampled = || ProcessMemoryAvailability::Sampled {
            snapshot: ProcessMemorySnapshot {
                pss_kib: Some(4),
                ..ProcessMemorySnapshot::default()
            },
        };
        let session = || ProcessMemoryAvailability::SampledSession {
            sample: ScopedMemorySample {
                scope: ProcessMemoryScope::Session(1000),
                members: Vec::new(),
                totals: ScopedMemoryTotals::default(),
                errors: Vec::new(),
                membership_scan_errors: 0,
                complete: false,
            },
        };
        let tree_with_anchor =
            |root_pid: u32, root_start_ticks: u64| ProcessMemoryAvailability::SampledOwnedTree {
                sample: ScopedMemorySample {
                    scope: ProcessMemoryScope::OwnedTree {
                        root_pid,
                        root_start_ticks,
                    },
                    members: Vec::new(),
                    totals: ScopedMemoryTotals::default(),
                    errors: Vec::new(),
                    membership_scan_errors: 0,
                    complete: false,
                },
            };
        let session_in_tree_arm = || ProcessMemoryAvailability::SampledOwnedTree {
            sample: ScopedMemorySample {
                scope: ProcessMemoryScope::Session(1000),
                members: Vec::new(),
                totals: ScopedMemoryTotals::default(),
                errors: Vec::new(),
                membership_scan_errors: 0,
                complete: false,
            },
        };
        let tree_scope_in_session_arm = || ProcessMemoryAvailability::SampledSession {
            sample: ScopedMemorySample {
                scope: ProcessMemoryScope::OwnedTree {
                    root_pid: 1000,
                    root_start_ticks: 55,
                },
                members: Vec::new(),
                totals: ScopedMemoryTotals::default(),
                errors: Vec::new(),
                membership_scan_errors: 0,
                complete: false,
            },
        };
        let base = MemorySnapshotDiagnostic {
            scope: MemorySnapshotScope::Root,
            sampled_at_unix_ns: 1,
            footprint: None,
            process: None,
            omitted_components: 0,
        };
        let rejects = |scope: MemorySnapshotScope, process: ProcessMemoryAvailability| {
            let value = serde_json::to_value(MemorySnapshotDiagnostic {
                scope,
                process: Some(process),
                ..base.clone()
            })
            .unwrap();
            serde_json::from_value::<MemorySnapshotDiagnostic>(value).is_err()
        };
        // A worker owns no OS process; any residency arm misattributes it.
        assert!(rejects(
            MemorySnapshotScope::Worker {
                worker_id: "worker_0".to_owned()
            },
            sampled()
        ));
        assert!(rejects(
            MemorySnapshotScope::Worker {
                worker_id: "worker_0".to_owned()
            },
            tree_with_anchor(1000, 55)
        ));
        // A single process never carries a multi-process sample.
        assert!(rejects(MemorySnapshotScope::Process { pid: 42 }, session()));
        assert!(rejects(
            MemorySnapshotScope::Process { pid: 42 },
            tree_with_anchor(1000, 55)
        ));
        // The owned tree requires the identity-validated tree sample.
        assert!(rejects(
            MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55
            },
            sampled()
        ));
        assert!(rejects(
            MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55
            },
            session()
        ));
        // The owned-tree arm never wraps a kernel-session sample, under any
        // outer scope.
        assert!(rejects(MemorySnapshotScope::Root, session_in_tree_arm()));
        assert!(rejects(
            MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55
            },
            session_in_tree_arm()
        ));
        // Symmetrically, the session arm never wraps an owned-tree sample.
        assert!(rejects(
            MemorySnapshotScope::Root,
            tree_scope_in_session_arm()
        ));
        assert!(rejects(
            MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55
            },
            tree_scope_in_session_arm()
        ));
        // An outer owned-tree scope must agree exactly with the sample's own
        // anchor; a differing pid or start time is a contradiction.
        assert!(rejects(
            MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55
            },
            tree_with_anchor(2000, 55)
        ));
        assert!(rejects(
            MemorySnapshotScope::OwnedTree {
                pid: 1000,
                start_ticks: 55
            },
            tree_with_anchor(1000, 99)
        ));
        // Legal pairings still decode exactly.
        for (scope, process) in [
            (MemorySnapshotScope::Root, Some(sampled())),
            (MemorySnapshotScope::Root, Some(session())),
            (MemorySnapshotScope::Root, Some(tree_with_anchor(1000, 55))),
            (MemorySnapshotScope::Process { pid: 42 }, Some(sampled())),
            (
                MemorySnapshotScope::Worker {
                    worker_id: "worker_0".to_owned(),
                },
                None,
            ),
            (
                MemorySnapshotScope::OwnedTree {
                    pid: 1000,
                    start_ticks: 55,
                },
                Some(tree_with_anchor(1000, 55)),
            ),
            (
                MemorySnapshotScope::OwnedTree {
                    pid: 1000,
                    start_ticks: 55,
                },
                None,
            ),
        ] {
            let diagnostic = MemorySnapshotDiagnostic {
                scope,
                process,
                ..base.clone()
            };
            let value = serde_json::to_value(&diagnostic).unwrap();
            assert_eq!(
                serde_json::from_value::<MemorySnapshotDiagnostic>(value).unwrap(),
                diagnostic
            );
        }
    }
}
