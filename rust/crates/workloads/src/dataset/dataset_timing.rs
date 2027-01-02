// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in phase timing and allocation accounting for the product dataset and
//! graph load path.
//!
//! A full `aiperf profile` pays most of its pre-execution wall clock inside
//! dataset preparation: endpoint/tokenizer resolution, source read, format
//! detection, decode/parse, composition, segment-store freeze, and (for graph
//! formats) recorded-trace lowering. None of that is attributable from the
//! artifact set, and the oracle-compatible console line that reports the whole
//! load (`Native dataset loaded in {:.2} seconds`) cannot resolve a
//! millisecond-scale effect. Its native companion
//! (`Native dataset load duration dataset_load_ns=…`) carries the whole load at
//! nanosecond resolution, but neither line attributes the time to a phase.
//! This module owns the structured substitute.
//!
//! A [`DatasetLoadTimingRecorder`] collects named spans on one monotonic
//! timeline and, separately, allocation counters. [`DatasetLoadTimings`] is the
//! serializable record the run writes into its artifact directory.
//! Instrumentation call sites take `Option<&DatasetLoadTimingRecorder>` and do
//! nothing when it is absent, so an ordinary measured run reads no clock,
//! allocates no record, and reaches no changed behavior.
//!
//! The recorder is explicit rather than ambient: it is created at the product
//! load seam and passed down, so a span exists only where a caller says it does
//! and no `tracing`/console contract can move.
//!
//! # Gating
//!
//! Two presence-only switches, each documented for the generated reference:
//!
//! - [`DATASET_TIMING_ENV`] collects wall-clock spans.
//! - [`DATASET_ALLOCATIONS_ENV`] collects allocation count and bytes.
//!
//! Allocation counting requires a binary built with the `alloc-probe` feature;
//! the record always states
//! [`aiperf_core::host_probe::allocation_probe::COUNTING_ALLOCATOR_INSTALLED`], so a
//! receipt can tell "zero allocations" from "not measured".
//!
//! Allocation accounting and elapsed measurement must not share a region: an
//! active interval updates shared counters per allocation, which serializes
//! across worker threads and would dominate the wall-clock number. If both
//! switches are set, allocation collection wins and wall-clock spans are
//! skipped; the record says so.
//!
//! # Peak memory is a third axis, and it is reported on its own terms
//!
//! Cumulative allocation bytes are not memory usage: a load that allocates and
//! frees the same buffer repeatedly accumulates a large total while resident
//! usage stays small. Two independent peak measurements are therefore recorded
//! alongside the phase data, each with its own scope and honesty label:
//!
//! - **Allocator outstanding peak** — the high-water mark of net outstanding
//!   bytes the counting allocator observed inside the interval. It is
//!   attributable to the measured load, exact for the allocator's own view, and
//!   O(1) per allocation (two relaxed atomics while the interval is open, which
//!   is the same serialized path cumulative counting already takes). It cannot
//!   see `mmap`, thread stacks, or memory allocated before the interval opened,
//!   and because counting and elapsed measurement must not share a region it is
//!   collected in allocation mode only.
//! - **Process RSS high-water** — the kernel's `VmHWM` watermark, reset at the
//!   recorder's start (Linux `/proc/self/clear_refs` value `5`) and read at
//!   `finish`. It sees everything the kernel sees, including `mmap` and thread
//!   stacks, but it is whole-process: it includes preparation and any thread
//!   running during the load. It costs one syscall at each boundary and no
//!   per-allocation work, so it composes with both timing and allocation modes.
//!
//! Neither is a substitute for the other, and either can be absent. A `null`
//! `bytes` with a `not collected`/`not measured` status is never a measured
//! zero, exactly as the allocation section's status rule is defined.
//!
//! # Determinism
//!
//! The real constructor reads the clock-runtime monotonic anchor
//! ([`RealClockAnchor`]), never `std::time::Instant` directly. Unit tests use
//! [`DatasetLoadTimingRecorder::with_now`] with a scripted time source, so span
//! boundaries are asserted exactly and no test waits on real time.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use aiperf_core::clock::{RealClockAnchor, process_elapsed_ns};
use aiperf_core::host_probe::allocation_probe::{self, process_global};
use aiperf_core::host_probe::process_memory;
use serde::Serialize;

/// Environment variable that turns product dataset-load phase timing on.
///
/// @env type: presence
/// @env default: unset (timing disabled)
/// @env description: Presence-only switch that collects per-phase dataset and graph load timings during `aiperf profile` preparation and writes them to `dataset-load-timings.json` in the run's artifact directory. Collecting reads the clock-runtime monotonic anchor around named phases; it changes no load behavior and no measured request timing, but it does add two clock reads per phase. A delta-program compile records `rb_delta_parallel`, `rb_delta_serial` and `rb_delta_shards` in the record's `counters`. These are totals over every delta pass in the load, not per-pass values: the compile runs once for the default endpoint binding and again for each distinct per-turn endpoint override, and the counters and the nine `rb_delta_*` sub-phase durations accumulate across those passes. `rb_delta_parallel` counts the passes that ran the bounded fan-out (0 or 1 on a single-binding load, a sum on a multi-binding one), `rb_delta_serial` counts the passes that ran the serial loop, and `rb_delta_shards` totals the shard count over every pass: a fan-out pass adds the number of shards it split into and a pass that did not split adds 1, so a mixed load's value is the fan-out shards plus one per serial pass. Read the nine `rb_delta_*` sub-phase durations as wall-clock when `rb_delta_parallel` is 0, as aggregate thread-wall time across the shards when `rb_delta_serial` is 0, and as a mixed total that is neither when both are non-zero; divide by `rb_delta_shards` only in the aggregate-CPU case. Ignored when AIPERF_DATASET_ALLOCATIONS is set, because allocation counting and elapsed measurement must not share a region. Authored and resolved source paths are recorded with URL userinfo and credential-bearing query values redacted; redaction changes only this diagnostic copy, never the download URL. Leave it unset for a benchmark whose numbers are reported.
pub const DATASET_TIMING_ENV: &str = "AIPERF_DATASET_TIMING";

/// Environment variable that turns product dataset-load allocation accounting on.
///
/// @env type: presence
/// @env default: unset (allocation accounting disabled)
/// @env description: Presence-only switch that counts allocations and bytes per dataset and graph load phase during `aiperf profile` preparation and writes them to `dataset-load-timings.json`. Requires a binary built with the `alloc-probe` feature; the artifact records whether that allocator was present, so a zero count from an un-instrumented build is never mistaken for a measured zero. Takes precedence over AIPERF_DATASET_TIMING, which it disables for the measured region because counter updates serialize and would corrupt the wall-clock numbers. Authored and resolved source paths are recorded with URL userinfo and credential-bearing query values redacted; redaction changes only this diagnostic copy, never the download URL. Leave it unset for a benchmark whose numbers are reported.
pub const DATASET_ALLOCATIONS_ENV: &str = "AIPERF_DATASET_ALLOCATIONS";

/// Whether the operator asked for dataset-load phase timing.
///
/// Read on every call (never cached) so a test can toggle it, matching the
/// other presence-gated diagnostics in this workspace.
#[must_use]
pub fn dataset_timing_requested() -> bool {
    aiperf_core::env::read_raw_os(DATASET_TIMING_ENV).is_some()
}

/// Whether the operator asked for dataset-load allocation accounting.
#[must_use]
pub fn dataset_allocations_requested() -> bool {
    aiperf_core::env::read_raw_os(DATASET_ALLOCATIONS_ENV).is_some()
}

/// True when a recallment record is wanted for either measurement.
#[must_use]
pub fn dataset_load_record_requested() -> bool {
    dataset_timing_requested() || dataset_allocations_requested()
}

/// Size readings taken at one segment/program publication.
///
/// The content store's entry count is its O(1) published length. The program
/// arena's node count is an O(nodes) walk with no allocation; the recorder
/// reads its span's end clock *before* running that walk, so the walk is never
/// charged to the span it describes. Both counts are exact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ArenaCounts {
    /// Published content-store entries (nodes) at this freeze.
    pub entries: u64,
    /// Accessible program nodes in the arena at this freeze.
    pub program_nodes: u64,
}

/// One completed phase on the recorder's monotonic timeline.
///
/// `start_ns`/`end_ns` are offsets from the recorder's origin, so a consumer
/// can reconstruct both ordering and nesting without any wall-clock meaning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DatasetLoadSpan {
    /// The phase name, stable across runs and formats.
    pub phase: &'static str,
    /// Offset from the recorder origin when the phase began, in nanoseconds.
    pub start_ns: u64,
    /// Offset from the recorder origin when the phase ended, in nanoseconds.
    pub end_ns: u64,
    /// Cheap size readings at the end of a publication phase; `None` elsewhere.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arena: Option<ArenaCounts>,
}

impl DatasetLoadSpan {
    /// Duration of this span in nanoseconds.
    #[must_use]
    pub fn duration_ns(&self) -> u64 {
        self.end_ns.saturating_sub(self.start_ns)
    }
}

/// One cumulative allocation reading at a phase boundary.
///
/// `count`/`bytes` are totals since the allocation interval opened, not
/// per-phase figures: consecutive entries are meant to be differenced. A
/// cumulative timeline is used so nested phases can be attributed from one
/// non-nested counter interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DatasetAllocationMark {
    /// The phase whose end this reading was taken at.
    pub phase: &'static str,
    /// Allocations since the interval opened.
    pub count: u64,
    /// Bytes requested since the interval opened.
    pub bytes: u64,
}

/// Identity of the bytes a load consumed, as far as one metadata read
/// establishes it.
///
/// A content digest is what proves two legs read the same input, but hashing a
/// source inside this process would add a second full read inside the region
/// being measured, which is the perturbation this instrument exists to avoid.
/// The loader therefore reports the metadata it already has and states in
/// [`Self::digest_status`] that no digest was computed, rather than omitting the
/// fact or substituting a hash of something else.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LoadContentIdentity {
    /// Size of the consumed source in bytes, when it was a local readable file
    /// or retained inline text.
    pub bytes: Option<u64>,
    /// Source modification time in nanoseconds since the Unix epoch, from the
    /// same metadata read that produced [`Self::bytes`].
    pub modified_unix_ns: Option<u64>,
    /// Digest of the consumed bytes (`<algorithm>:<hex>`); `None` for every
    /// source this instrument reads today.
    pub digest: Option<String>,
    /// Why [`Self::digest`] is `None`, or that the source has no bytes to
    /// digest. Never a claim that a digest was computed.
    pub digest_status: &'static str,
}

impl LoadContentIdentity {
    /// No digest is computed for a local file source.
    pub const FILE_NOT_DIGESTED: &'static str = "not computed: digesting the source would add a second full read inside the measured load region; record the fixture digest beside this artifact";
    /// No digest is computed for inline authored records.
    pub const RECORDS_NOT_DIGESTED: &'static str = "not computed: digesting the inline records would hash text the loader decodes inside the measured load region";
    /// No digest is computed for a local directory source.
    ///
    /// A graph recorded-trace source is commonly a directory of trace files,
    /// not one file: a digest would have to traverse and read every file, which
    /// is exactly the extra full read inside the measured region this
    /// instrument refuses. The directory's own metadata is still reported.
    pub const DIRECTORY_NOT_DIGESTED: &'static str = "not computed: the source is a directory of files, so digesting it would mean traversing and reading every file inside the measured load region; record the directory's own manifest digest beside this artifact";
    /// A synthesized source has no input bytes to identify.
    pub const SYNTHETIC_NO_BYTES: &'static str = "not applicable: the source is synthesized in-process from its authored distribution, so there are no input bytes to digest";
    /// The public loader's fetched bytes are outside this instrument's view.
    pub const PUBLIC_NOT_OBSERVED: &'static str = "not observed: the public dataset loader fetches and decodes the source, and this instrument never sees those bytes; identify the input by the catalog name and seed";
    /// The authored source carried neither a path nor inline records.
    pub const NO_SOURCE_BYTES: &'static str =
        "not observed: the authored source carried neither a path nor inline records";

    /// Identity of a local file, from one metadata read and no content read.
    #[must_use]
    pub fn for_local_file(path: &std::path::Path) -> Self {
        let metadata = std::fs::metadata(path).ok();
        Self {
            bytes: metadata.as_ref().map(std::fs::Metadata::len),
            modified_unix_ns: metadata.as_ref().and_then(modified_unix_ns),
            digest: None,
            digest_status: Self::FILE_NOT_DIGESTED,
        }
    }

    /// Identity of a local path that may be a file or a directory.
    ///
    /// A directory-backed source reports its modification time but not a byte
    /// count: the directory's own length is an inode size, not the size of the
    /// files a load reads, and reporting it as consumed bytes would be a
    /// fabricated measurement. The digest status names the traversal that was
    /// deliberately not performed.
    #[must_use]
    pub fn for_local_path(path: &std::path::Path) -> Self {
        let Ok(metadata) = std::fs::metadata(path) else {
            return Self::unobserved(Self::FILE_NOT_DIGESTED);
        };
        if !metadata.is_dir() {
            return Self {
                bytes: Some(metadata.len()),
                modified_unix_ns: modified_unix_ns(&metadata),
                digest: None,
                digest_status: Self::FILE_NOT_DIGESTED,
            };
        }
        Self {
            bytes: None,
            modified_unix_ns: modified_unix_ns(&metadata),
            digest: None,
            digest_status: Self::DIRECTORY_NOT_DIGESTED,
        }
    }

    /// Identity of inline authored records, measured by the retained text only.
    #[must_use]
    pub fn for_inline_records(bytes: u64) -> Self {
        Self {
            bytes: Some(bytes),
            modified_unix_ns: None,
            digest: None,
            digest_status: Self::RECORDS_NOT_DIGESTED,
        }
    }

    /// A source with no bytes in this process's view, and the reason why.
    #[must_use]
    pub fn unobserved(digest_status: &'static str) -> Self {
        Self {
            bytes: None,
            modified_unix_ns: None,
            digest: None,
            digest_status,
        }
    }
}

/// Modification time of one metadata read, in nanoseconds since the epoch.
fn modified_unix_ns(metadata: &std::fs::Metadata) -> Option<u64> {
    metadata
        .modified()
        .ok()
        .and_then(|modified| modified.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX))
}

/// The authored dataset source a load is about to read.
///
/// An adapter reports it once it knows what the run authored: the authored
/// path (and, when a remote reference was materialized, the local file whose
/// bytes are read), the effective seed, and the identity the loader could
/// observe without reading the source again.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LoadSource {
    /// Source discriminator: `file`, `public`, `synthetic`, or `records`.
    pub kind: &'static str,
    /// The authored path, for `file` sources. URL credentials are redacted
    /// when the path is recorded through [`DatasetLoadTimingRecorder::note_source`].
    pub path: Option<String>,
    /// Whether the path is a remote reference that the loader resolves through
    /// its local cache.
    pub is_remote_ref: bool,
    /// The local path whose bytes were read, when a remote reference was
    /// materialized and it differs from the authored path. Any URL credentials
    /// are redacted when recorded through [`DatasetLoadTimingRecorder::note_source`].
    pub resolved_path: Option<String>,
    /// The catalog name, for `public` sources.
    pub name: Option<String>,
    /// Effective deterministic seed this load composed with, either the
    /// dataset's own override or the run root. `None` means the load ran with
    /// fresh entropy, which makes two legs incomparable.
    pub seed: Option<u64>,
    /// Identity of the consumed bytes, as far as the loader observed them.
    pub content: LoadContentIdentity,
}

impl LoadSource {
    fn redact_credentials(&mut self) {
        self.path = self.path.take().map(redact_source_path);
        self.resolved_path = self.resolved_path.take().map(redact_source_path);
    }
}

/// Redact remote references without applying URL userinfo heuristics to a
/// scheme-less local filename or a local path that embeds `scheme://` later.
fn redact_source_path(path: String) -> String {
    if crate::dataset::remote_ref::is_remote_ref(&path) {
        aiperf_core::model::exchange::redact::redact_url(&path)
    } else {
        path
    }
}

/// One peak-memory reading, in bytes, with the scope it is attributable to.
///
/// `bytes` is `None` whenever the reading was not collected or not measured.
/// Serialising an absent reading as `0` would make a build without the feature
/// indistinguishable from a load that genuinely peaked at zero, which is why
/// the number and the status travel together.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PeakMemoryReading {
    /// Peak resident or outstanding bytes, or `None` when there is no reading.
    pub bytes: Option<u64>,
    /// What the number covers: `allocator_outstanding` or `process_rss_hwm`.
    pub scope: &'static str,
    /// Honest label distinguishing `measured` from every not-collected reason.
    pub status: String,
}

impl Default for PeakMemoryReading {
    fn default() -> Self {
        Self {
            bytes: None,
            scope: "none",
            status: "not collected: no peak-memory measurement was taken".to_owned(),
        }
    }
}

/// Peak memory for one recorded load, on both axes.
///
/// See the module documentation for why both are reported instead of choosing
/// one: the allocator peak is attributable but blind to `mmap`, while the
/// kernel RSS watermark is complete but whole-process.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PeakMemory {
    /// High-water mark of net outstanding bytes inside the allocation interval.
    pub allocator_outstanding_peak: PeakMemoryReading,
    /// Kernel peak-RSS watermark (`VmHWM`) since this recorder reset it.
    pub process_rss_hwm: PeakMemoryReading,
    /// Unit of both readings. Always `bytes`; emitted so no reader has to guess.
    pub unit: &'static str,
}

impl Default for PeakMemory {
    fn default() -> Self {
        let unmeasured = "not collected: no peak-memory measurement was taken";
        Self {
            allocator_outstanding_peak: PeakMemoryReading {
                bytes: None,
                scope: "allocator_outstanding",
                status: unmeasured.to_owned(),
            },
            process_rss_hwm: PeakMemoryReading {
                bytes: None,
                scope: "process_rss_hwm",
                status: unmeasured.to_owned(),
            },
            unit: PEAK_MEMORY_UNIT,
        }
    }
}

/// Unit of every number in the `peak_memory` section.
pub const PEAK_MEMORY_UNIT: &str = "bytes";

/// Outcome of resetting the kernel peak-RSS watermark at recorder start.
#[derive(Clone, Debug, PartialEq, Eq)]
enum RssReset {
    /// The kernel watermark was reset; a reading at `finish` covers this load.
    Reset,
    /// The caller asked for no watermark (a deterministic test recorder).
    NotRequested,
    /// The reset failed, with the reason a receipt should carry.
    Failed(String),
}

/// The instrument's own identity, compiled into the binary.
///
/// A receipt must be able to say which instrument produced an artifact; a
/// source-file hash cannot establish that.
pub const INSTRUMENT_NAME: &str = "dataset-load-timings";
/// Revision of the emitted schema and collection semantics.
///
/// A reader selects fields by the stamped revision; a record below a listed
/// revision lacks the field:
///
/// - Revision 4: records on the prepared-corpus restore paths, and
///   `tokenizer_resolve` as a non-dataset phase.
/// - Revision 5: `load_outcome` and `failure`, so a record can describe a load
///   that failed. An earlier record describes only a completed load.
/// - Revision 6: `legacy_weka_load` and its nested dataset phases.
/// - Revision 7: the `counters` map of named call counts for the instrumented
///   compile loops, which distinguishes linear from quadratic work.
/// - Revision 8: the `peak_memory` section, an allocator outstanding peak and
///   a kernel peak-RSS high-water, each with its own scope and honesty status.
///
/// `timing_collected` requires an observed dataset-load phase, not preparation
/// alone. `preparation_start`, `tokenizer_prepare`, `dataset_prepare`,
/// `dataset_decode`, `configuration_announce` and `preparation_runtime` are
/// non-dataset phases. Revision 8 and earlier can mark preparation-only records
/// as collected loads; those measurements are not comparable.
///
/// `threads.observed` is the configured width of rayon's shared pool, resolved
/// without constructing it. A revision-8 record proves an existing pool's pin;
/// revision 9 and later do not. Preparation wall-clock spans require
/// `AIPERF_DATASET_TIMING`; under `AIPERF_DATASET_ALLOCATIONS` alone, phase
/// boundaries still contribute `cumulative_marks`.
///
/// For revision 10 and later, nine `DeltaSpanNanos` phases (`rb_delta_resolve`,
/// `rb_delta_compile_body`, `rb_delta_wires`, `rb_delta_program_push`,
/// `rb_delta_probe`, `rb_delta_request_new`, `rb_delta_handles`,
/// `rb_delta_compiler_new`, `rb_delta_prompts`) accumulate thread-wall time
/// across parallel shards. On the serial path they measure wall-clock work.
/// `rb_delta_spec` accumulates serial spec-loop intervals; `rb_delta_merge`
/// measures one wall-clock interval.
///
/// The `counters` map identifies the path: `rb_delta_parallel` counts fan-out
/// passes, `rb_delta_serial` counts serial passes, and `rb_delta_shards` totals
/// shards, counting an unsplit pass as one. A load runs one delta pass per
/// precomputable endpoint binding, so these are totals over all passes. Read
/// the nine phases as wall-clock when `rb_delta_parallel` is zero, aggregate
/// thread-wall time when `rb_delta_serial` is zero, and a mixed total that is
/// neither when both are nonzero. One parallel pass does not prove all passes
/// use fan-out.
///
/// Published-corpus restore records use `corpus_read` for snapshot reading and
/// early validation; endpoint preparation or tokenizer resolution precedes
/// `corpus_restore`. Revision-10 records are comparable with revision 11 only
/// when they contain `corpus_read`; otherwise `corpus_restore` includes that
/// read and validation. `total_ns` always measures the recorder's whole elapsed
/// time.
///
/// `cache_at_load_start.remote_offline` is the effective boolean environment
/// remote-reference offline policy. Revision 11 and earlier carry the raw
/// first configured value or null. Neither representation includes a host's
/// `ResolveConstraints.offline` constraint.
pub const INSTRUMENT_REVISION: u32 = 12;

/// Whether the load this record describes produced a dataset.
///
/// A record is written on both paths, so the outcome must be an explicit
/// field: a timeline alone cannot distinguish "the load finished" from "the
/// load stopped part-way and the process reported an error". A record that
/// claimed a completed load for a failure would be worse than no record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadOutcome {
    /// The load returned its dataset; the timeline covers the completed load.
    #[default]
    Completed,
    /// The load returned an error or unwound. Spans cover only the work that
    /// ran before the failure. `total_ns` is zero when the failure preceded
    /// every load phase; see [`DatasetLoadTimings::total_ns`] for what the field
    /// reports otherwise.
    Failed,
}

impl LoadOutcome {
    /// Stable artifact label for this outcome.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }
}

/// Runtime phases surrounding, but not measuring, a dataset or graph load.
///
/// Preparation, concurrent readiness and binding are not evidence that a load
/// ran. A record carrying only these cannot report `timing_collected`; the
/// artifact's `timing_status` names that missing measurement.
///
/// The graph-load preparation path records its work in this order before the
/// load itself (`lower_graph` in the engine runtime):
/// `preparation_start`, `endpoint_prepare`, `tokenizer_prepare`,
/// `dataset_prepare`, `dataset_decode`, `configuration_announce`,
/// `tokenizer_load`, `preparation_runtime`, then `graph_load` — the load.
/// Every phase before `graph_load` is listed here so a record that failed
/// during preparation is not presented as a measured load. `graph_load` is
/// deliberately absent: it is the load, and so are `graph_input_load` and
/// `graph_bundle_validate`, which it wraps.
pub const NON_DATASET_PHASES: &[&str] = &[
    "preparation_start",
    "endpoint_prepare",
    "tokenizer_resolve",
    "tokenizer_prepare",
    "dataset_prepare",
    "dataset_decode",
    "configuration_announce",
    "tokenizer_load",
    "preparation_runtime",
    "readiness_probe",
    "resident_bind",
];

/// The complete, serializable record of one product dataset/graph load.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DatasetLoadTimings {
    /// Every completed span, ordered by start offset.
    pub spans: Vec<DatasetLoadSpan>,
    /// Duration of the whole recorded load in nanoseconds.
    ///
    /// Zero when wall-clock collection was skipped (allocation mode) and when
    /// the record observed no dataset phase to time (see
    /// [`Self::timing_collected`]). The span list still carries whatever was
    /// recorded, so a preparation-only timeline is not lost — it is simply not
    /// presented as a load duration.
    pub total_ns: u64,
    /// Offset from process start to the moment this load began, in nanoseconds.
    ///
    /// Places the load on the process wall-clock line; `None` when the process
    /// anchor was unavailable.
    pub process_offset_ns: Option<u64>,
    /// Whether the endpoint readiness probe ran concurrently with this load.
    ///
    /// Product preparation wall clock is `max(readiness, load)`, so a load
    /// duration is only interpretable against this flag.
    pub readiness_probe_overlapped: bool,
    /// Whether this record carries a wall-clock timeline of a load.
    ///
    /// True only when spans were collected **and** at least one of them
    /// describes the load itself (any phase outside [`NON_DATASET_PHASES`]). A run
    /// whose graph adapter was never handed the recorder still records the
    /// preparation phases of `lower_graph` (`preparation_start`,
    /// `tokenizer_prepare`, `dataset_prepare`, `dataset_decode`,
    /// `configuration_announce`, `tokenizer_load`, `preparation_runtime`);
    /// reporting that record as collected would present a load that was not
    /// measured as measured, which is the defect this flag exists to prevent.
    ///
    /// This is a measurement fact, not a success claim: a failed load can
    /// still have collected a real (partial) timeline. Read
    /// [`Self::load_outcome`] for whether the load completed.
    pub timing_collected: bool,
    /// Whether the load produced a dataset or ended in failure.
    pub load_outcome: LoadOutcome,
    /// The failure that ended the load, when [`Self::load_outcome`] is
    /// [`LoadOutcome::Failed`].
    ///
    /// `None` when the load completed, and also when it failed without a
    /// captured message (an unwind, or a path that only knows it did not
    /// return normally). The outcome field is authoritative; this is
    /// diagnostic detail.
    pub failure: Option<String>,
    /// Whether allocation counting was requested.
    pub allocations_requested: bool,
    /// Whether the binary installs the allocation-counting global allocator.
    pub counting_allocator: bool,
    /// Cumulative allocation readings at phase boundaries, in completion order.
    pub allocation_marks: Vec<DatasetAllocationMark>,
    /// Always-allocated interval totals (`None` when accounting was inactive).
    pub allocation_total: Option<DatasetAllocationMark>,
    /// Peak memory, on the allocator axis and the kernel RSS axis.
    pub peak_memory: PeakMemory,
    /// Cache roots and their existence **at load start**, plus the warmth
    /// verdict (always `unknown` for a local path; see the artifact).
    pub cache_at_load_start: serde_json::Value,
    /// The authored source, when an adapter reported it before loading.
    pub source: Option<LoadSource>,
    /// Configured width of the process rayon pool when this load started.
    ///
    /// Resolved from `RAYON_NUM_THREADS` (then the deprecated
    /// `RAYON_RS_NUM_CPUS`, then the host default) exactly as `rayon-core`
    /// resolves it, capped at [`rayon::max_num_threads`], and **without
    /// building the pool** — see [`crate::dataset::rayon_width`]. It is the width
    /// rayon's default builder would use, not proof that a pool was built or
    /// that it took a pinned value. A load that never touches rayon therefore
    /// reports the same width as one that does; the field is a census of the
    /// configured pool, not of threads actually spawned. Use
    /// [`Self::threads_available`] for the host's own parallelism.
    ///
    /// Three cases make it drift from the pool the work actually ran on: a
    /// global pool built before a later environment change keeps its original
    /// width; a recorder constructed inside a custom pool's `install` still
    /// reports the process-wide width; and a recorded-trace load reports the
    /// shared width even when its dominant phase ran on the bounded content
    /// pool that `crate::graph::recorded_trace` runs the content pre-pass on
    /// (`CONTENT_POOL_MAX_THREADS`, at most 16). The last one does occur in
    /// product code for `dynamo_trace`, so read this field as the shared pool's
    /// configured width, not as the width of every phase in the load.
    pub threads_observed: usize,
    /// Host parallelism the process could have used.
    pub threads_available: Option<usize>,
    /// 1-based index of this load within the process.
    pub load_index: u64,
    /// Named call counts accumulated by the instrumented loops.
    ///
    /// These answer "does this phase's work scale with the corpus, or with the
    /// square of it?" without a profiler: the same counter read at two corpus
    /// sizes is linear when it scales with the size ratio and quadratic when it
    /// scales with its square. Empty (and omitted from the artifact) when no
    /// counted region ran, so an older reader sees no new field.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub counters: std::collections::BTreeMap<&'static str, u64>,
}

impl DatasetLoadTimings {
    /// Sum of every span's duration for one phase.
    ///
    /// A phase recorded more than once (the windowed streaming path, or one
    /// graph document root) sums across its spans. Nested phases each count
    /// their own duration, so a consumer computing an exclusive breakdown must
    /// use [`Self::spans`] and the recorded ordering, not this total.
    #[must_use]
    pub fn phase_total_ns(&self, phase: &str) -> u64 {
        self.spans
            .iter()
            .filter(|span| span.phase == phase)
            .map(DatasetLoadSpan::duration_ns)
            .sum()
    }

    /// Every distinct phase name in first-start order.
    #[must_use]
    pub fn phase_names(&self) -> Vec<&'static str> {
        let mut ordered = self.spans.clone();
        ordered.sort_by_key(|span| span.start_ns);
        let mut seen: Vec<&'static str> = Vec::new();
        for span in ordered {
            if !seen.contains(&span.phase) {
                seen.push(span.phase);
            }
        }
        seen
    }

    /// Phase names this record collected that describe the load itself.
    ///
    /// Excludes [`NON_DATASET_PHASES`], which frame the load without measuring
    /// it. Empty means no load phase ran under the recorder.
    #[must_use]
    pub fn dataset_phase_names(&self) -> Vec<&'static str> {
        self.phase_names()
            .into_iter()
            .filter(|phase| !NON_DATASET_PHASES.contains(phase))
            .collect()
    }

    /// Honest label for the `timing` section of the artifact.
    ///
    /// Mirrors [`Self::allocation_status`]: a boolean alone cannot distinguish
    /// "not asked for" from "asked for but nothing observed", and the second is
    /// a defect rather than a quiet zero.
    ///
    /// A failed load wins over every other label. Its spans are real but
    /// partial, and its `total_ns` is the time spent before the failure, so
    /// reporting it as `collected` would present a load that never produced a
    /// dataset as a completed measurement.
    #[must_use]
    fn timing_status(&self) -> &'static str {
        if self.load_outcome == LoadOutcome::Failed {
            return "failed: the load did not complete";
        }
        if self.timing_collected {
            return "collected";
        }
        if self.allocations_requested {
            return "not collected: allocation accounting owns the measured region";
        }
        if self.spans.is_empty() {
            "not collected: the load recorded no phase"
        } else {
            "not collected: the load recorded no dataset phase"
        }
    }

    /// Honest label for the `allocations` section of the artifact.
    ///
    /// `"measured"` is reserved for an interval that closed **and** observed at
    /// least one allocation. A closed interval that recorded phase boundaries
    /// and still counted zero is not a measurement: a real load requests
    /// memory, so a zero over recorded phases means the counting path is not
    /// connected to the probe that was opened (or the process was told to
    /// disable counting), not that the load was free. Reporting that zero as
    /// measured is the false-zero this label exists to prevent.
    ///
    /// A closed interval with no phase boundary at all cannot attest that any
    /// work ran, so its zero is labelled the same way rather than promoted to a
    /// measurement.
    fn allocation_status(&self) -> &'static str {
        if !self.allocations_requested {
            return "not requested";
        }
        if !self.counting_allocator {
            return "not measured: binary has no counting allocator";
        }
        match self.allocation_total {
            None => "not measured: probe did not run",
            Some(total) if total.count > 0 => "measured",
            Some(_) if self.allocation_marks.is_empty() => {
                "not measured: counting allocator observed no allocations"
            }
            Some(_) => {
                "not measured: counting allocator observed no allocations over a load that recorded phases"
            }
        }
    }

    /// Serialize the record for the run artifact.
    ///
    /// Derived per-phase totals are emitted alongside the raw spans so a
    /// receipt can read one number per phase without re-implementing the sum.
    ///
    /// # Errors
    ///
    /// Propagates a serialization failure; the record contains only owned
    /// scalars and string literals, so this is unreachable in practice.
    pub fn to_artifact_json(&self) -> Result<Vec<u8>, serde_json::Error> {
        let mut totals = serde_json::Map::new();
        for phase in self.phase_names() {
            totals.insert(
                phase.to_owned(),
                serde_json::Value::from(self.phase_total_ns(phase)),
            );
        }
        let allocation_status = self.allocation_status();
        let timing_status = self.timing_status();
        let mut artifact = serde_json::json!({
            "schema_version": 1,
            "artifact": "dataset-load-timings",
            "instrument": {
                "name": INSTRUMENT_NAME,
                "revision": INSTRUMENT_REVISION,
            },
            "unit": "nanoseconds",
            "load_index": self.load_index,
            "load_outcome": self.load_outcome.as_str(),
            "failure": self.failure,
            "timing_collected": self.timing_collected,
            "timing_status": timing_status,
            "total_ns": self.total_ns,
            "process_offset_ns": self.process_offset_ns,
            "process": process_identity(),
            "threads": {
                "observed": self.threads_observed,
                "available_parallelism": self.threads_available,
            },
            "source": self.source,
            "cache_at_load_start": self.cache_at_load_start,
            "cache_verdict": {
                "verdict": "unknown",
                "reason": "This process cannot observe whether the source bytes were already in the page/FS cache: a first and a second read of the same local path are indistinguishable from inside the loader. A local-path load must be labelled cold or warm by the harness (cold store, or page cache dropped before the run) and recorded beside this artifact; the runner must refuse rather than assume cold.",
            },
            "readiness_probe_overlapped": self.readiness_probe_overlapped,
            "phase_totals_ns": totals,
            "spans": self.spans,
            "allocations": {
                "requested": self.allocations_requested,
                "counting_allocator": self.counting_allocator,
                "build_feature": allocation_probe::COUNTING_ALLOCATOR_BUILD_FEATURE,
                "status": allocation_status,
                "total": self.allocation_total,
                "cumulative_marks": self.allocation_marks,
            },
            "peak_memory": {
                "unit": self.peak_memory.unit,
                "note": "A null `bytes` with a not-collected/not-measured status is not a measured zero. allocator_outstanding_peak is attributable to the measured interval but blind to mmap, thread stacks and memory allocated before the interval opened; process_rss_hwm is the kernel's whole-process watermark, so it includes preparation and any concurrent thread.",
                "allocator_outstanding_peak": self.peak_memory.allocator_outstanding_peak,
                "process_rss_hwm": self.peak_memory.process_rss_hwm,
            },
        });
        // Omitted rather than emitted empty: a record that counted nothing
        // should look exactly like one from before this field existed.
        if !self.counters.is_empty() {
            artifact["counters"] = serde_json::to_value(&self.counters)?;
        }
        let mut bytes = serde_json::to_vec_pretty(&artifact)?;
        bytes.push(b'\n');
        Ok(bytes)
    }
}

/// Mutable recorder state, held behind one short-lived lock.
struct RecorderState {
    spans: Vec<DatasetLoadSpan>,
    /// Per-phase duration totals for phases recorded once per row.
    ///
    /// A per-row phase would otherwise append one span per row, which at
    /// corpus scale is millions of records and a large share of the very loop
    /// being measured. Aggregated phases keep the same total with a fixed-size
    /// record, so the instrument does not dominate its own subject.
    aggregated: Vec<(&'static str, u64)>,
    allocation_marks: Vec<DatasetAllocationMark>,
    allocation_probe: Option<process_global::AllocationProbe>,
    source: Option<LoadSource>,
    counters: std::collections::BTreeMap<&'static str, u64>,
}

/// Stack-local span handle; the phase is recorded when it drops.
///
/// Bind it (`let _read = recorder.span("read_rows");`). Binding to `_` drops
/// it immediately and records a zero-length phase.
pub struct DatasetLoadSpanGuard<'a> {
    recorder: &'a DatasetLoadTimingRecorder,
    phase: &'static str,
    start_ns: u64,
}

impl Drop for DatasetLoadSpanGuard<'_> {
    fn drop(&mut self) {
        self.recorder.close_phase(self.phase, self.start_ns, None);
    }
}

/// Stack-local handle for a phase recorded once per row.
///
/// The phase's duration is added to a per-phase total instead of appending one
/// span per call. The record still reports the same summed duration; only the
/// per-row span list is collapsed. Use it for a phase that runs on every row of
/// a corpus loop, where the raw span list would otherwise grow with the corpus.
pub struct AggregateSpanGuard<'a> {
    recorder: &'a DatasetLoadTimingRecorder,
    phase: &'static str,
    start_ns: u64,
}

impl Drop for AggregateSpanGuard<'_> {
    fn drop(&mut self) {
        self.recorder.accumulate_phase(self.phase, self.start_ns);
    }
}

/// Records the `ProgramArena::validate` phase inside a paired freeze.
///
/// Implements the segment store's observer seam so the store can time its own
/// validation without depending on this instrument.
pub struct FreezeValidateObserver<'a> {
    recorder: &'a DatasetLoadTimingRecorder,
    phase: &'static str,
}

impl aiperf_core::segment_store::layered::FreezePhaseObserver for FreezeValidateObserver<'_> {
    fn validate_start(&self) -> u64 {
        self.recorder.mark()
    }

    fn validate_end(&self, mark: u64) {
        let _ = self.recorder.record(self.phase, mark);
    }
}

/// Collects named phase spans and allocation readings for one product load.
///
/// Cheap to share by reference; not `Clone` so exactly one owner finalizes the
/// record. State is appended under a short-lived mutex that is never held
/// across an await.
pub struct DatasetLoadTimingRecorder {
    origin_ns: i64,
    now_ns: Box<dyn Fn() -> i64 + Send + Sync>,
    process_offset_ns: Option<u64>,
    timing_active: bool,
    /// Whether allocation accounting was requested when this recorder was
    /// built.
    ///
    /// Captured once, so the record's `requested` flag cannot disagree with the
    /// mode the collection actually ran under if the environment changes
    /// mid-load.
    allocations_requested: bool,
    /// Whether the kernel peak-RSS watermark was reset when this recorder
    /// started, and if not, why.
    ///
    /// The watermark is monotonic for the process, so a reading without a
    /// successful reset covers the whole process lifetime. Reporting that as
    /// this load's peak would misattribute unrelated preparation memory, so a
    /// failed reset is recorded as not collected instead.
    process_rss_reset: RssReset,
    readiness_probe_overlapped: AtomicBool,
    cache_at_load_start: serde_json::Value,
    threads_observed: usize,
    threads_available: Option<usize>,
    load_index: u64,
    state: Mutex<RecorderState>,
}

impl DatasetLoadTimingRecorder {
    /// Start a recorder on the clock-runtime monotonic timeline.
    ///
    /// Wall-clock spans are collected only when `AIPERF_DATASET_TIMING` is set;
    /// allocation counting only when `AIPERF_DATASET_ALLOCATIONS` is set. With
    /// both, allocation counting wins and spans are skipped, because an active
    /// counting interval would dominate the elapsed number.
    #[must_use]
    pub fn real() -> Self {
        let anchor = RealClockAnchor::now();
        Self::new(
            anchor.now_ns(),
            Box::new(move || anchor.now_ns()),
            dataset_timing_requested() && !dataset_allocations_requested(),
            dataset_allocations_requested(),
            true,
        )
    }

    /// Start a recorder on a caller-supplied monotonic nanosecond source.
    ///
    /// Exists for deterministic tests: the source is read when a phase opens
    /// and when it closes, so a scripted source yields exact boundaries without
    /// waiting on real time. It takes no kernel memory reading: a scripted
    /// recorder reports peak memory as not collected rather than sampling the
    /// real process under a test.
    #[cfg(any(test, feature = "test-util"))]
    #[must_use]
    pub fn with_now(now_ns: impl Fn() -> i64 + Send + Sync + 'static) -> Self {
        Self::new(now_ns(), Box::new(now_ns), true, false, false)
    }

    fn new(
        origin_ns: i64,
        now_ns: Box<dyn Fn() -> i64 + Send + Sync>,
        timing_active: bool,
        allocations_active: bool,
        sample_process_peak_rss: bool,
    ) -> Self {
        let process_offset_ns = Some(process_elapsed_ns().max(0) as u64);
        let allocation_probe = (allocations_active
            && allocation_probe::COUNTING_ALLOCATOR_INSTALLED)
            .then(process_global::AllocationProbe::start);
        // Reset the kernel watermark before the load runs, so the peak read at
        // `finish` covers this load instead of the whole process lifetime. One
        // syscall at each boundary, and nothing per allocation, so this can
        // coexist with either collection mode.
        let process_rss_reset = if sample_process_peak_rss {
            match process_memory::reset_peak_rss() {
                Ok(()) => RssReset::Reset,
                Err(error) => RssReset::Failed(error.to_string()),
            }
        } else {
            RssReset::NotRequested
        };
        // Snapshot the cache roots *before* the load opens anything, so a root
        // created by the load itself cannot be mistaken for a warm cache.
        let cache_at_load_start = cache_environment();
        Self {
            origin_ns,
            now_ns,
            process_offset_ns,
            timing_active,
            allocations_requested: allocations_active,
            process_rss_reset,
            readiness_probe_overlapped: AtomicBool::new(false),
            cache_at_load_start,
            threads_observed: crate::dataset::rayon_width::rayon_threads_observed(),
            threads_available: std::thread::available_parallelism()
                .ok()
                .map(std::num::NonZeroUsize::get),
            load_index: next_load_index(),
            state: Mutex::new(RecorderState {
                spans: Vec::new(),
                aggregated: Vec::new(),
                allocation_marks: Vec::new(),
                allocation_probe,
                source: None,
                counters: std::collections::BTreeMap::new(),
            }),
        }
    }

    /// Record the authored source this load is about to read.
    ///
    /// Only this diagnostic copy is redacted; the loader retains the authored
    /// URL it needs to materialize the source.
    pub fn note_source(&self, mut source: LoadSource) {
        source.redact_credentials();
        self.lock().source = Some(source);
    }

    /// Offset in nanoseconds from this recorder's origin.
    fn elapsed_ns(&self) -> u64 {
        ((self.now_ns)() - self.origin_ns).max(0) as u64
    }

    fn lock(&self) -> MutexGuard<'_, RecorderState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Record that the endpoint readiness probe ran inside this load's
    /// envelope, so `max(readiness, load)` is not mistaken for `load`.
    pub fn note_readiness_probe_overlapped(&self) {
        self.readiness_probe_overlapped
            .store(true, Ordering::Relaxed);
    }

    /// Open a phase. The returned guard records it on drop.
    #[must_use = "the phase is recorded when the returned guard drops"]
    pub fn span(&self, phase: &'static str) -> DatasetLoadSpanGuard<'_> {
        DatasetLoadSpanGuard {
            recorder: self,
            phase,
            start_ns: self.elapsed_ns(),
        }
    }

    /// Open a phase that runs once per row, recorded as a per-phase total.
    ///
    /// Behaves like [`Self::span`] for the reported duration, but folds every
    /// call into one total instead of appending a span per row. Use it only for
    /// a phase inside a corpus loop: a phase that runs a handful of times
    /// should keep its individual spans so ordering and nesting stay readable.
    #[must_use = "the phase is recorded when the returned guard drops"]
    pub fn span_aggregate(&self, phase: &'static str) -> AggregateSpanGuard<'_> {
        AggregateSpanGuard {
            recorder: self,
            phase,
            start_ns: self.elapsed_ns(),
        }
    }

    /// Current offset from this recorder's origin, in nanoseconds.
    ///
    /// For code that marks a phase boundary only after the work (a
    /// mark-to-mark compiler): capture the boundary with [`Self::mark`] before
    /// the work and hand it to [`Self::record`] afterwards.
    #[must_use]
    pub fn mark(&self) -> u64 {
        self.elapsed_ns()
    }

    /// Whether wall-clock spans are being collected.
    ///
    /// A caller that instruments a region outside this crate — the endpoint
    /// media derivation is one — asks before it starts reading the clock, so
    /// allocation-only and unmeasured runs pay nothing for a span that would
    /// never be recorded.
    #[must_use]
    pub fn timing_active(&self) -> bool {
        self.timing_active
    }

    /// Record one already-completed interval and return the end offset.
    pub fn record(&self, phase: &'static str, start_ns: u64) -> u64 {
        self.close_phase(phase, start_ns, None)
    }

    /// Record one already-completed publication interval with its size readings.
    ///
    /// Used for a freeze whose node/entry counts are only known once the
    /// publication returns. The span's end clock is read first and `arena` is
    /// evaluated afterwards, so the count walk is not charged to the span. The
    /// counts ride along so a reader can correlate re-validation cost with the
    /// arena it walked.
    pub fn record_with_arena(
        &self,
        phase: &'static str,
        start_ns: u64,
        arena: impl FnOnce() -> ArenaCounts,
    ) -> u64 {
        let end_ns = self.elapsed_ns();
        let arena = arena();
        self.push_phase(phase, start_ns, end_ns, Some(arena))
    }

    /// Record an **accumulated** duration for a phase that ran as many short
    /// regions rather than one contiguous interval.
    ///
    /// A per-item `span()` inside a loop over millions of turns would take the
    /// recorder's mutex per item and dominate the very cost it measures, so the
    /// loop instead reads [`Self::mark`] around each region and sums the
    /// differences locally. This publishes that sum as one span whose
    /// `duration_ns` (and therefore its contribution to `phase_totals_ns`) is
    /// exactly the accumulated time.
    ///
    /// The `start_ns`/`end_ns` offsets are a synthetic interval ending at this
    /// call, not a contiguous wall-clock region: read `duration_ns` or
    /// `phase_totals_ns` for the accumulated figure and do not treat the
    /// offsets as placement on the timeline.
    pub fn record_accumulated(&self, phase: &'static str, total_ns: u64) -> u64 {
        let end_ns = self.elapsed_ns();
        self.push_phase(phase, end_ns.saturating_sub(total_ns), end_ns, None)
    }

    /// Add call counts for named operations, in one lock acquisition.
    ///
    /// Callers accumulate locally across a loop and publish once, for the same
    /// reason [`Self::record_accumulated`] exists: a per-item lock would cost
    /// more than the work being counted. Counts are additive, so a pass that
    /// runs more than once reports its total.
    ///
    /// These are counts, not durations: a reader comparing the same counter at
    /// two corpus sizes can tell linear work (the counter grows with the size
    /// ratio) from quadratic work (it grows with the square).
    pub fn record_counters(&self, counters: &[(&'static str, u64)]) {
        if !self.timing_active || counters.is_empty() {
            return;
        }
        let mut state = self.lock();
        for &(name, count) in counters {
            *state.counters.entry(name).or_insert(0) += count;
        }
    }

    /// Observer for the `ProgramArena::validate` call inside a paired freeze.
    ///
    /// The segment store cannot depend on this crate, so it exposes a small
    /// observer seam for the phases inside a freeze; this adapter records them
    /// on the same timeline as every other span.
    #[must_use]
    pub fn freeze_observer(&self, phase: &'static str) -> FreezeValidateObserver<'_> {
        FreezeValidateObserver {
            recorder: self,
            phase,
        }
    }

    /// Close one phase: append its span (timing mode) and its allocation
    /// reading (allocation mode), returning the recorded end offset.
    fn close_phase(&self, phase: &'static str, start_ns: u64, arena: Option<ArenaCounts>) -> u64 {
        let end_ns = self.elapsed_ns();
        self.push_phase(phase, start_ns, end_ns, arena)
    }

    /// Add one per-row phase's duration to its phase total.
    fn accumulate_phase(&self, phase: &'static str, start_ns: u64) {
        if !self.timing_active {
            return;
        }
        let duration_ns = self.elapsed_ns().saturating_sub(start_ns);
        let mut state = self.lock();
        match state.aggregated.iter_mut().find(|(name, _)| *name == phase) {
            Some((_, total)) => *total = total.saturating_add(duration_ns),
            None => state.aggregated.push((phase, duration_ns)),
        }
    }

    /// Append one already-closed phase and return its end offset.
    fn push_phase(
        &self,
        phase: &'static str,
        start_ns: u64,
        end_ns: u64,
        arena: Option<ArenaCounts>,
    ) -> u64 {
        let mut state = self.lock();
        if self.timing_active {
            state.spans.push(DatasetLoadSpan {
                phase,
                start_ns,
                end_ns,
                arena,
            });
        }
        if state.allocation_probe.is_some() {
            let sample = process_global::snapshot();
            state.allocation_marks.push(DatasetAllocationMark {
                phase,
                count: sample.allocation_count,
                bytes: sample.allocated_bytes,
            });
        }
        end_ns
    }

    /// Close collection and produce the record of a completed load.
    #[must_use]
    pub fn finish(&self) -> DatasetLoadTimings {
        self.finish_with(LoadOutcome::Completed, None)
    }

    /// Close collection and produce the record of a load that failed.
    ///
    /// The timeline is the same one [`Self::finish`] would produce — every span
    /// that opened before the failure is closed by its guard — but the record
    /// says the load did not complete, so a partial timeline is never read as a
    /// fast success. `failure` is the diagnostic message when the caller has
    /// one; the outcome field is authoritative even when it does not.
    #[must_use]
    pub fn finish_failed(&self, failure: impl Into<String>) -> DatasetLoadTimings {
        self.finish_with(LoadOutcome::Failed, Some(failure.into()))
    }

    fn finish_with(
        &self,
        load_outcome: LoadOutcome,
        failure: Option<String>,
    ) -> DatasetLoadTimings {
        let (
            mut spans,
            aggregated,
            marks,
            allocation_total,
            allocator_peak_bytes,
            source,
            counters,
        ) = {
            let mut state = self.lock();
            let spans = std::mem::take(&mut state.spans);
            let aggregated = std::mem::take(&mut state.aggregated);
            let marks = state.allocation_marks.clone();
            let source = state.source.clone();
            let counters = std::mem::take(&mut state.counters);
            // Read the peak while the interval is still open: `finish` below
            // closes it, and the counter is reset by the next interval.
            let peak = state
                .allocation_probe
                .as_ref()
                .and_then(|_| process_global::outstanding_peak_bytes());
            let total = state.allocation_probe.take().map(|probe| {
                let sample = probe.finish();
                DatasetAllocationMark {
                    phase: "total",
                    count: sample.allocation_count,
                    bytes: sample.allocated_bytes,
                }
            });
            (spans, aggregated, marks, total, peak, source, counters)
        };
        // One synthetic span per aggregated phase carries the summed duration.
        // Its start offset is zero because the per-row boundary it would have
        // had is not retained; consumers read `phase_totals_ns`, not the
        // aggregate span's position.
        for (phase, duration_ns) in aggregated {
            spans.push(DatasetLoadSpan {
                phase,
                start_ns: 0,
                end_ns: duration_ns,
                arena: None,
            });
        }
        // Stable sort by start offset: phases that begin at the same offset
        // keep their completion order, which is the order they were recorded in.
        spans.sort_by_key(|span| span.start_ns);
        // A phase outside the preparation envelope distinguishes a measured
        // load from setup-only observation. Graph adapters share the recorder
        // through one trait method; only spans actually observed here establish
        // that dataset loading occurred.
        let load_observed = spans
            .iter()
            .any(|span| !NON_DATASET_PHASES.contains(&span.phase));
        let timing_collected = self.timing_active && load_observed;
        let total_ns = if timing_collected {
            self.elapsed_ns()
        } else {
            0
        };
        let peak_memory = PeakMemory {
            allocator_outstanding_peak: allocator_peak_reading(
                self.allocations_requested,
                allocation_probe::COUNTING_ALLOCATOR_INSTALLED,
                allocation_total,
                allocator_peak_bytes,
            ),
            process_rss_hwm: self.process_rss_reading(),
            unit: PEAK_MEMORY_UNIT,
        };
        DatasetLoadTimings {
            spans,
            total_ns,
            counters,
            process_offset_ns: self.process_offset_ns,
            readiness_probe_overlapped: self.readiness_probe_overlapped.load(Ordering::Relaxed),
            timing_collected,
            load_outcome,
            failure,
            allocations_requested: self.allocations_requested,
            counting_allocator: allocation_probe::COUNTING_ALLOCATOR_INSTALLED,
            allocation_marks: marks,
            allocation_total,
            peak_memory,
            cache_at_load_start: self.cache_at_load_start.clone(),
            source,
            threads_observed: self.threads_observed,
            threads_available: self.threads_available,
            load_index: self.load_index,
        }
    }

    /// The kernel peak-RSS reading for this load, or why there is none.
    fn process_rss_reading(&self) -> PeakMemoryReading {
        match &self.process_rss_reset {
            RssReset::NotRequested => {
                return PeakMemoryReading {
                    bytes: None,
                    scope: "process_rss_hwm",
                    status: "not collected: this recorder did not reset the kernel watermark, \
                             so a lifetime reading would not be attributable to this load"
                        .to_owned(),
                };
            }
            RssReset::Failed(reason) => {
                return PeakMemoryReading {
                    bytes: None,
                    scope: "process_rss_hwm",
                    status: format!(
                        "not collected: the kernel peak-RSS watermark could not be reset at \
                         load start ({reason}); a process-lifetime watermark is not this load's \
                         peak"
                    ),
                };
            }
            RssReset::Reset => {}
        };
        match process_memory::read_peak_rss_bytes() {
            Ok(Some(bytes)) => PeakMemoryReading {
                bytes: Some(bytes),
                scope: "process_rss_hwm",
                status: "measured".to_owned(),
            },
            Ok(None) => PeakMemoryReading {
                bytes: None,
                scope: "process_rss_hwm",
                status: "not collected: /proc/self/status did not report VmHWM".to_owned(),
            },
            Err(error) => PeakMemoryReading {
                bytes: None,
                scope: "process_rss_hwm",
                status: format!("not measured: VmHWM could not be read at load end ({error})"),
            },
        }
    }
}

/// The allocator outstanding-peak reading for one load, or why there is none.
fn allocator_peak_reading(
    allocations_requested: bool,
    counting_allocator: bool,
    allocation_total: Option<DatasetAllocationMark>,
    peak_bytes: Option<u64>,
) -> PeakMemoryReading {
    let (bytes, status) = if !allocations_requested {
        (
            None,
            "not collected: allocation accounting was not requested (set AIPERF_DATASET_ALLOCATIONS)"
                .to_owned(),
        )
    } else if !counting_allocator {
        (
            None,
            "not measured: binary has no counting allocator".to_owned(),
        )
    } else {
        match (allocation_total, peak_bytes) {
            (None, _) => (None, "not measured: probe did not run".to_owned()),
            (Some(total), _) if total.count == 0 => (
                None,
                "not measured: counting allocator observed no allocations".to_owned(),
            ),
            (Some(_), None) => (
                None,
                "not measured: the interval closed without a peak reading".to_owned(),
            ),
            (Some(_), Some(bytes)) => (Some(bytes), "measured".to_owned()),
        }
    };
    PeakMemoryReading {
        bytes,
        scope: "allocator_outstanding",
        status,
    }
}

/// 1-based sequence of load recordings in this process.
///
/// The artifact is one file per run, so a second load overwrites the first.
/// Carrying the index makes that visible instead of silent: a record whose
/// `load_index` is 2 proves more than one load ran in the process.
fn next_load_index() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The process that wrote this record.
///
/// A receipt cannot otherwise tie an artifact to the binary that produced it;
/// the command line and exit code are harness facts.
fn process_identity() -> serde_json::Value {
    let executable = std::env::current_exe().ok();
    let metadata = executable
        .as_ref()
        .and_then(|path| std::fs::metadata(path).ok());
    serde_json::json!({
        "pid": std::process::id(),
        "executable": executable.map(|path| path.to_string_lossy().into_owned()),
        "executable_bytes": metadata.as_ref().map(std::fs::Metadata::len),
        "argv": std::env::args().collect::<Vec<_>>(),
    })
}

/// The dataset-cache configuration a load ran against.
///
/// A load's duration is only comparable to another load's when the caches were
/// in the same state, and a product run draws from three independent ones:
/// the Hugging Face hub cache, the native dataset download cache, and a
/// format-specific resolved-row cache. This records which roots were
/// configured and whether each existed; it deliberately does not claim a
/// warm/cold verdict, because existence of a root says nothing about whether
/// the specific source was cached. Reports `warmth` as `not probed` so a
/// receipt cannot read the other fields as one. `remote_offline` is the
/// environment-requested remote-reference policy; it does not include a
/// host-provided `ResolveConstraints.offline` constraint.
fn cache_environment() -> serde_json::Value {
    fn read(var: &'static str) -> Option<String> {
        aiperf_core::env::read_raw_os(var).map(|value| value.to_string_lossy().into_owned())
    }
    fn exists(path: Option<&String>) -> Option<bool> {
        path.map(|path| std::path::Path::new(path).exists())
    }
    let hf_home = read("HF_HOME").or_else(|| read("HUGGINGFACE_HUB_CACHE"));
    let dataset_cache_dir = read("AIPERF_DATASET_CACHE_DIR");
    let remote_cache_dir = read("AIPERF_DATASET_REMOTE_CACHE_DIR");
    serde_json::json!({
        "warmth": "not probed; control cache state externally before comparing runs",
        "hf_home": { "value": hf_home, "exists": exists(hf_home.as_ref()) },
        "dataset_cache_dir": {
            "value": dataset_cache_dir,
            "exists": exists(dataset_cache_dir.as_ref()),
        },
        "remote_cache_dir": {
            "value": remote_cache_dir,
            "exists": exists(remote_cache_dir.as_ref()),
        },
        "remote_offline": super::remote::remote_offline_requested(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI64, Ordering};

    use super::{
        ArenaCounts, DATASET_ALLOCATIONS_ENV, DATASET_TIMING_ENV, DatasetAllocationMark,
        DatasetLoadSpan, DatasetLoadTimingRecorder, DatasetLoadTimings, LoadOutcome,
        NON_DATASET_PHASES, dataset_allocations_requested, dataset_load_record_requested,
        dataset_timing_requested,
    };
    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};

    /// A time source the test advances by hand, so span boundaries are exact.
    struct ScriptedClock {
        now: AtomicI64,
    }

    impl ScriptedClock {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                now: AtomicI64::new(0),
            })
        }

        fn advance(&self, delta_ns: i64) -> i64 {
            self.now.fetch_add(delta_ns, Ordering::SeqCst) + delta_ns
        }

        fn source(self: &Arc<Self>) -> impl Fn() -> i64 + Send + Sync + 'static {
            let clock = Arc::clone(self);
            move || clock.now.load(Ordering::SeqCst)
        }
    }

    /// A directory's inode length is not the bytes a load consumes, so it must
    /// never be reported as the source's size.
    #[test]
    fn a_directory_source_reports_no_byte_count_and_names_the_traversal_it_skipped() {
        let directory = tempfile::tempdir().expect("source directory");
        std::fs::write(directory.path().join("trace.jsonl"), b"{}\n").expect("trace file");
        let file = directory.path().join("trace.jsonl");

        let directory_identity = super::LoadContentIdentity::for_local_path(directory.path());
        assert_eq!(directory_identity.bytes, None);
        assert_eq!(directory_identity.digest, None);
        assert_eq!(
            directory_identity.digest_status,
            super::LoadContentIdentity::DIRECTORY_NOT_DIGESTED
        );
        assert!(directory_identity.modified_unix_ns.is_some());

        let file_identity = super::LoadContentIdentity::for_local_path(&file);
        assert_eq!(file_identity.bytes, Some(3));
        assert_eq!(
            file_identity.digest_status,
            super::LoadContentIdentity::FILE_NOT_DIGESTED
        );

        // A path that does not exist names no bytes and claims no digest; the
        // load itself will refuse shortly afterwards.
        let missing = super::LoadContentIdentity::for_local_path(&directory.path().join("gone"));
        assert_eq!(missing.bytes, None);
        assert_eq!(missing.digest, None);
        assert_eq!(
            missing.digest_status,
            super::LoadContentIdentity::FILE_NOT_DIGESTED
        );
    }

    #[test]
    fn accumulated_phases_report_their_total_and_not_their_offsets() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        // Three short regions separated by untimed work, which is the shape a
        // per-item loop produces. Only the summed region time is attributed.
        let mut total = 0_u64;
        for _ in 0..3 {
            let mark = recorder.mark();
            clock.advance(7);
            total += recorder.mark() - mark;
            clock.advance(100);
        }
        recorder.record_accumulated("rb_loop_compile_body", total);
        let timings = recorder.finish();
        assert_eq!(timings.phase_total_ns("rb_loop_compile_body"), 21);
        let span = timings
            .spans
            .iter()
            .find(|span| span.phase == "rb_loop_compile_body")
            .expect("accumulated phase is recorded");
        assert_eq!(span.duration_ns(), 21);
        // The offsets are a synthetic interval ending at the call, not a
        // contiguous wall-clock region.
        assert_eq!(span.end_ns, 321);
        assert_eq!(span.start_ns, 300);
        assert_eq!(timings.spans.len(), 1);
    }

    #[test]
    fn accumulated_phases_are_absent_when_timing_is_off() {
        let recorder = DatasetLoadTimingRecorder::new(0, Box::new(|| 0), false, false, false);
        recorder.record_accumulated("rb_loop_resolve", 1234);
        let timings = recorder.finish();
        assert!(timings.spans.is_empty());
        assert_eq!(timings.phase_total_ns("rb_loop_resolve"), 0);
    }

    #[test]
    fn spans_are_recorded_with_exact_scripted_boundaries() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        clock.advance(10);
        {
            let _outer = recorder.span("dataset_load");
            clock.advance(25);
            {
                let _inner = recorder.span("read_rows");
                clock.advance(5);
            }
            clock.advance(20);
        }
        let timings = recorder.finish();
        assert_eq!(
            timings.spans,
            vec![
                DatasetLoadSpan {
                    phase: "dataset_load",
                    start_ns: 10,
                    end_ns: 60,
                    arena: None,
                },
                DatasetLoadSpan {
                    phase: "read_rows",
                    start_ns: 35,
                    end_ns: 40,
                    arena: None,
                },
            ]
        );
        assert_eq!(timings.total_ns, 60);
        assert_eq!(timings.phase_total_ns("read_rows"), 5);
        assert_eq!(timings.phase_total_ns("dataset_load"), 50);
        assert_eq!(timings.phase_names(), vec!["dataset_load", "read_rows"]);
        assert!(timings.timing_collected);
    }

    /// A publication span carries the cheap size readings taken when it closed.
    #[test]
    fn publication_spans_carry_arena_counts() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        clock.advance(4);
        let start = recorder.mark();
        clock.advance(11);
        recorder.record_with_arena("freeze_delta", start, || ArenaCounts {
            entries: 400_000,
            program_nodes: 400_000,
        });
        let timings = recorder.finish();
        let span = timings
            .spans
            .iter()
            .find(|span| span.phase == "freeze_delta")
            .expect("freeze span recorded");
        assert_eq!(span.duration_ns(), 11);
        assert_eq!(
            span.arena,
            Some(ArenaCounts {
                entries: 400_000,
                program_nodes: 400_000,
            })
        );
        // Non-publication spans carry no counts, and the artifact omits the
        // field rather than presenting a zero as a measurement.
        let value = serialize(&timings);
        assert!(value["spans"][0]["arena"].is_object());
    }

    /// Sub-spans are children of their enclosing phase: their total can never
    /// exceed the parent's duration, or the attribution is double-counted.
    #[test]
    fn nested_children_never_exceed_their_parent() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        clock.advance(1);
        {
            let _parent = recorder.span("resident_bind");
            clock.advance(10);
            {
                let _child = recorder.span("compile_bound_programs");
                clock.advance(4);
            }
            clock.advance(2);
            {
                let _child = recorder.span("compile_warmup_programs");
                clock.advance(3);
            }
            clock.advance(5);
        }
        let timings = recorder.finish();
        let parent = timings.phase_total_ns("resident_bind");
        let children: u64 = timings
            .spans
            .iter()
            .filter(|span| span.phase != "resident_bind")
            .map(DatasetLoadSpan::duration_ns)
            .sum();
        assert!(
            children <= parent,
            "children {children}ns exceeded parent {parent}ns"
        );
    }

    /// Allocation mode owns the measured region: no wall-clock span may appear,
    /// including the new publication spans.
    #[test]
    fn allocation_mode_records_no_wall_clock_spans() {
        let _lock = env_lock();
        let _alloc = EnvVarRestore::set(DATASET_ALLOCATIONS_ENV, "1");
        let _timing = EnvVarRestore::unset(DATASET_TIMING_ENV);
        let recorder = DatasetLoadTimingRecorder::real();
        let start = recorder.mark();
        recorder.record_with_arena("freeze_delta", start, ArenaCounts::default);
        {
            let _span = recorder.span("compile_bound_programs");
        }
        let timings = recorder.finish();
        assert!(
            timings.spans.is_empty(),
            "allocation mode must suppress wall-clock spans"
        );
        assert!(!timings.timing_collected);
    }

    /// A preparation-only record does not claim a measured load.
    ///
    /// `tokenizer_load` alone is preparation evidence. The flag follows the
    /// record's observed dataset phases, and the status states the reason.
    #[test]
    fn preparation_only_record_reports_no_collected_load() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        {
            let _tokenizer = recorder.span("tokenizer_load");
            clock.advance(11);
        }
        let timings = recorder.finish();
        assert!(
            !timings.timing_collected,
            "a record with no dataset phase must not report collected timing"
        );
        assert_eq!(timings.total_ns, 0, "there is no load duration to report");
        assert_eq!(timings.dataset_phase_names(), Vec::<&'static str>::new());
        let bytes = timings
            .to_artifact_json()
            .expect("serialize dataset load timings");
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("valid JSON");
        assert_eq!(value["timing_collected"], false);
        assert_eq!(
            value["timing_status"], "not collected: the load recorded no dataset phase",
            "the record must say why it is not a load measurement"
        );
        // The preparation span is still carried, so a receipt can see what did
        // run and that it was outside the load.
        assert_eq!(value["phase_totals_ns"]["tokenizer_load"], 11);
    }

    /// A failed load publishes its partial timeline labelled as a failure.
    ///
    /// `timing_collected` remains true for real load spans, while `load_outcome`
    /// and `timing_status` distinguish them from a completed measurement.
    #[test]
    fn failed_record_is_labelled_as_a_failure() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        {
            let _read = recorder.span("read_rows");
            clock.advance(13);
        }
        let timings = recorder.finish_failed("WEKA source contains no traces");
        assert_eq!(timings.load_outcome, LoadOutcome::Failed);
        assert_eq!(
            timings.failure.as_deref(),
            Some("WEKA source contains no traces")
        );
        assert!(
            timings.timing_collected,
            "the partial timeline is still a real measurement"
        );
        assert_eq!(timings.total_ns, 13, "time spent before the failure");
        let bytes = timings
            .to_artifact_json()
            .expect("serialize dataset load timings");
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("valid JSON");
        assert_eq!(value["load_outcome"], "failed");
        assert_eq!(value["failure"], "WEKA source contains no traces");
        assert_eq!(
            value["timing_status"], "failed: the load did not complete",
            "a failed load must never be reported as collected timing"
        );
        // The spans that did run are still carried, so a reader can see where
        // the load stopped.
        assert_eq!(value["phase_totals_ns"]["read_rows"], 13);
    }

    /// A failed load with no captured message still reports the outcome.
    ///
    /// An unwind cannot hand the guard an error string, so the outcome field is
    /// the authoritative signal and must not depend on `failure` being present.
    #[test]
    fn failed_outcome_without_a_message_still_reports_the_failure() {
        let timings = DatasetLoadTimings {
            load_outcome: LoadOutcome::Failed,
            ..DatasetLoadTimings::default()
        };
        assert!(timings.failure.is_none());
        let bytes = timings
            .to_artifact_json()
            .expect("serialize dataset load timings");
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("valid JSON");
        assert_eq!(value["load_outcome"], "failed");
        assert!(value["failure"].is_null());
        assert_eq!(value["timing_status"], "failed: the load did not complete");
    }

    /// A completed load reports its outcome explicitly, so a reader never has
    /// to infer success from the absence of a failure field.
    #[test]
    fn completed_record_reports_its_outcome() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        {
            let _read = recorder.span("read_rows");
            clock.advance(5);
        }
        let timings = recorder.finish();
        assert_eq!(timings.load_outcome, LoadOutcome::Completed);
        assert!(timings.failure.is_none());
        let bytes = timings
            .to_artifact_json()
            .expect("serialize dataset load timings");
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("valid JSON");
        assert_eq!(value["load_outcome"], "completed");
        assert!(value["failure"].is_null());
        assert_eq!(value["timing_status"], "collected");
    }

    #[test]
    fn runtime_framing_phases_do_not_attest_a_dataset_load() {
        for phase in NON_DATASET_PHASES {
            let clock = ScriptedClock::new();
            let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
            {
                let _span = recorder.span(phase);
                clock.advance(11);
            }
            let timings = recorder.finish();
            assert!(!timings.timing_collected, "framing phase {phase}");
            assert_eq!(timings.total_ns, 0);
            assert!(timings.dataset_phase_names().is_empty());
            assert_eq!(timings.phase_total_ns(phase), 11);
        }
    }

    /// Every framing phase together is still not a load.
    ///
    /// The per-phase test above cannot catch a phase that is missing from
    /// [`NON_DATASET_PHASES`] altogether: an unclassified name is never
    /// iterated. This one pins the *whole* preparation envelope a graph load
    /// records before it reaches its adapter. Because the list here is
    /// hand-written, the authoritative omission guard is
    /// `every_lower_graph_span_is_classified` in the engine runtime, which
    /// scans `lower_graph`'s own source for its span literals.
    #[test]
    fn the_whole_graph_preparation_envelope_does_not_attest_a_dataset_load() {
        // Mirrors the spans `lower_graph` records before it calls the adapter
        // (in the engine runtime's `lower_graph`). A new span added
        // there must be added here and to `NON_DATASET_PHASES`.
        const GRAPH_PREPARATION_PHASES: &[&str] = &[
            "preparation_start",
            "endpoint_prepare",
            "tokenizer_prepare",
            "dataset_prepare",
            "dataset_decode",
            "configuration_announce",
            "tokenizer_load",
            "preparation_runtime",
        ];
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        for phase in GRAPH_PREPARATION_PHASES {
            assert!(
                NON_DATASET_PHASES.contains(phase),
                "{phase} is recorded before the graph adapter is reached and must be a \
                 non-dataset phase"
            );
            let _span = recorder.span(phase);
            clock.advance(3);
        }
        let timings = recorder.finish();
        assert!(!timings.timing_collected);
        assert_eq!(timings.total_ns, 0);
        assert!(timings.dataset_phase_names().is_empty());
        assert_eq!(timings.phase_names().len(), 8);
    }

    /// The phases that wrap the adapter's own work are load evidence.
    #[test]
    fn graph_load_phases_are_not_framing() {
        for phase in ["graph_load", "graph_input_load", "graph_bundle_validate"] {
            assert!(
                !NON_DATASET_PHASES.contains(&phase),
                "{phase} wraps the adapter load and must attest a measured load"
            );
        }
    }

    /// `graph_load` is the load: recording only it must attest one.
    #[test]
    fn graph_load_is_a_dataset_phase() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        {
            let _span = recorder.span("graph_load");
            clock.advance(13);
        }
        let timings = recorder.finish();
        assert!(timings.timing_collected);
        assert_eq!(timings.total_ns, 13);
        assert_eq!(timings.dataset_phase_names(), vec!["graph_load"]);
    }

    #[test]
    fn repeated_phases_sum_and_partition_by_name() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        for _ in 0..3 {
            let _window = recorder.span("read_rows");
            clock.advance(7);
        }
        let timings = recorder.finish();
        assert_eq!(timings.spans.len(), 3);
        assert_eq!(timings.phase_total_ns("read_rows"), 21);
        assert_eq!(timings.phase_names(), vec!["read_rows"]);
    }

    #[test]
    fn finished_record_serializes_every_phase_total_and_the_honest_build_flag() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        {
            let _select = recorder.span("select_format");
            clock.advance(3);
        }
        {
            let _read = recorder.span("read_rows");
            clock.advance(9);
        }
        let bytes = recorder
            .finish()
            .to_artifact_json()
            .expect("serialize dataset load timings");
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("valid JSON");
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["instrument"]["revision"], 12);
        assert_eq!(value["unit"], "nanoseconds");
        assert_eq!(value["timing_collected"], true);
        assert_eq!(value["phase_totals_ns"]["select_format"], 3);
        assert_eq!(value["phase_totals_ns"]["read_rows"], 9);
        assert_eq!(value["spans"].as_array().map(Vec::len), Some(2));
        // A build without the counting allocator must never report a measured
        // allocation total, whether or not collection was requested.
        assert_eq!(
            value["allocations"]["counting_allocator"],
            super::allocation_probe::COUNTING_ALLOCATOR_INSTALLED
        );
        if !super::allocation_probe::COUNTING_ALLOCATOR_INSTALLED {
            assert!(value["allocations"]["total"].is_null());
            assert!(
                matches!(
                    value["allocations"]["status"].as_str(),
                    Some("not requested") | Some("not measured: binary has no counting allocator")
                ),
                "unexpected status: {}",
                value["allocations"]["status"]
            );
        }
        assert!(bytes.ends_with(b"\n"));
    }

    #[test]
    fn source_provenance_states_seed_and_that_no_digest_was_computed() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        recorder.note_source(super::LoadSource {
            kind: "file",
            path: Some("/fixtures/rows.jsonl".to_owned()),
            is_remote_ref: false,
            resolved_path: None,
            name: None,
            seed: Some(17),
            content: super::LoadContentIdentity::for_inline_records(42),
        });
        let bytes = recorder
            .finish()
            .to_artifact_json()
            .expect("serialize dataset load timings");
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("valid JSON");
        assert_eq!(value["source"]["kind"], "file");
        assert_eq!(value["source"]["path"], "/fixtures/rows.jsonl");
        assert_eq!(value["source"]["seed"], 17);
        assert_eq!(value["source"]["content"]["bytes"], 42);
        // The artifact must never present an unfilled digest as a measurement.
        assert!(value["source"]["content"]["digest"].is_null());
        assert_eq!(
            value["source"]["content"]["digest_status"],
            super::LoadContentIdentity::RECORDS_NOT_DIGESTED
        );
    }

    #[test]
    fn source_paths_redact_credentials_under_both_record_switches() {
        let _lock = env_lock();
        let _timing_unset = EnvVarRestore::unset(DATASET_TIMING_ENV);
        let _alloc_unset = EnvVarRestore::unset(DATASET_ALLOCATIONS_ENV);
        for (timing_enabled, allocations_enabled) in [(true, false), (false, true)] {
            let _timing = timing_enabled.then(|| EnvVarRestore::set(DATASET_TIMING_ENV, "1"));
            let _allocations =
                allocations_enabled.then(|| EnvVarRestore::set(DATASET_ALLOCATIONS_ENV, "1"));
            let recorder = DatasetLoadTimingRecorder::real();
            recorder.note_source(super::LoadSource {
                kind: "file",
                path: Some(
                    "https://source-user:source-password@bucket.test/rows.jsonl?X-Amz-Signature=source-signature&keep=one"
                        .to_owned(),
                ),
                is_remote_ref: true,
                resolved_path: Some(
                    "https://resolved-user:resolved-password@cache.test/rows.jsonl?token=resolved-token"
                        .to_owned(),
                ),
                name: None,
                seed: Some(17),
                content: super::LoadContentIdentity::for_inline_records(42),
            });
            let bytes = recorder
                .finish()
                .to_artifact_json()
                .expect("serialize dataset load timings");
            let text = String::from_utf8(bytes).expect("artifact is UTF-8");
            for canary in [
                "source-user",
                "source-password",
                "source-signature",
                "resolved-user",
                "resolved-password",
                "resolved-token",
            ] {
                assert!(
                    !text.contains(canary),
                    "artifact leaked {canary:?} with timing={timing_enabled} allocations={allocations_enabled}: {text}"
                );
            }
            let value: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
            assert_eq!(
                value["source"]["path"],
                "https://<redacted>@bucket.test/rows.jsonl?X-Amz-Signature=<redacted>&keep=one"
            );
            assert_eq!(
                value["source"]["resolved_path"],
                "https://<redacted>@cache.test/rows.jsonl?token=<redacted>"
            );
            assert_eq!(value["source"]["is_remote_ref"], true);
            assert_eq!(value["source"]["seed"], 17);
            assert_eq!(value["source"]["content"]["bytes"], 42);
        }
    }

    #[test]
    fn source_paths_keep_credential_free_local_and_hf_references_byte_identical() {
        for path in [
            "/fixtures/rows.jsonl",
            "C:/corpus/user@corp.jsonl",
            "data:v2/user@corp.jsonl",
            "nested/https://user@corp.jsonl",
            "hf://datasets/nvidia/agent-traces@v1/traces/run.jsonl",
        ] {
            let clock = ScriptedClock::new();
            let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
            recorder.note_source(super::LoadSource {
                kind: "file",
                path: Some(path.to_owned()),
                is_remote_ref: path.starts_with("hf://"),
                resolved_path: None,
                name: None,
                seed: Some(17),
                content: super::LoadContentIdentity::for_inline_records(42),
            });
            let value = serialize(&recorder.finish());
            assert_eq!(value["source"]["path"], path);
        }
    }

    #[test]
    fn readiness_overlap_is_recorded() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        assert!(!recorder.finish().readiness_probe_overlapped);
        recorder.note_readiness_probe_overlapped();
        assert!(recorder.finish().readiness_probe_overlapped);
    }

    /// A closed interval that counted nothing over recorded phases is not a
    /// measurement, however plausible the zero looks.
    #[test]
    fn a_zero_allocation_count_over_recorded_phases_is_never_measured() {
        let mut timings = DatasetLoadTimings {
            allocations_requested: true,
            counting_allocator: true,
            allocation_marks: vec![DatasetAllocationMark {
                phase: "read_rows",
                count: 0,
                bytes: 0,
            }],
            allocation_total: Some(DatasetAllocationMark {
                phase: "total",
                count: 0,
                bytes: 0,
            }),
            ..DatasetLoadTimings::default()
        };

        let value = serialize(&timings);
        let status = value["allocations"]["status"]
            .as_str()
            .expect("status is a string");
        assert_ne!(
            status, "measured",
            "a zero allocation count over a load that recorded phases must not be labelled measured:\n{value}"
        );
        // The interval did close, so the total is still present: the reader can
        // see the zero and the label that says it is not a measurement.
        assert!(value["allocations"]["total"].is_object(), "{value}");

        // The same record with a counted interval is a measurement.
        timings.allocation_total = Some(DatasetAllocationMark {
            phase: "total",
            count: 12,
            bytes: 4096,
        });
        let value = serialize(&timings);
        assert_eq!(value["allocations"]["status"], "measured", "{value}");
    }

    /// The `requested` flag must describe the mode collection ran under, not
    /// whatever the environment says when the record is finalized.
    #[test]
    fn allocations_requested_is_the_construction_time_mode() {
        let _lock = env_lock();
        let allocations = EnvVarRestore::set(DATASET_ALLOCATIONS_ENV, "1");
        let recorder = DatasetLoadTimingRecorder::real();
        // Drop the switch before the record is finalized. A re-read at
        // `finish` would now report `false` and disagree with the probe the
        // recorder already opened.
        drop(allocations);
        assert!(
            recorder.finish().allocations_requested,
            "requested must be the mode this recorder was built with"
        );
    }

    /// Call counts are additive, and a record that counted nothing omits the
    /// field entirely so an older reader sees no new key.
    #[test]
    fn counters_are_additive_and_omitted_when_empty() {
        let clock = ScriptedClock::new();
        let recorder = DatasetLoadTimingRecorder::with_now(clock.source());
        recorder.record_counters(&[("rb_calls", 3), ("rb_other", 1)]);
        recorder.record_counters(&[("rb_calls", 4)]);
        let timings = recorder.finish();
        assert_eq!(timings.counters.get("rb_calls"), Some(&7));
        assert_eq!(timings.counters.get("rb_other"), Some(&1));
        assert_eq!(serialize(&timings)["counters"]["rb_calls"], 7);

        let empty = DatasetLoadTimingRecorder::with_now(clock.source()).finish();
        assert!(empty.counters.is_empty());
        assert!(
            serialize(&empty).get("counters").is_none(),
            "an empty counter map must not appear in the artifact"
        );
    }

    #[test]
    fn cache_environment_reports_effective_remote_offline_values() {
        let cleared = [
            ("AIPERF_DATASET_REMOTE_OFFLINE", None),
            ("HF_HUB_OFFLINE", None),
        ];
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::cache_environment_reports_effective_remote_offline_values"
            ),
            &cleared,
        ) {
            return;
        }
        for (variable, value, expected) in [
            ("AIPERF_DATASET_REMOTE_OFFLINE", "0", false),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "unrelated", false),
            ("AIPERF_DATASET_REMOTE_OFFLINE", " true ", true),
            ("HF_HUB_OFFLINE", "false", false),
            ("HF_HUB_OFFLINE", "0", false),
            ("HF_HUB_OFFLINE", "yes", true),
        ] {
            let _offline = EnvVarRestore::set(variable, value);
            assert_eq!(
                super::cache_environment()["remote_offline"],
                serde_json::json!(expected),
                "{variable}={value:?}"
            );
        }
    }

    fn serialize(timings: &DatasetLoadTimings) -> serde_json::Value {
        let bytes = timings
            .to_artifact_json()
            .expect("serialize dataset load timings");
        serde_json::from_slice(&bytes).expect("valid JSON")
    }

    #[test]
    fn env_var_presence_gates_agree() {
        let _lock = env_lock();
        let _timing_unset = EnvVarRestore::unset(DATASET_TIMING_ENV);
        let _alloc_unset = EnvVarRestore::unset(DATASET_ALLOCATIONS_ENV);
        assert!(!dataset_timing_requested());
        assert!(!dataset_allocations_requested());
        assert!(!dataset_load_record_requested());
        let _timing_set = EnvVarRestore::set(DATASET_TIMING_ENV, "1");
        assert!(dataset_timing_requested());
        assert!(dataset_load_record_requested());
        let _alloc_set = EnvVarRestore::set(DATASET_ALLOCATIONS_ENV, "1");
        assert!(dataset_allocations_requested());
    }
}
