// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The bounded projection/reducer: folds observation envelopes into one
//! consistent, pageable projection of a run.
//!
//! # Revision and identity model
//!
//! The projection revision is a dense counter of *projection events*:
//! applied envelopes and recorded gap notices each advance it, so a gap
//! notice recorded while a client is fully current still reaches that
//! client as a gap-only delta batch. A snapshot pins the revision as
//! `snapshot_revision` and maps it to the transport sequence at the
//! boundary via `stream_boundary`, so subscription dedupe compares
//! transport sequences against `stream_boundary` and projection positions
//! against `snapshot_revision` — never one against the other.
//!
//! Envelopes are idempotent upserts per fact dimension, each with its own
//! revision guard so committed journal sequences and provisional per-entity
//! counters never cross-compare:
//!
//! - started / terminal / sealed (committed): latest-wins guarded by the
//!   full [`JournalPosition`] `(generation, seq)`, so a regrade generation's
//!   terminal supersedes an earlier generation's even at the same dense
//!   sequence. A later terminal replaces a running trial under one
//!   identity; a later start re-opens it (a verify-only rerun reuses the
//!   trial key).
//! - retry (committed): each infrastructure-retry record is a DISTINCT
//!   additional execution under the original trial, never a newer value of
//!   one fact, so the dimension dedupes exactly per journal position instead
//!   of latest-wins — a distinct earlier record restored by a journal repair
//!   replay still counts, and only an identical replay is a duplicate.
//! - stage / budget (provisional): guarded by the per-entity
//!   [`EntityRevision`]; newer replaces older, equal is a duplicate, older
//!   is stale.
//! - settled calls (provisional): an append-set deduped exactly by entity
//!   revision, so duplicates never double-count and out-of-order distinct
//!   calls still count.
//!
//! The requested membership is fixed by `MembershipSeeded` and never
//! inferred from arriving rows: a trial-scoped observation before the seed,
//! for a non-member repetition, with a conflicting re-seed, with a foreign run id
//! or epoch, with an authority outside its payload's fact class, or a
//! committed observation without a journal position fails closed with
//! [`ObserveError::IdentityMismatch`].
//!
//! Aggregates are recomputed at snapshot time from per-repetition rollups
//! over the canonical populations: durable summary counts use the latest
//! accepted terminal per repetition (matching the suite scheduler's
//! `final_outcomes`), while token usage totals every observed settled call —
//! including superseded retries and in-flight trials — with usage-absent
//! calls counted as unknown, never zero-filled.
//!
//! # Bounded retention and cursors
//!
//! Applied envelopes are retained in a bounded window; eviction surfaces a
//! coalesced [`GapNotice::WindowEvicted`], never silent completeness.
//! `deltas_since` replays the retained suffix above a cursor plus the gap
//! notices attributed above it, or refuses with a typed [`ResyncReason`]
//! exactly when an evicted envelope revision — or a retired gap-delivery
//! attribution — sits above the cursor. The per-event gap delivery log is
//! bounded, and snapshots present gaps from durable state (the running
//! dropped total, the latest eviction high-water, the latest restart epoch,
//! the retained coverage warnings), so pruning and capacity retirement never
//! hide a warning; delta consumers receive each recorded notice exactly
//! once, and a consumer behind the retirement frontier resyncs to that
//! durable presentation instead of advancing past a notice it never saw.
//! Span entities' per-dimension revision guards are bounded the same way:
//! guards past [`bounds::MAX_RETAINED_SPAN_GUARDS`] retire —
//! terminal-and-evicted entities first, then the oldest by latest applied
//! revision — into tombstones bounded at
//! [`bounds::MAX_RETIRED_SPAN_GUARDS`] that keep a replayed fact reading
//! duplicate or stale instead of re-applying as fresh; tombstone overflow
//! drops oldest-first under an explicit coverage marker the snapshot
//! presents and the delta delivery log carries (coalesced to the running
//! dropped total, like the eviction high-water), so a continuously
//! connected consumer sees the horizon move when it happens.
//! Cursor tokens bind run, epoch, revision, and query
//! fingerprint, plus a page position for repetition pagination; the wire
//! form is
//! URL-safe base64 (no padding) of the token's JSON, bounded at decode.
//! A pagination token's revision is the boundary it was minted at: a page
//! serves rows as of that boundary or refuses with
//! [`ResyncReason::QueryChanged`] once any trial-row content has moved past
//! it, and a page chain carries the original boundary forward — it never
//! silently rebases. A token from beyond the projection fails closed.
//!
//! # Timing
//!
//! Reducer-internal time comes from the injected [`ProjectorClock`]; the
//! reducer never reads a wall or monotonic clock. Envelope `observed_at_ns`
//! of `0` is the producer edge's unstamped sentinel and never surfaces as a
//! timestamp.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use crate::model::report::classification::TrialClassification;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::stage::TrialStage;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};

use crate::model::observe::authority::Authority;
use crate::model::observe::bounds;
use crate::model::observe::capability::{
    Capability, CapabilityMap, CapabilityStatus, Coverage, ReasonCode, TypedReason,
};
use crate::model::observe::envelope::ObservationEnvelope;
use crate::model::observe::error::{ObserveError, ResyncReason};
use crate::model::observe::identity::{
    EntityId, EntityRevision, JournalPosition, ObservationEpoch, RunIdentity, StreamSequence,
    validate_entity_id, validate_run_id,
};
use crate::model::observe::payload::{ObservationPayload, SettledUsage};
use crate::model::observe::schema::OBSERVE_SCHEMA;
use crate::model::observe::snapshot::{
    AdmissionStatus, CancellationStatus, ExecutionStatus, Freshness, GapNotice, LiveTrialSummary,
    ObserveSnapshot, ReleaseStatus, RepetitionState, RepetitionSummary, ReportStatus,
    RunAggregates, ScoreAuthority, SealStatus, UnprojectedLifecycleRecord, WindowBounds,
};

/// Default retained event-window capacity, in applied envelopes.
pub const DEFAULT_WINDOW_CAPACITY: usize = 4096;
/// Default repetition page size for snapshots and pagination.
pub const DEFAULT_REPETITION_PAGE: usize = 500;
/// Maximum repetition page size; keeps one page well under the 1 MiB body
/// bound.
pub const MAX_REPETITION_PAGE: usize = 1000;
/// Opaque cursor tokens longer than this fail decode closed.
const MAX_CURSOR_TOKEN_CHARS: usize = 1024;

/// The projection's time source. Snapshot generation stamps and any
/// reducer-internal time read go through it; the reducer never reads a wall
/// or monotonic clock directly.
pub trait ProjectorClock: Send + Sync {
    /// The current observer time in nanoseconds.
    fn now_ns(&self) -> i64;
}

/// The reducer's opaque cursor token: the shared cursor binding (run, epoch,
/// revision, query fingerprint) plus an optional page position.
///
/// Wire encoding: URL-safe base64 without padding of the token's JSON form.
/// The encoding is documented so serving layers can decode for diagnostics;
/// clients treat the string as opaque.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CursorToken {
    /// The run the token was minted for.
    pub run_id: String,
    /// The observation epoch the token was minted in.
    pub observation_epoch: ObservationEpoch,
    /// The projection revision the token resumes from (subscription deltas),
    /// or the snapshot boundary a page is pinned to (pagination).
    pub revision: u64,
    /// The filter/sort fingerprint the token was minted with, when the query
    /// is parameterized. A changed query invalidates the token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_fingerprint: Option<String>,
    /// The next page's offset in the boundary's stable repetition ordering;
    /// absent on subscription tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<u64>,
}

impl CursorToken {
    /// Encodes the token as documented on the type.
    #[must_use]
    pub fn encode(&self) -> String {
        match serde_json::to_vec(self) {
            Ok(json) => URL_SAFE_NO_PAD.encode(json),
            // The token is a plain string/integer struct, so serialization
            // cannot fail; if it ever did, the empty string is the only safe
            // token because it always fails decode.
            Err(_) => String::new(),
        }
    }

    /// Bounded, fail-closed decode of one opaque token.
    ///
    /// # Errors
    ///
    /// [`ObserveError::CursorInvalid`] when the token exceeds the size bound,
    /// is not base64url, is not a well-formed cursor, or carries a run id
    /// outside the identity bounds.
    pub fn decode(token: &str) -> Result<Self, ObserveError> {
        if token.chars().count() > MAX_CURSOR_TOKEN_CHARS {
            return Err(ObserveError::CursorInvalid {
                reason: format!("cursor token exceeds the {MAX_CURSOR_TOKEN_CHARS}-char bound"),
            });
        }
        let bytes = URL_SAFE_NO_PAD
            .decode(token)
            .map_err(|_| ObserveError::CursorInvalid {
                reason: "cursor token is not valid base64url".to_owned(),
            })?;
        let decoded: Self =
            serde_json::from_slice(&bytes).map_err(|_| ObserveError::CursorInvalid {
                reason: "cursor token is not a well-formed cursor".to_owned(),
            })?;
        validate_run_id(&decoded.run_id).map_err(|_| ObserveError::CursorInvalid {
            reason: "cursor token run id fails the identity bounds".to_owned(),
        })?;
        Ok(decoded)
    }
}

/// What one [`Projector::apply`] did with an envelope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplyOutcome {
    /// The envelope changed the projection or appended a new fact; the
    /// projection revision advanced and the envelope entered the retained
    /// window.
    Applied,
    /// The envelope restated a fact the projection already holds at the same
    /// revision (an idempotent replay); nothing changed.
    Duplicate,
    /// The envelope's revision is older than the applied revision of its
    /// fact dimension; nothing changed.
    Stale,
}

/// One batch of deltas above a cursor. A batch may carry notices without
/// envelopes: a gap notice recorded while the client was current is its own
/// projection event and advances the boundary it brings the client to.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaBatch {
    /// The projection revision the batch brings the client to.
    pub revision: u64,
    /// The transport sequence at the batch boundary, matching the snapshot's
    /// `stream_boundary` semantics.
    pub stream_boundary: Option<StreamSequence>,
    /// The retained envelopes above the cursor's revision, in revision
    /// order.
    pub envelopes: Vec<ObservationEnvelope>,
    /// Gap notices attributed above the cursor's revision.
    pub gaps: Vec<GapNotice>,
}

/// One page of repetition rows.
#[derive(Clone, Debug, PartialEq)]
pub struct RepetitionPage {
    /// The page's rows in the stable repetition ordering.
    pub repetitions: Vec<RepetitionSummary>,
    /// The next page's opaque token, when more rows remain.
    pub next_cursor: Option<String>,
}

/// The latest committed terminal accepted for a trial.
#[derive(Clone, Copy, Debug)]
struct TerminalFact {
    position: DurablePosition,
    classification: TrialClassification,
}

/// A durable lifecycle fact's ordering position in its own presentation:
/// the journal position under `CommittedLifecycle` (journal origin,
/// journal-repairable), or the presentation's own dense entity-revision
/// sequence under `ClosureLifecycle` — the journal-less direct-terminal
/// route's admission/terminal/close order. The two never mix within one
/// run's projection — the projector's lifecycle mode ([`LifecycleMode`])
/// rejects the other authority at apply, so no cross-domain comparison ever
/// orders them — and a closure position never advances the journal
/// high-water (the envelope carries no journal position at all).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DurablePosition {
    /// A durable journal position.
    Journal(JournalPosition),
    /// The closure-backed presentation's dense sequence position.
    Closure(EntityRevision),
}

/// The projector's one durable-lifecycle mode, derived at construction from
/// the advertised capability map: a route advertising the closure-lifecycle
/// capability as available is closure-backed; every other route is
/// journal-backed. Durable lifecycle facts of the other authority are
/// refused before any mutation — the authorities are never pooled, and a
/// closure position is never ordered against a journal one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LifecycleMode {
    /// Journal-backed lifecycle (`committed_lifecycle` facts).
    Journal,
    /// Closure-backed lifecycle (`closure_lifecycle` facts) on the
    /// journal-less direct-terminal route.
    Closure,
}

/// One trial's projected state: per-fact-dimension revision guards plus
/// the settled-call rollup.
#[derive(Clone, Debug, Default)]
struct TrialProjection {
    /// The latest durable start: ordering position and receipt time (the
    /// unstamped zero sentinel is stored but never surfaced as a timestamp).
    started: Option<(DurablePosition, i64)>,
    /// The latest accepted terminal; a later terminal (verify-only rerun,
    /// regrade generation) replaces it.
    terminal: Option<TerminalFact>,
    /// The accepted infrastructure-retry records' journal positions: exact
    /// per-record idempotency. Each retry record is a distinct additional
    /// execution under the original repetition (a verify-only retry reuses
    /// the trial key), never a newer value of one latest-wins fact, so a
    /// distinct earlier record restored by a journal repair replay still
    /// counts and only an identical replay dedupes.
    retry: BTreeSet<JournalPosition>,
    /// The later sibling admission that superseded this in-flight execution
    /// without a terminal or retry receipt (the scheduler admits one
    /// execution per repetition at a time, so an interrupted trial replaced
    /// on resume is labelled superseded, never silently dropped nor left
    /// in-flight beside its successor). Recomputed in journal order on every
    /// start, terminal, and retry under the repetition.
    superseded: Option<DurablePosition>,
    /// The latest durable agent-stage seal: the journal position (the
    /// sealed dimension's idempotency guard) and the seal envelope's
    /// receipt time (the unstamped zero sentinel is stored but never
    /// surfaced). The receipt time projects onto the trial's live row so
    /// a client that reconnects while verification is still pending — and
    /// never saw the seal envelope — can bound the trial's native spans
    /// truthfully.
    sealed: Option<(JournalPosition, i64)>,
    /// The latest provisional stage and its revision guard.
    stage: Option<(EntityRevision, TrialStage)>,
    /// The latest provisional budget fact's revision guard; the budget
    /// values stay in the retained window (no aggregate surfaces
    /// them).
    budget: Option<EntityRevision>,
    /// Revisions of applied settled-call observations: the settled-set
    /// dimension, exact dedup under duplicates and out-of-order delivery.
    settled_revisions: BTreeSet<u64>,
    /// Settled model calls observed, including issued failures and pre-issue
    /// refusals.
    settled_calls: u64,
    /// Issued calls with provider-reported usage.
    calls_known: u64,
    /// Issued calls without provider-reported usage; never zero-filled into
    /// the token totals.
    calls_unknown: u64,
    /// Known provider-reported prompt tokens (including cached).
    prompt_tokens: u64,
    /// Known provider-reported cached prompt tokens.
    cached_prompt_tokens: u64,
    /// Known provider-reported completion tokens.
    completion_tokens: u64,
    /// Last observed activity (receipt time), when stamped.
    last_activity_at_ns: Option<i64>,
}

impl TrialProjection {
    /// Whether the trial's latest execution is in flight: a durable start
    /// with neither a terminal nor an infrastructure-retry record after it,
    /// and not superseded by a later sibling admission. A retry-superseded
    /// execution is over even though it carries no terminal classification —
    /// its retry record ends it, and a later verify-only re-start of the
    /// same trial key compares against that retry's position.
    fn is_active(&self) -> bool {
        let Some((started, _)) = &self.started else {
            return false;
        };
        if self
            .terminal
            .as_ref()
            .is_some_and(|terminal| terminal.position >= *started)
        {
            return false;
        }
        if let DurablePosition::Journal(started) = started
            && self.retry.range(*started..).next().is_some()
        {
            return false;
        }
        self.superseded.is_none()
    }
}

/// One repetition's projected state.
#[derive(Clone, Debug, Default)]
struct RepetitionProjection {
    /// Trial projections by trial index.
    trials: BTreeMap<u32, TrialProjection>,
    /// Accepted infrastructure-retry records under this repetition:
    /// reliability and resource count, never score-denominator inflation.
    /// Counted per record — not derived from trial rows — so verify-only
    /// retries (which reuse the trial key) count as fully as full reruns.
    retry_records: u64,
    /// Last observed activity on any of the repetition's trials, when stamped.
    last_activity_at_ns: Option<i64>,
}

/// The seeded requested membership: the fixed per-profile denominator, never
/// inferred from rows that arrive later.
#[derive(Clone, Debug)]
struct Membership {
    /// The resolved task × profile × repetition membership.
    repetitions: BTreeSet<RepetitionKey>,
    /// The suite's admission concurrency.
    concurrency: u32,
}

/// One span entity's retained revision guards: the per-fact-dimension
/// entity revisions (started/first_token/settled per entity kind), whether
/// the entity's terminal dimension applied, and the projection revision of
/// the entity's latest applied fact — the eviction-ordered retirement key.
/// Terminal dimensions are exactly-once: a replayed or reordered settle
/// never reopens a settled span.
#[derive(Clone, Debug, Default)]
struct SpanGuard {
    /// The per-dimension entity-revision guards.
    dimensions: BTreeMap<&'static str, EntityRevision>,
    /// Whether the entity's terminal dimension (the session stop or the
    /// call/tool settle) applied; terminal entities retire first once their
    /// envelopes leave the retained window.
    is_terminal: bool,
    /// The projection revision of the entity's latest applied fact.
    last_applied_revision: u64,
}

/// One retained window entry: the envelope and the projection revision at
/// which it applied. Retained revisions are dense.
#[derive(Clone, Debug)]
struct WindowEntry {
    revision: u64,
    envelope: ObservationEnvelope,
}

/// How much of the bounded metadata a degraded snapshot presents.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MetadataTier {
    /// The full bounded presentation.
    Full,
    /// The terminal degradation: explicit markers only, so the body can
    /// never exceed the documented bound.
    MarkersOnly,
}

/// The bounded projection of one run under one observation epoch.
///
/// A producer restart increments the epoch and a serving layer constructs a
/// fresh projector after journal replay; one projector never merges epochs.
/// The projector is single-writer: the serving layer serializes `apply`
/// against `snapshot`/`deltas_since`, which is what makes a snapshot a
/// consistent revision boundary.
pub struct Projector {
    run: RunIdentity,
    epoch: ObservationEpoch,
    capabilities: CapabilityMap,
    clock: Arc<dyn ProjectorClock>,
    window_capacity: usize,
    /// The one durable-lifecycle mode, bound at construction from the
    /// advertised capability map (see [`LifecycleMode`]).
    lifecycle_mode: LifecycleMode,
    /// Projection revision: advances by one per applied envelope.
    revision: u64,
    membership: Option<Membership>,
    /// Projected member repetitions (created at seed or first fact).
    repetitions: BTreeMap<RepetitionKey, RepetitionProjection>,
    /// Aborted profiles by id: the failure class and the abort's journal
    /// position (the profile dimension's revision guard).
    profiles_aborted: BTreeMap<String, (ProviderFailureClass, JournalPosition)>,
    /// The latest generation lifecycle fact: `(position, closed, complete)`.
    generation: Option<(DurablePosition, bool, bool)>,
    /// The latest DURABLY CLOSED journal generation (monotone under the
    /// generation dimension's journal-position guard) — the report axis's
    /// staleness baseline: an established publication whose coverage lags it
    /// presents `Stale`, never the current final authority.
    latest_closed_journal_generation: Option<u32>,
    /// Admission state and its provisional revision guard.
    admission: AdmissionStatus,
    admission_revision: Option<EntityRevision>,
    /// The producer's generation causality of the retained admission fact:
    /// the journal generation the suite was executing when the fact was
    /// learned. A provisional fact carries no journal position, so this tag
    /// is what orders the retained fact against a journal repair replay that
    /// restores a dropped generation open: the breaker trips only once a
    /// generation's execution runs, so an open of the tagged generation is
    /// always the OLDER fact and a retained pause survives its restore —
    /// even when every committed record of that generation dropped before
    /// projection (the projection's journal high-water then still sits on a
    /// prior generation and cannot order them). An open of a genuinely LATER
    /// generation is newer than the retained fact and resets the axis, and a
    /// delayed fact tagged to an older generation never moves a newer
    /// generation's presentation.
    admission_generation: Option<u32>,
    /// The retained admission fact's VALUE, kept even while the presented
    /// axis is Closed: a pause learned while a closed generation presents
    /// Closed is still the newest admission fact, so a journal repair replay
    /// restoring a dropped open of the tagged generation must preserve it —
    /// discarding the value while Closed would let the repair select a stale
    /// Open. The presentation rule is unchanged: a pause fact never reopens a
    /// closed generation (the axis stays Closed until a later open applies).
    admission_paused_fact: Option<bool>,
    /// Span entities' per-dimension revision guards: keyed by the
    /// session/model-call/tool-invocation entity. Bounded at
    /// [`bounds::MAX_RETAINED_SPAN_GUARDS`] entities — past the bound the
    /// oldest guards retire into `retired_span_guards`
    /// (terminal-and-evicted entities first), so a long suite's guard map
    /// never grows with its span count.
    span_guards: BTreeMap<EntityId, SpanGuard>,
    /// Retired span guards kept as tombstones: a replayed fact for a
    /// retired entity still reads duplicate or stale against its retained
    /// revisions instead of re-applying as fresh and resurrecting a
    /// window-evicted span into the delta stream, and a genuinely newer
    /// fact (a dimension the projection never saw) revives the full guard
    /// history into the hot map. Bounded at
    /// [`bounds::MAX_RETIRED_SPAN_GUARDS`]; past the bound the oldest
    /// tombstones drop and `span_guard_tombstones_dropped` keeps the loss
    /// explicit — beyond that horizon a replayed pre-eviction fact is
    /// indistinguishable from a late first delivery and re-enters the
    /// retained window as a duplicate event (span facts are window-only and
    /// never fold back into projection state).
    retired_span_guards: BTreeMap<EntityId, SpanGuard>,
    /// The tombstones' retirement order (oldest first): the drop order when
    /// the tombstone bound trips. Held in lockstep with the live tombstones
    /// — a revival removes the revived entity's entry together with its
    /// tombstone — so retire/revive churn can never grow the order past
    /// [`bounds::MAX_RETIRED_SPAN_GUARDS`].
    retired_span_order: VecDeque<EntityId>,
    /// Tombstones dropped past the retired-guard bound, presented as one
    /// explicit coverage marker in the snapshot's gaps and delivered live to
    /// connected consumers through the coalesced delta-log marker, never
    /// silent.
    span_guard_tombstones_dropped: u64,
    /// The delivery-log attribution of the coalesced tombstone-horizon
    /// marker, when one is currently retained: each drop sweep rewrites and
    /// re-attributes that single entry (the same coalescing as the eviction
    /// high-water) instead of stacking one notice per sweep. Pruning or
    /// capacity retirement of the entry leaves the attribution dangling —
    /// attributions are never reused, so the next drop records a fresh
    /// entry.
    tombstone_marker_attribution: Option<u64>,
    /// The latest committed journal position projected.
    latest_journal: Option<JournalPosition>,
    /// The projected final-report axis. Not a journal fact: the serving
    /// edge's verified publication read flips it through the
    /// validated-artifact payloads (`ReportFinalized` / `ReportUnavailable`);
    /// the guard keeps the publisher's generation ordinals monotone and
    /// never lets a failed fetch erase an established identity.
    final_report: ReportStatus,
    /// Unprojected committed lifecycle records by record kind, with the
    /// kind's latest journal position. Keyed by kind — not by position — so
    /// a high-frequency unmapped variant (e.g. one record per trial) cannot
    /// grow the snapshot toward the body bound; the retained window remains
    /// the full positional record for delta consumers. Bounded: at most
    /// [`bounds::MAX_UNPROJECTED_RECORD_KINDS`] kinds, each key truncated at
    /// [`bounds::MAX_UNPROJECTED_KIND_CHARS`] with an explicit marker, so
    /// accepted metadata alone can never carry a snapshot over the body
    /// bound; overflow folds into `unprojected_capped`.
    unprojected: BTreeMap<String, JournalPosition>,
    /// Unprojected records folded past the retained-kind bound, by journal
    /// position: exact per-record idempotency (the same exactness the
    /// retained kinds get from the map), so a journal repair replay
    /// re-applying an identical folded record never double-counts it while a
    /// distinct earlier record a drop hid still folds in. Presented as one
    /// explicit overflow marker row carrying the folded count and the latest
    /// folded position — capped, never silently dropped. Retention is per
    /// folded record, the same class as the settled-call revision set and
    /// bounded by the journal's documented caps; the snapshot presentation
    /// stays bounded regardless.
    unprojected_capped: BTreeSet<JournalPosition>,
    /// The projection revision of the latest applied fact that can change a
    /// trial summary row (state, activity, settled calls) or the stable
    /// repetition ordering itself. A page token minted below it refuses with
    /// [`ResyncReason::QueryChanged`]: a page serves rows as of its minted
    /// boundary or not at all.
    repetition_rows_revision: u64,
    /// The retained event window.
    window: VecDeque<WindowEntry>,
    /// Gap notices with their attribution revision, in attribution order:
    /// the bounded per-event delta-delivery log (at most
    /// [`bounds::MAX_RETAINED_GAP_NOTICES`] entries; on overflow the oldest
    /// entry that is not the coalesced eviction high-water retires,
    /// advancing the `retired_gaps_through` cursor-invalidation frontier).
    /// Serving-edge notices (drops, restarts, coverage losses) are per-event
    /// entries so each is delivered exactly once; the reducer-internal
    /// cumulative warnings coalesce instead — `WindowEvicted` to the latest
    /// high-water, the tombstone-horizon marker to the running dropped
    /// total — each re-attributing its single entry on every update.
    /// Entries at or below `evicted_envelopes_through` are pruned: a client
    /// that old resyncs to a snapshot, which always carries the durable
    /// presentation. The log is exactly-once delivery, never the record of
    /// the facts: the durable fields below carry every warning class past
    /// pruning and retirement.
    gaps: Vec<(u64, GapNotice)>,
    /// The running total of dropped observations for snapshot presentation;
    /// survives the delivery entries' pruning.
    dropped_total: u64,
    /// The latest window-eviction high-water, so the snapshot's eviction
    /// warning survives delivery-entry pruning and capacity retirement.
    latest_eviction: Option<StreamSequence>,
    /// The latest producer-restart warning's new epoch; a newer restart
    /// supersedes an older one.
    latest_restart: Option<ObservationEpoch>,
    /// Coverage-degraded warnings by attributed entity (the latest reason
    /// per entity), persisted so warnings survive delivery-entry pruning;
    /// bounded by [`bounds::MAX_RETAINED_COVERAGE_WARNINGS`], with overflow
    /// folded into `coverage_warnings_capped`.
    coverage_degraded: BTreeMap<Option<EntityId>, TypedReason>,
    /// Coverage-degraded notices whose entity did not fit the retained map;
    /// presented as one explicit overflow marker, never a silent drop.
    coverage_warnings_capped: u64,
    /// The highest evicted ENVELOPE revision (the resync watermark): a
    /// cursor below it missed an envelope and must resync; gap-only
    /// revisions never move it.
    evicted_envelopes_through: Option<u64>,
    /// The highest RETIRED gap-delivery attribution: the retention frontier
    /// of the bounded per-event delivery log. A cursor below it missed a
    /// recorded notice and must resync, exactly as a cursor below
    /// `evicted_envelopes_through` missed an envelope — serving it the
    /// retained suffix would be a silently incomplete gap batch. Entries
    /// pruned by a window eviction never move it (those cursors are already
    /// refused by the envelope watermark), and the coalesced eviction
    /// high-water entry is never retired.
    retired_gaps_through: Option<u64>,
    /// The cursor-invalidation frontier of journal repair hole-fills: the
    /// projection revision as of the latest drain pass that restored a
    /// committed fact AT OR BEHIND the journal high-water. A cursor below it
    /// belongs to a snapshot whose journal high-water already passed the
    /// restored hole, so the bridge's replay of the restored fact would be
    /// suppressed under the client's journal-position precedence — and the
    /// live `journal_repaired` resync frame only ever reaches subscribers
    /// connected at broadcast time. `deltas_since` refuses such a cursor
    /// with [`ResyncReason::JournalRepaired`], re-anchoring the late
    /// subscriber on the repaired snapshot. Monotone with `revision`.
    journal_repaired_through: Option<u64>,
    /// The greatest receipt time of applied envelopes, ignoring the
    /// unstamped zero sentinel.
    last_producer_observation_at_ns: Option<i64>,
}

impl Projector {
    /// A projector for `run` under `epoch` with the default window capacity.
    ///
    /// # Errors
    ///
    /// [`ObserveError::IdentityMismatch`] when the run identity fails its
    /// bounds (empty, oversized, or control characters).
    pub fn new(
        run: RunIdentity,
        epoch: ObservationEpoch,
        capabilities: CapabilityMap,
        clock: Arc<dyn ProjectorClock>,
    ) -> Result<Self, ObserveError> {
        Self::with_window_capacity(run, epoch, capabilities, clock, DEFAULT_WINDOW_CAPACITY)
    }

    /// A projector with an explicit retained-window capacity (clamped to at
    /// least one entry so the window always holds the latest applied fact).
    ///
    /// # Errors
    ///
    /// [`ObserveError::IdentityMismatch`] when the run identity fails its
    /// bounds.
    pub fn with_window_capacity(
        run: RunIdentity,
        epoch: ObservationEpoch,
        capabilities: CapabilityMap,
        clock: Arc<dyn ProjectorClock>,
        window_capacity: usize,
    ) -> Result<Self, ObserveError> {
        run.validate()?;
        Ok(Self {
            run,
            epoch,
            lifecycle_mode: if matches!(
                capabilities.get(Capability::ClosureLifecycle),
                Some(CapabilityStatus::Available)
            ) {
                LifecycleMode::Closure
            } else {
                LifecycleMode::Journal
            },
            capabilities,
            clock,
            window_capacity: window_capacity.max(1),
            revision: 0,
            membership: None,
            repetitions: BTreeMap::new(),
            profiles_aborted: BTreeMap::new(),
            generation: None,
            admission: AdmissionStatus::Open,
            admission_revision: None,
            admission_generation: None,
            admission_paused_fact: None,
            span_guards: BTreeMap::new(),
            retired_span_guards: BTreeMap::new(),
            retired_span_order: VecDeque::new(),
            span_guard_tombstones_dropped: 0,
            tombstone_marker_attribution: None,
            latest_journal: None,
            latest_closed_journal_generation: None,
            final_report: ReportStatus::Pending,
            unprojected: BTreeMap::new(),
            unprojected_capped: BTreeSet::new(),
            repetition_rows_revision: 0,
            window: VecDeque::new(),
            gaps: Vec::new(),
            dropped_total: 0,
            latest_eviction: None,
            latest_restart: None,
            coverage_degraded: BTreeMap::new(),
            coverage_warnings_capped: 0,
            evicted_envelopes_through: None,
            retired_gaps_through: None,
            journal_repaired_through: None,
            last_producer_observation_at_ns: None,
        })
    }

    /// The run this projection serves.
    #[must_use]
    pub fn run(&self) -> &RunIdentity {
        &self.run
    }

    /// The observation epoch this projection serves.
    #[must_use]
    pub fn epoch(&self) -> ObservationEpoch {
        self.epoch
    }

    /// Whether the requested membership has been seeded. The serving edge
    /// reads this at a refused committed fact to tell a membership hole a
    /// journal repair re-read restores (the replayed seed applies ahead of
    /// the refused record) from a genuine identity violation it must keep
    /// refusing.
    #[must_use]
    pub fn is_membership_seeded(&self) -> bool {
        self.membership.is_some()
    }

    /// The projection revision at the current boundary.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The projected final-report axis. The serving edge reads this to drive
    /// its publication watch (a verified read is emitted until the axis
    /// resolves `Available`) and to keep a failed fetch from erasing an
    /// established identity.
    #[must_use]
    pub fn final_report(&self) -> &ReportStatus {
        &self.final_report
    }

    /// Establishes a capability that construction could not prove: the
    /// detached edge's evidence store exists only once the producer's push
    /// has actually landed digest-bound content, so the hosted projection
    /// starts with the evidence capability unsupported and the push route
    /// flips it here at the first stored TRAJECTORY package (artifact-only
    /// pushes never flip it). Snapshot-carried only —
    /// connected subscribers learn the flip on their next snapshot, never
    /// through a serving-edge-minted stream sequence.
    pub fn establish_capability(&mut self, capability: Capability) {
        self.capabilities
            .set(capability, CapabilityStatus::Available);
    }

    /// Applies one envelope.
    ///
    /// Identity is enforced before any state read: run and entity identity
    /// bounds (in-process envelopes bypass wire decode, so the admission
    /// gate re-applies them), run and epoch match, and the authority
    /// matching the payload's fact class. Duplicates and stale revisions
    /// are idempotent no-ops; only an applied envelope advances the
    /// projection revision and enters the retained window.
    ///
    /// # Errors
    ///
    /// [`ObserveError::IdentityMismatch`] on any identity inconsistency
    /// (run, epoch, authority class, identity string bounds, missing journal
    /// position on a committed observation, trial outside the seeded
    /// membership, conflicting membership re-seed).
    pub fn apply(&mut self, envelope: &ObservationEnvelope) -> Result<ApplyOutcome, ObserveError> {
        validate_run_id(&envelope.run_id)?;
        validate_entity_id(&envelope.entity_id)?;
        if envelope.run_id != self.run.run_id {
            return Err(ObserveError::IdentityMismatch {
                reason: "envelope run id does not match the projection's run".to_owned(),
            });
        }
        if envelope.observation_epoch != self.epoch {
            return Err(ObserveError::IdentityMismatch {
                reason: "envelope observation epoch does not match the projection's epoch"
                    .to_owned(),
            });
        }
        let expected = expected_authority(&envelope.payload);
        // Durable lifecycle facts are mode-bound: the projector's one
        // durable-lifecycle mode (from the advertised capabilities) rejects
        // the other authority before any mutation. The authorities are never
        // pooled: a closure fact never lands on a journaled projector and no
        // journal-backed lifecycle record (a generation open included) ever
        // lands on a closure one — the closure route's committed surface is
        // exactly the positionless membership seed plus the closure
        // admission/terminal/close, so nothing on it can move the journal
        // high-water or order a journal position against a closure position.
        let authority_ok = match self.lifecycle_mode {
            LifecycleMode::Journal => {
                if matches!(
                    envelope.payload,
                    ObservationPayload::TrialStarted { .. }
                        | ObservationPayload::TrialFinished { .. }
                        | ObservationPayload::GenerationClosed { .. }
                ) {
                    envelope.authority == Authority::CommittedLifecycle
                } else {
                    envelope.authority == expected
                }
            }
            LifecycleMode::Closure => match envelope.authority {
                Authority::ClosureLifecycle => matches!(
                    envelope.payload,
                    ObservationPayload::TrialStarted { .. }
                        | ObservationPayload::TrialFinished { .. }
                        | ObservationPayload::GenerationClosed { .. }
                ),
                // The membership seed is the documented journal-less
                // committed exception; every other committed-class kind is a
                // journal record's fact and refuses here.
                Authority::CommittedLifecycle => {
                    matches!(
                        envelope.payload,
                        ObservationPayload::MembershipSeeded { .. }
                    )
                }
                _ => envelope.authority == expected,
            },
        };
        if !authority_ok {
            return Err(ObserveError::IdentityMismatch {
                reason: "envelope authority does not match the payload's fact class".to_owned(),
            });
        }
        let outcome = self.apply_payload(envelope)?;
        if outcome == ApplyOutcome::Applied {
            self.revision += 1;
            if moves_repetition_rows(&envelope.payload) {
                self.repetition_rows_revision = self.revision;
            }
            self.window.push_back(WindowEntry {
                revision: self.revision,
                envelope: envelope.clone(),
            });
            while self.window.len() > self.window_capacity {
                if let Some(evicted) = self.window.pop_front() {
                    self.evicted_envelopes_through = Some(evicted.revision);
                    self.note_window_evicted(evicted.envelope.stream_sequence);
                    // Delivery entries at or below the watermark are
                    // reachable only by clients that will resync; the
                    // snapshot keeps their totals visible.
                    self.gaps
                        .retain(|(revision, _)| *revision > evicted.revision);
                }
            }
            if let Some(guard) = self.span_guards.get_mut(&envelope.entity_id) {
                // Only span entities carry guard entries: stamp the
                // retirement key with the projection revision this fact
                // landed at.
                guard.last_applied_revision = self.revision;
            }
            if self.span_guards.len() > bounds::MAX_RETAINED_SPAN_GUARDS {
                self.retire_span_guards();
            }
            if let Some(journal) = envelope.journal
                && self.latest_journal.is_none_or(|current| journal > current)
            {
                self.latest_journal = Some(journal);
            }
            if envelope.observed_at_ns > 0
                && self
                    .last_producer_observation_at_ns
                    .is_none_or(|current| envelope.observed_at_ns > current)
            {
                self.last_producer_observation_at_ns = Some(envelope.observed_at_ns);
            }
            if let Some(trial) = trial_of(&envelope.entity_id)
                && envelope.observed_at_ns > 0
            {
                // Every applied trial-scoped envelope passed the membership
                // gate in its fact-dimension handler, so the repetition row
                // already exists; the activity touch never creates rows.
                if let Some(repetition) = self.repetitions.get_mut(&trial.repetition) {
                    advance_activity(&mut repetition.last_activity_at_ns, envelope.observed_at_ns);
                    if let Some(trial_state) = repetition.trials.get_mut(&trial.trial_index) {
                        advance_activity(
                            &mut trial_state.last_activity_at_ns,
                            envelope.observed_at_ns,
                        );
                    }
                }
            }
        }
        Ok(outcome)
    }

    /// Records a serving-edge observation loss (for example a queue-overflow
    /// drop count) as a typed gap. Every recorded notice is its own
    /// projection event: it advances the projection revision and is
    /// attributed there, so a fully current client's next delta fetch
    /// returns it as a gap-only batch and a client past that boundary is
    /// never re-delivered it. Snapshots instead present durable state: the
    /// coalesced running drop total, the latest eviction high-water, the
    /// latest restart epoch, and the retained coverage warnings — recorded
    /// here before the notice enters the delivery log, so pruning and
    /// capacity retirement never hide a fact. `WindowEvicted` names the
    /// reducer's own retained window and coalesces to the latest high-water;
    /// it rides the revision of the envelope whose insertion caused the
    /// eviction.
    ///
    /// The per-event delivery log is bounded at
    /// [`bounds::MAX_RETAINED_GAP_NOTICES`]: on overflow the oldest entry
    /// that is not the coalesced eviction high-water retires (a lagging
    /// delta consumer needs the eviction notice to see the hole in its
    /// stream; every other fact survives in the durable snapshot state). A
    /// retired entry's attribution advances the `retired_gaps_through`
    /// frontier: `deltas_since` refuses a cursor below it with
    /// [`ResyncReason::WindowEvicted`], so no consumer silently advances
    /// past a notice it never received.
    ///
    /// `WindowEvicted` is not the only coalesced class: the reducer-internal
    /// tombstone-horizon marker (`Projector::note_tombstone_horizon`)
    /// coalesces the same way, carrying the running dropped total.
    pub fn note_gap(&mut self, notice: GapNotice) {
        if let GapNotice::WindowEvicted { evicted_before } = notice {
            self.note_window_evicted(evicted_before);
            return;
        }
        self.revision += 1;
        match &notice {
            GapNotice::ObservationDropped { count } => {
                self.dropped_total = self.dropped_total.saturating_add(*count);
            }
            GapNotice::ProducerRestarted { new_epoch } => {
                // A newer restart supersedes an older one: the epoch it names
                // is the boundary that matters.
                self.latest_restart = Some(*new_epoch);
            }
            GapNotice::CoverageDegraded { entity, reason } => {
                if let Some(kept) = self.coverage_degraded.get_mut(entity) {
                    // The latest reason is the entity's current coverage
                    // state.
                    *kept = reason.clone();
                } else if self.coverage_degraded.len() < bounds::MAX_RETAINED_COVERAGE_WARNINGS {
                    self.coverage_degraded
                        .insert(entity.clone(), reason.clone());
                } else {
                    // The entity bound folded this notice: the overflow
                    // marker keeps the loss explicit, never silent.
                    self.coverage_warnings_capped += 1;
                }
            }
            GapNotice::WindowEvicted { .. } => {}
        }
        self.push_gap_delivery(notice);
    }

    /// Pushes one notice into the bounded delivery log at the current
    /// revision, retiring the oldest entry that is not the coalesced
    /// eviction high-water past [`bounds::MAX_RETAINED_GAP_NOTICES`] and
    /// advancing the `retired_gaps_through` cursor-invalidation frontier by
    /// the retired attribution.
    fn push_gap_delivery(&mut self, notice: GapNotice) {
        self.gaps.push((self.revision, notice));
        if self.gaps.len() > bounds::MAX_RETAINED_GAP_NOTICES {
            let retire = self
                .gaps
                .iter()
                .position(|(_, notice)| !matches!(notice, GapNotice::WindowEvicted { .. }))
                .unwrap_or(0);
            let (retired_revision, _) = self.gaps.remove(retire);
            // The retention frontier invalidates every cursor below the
            // retired attribution: such a client would otherwise receive a
            // silently incomplete gap batch and advance past a notice it
            // never saw. Non-eviction entries retire oldest-first (their
            // attributions only ever increase), so the frontier is monotone;
            // the max keeps that true even if the entry mix ever changes.
            self.retired_gaps_through = Some(
                self.retired_gaps_through
                    .map_or(retired_revision, |through| through.max(retired_revision)),
            );
        }
    }

    /// Records a journal repair pass that restored committed facts at or
    /// behind the projection's journal high-water (a hole-fill): every
    /// cursor minted before this pass must resync onto the repaired
    /// snapshot rather than trust its own journal-position precedence — its
    /// high-water already passed the restored hole, so the bridge's replay
    /// of the restored fact's bare event frame would be suppressed. The
    /// live resync broadcast remains the fast path for connected
    /// subscribers; this durable frontier is the cursor-bound record a
    /// LATER subscription is checked against. The frontier does not advance
    /// the revision (it is not a deliverable notice) and is monotone with
    /// it, so a client resynced past the marker bridges normally.
    pub fn note_journal_repaired(&mut self) {
        self.journal_repaired_through = Some(self.revision);
    }

    /// Mints a subscription token at the current boundary.
    #[must_use]
    pub fn subscription_token(&self, query_fingerprint: Option<&str>) -> String {
        CursorToken {
            run_id: self.run.run_id.clone(),
            observation_epoch: self.epoch,
            revision: self.revision,
            query_fingerprint: query_fingerprint.map(str::to_owned),
            position: None,
        }
        .encode()
    }

    /// One consistent snapshot of the projection: the default repetition
    /// page and no query fingerprint.
    #[must_use]
    pub fn snapshot(&self) -> ObserveSnapshot {
        self.snapshot_with(DEFAULT_REPETITION_PAGE, None)
    }

    /// One consistent snapshot with an explicit repetition page size
    /// (clamped to `1..=MAX_REPETITION_PAGE`) and the subscription's
    /// filter/sort fingerprint bound into the pagination token.
    ///
    /// The serialized body never exceeds
    /// [`crate::model::observe::bounds::MAX_SNAPSHOT_BYTES`]. The degrade ladder: halve the
    /// first page (paging still reaches every trial row), then the live rows
    /// (the coverage marker keeps the full population visible), then a
    /// summary-only first page (every trial row stays reachable by paging
    /// from position 0) — each step under the typed `degraded` marker.
    /// Metadata is bounded by construction (capped unprojected kinds with
    /// truncated keys, durable gap warnings with capped entities, bounded
    /// identity strings), so a summary-only body always fits; the final rung
    /// presents markers only, and an over-bound body is never emitted.
    #[must_use]
    pub fn snapshot_with(
        &self,
        page_size: usize,
        query_fingerprint: Option<&str>,
    ) -> ObserveSnapshot {
        let repetitions = self.repetition_summaries();
        let live = self.live_trials();
        let live_total = live.len();
        let mut page_size = clamp_page(page_size);
        let mut live_shown = live_total.min(crate::model::observe::bounds::MAX_LIVE_TRIAL_ROWS);
        let mut degraded: Option<TypedReason> = None;
        let mut summary_only = false;
        loop {
            let (page, next_cursor) = if summary_only {
                // Summary-only boundary: the first page carries no rows;
                // every repetition row stays reachable by paging from
                // position 0.
                self.page_repetitions(&repetitions, 0, 0, query_fingerprint, self.revision)
            } else {
                self.page_repetitions(&repetitions, 0, page_size, query_fingerprint, self.revision)
            };
            let live_rows: Vec<LiveTrialSummary> = live.iter().take(live_shown).cloned().collect();
            let snapshot = self.assemble_snapshot(
                page,
                next_cursor.clone(),
                live_rows,
                live_total,
                degraded.clone(),
                MetadataTier::Full,
            );
            let over_bound = serde_json::to_string(&snapshot)
                .is_ok_and(|body| body.len() > crate::model::observe::bounds::MAX_SNAPSHOT_BYTES);
            if !over_bound {
                return snapshot;
            }
            if page_size > 1 {
                page_size /= 2;
            } else if live_shown > 0 {
                live_shown /= 2;
            } else if summary_only {
                // Even the summary-only boundary exceeded the bound: elide
                // the bounded metadata to its markers. An over-bound body is
                // never emitted.
                return self.assemble_snapshot(
                    Vec::new(),
                    next_cursor,
                    Vec::new(),
                    live_total,
                    Some(TypedReason::new(
                        ReasonCode::Other,
                        Some(
                            "snapshot rows and metadata detail elided so the body respects \
                             its documented bound; every repetition row stays reachable \
                             through next_cursor paging and the coverage markers stay visible",
                        ),
                    )),
                    MetadataTier::MarkersOnly,
                );
            } else {
                summary_only = true;
            }
            degraded = Some(TypedReason::new(
                ReasonCode::Other,
                Some(if summary_only {
                    "the first repetition page is empty at this boundary so the snapshot \
                     body respects its documented bound; every repetition row stays \
                     reachable through next_cursor paging from position 0, and live rows \
                     through the repetition pages' active states"
                } else {
                    "first repetition page and live rows shortened to fit the snapshot body \
                     bound; every repetition row stays reachable through next_cursor paging"
                }),
            ));
        }
    }

    /// Assembles the snapshot over a chosen first page and live-row window.
    /// The boundary facts (revision, stream boundary, journal, aggregates,
    /// axes) never degrade; only the paged and live rows shorten, and under
    /// [`MetadataTier::MarkersOnly`] the bounded gap and unprojected-record
    /// detail collapses to its explicit markers.
    fn assemble_snapshot(
        &self,
        page: Vec<RepetitionSummary>,
        next_cursor: Option<String>,
        live_rows: Vec<LiveTrialSummary>,
        live_total: usize,
        degraded: Option<TypedReason>,
        metadata: MetadataTier,
    ) -> ObserveSnapshot {
        ObserveSnapshot {
            schema: OBSERVE_SCHEMA.to_owned(),
            run: self.run.clone(),
            capabilities: self.capabilities.clone(),
            observation_epoch: self.epoch,
            snapshot_revision: self.revision,
            stream_boundary: self
                .window
                .back()
                .map(|entry| entry.envelope.stream_sequence),
            journal: self.latest_journal,
            final_report: self.presented_report(),
            execution: self.execution(),
            latest_generation_complete: self
                .generation
                .and_then(|(_, closed, complete)| closed.then_some(complete)),
            admission: self.admission,
            cancellation: CancellationStatus::NotRequested,
            seal: SealStatus::NotSealed,
            release: ReleaseStatus::Unknown,
            aggregates: self.aggregates(),
            repetitions: page,
            next_cursor,
            live_trials_coverage: Coverage {
                known: live_rows.len() as u64,
                unknown: (live_total - live_rows.len()) as u64,
            },
            live_trials: live_rows,
            degraded,
            event_window: WindowBounds {
                earliest: self
                    .window
                    .front()
                    .map(|entry| entry.envelope.stream_sequence),
                latest: self
                    .window
                    .back()
                    .map(|entry| entry.envelope.stream_sequence),
            },
            freshness: Freshness {
                last_producer_observation_at_ns: self.last_producer_observation_at_ns,
                last_transport_heartbeat_at_ns: None,
            },
            gaps: match metadata {
                MetadataTier::Full => self.snapshot_gaps(),
                MetadataTier::MarkersOnly => self.marker_only_gaps(),
            },
            admission_concurrency: self
                .membership
                .as_ref()
                .map(|membership| membership.concurrency),
            generated_at_ns: self.clock.now_ns(),
            unprojected_lifecycle_records: match metadata {
                MetadataTier::Full => self.unprojected_records(),
                MetadataTier::MarkersOnly => self.marker_only_unprojected(),
            },
        }
    }

    /// The full unprojected-record presentation: every retained kind with
    /// its latest journal position, plus one explicit overflow marker row
    /// when records folded past the retained-kind bound (the marker carries
    /// the folded RECORD count — folded kinds are not retained, so several
    /// folded records can share one kind — and the latest folded position).
    fn unprojected_records(&self) -> Vec<UnprojectedLifecycleRecord> {
        let mut records: Vec<UnprojectedLifecycleRecord> = self
            .unprojected
            .iter()
            .map(|(record_kind, journal)| UnprojectedLifecycleRecord {
                record_kind: record_kind.clone(),
                journal: Some(*journal),
            })
            .collect();
        if !self.unprojected_capped.is_empty() {
            records.push(UnprojectedLifecycleRecord {
                record_kind: format!(
                    "[unprojected record kinds capped: {} further records over the {}-kind bound]",
                    self.unprojected_capped.len(),
                    bounds::MAX_UNPROJECTED_RECORD_KINDS
                ),
                journal: self.unprojected_capped.last().copied(),
            });
        }
        records
    }

    /// The markers-only gap presentation for the terminal degradation rung:
    /// one typed marker when any warning exists, so the body stays within
    /// its documented bound no matter how the bounded metadata grew.
    fn marker_only_gaps(&self) -> Vec<GapNotice> {
        let any = self.latest_eviction.is_some()
            || self.dropped_total > 0
            || self.latest_restart.is_some()
            || !self.coverage_degraded.is_empty()
            || self.coverage_warnings_capped > 0
            || self.span_guard_tombstones_dropped > 0;
        if !any {
            return Vec::new();
        }
        vec![GapNotice::CoverageDegraded {
            entity: None,
            reason: TypedReason::new(
                ReasonCode::Other,
                Some(
                    "gap detail elided so the snapshot body respects its documented bound; \
                     the coverage markers stay visible and deltas resync from the boundary",
                ),
            ),
        }]
    }

    /// The markers-only unprojected-record presentation for the terminal
    /// degradation rung: one explicit marker row when any record exists,
    /// carrying the latest journal position across the retained kinds and
    /// the folded overflow.
    fn marker_only_unprojected(&self) -> Vec<UnprojectedLifecycleRecord> {
        if self.unprojected.is_empty() && self.unprojected_capped.is_empty() {
            return Vec::new();
        }
        let latest = self
            .unprojected
            .values()
            .copied()
            .chain(self.unprojected_capped.last().copied())
            .max();
        vec![UnprojectedLifecycleRecord {
            record_kind:
                "[unprojected lifecycle records elided to respect the snapshot body bound]"
                    .to_owned(),
            journal: latest,
        }]
    }

    /// Serves one trial page against a pagination token.
    ///
    /// Pages serve the trial rows as of the token's minted boundary in the
    /// boundary's stable repetition ordering, and the chain never silently
    /// rebases: every `next_cursor` carries the original minted boundary. A
    /// trial-row change after the boundary (a start, terminal, retry, seal,
    /// stage, budget, or settled call landing, a profile abort, a
    /// membership seed) refuses the token with [`ResyncReason::QueryChanged`]
    /// — the client refetches a snapshot rather than reading rows newer than
    /// its boundary. Run-scoped facts (generation lifecycle, admission,
    /// unprojected records, streamed run summaries) never disturb an
    /// in-flight page chain.
    ///
    /// # Errors
    ///
    /// [`ObserveError::CursorInvalid`] when the token does not decode or
    /// comes from beyond the projection; [`ObserveError::ResyncRequired`]
    /// with [`ResyncReason::RunMismatch`], [`ResyncReason::EpochChanged`],
    /// or [`ResyncReason::QueryChanged`] when the binding does not hold or
    /// the trial rows moved past the token's boundary.
    pub fn repetitions_page(
        &self,
        token: &str,
        query_fingerprint: Option<&str>,
        page_size: usize,
    ) -> Result<RepetitionPage, ObserveError> {
        let token = CursorToken::decode(token)?;
        self.check_binding(&token, query_fingerprint)?;
        if token.revision > self.revision {
            return Err(ObserveError::CursorInvalid {
                reason: "cursor revision is beyond the projection's revision".to_owned(),
            });
        }
        if token.revision < self.repetition_rows_revision {
            return Err(ObserveError::ResyncRequired {
                reason: ResyncReason::QueryChanged,
            });
        }
        let repetitions = self.repetition_summaries();
        let (page, next_cursor) = self.page_repetitions(
            &repetitions,
            token.position.unwrap_or(0),
            clamp_page(page_size),
            query_fingerprint,
            token.revision,
        );
        Ok(RepetitionPage {
            repetitions: page,
            next_cursor,
        })
    }

    /// Replays the retained deltas above a subscription token.
    ///
    /// # Errors
    ///
    /// [`ObserveError::CursorInvalid`] when the token does not decode or its
    /// revision is beyond the projection's;
    /// [`ObserveError::ResyncRequired`] with the typed reason when the
    /// binding fails ([`ResyncReason::RunMismatch`],
    /// [`ResyncReason::EpochChanged`], [`ResyncReason::QueryChanged`]), the
    /// retained window no longer reaches the cursor
    /// ([`ResyncReason::WindowEvicted`]), or the cursor predates a journal
    /// repair hole-fill it must re-anchor against
    /// ([`ResyncReason::JournalRepaired`]).
    pub fn deltas_since(
        &self,
        token: &str,
        query_fingerprint: Option<&str>,
    ) -> Result<DeltaBatch, ObserveError> {
        let token = CursorToken::decode(token)?;
        self.check_binding(&token, query_fingerprint)?;
        if token.revision > self.revision {
            return Err(ObserveError::CursorInvalid {
                reason: "cursor revision is beyond the projection's revision".to_owned(),
            });
        }
        // The retained window no longer reaches the cursor exactly when an
        // evicted envelope revision sits above it; gap-only revisions
        // between the cursor and the retained front never force a resync.
        if self
            .evicted_envelopes_through
            .is_some_and(|through| token.revision < through)
        {
            return Err(ObserveError::ResyncRequired {
                reason: ResyncReason::WindowEvicted,
            });
        }
        // The bounded gap-delivery log's retention frontier, with the same
        // refusal semantics: a cursor below it predates a retired notice, so
        // the retained suffix would be a silently incomplete gap batch.
        if self
            .retired_gaps_through
            .is_some_and(|through| token.revision < through)
        {
            return Err(ObserveError::ResyncRequired {
                reason: ResyncReason::WindowEvicted,
            });
        }
        // The journal repair hole-fill frontier: a cursor below it predates
        // a repair that restored a committed fact at or behind the journal
        // high-water, so the replay's bare event frame for the restored
        // fact would be suppressed by the client's journal-position
        // precedence — and the live resync frame reached only subscribers
        // connected at broadcast time. The resync's refetched snapshot
        // carries the repaired state.
        if self
            .journal_repaired_through
            .is_some_and(|through| token.revision < through)
        {
            return Err(ObserveError::ResyncRequired {
                reason: ResyncReason::JournalRepaired,
            });
        }
        let envelopes = self
            .window
            .iter()
            .filter(|entry| entry.revision > token.revision)
            .map(|entry| entry.envelope.clone())
            .collect();
        let gaps = self
            .gaps
            .iter()
            .filter(|(revision, _)| *revision > token.revision)
            .map(|(_, notice)| notice.clone())
            .collect();
        Ok(DeltaBatch {
            revision: self.revision,
            stream_boundary: self
                .window
                .back()
                .map(|entry| entry.envelope.stream_sequence),
            envelopes,
            gaps,
        })
    }

    /// Rejects a token whose run, epoch, or query fingerprint does not match
    /// this projection.
    fn check_binding(
        &self,
        token: &CursorToken,
        query_fingerprint: Option<&str>,
    ) -> Result<(), ObserveError> {
        if token.run_id != self.run.run_id {
            return Err(ObserveError::ResyncRequired {
                reason: ResyncReason::RunMismatch,
            });
        }
        if token.observation_epoch != self.epoch {
            return Err(ObserveError::ResyncRequired {
                reason: ResyncReason::EpochChanged,
            });
        }
        if token.query_fingerprint.as_deref() != query_fingerprint {
            return Err(ObserveError::ResyncRequired {
                reason: ResyncReason::QueryChanged,
            });
        }
        Ok(())
    }

    /// The snapshot's gap presentation, built entirely from durable state so
    /// delivery pruning and capacity retirement never hide a warning: the
    /// latest window-eviction high-water, the running total of dropped
    /// observations, the latest producer-restart epoch, and the retained
    /// coverage-degraded warnings (the latest reason per attributed entity)
    /// plus one explicit overflow marker when the entity bound folded any.
    /// Delta consumers instead receive each recorded notice exactly once,
    /// attributed above their cursor, from the bounded delivery log — with
    /// the reducer-internal cumulative warnings (the eviction high-water and
    /// the tombstone-horizon marker) coalesced there to one re-attributed
    /// entry each.
    fn snapshot_gaps(&self) -> Vec<GapNotice> {
        let mut presented = Vec::new();
        if let Some(evicted_before) = self.latest_eviction {
            presented.push(GapNotice::WindowEvicted { evicted_before });
        }
        if self.dropped_total > 0 {
            presented.push(GapNotice::ObservationDropped {
                count: self.dropped_total,
            });
        }
        if let Some(new_epoch) = self.latest_restart {
            presented.push(GapNotice::ProducerRestarted { new_epoch });
        }
        presented.extend(self.coverage_degraded.iter().map(|(entity, reason)| {
            GapNotice::CoverageDegraded {
                entity: entity.clone(),
                reason: reason.clone(),
            }
        }));
        if self.coverage_warnings_capped > 0 {
            let detail = format!(
                "{} further coverage-degraded notices folded over the {}-entity \
                 bound; the folded facts stay visible in the retained event window",
                self.coverage_warnings_capped,
                bounds::MAX_RETAINED_COVERAGE_WARNINGS
            );
            presented.push(GapNotice::CoverageDegraded {
                entity: None,
                reason: TypedReason::new(ReasonCode::Other, Some(&detail)),
            });
        }
        if self.span_guard_tombstones_dropped > 0 {
            presented.push(self.tombstone_horizon_notice());
        }
        presented
    }

    /// The tombstone-horizon marker: one explicit unattributed
    /// [`GapNotice::CoverageDegraded`] carrying the running dropped
    /// tombstone total. The snapshot synthesizes it from durable state and
    /// the delta delivery log carries the same notice, so both presentations
    /// of the loss stay identical.
    fn tombstone_horizon_notice(&self) -> GapNotice {
        let detail = format!(
            "{} retired span-guard tombstones dropped past the {}-entity bound; \
             a replayed span fact beyond the tombstone horizon re-enters the \
             retained window as a duplicate event instead of reading stale",
            self.span_guard_tombstones_dropped,
            bounds::MAX_RETIRED_SPAN_GUARDS
        );
        GapNotice::CoverageDegraded {
            entity: None,
            reason: TypedReason::new(ReasonCode::Other, Some(&detail)),
        }
    }

    /// Records one window eviction as a coalesced gap notice attributed to
    /// the current revision. Evictions only happen while applying an
    /// envelope, so the notice rides that envelope's revision and reaches
    /// every client behind it; a client exactly at it already applied the
    /// causing envelope. The high-water also persists as durable snapshot
    /// state, so the eviction warning survives delivery-entry pruning.
    fn note_window_evicted(&mut self, evicted_before: StreamSequence) {
        self.latest_eviction = Some(evicted_before);
        let existing = self.gaps.iter_mut().find_map(|(revision, notice)| {
            if let GapNotice::WindowEvicted {
                evicted_before: kept,
            } = notice
            {
                Some((revision, kept))
            } else {
                None
            }
        });
        if let Some((revision, kept)) = existing {
            *kept = evicted_before;
            *revision = self.revision;
        } else {
            self.gaps
                .push((self.revision, GapNotice::WindowEvicted { evicted_before }));
        }
    }

    /// Records a tombstone-horizon overflow in the delta gap-delivery log,
    /// so a continuously connected consumer sees the degradation when it
    /// happens instead of only on a resync's snapshot. Like the eviction
    /// high-water, the marker coalesces: drops only happen while applying an
    /// envelope (the guard sweep), so the entry rides the causing envelope's
    /// revision and re-attributes on each sweep — a client behind it
    /// receives the latest running total with that envelope's batch, and a
    /// client exactly at it already did. The single retained entry is found
    /// through `tombstone_marker_attribution`: attributions are never
    /// reused, so a dangling attribution (the entry was pruned or retired)
    /// simply records a fresh marker.
    fn note_tombstone_horizon(&mut self) {
        let notice = self.tombstone_horizon_notice();
        let existing = self.tombstone_marker_attribution.and_then(|attribution| {
            self.gaps.iter_mut().find(|(revision, entry)| {
                *revision == attribution
                    && matches!(entry, GapNotice::CoverageDegraded { entity: None, .. })
            })
        });
        if let Some((revision, kept)) = existing {
            *kept = notice;
            *revision = self.revision;
        } else {
            self.push_gap_delivery(notice);
        }
        self.tombstone_marker_attribution = Some(self.revision);
    }

    /// Dispatches one identity-checked envelope to its fact dimension.
    fn apply_payload(
        &mut self,
        envelope: &ObservationEnvelope,
    ) -> Result<ApplyOutcome, ObserveError> {
        match &envelope.payload {
            ObservationPayload::MembershipSeeded {
                repetitions,
                concurrency,
            } => self.apply_membership(envelope, repetitions, *concurrency),
            ObservationPayload::GenerationOpened { .. } => {
                self.apply_generation(envelope, false, false)
            }
            ObservationPayload::GenerationClosed { complete } => {
                self.apply_generation(envelope, true, *complete)
            }
            ObservationPayload::AdmissionPaused {
                is_paused,
                generation,
                ..
            } => self.apply_admission(envelope, *is_paused, *generation),
            ObservationPayload::LifecycleRecordUnprojected { record_kind } => {
                self.apply_unprojected(envelope, record_kind)
            }
            ObservationPayload::ProfileAborted { class } => {
                self.apply_profile_aborted(envelope, *class)
            }
            ObservationPayload::TrialStarted { .. } => self.apply_trial_started(envelope),
            ObservationPayload::AgentStageSealed { .. } => self.apply_trial_sealed(envelope),
            ObservationPayload::TrialFinished { classification, .. } => {
                self.apply_trial_terminal(envelope, *classification)
            }
            ObservationPayload::TrialRetry { .. } => self.apply_trial_retry(envelope),
            ObservationPayload::TrialStageChanged { stage } => {
                self.apply_trial_stage(envelope, *stage)
            }
            ObservationPayload::TrialBudgetKnown { .. } => self.apply_trial_budget(envelope),
            ObservationPayload::ModelCallSettled {
                is_issued, usage, ..
            } => {
                if matches!(envelope.entity_id, EntityId::ModelCall { .. }) {
                    // The per-call detail row never folds into aggregates —
                    // run-level usage totals fold from the trial-level
                    // observation only, so detail never double-counts.
                    self.apply_span(envelope, "call_settled")
                } else {
                    self.apply_model_call_settled(envelope, *is_issued, usage.as_ref())
                }
            }
            ObservationPayload::SessionStarted { .. } => {
                self.apply_span(envelope, "session_started")
            }
            ObservationPayload::SessionStopped { .. } => {
                self.apply_span(envelope, "session_stopped")
            }
            ObservationPayload::ModelCallStarted { .. } => {
                self.apply_span(envelope, "call_started")
            }
            ObservationPayload::ModelCallFirstTokenObserved { .. } => {
                self.apply_span(envelope, "call_first_token")
            }
            ObservationPayload::ToolInvocationStarted { .. } => {
                self.apply_span(envelope, "tool_started")
            }
            ObservationPayload::ToolInvocationSettled { .. } => {
                self.apply_span(envelope, "tool_settled")
            }
            ObservationPayload::ReportFinalized {
                generation,
                sha256,
                covered_journal_generation,
            } => self.apply_report_finalized(
                envelope,
                *generation,
                sha256,
                *covered_journal_generation,
            ),
            ObservationPayload::ReportUnavailable { reason } => {
                self.apply_report_unavailable(envelope, reason)
            }
            ObservationPayload::TrialEvidencePublished { .. } => {
                // Serving-edge reference publication: a window-only
                // passthrough so delta replay and the live stream carry it.
                // It never reduces into projection state — a reference
                // revalidates against the admitted run's identity at every
                // read, so a missed publication is the honest "not
                // published" presentation, never wrong state. It is
                // trial-scoped: any other entity fails closed, so a
                // publication can never create or touch repetition rows.
                if trial_of(&envelope.entity_id).is_none() {
                    return Err(ObserveError::IdentityMismatch {
                        reason: "trial-scoped payload on a non-trial entity".to_owned(),
                    });
                }
                Ok(ApplyOutcome::Applied)
            }
            ObservationPayload::RunSummaryObserved { .. } => {
                // Projection-derived serving-edge summary: window-only
                // passthrough so delta replay carries it; it never reduces
                // back into the projection it derives from. It is run-scoped
                // — any other entity fails closed, so a summary can never
                // create or touch trial rows.
                require_run_entity(envelope)?;
                Ok(ApplyOutcome::Applied)
            }
        }
    }

    /// Seeds the fixed requested membership; a conflicting re-seed is an
    /// identity violation, an identical one a duplicate.
    fn apply_membership(
        &mut self,
        envelope: &ObservationEnvelope,
        repetitions: &[RepetitionKey],
        concurrency: u32,
    ) -> Result<ApplyOutcome, ObserveError> {
        require_run_entity(envelope)?;
        let seeded: BTreeSet<RepetitionKey> = repetitions.iter().cloned().collect();
        if let Some(membership) = &self.membership {
            if membership.repetitions == seeded && membership.concurrency == concurrency {
                return Ok(ApplyOutcome::Duplicate);
            }
            return Err(ObserveError::IdentityMismatch {
                reason: "conflicting membership seed for the same run".to_owned(),
            });
        }
        for repetition in &seeded {
            self.repetitions.entry(repetition.clone()).or_default();
        }
        self.membership = Some(Membership {
            repetitions: seeded,
            concurrency,
        });
        Ok(ApplyOutcome::Applied)
    }

    /// Applies a generation lifecycle fact (opened or closed) under the run
    /// dimension's journal-position guard.
    fn apply_generation(
        &mut self,
        envelope: &ObservationEnvelope,
        closed: bool,
        complete: bool,
    ) -> Result<ApplyOutcome, ObserveError> {
        require_run_entity(envelope)?;
        let position = durable_position(envelope)?;
        if let Some((current, ..)) = self.generation {
            if position == current {
                return Ok(ApplyOutcome::Duplicate);
            }
            if position < current {
                return Ok(ApplyOutcome::Stale);
            }
        }
        self.generation = Some((position, closed, complete));
        if closed {
            // A closed generation admits no further trials; a pause fact
            // after close is retained in the window but never reopens it.
            self.admission = AdmissionStatus::Closed;
            // The report axis's staleness baseline: monotone under this
            // dimension's journal-position guard (only a newer position
            // reaches here). A closure-backed close names no journal
            // generation — none exists on that route — and its report axis
            // never derives staleness (the terminal route publishes no
            // suite report).
            if let DurablePosition::Journal(journal) = position {
                self.latest_closed_journal_generation = Some(journal.generation);
            }
        } else {
            // A (re)opened generation resets the admission axis: execution is
            // running again, so admission is open until a later pause fact
            // (under its own revision guard) or the generation's own close
            // says otherwise. Execution and admission are independent axes.
            //
            // The one exception is a journal repair replay restoring a
            // dropped open BEHIND a retained pause: the pause carries the
            // producer's generation causality (the breaker trips only once a
            // generation's execution runs), so a pause tagged to THIS
            // generation is the newer fact and survives the restored open —
            // even when every committed record of the generation dropped
            // before projection and the projection's journal high-water never
            // saw it. The pause's own revision guard keeps any redelivery an
            // exact duplicate rather than a restore. An open of a genuinely
            // LATER generation is newer than the retained fact and resets the
            // axis.
            //
            // The retained fact's VALUE decides, not the presented axis: a
            // pause learned while a prior generation's close presented
            // Closed kept its value and tag, so the restored open presents
            // the pause (the replayed open supersedes that close on the
            // generation axis).
            let pause_is_newer = self.admission_paused_fact == Some(true)
                && matches!(position, DurablePosition::Journal(journal) if self.admission_generation == Some(journal.generation));
            self.admission = if pause_is_newer {
                AdmissionStatus::Paused
            } else {
                AdmissionStatus::Open
            };
        }
        Ok(ApplyOutcome::Applied)
    }

    /// Applies an admission-breaker fact under its provisional revision
    /// guard. The retained fact also keeps the producer's generation
    /// causality tag, so a later journal repair replay that restores a
    /// dropped open of that generation cannot erase it (see
    /// [`Projector::admission_generation`]).
    fn apply_admission(
        &mut self,
        envelope: &ObservationEnvelope,
        is_paused: bool,
        generation: u32,
    ) -> Result<ApplyOutcome, ObserveError> {
        require_run_entity(envelope)?;
        let revision = envelope.entity_revision;
        if let Some(current) = self.admission_revision {
            if revision == current {
                return Ok(ApplyOutcome::Duplicate);
            }
            if revision < current {
                return Ok(ApplyOutcome::Stale);
            }
        }
        // The generation causality check precedes ANY adoption: a reordered
        // or foreign fact tagged to an older generation than the retained
        // one must never overwrite the retained tag and value — the tag is
        // what orders a journal repair replay that restores a dropped open
        // against the retained fact, so adopting an older-generation tag
        // (a higher revision alone does not make the fact newer in
        // causality) would let that restore erase the newer generation's
        // admission state. In-order delivery makes this impossible from the
        // in-repo producer; the gate keeps a reordered or foreign fact from
        // rewriting it.
        if self
            .admission_generation
            .is_some_and(|current| generation < current)
        {
            return Ok(ApplyOutcome::Stale);
        }
        self.admission_revision = Some(revision);
        // The tag moves with the guard: both describe the one retained
        // admission fact.
        self.admission_generation = Some(generation);
        // The fact's value is retained even while a closed generation
        // presents Closed: the presentation rule below keeps a closed
        // generation closed, but the value and its tag stay the newest
        // admission fact a journal repair replay consults when it restores
        // a dropped open behind them.
        self.admission_paused_fact = Some(is_paused);
        if self.admission != AdmissionStatus::Closed {
            // A delayed fact tagged to an older generation than the presented
            // open must not move the newer generation's axis (in-order
            // delivery makes this impossible from the in-repo producer; the
            // gate keeps a reordered or foreign fact from rewriting a newer
            // generation's state).
            let stale_for_presented = match &self.generation {
                // The journal-less route never opens a generation, so a
                // closure position is never the presented open here.
                Some((DurablePosition::Journal(position), false, _)) => {
                    generation < position.generation
                }
                _ => false,
            };
            if !stale_for_presented {
                self.admission = if is_paused {
                    AdmissionStatus::Paused
                } else {
                    AdmissionStatus::Open
                };
            }
        }
        Ok(ApplyOutcome::Applied)
    }

    /// Retains a committed lifecycle record this projection does not map,
    /// visible by its record kind and latest journal position rather than
    /// dropped. The kind's guard follows the journal order: a replayed
    /// position is a duplicate, an older one stale. Retention is bounded on
    /// both axes: kinds longer than [`bounds::MAX_UNPROJECTED_KIND_CHARS`]
    /// are retained truncated with an explicit marker (distinct over-long
    /// kinds colliding under one truncated key share the entry — the record
    /// is uninterpreted visibility, and the latest journal position still
    /// answers how far that kind of record progressed), and kinds beyond
    /// [`bounds::MAX_UNPROJECTED_RECORD_KINDS`] fold into the explicit
    /// overflow marker — the envelope stays applied and retained in the
    /// window either way, so nothing is silently lost. Folded records dedupe
    /// exactly by journal position, the same exactness the retained kinds
    /// get from the map: an identical replay (a journal repair re-read) is a
    /// duplicate, never a second count.
    fn apply_unprojected(
        &mut self,
        envelope: &ObservationEnvelope,
        record_kind: &str,
    ) -> Result<ApplyOutcome, ObserveError> {
        require_run_entity(envelope)?;
        let journal = committed_journal(envelope)?;
        let kind = retained_record_kind(record_kind);
        if let Some(current) = self.unprojected.get(&kind) {
            if journal == *current {
                return Ok(ApplyOutcome::Duplicate);
            }
            if journal < *current {
                return Ok(ApplyOutcome::Stale);
            }
        }
        if !self.unprojected.contains_key(&kind)
            && self.unprojected.len() >= bounds::MAX_UNPROJECTED_RECORD_KINDS
        {
            if !self.unprojected_capped.insert(journal) {
                return Ok(ApplyOutcome::Duplicate);
            }
            return Ok(ApplyOutcome::Applied);
        }
        self.unprojected.insert(kind, journal);
        Ok(ApplyOutcome::Applied)
    }

    /// Applies a verified final-report publication under the report axis's
    /// content guard: the publisher's generation ordinals are monotone (a
    /// regrade's republication supersedes under the same run identity), an
    /// identical fact is a duplicate, an older generation is stale, and the
    /// same ordinal with a different manifest digest is an identity
    /// violation — the publisher reserves an ordinal once and refuses
    /// same-inputs/different-bytes, so a rebind is corruption and fails
    /// closed. A `Pending` or `Unavailable` axis always yields to a verified
    /// publication (the failed fetch reconciles). The publication's journal
    /// coverage rides along so the presentation can derive staleness against
    /// the latest durably closed journal generation — a lagging publication
    /// stays viewable as a verified artifact but never presents as the
    /// current final authority.
    fn apply_report_finalized(
        &mut self,
        envelope: &ObservationEnvelope,
        generation: u64,
        sha256: &str,
        covered_journal_generation: u32,
    ) -> Result<ApplyOutcome, ObserveError> {
        require_run_entity(envelope)?;
        let generation = u32::try_from(generation).map_err(|_| ObserveError::IdentityMismatch {
            reason: "the report generation ordinal exceeds the projection's bounds".to_owned(),
        })?;
        if !crate::model::report::generation::is_sha256(sha256) {
            return Err(ObserveError::IdentityMismatch {
                reason: "the report manifest digest is not a lowercase hex SHA-256".to_owned(),
            });
        }
        if let ReportStatus::Available {
            generation: current_generation,
            sha256: current_sha256,
            ..
        } = &self.final_report
        {
            if *current_generation == generation {
                if current_sha256 == sha256 {
                    return Ok(ApplyOutcome::Duplicate);
                }
                return Err(ObserveError::IdentityMismatch {
                    reason: "the same report generation ordinal republished with a different \
                             manifest digest"
                        .to_owned(),
                });
            }
            if generation < *current_generation {
                return Ok(ApplyOutcome::Stale);
            }
        }
        self.final_report = ReportStatus::Available {
            generation,
            sha256: sha256.to_owned(),
            covered_journal_generation,
        };
        Ok(ApplyOutcome::Applied)
    }

    /// The presented report axis: the established identity, unless its
    /// journal coverage lags the latest durably closed journal generation —
    /// then `Stale` (a newer lineage has not published its final report; the
    /// verified artifact stays viewable, never the current final authority).
    /// This is the normal handoff shape too: the close lands before the
    /// publication, so the axis legitimately transits pending → available on
    /// a successful publish, and a failed supersession is simply the case
    /// where that never resolves. Derivation only — the stored axis never
    /// regresses and a covering republication supersedes through the ordinary
    /// guard.
    fn presented_report(&self) -> ReportStatus {
        if let ReportStatus::Available {
            generation,
            sha256,
            covered_journal_generation,
        } = &self.final_report
            && let Some(latest) = self.latest_closed_journal_generation
            && latest > *covered_journal_generation
        {
            return ReportStatus::Stale {
                generation: *generation,
                sha256: sha256.clone(),
                covered_journal_generation: *covered_journal_generation,
                latest_journal_generation: latest,
            };
        }
        self.final_report.clone()
    }

    /// Applies a failed final-report fetch: the axis presents `Unavailable`
    /// (live rows are retained and labelled, never vanished) unless an
    /// established publication identity already exists — a failed re-fetch
    /// never erases it. An identical reason dedupes; a changed reason is the
    /// newer truth.
    fn apply_report_unavailable(
        &mut self,
        envelope: &ObservationEnvelope,
        reason: &TypedReason,
    ) -> Result<ApplyOutcome, ObserveError> {
        require_run_entity(envelope)?;
        match &self.final_report {
            ReportStatus::Available { .. } => Ok(ApplyOutcome::Stale),
            ReportStatus::Unavailable { reason: current } if current == reason => {
                Ok(ApplyOutcome::Duplicate)
            }
            _ => {
                self.final_report = ReportStatus::Unavailable {
                    reason: reason.clone(),
                };
                Ok(ApplyOutcome::Applied)
            }
        }
    }

    /// Applies a profile abort under the profile dimension's journal-position
    /// guard. The profile's not-yet-started trials derive `NotAdmitted` at
    /// snapshot time; admitted trials keep their own state.
    fn apply_profile_aborted(
        &mut self,
        envelope: &ObservationEnvelope,
        class: ProviderFailureClass,
    ) -> Result<ApplyOutcome, ObserveError> {
        let EntityId::Profile {
            endpoint_profile_id,
        } = &envelope.entity_id
        else {
            return Err(ObserveError::IdentityMismatch {
                reason: "profile_aborted requires a profile entity".to_owned(),
            });
        };
        let journal = committed_journal(envelope)?;
        if let Some((_, current)) = self.profiles_aborted.get(endpoint_profile_id) {
            if journal == *current {
                return Ok(ApplyOutcome::Duplicate);
            }
            if journal < *current {
                return Ok(ApplyOutcome::Stale);
            }
        }
        self.profiles_aborted
            .insert(endpoint_profile_id.clone(), (class, journal));
        Ok(ApplyOutcome::Applied)
    }

    /// Applies a durable trial start under the started dimension's
    /// journal-position guard. The scheduler admits one execution per
    /// repetition at a time, so an accepted start supersedes every sibling
    /// execution still in flight without a terminal or retry receipt (an
    /// interrupted trial replaced on resume); supersession is recomputed in
    /// journal order so out-of-order delivery cannot invert it.
    fn apply_trial_started(
        &mut self,
        envelope: &ObservationEnvelope,
    ) -> Result<ApplyOutcome, ObserveError> {
        let position = durable_position(envelope)?;
        let trial = self.member_trial(envelope)?;
        let repetition = self
            .repetitions
            .entry(trial.repetition.clone())
            .or_default();
        {
            let state = repetition.trials.entry(trial.trial_index).or_default();
            if let Some((current, _)) = state.started {
                if position == current {
                    return Ok(ApplyOutcome::Duplicate);
                }
                if position < current {
                    return Ok(ApplyOutcome::Stale);
                }
            }
            state.started = Some((position, envelope.observed_at_ns));
        }
        recompute_supersession(repetition);
        Ok(ApplyOutcome::Applied)
    }

    /// Applies a durable agent-stage seal under the sealed dimension's
    /// journal-position guard.
    fn apply_trial_sealed(
        &mut self,
        envelope: &ObservationEnvelope,
    ) -> Result<ApplyOutcome, ObserveError> {
        let journal = committed_journal(envelope)?;
        let trial = self.member_trial(envelope)?;
        let state = self
            .repetitions
            .entry(trial.repetition.clone())
            .or_default()
            .trials
            .entry(trial.trial_index)
            .or_default();
        if let Some((current, _)) = state.sealed {
            if journal == current {
                return Ok(ApplyOutcome::Duplicate);
            }
            if journal < current {
                return Ok(ApplyOutcome::Stale);
            }
        }
        state.sealed = Some((journal, envelope.observed_at_ns));
        Ok(ApplyOutcome::Applied)
    }

    /// Applies a terminal under the terminal dimension's journal-position
    /// guard: a later terminal — a verify-only rerun on the same trial or
    /// a regrade generation's record — replaces the running or previously
    /// terminal fact under one identity.
    fn apply_trial_terminal(
        &mut self,
        envelope: &ObservationEnvelope,
        classification: TrialClassification,
    ) -> Result<ApplyOutcome, ObserveError> {
        let position = durable_position(envelope)?;
        let trial = self.member_trial(envelope)?;
        let repetition = self
            .repetitions
            .entry(trial.repetition.clone())
            .or_default();
        {
            let state = repetition.trials.entry(trial.trial_index).or_default();
            if let Some(current) = state.terminal {
                if position == current.position {
                    return Ok(ApplyOutcome::Duplicate);
                }
                if position < current.position {
                    return Ok(ApplyOutcome::Stale);
                }
            }
            state.terminal = Some(TerminalFact {
                position,
                classification,
            });
        }
        // A terminal that lands after a later sibling admission ends its own
        // execution definitively; it is not an interrupted in-flight one.
        recompute_supersession(repetition);
        Ok(ApplyOutcome::Applied)
    }

    /// Applies an infrastructure-retry record under the retry dimension's
    /// exact per-record journal-position guard. Each accepted record
    /// increments the repetition's retry count (an additional execution under
    /// the original repetition, never an additional requested repetition);
    /// the record also ends the current execution's in-flight state via
    /// [`TrialProjection::is_active`]. A retry record is a distinct fact,
    /// not a newer value of one latest-wins dimension: a DISTINCT earlier
    /// record a drop hid and a journal repair replay restored still counts —
    /// a later same-trial retry never makes it stale — and only an
    /// identical replay dedupes.
    fn apply_trial_retry(
        &mut self,
        envelope: &ObservationEnvelope,
    ) -> Result<ApplyOutcome, ObserveError> {
        let journal = committed_journal(envelope)?;
        let trial = self.member_trial(envelope)?;
        let repetition = self
            .repetitions
            .entry(trial.repetition.clone())
            .or_default();
        {
            let state = repetition.trials.entry(trial.trial_index).or_default();
            if !state.retry.insert(journal) {
                return Ok(ApplyOutcome::Duplicate);
            }
        }
        repetition.retry_records += 1;
        recompute_supersession(repetition);
        Ok(ApplyOutcome::Applied)
    }

    /// Applies a provisional stage observation under the stage dimension's
    /// entity-revision guard.
    fn apply_trial_stage(
        &mut self,
        envelope: &ObservationEnvelope,
        stage: TrialStage,
    ) -> Result<ApplyOutcome, ObserveError> {
        let trial = self.member_trial(envelope)?;
        let revision = envelope.entity_revision;
        let state = self
            .repetitions
            .entry(trial.repetition.clone())
            .or_default()
            .trials
            .entry(trial.trial_index)
            .or_default();
        if let Some((current, _)) = state.stage {
            if revision == current {
                return Ok(ApplyOutcome::Duplicate);
            }
            if revision < current {
                return Ok(ApplyOutcome::Stale);
            }
        }
        state.stage = Some((revision, stage));
        Ok(ApplyOutcome::Applied)
    }

    /// Applies a provisional budget observation under the budget dimension's
    /// entity-revision guard.
    fn apply_trial_budget(
        &mut self,
        envelope: &ObservationEnvelope,
    ) -> Result<ApplyOutcome, ObserveError> {
        let trial = self.member_trial(envelope)?;
        let revision = envelope.entity_revision;
        let state = self
            .repetitions
            .entry(trial.repetition.clone())
            .or_default()
            .trials
            .entry(trial.trial_index)
            .or_default();
        if let Some(current) = state.budget {
            if revision == current {
                return Ok(ApplyOutcome::Duplicate);
            }
            if revision < current {
                return Ok(ApplyOutcome::Stale);
            }
        }
        state.budget = Some(revision);
        Ok(ApplyOutcome::Applied)
    }

    /// Applies one settled model call: the settled-set dimension dedupes
    /// exactly by entity revision. Only issued calls enter the token
    /// populations; usage-absent issued calls count as unknown, never
    /// zero-filled.
    fn apply_model_call_settled(
        &mut self,
        envelope: &ObservationEnvelope,
        is_issued: bool,
        usage: Option<&SettledUsage>,
    ) -> Result<ApplyOutcome, ObserveError> {
        let trial = self.member_trial(envelope)?;
        let revision = envelope.entity_revision;
        let state = self
            .repetitions
            .entry(trial.repetition.clone())
            .or_default()
            .trials
            .entry(trial.trial_index)
            .or_default();
        if !state.settled_revisions.insert(revision.0) {
            return Ok(ApplyOutcome::Duplicate);
        }
        state.settled_calls += 1;
        if is_issued {
            match usage {
                Some(usage) => {
                    state.calls_known += 1;
                    state.prompt_tokens = state.prompt_tokens.saturating_add(usage.prompt_tokens);
                    state.cached_prompt_tokens = state
                        .cached_prompt_tokens
                        .saturating_add(usage.cached_prompt_tokens);
                    state.completion_tokens = state
                        .completion_tokens
                        .saturating_add(usage.completion_tokens);
                }
                None => state.calls_unknown += 1,
            }
        }
        Ok(ApplyOutcome::Applied)
    }

    /// Resolves the trial a trial-scoped envelope describes, enforcing
    /// the seeded membership: a trial outside it — or any trial fact before
    /// the seed — is an identity violation, never a denominator inference.
    /// One span fact (session/model-call/tool start, first token,
    /// settle): guarded per (span entity, fact dimension), retained in the
    /// window for the stream, never folded into run aggregates — run-level
    /// usage folds from the trial-level settled observation only. Span
    /// payloads carry no content; previews are permissioned paged evidence.
    /// The guards are bounded: retired guards answer replays from their
    /// tombstones (see [`Projector::retire_span_guards`]).
    fn apply_span(
        &mut self,
        envelope: &ObservationEnvelope,
        dimension: &'static str,
    ) -> Result<ApplyOutcome, ObserveError> {
        let trial = match &envelope.entity_id {
            EntityId::Session { trial, .. }
            | EntityId::ModelCall { trial, .. }
            | EntityId::ToolInvocation { trial, .. } => trial.clone(),
            _ => {
                return Err(ObserveError::IdentityMismatch {
                    reason: "span payload on a non-span entity".to_owned(),
                });
            }
        };
        // Span facts belong to the seeded membership like every other
        // trial-scoped observation: before the seed the projection cannot
        // validate the span's trial and fails closed, exactly as
        // `member_trial` does for the trial-scoped facts. Emission
        // order is seed-first — the suite replays the seed before any
        // trial runs — so a pre-seed span arrives only through a lost
        // seed: a queue drop of the committed seed lets an already-queued
        // span apply ahead of the repaired seed (the repair block stamps
        // after the queued batch). The seed drop itself arms the
        // committed-loss repair whose replay restores the seed and closes
        // the window; the refused span is provisional loss, which the
        // design never reconstructs (spans are not in the journal) and
        // surfaces as typed gaps — never a membership bypass.
        match &self.membership {
            None => {
                return Err(ObserveError::IdentityMismatch {
                    reason: "span observation before the membership seed".to_owned(),
                });
            }
            Some(membership) if !membership.repetitions.contains(&trial.repetition) => {
                return Err(ObserveError::IdentityMismatch {
                    reason: "span observation for a trial outside the seeded membership".to_owned(),
                });
            }
            Some(_) => {}
        }
        let revision = envelope.entity_revision;
        if !self.span_guards.contains_key(&envelope.entity_id) {
            // A retired entity's tombstone still answers for its replayed
            // facts — duplicate or stale, never a fresh re-apply that would
            // resurrect a window-evicted span into the delta stream. Only a
            // genuinely newer fact (a dimension the projection never saw,
            // or a newer revision of one it did) revives the entity with
            // its full guard history.
            let revive = match self.retired_span_guards.get(&envelope.entity_id) {
                Some(tombstone) => match tombstone.dimensions.get(dimension) {
                    Some(current) if revision <= *current => {
                        return Ok(if revision == *current {
                            ApplyOutcome::Duplicate
                        } else {
                            ApplyOutcome::Stale
                        });
                    }
                    _ => true,
                },
                None => false,
            };
            if revive && let Some(guard) = self.retired_span_guards.remove(&envelope.entity_id) {
                // The revived entity's retirement-order entry leaves with
                // its tombstone: the order holds exactly the live
                // tombstones, so retire/revive churn over the same entities
                // can never grow it past the tombstone bound.
                if let Some(position) = self
                    .retired_span_order
                    .iter()
                    .position(|entity| *entity == envelope.entity_id)
                {
                    self.retired_span_order.remove(position);
                }
                self.span_guards.insert(envelope.entity_id.clone(), guard);
            }
        }
        let guard = self
            .span_guards
            .entry(envelope.entity_id.clone())
            .or_default();
        if let Some(current) = guard.dimensions.get(dimension)
            && revision <= *current
        {
            return Ok(if revision == *current {
                ApplyOutcome::Duplicate
            } else {
                ApplyOutcome::Stale
            });
        }
        guard.dimensions.insert(dimension, revision);
        if is_terminal_span_dimension(dimension) {
            guard.is_terminal = true;
        }
        Ok(ApplyOutcome::Applied)
    }

    /// Retires span-entity guards past [`bounds::MAX_RETAINED_SPAN_GUARDS`]
    /// down to three quarters of the bound (hysteresis keeps the sweep
    /// amortized): terminal entities whose latest applied fact left the
    /// retained window first, then the oldest by latest applied revision.
    /// Every retired guard moves to the bounded tombstones, so retirement
    /// never costs replay idempotency; tombstones past
    /// [`bounds::MAX_RETIRED_SPAN_GUARDS`] drop oldest-first and count into
    /// the explicit coverage marker the snapshot presents and the delta log
    /// delivers (coalesced, like the eviction high-water).
    fn retire_span_guards(&mut self) {
        let target = bounds::MAX_RETAINED_SPAN_GUARDS / 4 * 3;
        if self.span_guards.len() <= bounds::MAX_RETAINED_SPAN_GUARDS {
            return;
        }
        let evicted_through = self.evicted_envelopes_through.unwrap_or(0);
        let mut retirees: Vec<(u64, EntityId)> = self
            .span_guards
            .iter()
            .filter(|(_, guard)| {
                guard.is_terminal && guard.last_applied_revision <= evicted_through
            })
            .map(|(entity, guard)| (guard.last_applied_revision, entity.clone()))
            .collect();
        if self.span_guards.len() - retirees.len() > target {
            // Terminal-and-evicted retirement alone stays over the
            // hysteresis target (for example a loss-heavy suite whose spans
            // never settle): retire the oldest remaining guards by latest
            // applied revision. Tombstones keep every retired guard's
            // replay idempotency honest.
            let selected: std::collections::BTreeSet<&EntityId> =
                retirees.iter().map(|(_, entity)| entity).collect();
            let mut rest: Vec<(u64, EntityId)> = self
                .span_guards
                .iter()
                .filter(|(entity, _)| !selected.contains(entity))
                .map(|(entity, guard)| (guard.last_applied_revision, entity.clone()))
                .collect();
            rest.sort();
            let needed = self.span_guards.len() - target - retirees.len();
            retirees.extend(rest.into_iter().take(needed));
        }
        for (_, entity) in retirees {
            if let Some(guard) = self.span_guards.remove(&entity) {
                self.retired_span_order.push_back(entity.clone());
                self.retired_span_guards.insert(entity, guard);
            }
        }
        let mut dropped_any = false;
        while self.retired_span_guards.len() > bounds::MAX_RETIRED_SPAN_GUARDS {
            // The order holds exactly the live tombstones (a revival removes
            // the revived entity's entry with its tombstone), so the front
            // is always a live tombstone; the removal check still keeps the
            // loop terminating if that invariant ever broke.
            let Some(oldest) = self.retired_span_order.pop_front() else {
                break;
            };
            if self.retired_span_guards.remove(&oldest).is_some() {
                self.span_guard_tombstones_dropped += 1;
                dropped_any = true;
            }
        }
        if dropped_any {
            // The loss is durable snapshot state; also deliver it live so a
            // continuously connected delta consumer sees the horizon move.
            self.note_tombstone_horizon();
        }
    }

    fn member_trial(&self, envelope: &ObservationEnvelope) -> Result<TrialKey, ObserveError> {
        let trial =
            trial_of(&envelope.entity_id).ok_or_else(|| ObserveError::IdentityMismatch {
                reason: "trial-scoped payload on a non-trial entity".to_owned(),
            })?;
        match &self.membership {
            None => Err(ObserveError::IdentityMismatch {
                reason: "trial observation before the membership seed".to_owned(),
            }),
            Some(membership) if !membership.repetitions.contains(&trial.repetition) => {
                Err(ObserveError::IdentityMismatch {
                    reason: "observation for a trial outside the seeded membership".to_owned(),
                })
            }
            Some(_) => Ok(trial.clone()),
        }
    }

    /// The latest committed journal position projected (the snapshot's
    /// journal high-water); `None` before any committed record applies. The
    /// serving edge compares a repair-restored fact against it: a fact at or
    /// behind the high-water is a hole-fill a connected client's
    /// journal-position precedence would suppress.
    #[must_use]
    pub fn committed_frontier(&self) -> Option<JournalPosition> {
        self.latest_journal
    }

    /// The bounded span-guard retention: the hot per-entity guard
    /// population, the retired-guard tombstones, and the tombstones'
    /// retirement-order length, bounded at
    /// [`bounds::MAX_RETAINED_SPAN_GUARDS`] and
    /// [`bounds::MAX_RETIRED_SPAN_GUARDS`] respectively (the order is kept
    /// in lockstep with the live tombstones, so the third count always
    /// equals the second). A diagnostic for the serving edge and for
    /// retention probes; never a completeness signal — tombstone drops
    /// surface in the snapshot's gap markers.
    #[must_use]
    pub fn span_guard_retention(&self) -> (usize, usize, usize) {
        (
            self.span_guards.len(),
            self.retired_span_guards.len(),
            self.retired_span_order.len(),
        )
    }

    /// The current run-level summary payload: the serving edge emits this as
    /// a coalescable `run_summary_observed` envelope (at most a few per
    /// second) so continuously connected viewers see aggregates and status
    /// axes move with the stream instead of freezing at the snapshot.
    #[must_use]
    pub fn summary_payload(&self) -> ObservationPayload {
        ObservationPayload::RunSummaryObserved {
            aggregates: self.aggregates(),
            execution: self.execution(),
            admission: self.admission,
            cancellation: CancellationStatus::NotRequested,
            seal: SealStatus::NotSealed,
            release: ReleaseStatus::Unknown,
            final_report: self.presented_report(),
        }
    }

    /// The execution axis from the membership seed and the latest generation
    /// lifecycle fact.
    fn execution(&self) -> ExecutionStatus {
        if self.membership.is_none() {
            return ExecutionStatus::Preparing;
        }
        match self.generation {
            Some((_, true, _)) => ExecutionStatus::Finished,
            _ => ExecutionStatus::Running,
        }
    }

    /// Derives one repetition's state from its per-trial rollups: the latest
    /// accepted terminal across trials (durable order: journal position on
    /// a journaled route, the closure presentation's dense sequence on the
    /// journal-less one) wins unless a later durable start re-opened the
    /// repetition.
    fn repetition_state(
        &self,
        repetition: &RepetitionKey,
        projection: Option<&RepetitionProjection>,
    ) -> RepetitionState {
        let latest_terminal = projection.and_then(retained_terminal);
        let mut latest_start: Option<(DurablePosition, u32)> = None;
        if let Some(projection) = projection {
            for (index, trial) in &projection.trials {
                if let Some((started, _)) = trial.started
                    && latest_start.is_none_or(|(current, _)| started > current)
                {
                    latest_start = Some((started, *index));
                }
            }
        }
        if let Some((terminal_position, index, classification)) = latest_terminal {
            let reopened = latest_start.is_some_and(|(started, _)| started > terminal_position);
            if !reopened {
                return RepetitionState::Finished {
                    trial_index: index,
                    classification,
                    authority: match terminal_position {
                        DurablePosition::Journal(_) => Authority::CommittedLifecycle,
                        DurablePosition::Closure(_) => Authority::ClosureLifecycle,
                    },
                };
            }
        }
        if let Some((_, index)) = latest_start {
            let stage = projection
                .and_then(|state| state.trials.get(&index))
                .and_then(|trial| trial.stage)
                .map(|(_, stage)| stage);
            return RepetitionState::Active {
                trial_index: index,
                stage,
            };
        }
        if let Some((class, _)) = self.profiles_aborted.get(&repetition.endpoint_profile_id) {
            return RepetitionState::NotAdmitted { class: *class };
        }
        RepetitionState::Pending
    }

    /// Every member repetition's summary row in the stable ordering.
    fn repetition_summaries(&self) -> Vec<RepetitionSummary> {
        let Some(membership) = &self.membership else {
            return Vec::new();
        };
        membership
            .repetitions
            .iter()
            .map(|repetition| {
                let projection = self.repetitions.get(repetition);
                let state = self.repetition_state(repetition, projection);
                // The row's seal fact belongs to the trial the row names;
                // pending and not-admitted rows name no trial.
                let agent_stage_sealed_at_ns = match &state {
                    RepetitionState::Active { trial_index, .. }
                    | RepetitionState::Finished { trial_index, .. } => projection
                        .and_then(|projection| projection.trials.get(trial_index))
                        .and_then(|trial| trial.sealed)
                        .and_then(|(_, observed)| (observed > 0).then_some(observed)),
                    _ => None,
                };
                RepetitionSummary {
                    repetition: repetition.clone(),
                    state,
                    last_activity_at_ns: projection.and_then(|state| state.last_activity_at_ns),
                    settled_calls: projection
                        .and_then(|state| state.trials.iter().next_back())
                        .map_or(0, |(_, trial)| trial.settled_calls),
                    agent_stage_sealed_at_ns,
                }
            })
            .collect()
    }

    /// The currently live trials: a durable start with no terminal after
    /// it, in the stable repetition ordering.
    fn live_trials(&self) -> Vec<LiveTrialSummary> {
        let mut live = Vec::new();
        for (repetition, projection) in &self.repetitions {
            for (index, trial) in &projection.trials {
                if trial.is_active() {
                    live.push(LiveTrialSummary {
                        trial: TrialKey {
                            repetition: repetition.clone(),
                            trial_index: *index,
                        },
                        stage: trial.stage.map(|(_, stage)| stage),
                        started_at_ns: trial
                            .started
                            .and_then(|(_, observed)| (observed > 0).then_some(observed)),
                        last_activity_at_ns: trial.last_activity_at_ns,
                        settled_calls: trial.settled_calls,
                        agent_stage_sealed_at_ns: trial
                            .sealed
                            .and_then(|(_, observed)| (observed > 0).then_some(observed)),
                    });
                }
            }
        }
        live
    }

    /// The run-wide aggregates, recomputed from the per-repetition rollups
    /// over the canonical populations.
    fn aggregates(&self) -> RunAggregates {
        let mut aggregates = RunAggregates::default();
        let Some(membership) = &self.membership else {
            return aggregates;
        };
        aggregates.requested_repetitions = membership.repetitions.len() as u64;
        // pass@1 estimator populations: per score authority, per task id,
        // (passed, scored) over the latest accepted terminal per repetition.
        // The
        // authorities never pool — `harbor_reported` and `aiperf_verified`
        // each keep their own estimate — and unverified replay contributes
        // NO sample: the canonical owner (`eval-report`'s
        // `classify_verification`) rejects unverified replay as verifier
        // evidence, so it never enters an estimate population. Sorted
        // iteration keeps the floating-point summation order deterministic.
        let mut task_pass: BTreeMap<ScoreAuthority, BTreeMap<&str, (u64, u64)>> = BTreeMap::new();
        for repetition in &membership.repetitions {
            let projection = self.repetitions.get(repetition);
            // Durable summary counts use the latest accepted terminal per
            // repetition until a LATER terminal supersedes it (matching
            // `eval-scheduler`'s `final_outcomes`): a later start re-opens
            // execution on the activity axis and never deletes the retained
            // result from the summary populations.
            if let Some((_, _, classification)) = projection.and_then(retained_terminal) {
                aggregates.finished_repetitions += 1;
                match classification {
                    TrialClassification::Scored { passed, authority } => {
                        let authority = ScoreAuthority::from(authority);
                        if authority == ScoreAuthority::Unverified {
                            // No live-agent verifier established score
                            // authority: unverified replay is not verifier
                            // evidence (the canonical owner classifies it as
                            // excluded with invalid-verifier evidence) and
                            // the design bars live accuracy claims for it.
                            // It contributes NO accuracy sample — never an
                            // estimate population — and counts as excluded
                            // coverage, never as scored.
                            aggregates.excluded += 1;
                        } else {
                            aggregates.scored += 1;
                            let entry = task_pass
                                .entry(authority)
                                .or_default()
                                .entry(repetition.task_id.as_str())
                                .or_default();
                            entry.1 += 1;
                            if passed {
                                entry.0 += 1;
                            }
                        }
                    }
                    TrialClassification::Excluded { .. } => aggregates.excluded += 1,
                    TrialClassification::Unscored { .. } => aggregates.unscored += 1,
                    TrialClassification::InfrastructureFailed { .. } => {
                        aggregates.infrastructure_failed += 1;
                    }
                    TrialClassification::HarnessFault { .. } => {
                        aggregates.harness_fault += 1;
                    }
                }
            } else {
                match self.repetition_state(repetition, projection) {
                    RepetitionState::Pending => aggregates.pending_repetitions += 1,
                    RepetitionState::NotAdmitted { .. } => aggregates.not_admitted_repetitions += 1,
                    // Active executions are the activity axis; without an
                    // accepted terminal there is no durable count.
                    _ => {}
                }
            }
            if let Some(projection) = projection {
                aggregates.retry_trials += projection.retry_records;
                for trial in projection.trials.values() {
                    if trial.is_active() {
                        aggregates.active_trials += 1;
                    }
                    let usage = &mut aggregates.token_usage;
                    usage.prompt_tokens = usage.prompt_tokens.saturating_add(trial.prompt_tokens);
                    usage.cached_prompt_tokens = usage
                        .cached_prompt_tokens
                        .saturating_add(trial.cached_prompt_tokens);
                    usage.completion_tokens = usage
                        .completion_tokens
                        .saturating_add(trial.completion_tokens);
                    usage.calls_known += trial.calls_known;
                    usage.calls_unknown += trial.calls_unknown;
                }
            }
        }
        aggregates.scoring_coverage = Coverage {
            known: aggregates.scored,
            unknown: aggregates.requested_repetitions - aggregates.scored,
        };
        // Distinct tasks with scored coverage across all authorities (a
        // coverage count); each authority's estimate averages over its own
        // contributing tasks.
        let covered_tasks: BTreeSet<&str> = task_pass
            .values()
            .flat_map(|tasks| tasks.keys().copied())
            .collect();
        aggregates.tasks_with_scored_coverage = covered_tasks.len() as u64;
        // The canonical task-level pass@1 estimator within each authority:
        // the mean of per-task passed/scored fractions over the authority's
        // covered tasks. The plain estimate carries a value only when every
        // contributing terminal shares one authority; otherwise the
        // breakdown is the display source and the pooled number is never
        // shown.
        for (authority, tasks) in &task_pass {
            let sum: f64 = tasks
                .values()
                .map(|(passed, scored)| *passed as f64 / *scored as f64)
                .sum();
            aggregates
                .pass_at_1_by_authority
                .insert(*authority, sum / tasks.len() as f64);
        }
        aggregates.pass_at_1 = match aggregates.pass_at_1_by_authority.len() {
            1 => aggregates.pass_at_1_by_authority.values().next().copied(),
            _ => None,
        };
        aggregates
    }

    /// One page of repetition rows and the next page's token, when any.
    /// The next token carries `boundary` — the revision the page was minted
    /// at — so a page chain keeps its original minted boundary and never
    /// silently rebases forward.
    fn page_repetitions(
        &self,
        repetitions: &[RepetitionSummary],
        position: u64,
        page_size: usize,
        query_fingerprint: Option<&str>,
        boundary: u64,
    ) -> (Vec<RepetitionSummary>, Option<String>) {
        let position = usize::try_from(position).unwrap_or(usize::MAX);
        let page: Vec<RepetitionSummary> = repetitions
            .iter()
            .skip(position)
            .take(page_size)
            .cloned()
            .collect();
        let delivered = position.saturating_add(page.len());
        let next_cursor = if delivered < repetitions.len() {
            Some(
                CursorToken {
                    run_id: self.run.run_id.clone(),
                    observation_epoch: self.epoch,
                    revision: boundary,
                    query_fingerprint: query_fingerprint.map(str::to_owned),
                    position: Some(delivered as u64),
                }
                .encode(),
            )
        } else {
            None
        };
        (page, next_cursor)
    }
}

/// Whether an applied payload can change a repetition summary row (state,
/// activity, settled calls) or the stable repetition ordering itself. Every
/// membership, profile, and trial-scoped fact can; run-scoped facts —
/// generation lifecycle, admission, unprojected records, and streamed run
/// summaries (window-only passthrough) — never do, so they do not disturb
/// an in-flight page chain.
fn moves_repetition_rows(payload: &ObservationPayload) -> bool {
    !matches!(
        payload,
        ObservationPayload::GenerationOpened { .. }
            | ObservationPayload::GenerationClosed { .. }
            | ObservationPayload::AdmissionPaused { .. }
            | ObservationPayload::LifecycleRecordUnprojected { .. }
            | ObservationPayload::ReportFinalized { .. }
            | ObservationPayload::ReportUnavailable { .. }
            | ObservationPayload::TrialEvidencePublished { .. }
            | ObservationPayload::RunSummaryObserved { .. }
    )
}

/// The authority one payload class must carry; anything else is an identity
/// inconsistency, never a pooled fact.
fn expected_authority(payload: &ObservationPayload) -> Authority {
    match payload {
        ObservationPayload::GenerationOpened { .. }
        | ObservationPayload::TrialStarted { .. }
        | ObservationPayload::AgentStageSealed { .. }
        | ObservationPayload::TrialFinished { .. }
        | ObservationPayload::TrialRetry { .. }
        | ObservationPayload::ProfileAborted { .. }
        | ObservationPayload::GenerationClosed { .. }
        | ObservationPayload::MembershipSeeded { .. }
        | ObservationPayload::LifecycleRecordUnprojected { .. } => Authority::CommittedLifecycle,
        ObservationPayload::TrialStageChanged { .. }
        | ObservationPayload::TrialBudgetKnown { .. }
        | ObservationPayload::ModelCallSettled { .. }
        | ObservationPayload::AdmissionPaused { .. }
        | ObservationPayload::SessionStarted { .. }
        | ObservationPayload::SessionStopped { .. }
        | ObservationPayload::ModelCallStarted { .. }
        | ObservationPayload::ModelCallFirstTokenObserved { .. }
        | ObservationPayload::ToolInvocationStarted { .. }
        | ObservationPayload::ToolInvocationSettled { .. }
        | ObservationPayload::RunSummaryObserved { .. } => Authority::ProvisionalObservation,
        ObservationPayload::ReportFinalized { .. }
        | ObservationPayload::ReportUnavailable { .. }
        | ObservationPayload::TrialEvidencePublished { .. } => Authority::ValidatedArtifact,
    }
}

/// Whether a span fact dimension is its entity kind's terminal dimension
/// (the session stop or the call/tool settle): terminal dimensions are
/// exactly-once, and terminal entities' guards retire first once their
/// envelopes leave the retained window.
fn is_terminal_span_dimension(dimension: &str) -> bool {
    matches!(
        dimension,
        "session_stopped" | "call_settled" | "tool_settled"
    )
}

/// The repetition's retained durable result: the latest accepted terminal
/// across its trials in journal order (generation dominates, then the dense
/// sequence), regardless of any later re-opened execution. Durable summary
/// counts use it until a later terminal supersedes it.
fn retained_terminal(
    projection: &RepetitionProjection,
) -> Option<(DurablePosition, u32, TrialClassification)> {
    let mut latest: Option<(DurablePosition, u32, TrialClassification)> = None;
    for (index, trial) in &projection.trials {
        if let Some(terminal) = trial.terminal
            && latest.is_none_or(|(current, ..)| terminal.position > current)
        {
            latest = Some((terminal.position, *index, terminal.classification));
        }
    }
    latest
}

/// Recomputes supersession labels across a repetition's trials in journal
/// order: the latest durable start is the repetition's current execution,
/// and every other started execution without a terminal or retry receipt at
/// or after its own start was interrupted by that later admission — labelled
/// superseded, never silently dropped from the projection and never counted
/// as still in flight. Recomputed on every accepted start, terminal, and
/// retry so out-of-order delivery cannot invert the outcome.
fn recompute_supersession(repetition: &mut RepetitionProjection) {
    let latest_start = repetition
        .trials
        .values()
        .filter_map(|trial| trial.started.map(|(position, _)| position))
        .max();
    for trial in repetition.trials.values_mut() {
        trial.superseded = match (trial.started, latest_start) {
            (Some((started, _)), Some(latest)) if started < latest => {
                let ended = trial
                    .terminal
                    .is_some_and(|terminal| terminal.position >= started)
                    || match started {
                        DurablePosition::Journal(started) => {
                            trial.retry.range(started..).next().is_some()
                        }
                        // The journal-less route admits no retry records.
                        DurablePosition::Closure(_) => false,
                    };
                (!ended).then_some(latest)
            }
            _ => None,
        };
    }
}

/// The retained key for one unprojected record kind: kinds over
/// [`bounds::MAX_UNPROJECTED_KIND_CHARS`] are retained truncated with the
/// explicit truncation marker, so accepted metadata alone can never carry a
/// snapshot body over [`bounds::MAX_SNAPSHOT_BYTES`].
fn retained_record_kind(record_kind: &str) -> String {
    if record_kind.chars().count() <= bounds::MAX_UNPROJECTED_KIND_CHARS {
        record_kind.to_owned()
    } else {
        let mut kept: String = record_kind
            .chars()
            .take(bounds::MAX_UNPROJECTED_KIND_CHARS)
            .collect();
        kept.push('…');
        kept
    }
}

/// The trial a trial-scoped entity belongs to.
fn trial_of(entity: &EntityId) -> Option<&TrialKey> {
    match entity {
        EntityId::Trial { trial }
        | EntityId::Session { trial, .. }
        | EntityId::ModelCall { trial, .. }
        | EntityId::ToolInvocation { trial, .. }
        | EntityId::Verification { trial, .. } => Some(trial),
        EntityId::Run | EntityId::Profile { .. } | EntityId::Repetition { .. } => None,
    }
}

/// A run-scoped payload's entity check.
fn require_run_entity(envelope: &ObservationEnvelope) -> Result<(), ObserveError> {
    if matches!(envelope.entity_id, EntityId::Run) {
        Ok(())
    } else {
        Err(ObserveError::IdentityMismatch {
            reason: "run-scoped payload on a non-run entity".to_owned(),
        })
    }
}

/// A committed observation's journal position; absent positions fail closed
/// (the synthesized membership seed is the only journal-less committed
/// payload and never reaches this helper).
fn committed_journal(envelope: &ObservationEnvelope) -> Result<JournalPosition, ObserveError> {
    envelope
        .journal
        .ok_or_else(|| ObserveError::IdentityMismatch {
            reason: "committed observation without a journal position".to_owned(),
        })
}

/// A durable lifecycle fact's guard position: the journal position under
/// `CommittedLifecycle` (absent positions fail closed; the synthesized
/// membership seed is the only journal-less committed payload and never
/// reaches this helper), or the presentation's own entity revision under
/// `ClosureLifecycle` — the journal-less direct-terminal route's validated
/// admission/terminal/close sequence. A closure fact NAMING a journal
/// position fails closed (it contradicts its own authority), and a
/// provisional or validated-artifact fact never takes this guard.
fn durable_position(envelope: &ObservationEnvelope) -> Result<DurablePosition, ObserveError> {
    match envelope.authority {
        Authority::CommittedLifecycle => Ok(DurablePosition::Journal(committed_journal(envelope)?)),
        Authority::ClosureLifecycle => {
            if envelope.journal.is_some() {
                return Err(ObserveError::IdentityMismatch {
                    reason: "a closure-backed lifecycle fact names no journal position".to_owned(),
                });
            }
            Ok(DurablePosition::Closure(envelope.entity_revision))
        }
        Authority::ProvisionalObservation | Authority::ValidatedArtifact => {
            Err(ObserveError::IdentityMismatch {
                reason: "a non-lifecycle authority reached the durable lifecycle guard".to_owned(),
            })
        }
    }
}

/// Advances a last-activity timestamp; the unstamped zero sentinel and
/// non-advancing times never move it.
fn advance_activity(current: &mut Option<i64>, observed_at_ns: i64) {
    if observed_at_ns > 0 && current.is_none_or(|kept| observed_at_ns > kept) {
        *current = Some(observed_at_ns);
    }
}

/// Clamps a requested repetition page size to `1..=MAX_REPETITION_PAGE`.
fn clamp_page(page_size: usize) -> usize {
    page_size.clamp(1, MAX_REPETITION_PAGE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::observe::capability::ReasonCode;
    use crate::model::observe::identity::StreamSequence;

    /// A fixed projector clock for the report-axis guard tests.
    struct FixedClock;

    impl ProjectorClock for FixedClock {
        fn now_ns(&self) -> i64 {
            1
        }
    }

    fn projector() -> Projector {
        Projector::new(
            RunIdentity {
                run_id: "run-report-axis".to_owned(),
                deployment: None,
            },
            ObservationEpoch(0),
            CapabilityMap::default(),
            Arc::new(FixedClock),
        )
        .expect("the test run identity satisfies the bounds")
    }

    /// One run-scoped validated-artifact envelope over `payload`.
    fn publication(seq: u64, payload: ObservationPayload) -> ObservationEnvelope {
        ObservationEnvelope {
            schema: crate::model::observe::schema::OBSERVE_SCHEMA.to_owned(),
            run_id: "run-report-axis".to_owned(),
            observation_epoch: ObservationEpoch(0),
            stream_sequence: StreamSequence(seq),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(seq),
            authority: Authority::ValidatedArtifact,
            observed_at_ns: 1,
            producer: None,
            journal: None,
            payload,
        }
    }

    fn finalized(generation: u64, sha256: &str) -> ObservationPayload {
        finalized_covering(generation, sha256, 0)
    }

    fn finalized_covering(
        generation: u64,
        sha256: &str,
        covered_journal_generation: u32,
    ) -> ObservationPayload {
        ObservationPayload::ReportFinalized {
            generation,
            sha256: sha256.to_owned(),
            covered_journal_generation,
        }
    }

    fn unavailable(detail: &str) -> ObservationPayload {
        ObservationPayload::ReportUnavailable {
            reason: TypedReason::new(ReasonCode::Other, Some(detail)),
        }
    }

    #[test]
    fn a_verified_publication_flips_pending_to_available_on_snapshot_and_summary() {
        let mut projector = projector();
        assert_eq!(
            projector.snapshot().final_report,
            ReportStatus::Pending,
            "the axis starts pending"
        );
        let outcome = projector
            .apply(&publication(0, finalized(3, &"a".repeat(64))))
            .expect("the publication applies");
        assert_eq!(outcome, ApplyOutcome::Applied);
        let expected = ReportStatus::Available {
            generation: 3,
            sha256: "a".repeat(64),
            covered_journal_generation: 0,
        };
        assert_eq!(projector.snapshot().final_report, expected);
        assert_eq!(
            projector.final_report(),
            &expected,
            "the serving edge reads the same axis"
        );
        let ObservationPayload::RunSummaryObserved { final_report, .. } =
            projector.summary_payload()
        else {
            panic!("the summary payload is a run summary");
        };
        assert_eq!(
            final_report, expected,
            "the streamed summary carries the flip to connected viewers"
        );
    }

    /// One run-scoped committed-lifecycle generation fact (opened or closed)
    /// at `generation`.
    fn generation_fact(seq: u64, generation: u32, closed: bool) -> ObservationEnvelope {
        ObservationEnvelope {
            schema: crate::model::observe::schema::OBSERVE_SCHEMA.to_owned(),
            run_id: "run-report-axis".to_owned(),
            observation_epoch: ObservationEpoch(0),
            stream_sequence: StreamSequence(seq),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(seq),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 1,
            producer: None,
            journal: Some(JournalPosition { generation, seq }),
            payload: if closed {
                ObservationPayload::GenerationClosed { complete: true }
            } else {
                ObservationPayload::GenerationOpened {
                    generation,
                    plan_digest: "b".repeat(64),
                    comparability_key: "key".to_owned(),
                    aiperf: "aiperf test".to_owned(),
                }
            },
        }
    }

    #[test]
    fn a_lagging_publication_presents_stale_and_a_covering_republication_resolves() {
        let mut projector = projector();
        // Gen 0 closes and its publication covers journal generation 0: the
        // axis is the current final report.
        projector
            .apply(&generation_fact(0, 0, true))
            .expect("the close applies");
        projector
            .apply(&publication(1, finalized_covering(0, &"a".repeat(64), 0)))
            .expect("the publication applies");
        let available = ReportStatus::Available {
            generation: 0,
            sha256: "a".repeat(64),
            covered_journal_generation: 0,
        };
        assert_eq!(
            projector.snapshot().final_report,
            available,
            "coverage matching the latest close presents current"
        );
        // The regrade's journal generation closes while its report has NOT
        // published (the normal handoff gap — or a failed republication):
        // the established publication lags the closed lineage and presents
        // Stale. The stored axis keeps the identity (the ordinal guard is
        // unaffected); the verified artifact stays viewable, never the
        // current final authority.
        projector
            .apply(&generation_fact(2, 1, true))
            .expect("the newer close applies");
        let stale = ReportStatus::Stale {
            generation: 0,
            sha256: "a".repeat(64),
            covered_journal_generation: 0,
            latest_journal_generation: 1,
        };
        assert_eq!(projector.snapshot().final_report, stale);
        assert_eq!(
            projector.final_report(),
            &available,
            "the stored axis never regresses under the presentation"
        );
        let ObservationPayload::RunSummaryObserved { final_report, .. } =
            projector.summary_payload()
        else {
            panic!("the summary payload is a run summary");
        };
        assert_eq!(
            final_report, stale,
            "the streamed summary presents the stale derivation"
        );
        // A failed fetch never erases the established identity, stale or not.
        assert_eq!(
            projector
                .apply(&publication(3, unavailable("read back failed")))
                .expect("accepted"),
            ApplyOutcome::Stale,
        );
        assert_eq!(projector.snapshot().final_report, stale);
        // The covering republication supersedes and resolves the staleness.
        projector
            .apply(&publication(4, finalized_covering(1, &"c".repeat(64), 1)))
            .expect("the covering publication applies");
        assert_eq!(
            projector.snapshot().final_report,
            ReportStatus::Available {
                generation: 1,
                sha256: "c".repeat(64),
                covered_journal_generation: 1,
            },
        );
        // An OPENED-but-unclosed newer generation is not yet a durably closed
        // lineage: the axis stays current.
        projector
            .apply(&generation_fact(5, 2, false))
            .expect("the open applies");
        assert!(
            matches!(
                projector.snapshot().final_report,
                ReportStatus::Available { .. }
            ),
            "an unclosed generation never stales the axis"
        );
    }

    #[test]
    fn publication_guard_dedupes_supersedes_and_refuses_rebinds() {
        let mut projector = projector();
        assert_eq!(
            projector
                .apply(&publication(0, finalized(3, &"a".repeat(64))))
                .expect("applies"),
            ApplyOutcome::Applied
        );
        assert_eq!(
            projector
                .apply(&publication(1, finalized(3, &"a".repeat(64))))
                .expect("an identical fact is accepted"),
            ApplyOutcome::Duplicate,
            "an identical publication dedupes"
        );
        assert_eq!(
            projector
                .apply(&publication(2, finalized(2, &"b".repeat(64))))
                .expect("an older ordinal is accepted"),
            ApplyOutcome::Stale,
            "an older generation never regresses the axis"
        );
        assert!(
            matches!(
                projector.apply(&publication(3, finalized(3, &"c".repeat(64)))),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "the same ordinal with a different manifest digest fails closed"
        );
        assert_eq!(
            projector
                .apply(&publication(4, finalized(3, &"a".repeat(64))))
                .expect("the established identity survives the refusal"),
            ApplyOutcome::Duplicate,
            "the retained identity is unchanged"
        );
        // A regrade's republication supersedes under the same run identity.
        assert_eq!(
            projector
                .apply(&publication(5, finalized(4, &"d".repeat(64))))
                .expect("a newer generation applies"),
            ApplyOutcome::Applied
        );
        assert_eq!(
            projector.final_report(),
            &ReportStatus::Available {
                generation: 4,
                sha256: "d".repeat(64),
                covered_journal_generation: 0,
            }
        );
    }

    #[test]
    fn malformed_publication_facts_fail_closed() {
        let mut projector = projector();
        assert!(
            matches!(
                projector.apply(&publication(0, finalized(0, "not-a-digest"))),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "a non-hex digest refuses"
        );
        assert!(
            matches!(
                projector.apply(&publication(
                    1,
                    finalized(u64::from(u32::MAX) + 1, &"a".repeat(64))
                )),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "a generation ordinal past the projection's bounds refuses"
        );
        assert_eq!(
            projector.final_report(),
            &ReportStatus::Pending,
            "refusals never move the axis"
        );
        // The authority gate: a publication fact under a foreign authority
        // class is an identity inconsistency.
        let mut foreign = publication(2, finalized(0, &"a".repeat(64)));
        foreign.authority = Authority::CommittedLifecycle;
        assert!(
            matches!(
                projector.apply(&foreign),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "the authority class must match the fact class"
        );

        // The entity gate: the report axis is run-scoped.
        let mut scoped = publication(3, finalized(0, &"a".repeat(64)));
        scoped.entity_id = EntityId::Trial {
            trial: crate::model::wire::trial::identity::TrialKey {
                repetition: crate::model::wire::trial::identity::RepetitionKey {
                    endpoint_profile_id: "p".to_owned(),
                    task_id: "t".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
        };
        assert!(
            matches!(
                projector.apply(&scoped),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "a report fact on a non-run entity refuses"
        );
    }

    /// The publication's reference maps survive the wire: the envelope is
    /// internally tagged, whose content buffering does not coerce integer
    /// map keys, so the generation-keyed maps round-trip through their
    /// decimal-string codec (the detached edge decodes pushed envelopes
    /// from JSON, unlike the local edge's in-process apply).
    #[test]
    fn an_evidence_publication_round_trips_through_the_wire() {
        let mut envelope = publication(
            7,
            ObservationPayload::TrialEvidencePublished {
                evidence_refs: crate::model::observe::payload::EvidenceRefs {
                    trajectory: Some("ev1.trajectory".to_owned()),
                    verification: [(2_u32, "ev1.verify-2".to_owned())].into_iter().collect(),
                    verify_stdout: [(0_u32, "ev1.stdout-0".to_owned())].into_iter().collect(),
                    verify_stderr: [(1_u32, "ev1.stderr-1".to_owned())].into_iter().collect(),
                    trajectory_payloads: [("3:output".to_owned(), "ev1.payload".to_owned())]
                        .into_iter()
                        .collect(),
                    ..Default::default()
                },
            },
        );
        envelope.entity_id = EntityId::Trial {
            trial: crate::model::wire::trial::identity::TrialKey {
                repetition: crate::model::wire::trial::identity::RepetitionKey {
                    endpoint_profile_id: "p".to_owned(),
                    task_id: "t".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
        };
        let encoded = envelope.encode().expect("the envelope encodes");
        let decoded = ObservationEnvelope::decode(encoded.as_bytes()).expect("and decodes intact");
        let ObservationPayload::TrialEvidencePublished { evidence_refs } = decoded.payload else {
            panic!("the payload kind survives")
        };
        assert_eq!(
            evidence_refs.verification.get(&2).map(String::as_str),
            Some("ev1.verify-2")
        );
        assert_eq!(
            evidence_refs.verify_stdout.get(&0).map(String::as_str),
            Some("ev1.stdout-0")
        );
        assert_eq!(
            evidence_refs.verify_stderr.get(&1).map(String::as_str),
            Some("ev1.stderr-1")
        );
        assert_eq!(
            evidence_refs
                .trajectory_payloads
                .get("3:output")
                .map(String::as_str),
            Some("ev1.payload")
        );

        // A non-decimal generation key refuses closed at decode.
        let tampered = encoded.replacen("\"2\":\"ev1.verify-2\"", "\"x\":\"ev1.verify-2\"", 1);
        assert!(
            ObservationEnvelope::decode(tampered.as_bytes()).is_err(),
            "a non-decimal generation key refuses at decode"
        );
    }

    /// The serving edge's trial evidence publication is a window-only
    /// passthrough: it applies so delta replay and the live stream carry it,
    /// but it never reduces into projection state, and a non-trial entity
    /// or a foreign authority class fails closed.
    #[test]
    fn an_evidence_publication_is_window_only_and_trial_scoped() {
        let trial = || EntityId::Trial {
            trial: crate::model::wire::trial::identity::TrialKey {
                repetition: crate::model::wire::trial::identity::RepetitionKey {
                    endpoint_profile_id: "p".to_owned(),
                    task_id: "t".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
        };
        let refs = || crate::model::observe::payload::EvidenceRefs {
            trajectory: Some("ev1.abc".to_owned()),
            ..Default::default()
        };
        let mut envelope = publication(
            0,
            ObservationPayload::TrialEvidencePublished {
                evidence_refs: refs(),
            },
        );
        envelope.entity_id = trial();

        let mut projector = projector();
        assert_eq!(
            projector.apply(&envelope).expect("the publication applies"),
            ApplyOutcome::Applied
        );
        // Nothing reduces into projection state: the aggregates and axes are
        // unmoved and the snapshot carries no evidence-reference state.
        let snapshot = projector.snapshot();
        assert_eq!(snapshot.aggregates.finished_repetitions, 0);
        assert_eq!(snapshot.final_report, ReportStatus::Pending);
        assert!(snapshot.repetitions.is_empty());

        // The entity gate: the publication is trial-scoped (the
        // `publication` helper builds a run-scoped envelope).
        let run_scoped = publication(
            1,
            ObservationPayload::TrialEvidencePublished {
                evidence_refs: refs(),
            },
        );
        assert!(
            matches!(
                projector.apply(&run_scoped),
                Err(ObserveError::IdentityMismatch { .. }),
            ),
            "a publication on the run entity refuses"
        );
        // The authority gate: a publication under a foreign authority class
        // is an identity inconsistency.
        let mut foreign = publication(
            2,
            ObservationPayload::TrialEvidencePublished {
                evidence_refs: refs(),
            },
        );
        foreign.entity_id = trial();
        foreign.authority = Authority::CommittedLifecycle;
        assert!(
            matches!(
                projector.apply(&foreign),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "the authority class must match the fact class"
        );
    }

    #[test]
    fn a_failed_fetch_never_erases_an_established_identity_and_reconciles() {
        let mut projector = projector();
        // Pending -> Unavailable: a failed fetch is real news.
        assert_eq!(
            projector
                .apply(&publication(0, unavailable("fetch one")))
                .expect("applies"),
            ApplyOutcome::Applied
        );
        assert!(matches!(
            projector.final_report(),
            ReportStatus::Unavailable { .. }
        ));
        // The identical failure dedupes; a changed failure reason is newer.
        assert_eq!(
            projector
                .apply(&publication(1, unavailable("fetch one")))
                .expect("accepted"),
            ApplyOutcome::Duplicate
        );
        assert_eq!(
            projector
                .apply(&publication(2, unavailable("fetch two")))
                .expect("accepted"),
            ApplyOutcome::Applied
        );
        // A verified publication reconciles the failure.
        assert_eq!(
            projector
                .apply(&publication(3, finalized(0, &"a".repeat(64))))
                .expect("the reconciliation applies"),
            ApplyOutcome::Applied
        );
        assert!(matches!(
            projector.final_report(),
            ReportStatus::Available { .. }
        ));
        // A later failed fetch never erases the established identity.
        assert_eq!(
            projector
                .apply(&publication(4, unavailable("fetch three")))
                .expect("accepted"),
            ApplyOutcome::Stale
        );
        assert!(matches!(
            projector.final_report(),
            ReportStatus::Available { .. }
        ));
    }

    /// A closure-mode projector: the journal-less route's map advertises the
    /// closure-lifecycle capability as available, which binds the projector's
    /// durable-lifecycle mode to closure at construction.
    fn closure_projector() -> Projector {
        let mut capabilities = CapabilityMap::default();
        capabilities.set(
            crate::model::observe::capability::Capability::ClosureLifecycle,
            crate::model::observe::capability::CapabilityStatus::Available,
        );
        Projector::new(
            RunIdentity {
                run_id: "run-report-axis".to_owned(),
                deployment: None,
            },
            ObservationEpoch(0),
            capabilities,
            Arc::new(FixedClock),
        )
        .expect("the test run identity satisfies the bounds")
    }

    /// A closure-authority envelope at the dense sequence position `seq`:
    /// the journal-less direct-terminal route's durable lifecycle facts
    /// carry no journal position, ever.
    fn closure_fact(
        seq: u64,
        entity: EntityId,
        payload: ObservationPayload,
    ) -> ObservationEnvelope {
        ObservationEnvelope {
            schema: crate::model::observe::schema::OBSERVE_SCHEMA.to_owned(),
            run_id: "run-report-axis".to_owned(),
            observation_epoch: ObservationEpoch(0),
            stream_sequence: StreamSequence(seq),
            entity_id: entity,
            entity_revision: EntityRevision(seq),
            authority: Authority::ClosureLifecycle,
            observed_at_ns: 1,
            producer: None,
            journal: None,
            payload,
        }
    }

    fn seeded_membership(
        repetition: crate::model::wire::trial::identity::RepetitionKey,
    ) -> ObservationEnvelope {
        ObservationEnvelope {
            schema: crate::model::observe::schema::OBSERVE_SCHEMA.to_owned(),
            run_id: "run-report-axis".to_owned(),
            observation_epoch: ObservationEpoch(0),
            stream_sequence: StreamSequence(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(0),
            // The membership seed is the documented journal-less committed
            // exception: synthesized from the admitted plan, positionless.
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 1,
            producer: None,
            journal: None,
            payload: ObservationPayload::MembershipSeeded {
                repetitions: vec![repetition],
                concurrency: 1,
            },
        }
    }

    fn trial_entity(repetition: &crate::model::wire::trial::identity::RepetitionKey) -> EntityId {
        EntityId::Trial {
            trial: crate::model::wire::trial::identity::TrialKey {
                repetition: repetition.clone(),
                trial_index: 0,
            },
        }
    }

    /// The journal-less direct-terminal route's durable lifecycle: the
    /// admission, terminal and close carry the closure authority with NO
    /// journal position, order under the presentation's own dense
    /// entity-revision sequence, and never move the journal high-water
    /// (none exists on the route). The repetition's finished state names the
    /// closure authority, never a journal's.
    #[test]
    fn closure_lifecycle_facts_apply_under_their_own_ordering_without_a_journal() {
        use crate::model::wire::trial::identity::RepetitionKey;
        use crate::model::wire::trial::identity::RunRelativePath;
        let repetition = RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 0,
        };
        let mut projector = closure_projector();
        projector
            .apply(&seeded_membership(repetition.clone()))
            .expect("the seed applies");
        // The admission (trial directory admission on the route).
        assert_eq!(
            projector
                .apply(&closure_fact(
                    0,
                    trial_entity(&repetition),
                    ObservationPayload::TrialStarted { verify_only: false },
                ))
                .expect("the admission applies"),
            ApplyOutcome::Applied
        );
        let snapshot = projector.snapshot();
        assert!(
            snapshot.journal.is_none(),
            "no journal position is ever claimed: {snapshot:?}"
        );
        assert!(matches!(
            snapshot.repetitions[0].state,
            crate::model::observe::snapshot::RepetitionState::Active { .. }
        ));
        // The terminal follows (dense order), then the close.
        assert_eq!(
            projector
                .apply(&closure_fact(
                    1,
                    trial_entity(&repetition),
                    ObservationPayload::TrialFinished {
                        classification:
                            crate::model::report::classification::TrialClassification::Scored {
                                passed: true,
                                authority:
                                    crate::model::report::vocabulary::Authority::AiperfVerified,
                            },
                        reward: Some(1.0),
                        record: RunRelativePath::new("trials/p/t/rep-0/trial-0/trial.json")
                            .expect("a valid run-relative path"),
                        trajectory_sha256: None,
                        stop: None,
                        frozen_patch: false,
                        session_retire_errors: 0,
                    },
                ))
                .expect("the terminal applies"),
            ApplyOutcome::Applied
        );
        assert_eq!(
            projector
                .apply(&closure_fact(
                    2,
                    EntityId::Run,
                    ObservationPayload::GenerationClosed { complete: true },
                ))
                .expect("the close applies"),
            ApplyOutcome::Applied
        );
        let snapshot = projector.snapshot();
        assert!(matches!(
            snapshot.repetitions[0].state,
            crate::model::observe::snapshot::RepetitionState::Finished {
                authority: Authority::ClosureLifecycle,
                ..
            }
        ));
        assert_eq!(snapshot.latest_generation_complete, Some(true));
        assert!(snapshot.journal.is_none());
        assert_eq!(snapshot.execution, ExecutionStatus::Finished);
        // The exact redelivery dedupes under the dense-sequence guard.
        assert_eq!(
            projector
                .apply(&closure_fact(
                    1,
                    trial_entity(&repetition),
                    ObservationPayload::TrialFinished {
                        classification:
                            crate::model::report::classification::TrialClassification::Scored {
                                passed: false,
                                authority:
                                    crate::model::report::vocabulary::Authority::AiperfVerified,
                            },
                        reward: Some(0.0),
                        record: RunRelativePath::new("trials/p/t/rep-0/trial-0/trial.json")
                            .expect("a valid run-relative path"),
                        trajectory_sha256: None,
                        stop: None,
                        frozen_patch: false,
                        session_retire_errors: 0,
                    },
                ))
                .expect("the identical-position redelivery is accepted"),
            ApplyOutcome::Duplicate
        );
    }

    /// The closure authority's contract edges: a closure fact NAMING a
    /// journal position contradicts itself and fails closed, and the closure
    /// authority never stands in for the provisional or plan-seeded classes.
    #[test]
    fn closure_lifecycle_facts_fail_closed_on_a_journal_position_or_foreign_kind() {
        use crate::model::wire::trial::identity::RepetitionKey;
        use crate::model::wire::trial::identity::RunRelativePath;
        let repetition = RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 0,
        };
        let mut projector = closure_projector();
        projector
            .apply(&seeded_membership(repetition.clone()))
            .expect("the seed applies");
        // A closure fact carrying a journal position: self-contradictory.
        let mut positioned = closure_fact(
            1,
            trial_entity(&repetition),
            ObservationPayload::TrialFinished {
                classification: crate::model::report::classification::TrialClassification::Scored {
                    passed: true,
                    authority: crate::model::report::vocabulary::Authority::AiperfVerified,
                },
                reward: Some(1.0),
                record: RunRelativePath::new("trials/p/t/rep-0/trial-0/trial.json")
                    .expect("a valid run-relative path"),
                trajectory_sha256: None,
                stop: None,
                frozen_patch: false,
                session_retire_errors: 0,
            },
        );
        positioned.journal = Some(JournalPosition {
            generation: 0,
            seq: 0,
        });
        assert!(
            matches!(
                projector.apply(&positioned),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "a closure fact never names a journal position"
        );
        // The closure authority on the membership seed (a plan-sourced fact,
        // not a closure-derived one) fails the authority gate.
        let foreign = closure_fact(
            2,
            EntityId::Run,
            ObservationPayload::MembershipSeeded {
                repetitions: vec![repetition.clone()],
                concurrency: 1,
            },
        );
        assert!(
            matches!(
                projector.apply(&foreign),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "the closure authority never carries the membership seed"
        );
        // And on a provisional kind.
        let provisional = closure_fact(
            3,
            trial_entity(&repetition),
            ObservationPayload::TrialStageChanged {
                stage: crate::model::wire::trial::stage::TrialStage::Agent,
            },
        );
        assert!(
            matches!(
                projector.apply(&provisional),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "the closure authority never carries a provisional fact"
        );
        // The projection is untouched by the refusals.
        assert!(matches!(
            projector.snapshot().repetitions[0].state,
            crate::model::observe::snapshot::RepetitionState::Pending
        ));
    }

    /// A journaled envelope at `seq` under committed lifecycle (the suite
    /// route's durable lifecycle).
    fn journal_fact(
        seq: u64,
        entity: EntityId,
        payload: ObservationPayload,
    ) -> ObservationEnvelope {
        ObservationEnvelope {
            schema: crate::model::observe::schema::OBSERVE_SCHEMA.to_owned(),
            run_id: "run-report-axis".to_owned(),
            observation_epoch: ObservationEpoch(0),
            stream_sequence: StreamSequence(seq),
            entity_id: entity,
            entity_revision: EntityRevision(seq),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 1,
            producer: None,
            journal: Some(JournalPosition { generation: 0, seq }),
            payload,
        }
    }

    /// The authorities are never pooled: a journal-mode projector (suite,
    /// detached, retained suite — anything not advertising the closure
    /// capability) refuses closure-authority lifecycle facts before any
    /// mutation, so a pushed closure fact can never supersede a legitimate
    /// journal terminal.
    #[test]
    fn a_journal_mode_projector_refuses_closure_lifecycle_facts_before_mutation() {
        use crate::model::wire::trial::identity::RepetitionKey;
        use crate::model::wire::trial::identity::RunRelativePath;
        let repetition = RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 0,
        };
        let mut projector = projector();
        projector
            .apply(&seeded_membership(repetition.clone()))
            .expect("the seed applies");
        // A journaled admission applies; a closure terminal is refused; the
        // repetition stays active (the refusal never mutated the projection).
        projector
            .apply(&journal_fact(
                1,
                trial_entity(&repetition),
                ObservationPayload::TrialStarted { verify_only: false },
            ))
            .expect("the journaled admission applies");
        let closure_terminal = closure_fact(
            2,
            trial_entity(&repetition),
            ObservationPayload::TrialFinished {
                classification: crate::model::report::classification::TrialClassification::Scored {
                    passed: true,
                    authority: crate::model::report::vocabulary::Authority::AiperfVerified,
                },
                reward: Some(1.0),
                record: RunRelativePath::new("trials/p/t/rep-0/trial-0/trial.json")
                    .expect("a valid run-relative path"),
                trajectory_sha256: None,
                stop: None,
                frozen_patch: false,
                session_retire_errors: 0,
            },
        );
        assert!(
            matches!(
                projector.apply(&closure_terminal),
                Err(ObserveError::IdentityMismatch { .. })
            ),
            "a closure fact never lands on a journaled projector"
        );
        assert!(matches!(
            projector.snapshot().repetitions[0].state,
            crate::model::observe::snapshot::RepetitionState::Active { .. }
        ));
        assert!(
            projector
                .snapshot()
                .journal
                .is_some_and(|position| position.seq == 1)
        );
        // A journaled terminal still applies after the refused closure fact.
        projector
            .apply(&journal_fact(
                3,
                trial_entity(&repetition),
                ObservationPayload::TrialFinished {
                    classification:
                        crate::model::report::classification::TrialClassification::Scored {
                            passed: true,
                            authority: crate::model::report::vocabulary::Authority::AiperfVerified,
                        },
                    reward: Some(1.0),
                    record: RunRelativePath::new("trials/p/t/rep-0/trial-0/trial.json")
                        .expect("a valid run-relative path"),
                    trajectory_sha256: None,
                    stop: None,
                    frozen_patch: false,
                    session_retire_errors: 0,
                },
            ))
            .expect("the journaled terminal applies");
        // And a closure close is refused even after a journaled close.
        projector
            .apply(&journal_fact(
                4,
                EntityId::Run,
                ObservationPayload::GenerationClosed { complete: true },
            ))
            .expect("the journaled close applies");
        let closure_close = closure_fact(
            5,
            EntityId::Run,
            ObservationPayload::GenerationClosed { complete: false },
        );
        assert!(matches!(
            projector.apply(&closure_close),
            Err(ObserveError::IdentityMismatch { .. })
        ));
        assert_eq!(
            projector.snapshot().latest_generation_complete,
            Some(true),
            "the refused closure close never regressed the generation"
        );
    }

    /// The closure mode binds too: a closure projector refuses journal
    /// lifecycle facts before any mutation.
    #[test]
    fn a_closure_mode_projector_refuses_journal_lifecycle_facts() {
        use crate::model::wire::trial::identity::RepetitionKey;
        let repetition = RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 0,
        };
        let mut projector = closure_projector();
        projector
            .apply(&seeded_membership(repetition.clone()))
            .expect("the seed applies");
        projector
            .apply(&closure_fact(
                1,
                trial_entity(&repetition),
                ObservationPayload::TrialStarted { verify_only: false },
            ))
            .expect("the closure admission applies");
        // A journaled start (committed lifecycle) is refused on the
        // closure-mode projector.
        let journaled = journal_fact(
            2,
            trial_entity(&repetition),
            ObservationPayload::TrialStarted { verify_only: true },
        );
        assert!(matches!(
            projector.apply(&journaled),
            Err(ObserveError::IdentityMismatch { .. })
        ));
        assert!(matches!(
            projector.snapshot().repetitions[0].state,
            crate::model::observe::snapshot::RepetitionState::Active { trial_index: 0, .. }
        ));
        assert!(projector.snapshot().journal.is_none());
    }

    /// The closure mode admits only the positionless membership seed plus
    /// the closure-authority lifecycle kinds: a journal-backed generation
    /// open is refused before any mutation — the generation axis AND the
    /// journal high-water stay untouched (no journal exists on the route).
    /// The journal-mode direction refuses a closure-authority open the same
    /// way.
    #[test]
    fn a_closure_projector_admits_no_journal_lifecycle_record() {
        use crate::model::wire::trial::identity::RepetitionKey;
        let repetition = RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 0,
        };
        let mut closure_proj = closure_projector();
        closure_proj
            .apply(&seeded_membership(repetition.clone()))
            .expect("the seed applies");
        closure_proj
            .apply(&closure_fact(
                1,
                trial_entity(&repetition),
                ObservationPayload::TrialStarted { verify_only: false },
            ))
            .expect("the closure admission applies");
        // A journal-backed generation open on the closure projector:
        // refused — it would otherwise store a journal position and move the
        // journal high-water on a route with no journal.
        let opened = journal_fact(
            2,
            EntityId::Run,
            ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "b".repeat(64),
                comparability_key: "key".to_owned(),
                aiperf: "aiperf test".to_owned(),
            },
        );
        assert!(matches!(
            closure_proj.apply(&opened),
            Err(ObserveError::IdentityMismatch { .. })
        ));
        let snapshot = closure_proj.snapshot();
        assert!(
            snapshot.journal.is_none(),
            "the refused open never moved the journal high-water"
        );
        assert!(
            matches!(
                snapshot.repetitions[0].state,
                crate::model::observe::snapshot::RepetitionState::Active { .. }
            ),
            "the admission stands; the refused open mutated nothing"
        );
        // The closure close still applies afterwards (the sequence was
        // never touched by the refusal).
        closure_proj
            .apply(&closure_fact(
                3,
                EntityId::Run,
                ObservationPayload::GenerationClosed { complete: true },
            ))
            .expect("the closure close applies");
        assert_eq!(snapshot.execution, ExecutionStatus::Running);
        assert_eq!(
            closure_proj.snapshot().latest_generation_complete,
            Some(true)
        );

        // The journal-mode direction refuses a closure-authority open.
        let mut journal_projector = projector();
        journal_projector
            .apply(&seeded_membership(repetition.clone()))
            .expect("the seed applies");
        let closure_open = closure_fact(
            1,
            EntityId::Run,
            ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "b".repeat(64),
                comparability_key: "key".to_owned(),
                aiperf: "aiperf test".to_owned(),
            },
        );
        assert!(matches!(
            journal_projector.apply(&closure_open),
            Err(ObserveError::IdentityMismatch { .. })
        ));
        assert!(journal_projector.snapshot().journal.is_none());
    }
}
