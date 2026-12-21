// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Documented operational bounds of the observation contract.
//!
//! These are contract limits, not measured capacity claims. Producers and
//! projections enforce them so observation can never starve execution; larger
//! valid artifacts remain reachable through permissioned bounded paging in the
//! owning evidence surface, never through this stream.

/// One serialized snapshot or JSON page body.
pub const MAX_SNAPSHOT_BYTES: usize = 1024 * 1024;
/// Live-trial rows in one snapshot. Rows beyond the cap stay counted in
/// the snapshot's live coverage marker and reachable through the repetition
/// pages' active states — capped, never silently dropped.
pub const MAX_LIVE_TRIAL_ROWS: usize = 1000;
/// One serialized event frame.
pub const MAX_EVENT_FRAME_BYTES: usize = 64 * 1024;
/// One payload preview field. Full content is paged evidence, not a stream
/// field.
pub const MAX_PREVIEW_FIELD_BYTES: usize = 8 * 1024;
/// Envelopes queued between producer and projection. The count cap is also
/// the byte bound: every frame encodes within [`MAX_EVENT_FRAME_BYTES`] — an
/// over-bound frame is a counted drop at encode, never a larger write — so a
/// full queue holds at most 4,096 × 64 KiB = 256 MiB of encodable payload.
/// Real frames are far smaller (per-record lifecycle and stage facts, plus
/// at most a few membership frames per run), and no separate byte budget is
/// maintained: it would restate this arithmetic bound as a second knob.
pub const PROJECTION_QUEUE_CAPACITY: usize = 4096;
/// Unsent bytes budgeted to one subscriber before it is disconnected with
/// resync guidance instead of backpressuring execution.
pub const PER_CLIENT_UNSENT_BUDGET_BYTES: usize = 4 * 1024 * 1024;
/// Default trial-event page size.
pub const DEFAULT_EVENT_PAGE: usize = 100;
/// Maximum trial-event page size.
pub const MAX_EVENT_PAGE: usize = 500;
/// Free-text bound for typed reasons and gap details.
pub const MAX_REASON_CHARS: usize = 256;
/// Bound for opaque identity strings (run ids, session ids, invocation ids).
pub const MAX_ID_CHARS: usize = 256;
/// Distinct unprojected lifecycle record kinds the projection retains by
/// kind; kinds beyond the cap stay applied (window and journal keep them)
/// but fold into one explicit overflow marker row, never a silent drop.
pub const MAX_UNPROJECTED_RECORD_KINDS: usize = 64;
/// Retained length of one unprojected record kind: longer kinds are
/// retained truncated with an explicit marker, so accepted metadata alone
/// can never carry a snapshot body over [`MAX_SNAPSHOT_BYTES`].
pub const MAX_UNPROJECTED_KIND_CHARS: usize = 128;
/// Recorded gap notices retained for per-event delta delivery. Facts that
/// must outlive the log (drop totals, the eviction high-water, coverage and
/// restart warnings) persist as durable snapshot state, so a full log never
/// loses a fact — only per-event delta granularity.
pub const MAX_RETAINED_GAP_NOTICES: usize = 256;
/// Distinct entities whose coverage-degraded warnings persist as durable
/// snapshot state; entities beyond the cap fold into one explicit overflow
/// marker, never a silent drop.
pub const MAX_RETAINED_COVERAGE_WARNINGS: usize = 64;
/// Distinct span entities whose per-dimension revision guards the
/// projection retains hot. Past the bound the oldest guards retire —
/// terminal entities whose latest applied fact left the retained window
/// first, then the oldest by latest applied revision — into the bounded
/// retired-guard tombstones, so a long suite's guard map stays bounded and
/// no retirement is a silent drop of replay idempotency.
pub const MAX_RETAINED_SPAN_GUARDS: usize = 8192;
/// Retired span-entity guards kept as tombstones so a replayed fact for a
/// retired entity still reads duplicate or stale against them instead of
/// re-applying as fresh. Tombstones past the bound drop oldest-first with
/// an explicit coverage marker: a replayed fact beyond that horizon is
/// indistinguishable from a late first delivery, so it re-enters the
/// retained window as a duplicate event — span facts are window-only and
/// never fold back into projection state.
pub const MAX_RETIRED_SPAN_GUARDS: usize = 8192;
