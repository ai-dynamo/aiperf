// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The loopback eval-observation server.
//!
//! The deployment-neutral serving surface — the embedded asset map, the
//! per-port CSP, the exact `Host`/WebSocket `Origin` admission guards, and
//! the `event`/`gap_notice`/`resync_required` wire framing — lives in
//! `aiperf::ui::web_shared` so the detached cluster results server serves the
//! identical surface; this module owns the loopback edge itself (the
//! projector drain, journal repair, evidence custody, and routes).
//!
//! [`EvalWebServer`] serves exactly one admitted eval run on an ephemeral
//! `127.0.0.1` port: the embedded eval browser assets under `/eval/<run_id>`
//! and the versioned read API under `/api/v1/eval-observe/runs/<run_id>/`
//! (`snapshot`, `trials`, `ws`) over the landed `aiperf-eval-observe`
//! [`Projector`].
//!
//! The live feed is the protocol-v2 eval wire: the
//! suite's `EvalRunEventV2` producer
//! ([`aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer`]) encodes frames
//! onto the bounded in-process frame transport
//! ([`aiperf_eval::runs::scheduler::frame_channel`]), and the drain task decodes and
//! reduces them (`wire::WebWireReducer`) into `aiperf.eval.observe/1`
//! envelope drafts. The journal
//! re-reads behind repair and the retained `eval view` replay keep the
//! suite's journal translation: they read the validated journal itself
//! (every retained generation), not the live observation window.
//!
//! Security posture:
//!
//! - The listener binds exactly the caller's [`WebBind`] — loopback and an
//!   ephemeral port by default. A bind failure is a hard error, never a silent
//!   fallback to another port or host. A non-loopback host is the caller's
//!   explicit exposure choice: it is warned about, and it never silently
//!   claims to be private (the viewer serves run evidence with no TLS,
//!   authentication, or tenant isolation).
//! - `Host` validation against the addresses the bind admits
//!   ([`WebBind::admits_authority`]): the bound address, plus the other
//!   loopback spellings when the bind is loopback, plus any *literal address*
//!   at the bound port when the bind is a wildcard — and never a name, which
//!   is the DNS-rebinding refusal. WebSocket `Origin` validation applies the
//!   same rule to the origin's authority; anything else fails closed with a
//!   content-free typed error.
//! - GET/HEAD only; no route derives a filesystem path from browser input
//!   (the asset map is an explicit compile-time [`include_bytes!`] table;
//!   the `vendor/*` entries reference the same pinned bytes as
//!   the `aiperf` crate's `assets/dashboard/vendor/` tree — no duplicated vendored files).
//! - A restrictive `Content-Security-Policy` rides every response; the inline
//!   import map in `index.html` is allowlisted by its exact SHA-256, computed
//!   from the embedded bytes at server construction.
//! - Unknown schema/identity/cursor states fail closed with content-free
//!   typed errors; subscription cursors that cannot be served from the
//!   retained window get `resync_required` with the typed reason.
//!
//! Bounded operation: a drain task pumps the
//! frame transport (decoding and reducing `EvalRunEventV2` frames into
//! envelope drafts) and applies queued envelopes to the projector (stamping
//! `observed_at_ns` for the producer edge's `0` unstamped sentinel with the
//! serving edge's receipt time), emits
//! the projector's coalescable `RunSummaryObserved` payload back through the
//! bounded queue at most ~4/s when the aggregate/status axes changed,
//! heartbeats every 5 s, and bounds each subscriber's unsent frames by the
//! broadcast capacity (64 frames × the 64 KiB frame bound = the 4 MiB
//! per-client budget); a lagging subscriber is disconnected with
//! `resync_required` guidance — execution is never backpressured.
//!
//! Lifecycle repair (lifecycle loss is repaired from committed journal
//! replay, not guessed): both drop
//! accountings distinguish committed-class drops from provisional ones — the
//! frame transport's (`aiperf_eval::runs::scheduler::frame_channel`, full buffer vs gone
//! consumer vs producer-reported refused/oversized) and the projection
//! queue's — and a committed drop on either triggers a journal repair pass in
//! the drain — the
//! run's validated journal is re-read and the full replayed record set is
//! re-applied (the reducer's journal-position guards make re-application
//! exact; a dropped record is a hole BEHIND the projector's watermark, so the
//! whole record set is replayed, not a watermark suffix). Repair drafts are
//! stamped through the queue's sequence authority without queueing, then
//! applied merged with the drained batch in ascending sequence order, so the
//! stream boundary never regresses and connected subscribers receive the
//! restored terminal as an ordinary event frame after the loss's gap frame.
//! A committed fact that outraced the repair read — queued before the
//! replayed membership seed stamped, so the unseeded projector refused it —
//! re-arms the repair read on the refusal itself: its journal record is
//! durable ahead of its emission, so the throttled re-read replays it under
//! the restored seed, and no interleaving loses it. The repair source binds
//! the admitted identity captured at admission — the plan digest AND the
//! admitted root's (device, inode), captured at attach when the directory
//! exists and at the producer edge's first committed emission when the suite
//! creates it after attach: a re-read beneath a replaced run
//! directory (a different plan identity, or a byte-identical plan over a
//! different journal) refuses permanently, gap-marked, instead of importing
//! foreign records under the admitted run id. Provisional losses are never
//! repaired from the journal — they are not in it; they stay drop-and-mark
//! typed gaps.
//!
//! The same identity-bound, journal-ordered repair machinery gives an
//! UNRESOLVED retained run (`eval view` of a journal without a durable
//! close) its follow loop, which follows committed progress when available:
//! with no producer attached, the drain
//! polls the journal tail on a few-second cadence, re-reading and
//! re-applying the full validated record set so viewers see new terminals
//! and the durable close as ordinary frames. Once a re-read shows the
//! latest generation durably closed the run is static and the follow stops;
//! a run closed at construction runs no drain at all.
//!
//! Gap notices above a served cursor are recorded on the projection (so
//! snapshots carry the coalesced presentation) AND framed live as
//! `{"frame":"gap_notice","notices":[…]}` (the wrapper contract in
//! `assets/eval/lib/client.js`, `onGaps`): the drain broadcasts each pass's
//! newly recorded notices (queue-overflow drops, over-bound frame drops, and
//! window evictions the applies caused) and the subscription bridge frames
//! notices attributed above the client's cursor — in both paths BEFORE the
//! newer event frames, so a permanently connected viewer sees coverage loss
//! before the newer facts. The frame is informational: it never changes the
//! client's connection state, and the next snapshot always re-seeds the
//! coalesced gaps. Gap frames ride the same bounded broadcast budget as
//! event frames; a drain pass that evicts past its own boundary (only
//! possible with a retained window smaller than the queue) frames the losses
//! it recorded locally and leaves the eviction high-water to the next
//! snapshot.
//!
//! One gap class is NOT informational for delivery: a committed-lifecycle
//! fact whose envelope exceeds the 64 KiB event-frame bound (an oversized
//! membership seed above all) is APPLIED — the projection holds it — but can
//! never reach a subscriber through the event stream, and a client that
//! snapshotted before it would keep an empty, cursor-less view forever (the
//! client resyncs only on `resync_required`, never on a bare gap_notice).
//! The drain therefore broadcasts `resync_required` after the loss frame so
//! every connected subscriber refetches a snapshot — which carries the
//! seeded state paged under the snapshot's own 1 MiB bound — and the
//! subscription bridge answers a cursor whose replay contains an over-bound
//! committed envelope with `resync_required` and a close rather than a
//! silently incomplete replay.
//!
//! Finalization handoff: the journal carries
//! no report-published record, so the report axis's honest producer is the
//! atomic publication itself (`public/current.json` → `ReportPointer`, the
//! immutable `ReportGeneration` manifest it names, and the member blobs).
//! The publisher is the suite's completion path itself: `write_report` runs
//! the journal-authoritative pipeline
//! (`publish_pipeline_under_lock`) beneath
//! the writer lock at the end of `eval run`/`resume`/`regrade`/`report`, and
//! the detached controller's terminal seal runs the same pipeline. A live run
//! holds that lock for its whole execution, so no publication can precede the
//! durable close — the run's own publication lands between the close and
//! process exit, and an `eval report` against a still-running directory
//! refuses fast (Busy). The drain runs a bounded publication WATCH through
//! the same identity-bound machinery as journal repair: armed once the
//! durable close is observed (a live run) or from the first follow poll (an
//! unresolved retained run — a crashed run's directory can carry a
//! publication from a post-mortem `eval report` over its unclosed journal),
//! it reads the pointer, manifest, and members descriptor-relative beneath
//! the admitted root's held custody — re-verifying the path still names the
//! admitted root, mirroring
//! `aiperf_eval::runs::reporting::generation::read_current`'s pointer→manifest→
//! member digest verification, and requiring the manifest's plan binding to
//! equal the admitted root's `plan.json` bytes hash (the publisher's and the
//! detached seal's binding), so a foreign or replaced run's report never
//! serves under the admitted identity. A verified publication emits a
//! typed `ReportFinalized` observation (validated-artifact authority) through
//! the queue's sequence authority and the projection's `ReportStatus` flips
//! `Pending → Available { generation, sha256 }`; a failed fetch (integrity
//! or binding) emits `ReportUnavailable` and the watch continues, so a
//! repaired republication reconciles. Resolution never disarms the watch: a
//! regrade's new journal generation (or any changed projection input — a new
//! rendering version) publishes under a NEWER ordinal that supersedes the
//! established one, while an unchanged re-run reuses its reserved ordinal
//! (idempotent). A closed run with no publication yet stays `Pending` (the
//! operator may still publish); rows never vanish either way. A retained
//! `eval view` of an already-closed run performs one verified read at
//! construction instead (no drain runs for a static run) — reopen the viewer
//! after a later publication.
//!
//! The permissioned evidence route (`/evidence/{opaque_reference}`) resolves through
//! [`aiperf_eval::runs::evidence::EvidenceScope`] over the admitted run directory: the
//! opaque reference is the capability (minted server-side against the run's
//! bound identity, revalidated at every read), disclosure is the loopback
//! owner viewer's [`aiperf_eval::runs::evidence::Disclosure::Full`], and errors are the
//! helper's typed, content-free vocabulary. The scope opens lazily at the
//! first evidence request — a fresh run's directory does not exist at
//! attach — and validated reads run off the request executor so a bounded
//! read never stalls the drain. The route is the documented final body
//! guard: byte-window pages re-window smaller until the serialized body
//! respects the 1 MiB page bound (JSON escaping can multiply a raw window).
//!
//! The serving edge is also the reference PRODUCER (the publication is a
//! serving-side capability): after the
//! drain applies a trial's agent-stage seal or terminal — and during the
//! retained admission's journal replay — the edge mints the trial's
//! evidence references through the lazily opened scope and emits a
//! window-only `TrialEvidencePublished` observation (validated-artifact
//! authority), so live subscribers and delta replay carry the publication
//! and native runs gain evidence browsing through the same seam an external
//! agent's phase-end capture does. Each mint binds the exact content digest
//! observed at the validated read; a target whose mint fails is absent from
//! the publication, never fabricated.
//!
//! The single-trial (direct-terminal) presenter adapter
//! serves a retained terminal run through the same surface:
//! [`EvalWebServer::for_terminal_run`] projects the validated plan and
//! closure — never a journal, which does not exist on that route — with the
//! honestly reduced capability map (`terminal_capabilities`), and `eval
//! view` routes by plan classification ([`EvalWebServer::for_view_run`]).
//! The live `--web` attach on the single-trial terminal EXECUTION routes
//! (the live attach) is [`TerminalLiveAttachment`]: it
//! attaches before the terminal driver executes, projects the execution's
//! durable admission at the driver's provision boundary (the trial's
//! directory exists durably by then), drives its provisional observation
//! from the driver's actual lifecycle
//! ([`aiperf_eval::runs::external_agent::run::TerminalRunObserver`]), and projects
//! the run's durable terminal from the validated closure at run end. The
//! route's durable lifecycle facts carry the closure authority
//! ([`Authority::ClosureLifecycle`]) — never a synthetic journal position:
//! no journal exists on this route — sharing `terminal_closure_drafts`
//! with the retained arm, so the two presentations of one run close
//! identically. The other single-trial routes (ordinary external and
//! native direct executions) have no live adapter and keep their refusal.

pub(crate) mod wire;

use std::collections::VecDeque;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use aiperf_eval::execution::contracts::terminal_result::{
    TerminalCommandDisposition, TerminalTrialRecord,
};
use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::bounds;
use aiperf_eval::model::observe::capability::{
    Capability, CapabilityMap, CapabilityStatus, ReasonCode, TypedReason,
};
use aiperf_eval::model::observe::envelope::EnvelopeDraft;
use aiperf_eval::model::observe::error::{ObserveError, ResyncReason};
use aiperf_eval::model::observe::identity::{
    EntityId, EntityRevision, ObservationEpoch, RunIdentity, validate_run_id,
};
#[cfg(unix)]
use aiperf_eval::model::observe::payload::EvidenceRefs;
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::reducer::{
    ApplyOutcome, CursorToken, DEFAULT_REPETITION_PAGE, Projector, ProjectorClock,
};
use aiperf_eval::model::observe::sink::{BoundedObservationQueue, ObservationSink};
use aiperf_eval::model::observe::snapshot::{
    AdmissionStatus, ExecutionStatus, GapNotice, ReportStatus, RunAggregates,
};
use aiperf_eval::model::report::classification::{
    ExclusionReason, NotRunReason, TrialClassification, VerificationOutcome, VerifierFailure,
    classify_verification,
};
use aiperf_eval::model::report::vocabulary::FiniteScore;
use aiperf_eval::model::wire::eval_run::event::decode_eval_run_event;
use aiperf_eval::model::wire::journal::EvalJournalEvent;
#[cfg(all(test, unix))]
use aiperf_eval::model::wire::trial::identity::RunRelativePath;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::model::wire::trial::record::VerifyRecord;
use aiperf_eval::model::wire::trial::stage::TrialStage;
use aiperf_eval::runs::run_plan::classification::{PlanArtifactKind, classify_plan};
use aiperf_eval::runs::run_plan::terminal::TerminalPlanV1;
use aiperf_eval::runs::scheduler::frame_channel::{FrameChannel, FrameReceiver};
use aiperf_eval::runs::scheduler::observe::ObservationAdapter;
use aiperf_eval::runs::scheduler::progress::{self, EvalRunProgress};
use anyhow::{Context, anyhow};
use bytes::Bytes;
use futures::{SinkExt as _, StreamExt as _};
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::header::{
    ALLOW, CACHE_CONTROL, CONNECTION, CONTENT_LENGTH, CONTENT_SECURITY_POLICY, CONTENT_TYPE, HOST,
    HeaderValue, LOCATION, ORIGIN, SEC_WEBSOCKET_ACCEPT, SEC_WEBSOCKET_KEY, UPGRADE,
    X_CONTENT_TYPE_OPTIONS,
};
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio::net::TcpListener;
use tokio::sync::{Mutex, broadcast, watch};
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
use tokio_tungstenite::tungstenite::protocol::Role;
use tracing::{debug, warn};

use crate::common::web_bind::WebBind;
use crate::ui::clock::SystemWallClock;
use crate::ui::web_shared::{
    EVAL_ASSETS, JSON, content_security_policy_with_connect, event_frame, gap_notice_frames,
    resync_frame, resync_reason_kind,
};
/// The publication vocabulary the report watch verifies beneath the admitted
/// root's custody (mirroring `aiperf_eval::runs::reporting::generation::read_current`'s
/// checks descriptor-relatively; the journal-prefix freshness comparison is
/// deliberately not re-done — a publication's identity binds the admitted
/// plan, and a later publication supersedes by ordinal).
#[cfg(unix)]
use aiperf_eval::model::report::generation::{
    POINTER_SCHEMA, ReportGeneration, ReportPointer, is_sha256,
};
/// The permissioned evidence helper's surface (unix: descriptor-relative
/// custody of the admitted run directory backs every resolution).
#[cfg(unix)]
use aiperf_eval::runs::evidence::mint::{
    SEAL_MINT_TARGETS, insert_evidence_ref, terminal_mint_targets,
};
#[cfg(unix)]
use aiperf_eval::runs::evidence::{
    Disclosure, EvidenceError, EvidencePage, EvidenceRef, EvidenceScope, EvidenceTarget,
    RowPageRequest, paged_json_body, parse_evidence_page,
};

/// The body type served by every route.
type Body = Full<Bytes>;

/// Drain cadence: the serving edge polls the bounded projection queue at this
/// interval; producers never wait on it (target: p95 observation freshness
/// below 1 s on loopback).
const DRAIN_INTERVAL: Duration = Duration::from_millis(25);
/// Heartbeat cadence expected by the web client (`lib/client.js`
/// `HEARTBEAT_EXPECT_MS`).
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);
/// Run-summary coalescing: at most ~4 summaries per second, only when the
/// aggregate/status axes changed.
const SUMMARY_MIN_INTERVAL: Duration = Duration::from_millis(250);
/// Per-client unsent budget in frames: the broadcast capacity times the 64
/// KiB event-frame bound equals the documented 4 MiB per-client budget; a
/// lagging subscriber is disconnected with resync guidance rather than
/// backpressuring execution.
const BROADCAST_CAPACITY: usize =
    bounds::PER_CLIENT_UNSENT_BUDGET_BYTES / bounds::MAX_EVENT_FRAME_BYTES;

/// The capability map of a replayed retained run: durable lifecycle is
/// available from the validated journal; live-only fact classes are honestly
/// unavailable (the live producer is not attached to a replay) rather than
/// absent-by-omission where the distinction matters to the reader.
fn retained_capabilities() -> CapabilityMap {
    let mut map = CapabilityMap::default();
    map.set(Capability::CommittedLifecycle, CapabilityStatus::Available);
    let reason = TypedReason::new(
        ReasonCode::ProducerNotAttached,
        Some("live observation is not attached to a replayed run"),
    );
    map.set(
        Capability::SettledModelCalls,
        CapabilityStatus::Unavailable {
            reason: reason.clone(),
        },
    );
    map.set(
        Capability::LiveModelToolSpans,
        CapabilityStatus::Unavailable {
            reason: reason.clone(),
        },
    );
    map.set(
        Capability::TokenDeltas,
        CapabilityStatus::Unavailable { reason },
    );
    // The retained view serves the finalized report (the construction-time
    // verified read beneath the admission custody + the publication watch)
    // and the validated trajectory through the evidence route — both
    // custody-bound serving edges, so each advertises the platform's serving
    // capability rather than claiming a read the platform never performs.
    map.set(Capability::FinalReport, custody_serving_capability());
    map.set(Capability::FinalTrajectory, custody_serving_capability());
    map
}

/// The platform's serving capability for the custody-bound final-artifact
/// edges — the verified report publication and the permissioned evidence
/// route. Descriptor-relative run-directory custody is unix-only: off unix
/// the serving edges refuse closed (the publication watch's permanent
/// `Unsupported` refusal, the evidence route's `unavailable`, the retained
/// admission's typed report-axis draft), so the capability map says so
/// instead of advertising `Available` for reads the platform never performs.
pub(crate) fn custody_serving_capability() -> CapabilityStatus {
    #[cfg(unix)]
    {
        CapabilityStatus::Available
    }
    #[cfg(not(unix))]
    {
        CapabilityStatus::Unsupported {
            reason: TypedReason::new(
                ReasonCode::DeploymentUnsupported,
                Some(CUSTODY_REQUIRES_UNIX),
            ),
        }
    }
}

/// The capability map of a single-trial (direct-terminal) run (spec slice
/// 6 — "single-trial presenter adapter": "advertise only observed
/// capabilities"). The durable lifecycle comes from the validated CLOSURE
/// (the canonical typed `trial.json`) — advertised as `closure_lifecycle`;
/// the route keeps no journal, so `committed_lifecycle` (journal-backed,
/// journal-repairable lifecycle) is honestly unsupported here; the live-only
/// fact classes are unsupported by the agent kind — the plan's own closed
/// labels (`capture: missing`, `model_metrics: absent`, `agent_kind:
/// external`) prove the route never produces them; and the report axis's
/// capability follows the admission's publication read (`final_report`):
/// the terminal route publishes no eval run report, so absent a real verified
/// publication the axis is `Unavailable` with the typed not-configured
/// reason, never `Pending` forever on a static run.
fn terminal_capabilities(final_report: CapabilityStatus) -> CapabilityMap {
    let mut map = CapabilityMap::default();
    // The durable lifecycle on this route is the closure's — admission via
    // the exclusive trial directory, terminal and close via the validated
    // closure — advertised as `closure_lifecycle`; the route keeps no
    // journal, so journal-backed lifecycle is honestly unsupported here,
    // never claimed.
    map.set(
        Capability::CommittedLifecycle,
        CapabilityStatus::Unsupported {
            reason: TypedReason::new(
                ReasonCode::DeploymentUnsupported,
                Some("the direct-terminal route keeps no journal; its durable lifecycle is the closure's (closure_lifecycle)"),
            ),
        },
    );
    map.set(Capability::ClosureLifecycle, CapabilityStatus::Available);
    let agent_kind = TypedReason::new(
        ReasonCode::AgentKindUnsupported,
        Some("an external terminal agent produces no native model or tool telemetry"),
    );
    map.set(
        Capability::SettledModelCalls,
        CapabilityStatus::Unsupported {
            reason: agent_kind.clone(),
        },
    );
    map.set(
        Capability::LiveModelToolSpans,
        CapabilityStatus::Unsupported {
            reason: agent_kind.clone(),
        },
    );
    map.set(
        Capability::TokenDeltas,
        CapabilityStatus::Unsupported {
            reason: agent_kind.clone(),
        },
    );
    // The external route records no native trajectory (the closure's
    // `trajectory` field is the explicit absent marker); off unix the
    // custody-bound evidence edge refuses closed at all.
    #[cfg(unix)]
    map.set(
        Capability::FinalTrajectory,
        CapabilityStatus::Unsupported {
            reason: TypedReason::new(
                ReasonCode::AgentKindUnsupported,
                Some("an external terminal trial records no native trajectory"),
            ),
        },
    );
    #[cfg(not(unix))]
    map.set(Capability::FinalTrajectory, custody_serving_capability());
    map.set(Capability::FinalReport, final_report);
    map
}

/// The report-axis reason a terminal run presents when no suite-style
/// publication exists: the single-trial route publishes none. Shared by
/// the projected axis payload and the capability map so the presentation
/// never contradicts itself across axes.
const TERMINAL_REPORT_UNPUBLISHED: &str =
    "the single-trial terminal route publishes no eval run report";

/// The terminal closure's byte bound (the canonical typed `trial.json`),
/// mirroring the report reader's 1 MiB trial-document cap.
const MAX_TERMINAL_CLOSURE_BYTES: u64 = 1 << 20;

/// The terminal plan's byte bound, mirroring the evidence scope's 1 MiB
/// `plan.json` cap.
#[cfg(unix)]
const MAX_TERMINAL_PLAN_BYTES: u64 = 1 << 20;

/// The validated closure outcome of a terminal run's single trial — the
/// canonical typed `trial.json`
/// ([`aiperf_eval::execution::contracts::terminal_result::TerminalTrialRecord`]),
/// coordinate-checked against the admitted plan's trial key. The closure is
/// the only durable lifecycle source on this route (no journal exists): its
/// derived facts project under the closure lifecycle authority
/// ([`Authority::ClosureLifecycle`]) — durable and validated, never claiming
/// journal origin — ordered by the presentation's own dense entity-revision
/// sequence.
struct TerminalClosure {
    /// The closure's classification, derived with the report reader's
    /// semantics for the same record.
    classification: TrialClassification,
    /// The recorded scalar reward (validated to equal the verification
    /// record's own reward); `None` unless the classification is scored.
    reward: Option<f64>,
    /// Whether the trial retained a frozen patch.
    frozen_patch: bool,
    /// The recorded command disposition; an absent one stays unknown
    /// (never read as success).
    disposition: Option<TerminalCommandDisposition>,
}

/// The zero reward of a patch that cannot be verified, or of a verifier that
/// wrote no scalar reward.
#[expect(clippy::expect_used, reason = "invariant: 0.0 is finite")]
fn zero_score() -> FiniteScore {
    FiniteScore::try_from(0.0).expect("0 is finite")
}

/// Derives the closure's classification with the report reader's derive-path
/// semantics for the same record
/// (`aiperf_eval::runs::reporting::reader`'s terminal trial classification): the
/// validated verification terminal drives it, the external route has no
/// native agent outcome, and a present external terminal record proves the
/// environment opened (so a provision/agent-stage failure beside it is the
/// later container loss, never "never opened"). A recorded interruption excludes
/// the trial as cancelled before interpreting its deliberately unscored verifier
/// terminal. This does not invent a finished lifecycle close for the live view.
fn classify_terminal_closure(record: &TerminalTrialRecord) -> TrialClassification {
    use aiperf_eval::model::report::vocabulary::Authority as ScoreAuthority;
    // The recorded command disposition is the closure's only operator
    // cancellation fact: an interrupted trial records `verification: not_run`
    // exactly like a finished-but-unverifiable one, so the verification
    // terminal alone cannot tell them apart. Exclude it as cancelled, matching
    // the report reader's derive path, instead of reporting valid-but-unscored
    // evidence whose contract requires a finished agent.
    if record
        .completion
        .as_ref()
        .map(|completion| completion.disposition)
        == Some(TerminalCommandDisposition::Interrupted)
    {
        return TrialClassification::Excluded {
            reason: ExclusionReason::Cancelled,
        };
    }
    let has_external_terminal = record.external_terminal.is_some();
    let verification = match &record.verification {
        VerifyRecord::Verified { metrics, .. } => {
            match metrics
                .get("reward")
                .copied()
                .and_then(|reward| FiniteScore::try_from(reward).ok())
            {
                Some(reward) => VerificationOutcome::Verified {
                    reward,
                    authority: ScoreAuthority::AiperfVerified,
                    report: None,
                },
                // A verifier that wrote no scalar `reward` established no
                // score: untrustworthy verifier evidence, never a 0.
                None => VerificationOutcome::Verified {
                    reward: zero_score(),
                    authority: ScoreAuthority::Unverified,
                    report: None,
                },
            }
        }
        // A patch that cannot be verified scores 0 without running the
        // verifier. `PatchTooLarge` is a read-side-only arm.
        VerifyRecord::PatchTooLarge { .. } | VerifyRecord::PatchApplyFailed {} => {
            VerificationOutcome::Verified {
                reward: zero_score(),
                authority: ScoreAuthority::AiperfVerified,
                report: None,
            }
        }
        VerifyRecord::NoReward { .. } => VerificationOutcome::NoReward,
        VerifyRecord::NotRun {} => VerificationOutcome::NotRun {
            reason: NotRunReason::NoVerifierInput,
        },
        VerifyRecord::Failed(failure) => {
            if matches!(failure.stage, TrialStage::Provision | TrialStage::Verify)
                && let Some(cause) = failure.admission
            {
                // A proven-clean admission cause excludes the trial rather
                // than turning placement pressure into an infrastructure
                // fault.
                VerificationOutcome::NotRun {
                    reason: cause.into(),
                }
            } else if matches!(failure.stage, TrialStage::Provision | TrialStage::Agent)
                && !has_external_terminal
            {
                VerificationOutcome::NotRun {
                    reason: NotRunReason::EnvironmentOpen,
                }
            } else if matches!(failure.stage, TrialStage::Freeze) {
                // A freeze-stage failure is the freeze/evidence fault it is,
                // never a claimed container loss.
                VerificationOutcome::VerifierFailed {
                    failure: VerifierFailure::FreezeFailed,
                }
            } else {
                VerificationOutcome::VerifierFailed {
                    failure: VerifierFailure::ContainerLost,
                }
            }
        }
    };
    classify_verification(has_external_terminal, &verification)
}

/// Parses and validates the canonical typed closure record: strict original
/// bytes, internal validation, and the coordinate cross-check against the
/// admitted plan's trial key — a foreign record under the admitted identity
/// refuses closed rather than projecting under the wrong coordinates.
fn terminal_closure_from_bytes(bytes: &[u8], trial: &TrialKey) -> anyhow::Result<TerminalClosure> {
    let record: TerminalTrialRecord = serde_json::from_slice(bytes)
        .map_err(|_| anyhow!("the terminal closure record is not the canonical typed record"))?;
    anyhow::ensure!(
        record.task_id == trial.repetition.task_id
            && record.repetition_index == trial.repetition.repetition_index
            && record.trial_index == trial.trial_index,
        "the terminal closure record's coordinates contradict the admitted plan"
    );
    record
        .validate()
        .map_err(|error| anyhow!("the terminal closure record is invalid: {error}"))?;
    Ok(TerminalClosure {
        classification: classify_terminal_closure(&record),
        reward: record.reward,
        frozen_patch: record.patch.is_some(),
        disposition: record.completion.map(|completion| completion.disposition),
    })
}

/// Reads the plan trial's closure (`trial.json`) descriptor-relative
/// beneath the admission custody. Missing stays absent (an unresolved
/// presentation, never "finished"); present-but-invalid refuses closed.
#[cfg(unix)]
fn read_terminal_closure_beneath(
    directory: &std::fs::File,
    trial: &TrialKey,
) -> anyhow::Result<Option<TerminalClosure>> {
    use std::io::Read as _;
    let repetition = format!("rep-{}", trial.repetition.repetition_index);
    let ordinal = format!("trial-{}", trial.trial_index);
    let mut dir = match aiperf_core::fsio::artifact_file::open_directory_at(directory, "trials") {
        Ok(dir) => dir,
        Err(error) if not_found(&error) => return Ok(None),
        Err(error) => return Err(error).context("open the terminal run's trials directory"),
    };
    for segment in [
        trial.repetition.endpoint_profile_id.as_str(),
        trial.repetition.task_id.as_str(),
        repetition.as_str(),
        ordinal.as_str(),
    ] {
        dir = match aiperf_core::fsio::artifact_file::open_directory_at(&dir, segment) {
            Ok(next) => next,
            Err(error) if not_found(&error) => return Ok(None),
            Err(error) => {
                return Err(error).context("walk the terminal trial directory");
            }
        };
    }
    let file = match aiperf_core::fsio::artifact_file::open_regular_file_at(&dir, "trial.json") {
        Ok(file) => file,
        Err(error) if not_found(&error) => return Ok(None),
        Err(error) => return Err(error).context("open the terminal closure record"),
    };
    let mut bytes = Vec::new();
    file.take(MAX_TERMINAL_CLOSURE_BYTES + 1)
        .read_to_end(&mut bytes)
        .context("read the terminal closure record")?;
    anyhow::ensure!(
        bytes.len() as u64 <= MAX_TERMINAL_CLOSURE_BYTES,
        "the terminal closure record exceeds its byte bound"
    );
    Ok(Some(terminal_closure_from_bytes(&bytes, trial)?))
}

/// The non-unix closure read: descriptor-relative custody does not exist, so
/// the read is a bounded pathname read (the retained arm's non-unix posture);
/// the custody-bound serving edges (publication verification, evidence) keep
/// their typed refusals.
#[cfg(not(unix))]
fn read_terminal_closure(
    run_dir: &Path,
    trial: &TrialKey,
) -> anyhow::Result<Option<TerminalClosure>> {
    let path = run_dir.join(trial.directory().as_str()).join("trial.json");
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error)
                .with_context(|| format!("read the terminal closure record {}", path.display()));
        }
    };
    anyhow::ensure!(
        bytes.len() as u64 <= MAX_TERMINAL_CLOSURE_BYTES,
        "the terminal closure record exceeds its byte bound"
    );
    Ok(Some(terminal_closure_from_bytes(&bytes, trial)?))
}

/// The closure-derived committed lifecycle of a terminal run, shared by the
/// retained arm's admission replay ([`EvalWebServer::for_terminal_run`]) and
/// the live arm's run-end projection ([`TerminalLiveAttachment::finish`]) —
/// the two presentations of one run are identical by construction. The
/// closure record is the durable terminal fact on this route (no journal
/// exists), so it projects under the CLOSURE lifecycle authority — durable,
/// validated, never claiming journal origin — with ordering by the
/// presentation's own dense entity-revision sequence (never a journal
/// position): the retained arm's replay starts it at 0, the live arm's
/// committed admission holds 0 and the terminal follows at 1.
///
/// The returned close is the disposition-derived durable close record:
/// `Completed` closes complete (the closure's classification is never an
/// infrastructure terminal on that disposition); `InfrastructureFailed`
/// closes incomplete; `Interrupted` (and an absent disposition) stays
/// unresolved, never "finished" — a caller without a close presents the run
/// unresolved.
fn terminal_closure_drafts(
    run_id: &str,
    epoch: ObservationEpoch,
    trial: &TrialKey,
    closure: &TerminalClosure,
    first_seq: u64,
) -> anyhow::Result<(Vec<EnvelopeDraft>, Option<bool>)> {
    let record = trial
        .directory()
        .join("trial.json")
        .map_err(|err| anyhow!("the terminal trial path is invalid: {err}"))?;
    let mut drafts = vec![EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: epoch,
        entity_id: EntityId::Trial {
            trial: trial.clone(),
        },
        entity_revision: EntityRevision(first_seq),
        authority: Authority::ClosureLifecycle,
        observed_at_ns: 0,
        producer: None,
        // The closure route keeps no journal: the fact carries no journal
        // position, never a synthesized one.
        journal: None,
        payload: ObservationPayload::TrialFinished {
            classification: closure.classification,
            reward: closure.reward,
            record,
            // The external route records no native trajectory digest
            // and no native stop; both stay absent, never invented.
            trajectory_sha256: None,
            stop: None,
            frozen_patch: closure.frozen_patch,
            // The terminal route has no native request plane.
            session_retire_errors: 0,
        },
    }];
    let closed = match closure.disposition {
        Some(TerminalCommandDisposition::Completed) => Some(true),
        Some(TerminalCommandDisposition::InfrastructureFailed) => Some(false),
        Some(TerminalCommandDisposition::Interrupted) | None => None,
    };
    if let Some(complete) = closed {
        drafts.push(EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: epoch,
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(first_seq + 1),
            authority: Authority::ClosureLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload: ObservationPayload::GenerationClosed { complete },
        });
    }
    Ok((drafts, closed))
}

/// A pure existence probe for one entry name beneath the held custody:
/// `fstatat` with `AT_SYMLINK_NOFOLLOW` stats without following a symlink
/// leaf and needs no read permission — and it is POSIX (unlike `O_PATH`,
/// which is Linux-only). Ambiguity fails closed as an admission error,
/// never as "absent".
#[cfg(unix)]
fn custody_entry_exists(directory: &std::fs::File, name: &str) -> anyhow::Result<bool> {
    use std::os::fd::AsRawFd as _;
    let name = std::ffi::CString::new(name)
        .map_err(|_| anyhow!("the terminal run directory entry name is invalid"))?;
    let mut metadata: libc::stat = unsafe { std::mem::zeroed() };
    let result = unsafe {
        libc::fstatat(
            directory.as_raw_fd(),
            name.as_ptr(),
            &mut metadata,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if result < 0 {
        let error = std::io::Error::last_os_error();
        return match error.kind() {
            std::io::ErrorKind::NotFound => Ok(false),
            _ => Err(error).context("probe the terminal run directory's entries"),
        };
    }
    Ok(true)
}

/// The retained suite-input names that contradict a direct terminal plan's
/// ownership of its directory (the report reader's admission rule — "direct
/// terminal plan has no suite admission"): their presence refuses the view's
/// admission rather than silently serving a mixed directory.
const TERMINAL_FOREIGN_SUITE_INPUTS: [&str; 3] =
    ["results.jsonl", "journal.jsonl", "eligibility.json"];

/// The custody-relative ownership probe.
#[cfg(unix)]
fn refuse_suite_inputs_beneath(directory: &std::fs::File) -> anyhow::Result<()> {
    for name in TERMINAL_FOREIGN_SUITE_INPUTS {
        anyhow::ensure!(
            !custody_entry_exists(directory, name)?,
            "invalid terminal run directory: {name} contradicts the direct terminal plan's ownership"
        );
    }
    Ok(())
}

/// The non-unix ownership probe: pathname metadata, failing closed on
/// inspection errors (the report reader's non-unix posture).
#[cfg(not(unix))]
fn refuse_suite_inputs(run_dir: &Path) -> anyhow::Result<()> {
    for name in TERMINAL_FOREIGN_SUITE_INPUTS {
        let present = match std::fs::symlink_metadata(run_dir.join(name)) {
            Ok(_) => true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => {
                return Err(error).context("probe the terminal run directory's entries");
            }
        };
        anyhow::ensure!(
            !present,
            "invalid terminal run directory: {name} contradicts the direct terminal plan's ownership"
        );
    }
    Ok(())
}

/// Validates a served run id beyond the contract's identity bounds: the id is
/// embedded raw in `/eval/<id>` and `/api/v1/eval-observe/runs/<id>/` paths,
/// so it must be URL-unreserved — never a raw path or a percent-encoded
/// string (no decoding ambiguity at the routing boundary).
fn validate_served_run_id(run_id: &str) -> anyhow::Result<()> {
    validate_run_id(run_id).map_err(|err| anyhow!("run id fails the identity bounds: {err}"))?;
    anyhow::ensure!(
        run_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~')),
        "run id must be URL-unreserved ([A-Za-z0-9._~-]); it is embedded raw in the served paths"
    );
    Ok(())
}

/// A collecting sink that keeps replayed drafts UNSTAMPED for the repair
/// path: the queue's sequence authority stamps the block under the queue
/// lock ([`BoundedObservationQueue::stamp_repair_block`]), so repair
/// envelopes share the producers' sequence space without ever waiting in the
/// droppable queue.
#[derive(Default)]
struct DraftSink {
    drafts: StdMutex<Vec<EnvelopeDraft>>,
}

impl DraftSink {
    /// Drains every recorded draft in emission order.
    fn take(&self) -> Vec<EnvelopeDraft> {
        std::mem::take(
            &mut *self
                .drafts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }
}

impl ObservationSink for DraftSink {
    fn emit(&self, draft: EnvelopeDraft) {
        self.drafts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(draft);
    }
}

/// The permissioned evidence surface beneath the admitted run directory
/// (`/evidence/{opaque_reference}`).
/// The server — never a browser-supplied path string — admits the directory;
/// the [`EvidenceScope`] ADOPTS the admission's held custody (a cloned
/// descriptor out of the shared custody cell — the retained/terminal
/// admission's capture, or the live run's producer-edge bind) rather than
/// opening the path, so a same-path replacement landing between admission
/// and the first mint or read can never bind the successor under the
/// admitted identity. The scope materializes on first use (a fresh run's
/// custody binds at the producer edge's first committed emission) and
/// revalidates the admitted identity (root device/inode + the exact
/// `plan.json` bytes) at every mint and resolution, so a replaced or
/// symlink-swapped root refuses closed. Disclosure is the loopback owner
/// viewer's [`Disclosure::Full`]; producer-redacted trajectories still render
/// through the forced redactor. Resolution is unix-only: descriptor-relative
/// custody has no portable equivalent, so non-unix serving fails the route
/// closed with `unavailable`.
struct EvidenceSurface {
    /// The admission's shared custody cell (the same cell the journal repair
    /// source binds/re-reads). Never derived from a request.
    #[cfg(unix)]
    custody: Arc<StdMutex<Option<RepairCustody>>>,
    /// The admitted run directory's path: the scope's canonicalization input
    /// for the inspection target and the revalidation probe only — content
    /// reads resolve descriptor-relative beneath the adopted custody.
    #[cfg(unix)]
    run_dir: PathBuf,
    /// The materialized scope, once the first evidence operation succeeded.
    #[cfg(unix)]
    scope: StdMutex<Option<Arc<EvidenceScope>>>,
}

impl EvidenceSurface {
    /// The unix surface: adopts the admission's shared custody cell.
    #[cfg(unix)]
    fn adopted(custody: Arc<StdMutex<Option<RepairCustody>>>, run_dir: PathBuf) -> Self {
        Self {
            custody,
            run_dir,
            scope: StdMutex::new(None),
        }
    }

    /// The non-unix surface: no descriptor-relative custody exists, so the
    /// route refuses closed without consulting the surface.
    #[cfg(not(unix))]
    fn unavailable() -> Self {
        Self {}
    }

    /// The run's evidence scope, adopting the admission's held custody on
    /// first use. An unbound custody (a fresh run before the producer edge's
    /// first committed emission) reads as not-found and is retried on the
    /// next request; a materialized scope keeps revalidating the admitted
    /// identity at every operation. The cell lock is held only for the
    /// descriptor clone — never across the scope's validated reads.
    #[cfg(unix)]
    fn scope(&self) -> Result<Arc<EvidenceScope>, EvidenceError> {
        if let Some(scope) = &*self
            .scope
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Ok(Arc::clone(scope));
        }
        let directory = {
            let cell = self
                .custody
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match &*cell {
                Some(custody) => custody
                    .directory
                    .try_clone()
                    .map_err(|_| EvidenceError::Unavailable)?,
                None => return Err(EvidenceError::NotFound),
            }
        };
        let scope = Arc::new(EvidenceScope::adopt(
            directory,
            &self.run_dir,
            Disclosure::Full,
        )?);
        let mut slot = self
            .scope
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(Arc::clone(slot.get_or_insert(scope)))
    }
}

/// Mints the trial's references for one freshly applied fact. Every mint
/// re-validates the admitted run's identity and binds the exact content
/// digest observed, so a target whose evidence is missing, fails its
/// validated read, or exceeds the serving bound is absent from the
/// publication — never fabricated. A scope-open failure fails the whole
/// publication: it retries at the trial's next applied fact. Returns
/// `None` when nothing minted (no publication is emitted).
#[cfg(unix)]
fn mint_trial_evidence(
    evidence: &EvidenceSurface,
    trial: &TrialKey,
    targets: &[EvidenceTarget],
) -> Option<EvidenceRefs> {
    let scope = match evidence.scope() {
        Ok(scope) => scope,
        Err(error) => {
            debug!(%error, "the evidence scope is not open for minting; the publication waits");
            return None;
        }
    };
    let mut refs = EvidenceRefs::default();
    let mut minted = false;
    for target in targets {
        match scope
            .mint(trial, target)
            .and_then(|reference| reference.encode().map(|encoded| (reference, encoded)))
        {
            Ok((reference, encoded)) => {
                insert_evidence_ref(&mut refs, target, encoded);
                minted = true;
                // A minted trajectory publishes its over-preview payloads'
                // references with it — the truncated-preview expansion
                // journey resolves them through the trajectory's shared
                // digest and seal state.
                if matches!(target, EvidenceTarget::Trajectory) {
                    match scope.mint_payload_references(trial, &reference) {
                        Ok(payload_refs) => {
                            for (key, payload_reference) in payload_refs {
                                match payload_reference.encode() {
                                    Ok(encoded) => {
                                        refs.trajectory_payloads.insert(key, encoded);
                                    }
                                    Err(error) => {
                                        debug!(%error, "payload reference failed to encode");
                                    }
                                }
                            }
                        }
                        Err(error) => {
                            debug!(%error, "payload references not minted");
                        }
                    }
                }
            }
            Err(error) => {
                debug!(%error, ?target, "evidence target not minted");
            }
        }
    }
    minted.then_some(refs)
}

/// The drain pass's evidence mints, run OFF the projector lock: one
/// spawn_blocking mint per freshly applied seal/terminal against the admitted
/// run's evidence surface — the mint's validated reads never stall snapshots
/// or subscribers. The returned drafts defer to the pass's pending-publication
/// queue (distinct from the journal-repair backlog, which a repair re-read may
/// replace) and stamp+apply with the NEXT pass's block (stamped before that
/// pass's queue drain), so a producer envelope queued during the unlocked mint
/// always
/// applies ahead of them in sequence order. A mint failure omits the target
/// (absent, never fabricated) and an all-failed mint publishes nothing.
#[cfg(unix)]
async fn mint_evidence_publications(
    state: &Arc<ServerState>,
    mints: Vec<(TrialKey, Vec<EvidenceTarget>)>,
    epoch: ObservationEpoch,
) -> Vec<EnvelopeDraft> {
    let mut drafts = Vec::new();
    for (trial, targets) in mints {
        let Some(surface) = state.evidence.clone() else {
            break;
        };
        let mint_trial = trial.clone();
        let minted = match tokio::task::spawn_blocking(move || {
            mint_trial_evidence(&surface, &mint_trial, &targets)
        })
        .await
        {
            Ok(minted) => minted,
            Err(err) => {
                warn!(%err, "the evidence mint task failed");
                None
            }
        };
        let Some(refs) = minted else { continue };
        drafts.push(evidence_publication_draft(
            &state.run_id,
            epoch,
            &trial,
            refs,
        ));
    }
    drafts
}

/// One trial's evidence publication as an envelope draft in the
/// validated-artifact authority. It joins the drain pass's stamped sequence
/// through the queue's one authority like the report publication does,
/// applies window-only to the projection (delta replay and the live stream
/// carry it), and frames to subscribers. The entity revision is restamped
/// from the envelope's stream sequence after the queue stamps it, so
/// per-entity revision order shares the serving edge's sequence authority.
#[cfg(unix)]
fn evidence_publication_draft(
    run_id: &str,
    epoch: ObservationEpoch,
    trial: &TrialKey,
    evidence_refs: EvidenceRefs,
) -> EnvelopeDraft {
    EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: epoch,
        entity_id: EntityId::Trial {
            trial: trial.clone(),
        },
        entity_revision: EntityRevision(0), // restamped from the stream sequence
        authority: Authority::ValidatedArtifact,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::TrialEvidencePublished { evidence_refs },
    }
}

/// The live run's journal repair source admitted at server construction:
/// the run directory whose validated journal the drain re-reads to repair
/// committed-lifecycle drops, plus the admitted plan's digest — the run
/// identity every repair re-read must reproduce.
///
/// The identity binding is captured when the journal first exists, never
/// re-derived from a successor directory at repair time: a replaced
/// directory fails repair closed instead of importing foreign records under
/// the admitted run id — whether the replacement carries a DIFFERENT plan
/// identity (the digest binding) or a byte-identical plan over a different
/// journal (descriptor-relative custody of the admitted root).
pub struct LiveRepairSource<'a> {
    /// The live run directory (`plan.json` + `journal.jsonl`).
    pub run_dir: &'a Path,
    /// The admitted plan's digest — the identity every repair re-read is
    /// bound to.
    pub plan_digest: &'a str,
}

/// The live run's journal repair source: the run directory whose validated
/// journal the drain re-reads to repair committed-lifecycle drops, the
/// run's observation epoch for the replay adapter, and the admitted
/// identities every re-read must reproduce — the plan digest AND descriptor
/// custody of the admitted root.
struct JournalRepair {
    // The three admitted-identity fields are read only by the unix custody
    // re-read (`capture_custody`/`repair_drafts_beneath_custody`); on other
    // platforms the repair path refuses `Unsupported` without consulting
    // them — the same allowance the refusal variants carry.
    #[cfg_attr(not(unix), allow(dead_code))]
    run_dir: PathBuf,
    #[cfg_attr(not(unix), allow(dead_code))]
    epoch: ObservationEpoch,
    #[cfg_attr(not(unix), allow(dead_code))]
    plan_digest: String,
    /// Descriptor-relative custody of the admitted run directory (the
    /// `aiperf-eval-evidence` pattern): the directory is opened ONCE and every
    /// re-read resolves beneath the held descriptor, so a same-path
    /// replacement — even a byte-identical plan over a different journal —
    /// can never redirect a read into a successor directory. Capture is
    /// LAZY but ADMISSION-BOUND: a fresh `eval run --web` attaches before
    /// the suite creates the run directory (the suite's exclusive creation
    /// rejects a precreated one), so `bind` captures nothing when the
    /// directory does not exist; the capture then happens at the FIRST
    /// committed-lifecycle EMISSION — the producer edge, synchronously on
    /// the suite's commit path via the frame channel's committed-lifecycle
    /// hook (registered by [`EvalWebServer::for_live_run`]): the record's durable
    /// journal append proves the suite created the root, and binding there
    /// — never in the async drain — keeps a create→replace with a
    /// byte-identical plan landing between the first commit and the drain's
    /// pass from capturing the SUCCESSOR directory and admitting it. The
    /// drain's first-sight bind remains as the retry edge after a capture
    /// error, and the repair read itself is the final fallback; repair
    /// before any committed record is impossible anyway (no journal means
    /// no committed loss to repair). When the directory already exists at
    /// attach (a retained `eval view`, a resume, or a regrade), capture
    /// happens at bind, so the admitted identity is fixed at admission.
    /// The descriptor's (device, inode) is re-verified against the
    /// admitted path on every re-read: a replaced or removed directory
    /// fails repair closed.
    ///
    /// The cell is SHARED (Arc) with the run's [`EvidenceSurface`]: the
    /// surface's scope adopts this exact held custody (never a pathname
    /// reopen), so the producer-edge bind is also the evidence edge's
    /// custody handoff for a live run.
    #[cfg(unix)]
    custody: Arc<StdMutex<Option<RepairCustody>>>,
}

/// The admitted run directory's held descriptor and its (device, inode)
/// identity at capture.
#[cfg(unix)]
struct RepairCustody {
    directory: std::fs::File,
    identity: (u64, u64),
}

/// Whether an anyhow error chain bottoms out in a not-found io error.
#[cfg(unix)]
fn not_found(err: &anyhow::Error) -> bool {
    err.chain()
        .find_map(|cause| cause.downcast_ref::<std::io::Error>())
        .is_some_and(|err| err.kind() == std::io::ErrorKind::NotFound)
}

/// Why a repair journal re-read produced no drafts.
enum RepairRefusal {
    /// The re-read or its identity re-verification failed transiently (a
    /// torn trailing write, a mid-append read, a stat error, a fresh run
    /// whose journal does not exist yet): the repair retries under the
    /// throttle.
    // Constructed only by the unix custody re-read; matched on every
    // platform.
    #[cfg_attr(not(unix), allow(dead_code))]
    Read(anyhow::Error),
    /// The re-read no longer binds the admitted identity captured with the
    /// custody — the plan digest mismatches, or the directory at the
    /// admitted path is no longer the admitted root (replaced or removed,
    /// same plan or not). Permanent: repair never imports foreign records
    /// under the admitted run id; the committed loss stays a typed gap.
    // Constructed only by the unix custody re-read; matched on every
    // platform.
    #[cfg_attr(not(unix), allow(dead_code))]
    IdentityReplaced,
    /// Descriptor-relative custody is unavailable on this platform
    /// (non-unix): repair refuses closed rather than pretending an
    /// identity-bound re-read. Permanent; the committed loss stays a typed
    /// gap and the repair path is marked coverage-degraded.
    // Constructed only by the non-unix repair arm; matched on every
    // platform.
    #[cfg_attr(unix, allow(dead_code))]
    Unsupported,
}

impl JournalRepair {
    /// Binds a repair source to its admitted run directory LAZILY: nothing
    /// is statted at attach when the directory does not exist yet (a fresh
    /// suite creates it exclusively after attach). When the directory
    /// already exists, custody is captured now — the admitted identity is
    /// fixed at admission and never re-derived from a successor directory.
    fn bind(run_dir: &Path, epoch: ObservationEpoch, plan_digest: String) -> anyhow::Result<Self> {
        let repair = Self {
            run_dir: run_dir.to_owned(),
            epoch,
            plan_digest,
            #[cfg(unix)]
            custody: Arc::new(StdMutex::new(None)),
        };
        #[cfg(unix)]
        repair.capture_custody()?;
        Ok(repair)
    }

    /// Binds a repair source to an ALREADY-CAPTURED admission custody (the
    /// retained viewer's admission edge): the admitted identity was fixed
    /// when the admission captured the descriptor, so the follow repair
    /// reuses that exact custody instead of re-capturing the path — a
    /// same-path replacement landing between the admission reads and this
    /// bind can never redirect the follow into a successor directory. The
    /// custody cell is shared: the run's evidence surface adopts the same
    /// held descriptor.
    #[cfg(unix)]
    fn bind_with_custody(
        run_dir: &Path,
        epoch: ObservationEpoch,
        plan_digest: String,
        custody: Arc<StdMutex<Option<RepairCustody>>>,
    ) -> Self {
        Self {
            run_dir: run_dir.to_owned(),
            epoch,
            plan_digest,
            custody,
        }
    }

    /// The shared custody cell (the evidence surface adopts the held
    /// descriptor through it).
    #[cfg(unix)]
    fn custody_cell(&self) -> Arc<StdMutex<Option<RepairCustody>>> {
        Arc::clone(&self.custody)
    }

    /// Captures descriptor-relative custody of the admitted run directory
    /// when it exists, returning whether custody is held. A not-found
    /// directory (a fresh run before the suite creates it) defers capture to
    /// the producer edge's first committed emission — the frame channel's
    /// committed-lifecycle hook (see [`EvalWebServer::for_live_run`]) — with
    /// the drain's first-sight bind as the retry edge; any other open failure
    /// refuses the bind.
    #[cfg(unix)]
    fn capture_custody(&self) -> anyhow::Result<bool> {
        let mut slot = self
            .custody
            .lock()
            .map_err(|_| anyhow!("the repair custody lock is poisoned"))?;
        self.capture_custody_locked(&mut slot)
    }

    /// The producer-edge capture: identical to [`Self::capture_custody`] but
    /// never waits on the custody lock — a repair re-read holds it across the
    /// whole journal read, and the producer's emission path must return
    /// promptly. A contended lock means a capture or re-read is already in
    /// flight, so deferring loses nothing: the in-flight capture binds, or
    /// the next committed emission / the drain's first-sight retry does.
    #[cfg(unix)]
    fn try_capture_custody(&self) -> anyhow::Result<bool> {
        let mut slot = match self.custody.try_lock() {
            Ok(slot) => slot,
            Err(std::sync::TryLockError::WouldBlock) => return Ok(false),
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Err(anyhow!("the repair custody lock is poisoned"));
            }
        };
        self.capture_custody_locked(&mut slot)
    }

    /// Registers this repair source's producer-edge custody bind on the
    /// frame channel: the FIRST committed-class emission proves the suite
    /// created the admitted root (its journal append is durable before the
    /// observation callback) and captures custody synchronously on the
    /// producer's commit path — whether the emission queues or drops under
    /// contention — closing the window the async drain's first-sight bind
    /// left open (a create→replace with a byte-identical plan landing
    /// between the first commit and the drain's pass). The hook stays armed
    /// until custody holds; the drain's first-sight bind remains as the
    /// retry edge after a capture error. When the directory existed at
    /// attach, `bind` already captured custody and the first emission simply
    /// retires the hook.
    #[cfg(unix)]
    fn register_producer_edge_bind(self: &Arc<Self>, channel: &FrameChannel) {
        let repair = Arc::clone(self);
        channel.set_committed_lifecycle_hook(Box::new(move || {
            match repair.try_capture_custody() {
                Ok(bound) => bound,
                Err(err) => {
                    warn!(%err, "the producer-edge repair custody bind failed; it retries at the next committed record");
                    false
                }
            }
        }));
    }

    /// The shared capture body under the held custody lock.
    #[cfg(unix)]
    fn capture_custody_locked(&self, slot: &mut Option<RepairCustody>) -> anyhow::Result<bool> {
        use std::os::unix::fs::MetadataExt as _;
        if slot.is_some() {
            return Ok(true);
        }
        let directory =
            match aiperf_core::fsio::artifact_file::open_directory_no_follow(&self.run_dir) {
                Ok(directory) => directory,
                Err(err) if not_found(&err) => return Ok(false),
                Err(err) => {
                    return Err(err.context(
                        "open the admitted run directory for descriptor-relative repair custody",
                    ));
                }
            };
        let metadata = directory.metadata().with_context(|| {
            format!(
                "stat the admitted run directory {} for the repair identity",
                self.run_dir.display()
            )
        })?;
        *slot = Some(RepairCustody {
            directory,
            identity: (metadata.dev(), metadata.ino()),
        });
        Ok(true)
    }

    /// Re-reads the run's validated journal and translates every committed
    /// record into an unstamped repair draft, re-running the suite's replay
    /// translation (the same mapping [`EvalWebServer::for_retained_run`]
    /// uses). The FULL record set is re-read, not a watermark suffix: a
    /// dropped record is a hole behind the projector's latest applied
    /// journal position (later records kept draining), and the reducer's
    /// journal-position guards make re-applying already-projected records
    /// exact no-ops. The membership seed is re-emitted first: an identical
    /// re-seed is a duplicate, and a seed that was itself dropped is
    /// restored here. The journal append is durable before its observation
    /// callback fires, so every dropped committed record is already on disk.
    ///
    /// The re-read must bind the admitted identity captured with the
    /// custody: the directory at the admitted path must still be the
    /// admitted root (device + inode — a same-path replacement with a
    /// byte-identical plan is a different run's evidence), and the re-read
    /// plan must reproduce the admitted plan digest (a different plan
    /// identity under the admitted root). Either mismatch refuses with
    /// [`RepairRefusal::IdentityReplaced`] rather than importing foreign
    /// records under the admitted run id. On platforms without
    /// descriptor-relative custody the re-read refuses closed with
    /// [`RepairRefusal::Unsupported`] rather than pretending.
    ///
    /// The read is bounded by the journal's documented caps and tolerates
    /// the live writer's torn trailing line on the latest generation, as
    /// `read_report_snapshot` documents.
    fn repair_drafts(&self, run_id: &str) -> Result<RepairRead, RepairRefusal> {
        #[cfg(unix)]
        {
            self.repair_drafts_beneath_custody(run_id)
        }
        #[cfg(not(unix))]
        {
            let _ = run_id;
            Err(RepairRefusal::Unsupported)
        }
    }

    /// The unix repair re-read beneath the held directory custody: the
    /// descriptor pins the admitted root, so a same-path replacement that
    /// slips between the identity re-verification and the read can never
    /// redirect the content NOR the generation listing (both resolve
    /// beneath the descriptor) — the re-verification classifies the
    /// replacement as a permanent refusal; the custody guarantees the bytes
    /// and their extent.
    #[cfg(unix)]
    fn repair_drafts_beneath_custody(&self, run_id: &str) -> Result<RepairRead, RepairRefusal> {
        use std::os::unix::fs::MetadataExt as _;
        // Capture custody here only as the final fallback: the producer
        // edge binds synchronously at the first committed emission and the
        // drain retries at its first sight of a committed journal record
        // (delivered or dropped), both of which precede the repair read they
        // armed. A not-yet-created directory is a transient miss — no
        // journal exists, so there is no committed loss to repair yet.
        if !self.capture_custody().map_err(|err| {
            RepairRefusal::Read(anyhow!("capture the admitted run directory custody: {err}"))
        })? {
            return Err(RepairRefusal::Read(anyhow!(
                "the admitted run directory {} does not exist yet",
                self.run_dir.display()
            )));
        }
        let slot = self
            .custody
            .lock()
            .map_err(|_| RepairRefusal::Read(anyhow!("the repair custody lock is poisoned")))?;
        let custody = slot
            .as_ref()
            .ok_or_else(|| RepairRefusal::Read(anyhow!("the repair custody was not captured")))?;
        // Re-verify the admitted path still names the captured root: a
        // replaced or removed directory never again binds the admitted run
        // identity. Permanent: repair never imports foreign records under
        // the admitted run id; the committed loss stays a typed gap.
        let metadata =
            std::fs::metadata(&self.run_dir).map_err(|_| RepairRefusal::IdentityReplaced)?;
        if !metadata.is_dir() || (metadata.dev(), metadata.ino()) != custody.identity {
            return Err(RepairRefusal::IdentityReplaced);
        }
        let snapshot =
            progress::read_report_snapshot_beneath(&custody.directory).map_err(|err| {
                RepairRefusal::Read(anyhow!("re-read the live journal for repair: {err}"))
            })?;
        let digest = snapshot.plan.digest().map_err(|err| {
            RepairRefusal::Read(anyhow!("the re-read plan does not digest: {err}"))
        })?;
        if digest != self.plan_digest {
            return Err(RepairRefusal::IdentityReplaced);
        }
        let concurrency = aiperf_eval::runs::scheduler::resolve_pools(
            &snapshot.plan.config.run_or_default(),
            aiperf_eval::runs::scheduler::HostCapacity::detect(),
        )
        .trials;
        // The follow loop's stop condition: the latest generation carries a
        // durable close record (a torn trailing close is tolerated OUT of
        // this read, so a close mid-append simply ends a later poll).
        let latest_generation_closed = snapshot.generations.last().is_some_and(|records| {
            records
                .iter()
                .any(|record| matches!(record.event, EvalJournalEvent::Closed { .. }))
        });
        let sink = Arc::new(DraftSink::default());
        let adapter = ObservationAdapter::new(sink.clone(), run_id.to_owned(), self.epoch);
        EvalRunProgress::replay(
            &adapter,
            &snapshot.order,
            concurrency,
            &snapshot.generations,
            &[],
        );
        Ok(RepairRead {
            drafts: sink.take(),
            latest_generation_closed,
        })
    }

    /// The report-publication watch of the finalization handoff: one
    /// identity-bound read of the admitted run's atomic publication
    /// (`public/current.json` → manifest → member blobs) beneath the held
    /// directory custody. The journal carries no report-published record, so
    /// the verified publication itself is the honest producer of the report
    /// axis's flip; reading it descriptor-relative (with the admitted root's
    /// device/inode re-verified first) keeps a replaced run path from
    /// redirecting the read, and the manifest's plan binding must equal the
    /// admitted root's `plan.json` bytes hash, so a foreign run's report
    /// never serves under the admitted identity. Descriptor-relative custody
    /// requires unix; elsewhere the watch refuses
    /// [`RepairRefusal::Unsupported`] exactly like the journal repair
    /// re-read.
    fn report_watch(&self) -> Result<ReportWatch, RepairRefusal> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            // Custody capture/verification mirrors the repair re-read: the
            // watch only arms once a committed close proves the directory
            // exists, but the capture edge stays the same retry posture.
            if !self.capture_custody().map_err(|err| {
                RepairRefusal::Read(anyhow!("capture the admitted run directory custody: {err}"))
            })? {
                return Err(RepairRefusal::Read(anyhow!(
                    "the admitted run directory {} does not exist yet",
                    self.run_dir.display()
                )));
            }
            let slot = self
                .custody
                .lock()
                .map_err(|_| RepairRefusal::Read(anyhow!("the repair custody lock is poisoned")))?;
            let custody = slot.as_ref().ok_or_else(|| {
                RepairRefusal::Read(anyhow!("the repair custody was not captured"))
            })?;
            let metadata =
                std::fs::metadata(&self.run_dir).map_err(|_| RepairRefusal::IdentityReplaced)?;
            if !metadata.is_dir() || (metadata.dev(), metadata.ino()) != custody.identity {
                return Err(RepairRefusal::IdentityReplaced);
            }
            Ok(read_publication_beneath(&custody.directory))
        }
        #[cfg(not(unix))]
        {
            Err(RepairRefusal::Unsupported)
        }
    }
}

/// One report-publication watch outcome beneath the admitted root's custody.
// Constructed only by the unix custody read; the non-unix watch arm refuses
// `Unsupported` without one.
#[cfg_attr(not(unix), allow(dead_code))]
enum ReportWatch {
    /// A verified publication binds the admitted plan identity: the report
    /// axis flips to `Available` with the publisher's pointer identity.
    Published {
        /// The published report generation ordinal (`ReportPointer.generation`).
        generation: u64,
        /// SHA-256 of the exact serialized generation manifest
        /// (`ReportPointer.manifest_sha256`).
        manifest_sha256: String,
        /// The highest journal generation the publication's manifest binds
        /// (its journal-prefix coverage — a different ordinal space from
        /// `generation`). The projection's staleness derivation compares this
        /// against the latest durably closed journal generation.
        covered_journal_generation: u32,
    },
    /// No publication exists beneath the admitted root yet — the axis stays
    /// `Pending`; the operator may still publish (`eval report`).
    Unpublished,
    /// A publication exists but failed verification (integrity, structure,
    /// or the admitted plan binding) — a failed final fetch: the axis
    /// presents `Unavailable` and the watch continues so a repaired
    /// republication reconciles.
    Failed(TypedReason),
}

/// The pointer's byte bound (mirrors the publisher's own read bound for
/// `current.json`).
#[cfg(unix)]
const MAX_POINTER_BYTES: u64 = 4096;

/// The plan binding's byte bound (mirrors the publisher's own read bound for
/// `plan.json`: `aiperf_eval::runs::reporting::generation` hashes the file under a
/// 16 MiB cap).
#[cfg(unix)]
const MAX_PUBLICATION_PLAN_BYTES: u64 = 16 << 20;

/// The generation manifest's byte bound (mirrors the publisher's
/// `MAX_MANIFEST_BYTES`, which it keeps private).
#[cfg(unix)]
const MAX_PUBLICATION_MANIFEST_BYTES: u64 = 1 << 20;

/// Why one descriptor-relative publication member read failed. `NotFound` on
/// `public/` or `current.json` means no publication exists yet — the pending
/// axis, not a failure; every other defect is a failed fetch.
#[cfg(unix)]
enum PublicationRead {
    /// The member does not exist.
    NotFound,
    /// The member failed its bounded, no-follow read (the content-free
    /// reason is presented, never the path or the io error).
    Failed(&'static str),
}

/// Reads one publication member descriptor-relative from the held custody,
/// bounded and no-follow; oversize refuses, never truncates.
#[cfg(unix)]
fn read_publication_member(
    directory: &std::fs::File,
    name: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, PublicationRead> {
    use std::io::Read as _;
    let file = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, name).map_err(
        |error| {
            if not_found(&error) {
                PublicationRead::NotFound
            } else {
                PublicationRead::Failed("a publication member is not a readable regular file")
            }
        },
    )?;
    let mut bytes = Vec::new();
    if file.take(max_bytes + 1).read_to_end(&mut bytes).is_err() {
        return Err(PublicationRead::Failed(
            "a publication member could not be read",
        ));
    }
    if bytes.len() as u64 > max_bytes {
        return Err(PublicationRead::Failed(
            "a publication member exceeds its byte bound",
        ));
    }
    Ok(bytes)
}

/// Reads and verifies the admitted run's report publication beneath the held
/// directory custody: the atomic pointer, the manifest it names (digest,
/// schema, structure, ordinal, and the admitted plan binding), and every
/// allowlisted member blob (exact bytes and digest) — the descriptor-relative
/// mirror of `aiperf_eval::runs::reporting::generation::read_current` /
/// `read_generation`. The plan binding is the manifest's `plan_sha256`
/// against the admitted root's `plan.json` BYTES, read descriptor-relative
/// like every member — the publisher and the detached seal's recovery both
/// bind the raw file hash (the canonical plan digest is the journal's
/// identity, enforced by the journal repair re-read, and is strictly weaker:
/// distinct bytes can share it). A publication consumed from an earlier
/// journal prefix (the run's pre-regrade completion, or a post-mortem
/// `eval report` over an unclosed journal — a live run's held writer lock
/// bars anything mid-run) is still that publication's verified identity; the
/// run's later publication over the newer lineage supersedes it by
/// generation ordinal.
/// Every failure is content-free: no protected paths, no io error text, no
/// publication bytes in the reason.
#[cfg(unix)]
fn read_publication_beneath(directory: &std::fs::File) -> ReportWatch {
    use sha2::Digest as _;
    fn failed(reason: &'static str) -> ReportWatch {
        ReportWatch::Failed(TypedReason::new(ReasonCode::Other, Some(reason)))
    }
    let public = match aiperf_core::fsio::artifact_file::open_directory_at(directory, "public") {
        Ok(public) => public,
        Err(error) if not_found(&error) => return ReportWatch::Unpublished,
        Err(_) => return failed("the publication directory is not a readable directory"),
    };
    let pointer_bytes = match read_publication_member(&public, "current.json", MAX_POINTER_BYTES) {
        Ok(bytes) => bytes,
        Err(PublicationRead::NotFound) => return ReportWatch::Unpublished,
        Err(PublicationRead::Failed(reason)) => return failed(reason),
    };
    let pointer: ReportPointer = match serde_json::from_slice(&pointer_bytes) {
        Ok(pointer) => pointer,
        Err(_) => return failed("the publication pointer does not parse"),
    };
    if pointer.schema != POINTER_SCHEMA || !is_sha256(&pointer.manifest_sha256) {
        return failed("the publication pointer's identity is invalid");
    }
    let generations =
        match aiperf_core::fsio::artifact_file::open_directory_at(&public, "generations") {
            Ok(generations) => generations,
            Err(error) if not_found(&error) => {
                return failed("the publication's generation directory is missing");
            }
            Err(_) => return failed("the publication's generation directory is not readable"),
        };
    let manifest_bytes = match read_publication_member(
        &generations,
        &format!("{}.json", pointer.generation),
        MAX_PUBLICATION_MANIFEST_BYTES,
    ) {
        Ok(bytes) => bytes,
        Err(PublicationRead::NotFound) => {
            return failed("the publication's generation manifest is missing");
        }
        Err(PublicationRead::Failed(reason)) => return failed(reason),
    };
    if format!("{:x}", sha2::Sha256::digest(&manifest_bytes)) != pointer.manifest_sha256 {
        return failed("the publication's manifest digest does not match its pointer");
    }
    let manifest: ReportGeneration = match serde_json::from_slice(&manifest_bytes) {
        Ok(manifest) => manifest,
        Err(_) => return failed("the publication's generation manifest does not parse"),
    };
    if manifest.validate().is_err() || manifest.generation != pointer.generation {
        return failed("the publication's generation manifest is invalid");
    }
    let plan_bytes =
        match read_publication_member(directory, "plan.json", MAX_PUBLICATION_PLAN_BYTES) {
            Ok(bytes) => bytes,
            Err(PublicationRead::NotFound) => {
                return failed("the admitted root's plan is not a readable regular file");
            }
            Err(PublicationRead::Failed(reason)) => return failed(reason),
        };
    if format!("{:x}", sha2::Sha256::digest(&plan_bytes)) != manifest.projection.plan_sha256 {
        return failed("the publication does not bind the admitted run identity");
    }
    let blobs = match aiperf_core::fsio::artifact_file::open_directory_at(&public, "blobs") {
        Ok(blobs) => blobs,
        Err(error) if not_found(&error) => {
            return failed("the publication's blob directory is missing");
        }
        Err(_) => return failed("the publication's blob directory is not readable"),
    };
    for member in manifest.projection.members.values() {
        let bytes = match read_publication_member(&blobs, &member.sha256, member.bytes) {
            Ok(bytes) => bytes,
            Err(PublicationRead::NotFound) => {
                return failed("a publication member is missing");
            }
            Err(PublicationRead::Failed(reason)) => return failed(reason),
        };
        if bytes.len() as u64 != member.bytes
            || format!("{:x}", sha2::Sha256::digest(&bytes)) != member.sha256
        {
            return failed("a publication member's content fails its integrity check");
        }
    }
    // The manifest validated dense-from-0, strictly increasing prefixes, so
    // the last prefix's ordinal is the publication's journal coverage.
    let Some(covered) = manifest.projection.journal_prefixes.last() else {
        return failed("the publication's generation manifest is invalid");
    };
    let covered_journal_generation = covered.generation;
    ReportWatch::Published {
        generation: pointer.generation,
        manifest_sha256: pointer.manifest_sha256,
        covered_journal_generation,
    }
}

/// One serving-edge report-axis draft (validated-artifact authority, run
/// entity): the finalization handoff's typed fact. The reducer's report
/// guard keys on the payload content, not the entity revision; the queue's
/// sequence authority stamps the transport order.
fn publication_draft(
    run_id: &str,
    epoch: ObservationEpoch,
    payload: ObservationPayload,
) -> EnvelopeDraft {
    EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: epoch,
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::ValidatedArtifact,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload,
    }
}

/// The shared explanation every descriptor-custody refusal presents on a
/// platform without descriptor-relative run-directory custody: the
/// publication watch's permanent refusal, the retained admission's
/// report-axis draft, and the capability map all carry the SAME text, so
/// the presentation never contradicts itself across axes.
const CUSTODY_REQUIRES_UNIX: &str =
    "descriptor-relative run-directory custody requires a unix platform";

/// Captures descriptor-relative custody of the retained run directory at
/// admission (the `eval view` edge): the admitted root is opened no-follow
/// ONCE and its (device, inode) recorded, and every admission read — the
/// journal snapshot AND the publication verification — resolves beneath the
/// held descriptor, so a same-path replacement (even a byte-identical plan
/// over a different journal) landing anywhere after the capture can never
/// mix a successor's evidence into the admitted root's view. The custody is
/// handed to an unresolved run's follow repair unchanged
/// ([`JournalRepair::bind_with_custody`]), so the whole retained view shares
/// ONE admission identity.
#[cfg(unix)]
fn capture_retained_custody(run_dir: &Path) -> anyhow::Result<RepairCustody> {
    use std::os::unix::fs::MetadataExt as _;
    let directory =
        aiperf_core::fsio::artifact_file::open_directory_no_follow(run_dir).map_err(|err| {
            anyhow!(
                "open the retained run directory {} for descriptor-relative custody: {err}",
                run_dir.display()
            )
        })?;
    let metadata = directory.metadata().with_context(|| {
        format!(
            "stat the retained run directory {} for the admission identity",
            run_dir.display()
        )
    })?;
    Ok(RepairCustody {
        directory,
        identity: (metadata.dev(), metadata.ino()),
    })
}

/// The construction-time publication read for a retained run (`eval view`):
/// one verified read of the atomic publication BENEATH THE ADMISSION
/// CUSTODY — the same descriptor-relative verification
/// ([`read_publication_beneath`]: pointer, manifest, and member digests all
/// verify) the report watch performs — bound to the admitted plan identity.
/// Reading beneath the admission's held descriptor, never the path, is the
/// retained half of the finalization handoff's identity binding: a same-path
/// replacement carrying a same-plan publication can never project the
/// successor's verified report beside the admitted root's replayed
/// lifecycle. Returns the typed observation to project: `ReportFinalized`
/// for a verified publication, `ReportUnavailable` for a failed fetch, and
/// `None` (the axis stays `Pending`) when no publication exists — the run
/// may still be finishing, or the operator may publish later. Reasons are
/// content-free: the publisher's error text can carry paths.
#[cfg(unix)]
fn retained_publication_beneath(directory: &std::fs::File) -> Option<ObservationPayload> {
    match read_publication_beneath(directory) {
        ReportWatch::Published {
            generation,
            manifest_sha256,
            covered_journal_generation,
        } => Some(ObservationPayload::ReportFinalized {
            generation,
            sha256: manifest_sha256,
            covered_journal_generation,
        }),
        ReportWatch::Unpublished => None,
        ReportWatch::Failed(reason) => Some(ObservationPayload::ReportUnavailable { reason }),
    }
}

/// The product of one repair journal re-read: the replayed drafts plus
/// whether the latest generation carried a durable close record. The
/// retained viewer's follow loop stops on it — a durably closed run stays
/// fully static; the live repair path ignores it (a live run's close never
/// ends its own observation).
struct RepairRead {
    drafts: Vec<EnvelopeDraft>,
    latest_generation_closed: bool,
}

/// The shared server state behind every connection.
struct ServerState {
    /// The one admitted run's id (URL-unreserved, validated).
    run_id: String,
    /// The projection, single-writer via the drain task; route handlers lock
    /// it only for consistent snapshot/cursor reads.
    projector: Arc<Mutex<Projector>>,
    /// Pre-serialized wire frames (`event`, `heartbeat`) for all subscribers.
    frames: broadcast::Sender<String>,
    /// Per-connection shutdown signal (server stop closes subscriber sockets).
    shutdown: watch::Receiver<bool>,
    /// Retained mode with no close record: the run ended without a durable
    /// close/terminal receipt, so execution presents `Unresolved`, never
    /// `Running` (a finished process without a close record is
    /// unresolved, not complete).
    retained_unresolved: bool,
    /// The projection never changes after construction (a durably closed
    /// retained run or a terminal single-trial view runs no drain): the
    /// retained window IS the whole history, so the subscription bridge
    /// replays from the projection's origin — a fresh client's snapshot
    /// boundary sits ABOVE the admission-time replay, and the window-only
    /// evidence publications minted at admission would otherwise never reach
    /// it (the snapshot cannot carry them). Live and followed runs bridge
    /// from the client's own boundary instead.
    static_replay: bool,
    /// The precomputed CSP header value (carries the bound port).
    csp: HeaderValue,
    /// The bind the listener actually holds, port resolved: the authority rule
    /// the `Host`/`Origin` guards apply.
    bind: WebBind,
    /// The serving edge's receipt-time clock.
    clock: Arc<SystemWallClock>,
    /// The serving edge's run-summary entity revision counter (the summary
    /// dimension's monotone guard; emission order is serialized by the drain
    /// task).
    summary_revision: AtomicU64,
    /// The journal repair source: a live run's drop-repair re-read, or an
    /// unresolved retained run's follow source (its drain polls the journal
    /// tail through the same machinery). `None` serves committed losses as
    /// typed gaps only — attaches with no journal to replay, and retained
    /// runs already durably closed at construction (they stay fully static).
    repair: Option<Arc<JournalRepair>>,
    /// The permissioned evidence surface beneath the admitted run directory
    /// (the `/evidence/{opaque_reference}` route and the serving edge's
    /// reference mint). `None` only for attaches that name no run directory
    /// (no repair source); the route then fails closed with a typed
    /// `unavailable`. Shared cheaply with the drain's mint tasks.
    // Read only by the unix evidence route and mint; on other platforms the
    // route refuses closed without consulting it — the same allowance the
    // descriptor-custody refusal variants carry.
    #[cfg_attr(not(unix), allow(dead_code))]
    evidence: Option<Arc<EvidenceSurface>>,
}

/// The loopback eval-observation server for one admitted run.
///
/// Construct with [`EvalWebServer::for_live_run`] (a running suite: the CLI
/// lane hands over the shared projector and the producer-side queue) or
/// [`EvalWebServer::for_retained_run`] (an offline `eval view` of a validated
/// run directory, replayed into a fresh projector). Both bind an ephemeral
/// loopback port immediately; [`EvalWebServer::url`] is the page URL.
///
/// The server owns a dedicated thread with its own current-thread Tokio
/// runtime driving accept, drain, and heartbeat; construction needs no
/// ambient runtime and the server lives until it is shut down or dropped, so
/// the viewer survives the run's execution phase (final report included).
///
/// Shutdown: [`EvalWebServer::shutdown`] stops accepting, drains the queue
/// once more, closes subscriber sockets, and joins the thread. Dropping
/// without `shutdown()` does the same (the tasks all observe the shutdown
/// signal, so the join is prompt).
pub struct EvalWebServer {
    url: String,
    shutdown: watch::Sender<bool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl EvalWebServer {
    /// Serves a live run: the caller's projector (same run id, fixed
    /// observation epoch, capability map, clock) plus the run's wire
    /// transport — the bounded frame channel the suite's `EvalRunEventV2`
    /// producer emits into. The server's drain task decodes and reduces
    /// queued frames (`wire::WebWireReducer`) into observation drafts,
    /// applies them through the projection queue (its stamping, coalescing
    /// and drop accounting are unchanged) and broadcasts them to
    /// subscribers.
    ///
    /// `repair` is the live run's journal repair source: when the transport
    /// or the projection queue drops a committed-class observation under
    /// contention, the drain re-reads the directory's validated journal and
    /// re-applies the committed record set (idempotent by journal position),
    /// restoring the dropped lifecycle. The re-read binds the admitted plan
    /// digest carried by the source and holds descriptor-relative custody of
    /// the admitted run directory (captured at attach for an existing
    /// directory; for a fresh run — the suite creates the directory
    /// exclusively AFTER attach — synchronously at the producer edge's FIRST
    /// committed-class emission via the frame channel's committed-lifecycle
    /// hook, with the drain's first sight of a committed journal record as
    /// the retry edge): a replaced run directory fails repair closed instead
    /// of importing foreign records under the admitted run id. `None` leaves
    /// committed losses surfaced as typed gaps without repair — only for
    /// attaches with no journal to replay.
    ///
    /// The repair source's admitted run directory also backs the
    /// permissioned evidence route (the evidence scope shares the admitted
    /// directory's identity); `None` leaves the route failing closed with a
    /// typed `unavailable`.
    ///
    /// # Errors
    ///
    /// Fails closed when the run id violates its bounds or the
    /// URL-unreserved rule, when the projector's run id does not match, when
    /// the projector lock is held at construction, or when the loopback
    /// bind/server thread fails.
    pub fn for_live_run(
        bind: WebBind,
        run_id: String,
        projector: Arc<Mutex<Projector>>,
        queue: Arc<BoundedObservationQueue>,
        frames: FrameReceiver,
        producer_edge: &FrameChannel,
        repair: Option<LiveRepairSource<'_>>,
    ) -> anyhow::Result<Self> {
        validate_served_run_id(&run_id)?;
        let repair_run_dir = repair.as_ref().map(|source| source.run_dir.to_owned());
        let (repair, reducer) = {
            // try_lock, never blocking_lock: construction must also work from
            // within an existing runtime, where blocking_lock panics.
            let guard = projector
                .try_lock()
                .map_err(|_| anyhow!("the projector lock is held at server construction"))?;
            anyhow::ensure!(
                guard.run().run_id == run_id,
                "the projector's run id does not match the served run id"
            );
            let reducer = wire::WebWireReducer::new(guard.epoch());
            let repair: Option<Arc<JournalRepair>> = repair
                .map(|source| {
                    JournalRepair::bind(
                        source.run_dir,
                        guard.epoch(),
                        source.plan_digest.to_owned(),
                    )
                    .map(Arc::new)
                })
                .transpose()?;
            (repair, reducer)
        };
        // The evidence surface adopts the repair source's shared custody cell
        // (never a pathname open): the producer-edge's first-committed-
        // emission bind is the evidence edge's custody handoff too.
        #[cfg(unix)]
        let evidence = match (&repair, &repair_run_dir) {
            (Some(repair), Some(run_dir)) => Some(Arc::new(EvidenceSurface::adopted(
                repair.custody_cell(),
                run_dir.clone(),
            ))),
            _ => None,
        };
        #[cfg(not(unix))]
        let evidence = repair_run_dir.map(|_| Arc::new(EvidenceSurface::unavailable()));
        // The producer-edge custody bind: the FIRST committed-class emission
        // proves the suite created the admitted root and binds custody
        // synchronously on the producer's commit path — never in the async
        // drain, whose later bind a create→replace racing the drain pass
        // could capture a successor directory through. See
        // [`JournalRepair::register_producer_edge_bind`].
        #[cfg(unix)]
        if let Some(repair) = &repair {
            repair.register_producer_edge_bind(producer_edge);
        }
        #[cfg(not(unix))]
        let _ = producer_edge;
        let clock = Arc::new(SystemWallClock::new());
        Self::start(
            bind,
            run_id,
            projector,
            Some(queue),
            Some((frames, reducer)),
            false,
            clock,
            repair,
            false,
            evidence,
        )
    }

    /// Serves a retained run directory offline (`eval view RUN_DIR`): the
    /// validated journal is replayed into a fresh projector through the
    /// eval-scheduler progress read path, the run identity binds the plan digest
    /// (never the reusable path string), and execution presents `Finished`
    /// only when the latest generation carries a durable close record —
    /// otherwise `Unresolved`.
    ///
    /// Admission custody (unix): the admitted root's descriptor custody is
    /// captured BEFORE any admission read (`capture_retained_custody`), and
    /// BOTH the initial journal replay
    /// (`progress::read_report_snapshot_beneath`) AND the construction-time
    /// publication verification (`retained_publication_beneath`) read
    /// descriptor-relative beneath that ONE held handle — a same-path
    /// replacement, even a byte-identical plan over a different journal,
    /// landing between the two reads can never project the successor's
    /// verified report beside the admitted root's replayed lifecycle. An
    /// unresolved run's follow repair binds the SAME custody
    /// (`JournalRepair::bind_with_custody`) rather than re-capturing the
    /// path at a later edge. Non-unix has no descriptor-relative custody:
    /// the journal replay stays a pathname read (the static viewer's base
    /// function), but the publication read refuses with the platform's typed
    /// reason rather than pretending an identity-bound verification — the
    /// same refusal posture the repair re-read and the publication watch
    /// take there.
    ///
    /// Follow (`eval view` follows committed progress when
    /// available): a run whose journal lacks a durable close may still be
    /// written by a live process, so the viewer keeps a drain task that
    /// polls the journal tail on a few-second cadence and applies new
    /// records through the same identity-bound, journal-ordered repair
    /// machinery the live drop-repair uses (the re-read binds the admitted
    /// plan digest AND holds descriptor-relative custody of the admitted
    /// root; re-application is idempotent by journal position, so each poll
    /// replays the full validated record set harmlessly). New terminals and
    /// the durable close reach connected viewers as ordinary frames; once
    /// the close is read the run is static and the follow stops. The initial
    /// replay is stamped through the follow queue's sequence authority, so
    /// follow repair blocks continue the same dense transport sequence
    /// space.
    ///
    /// # Errors
    ///
    /// Fails closed when the run directory fails validation (strict plan,
    /// contiguous bounded journal generations, digest binding), when a
    /// replayed record violates the run's observation identity, or on the
    /// same bind/runtime failures as [`EvalWebServer::for_live_run`].
    pub fn for_retained_run(bind: WebBind, run_dir: &Path) -> anyhow::Result<Self> {
        // Custody first: both admission reads resolve beneath this one
        // handle, and an unresolved run's follow repair re-binds it below.
        #[cfg(unix)]
        let custody = capture_retained_custody(run_dir)?;
        #[cfg(unix)]
        let snapshot = progress::read_report_snapshot_beneath(&custody.directory)
            .map_err(|err| anyhow!("invalid retained run directory: {err}"))?;
        #[cfg(not(unix))]
        let snapshot = progress::read_report_snapshot(run_dir)
            .map_err(|err| anyhow!("invalid retained run directory: {err}"))?;
        let digest = snapshot
            .plan
            .digest()
            .map_err(|err| anyhow!("the retained plan does not digest: {err}"))?;
        let run_id = digest.clone();
        validate_served_run_id(&run_id)?;
        let concurrency = aiperf_eval::runs::scheduler::resolve_pools(
            &snapshot.plan.config.run_or_default(),
            aiperf_eval::runs::scheduler::HostCapacity::detect(),
        )
        .trials;
        // Execution is Finished only with a durable close record on the
        // latest generation; a process that ended without one is Unresolved.
        let closed = snapshot.generations.last().is_some_and(|records| {
            records
                .iter()
                .any(|record| matches!(record.event, EvalJournalEvent::Closed { .. }))
        });
        let sink = Arc::new(DraftSink::default());
        let adapter = ObservationAdapter::new(sink.clone(), run_id.clone(), ObservationEpoch(0));
        EvalRunProgress::replay(
            &adapter,
            &snapshot.order,
            concurrency,
            &snapshot.generations,
            &[],
        );
        let clock = Arc::new(SystemWallClock::new());
        let mut projector = Projector::new(
            RunIdentity {
                run_id: run_id.clone(),
                deployment: None,
            },
            ObservationEpoch(0),
            retained_capabilities(),
            clock.clone(),
        )
        .map_err(|err| anyhow!("the retained run identity fails its bounds: {err}"))?;
        // The queue is created whether or not the run follows: its sequence
        // authority stamps the initial replay WITHOUT queueing (committed
        // lifecycle is never droppable), so a followed run's repair blocks
        // continue the same dense transport sequence space.
        let queue = Arc::new(BoundedObservationQueue::new());
        let mut initial = sink.take();
        // The finalization handoff at admission: one verified read of the atomic publication BENEATH THE
        // ADMISSION CUSTODY, so a retained run whose report already exists
        // opens with the authoritative identity projected — and the report
        // can never come from a successor directory that replaced the
        // admitted root between the snapshot and this read. A run with no
        // publication stays `Pending` (an unresolved run's follow watch
        // keeps observing; a durably closed run is static — reopen the
        // viewer after a later publication), and a failed verification
        // presents `Unavailable` with the rows retained. Off unix the read
        // refuses with the platform's typed reason rather than pretending an
        // identity-bound verification.
        #[cfg(unix)]
        let publication = retained_publication_beneath(&custody.directory);
        #[cfg(not(unix))]
        let publication = Some(ObservationPayload::ReportUnavailable {
            reason: TypedReason::new(ReasonCode::Other, Some(CUSTODY_REQUIRES_UNIX)),
        });
        if let Some(payload) = publication {
            initial.push(publication_draft(&run_id, ObservationEpoch(0), payload));
        }
        let receipt_ns = clock.now_ns();
        // The admission custody moves into the shared cell the evidence
        // surface adopts (never a pathname reopen) and the unresolved run's
        // follow repair re-binds: the whole retained view shares ONE admitted
        // identity. The mint itself is unix-only (the scope's
        // descriptor-relative custody has no portable equivalent).
        #[cfg(unix)]
        let custody_cell = Arc::new(StdMutex::new(Some(custody)));
        #[cfg(unix)]
        let evidence = Some(Arc::new(EvidenceSurface::adopted(
            custody_cell.clone(),
            run_dir.to_owned(),
        )));
        #[cfg(not(unix))]
        let evidence = Some(Arc::new(EvidenceSurface::unavailable()));
        // The retained admission's evidence mint (unix): every replayed
        // terminal is a NEW fact on the fresh projection (the replay is
        // journal-ordered onto an empty state), so the trial's references
        // mint once at its terminal — the full evidence set, including an
        // external agent's phase-end capture. The publication drafts stamp
        // and apply after the replay through the queue's one sequence
        // authority, so the retained window carries them in order. (The
        // seal's early-availability set is the terminal set's subset;
        // replaying history has no "early".)
        #[cfg(unix)]
        let mut evidence_drafts: Vec<EnvelopeDraft> = Vec::new();
        for mut envelope in queue.stamp_repair_block(initial) {
            // The replayed journal's process-relative append time is never a
            // receipt time; unstamped envelopes are stamped at this edge.
            if envelope.observed_at_ns == 0 {
                envelope.observed_at_ns = receipt_ns;
            }
            projector.apply(&envelope).map_err(|err| {
                anyhow!("the retained journal violates the run's observation identity: {err}")
            })?;
            #[cfg(unix)]
            if let ObservationPayload::TrialFinished { record, .. } = &envelope.payload
                && let EntityId::Trial { trial } = &envelope.entity_id
                && let Some(surface) = &evidence
                && let Some(refs) =
                    mint_trial_evidence(surface, trial, &terminal_mint_targets(record))
            {
                evidence_drafts.push(evidence_publication_draft(
                    &run_id,
                    ObservationEpoch(0),
                    trial,
                    refs,
                ));
            }
        }
        #[cfg(unix)]
        for mut envelope in queue.stamp_repair_block(evidence_drafts) {
            // The publication's per-entity revision is the serving edge's
            // one sequence authority's stamp (see the drain's mint pass).
            envelope.entity_revision = EntityRevision(envelope.stream_sequence.0);
            if envelope.observed_at_ns == 0 {
                envelope.observed_at_ns = receipt_ns;
            }
            projector.apply(&envelope).map_err(|err| {
                anyhow!(
                    "the retained evidence publication violates the run's observation identity: {err}"
                )
            })?;
        }
        // An unresolved run follows its journal through the same
        // identity-bound repair source a live run's drop-repair uses, bound
        // to the admission's OWN custody (never a re-capture of the path at
        // this later edge); a durably closed run runs no drain at all and
        // stays fully static.
        let (queue, repair) = if closed {
            (None, None)
        } else {
            #[cfg(unix)]
            let repair = Arc::new(JournalRepair::bind_with_custody(
                run_dir,
                ObservationEpoch(0),
                digest,
                custody_cell.clone(),
            ));
            #[cfg(not(unix))]
            let repair = Arc::new(JournalRepair::bind(run_dir, ObservationEpoch(0), digest)?);
            (Some(queue), Some(repair))
        };
        Self::start(
            bind,
            run_id,
            Arc::new(Mutex::new(projector)),
            queue,
            // A retained run has no live producer: nothing pumps a frame
            // transport, and the journal replay above fed the projection.
            None,
            !closed,
            clock,
            repair,
            !closed,
            evidence,
        )
    }

    /// Serves a retained single-trial (direct-terminal) run directory
    /// offline — the presenter adapter for `eval view RUN_DIR` on an
    /// `aiperf.eval.direct-terminal-plan/1` run. The route has no journal and
    /// no suite services, so the projection is built from the two validated
    /// artifacts the directory carries:
    ///
    /// - the strict [`TerminalPlanV1`] seeds the membership — exactly its own
    ///   `trial_key`'s single repetition, never inferred from rows; and
    /// - the canonical typed closure (`trial.json` at the plan's trial
    ///   coordinates) projects the trial's terminal under the closure
    ///   lifecycle authority (the closure is the durable record on this
    ///   route — never a journal position), with its classification derived
    ///   under the report reader's semantics for the same record.
    ///
    /// A completed closure closes the execution axis (`Finished`); an
    /// interrupted or absent disposition keeps it `Unresolved`
    /// ("a finished process without a close/terminal receipt remains
    /// interrupted or unresolved, not complete"), as does a run with no
    /// closure at all. The report axis never pends forever on this static
    /// route: a verified suite-style publication (which the terminal route
    /// never writes) would resolve it, anything else presents `Unavailable`
    /// with the typed not-configured reason. The run is static — no
    /// follow/drain ever runs — and the evidence surface attaches exactly as
    /// in the retained arm, so the closure's terminal mints the serving
    /// edge's evidence references (validated-artifact authority).
    ///
    /// Admission custody (unix) mirrors the retained arm: the admitted root's
    /// descriptor custody is captured BEFORE any admission read and the plan,
    /// ownership probe, closure, and publication reads all resolve beneath
    /// that one held handle. Non-unix reads are bounded pathname reads (the
    /// retained arm's posture) with the custody-bound edges refusing typed.
    ///
    /// # Errors
    ///
    /// Fails closed when the directory is not a valid terminal run (strict
    /// plan, no foreign suite inputs), when a present closure fails
    /// validation or contradicts the plan's coordinates, when a replayed
    /// draft violates the run's observation identity, or on the same
    /// bind/runtime failures as [`EvalWebServer::for_retained_run`].
    pub fn for_terminal_run(bind: WebBind, run_dir: &Path) -> anyhow::Result<Self> {
        // Custody first: every admission read resolves beneath this one
        // handle, exactly as in the retained arm.
        #[cfg(unix)]
        let custody = capture_retained_custody(run_dir)?;
        #[cfg(unix)]
        let plan_bytes = {
            use std::io::Read as _;
            let file = aiperf_core::fsio::artifact_file::open_regular_file_at(
                &custody.directory,
                "plan.json",
            )
            .context("open the terminal run's plan beneath the admission custody")?;
            let mut bytes = Vec::new();
            file.take(MAX_TERMINAL_PLAN_BYTES + 1)
                .read_to_end(&mut bytes)
                .context("read the terminal run's plan")?;
            anyhow::ensure!(
                bytes.len() as u64 <= MAX_TERMINAL_PLAN_BYTES,
                "the terminal run's plan exceeds its byte bound"
            );
            bytes
        };
        #[cfg(not(unix))]
        let plan_bytes = super::read_bounded_eval_file(&run_dir.join("plan.json"), "plan.json")?;
        // The admission read itself classifies: the caller's routing read
        // grants no authority, and a directory swapped between the two fails
        // here closed.
        if !matches!(classify_plan(&plan_bytes), Ok(PlanArtifactKind::Terminal)) {
            return Err(anyhow!(
                "invalid terminal run directory: plan.json is not a direct-terminal plan"
            ));
        }
        let plan = TerminalPlanV1::from_slice(&plan_bytes).map_err(|_| {
            anyhow!("invalid terminal run directory: plan.json is not a valid direct-terminal plan")
        })?;
        #[cfg(unix)]
        refuse_suite_inputs_beneath(&custody.directory)?;
        #[cfg(not(unix))]
        refuse_suite_inputs(run_dir)?;
        // The run identity binds the exact admitted plan bytes — never the
        // reusable path string (the evidence scope's own binding revalidates
        // the same bytes at every operation).
        let run_id = {
            use sha2::Digest as _;
            format!("{:x}", sha2::Sha256::digest(&plan_bytes))
        };
        validate_served_run_id(&run_id)?;
        let trial = plan.fields().trial_key.clone();
        #[cfg(unix)]
        let closure = read_terminal_closure_beneath(&custody.directory, &trial)?;
        #[cfg(not(unix))]
        let closure = read_terminal_closure(run_dir, &trial)?;
        // The finalization handoff for a static terminal run: one verified
        // publication read beneath the admission custody (the retained arm's
        // construction-time read). The terminal route publishes no suite
        // report, so an unpublished read presents `Unavailable` with the
        // typed not-configured reason — never `Pending` on a run that cannot
        // publish. Off unix the read refuses with the platform's typed
        // reason, mirroring the retained arm.
        #[cfg(unix)]
        let publication = retained_publication_beneath(&custody.directory);
        #[cfg(not(unix))]
        let publication = Some(ObservationPayload::ReportUnavailable {
            reason: TypedReason::new(ReasonCode::Other, Some(CUSTODY_REQUIRES_UNIX)),
        });
        // The publication read produces only report-axis payloads
        // (`ReportFinalized` or `ReportUnavailable`).
        let (report_capability, report_payload) = match publication {
            Some(payload) => (custody_serving_capability(), payload),
            None => {
                let reason =
                    TypedReason::new(ReasonCode::NotConfigured, Some(TERMINAL_REPORT_UNPUBLISHED));
                (
                    CapabilityStatus::Unavailable {
                        reason: reason.clone(),
                    },
                    ObservationPayload::ReportUnavailable { reason },
                )
            }
        };
        let clock = Arc::new(SystemWallClock::new());
        let mut projector = Projector::new(
            RunIdentity {
                run_id: run_id.clone(),
                deployment: None,
            },
            ObservationEpoch(0),
            terminal_capabilities(report_capability),
            clock.clone(),
        )
        .map_err(|err| anyhow!("the terminal run identity fails its bounds: {err}"))?;
        // The queue's sequence authority stamps the admission replay WITHOUT
        // queueing (committed lifecycle is never droppable); the run is
        // static, so no queue reaches the server.
        let queue = Arc::new(BoundedObservationQueue::new());
        let mut drafts = vec![EnvelopeDraft {
            run_id: run_id.clone(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(0),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            // Synthesized from the plan, never journaled — the suite replay's
            // membership seed carries no journal position either.
            journal: None,
            payload: ObservationPayload::MembershipSeeded {
                repetitions: vec![trial.repetition.clone()],
                concurrency: 1,
            },
        }];
        // The closure-derived lifecycle: the closure record is the durable
        // terminal fact on this route, so it projects under the closure
        // lifecycle authority (never a journal position), ordered by the
        // presentation's own dense entity-revision sequence.
        let mut closed = None;
        if let Some(closure) = &closure {
            // The retained replay projects no start record (the route's
            // journal-less durable record is the closure): the terminal holds
            // the dense sequence's first position.
            let (closure_drafts, close) =
                terminal_closure_drafts(&run_id, ObservationEpoch(0), &trial, closure, 0)?;
            drafts.extend(closure_drafts);
            closed = close;
        }
        drafts.push(publication_draft(
            &run_id,
            ObservationEpoch(0),
            report_payload,
        ));
        let receipt_ns = clock.now_ns();
        // The evidence surface adopts the admission's held custody through
        // the shared cell (never a pathname reopen), so the closure's
        // terminal mints against the admitted identity; the mint itself is
        // unix-only (the scope's descriptor-relative custody has no portable
        // equivalent).
        #[cfg(unix)]
        let evidence = Some(Arc::new(EvidenceSurface::adopted(
            Arc::new(StdMutex::new(Some(custody))),
            run_dir.to_owned(),
        )));
        #[cfg(not(unix))]
        let evidence = Some(Arc::new(EvidenceSurface::unavailable()));
        #[cfg(unix)]
        let mut evidence_drafts: Vec<EnvelopeDraft> = Vec::new();
        for mut envelope in queue.stamp_repair_block(drafts) {
            // The replay's process-relative time is never a receipt time;
            // unstamped envelopes are stamped at this edge.
            if envelope.observed_at_ns == 0 {
                envelope.observed_at_ns = receipt_ns;
            }
            projector.apply(&envelope).map_err(|err| {
                anyhow!("the terminal closure violates the run's observation identity: {err}")
            })?;
            // The closure's terminal mints the full evidence set once (the
            // agent-stage set plus the phase-end capture set; a target whose
            // evidence the trial does not hold is absent, never
            // fabricated).
            #[cfg(unix)]
            if let ObservationPayload::TrialFinished { record, .. } = &envelope.payload
                && let EntityId::Trial {
                    trial: finished, ..
                } = &envelope.entity_id
                && let Some(surface) = &evidence
                && let Some(refs) =
                    mint_trial_evidence(surface, finished, &terminal_mint_targets(record))
            {
                evidence_drafts.push(evidence_publication_draft(
                    &run_id,
                    ObservationEpoch(0),
                    finished,
                    refs,
                ));
            }
        }
        #[cfg(unix)]
        for mut envelope in queue.stamp_repair_block(evidence_drafts) {
            // The publication's per-entity revision is the serving edge's
            // one sequence authority's stamp (see the drain's mint pass).
            envelope.entity_revision = EntityRevision(envelope.stream_sequence.0);
            if envelope.observed_at_ns == 0 {
                envelope.observed_at_ns = receipt_ns;
            }
            projector.apply(&envelope).map_err(|err| {
                anyhow!(
                    "the terminal evidence publication violates the run's observation identity: {err}"
                )
            })?;
        }
        Self::start(
            bind,
            run_id,
            Arc::new(Mutex::new(projector)),
            // A terminal run is static: no follow queue, no wire transport,
            // no journal repair source.
            None,
            None,
            // Without a closure-derived close record the run presents
            // Unresolved, never Finished.
            closed.is_none(),
            clock,
            None,
            false,
            evidence,
        )
    }

    /// The `eval view` admission router: classify the run directory's
    /// `plan.json` (a bounded, no-follow read that grants no authority — each
    /// arm's own admission re-reads and validates beneath its custody, failing
    /// closed on a mismatched or swapped directory) and serve the matching
    /// arm: a direct-terminal plan takes [`EvalWebServer::for_terminal_run`],
    /// everything else the suite's [`EvalWebServer::for_retained_run`] (whose
    /// validated read keeps its own refusal for non-suite plans).
    pub fn for_view_run(bind: WebBind, run_dir: &Path) -> anyhow::Result<Self> {
        let plan_bytes = super::read_bounded_eval_file(&run_dir.join("plan.json"), "plan.json")?;
        match classify_plan(&plan_bytes) {
            Ok(PlanArtifactKind::Terminal) => Self::for_terminal_run(bind, run_dir),
            _ => Self::for_retained_run(bind, run_dir),
        }
    }

    /// The full page URL: `http://<bound host>:<port>/eval/<run_id>`.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Stops accepting, drains the queue once more, closes subscriber
    /// sockets, and joins the server thread. The join is prompt: every task
    /// observes the shutdown signal.
    pub async fn shutdown(mut self) {
        self.stop();
    }

    /// Signals shutdown and joins the server thread.
    fn stop(&mut self) {
        let _ = self.shutdown.send(true);
        if let Some(thread) = self.thread.take()
            && let Err(err) = thread.join()
        {
            warn!(?err, "the eval observation server thread panicked");
        }
    }

    /// Binds the requested listener and spawns the dedicated server thread,
    /// which runs its own current-thread runtime driving the accept, drain
    /// (when a queue is present: live runs, and unresolved retained runs in
    /// `follow` mode), and heartbeat tasks.
    ///
    /// The bind is exact: a failure is a hard error, never a silent fallback
    /// to another port or another host. The admitted `Host`/`Origin` set and
    /// the CSP are derived from the address that actually bound, so a
    /// caller-supplied host is enforced rather than merely displayed.
    #[allow(clippy::too_many_arguments)]
    fn start(
        bind: WebBind,
        run_id: String,
        projector: Arc<Mutex<Projector>>,
        queue: Option<Arc<BoundedObservationQueue>>,
        wire: Option<(FrameReceiver, wire::WebWireReducer)>,
        retained_unresolved: bool,
        clock: Arc<SystemWallClock>,
        repair: Option<Arc<JournalRepair>>,
        follow: bool,
        evidence: Option<Arc<EvidenceSurface>>,
    ) -> anyhow::Result<Self> {
        let listener =
            std::net::TcpListener::bind((bind.host.as_str(), bind.port)).with_context(|| {
                format!(
                    "bind the eval observation server on {}:{}",
                    bind.display_host(),
                    bind.port
                )
            })?;
        // Resolve the bind once, so the authority rule, the served URL and the
        // socket cannot disagree about the port.
        let bind = bind.with_port(
            listener
                .local_addr()
                .context("read the bound eval observation port")?
                .port(),
        );
        let origins = bind
            .admitted_hosts()
            .iter()
            .map(|host| format!("http://{host}"))
            .collect::<Vec<_>>();
        // A wildcard bind names only the loopback spellings here, so the
        // address a browser actually used is not in `connect-src`; `'self'`
        // carries it (the page and its WebSocket share one origin).
        let websockets = origins
            .iter()
            .map(|origin| origin.replacen("http://", "ws://", 1))
            .collect::<Vec<_>>();
        let csp = content_security_policy_with_connect(&websockets)?;
        // The wildcard is not a browser address (Windows and current Chromium
        // refuse it), so the served URL names loopback; the viewer answers on
        // every interface, and the note below says so.
        let url_host = if bind.is_unspecified() {
            crate::common::web_bind::DEFAULT_HOST.to_owned()
        } else {
            bind.display_host()
        };
        let url = format!("http://{url_host}:{}/eval/{run_id}", bind.port);
        if bind.is_unspecified() {
            warn!(
                port = bind.port,
                "the eval web viewer answers on every interface (an explicit wildcard bind); \
                 open the URL with any address of this host — no TLS, authentication, or \
                 tenant isolation"
            );
        } else if !bind.is_loopback() {
            // The caller's explicit exposure choice: say so rather than
            // letting the URL read as a private one. The viewer serves run
            // evidence (transcripts, patches, model calls) with no TLS,
            // authentication, or tenant isolation.
            warn!(
                host = %bind.display_host(),
                port = bind.port,
                "the eval web viewer is bound to a non-loopback host; it serves the run's \
                 evidence with no TLS, authentication, or tenant isolation"
            );
        }
        let (frames, _) = broadcast::channel(BROADCAST_CAPACITY);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        // A run with no queue runs no drain: its projection is the static
        // admission replay, so the subscription bridge replays from the
        // projection's origin (see ServerState::static_replay).
        let static_replay = queue.is_none();
        let state = Arc::new(ServerState {
            run_id: run_id.clone(),
            projector,
            frames,
            shutdown: shutdown_rx.clone(),
            retained_unresolved,
            static_replay,
            csp,
            bind,
            clock: clock.clone(),
            summary_revision: AtomicU64::new(0),
            repair,
            evidence,
        });
        let thread = std::thread::Builder::new()
            .name("aiperf-eval-web".to_owned())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => runtime,
                    Err(err) => {
                        warn!(%err, "the eval observation server could not build its runtime");
                        return;
                    }
                };
                runtime.block_on(async move {
                    let mut tasks = tokio::task::JoinSet::new();
                    tasks.spawn(accept_loop(listener, state.clone(), shutdown_rx.clone()));
                    if let Some(queue) = queue {
                        tasks.spawn(drain_loop(
                            state.clone(),
                            queue,
                            wire,
                            follow,
                            shutdown_rx.clone(),
                        ));
                    }
                    tasks.spawn(heartbeat_loop(state, shutdown_rx));
                    while tasks.join_next().await.is_some() {}
                });
            })
            .context("spawn the eval observation server thread")?;
        Ok(Self {
            url,
            shutdown: shutdown_tx,
            thread: Some(thread),
        })
    }
}

impl Drop for EvalWebServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The capability map of a LIVE single-trial (direct-terminal) run: the
/// retained terminal map with the report axis settled at attach — this route
/// publishes no eval run report, so the axis is the typed not-configured
/// unavailable from the start, never pending on a run that cannot publish.
/// The model axes stay unsupported by the agent kind (the externally driven
/// agent's model calls never pass through AIPerf: no live telemetry, and
/// never a zero-filled absence).
#[cfg(unix)]
fn terminal_live_capabilities() -> CapabilityMap {
    terminal_capabilities(CapabilityStatus::Unavailable {
        reason: TypedReason::new(ReasonCode::NotConfigured, Some(TERMINAL_REPORT_UNPUBLISHED)),
    })
}

/// The CLI's adapter from the terminal driver's live lifecycle
/// ([`aiperf_eval::runs::external_agent::run::TerminalRunObserver`]) onto the run's
/// observation surface: the driver's stage transitions and the session-opened
/// wall budget ride the bounded frame transport as provisional live facts.
/// The driver's Provision boundary is the route's execution admission — the
/// trial's directory exists durably by then — so it additionally projects
/// the durable start once under the CLOSURE lifecycle authority (the
/// projection's live row requires a durable start; the wire's
/// journal-derived kinds never run on this journal-less route, so the start
/// emits into the queue directly, ordered by the presentation's dense
/// entity-revision sequence — never a journal position). The route's
/// remaining committed facts are the closure's
/// ([`TerminalLiveAttachment::finish`]).
#[cfg(unix)]
struct TerminalLiveObserver {
    producer: Arc<aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer>,
    queue: Arc<BoundedObservationQueue>,
    run_id: String,
    trial: TrialKey,
    /// The durable start projects exactly once, at the admission boundary.
    admitted: std::sync::atomic::AtomicBool,
}

#[cfg(unix)]
impl TerminalLiveObserver {
    /// Projects the execution's durable admission exactly once: the
    /// trial's directory exists durably when the driver reports its
    /// Provision boundary, so the start is a durable fact on this route even
    /// without a journal — and it says so: the closure lifecycle authority,
    /// never a journal position.
    fn admit_once(&self) {
        if self
            .admitted
            .swap(true, std::sync::atomic::Ordering::AcqRel)
        {
            return;
        }
        self.queue.emit(EnvelopeDraft {
            run_id: self.run_id.clone(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Trial {
                trial: self.trial.clone(),
            },
            entity_revision: EntityRevision(0),
            authority: Authority::ClosureLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload: ObservationPayload::TrialStarted { verify_only: false },
        });
    }
}

#[cfg(unix)]
impl aiperf_eval::runs::external_agent::run::TerminalRunObserver for TerminalLiveObserver {
    fn stage(&self, stage: TrialStage) {
        // The Provision boundary is the execution's admission (the trial's
        // directory exists durably by then): the committed start projects
        // there — before the stage's provisional frame.
        if stage == TrialStage::Provision {
            self.admit_once();
        }
        aiperf_eval::runs::scheduler::live::EvalRunLive::stage(&*self.producer, &self.trial, stage);
    }

    fn agent_session_opened(&self, wall_time: Option<Duration>) {
        aiperf_eval::runs::scheduler::live::EvalRunLive::budget(
            &*self.producer,
            &self.trial,
            aiperf_eval::runs::scheduler::live::TrialBudgetObservation {
                // The terminal route has no model-call ceiling: absent,
                // never a zero.
                model_calls: None,
                wall_time,
            },
        );
    }
}

/// The live single-trial (direct-terminal) `--web` attachment: the loopback
/// server (kept until the command's run scope ends, exactly as the suite
/// arm's), the observer the terminal driver reports its actual lifecycle
/// through, and the projection queue the run-end closure projection emits
/// into.
#[cfg(unix)]
pub struct TerminalLiveAttachment {
    server: EvalWebServer,
    observer: Arc<TerminalLiveObserver>,
    queue: Arc<BoundedObservationQueue>,
    run_id: String,
    trial: TrialKey,
}

#[cfg(unix)]
impl TerminalLiveAttachment {
    /// Attaches the live single-trial observation surface AFTER the
    /// terminal run's protected publication (the run root and its plan
    /// exist; the owner's custody is held and backs the run-end closure
    /// read-back) and BEFORE any execution effect, exactly as the suite
    /// arm's attach precedes its admission. The run identity binds the exact
    /// admitted plan bytes read from the owner's locked plan descriptor —
    /// the same identity `eval view` derives from the same bytes — never
    /// the reusable path string.
    ///
    /// The admission replay seeds the membership with the plan's single
    /// trial (synthesized from the plan, never journaled — no journal exists
    /// on this route — and never inferred from rows that arrive later) and
    /// opens the report axis at its honest terminal (this route publishes no
    /// suite report, so the axis is the typed not-configured unavailable
    /// from the start — never pending on a run that cannot publish). Both
    /// apply through the queue's one sequence authority WITHOUT queueing:
    /// durable lifecycle is never droppable, so every later snapshot and
    /// subscription carries them.
    ///
    /// The server carries no journal repair source: this route has no
    /// journal, so a committed transport loss surfaces as a typed gap (never
    /// reconstructed) and the retained `eval view` re-read is the post-hoc
    /// recovery. The evidence route fails closed typed-unavailable; the
    /// closure's evidence mint stays with the retained view.
    ///
    /// # Errors
    ///
    /// Fails closed on the same identity/bind/runtime failures as
    /// [`EvalWebServer::for_live_run`]; an attach failure refuses the run
    /// before any execution effect.
    pub fn attach(
        bind: WebBind,
        owner: &aiperf_eval::runs::run_plan::ownership::DirectRunOwner,
        trial: &TrialKey,
    ) -> anyhow::Result<Self> {
        use sha2::Digest as _;
        let plan_bytes = owner
            .plan_bytes()
            .context("read the admitted terminal plan for the observation run id")?;
        let run_id = format!("{:x}", sha2::Sha256::digest(&plan_bytes));
        validate_served_run_id(&run_id)?;
        let epoch = ObservationEpoch(0);
        let queue = Arc::new(BoundedObservationQueue::new());
        let (channel, receiver) =
            FrameChannel::new(aiperf_eval::runs::scheduler::frame_channel::FRAME_CHANNEL_CAPACITY);
        let channel = Arc::new(channel);
        // The producer emits the driver's live stage/budget frames; the web
        // projection has no subtitle slot, so the producer's is `None`. The
        // committed facts stay the closure's — the wire's journal-derived
        // kinds are never used on this journal-less route.
        let producer = Arc::new(
            aiperf_eval::runs::scheduler::observe_v2::EvalRunEventProducer::new(
                channel.clone(),
                run_id.clone(),
                None,
            ),
        );
        let clock = Arc::new(SystemWallClock::new());
        let mut projector = Projector::new(
            RunIdentity {
                run_id: run_id.clone(),
                deployment: None,
            },
            epoch,
            terminal_live_capabilities(),
            clock.clone(),
        )
        .map_err(|err| anyhow!("the terminal run identity fails its bounds: {err}"))?;
        let receipt_ns = clock.now_ns();
        for mut envelope in queue.stamp_repair_block(vec![
            EnvelopeDraft {
                run_id: run_id.clone(),
                observation_epoch: epoch,
                entity_id: EntityId::Run,
                entity_revision: EntityRevision(0),
                authority: Authority::CommittedLifecycle,
                observed_at_ns: 0,
                producer: None,
                journal: None,
                payload: ObservationPayload::MembershipSeeded {
                    repetitions: vec![trial.repetition.clone()],
                    concurrency: 1,
                },
            },
            publication_draft(
                &run_id,
                epoch,
                ObservationPayload::ReportUnavailable {
                    reason: TypedReason::new(
                        ReasonCode::NotConfigured,
                        Some(TERMINAL_REPORT_UNPUBLISHED),
                    ),
                },
            ),
        ]) {
            // The admission replay's process-relative time is never a receipt
            // time; unstamped envelopes are stamped at this edge.
            if envelope.observed_at_ns == 0 {
                envelope.observed_at_ns = receipt_ns;
            }
            projector.apply(&envelope).map_err(|err| {
                anyhow!("the terminal run's admission observation violates its identity: {err}")
            })?;
        }
        let server = EvalWebServer::for_live_run(
            bind,
            run_id.clone(),
            Arc::new(Mutex::new(projector)),
            queue.clone(),
            receiver,
            &channel,
            None,
        )?;
        // A log line, not a raw stderr write: the presenter is already selected
        // on this route, so a full-screen view may own the terminal.
        tracing::info!(
            "eval web viewer: {} (read-only; closing the tab never cancels the run; the viewer \
             stops when this command exits; `aiperf eval view {}` reopens the finished run)",
            server.url(),
            owner.root_label().display(),
        );
        Ok(Self {
            server,
            observer: Arc::new(TerminalLiveObserver {
                producer,
                queue: queue.clone(),
                run_id: run_id.clone(),
                trial: trial.clone(),
                admitted: std::sync::atomic::AtomicBool::new(false),
            }),
            queue,
            run_id,
            trial: trial.clone(),
        })
    }

    /// The observer handle the terminal driver reports its actual lifecycle
    /// through (cheap to clone; presentation-only).
    pub fn observer(&self) -> Arc<dyn aiperf_eval::runs::external_agent::run::TerminalRunObserver> {
        self.observer.clone()
    }

    /// The server's full loopback page URL.
    #[must_use]
    pub fn url(&self) -> &str {
        self.server.url()
    }

    /// The run end's committed projection: the VALIDATED closure, read back
    /// beneath the owner's held custody (never the in-process record — the
    /// live terminal equals the retained view's by construction), projects
    /// its terminal and, when the disposition closes the run, the generation
    /// close into the live queue; the server's drain (including its final
    /// shutdown pass) applies and delivers them before the command's exit
    /// stops the viewer. A run that published no closure (an execution
    /// refusal) projects no terminal — never a fabricated one; `eval view`
    /// presents that run unresolved. A closure that fails its read-back
    /// degrades the live view (logged), never the run's outputs or exit
    /// status: observation is a side-channel.
    pub fn finish(&self, owner: &aiperf_eval::runs::run_plan::ownership::DirectRunOwner) {
        let closure = match owner
            .directory()
            .and_then(|directory| read_terminal_closure_beneath(directory, &self.trial))
        {
            Ok(closure) => closure,
            Err(error) => {
                warn!(%error, "the live terminal run's closure read-back failed; the live view ends at its last observed stage");
                return;
            }
        };
        let Some(closure) = closure else {
            return;
        };
        // The closure's terminal and close follow the live arm's durable
        // admission (position 0) in the closure presentation's dense
        // entity-revision sequence (never a journal position).
        let drafts = match terminal_closure_drafts(
            &self.run_id,
            ObservationEpoch(0),
            &self.trial,
            &closure,
            1,
        ) {
            Ok((drafts, _closed)) => drafts,
            Err(error) => {
                warn!(%error, "the live terminal run's closure projection failed; the live view ends at its last observed stage");
                return;
            }
        };
        for draft in drafts {
            self.queue.emit(draft);
        }
    }
}

/// The accept loop: one `hyper` HTTP/1 connection task per loopback
/// connection, with upgrades enabled for the WebSocket route.
async fn accept_loop(
    listener: std::net::TcpListener,
    state: Arc<ServerState>,
    mut shutdown: watch::Receiver<bool>,
) {
    if let Err(err) = listener.set_nonblocking(true) {
        warn!(%err, "eval observation listener could not set nonblocking; refusing to serve");
        return;
    }
    let listener = match TcpListener::from_std(listener) {
        Ok(listener) => listener,
        Err(err) => {
            warn!(%err, "eval observation listener could not join the runtime");
            return;
        }
    };
    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let Ok((stream, _)) = accepted else { break };
                let state = state.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |request| {
                        let state = state.clone();
                        async move { Ok::<_, Infallible>(route(state, request).await) }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), service)
                        .with_upgrades()
                        .await;
                });
            }
            _ = shutdown.changed() => break,
        }
    }
}

/// Journal re-read throttle for the repair pass: bounds how often a
/// sustained committed-loss storm re-reads the journal; the backlog still
/// applies one queue-capacity chunk per pass between reads.
const REPAIR_READ_MIN_INTERVAL: Duration = Duration::from_secs(1);

/// Report-publication watch cadence of the finalization handoff: the
/// atomic publication is re-read through the admitted root's custody at most
/// this often once the watch is armed, for the server's lifetime — the watch
/// outlives the report axis's first resolution so a regrade's republication
/// (or a bare `eval report` re-run, which advances the pointer with no
/// journal change to re-arm on) supersedes within one interval. The
/// steady-state cost is one bounded descriptor-relative verified read per
/// interval: the ≤4 KiB pointer, the ≤1 MiB manifest, and the two member
/// blobs' digest checks.
const REPORT_WATCH_INTERVAL: Duration = Duration::from_secs(1);

/// Retained-follow poll cadence (`eval view` follows committed
/// progress when available): an unresolved retained run's journal tail is
/// re-read on this few-second interval through the same identity-bound
/// repair machinery, so viewers see new terminals and the durable close
/// without a producer attached. The poll doubles as the repair-read
/// throttle in follow mode.
const FOLLOW_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Drain state carried between passes.
struct Drain {
    /// Follow mode (a retained run viewed while its journal lacks a durable
    /// close — the process that wrote it may still be running): poll the
    /// journal tail on [`FOLLOW_POLL_INTERVAL`] whether or not anything
    /// dropped, applying new committed records through the same
    /// identity-bound, journal-ordered repair machinery. Cleared when a
    /// re-read shows the latest generation durably closed (a closed run
    /// stays fully static) or when repair refuses.
    follow: bool,
    /// The queue's drop counter as of the previous pass.
    last_dropped: u64,
    /// The queue's committed-drop counter as of the last repair journal
    /// read; a change means committed-lifecycle loss awaits repair.
    last_committed_dropped: u64,
    /// Committed-lifecycle loss awaits a (possibly throttled) repair read.
    repair_pending: bool,
    /// The repair source refused on run-identity grounds (a replaced
    /// directory): permanent — the committed loss stays a typed gap and
    /// repair never retries, never importing foreign records under the
    /// admitted run id.
    repair_refused: bool,
    /// Replayed drafts awaiting stamping and application, drained one
    /// queue-capacity chunk per pass so repairing a large journal stays
    /// bounded. A drop-triggered repair read REPLACES it wholesale: the
    /// journal only grows and re-application is idempotent, so the fresh
    /// read covers everything the backlog held. The periodic follow poll
    /// instead waits for it to drain (see the re-arm guard in
    /// [`Drain::pass`]): a poll-driven re-read mid-drain would discard the
    /// unfinished backlog and restart it from the full journal forever.
    repair_backlog: VecDeque<EnvelopeDraft>,
    /// The drain's freshly minted evidence publications awaiting stamping
    /// and application with the next pass's block: they defer so their stamp
    /// happens BEFORE that pass's queue drain (the one sequence authority's
    /// documented stamp-then-drain-merge order), and no producer envelope
    /// queued during the unlocked mint can apply after them with a lower
    /// sequence. DISTINCT from the journal-replay backlog: a repair read
    /// replaces that backlog with the journaled record set, and a
    /// publication has no journal representation — it must never ride a
    /// queue a repair supersedes.
    #[cfg(unix)]
    pending_publications: Vec<EnvelopeDraft>,
    /// Repair custody of the admitted run directory is bound (or no repair
    /// source needs it). The primary bind is the producer edge's: the frame
    /// channel's committed-lifecycle hook captures custody synchronously at
    /// the first committed-class emission — the suite's own commit path,
    /// ahead of any async drain pass. While false, every pass that sights a
    /// committed journal record — delivered or dropped — retries the
    /// capture, so a failed or deferred producer-edge bind (a capture error,
    /// a contended custody lock) still binds at suite-root admission, never
    /// at the first repair read a create→replace could supply a successor to.
    #[cfg(unix)]
    custody_bound: bool,
    /// When the last repair journal read was attempted (the throttle clock;
    /// failures retry under the same throttle).
    last_repair_read: Instant,
    /// When the last summary was emitted (drives the ~4/s coalescing).
    last_summary_at: Instant,
    /// The last emitted summary signature (aggregates + status axes,
    /// including the report axis so a finalization flip coalesces out
    /// promptly even when the counts are unchanged).
    last_signature: Option<(
        RunAggregates,
        ExecutionStatus,
        AdmissionStatus,
        ReportStatus,
    )>,
    /// A changed summary is owed but throttled.
    summary_pending: bool,
    /// The report-publication watch of the finalization handoff is armed:
    /// a live run arms once the durable close is observed (the applied
    /// `GenerationClosed`); follow mode arms from the start — an unresolved
    /// retained run's directory can already carry a publication (a
    /// post-mortem `eval report` over the unclosed journal; a live run holds
    /// the writer lock, so nothing publishes before the close). Once armed,
    /// the watch re-reads the atomic publication through the repair source's
    /// identity-bound custody on its own throttle for the server's lifetime:
    /// a verified resolution never disarms it (a regrade's replay resolves
    /// the still-valid pre-regrade publication before the regrade's own
    /// lands, and a publication over changed projection inputs — a regrade's
    /// new journal generation, a new rendering version — advances the pointer
    /// with no journal signal to re-arm on), so the projection's ordinal
    /// guard — not the watch lifecycle — decides which verified reads are
    /// news. Only a permanent refusal stops it.
    report_watch_armed: bool,
    /// The watch refused permanently (a replaced admitted root, or no
    /// descriptor-relative custody on this platform): the axis carries its
    /// typed `Unavailable` and never retries, mirroring the repair path's
    /// permanent refusals.
    report_watch_refused: bool,
    /// The watch's throttle clock.
    last_report_watch: Instant,
    /// The live run's wire ingest: the frame transport's consumer end and
    /// the reducer folding `EvalRunEventV2` frames into observation drafts.
    /// `None` for a retained run (no live producer; the journal replay fed
    /// the projection, and follow mode polls the journal tail).
    wire: Option<WireIngest>,
}

/// The drain's wire-transport state: the producer side of a live run's feed.
struct WireIngest {
    /// The frame channel's consumer end.
    receiver: FrameReceiver,
    /// The `EvalRunEventV2` → observation-draft reducer.
    reducer: wire::WebWireReducer,
    /// The total wire loss (transport drops plus undecodable frames) as of
    /// the previous pass's gap accounting.
    last_loss: u64,
    /// The transport's committed-class drop counter as of the previous pass;
    /// a change arms a journal repair read exactly as a projection-queue
    /// committed drop does.
    last_committed: u64,
    /// Frames the consumer could not decode (a transport fault, never a
    /// suite failure), running total.
    undecodable: u64,
}

impl Drain {
    fn new(
        queue: &BoundedObservationQueue,
        wire: Option<(FrameReceiver, wire::WebWireReducer)>,
        follow: bool,
    ) -> Self {
        // Drops recorded before this drain's first pass (startup-phase loss
        // under a contended queue) are real losses, never a silently adopted
        // baseline: both counters start at zero so the first pass surfaces
        // them as one coalesced typed gap, and any pre-existing committed
        // loss arms a repair read immediately.
        let committed_dropped = queue.committed_dropped_count();
        // The same discipline for the wire transport: losses recorded before
        // the first pass are real, so the baselines start at zero and the
        // first pass surfaces them (and arms repair for committed ones).
        let wire = wire.map(|(receiver, reducer)| WireIngest {
            receiver,
            reducer,
            last_loss: 0,
            last_committed: 0,
            undecodable: 0,
        });
        let wire_committed = wire
            .as_ref()
            .map_or(0, |wire| wire.receiver.drop_counts().committed);
        Self {
            follow,
            last_dropped: 0,
            last_committed_dropped: 0,
            repair_pending: committed_dropped > 0 || wire_committed > 0,
            repair_refused: false,
            repair_backlog: VecDeque::new(),
            #[cfg(unix)]
            pending_publications: Vec::new(),
            // Unknown at construction: a pre-bound source (an existing
            // directory captured at attach, or a fresh run bound at the
            // producer edge's first committed emission) is relearned at the
            // first committed sight — `capture_custody` early-returns then.
            #[cfg(unix)]
            custody_bound: false,
            // Allow the first committed loss to repair immediately.
            last_repair_read: Instant::now() - REPAIR_READ_MIN_INTERVAL,
            // Allow the first change to emit immediately.
            last_summary_at: Instant::now() - SUMMARY_MIN_INTERVAL,
            last_signature: None,
            summary_pending: false,
            // Follow mode watches the publication from the start (a
            // pre-close publication is an established fact); a live run arms
            // at its durable close.
            report_watch_armed: follow,
            report_watch_refused: false,
            // Allow the first watch read immediately.
            last_report_watch: Instant::now() - REPORT_WATCH_INTERVAL,
            wire,
        }
    }

    /// Whether deferred work remains for a following pass: the journal-replay
    /// backlog plus, on unix, the deferred evidence publications.
    #[cfg(unix)]
    fn has_pending(&self) -> bool {
        !self.repair_backlog.is_empty() || !self.pending_publications.is_empty()
    }

    /// Whether deferred work remains for a following pass: the journal-replay
    /// backlog plus, on unix, the deferred evidence publications.
    #[cfg(not(unix))]
    fn has_pending(&self) -> bool {
        !self.repair_backlog.is_empty()
    }

    /// Retries the repair-custody bind at the drain's first sight of a
    /// committed journal record (delivered or dropped) — the RETRY edge
    /// behind the producer edge's synchronous bind at the first committed
    /// emission (the queue's committed-lifecycle hook). A record's existence
    /// proves the suite created the admitted root, so the identity binds at
    /// these sights — never at the first repair read, which a
    /// create→replace with a byte-identical plan landing between attach and
    /// the first loss would otherwise bind to the SUCCESSOR directory (the
    /// plan-digest check alone cannot tell the successor's identical plan
    /// apart). A not-yet-created root keeps deferring; a capture error
    /// retries at the next sighting. Once bound (or with no repair source)
    /// the call sites gate on `custody_bound`, so this runs at most until
    /// success.
    #[cfg(unix)]
    fn bind_repair_custody(&mut self, source: &JournalRepair) {
        match source.capture_custody() {
            Ok(held) => self.custody_bound = held,
            Err(err) => {
                warn!(%err, "the repair custody bind at the first committed record failed; it retries at the next committed record");
            }
        }
    }

    /// One drain pass: pump the wire transport into the projection queue
    /// (decode, reduce, queue — a live run only), apply queued envelopes
    /// (stamping the unstamped
    /// sentinel with this edge's receipt time), broadcast applied envelopes
    /// as event frames, record queue and wire drops as typed gaps AND frame
    /// every gap
    /// notice recorded this pass to subscribers (before the pass's event
    /// frames, so a connected viewer sees the loss before the newer facts),
    /// repair committed-class drops from a journal re-read, and coalesce
    /// the run summary back through the queue at most ~4/s when the axes
    /// moved. `force_repair` (the shutdown pass) bypasses the repair-read
    /// throttle so a committed loss recorded just before shutdown is still
    /// repaired for connected viewers. In follow mode (an unresolved
    /// retained run) the journal re-read is also armed on the follow
    /// cadence — the poll IS the repair read; a torn tail or mid-append
    /// failure retries under the repair-read throttle.
    async fn pass(
        &mut self,
        state: &Arc<ServerState>,
        queue: &Arc<BoundedObservationQueue>,
        force_repair: bool,
    ) {
        // The wire pump first: decode every queued `EvalRunEventV2` frame,
        // reduce it to observation drafts, and queue the drafts, so this
        // pass's drain below applies them. The frame channel is the
        // producer-side bound; the projection queue stays the sequence
        // authority (and its overflow/coalesce accounting now sees
        // consumer-side loss). A frame that cannot be decoded is an
        // observation loss — counted and surfaced, never fatal, and it never
        // stops the frames behind it.
        let mut wire_notices: Vec<GapNotice> = Vec::new();
        let mut wire_loss_delta = 0_u64;
        #[cfg(unix)]
        let mut wire_committed = 0_u64;
        if let Some(wire) = &mut self.wire {
            while let Some(frame) = wire.receiver.try_recv() {
                match decode_eval_run_event(frame.as_bytes()) {
                    Ok(event) => {
                        let reduction = wire.reducer.apply(&event);
                        wire_notices.extend(reduction.gaps);
                        for draft in reduction.drafts {
                            queue.emit(draft);
                        }
                    }
                    Err(error) => {
                        wire.undecodable += 1;
                        debug!(
                            %error,
                            "dropping an eval run frame the web consumer cannot decode"
                        );
                    }
                }
            }
            let counts = wire.receiver.drop_counts();
            #[cfg(unix)]
            {
                wire_committed = counts.committed;
            }
            if counts.committed != wire.last_committed {
                // Committed-class loss on the wire: the fact is durable in
                // the run's journal (or re-derived from the admitted plan a
                // re-read replays), so it arms the same repair read a
                // projection-queue committed drop does.
                self.repair_pending = true;
                wire.last_committed = counts.committed;
            }
            // Every wire loss — transport drops, producer-reported refusals
            // and over-bound frames, and frames this consumer could not
            // decode — is surfaced as a typed gap, exactly as queue drops
            // are below.
            let total = counts.total() + wire.undecodable;
            wire_loss_delta = total.saturating_sub(wire.last_loss);
            wire.last_loss = total;
        }
        let dropped = queue.dropped_count();
        let dropped_delta = dropped.saturating_sub(self.last_dropped);
        self.last_dropped = dropped;
        // Committed lifecycle is durable in the run's journal: a committed
        // drop is repaired from a re-read, never left lost. Provisional drops stay typed gaps only —
        // the journal has no record of them to replay.
        let committed = queue.committed_dropped_count();
        if committed != self.last_committed_dropped {
            self.repair_pending = true;
        }
        // Run-root admission binding (the dropped-record sight): a
        // committed drop IS a committed journal record observed — the
        // producer-edge hook already fired on its emission, so this is the
        // retry edge — and custody binds now, BEFORE the throttled repair
        // read below, whose own fallback capture would otherwise be the
        // first bind and could capture a post-replace successor during the
        // throttle window.
        #[cfg(unix)]
        if !self.custody_bound
            && (committed > 0 || wire_committed > 0)
            && let Some(source) = &state.repair
        {
            self.bind_repair_custody(source);
        }
        // Follow mode: poll the journal tail on the follow cadence whether
        // or not anything dropped — new committed progress (terminals, the
        // durable close) reaches viewers through the same repair machinery.
        // The poll re-arms only once the previous replay backlog has fully
        // DRAINED: re-reading mid-drain would discard the unfinished backlog
        // and restart it from the full journal, so a journal too big for one
        // poll interval would perpetually restart and never reach its tail.
        // (A drop-triggered read still supersedes a partial backlog: the
        // journal only grows, so the fresh read covers it exactly.)
        if self.follow
            && !self.repair_refused
            && self.repair_backlog.is_empty()
            && self.last_repair_read.elapsed() >= FOLLOW_POLL_INTERVAL
        {
            self.repair_pending = true;
        }
        let mut repair_refusal_notice: Option<GapNotice> = None;
        if self.repair_pending
            && !self.repair_refused
            && (force_repair || self.last_repair_read.elapsed() >= REPAIR_READ_MIN_INTERVAL)
        {
            self.last_repair_read = Instant::now();
            match &state.repair {
                Some(source) => match source.repair_drafts(&state.run_id) {
                    Ok(read) => {
                        debug!(
                            replayed = read.drafts.len(),
                            "re-read the journal to repair committed-lifecycle loss"
                        );
                        self.repair_backlog = read.drafts.into();
                        self.repair_pending = false;
                        self.last_committed_dropped = committed;
                        // A durably closed run stays fully static: drain this
                        // final replay (the backlog applies over the next
                        // passes) and stop following.
                        if self.follow && read.latest_generation_closed {
                            self.follow = false;
                        }
                    }
                    Err(RepairRefusal::Read(err)) => {
                        // The loss stays surfaced as a typed gap; the repair
                        // retries under the same throttle.
                        warn!(%err, "the committed-lifecycle repair re-read failed; it retries");
                    }
                    Err(
                        refusal @ (RepairRefusal::IdentityReplaced | RepairRefusal::Unsupported),
                    ) => {
                        // Permanent: a replaced directory never again binds
                        // the admitted run identity, and a platform without
                        // descriptor-relative custody never performs an
                        // identity-bound re-read at all. The loss stays a
                        // typed gap — and the refusal itself is gap-marked
                        // below so snapshots show the repair path degraded —
                        // but repair never imports foreign records under the
                        // admitted run id.
                        self.repair_refused = true;
                        self.repair_pending = false;
                        self.last_committed_dropped = committed;
                        // The arm binds only the two permanent refusals.
                        let explanation = if matches!(refusal, RepairRefusal::IdentityReplaced) {
                            "committed-lifecycle repair refused: the run directory no \
                             longer binds the admitted run identity"
                        } else {
                            "committed-lifecycle repair unavailable: descriptor-relative \
                             run-directory custody requires a unix platform"
                        };
                        warn!(
                            "the committed-lifecycle repair source refuses: {explanation}; the \
                             loss stays a typed gap"
                        );
                        repair_refusal_notice = Some(GapNotice::CoverageDegraded {
                            entity: None,
                            reason: TypedReason::new(ReasonCode::Other, Some(explanation)),
                        });
                    }
                },
                None => {
                    self.repair_pending = false;
                    self.last_committed_dropped = committed;
                }
            }
        }
        // The finalization handoff's publication watch: the journal carries no report-published record, so the
        // atomic publication itself — verified beneath the admitted root's
        // custody, bound to the admitted plan identity — is the honest
        // producer of the report axis. The watch NEVER stops at a verified
        // publication: a regrade's replay resolves the still-valid
        // pre-regrade publication before the regrade's own lands, and a
        // publication over changed projection inputs (a regrade's new journal
        // generation, a new rendering version) advances the atomic pointer
        // with no journal signal to re-arm on — so the armed watch keeps
        // re-reading and the projection's ordinal guard decides which
        // verified reads are news.
        // A verified publication drafts `ReportFinalized` only when its
        // generation is NEWER than the axis's established one (the typed
        // fact rides the merge below like any repair fact): the publisher's
        // ordinals are monotone over the run identity, an equal ordinal is
        // the reducer's duplicate, and an older one its stale fact — neither
        // is emitted. A failed fetch presents `Unavailable` while the axis
        // is unresolved and the watch continues so a repaired republication
        // reconciles; once a publication is established, a failed re-read
        // stays silent (the reducer would hold it stale against the
        // established identity). No publication yet stays `Pending` — EXCEPT
        // on a live run's final (shutdown) pass with the close observed,
        // where the run's own report write has definitively either landed or
        // failed, so still-absent reads as `Unavailable` rather than pending
        // forever. A retained viewer's shutdown says nothing about the run's
        // process (it may still be publishing), so follow mode never takes
        // that arm.
        let mut publication: Option<EnvelopeDraft> = None;
        if self.report_watch_armed
            && !self.report_watch_refused
            && let Some(source) = &state.repair
            && (force_repair || self.last_report_watch.elapsed() >= REPORT_WATCH_INTERVAL)
        {
            self.last_report_watch = Instant::now();
            let watch = source.report_watch();
            // The projection's report axis is this read's supersession
            // authority. It is read AFTER the filesystem verification and
            // the lock is never held across it; the drain task is the
            // projection's single writer, and the reducer's own guard would
            // still dedupe an equal read and stale an older one, so the
            // comparison here only saves the emission, never the decision.
            // The stored axis never holds `Stale` (the presentation derives
            // it); the arm keeps the match exhaustive without changing the
            // guard's meaning.
            let resolved_generation = match state.projector.lock().await.final_report() {
                ReportStatus::Available { generation, .. }
                | ReportStatus::Stale { generation, .. } => Some(*generation),
                ReportStatus::Pending | ReportStatus::Unavailable { .. } => None,
            };
            match watch {
                Ok(ReportWatch::Published {
                    generation,
                    manifest_sha256,
                    covered_journal_generation,
                }) => {
                    if resolved_generation.is_none_or(|current| generation > u64::from(current)) {
                        debug!(
                            generation,
                            "the report publication watch resolved a verified publication"
                        );
                        publication = Some(publication_draft(
                            &state.run_id,
                            source.epoch,
                            ObservationPayload::ReportFinalized {
                                generation,
                                sha256: manifest_sha256,
                                covered_journal_generation,
                            },
                        ));
                    }
                }
                Ok(ReportWatch::Unpublished) => {
                    // The final-shutdown arm applies only while no
                    // publication was ever verified: an established identity
                    // means the run's report write DID land, so the axis
                    // never re-presents the pending-ended failure.
                    if force_repair && !self.follow && resolved_generation.is_none() {
                        publication = Some(publication_draft(
                            &state.run_id,
                            source.epoch,
                            ObservationPayload::ReportUnavailable {
                                reason: TypedReason::new(
                                    ReasonCode::Other,
                                    Some(
                                        "the run's process ended before a verified final \
                                         report publication was observed",
                                    ),
                                ),
                            },
                        ));
                    }
                }
                Ok(ReportWatch::Failed(reason)) => {
                    // A failed re-fetch never erases an established
                    // publication identity (the reducer holds it stale), so
                    // the failed fetch is presented only while the axis is
                    // unresolved.
                    if resolved_generation.is_none() {
                        publication = Some(publication_draft(
                            &state.run_id,
                            source.epoch,
                            ObservationPayload::ReportUnavailable { reason },
                        ));
                    }
                }
                Err(RepairRefusal::Read(err)) => {
                    // Transient (a mid-append read, a not-yet-captured
                    // custody): the axis keeps its state; the watch retries
                    // under its throttle.
                    warn!(%err, "the report publication watch read failed; it retries");
                }
                Err(refusal @ (RepairRefusal::IdentityReplaced | RepairRefusal::Unsupported)) => {
                    // Permanent, exactly as in the repair path: a replaced
                    // directory never again binds the admitted run identity,
                    // and a platform without descriptor custody performs no
                    // identity-bound read at all. The axis presents
                    // `Unavailable`; the watch never retries.
                    // The arm binds only the two permanent refusals.
                    let explanation = if matches!(refusal, RepairRefusal::IdentityReplaced) {
                        "the run directory no longer binds the admitted run identity"
                    } else {
                        CUSTODY_REQUIRES_UNIX
                    };
                    warn!("the report publication watch refuses: {explanation}");
                    self.report_watch_refused = true;
                    publication = Some(publication_draft(
                        &state.run_id,
                        source.epoch,
                        ObservationPayload::ReportUnavailable {
                            reason: TypedReason::new(ReasonCode::Other, Some(explanation)),
                        },
                    ));
                }
            }
        }
        // This pass's repair chunk, stamped BEFORE the drain: a concurrent
        // emission either completed before the stamp (queued, drained below)
        // or follows the block, and the merge below applies both sources in
        // ascending sequence order — application order stays sequence order
        // and the retained window's stream boundary never regresses. No
        // backlog, no stamp: an idle pass never touches the queue lock
        // beyond the drain itself, so repair never manufactures the
        // contention drops it exists to repair. The publication watch's fact
        // rides the same stamped block — the serving edge's one sequence
        // authority keeps the handoff in transport order with the lifecycle
        // it concludes.
        let chunk = self
            .repair_backlog
            .len()
            .min(bounds::PROJECTION_QUEUE_CAPACITY);
        let mut block: Vec<EnvelopeDraft> = self.repair_backlog.drain(..chunk).collect();
        // The deferred evidence publications ride the same stamped block —
        // they are NEVER in the repair backlog (a repair read replaces that
        // wholesale, and a publication has no journal representation to
        // restore it from).
        #[cfg(unix)]
        block.append(&mut self.pending_publications);
        if let Some(draft) = publication {
            block.push(draft);
        }
        let repair = if block.is_empty() {
            Vec::new()
        } else {
            queue.stamp_repair_block(block)
        };
        let envelopes = queue.drain();
        if envelopes.is_empty()
            && repair.is_empty()
            && dropped_delta == 0
            && wire_loss_delta == 0
            && wire_notices.is_empty()
            && !self.summary_pending
            && repair_refusal_notice.is_none()
        {
            return;
        }
        let mut merged = envelopes;
        merged.extend(repair);
        merged.sort_by_key(|envelope| envelope.stream_sequence);
        // Run-root admission binding (the delivered-record sight): the
        // first committed envelope the drain applies proves the suite
        // created the admitted root — the producer-edge hook already fired
        // on its emission, so this is the retry edge — and custody binds
        // before the projection work below: the common no-loss path never
        // arms a repair read, so without these binds the capture would
        // defer to a first loss a create→replace could precede. Outside
        // the projector lock: the capture does filesystem work.
        #[cfg(unix)]
        if !self.custody_bound
            && let Some(source) = &state.repair
            && merged
                .iter()
                .any(|envelope| envelope.authority == Authority::CommittedLifecycle)
        {
            self.bind_repair_custody(source);
        }
        let receipt_ns = state.clock.now_ns();
        let mut frames: Vec<String> = Vec::new();
        let gap_frames: Vec<String>;
        // Set when an APPLIED committed-lifecycle envelope could not be
        // framed (over the event-frame bound): the projection holds the fact
        // but the event stream can never carry it, so every connected
        // subscriber is forced to resync to a snapshot below.
        let mut committed_frame_lost = false;
        // Set when a committed fact applies at or behind the projection's
        // journal high-water at the moment it applies — a repair hole-fill:
        // a subscriber's journal-position precedence suppresses its bare
        // event frame (its position is not newer than what the client already
        // saw), so every subscriber resyncs onto the repaired snapshot below.
        // The comparison is per-envelope, never pass-open: the same pass's
        // earlier merged envelopes legitimately advance the high-water past
        // the hole before the replay reaches it.
        let mut repair_restored_behind_frontier = false;
        // Freshly applied trial seals/terminals awaiting their evidence
        // mint: (trial, targets). Collected in the apply loop and minted
        // right after it — a repair replay's deduped records never reach the
        // Applied arm, so replayed facts never re-mint.
        #[cfg(unix)]
        let mut evidence_mints: Vec<(TrialKey, Vec<EvidenceTarget>)> = Vec::new();
        // The pass boundary, the pass's locally recorded losses, and the
        // projection epoch are shared across the two locked sections: the
        // blocking evidence mints run BETWEEN them, off the projector lock
        // (never hold a lock across the mints' spawn_blocking I/O).
        let pass_token;
        let mut local_notices: Vec<GapNotice> = Vec::new();
        #[cfg(unix)]
        let epoch;
        {
            let mut projector = state.projector.lock().await;
            #[cfg(unix)]
            {
                epoch = projector.epoch();
            }
            // The pass boundary: notices recorded below (queue drops and
            // over-bound frames noted here, plus any window eviction the
            // applies cause) attribute above it.
            pass_token = projector.subscription_token(None);
            // A permanent repair refusal is gap-marked on the projection so
            // snapshots keep showing the repair path degraded beside the
            // loss it could not repair.
            if let Some(notice) = repair_refusal_notice {
                projector.note_gap(notice.clone());
                local_notices.push(notice);
            }
            // The wire pump's coverage signals (the observer's own
            // unavailable notice) and its losses (transport drops,
            // producer-reported refusals, undecodable frames) are recorded
            // the same way: attributed above this pass.
            for notice in wire_notices {
                projector.note_gap(notice.clone());
                local_notices.push(notice);
            }
            if wire_loss_delta > 0 {
                let notice = GapNotice::ObservationDropped {
                    count: wire_loss_delta,
                };
                projector.note_gap(notice.clone());
                local_notices.push(notice);
            }
            for mut envelope in merged {
                if envelope.observed_at_ns == 0 {
                    envelope.observed_at_ns = receipt_ns;
                }
                // A minted evidence publication applies through this loop one
                // pass after its mint (it rides the stamped block — see the
                // mint deferral below): its per-entity revision is the serving
                // edge's one sequence authority's stamp.
                #[cfg(unix)]
                if matches!(
                    envelope.payload,
                    ObservationPayload::TrialEvidencePublished { .. }
                ) {
                    envelope.entity_revision = EntityRevision(envelope.stream_sequence.0);
                }
                let pre_apply_frontier = projector.committed_frontier();
                match projector.apply(&envelope) {
                    Ok(ApplyOutcome::Applied) => {
                        // The finalization handoff's arming edge: a durable
                        // close (live or replayed) arms the publication
                        // watch. (Follow mode is armed from the start; a
                        // retained run's construction-time read may already
                        // have resolved the axis.) A verified publication
                        // never DISARMS the watch — a regrade's replay
                        // resolves the still-valid pre-regrade publication
                        // before the regrade's own lands, and a bare
                        // republication carries no journal signal to re-arm
                        // on — so the armed watch simply never stops; the
                        // projection's ordinal guard filters its reads.
                        if matches!(
                            envelope.payload,
                            ObservationPayload::GenerationClosed { .. }
                        ) {
                            self.report_watch_armed = true;
                        }
                        // The serving edge's evidence mint: a freshly applied
                        // trial seal publishes the agent-stage evidence set;
                        // a freshly applied terminal publishes the full set
                        // (the terminal's verification generation plus the
                        // phase-end capture artifacts). The mint runs after
                        // this pass's apply loop so application order stays
                        // stream-sequence order.
                        #[cfg(unix)]
                        {
                            let targets = match &envelope.payload {
                                ObservationPayload::AgentStageSealed { .. } => {
                                    Some(SEAL_MINT_TARGETS.to_vec())
                                }
                                ObservationPayload::TrialFinished { record, .. } => {
                                    Some(terminal_mint_targets(record))
                                }
                                _ => None,
                            };
                            if let (Some(targets), EntityId::Trial { trial }) =
                                (targets, &envelope.entity_id)
                            {
                                evidence_mints.push((trial.clone(), targets));
                            }
                        }
                        // Only a repair replay applies a committed fact at or
                        // behind the high-water: live facts arrive in journal
                        // order (strictly past it), and a replayed record the
                        // projection already holds dedupes out.
                        if envelope.authority == Authority::CommittedLifecycle
                            && let (Some(journal), Some(frontier)) =
                                (envelope.journal, pre_apply_frontier)
                            && journal <= frontier
                        {
                            repair_restored_behind_frontier = true;
                        }
                        match event_frame(&envelope) {
                            Ok(frame) => frames.push(frame),
                            Err(err) => {
                                // An over-bound envelope is a dropped
                                // observation, never a partial frame; the gap
                                // stays typed.
                                warn!(%err, "dropping an over-bound observation frame");
                                let notice = GapNotice::ObservationDropped { count: 1 };
                                projector.note_gap(notice.clone());
                                local_notices.push(notice);
                                // A committed fact (an oversized membership seed
                                // above all) that can never be framed: force a
                                // resync so the refetched snapshot — paged under
                                // the snapshot's own bound — carries it.
                                if envelope.authority == Authority::CommittedLifecycle {
                                    committed_frame_lost = true;
                                }
                            }
                        }
                    }
                    Ok(_) => {}
                    Err(err) => {
                        // Identity inconsistencies fail closed at the
                        // projection boundary; they never reach subscribers.
                        warn!(%err, "refusing an identity-inconsistent observation");
                        // A committed fact refused while membership is
                        // missing outpaced the repair read: it queued before
                        // the replayed seed stamped, so the merge applied it
                        // ahead of the seed. Its journal record is durable
                        // (the append precedes the observation callback), so
                        // the next repair read replays it in journal order
                        // under the restored seed — re-arm. A refusal on a
                        // seeded projector is a genuine identity violation no
                        // re-read repairs; it stays refused.
                        if envelope.authority == Authority::CommittedLifecycle
                            && !projector.is_membership_seeded()
                            && state.repair.is_some()
                            && !self.repair_refused
                        {
                            self.repair_pending = true;
                        }
                    }
                }
            }
        }
        // The evidence mints run OFF the projector lock: their
        // validated whole-artifact reads (spawn_blocking, bounded per target)
        // must never stall snapshots and subscribers behind slow filesystem
        // I/O. The minted drafts defer to the drain's pending-publication
        // queue and apply with the NEXT pass's stamped block — the drain's
        // one deferred-application channel: stamping there happens BEFORE
        // that pass's queue drain, so every producer envelope queued before
        // the stamp — including one that arrived during this pass's unlocked
        // mint — merges and applies ahead of the publications in ascending
        // sequence order. No queued envelope can receive a lower sequence
        // yet be projected after a publication (a client would permanently
        // suppress it via transport dedupe): application order stays sequence
        // order and the retained window's stream boundary never regresses.
        // The pending queue is DISTINCT from the journal-replay backlog: a
        // repair read replaces that backlog wholesale, and a publication has
        // no journal representation — it would otherwise be silently dropped.
        // The one-pass deferral is the window-only publication's designed
        // latency; a mint failure omits the target (absent, never fabricated)
        // and an all-failed mint publishes nothing.
        #[cfg(unix)]
        let publication_drafts = mint_evidence_publications(state, evidence_mints, epoch).await;
        #[cfg(unix)]
        self.pending_publications.extend(publication_drafts);
        {
            let mut projector = state.projector.lock().await;
            if dropped_delta > 0 {
                let notice = GapNotice::ObservationDropped {
                    count: dropped_delta,
                };
                projector.note_gap(notice.clone());
                local_notices.push(notice);
            }
            gap_frames = match projector.deltas_since(&pass_token, None) {
                // Every notice recorded this pass, in attribution order.
                Ok(batch) => gap_notice_frames(&batch.gaps),
                Err(_) => {
                    // The pass evicted past its own boundary; frame the
                    // locally recorded losses and leave the eviction
                    // high-water to the next snapshot's presentation.
                    debug!(
                        "a drain pass evicted past its own boundary; framing locally recorded losses"
                    );
                    gap_notice_frames(&local_notices)
                }
            };
            // The hole-fill's DURABLE, cursor-bound record — marked after
            // this pass's own gap framing so the pass token (minted at pass
            // open, at or past every earlier frontier) is never refused by
            // the marker the pass itself records. The live resync broadcast
            // below reaches only connected subscribers; a client whose
            // snapshot predates this repair and subscribes afterwards would
            // suppress the replayed restored fact under journal-position
            // precedence, so the projection refuses its stale cursor with
            // `journal_repaired` and the client resyncs onto the repaired
            // snapshot.
            if repair_restored_behind_frontier {
                projector.note_journal_repaired();
            }
            // The streamed summary carries the snapshot route's translation
            // for an unresolved retained run (no durable close): the browser
            // prefers summaries over the snapshot, so a retained follow must
            // never advertise the projector's raw Running.
            let mut summary = projector.summary_payload();
            if state.retained_unresolved
                && let ObservationPayload::RunSummaryObserved { execution, .. } = &mut summary
                && matches!(
                    execution,
                    ExecutionStatus::Running | ExecutionStatus::Preparing
                )
            {
                *execution = ExecutionStatus::Unresolved;
            }
            if let ObservationPayload::RunSummaryObserved {
                aggregates,
                execution,
                admission,
                final_report,
                ..
            } = &summary
            {
                let signature = (
                    aggregates.clone(),
                    *execution,
                    *admission,
                    final_report.clone(),
                );
                if self.last_signature.as_ref() != Some(&signature) {
                    self.summary_pending = true;
                }
                if self.summary_pending && self.last_summary_at.elapsed() >= SUMMARY_MIN_INTERVAL {
                    let revision =
                        EntityRevision(state.summary_revision.fetch_add(1, Ordering::Relaxed));
                    // The summary rides the bounded queue so its transport
                    // sequence stays in the producers' order and overflow
                    // coalesces it in place (only the latest is meaningful).
                    queue.emit(EnvelopeDraft {
                        run_id: state.run_id.clone(),
                        observation_epoch: projector.epoch(),
                        entity_id: EntityId::Run,
                        entity_revision: revision,
                        authority: Authority::ProvisionalObservation,
                        observed_at_ns: receipt_ns,
                        producer: None,
                        journal: None,
                        payload: summary,
                    });
                    self.last_signature = Some(signature);
                    self.summary_pending = false;
                    self.last_summary_at = Instant::now();
                }
            }
        }
        // Loss frames precede the pass's event frames: a permanently
        // connected viewer sees coverage loss before the newer facts. An
        // unframeable committed fact follows its loss frame: every connected
        // subscriber resyncs to a snapshot, which carries the fact paged
        // under the snapshot bound (`window_evicted` — the event stream
        // cannot serve the fact from the retained window).
        for frame in gap_frames {
            let _ = state.frames.send(frame);
        }
        if committed_frame_lost {
            let _ = state.frames.send(resync_frame(ResyncReason::WindowEvicted));
        }
        // A repair hole-fill resyncs every subscriber onto the repaired
        // snapshot BEFORE the restored fact's event frame: a client whose
        // journal high-water already passed the hole suppresses that frame
        // under journal-position precedence, so the frame alone would never
        // surface the restored record (the browser keeps its own precedence
        // as defense-in-depth).
        if repair_restored_behind_frontier {
            let _ = state
                .frames
                .send(resync_frame(ResyncReason::JournalRepaired));
        }
        for frame in frames {
            let _ = state.frames.send(frame);
        }
    }
}

/// The drain loop: pumps the wire transport into the projection queue (a
/// live run's `frames`), applies queued envelopes to the projector and
/// broadcasts them; never blocks producers. `follow` (a retained run whose
/// journal lacks a durable close) additionally polls the journal tail on the
/// follow cadence so new committed progress reaches viewers.
async fn drain_loop(
    state: Arc<ServerState>,
    queue: Arc<BoundedObservationQueue>,
    wire: Option<(FrameReceiver, wire::WebWireReducer)>,
    follow: bool,
    mut shutdown: watch::Receiver<bool>,
) {
    let mut drain = Drain::new(&queue, wire, follow);
    let mut interval = tokio::time::interval(DRAIN_INTERVAL);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = interval.tick() => {}
            _ = shutdown.changed() => {
                // The final pass forces a pending repair read and then
                // drains the whole repair backlog (one queue-capacity chunk
                // per pass) so a committed loss recorded just before
                // shutdown is still repaired for connected viewers; the
                // durable record for later viewers is the journal itself.
                // Deferred evidence publications (never journaled) flush the
                // same way.
                drain.pass(&state, &queue, true).await;
                while drain.has_pending() {
                    drain.pass(&state, &queue, true).await;
                }
                break;
            }
        }
        drain.pass(&state, &queue, false).await;
    }
}

/// The heartbeat loop: every subscriber receives a `heartbeat` frame every 5
/// s so the client can distinguish a quiet live run from a dead transport.
async fn heartbeat_loop(state: Arc<ServerState>, mut shutdown: watch::Receiver<bool>) {
    let mut interval = tokio::time::interval(HEARTBEAT_INTERVAL);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = interval.tick() => {}
            _ = shutdown.changed() => break,
        }
        let frame = format!(
            "{{\"frame\":\"heartbeat\",\"at_ns\":{}}}",
            state.clock.now_ns()
        );
        let _ = state.frames.send(frame);
    }
}

/// The request router: method gate, exact Host guard, then the page/asset and
/// read-API trees. Everything else fails closed with a typed error.
async fn route(state: Arc<ServerState>, request: Request<Incoming>) -> Response<Body> {
    let method = request.method().clone();
    if !matches!(method, Method::GET | Method::HEAD) {
        let mut response = typed_error(
            &state,
            &method,
            StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
        );
        response
            .headers_mut()
            .insert(ALLOW, HeaderValue::from_static("GET, HEAD"));
        return response;
    }
    if !request_host_allowed(&state, &request) {
        return typed_error(&state, &method, StatusCode::FORBIDDEN, "forbidden_host");
    }
    let path = request.uri().path().to_owned();
    let query = request.uri().query().map(str::to_owned);
    if let Some(rest) = path.strip_prefix("/eval/") {
        return page_route(&state, &method, rest, query.as_deref());
    }
    if let Some(rest) = path.strip_prefix("/api/v1/eval-observe/runs/") {
        return api_route(state, method, rest, request).await;
    }
    typed_error(&state, &method, StatusCode::NOT_FOUND, "not_found")
}

/// The canonical trailing-slash redirect target for a run page.
///
/// Relative (`./<id>/`), so a gateway that serves the local edge under a path
/// prefix keeps the redirect inside that prefix: the browser resolves it
/// against the public request URL, where a root-absolute `/eval/<id>/` would
/// drop the prefix. The query string is carried across so a deep link
/// (`?trial=…`) survives the slash canonicalization.
fn page_redirect_location(id: &str, query: Option<&str>) -> String {
    let mut location = format!("./{id}/");
    if let Some(query) = query.filter(|query| !query.is_empty()) {
        location.push('?');
        location.push_str(query);
    }
    location
}

/// The page and asset route: `/eval/<id>` redirects to the trailing-slash
/// page (so the app's relative asset URLs resolve under the run), and
/// `/eval/<id>/<asset>` serves the exact-match embedded map only.
fn page_route(
    state: &ServerState,
    method: &Method,
    rest: &str,
    query: Option<&str>,
) -> Response<Body> {
    let (id, leaf) = match rest.split_once('/') {
        Some((id, leaf)) => (id, Some(leaf)),
        None => (rest, None),
    };
    if id != state.run_id {
        return typed_error(state, method, StatusCode::NOT_FOUND, "unknown_run");
    }
    let Some(leaf) = leaf else {
        let mut response = respond(
            state,
            method,
            StatusCode::PERMANENT_REDIRECT,
            "text/plain; charset=utf-8",
            Bytes::new(),
        );
        if let Ok(location) = HeaderValue::from_str(&page_redirect_location(id, query)) {
            response.headers_mut().insert(LOCATION, location);
        }
        return response;
    };
    let asset_path = if leaf.is_empty() { "index.html" } else { leaf };
    let Some(asset) = EVAL_ASSETS.iter().find(|asset| asset.path == asset_path) else {
        return typed_error(state, method, StatusCode::NOT_FOUND, "not_found");
    };
    respond(
        state,
        method,
        StatusCode::OK,
        asset.content_type,
        Bytes::from_static(asset.bytes),
    )
}

/// The versioned read API under `/api/v1/eval-observe/runs/<id>/`.
async fn api_route(
    state: Arc<ServerState>,
    method: Method,
    rest: &str,
    request: Request<Incoming>,
) -> Response<Body> {
    let Some((id, leaf)) = rest.split_once('/') else {
        return typed_error(&state, &method, StatusCode::NOT_FOUND, "not_found");
    };
    if id != state.run_id {
        return typed_error(&state, &method, StatusCode::NOT_FOUND, "unknown_run");
    }
    match leaf {
        "snapshot" => snapshot_route(&state, &method).await,
        "repetitions" => repetitions_route(&state, &method, request.uri().query()).await,
        "ws" => ws_route(&state, &method, request),
        _ => {
            // The permissioned evidence route: `/evidence/{opaque_reference}`.
            // The reference is one path segment of opaque text (its encoding
            // is URL-safe and never contains `/`); anything else fails the
            // decode closed below.
            if let Some(reference) = leaf.strip_prefix("evidence/") {
                return evidence_route(&state, &method, reference, request.uri().query()).await;
            }
            typed_error(&state, &method, StatusCode::NOT_FOUND, "not_found")
        }
    }
}

/// The snapshot route: one consistent projection revision, bounded at the
/// documented 1 MiB body limit.
async fn snapshot_route(state: &Arc<ServerState>, method: &Method) -> Response<Body> {
    let mut snapshot = { state.projector.lock().await.snapshot() };
    if state.retained_unresolved
        && matches!(
            snapshot.execution,
            ExecutionStatus::Running | ExecutionStatus::Preparing
        )
    {
        snapshot.execution = ExecutionStatus::Unresolved;
    }
    let body = match serde_json::to_vec(&snapshot) {
        Ok(body) => body,
        Err(err) => {
            warn!(%err, "snapshot serialization failed");
            return typed_error(
                state,
                method,
                StatusCode::INTERNAL_SERVER_ERROR,
                "snapshot_unavailable",
            );
        }
    };
    if body.len() > bounds::MAX_SNAPSHOT_BYTES {
        // The projection degrades to stay under the bound; an excess here is
        // a contract violation and fails closed rather than serving it.
        return typed_error(
            state,
            method,
            StatusCode::INTERNAL_SERVER_ERROR,
            "snapshot_oversize",
        );
    }
    respond(state, method, StatusCode::OK, JSON, Bytes::from(body))
}

/// The repetition-page route: serves one page against the opaque cursor
/// bound to the snapshot's run, epoch, and boundary.
async fn repetitions_route(
    state: &Arc<ServerState>,
    method: &Method,
    query: Option<&str>,
) -> Response<Body> {
    let cursor = query.and_then(|query| {
        url::form_urlencoded::parse(query.as_bytes())
            .find_map(|(key, value)| (key == "cursor").then(|| value.into_owned()))
    });
    let Some(cursor) = cursor else {
        return typed_error(state, method, StatusCode::BAD_REQUEST, "cursor_invalid");
    };
    let page = {
        state
            .projector
            .lock()
            .await
            .repetitions_page(&cursor, None, DEFAULT_REPETITION_PAGE)
    };
    match page {
        Ok(page) => {
            // The wire page (the reducers' RepetitionPage is presentation-owned
            // and not serde): the client's `{ repetitions, next_cursor }` shape.
            #[derive(serde::Serialize)]
            struct RepetitionPageWire<'a> {
                repetitions: &'a [aiperf_eval::model::observe::snapshot::RepetitionSummary],
                next_cursor: Option<&'a str>,
            }
            let wire = RepetitionPageWire {
                repetitions: &page.repetitions,
                next_cursor: page.next_cursor.as_deref(),
            };
            let body = match serde_json::to_vec(&wire) {
                Ok(body) => body,
                Err(err) => {
                    warn!(%err, "repetition page serialization failed");
                    return typed_error(
                        state,
                        method,
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "page_unavailable",
                    );
                }
            };
            if body.len() > bounds::MAX_SNAPSHOT_BYTES {
                return typed_error(
                    state,
                    method,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "page_oversize",
                );
            }
            respond(state, method, StatusCode::OK, JSON, Bytes::from(body))
        }
        Err(ObserveError::CursorInvalid { .. }) => {
            typed_error(state, method, StatusCode::BAD_REQUEST, "cursor_invalid")
        }
        Err(ObserveError::ResyncRequired { reason }) => typed_resync_error(state, method, reason),
        Err(err) => {
            warn!(%err, "repetition page failed");
            typed_error(
                state,
                method,
                StatusCode::INTERNAL_SERVER_ERROR,
                "page_unavailable",
            )
        }
    }
}

/// The evidence route: `GET /api/v1/eval-observe/runs/<id>/evidence/<ref>`.
/// The opaque reference is the capability — minted server-side against the
/// admitted run's bound identity and revalidated at every read — under the
/// same Host/method/CSP guards as every read route (the global gates run
/// first). The target named by the reference selects the helper: a
/// trajectory reference pages validated rows with bounded previews, a
/// payload reference pages full payload content in byte windows, and an
/// artifact reference pages the member's bytes. Validated reads run off the
/// request executor (`spawn_blocking`) so a bounded read never stalls the
/// drain, and the serialized body is the documented final guard on the 1 MiB
/// page bound. Errors are the helper's typed, content-free vocabulary.
#[cfg(unix)]
async fn evidence_route(
    state: &Arc<ServerState>,
    method: &Method,
    reference: &str,
    query: Option<&str>,
) -> Response<Body> {
    let Some(surface) = &state.evidence else {
        return typed_error(
            state,
            method,
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable",
        );
    };
    let reference = match EvidenceRef::decode(reference) {
        Ok(reference) => reference,
        Err(error) => return evidence_error(state, method, error),
    };
    let Some(page) = parse_evidence_page(query) else {
        return typed_error(state, method, StatusCode::BAD_REQUEST, "page_invalid");
    };
    let scope = match surface.scope() {
        Ok(scope) => scope,
        Err(error) => return evidence_error(state, method, error),
    };
    match tokio::task::spawn_blocking(move || evidence_body(&scope, &reference, page)).await {
        Ok(Ok(body)) => respond(state, method, StatusCode::OK, JSON, Bytes::from(body)),
        Ok(Err(error)) => evidence_error(state, method, error),
        Err(err) => {
            warn!(%err, "the evidence resolution task failed");
            typed_error(
                state,
                method,
                StatusCode::SERVICE_UNAVAILABLE,
                "unavailable",
            )
        }
    }
}

/// The evidence route fails closed off unix: descriptor-relative evidence
/// custody is unix-only, exactly like `aiperf-eval-evidence`'s scope itself.
#[cfg(not(unix))]
async fn evidence_route(
    state: &Arc<ServerState>,
    method: &Method,
    _reference: &str,
    _query: Option<&str>,
) -> Response<Body> {
    typed_error(
        state,
        method,
        StatusCode::SERVICE_UNAVAILABLE,
        "unavailable",
    )
}

/// Resolves one evidence reference to its serialized page body. The target
/// kind selects the validated read; byte-window pages (payload and artifact
/// content) re-window smaller until the serialized body respects the 1 MiB
/// page bound — JSON escaping can multiply a raw window — which adjusts the
/// served window's `next_offset` honestly rather than truncating or
/// rejecting a valid request.
#[cfg(unix)]
fn evidence_body(
    scope: &EvidenceScope,
    reference: &EvidenceRef,
    page: EvidencePage,
) -> Result<Vec<u8>, EvidenceError> {
    match reference.target() {
        EvidenceTarget::Trajectory => {
            // Row pages carry their own byte budget with headroom for this
            // envelope; the bound check is the fail-closed final guard.
            let rows = scope.trajectory_rows(
                reference,
                RowPageRequest {
                    offset: page.offset,
                    limit: page.limit,
                },
            )?;
            let body = serde_json::to_vec(&rows).map_err(|_| EvidenceError::Unavailable)?;
            if body.len() > bounds::MAX_SNAPSHOT_BYTES {
                return Err(EvidenceError::Oversize);
            }
            Ok(body)
        }
        EvidenceTarget::TrajectoryPayload { .. } => {
            paged_json_body(page, |request| scope.trajectory_payload(reference, request))
        }
        _ => paged_json_body(page, |request| scope.artifact_bytes(reference, request)),
    }
}

/// Maps the evidence helper's typed, content-free failures onto HTTP status
/// codes; the body's `kind` is the helper's stable token.
#[cfg(unix)]
fn evidence_error(state: &ServerState, method: &Method, error: EvidenceError) -> Response<Body> {
    let status =
        StatusCode::from_u16(error.status_code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    typed_error(state, method, status, error.kind())
}

/// The WebSocket subscription route: GET + `Upgrade: websocket` + exact
/// `Origin` + a `Sec-WebSocket-Key`, with `epoch` and `revision` query
/// parameters naming the client's snapshot boundary. Validation failures
/// answer with typed HTTP errors before any upgrade; a cursor the retained
/// window cannot serve is answered post-upgrade with a `resync_required`
/// frame (the wire contract's designed repair flow).
fn ws_route(
    state: &Arc<ServerState>,
    method: &Method,
    mut request: Request<Incoming>,
) -> Response<Body> {
    // The upgrade requires GET exactly (the global gate also admits HEAD,
    // which must never switch protocols).
    if *method != Method::GET {
        let mut response = typed_error(
            state,
            method,
            StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
        );
        response
            .headers_mut()
            .insert(ALLOW, HeaderValue::from_static("GET"));
        return response;
    }
    let has_upgrade = request
        .headers()
        .get(UPGRADE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("websocket"));
    if !has_upgrade {
        return typed_error(
            state,
            method,
            StatusCode::UPGRADE_REQUIRED,
            "upgrade_required",
        );
    }
    if !request_origin_allowed(state, &request) {
        return typed_error(state, method, StatusCode::FORBIDDEN, "forbidden_origin");
    }
    let Some(key) = request.headers().get(SEC_WEBSOCKET_KEY).cloned() else {
        return typed_error(
            state,
            method,
            StatusCode::BAD_REQUEST,
            "websocket_key_required",
        );
    };
    if key.as_bytes().is_empty() {
        return typed_error(
            state,
            method,
            StatusCode::BAD_REQUEST,
            "websocket_key_required",
        );
    }
    let query = request.uri().query().unwrap_or("");
    let param = |name: &str| {
        url::form_urlencoded::parse(query.as_bytes())
            .find_map(|(key, value)| (key == name).then(|| value.into_owned()))
    };
    let (Some(epoch), Some(revision)) = (param("epoch"), param("revision")) else {
        return typed_error(state, method, StatusCode::BAD_REQUEST, "cursor_invalid");
    };
    let (Ok(epoch), Ok(revision)) = (epoch.parse::<u64>(), revision.parse::<u64>()) else {
        return typed_error(state, method, StatusCode::BAD_REQUEST, "cursor_invalid");
    };
    let on_upgrade = hyper::upgrade::on(&mut request);
    let session_state = state.clone();
    tokio::spawn(async move {
        let Ok(upgraded) = on_upgrade.await else {
            return;
        };
        ws_session(session_state, TokioIo::new(upgraded), epoch, revision).await;
    });
    let mut response = Response::new(Full::new(Bytes::new()));
    *response.status_mut() = StatusCode::SWITCHING_PROTOCOLS;
    let headers = response.headers_mut();
    headers.insert(CONNECTION, HeaderValue::from_static("Upgrade"));
    headers.insert(UPGRADE, HeaderValue::from_static("websocket"));
    if let Ok(accept) = HeaderValue::from_str(&derive_accept_key(key.as_bytes())) {
        headers.insert(SEC_WEBSOCKET_ACCEPT, accept);
    }
    response
}

/// One WebSocket session: atomically bridge the client's snapshot boundary to
/// the retained deltas, then forward live frames. The broadcast receiver is
/// created BEFORE the projection read, so an envelope applied between the two
/// is replayed from the receiver and the client's transport-sequence dedupe
/// drops the duplicate — the boundary never silently loses a terminal event.
/// Gap notices attributed above the cursor are framed as `gap_notice` BEFORE
/// the newer replayed events: the client sees the coverage loss before the
/// facts. A lagging subscriber exhausts the per-client unsent budget and is
/// disconnected with `resync_required` guidance; execution is never
/// backpressured.
async fn ws_session(
    state: Arc<ServerState>,
    stream: TokioIo<hyper::upgrade::Upgraded>,
    epoch: u64,
    revision: u64,
) {
    let mut socket = WebSocketStream::from_raw_socket(stream, Role::Server, None).await;
    let mut receiver = state.frames.subscribe();
    let bridge = {
        let token = |revision: u64| {
            CursorToken {
                run_id: state.run_id.clone(),
                observation_epoch: ObservationEpoch(epoch),
                revision,
                query_fingerprint: None,
                position: None,
            }
            .encode()
        };
        let projector = state.projector.lock().await;
        if state.static_replay {
            // A static run's window is the whole admission replay: bridge
            // from the origin so a fresh client (whose snapshot boundary sits
            // above the replay) still receives the admission-minted
            // window-only evidence publications; the client's transport
            // dedupe skips everything its snapshot already carries and folds
            // the idempotent publications. A window that evicted its oldest
            // entries (a large closed suite run) cannot serve the origin —
            // fall back to the client's own boundary; the evicted
            // publications stay honestly absent, never fabricated.
            match projector.deltas_since(&token(0), None) {
                Ok(batch) => Ok(batch),
                Err(ObserveError::ResyncRequired {
                    reason: ResyncReason::WindowEvicted,
                }) => projector.deltas_since(&token(revision), None),
                Err(error) => Err(error),
            }
        } else {
            projector.deltas_since(&token(revision), None)
        }
    };
    match bridge {
        Ok(batch) => {
            // Coverage loss attributed above the client's boundary is framed
            // before the newer replayed events.
            for frame in gap_notice_frames(&batch.gaps) {
                if socket.send(Message::Text(frame.into())).await.is_err() {
                    return;
                }
            }
            for envelope in &batch.envelopes {
                match event_frame(envelope) {
                    Ok(frame) => {
                        if socket.send(Message::Text(frame.into())).await.is_err() {
                            return;
                        }
                    }
                    Err(err) => {
                        // An over-bound replayed envelope is never partially
                        // sent. A COMMITTED one (an oversized membership seed
                        // above all) would make the replay silently
                        // incomplete — the provisional skip's gap notice does
                        // not resync the client — so the bridge answers
                        // resync_required and closes: the refetched snapshot
                        // carries the fact paged under the snapshot bound. A
                        // provisional loss keeps its gap notice riding the
                        // batch.
                        if envelope.authority == Authority::CommittedLifecycle {
                            warn!(%err, "an over-bound committed envelope cannot ride the bridge");
                            let _ = socket
                                .send(Message::Text(
                                    resync_frame(ResyncReason::WindowEvicted).into(),
                                ))
                                .await;
                            let _ = socket.close(None).await;
                            return;
                        }
                        warn!(%err, "skipping an over-bound replayed frame");
                    }
                }
            }
        }
        Err(ObserveError::ResyncRequired { reason }) => {
            let _ = socket
                .send(Message::Text(resync_frame(reason).into()))
                .await;
            let _ = socket.close(None).await;
            return;
        }
        Err(err) => {
            // A cursor that cannot decode or binds beyond the projection
            // fails closed; the client refetches a snapshot on close.
            debug!(%err, "refusing a websocket subscription cursor");
            let _ = socket.close(None).await;
            return;
        }
    }
    let mut shutdown = state.shutdown.clone();
    loop {
        tokio::select! {
            frame = socket.next() => match frame {
                Some(Ok(Message::Close(_))) | None => break,
                Some(Ok(Message::Ping(payload))) => {
                    if socket.send(Message::Pong(payload)).await.is_err() {
                        break;
                    }
                }
                // The viewer sends no application messages; the protocol is
                // server-to-client only.
                Some(Ok(_)) => {}
                Some(Err(_)) => break,
            },
            event = receiver.recv() => match event {
                Ok(frame) => {
                    if socket.send(Message::Text(frame.into())).await.is_err() {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    let _ = socket
                        .send(Message::Text(resync_frame(ResyncReason::WindowEvicted).into()))
                        .await;
                    let _ = socket.close(None).await;
                    break;
                }
                Err(broadcast::error::RecvError::Closed) => break,
            },
            _ = shutdown.changed() => {
                let _ = socket.close(None).await;
                break;
            }
        }
    }
}

/// A response with the shared security headers; HEAD carries the same
/// headers as GET with an empty body.
fn respond(
    state: &ServerState,
    method: &Method,
    status: StatusCode,
    content_type: &'static str,
    bytes: Bytes,
) -> Response<Body> {
    let mut response = Response::new(Full::new(if *method == Method::HEAD {
        Bytes::new()
    } else {
        bytes.clone()
    }));
    *response.status_mut() = status;
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(CONTENT_LENGTH, decimal_header(bytes.len()));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    headers.insert(CONTENT_SECURITY_POLICY, state.csp.clone());
    response
}

/// The request's `Host` is one this server admits: the address it bound, or —
/// on a wildcard bind — any literal address of this host at the bound port.
/// See [`WebBind::admits_authority`] for why a name is never admitted.
fn request_host_allowed(state: &ServerState, request: &Request<Incoming>) -> bool {
    request_host(request).is_some_and(|host| state.bind.admits_authority(host))
}

/// The request's `Host` header, when it is present and readable.
fn request_host(request: &Request<Incoming>) -> Option<&str> {
    request
        .headers()
        .get(HOST)
        .and_then(|value| value.to_str().ok())
}

/// The WebSocket request's `Origin` is one this server admits. An absent origin
/// is refused: browsers always send one, so its absence is not a browser.
fn request_origin_allowed(state: &ServerState, request: &Request<Incoming>) -> bool {
    let Some(host) = request_host(request) else {
        return false;
    };
    request
        .headers()
        .get(ORIGIN)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|origin| state.bind.admits_origin(origin, host))
}

/// A content-free typed error body (typed errors, never protected
/// paths or upstream bodies).
fn typed_error(
    state: &ServerState,
    method: &Method,
    status: StatusCode,
    kind: &'static str,
) -> Response<Body> {
    let body = format!("{{\"error\":{{\"kind\":\"{kind}\"}}}}");
    respond(state, method, status, JSON, Bytes::from(body))
}

/// A typed resync error carrying the contract's reason code.
fn typed_resync_error(
    state: &ServerState,
    method: &Method,
    reason: ResyncReason,
) -> Response<Body> {
    let kind = resync_reason_kind(reason);
    let body = format!("{{\"error\":{{\"kind\":\"resync_required\",\"reason\":\"{kind}\"}}}}");
    respond(state, method, StatusCode::CONFLICT, JSON, Bytes::from(body))
}

/// A decimal content-length header value; decimal digits are always valid
/// header bytes, so the fallback is unreachable.
fn decimal_header(value: usize) -> HeaderValue {
    match HeaderValue::from_str(&value.to_string()) {
        Ok(value) => value,
        Err(_) => HeaderValue::from_static("0"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CSP a loopback ephemeral bind composes, for fixtures that only need
    /// a valid header value: the same derivation production uses, so a fixture
    /// cannot pass with a policy the server would never serve.
    fn test_csp() -> HeaderValue {
        content_security_policy_with_connect(&[
            "ws://127.0.0.1:0".to_owned(),
            "ws://localhost:0".to_owned(),
        ])
        .expect("the test CSP composes")
    }

    /// The slash redirect must stay inside a gateway's serving prefix. A
    /// relative `Location` resolves against the public request URL, so the
    /// browser keeps whatever prefix it used; a root-absolute `/eval/<id>/`
    /// would escape it. The query survives the canonicalization.
    #[test]
    fn page_redirect_location_is_relative_and_carries_the_query() {
        let raw = page_redirect_location("run-1", None);
        assert_eq!(raw, "./run-1/");
        assert!(
            !raw.starts_with('/'),
            "a root-absolute Location drops the serving prefix"
        );
        assert_eq!(
            page_redirect_location("run-1", Some("trial=abc&tab=transcript")),
            "./run-1/?trial=abc&tab=transcript"
        );
        // An empty query is not emitted as a bare `?`.
        assert_eq!(page_redirect_location("run-1", Some("")), "./run-1/");

        // Resolve as a browser does: origin root and a stripped `/aiperf`
        // mount both keep their prefix.
        for (request, expected) in [
            ("http://h/eval/run-1", "http://h/eval/run-1/"),
            (
                "http://gw/aiperf/eval/run-1",
                "http://gw/aiperf/eval/run-1/",
            ),
        ] {
            let resolved = url::Url::parse(request)
                .unwrap()
                .join(raw.as_str())
                .unwrap();
            assert_eq!(resolved.as_str(), expected);
        }
    }

    /// Custody must bind at the FIRST committed EMISSION — the producer edge,
    /// synchronously on the commit path — never in the async drain, whose
    /// first-sight bind a create→replace landing between commit and drain
    /// could supply a successor to. The frame channel's committed-lifecycle
    /// hook is the whole mechanism under test here: no drain task exists, so
    /// a bound custody after one committed-class emission is the producer
    /// edge's work alone — and the captured identity pins the ORIGINAL
    /// directory, so a same-path replacement afterwards refuses repair.
    #[cfg(unix)]
    #[test]
    fn the_first_committed_emission_binds_custody_before_any_drain_pass() {
        use std::os::unix::fs::MetadataExt as _;
        let temp = tempfile::tempdir().expect("tempdir");
        let admitted = temp.path().join("admitted");
        let repair = Arc::new(
            JournalRepair::bind(&admitted, ObservationEpoch(0), "digest".to_owned())
                .expect("the repair source binds lazily"),
        );
        assert!(
            repair.custody.lock().expect("the custody lock").is_none(),
            "nothing is captured while the directory does not exist"
        );
        let (channel, _receiver) = FrameChannel::new(1);
        repair.register_producer_edge_bind(&channel);

        // The suite creates the root and its first committed record is
        // emitted: custody binds on the emission path itself.
        std::fs::create_dir(&admitted).expect("create the admitted root");
        let original = std::fs::metadata(&admitted).expect("stat the admitted root");
        aiperf_eval::runs::scheduler::observe_v2::EvalRunEventSink::emit(
            &channel,
            "{}".to_owned(),
            aiperf_eval::runs::scheduler::observe_v2::EvalRunDropClass::Committed,
        );
        {
            let slot = repair.custody.lock().expect("the custody lock");
            let custody = slot
                .as_ref()
                .expect("custody bound at the first committed emission");
            assert_eq!(
                custody.identity,
                (original.dev(), original.ino()),
                "the captured identity is the directory the first record's eval run created"
            );
        }

        // A same-path replacement afterwards: the re-verification fails the
        // successor and repair refuses closed.
        let moved = temp.path().join("admitted-moved");
        std::fs::rename(&admitted, &moved).expect("move the admitted root aside");
        std::fs::create_dir(&admitted).expect("swap in the successor");
        assert!(matches!(
            repair.repair_drafts("run-edge-bind"),
            Err(RepairRefusal::IdentityReplaced)
        ));
    }

    /// A minimal real run directory (plan + an open-and-started journal) for
    /// a drain-level probe's repair source.
    fn repair_source_dir(
        parent: &Path,
    ) -> (
        PathBuf,
        String,
        aiperf_eval::model::wire::trial::identity::RepetitionKey,
    ) {
        use aiperf_eval::model::wire::journal::JOURNAL_SCHEMA;
        use aiperf_eval::model::wire::trial::identity::RepetitionKey;
        use aiperf_eval::runs::journal::EvalJournal;
        use aiperf_eval::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask};
        let dir = parent.join("run-follow-source");
        std::fs::create_dir_all(&dir).expect("create the run dir");
        let config = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": { "kind": "harbor", "lock": "/unused/lock.json", "max_source_bytes": 1048576, "max_source_entries": 100, "tasks": ["task-1"] },
            "endpoint_profiles": { "p": { "urls": ["http://repair-unused.invalid:9/v1"], "model": "repair-model", "streaming": true } },
            "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 8, "wall_time_seconds": 600.0 }, "sampling": { "temperature": 0.0, "max_output_tokens": 64 } },
            "sandbox": { "verifier_egress": "none" }, "run": {}
        }))
        .expect("the fixture config parses");
        let plan = EvalRunPlanDocument {
            schema: "aiperf.eval/1".into(),
            kind: "scheduled".into(),
            eligibility_program_timing: None,
            config,
            lock_sha256: "1".repeat(64),
            selection_sha256: "2".repeat(64),
            tasks: vec![PlannedTask {
                name: "task-1".into(),
                ordinal: 0,
                harbor_sha256: "3".repeat(64),
                source_digest: "4".repeat(64),
                normalized_package_digest: "5".repeat(64),
            }],
            agent_definition_digest: "6".repeat(64),
            aiperf: "fixture".into(),
            image_ledger_sha256: None,
            verifier_version: None,
            comparability_key: "7".repeat(64),
            token_source: None,
            timing_comparability_key: None,
            environment: None,
            report_hash_key: "8".repeat(64),
            eligibility_task_timing: None,
        };
        std::fs::write(
            dir.join("plan.json"),
            serde_json::to_vec(&plan).expect("plan serializes"),
        )
        .expect("write the plan");
        let digest = plan.digest().expect("the fixture plan digests");
        let trial = RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "task-1".to_owned(),
            repetition_index: 0,
        };
        let mut journal = EvalJournal::create(
            &dir.join("journal.jsonl"),
            std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
            EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: digest.clone(),
                comparability_key: plan.comparability_key.clone(),
                aiperf: "fixture".into(),
            },
        )
        .expect("create the journal");
        journal
            .append(EvalJournalEvent::TrialStarted {
                key: aiperf_eval::model::wire::trial::identity::TrialKey {
                    repetition: trial.clone(),
                    trial_index: 0,
                },
                verify_only: false,
            })
            .expect("append the start");
        journal
            .append(EvalJournalEvent::TrialFinished {
                key: aiperf_eval::model::wire::trial::identity::TrialKey {
                    repetition: trial.clone(),
                    trial_index: 0,
                },
                classification:
                    aiperf_eval::model::report::classification::TrialClassification::Scored {
                        passed: true,
                        authority:
                            aiperf_eval::model::report::vocabulary::Authority::AiperfVerified,
                    },
                reward: Some(1.0),
                record: aiperf_eval::model::wire::trial::identity::RunRelativePath::new(
                    "records/p/verify-0/verification.json",
                )
                .expect("a valid run-relative record path"),
                trajectory_sha256: None,
                stop: None,
                frozen_patch: false,
                session_retire_errors: 0,
            })
            .expect("append the terminal");
        journal
            .append(EvalJournalEvent::Closed { complete: true })
            .expect("append the durable close");
        drop(journal);
        (dir, digest, trial)
    }

    /// Writes a synthetic but fully valid publication beneath `dir` — the
    /// exact shape the publisher emits (content-addressed member blobs, the
    /// immutable generation manifest binding the raw `plan.json` bytes hash,
    /// and the atomic current-generation pointer written last) — with
    /// `marker` distinguishing one fixture publication's identity from
    /// another's under the SAME plan identity. Returns the pointer's manifest
    /// SHA-256.
    #[cfg(unix)]
    fn write_admission_publication(dir: &Path, marker: &str) -> String {
        use aiperf_eval::model::report::generation as publication;
        use sha2::Digest as _;
        let journal_bytes = std::fs::read(dir.join("journal.jsonl")).expect("read the journal");
        let plan_sha256 = format!(
            "{:x}",
            sha2::Sha256::digest(std::fs::read(dir.join("plan.json")).expect("read the plan"))
        );
        let prefix = publication::JournalPrefix {
            generation: 0,
            content: publication::PublicBlob {
                bytes: journal_bytes.len() as u64,
                sha256: format!("{:x}", sha2::Sha256::digest(&journal_bytes)),
            },
        };
        let public = dir.join("public");
        let blobs = public.join("blobs");
        std::fs::create_dir_all(&blobs).expect("create the blob directory");
        let mut members = std::collections::BTreeMap::new();
        for (member, content) in [
            (
                publication::PublicMember::ReportJson,
                format!("{{\"schema\":\"fixture-report/1\",\"marker\":\"{marker}\"}}\n")
                    .into_bytes(),
            ),
            (
                publication::PublicMember::ReportMarkdown,
                format!("# fixture report {marker}\n").into_bytes(),
            ),
        ] {
            let blob = publication::PublicBlob {
                bytes: content.len() as u64,
                sha256: format!("{:x}", sha2::Sha256::digest(&content)),
            };
            std::fs::write(blobs.join(&blob.sha256), &content).expect("write the member blob");
            members.insert(member, blob);
        }
        let manifest = publication::ReportGeneration {
            schema: publication::GENERATION_SCHEMA.to_owned(),
            generation: 0,
            projection: publication::ProjectionIdentity {
                projector: publication::PROJECTOR.to_owned(),
                rendering_version: "test".to_owned(),
                auxiliary_sha256: "9".repeat(64),
                plan_sha256,
                journal_prefixes: vec![prefix],
                members,
            },
        };
        manifest.validate().expect("the fixture manifest validates");
        let manifest_bytes = serde_json::to_vec(&manifest).expect("the manifest serializes");
        let manifest_sha256 = format!("{:x}", sha2::Sha256::digest(&manifest_bytes));
        let generations = public.join("generations");
        std::fs::create_dir_all(&generations).expect("create the generations directory");
        std::fs::write(generations.join("0.json"), &manifest_bytes)
            .expect("write the generation manifest");
        let pointer = publication::ReportPointer {
            schema: publication::POINTER_SCHEMA.to_owned(),
            generation: 0,
            manifest_sha256: manifest_sha256.clone(),
        };
        // The pointer is written last, exactly as the publisher's atomic
        // advance.
        std::fs::write(
            public.join("current.json"),
            serde_json::to_vec(&pointer).expect("the pointer serializes"),
        )
        .expect("write the pointer");
        manifest_sha256
    }

    /// `for_retained_run` captures the admitted root's custody BEFORE the
    /// initial snapshot and reads BOTH the journal replay and the
    /// publication verification beneath that one held handle, so a same-path
    /// replacement — a byte-identical plan over a DIFFERENT journal, with its
    /// own valid publication binding the same admitted plan digest — landing
    /// between the two reads can never project the successor's verified
    /// report beside the admitted root's lifecycle. Here the replacement
    /// lands exactly between the admission custody capture and the reads:
    /// the beneath-custody reads keep serving the ADMITTED root, while a
    /// pathname read at the same path observes the successor.
    #[cfg(unix)]
    #[test]
    fn the_retained_admission_reads_beneath_one_custody() {
        let temp = tempfile::tempdir().expect("tempdir");
        let (admitted, digest, _trial) = repair_source_dir(temp.path());
        let admitted_manifest = write_admission_publication(&admitted, "admitted");
        let custody = capture_retained_custody(&admitted).expect("capture the admission custody");

        // The replacement: the admitted root moves aside and the path now
        // names a successor carrying the SAME plan bytes (so the same
        // admitted plan digest) over a different journal (no durable close)
        // with its own verified publication.
        let moved = temp.path().join("admitted-moved");
        std::fs::rename(&admitted, &moved).expect("move the admitted root aside");
        std::fs::create_dir(&admitted).expect("create the successor root");
        std::fs::copy(moved.join("plan.json"), admitted.join("plan.json"))
            .expect("the successor carries the byte-identical plan");
        {
            use aiperf_eval::model::wire::journal::JOURNAL_SCHEMA;
            use aiperf_eval::runs::journal::EvalJournal;
            let journal = EvalJournal::create(
                &admitted.join("journal.jsonl"),
                std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
                EvalJournalEvent::Opened {
                    schema: JOURNAL_SCHEMA.into(),
                    generation: 0,
                    plan_digest: digest.clone(),
                    comparability_key: "7".repeat(64),
                    aiperf: "fixture".into(),
                },
            )
            .expect("create the successor journal");
            drop(journal);
        }
        let successor_manifest = write_admission_publication(&admitted, "successor");
        assert_ne!(
            admitted_manifest, successor_manifest,
            "the two publications carry distinct identities under one plan digest"
        );

        // Both admission reads beneath the held custody keep serving the
        // ADMITTED root: its journal is the closed one, and its own verified
        // publication projects.
        let snapshot = progress::read_report_snapshot_beneath(&custody.directory)
            .expect("the beneath-custody snapshot reads");
        assert!(
            snapshot.generations.last().is_some_and(|records| {
                records
                    .iter()
                    .any(|record| matches!(record.event, EvalJournalEvent::Closed { .. }))
            }),
            "the admitted root's journal is the durably closed one"
        );
        let publication = retained_publication_beneath(&custody.directory);
        assert!(
            matches!(
                publication,
                Some(ObservationPayload::ReportFinalized {
                    generation: 0,
                    ref sha256,
                    ..
                }) if *sha256 == admitted_manifest
            ),
            "the admitted root's own verified publication projects: {publication:?}"
        );

        // A pathname read at the same path observes the SUCCESSOR — the mix
        // the custody unification forecloses: the successor's journal carries
        // no close and its publication verifies beneath its own root.
        let successor_snapshot =
            progress::read_report_snapshot(&admitted).expect("the pathname snapshot reads");
        assert!(
            !successor_snapshot
                .generations
                .last()
                .is_some_and(|records| {
                    records
                        .iter()
                        .any(|record| matches!(record.event, EvalJournalEvent::Closed { .. }))
                }),
            "the successor's journal carries no close — the two postures observe different roots"
        );
        let successor = aiperf_core::fsio::artifact_file::open_directory_no_follow(&admitted)
            .expect("open the successor root");
        assert!(
            matches!(
                read_publication_beneath(&successor),
                ReportWatch::Published {
                    ref manifest_sha256,
                    ..
                } if *manifest_sha256 == successor_manifest
            ),
            "the successor's publication verifies beneath its own root"
        );
    }

    /// The retained capability map is platform-aware: the custody-bound
    /// final-artifact edges (the verified report publication, the
    /// permissioned evidence route) advertise `Available` on unix and an
    /// explicit typed `Unsupported` where descriptor-relative run-directory
    /// custody does not exist — never `Available` for a read the platform's
    /// serving edges refuse.
    #[test]
    fn retained_capabilities_match_the_platform_serving_posture() {
        let map = retained_capabilities();
        #[cfg(unix)]
        for capability in [Capability::FinalReport, Capability::FinalTrajectory] {
            assert!(
                matches!(map.get(capability), Some(CapabilityStatus::Available)),
                "{capability:?} is available where the custody-bound serving edges read"
            );
        }
        #[cfg(not(unix))]
        for capability in [Capability::FinalReport, Capability::FinalTrajectory] {
            assert!(
                matches!(
                    map.get(capability),
                    Some(CapabilityStatus::Unsupported {
                        reason: TypedReason {
                            code: ReasonCode::DeploymentUnsupported,
                            ..
                        }
                    })
                ),
                "{capability:?} is unsupported where descriptor-relative custody does not exist"
            );
        }
        // The replayed lifecycle is served on every platform; the live-only
        // fact classes stay honestly unavailable regardless of platform.
        assert!(matches!(
            map.get(Capability::CommittedLifecycle),
            Some(CapabilityStatus::Available)
        ));
        assert!(matches!(
            map.get(Capability::TokenDeltas),
            Some(CapabilityStatus::Unavailable { .. })
        ));
    }

    /// The follow poll must re-arm only once the previous replay backlog has
    /// fully DRAINED — re-reading
    /// mid-drain discards the unfinished backlog and restarts it from the
    /// full journal, so a journal too big for one poll interval would
    /// perpetually restart and never reach its tail. A backlog deeper than
    /// one queue-capacity chunk survives the pass untouched, drains over the
    /// following passes, and only then does the next poll re-read.
    #[test]
    fn the_follow_poll_never_discards_an_undrained_repair_backlog() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the test runtime");
        runtime.block_on(async {
            let temp = tempfile::tempdir().expect("tempdir");
            let (dir, digest, trial) = repair_source_dir(temp.path());
            let run_id = "run-follow-backlog";
            let clock = Arc::new(SystemWallClock::new());
            let projector = Projector::new(
                RunIdentity {
                    run_id: run_id.to_owned(),
                    deployment: None,
                },
                ObservationEpoch(0),
                retained_capabilities(),
                clock.clone(),
            )
            .expect("the test run identity satisfies the bounds");
            let queue = Arc::new(BoundedObservationQueue::new());
            let (frames, _receiver) = broadcast::channel(BROADCAST_CAPACITY);
            let (_shutdown_tx, shutdown_rx) = watch::channel(false);
            let state = Arc::new(ServerState {
                run_id: run_id.to_owned(),
                projector: Arc::new(Mutex::new(projector)),
                frames,
                shutdown: shutdown_rx,
                retained_unresolved: true,
                static_replay: false,
                csp: test_csp(),
                bind: WebBind::default(),
                clock,
                summary_revision: AtomicU64::new(0),
                repair: Some(Arc::new(
                    JournalRepair::bind(&dir, ObservationEpoch(0), digest)
                        .expect("the repair source binds"),
                )),
                evidence: None,
            });
            // A retained follow has no live producer: no wire transport.
            let mut drain = Drain::new(&queue, None, true);
            // The poll interval has fully elapsed: without the drain-first
            // guard this pass would re-read the journal and REPLACE the
            // unfinished backlog below.
            drain.last_repair_read -= FOLLOW_POLL_INTERVAL;

            // An unfinished replay backlog deeper than one queue-capacity
            // chunk: the seed, the open, and capacity-many trial starts.
            let concurrency = 1;
            let mut drafts = VecDeque::new();
            drafts.push_back(EnvelopeDraft {
                run_id: run_id.to_owned(),
                observation_epoch: ObservationEpoch(0),
                entity_id: EntityId::Run,
                entity_revision: EntityRevision(0),
                authority: Authority::CommittedLifecycle,
                observed_at_ns: 0,
                producer: None,
                journal: None,
                payload: ObservationPayload::MembershipSeeded {
                    repetitions: vec![trial.clone()],
                    concurrency,
                },
            });
            let mut seq = 0_u64;
            let mut committed = |entity_id: EntityId, payload: ObservationPayload| {
                let draft = EnvelopeDraft {
                    run_id: run_id.to_owned(),
                    observation_epoch: ObservationEpoch(0),
                    entity_id,
                    entity_revision: EntityRevision(seq),
                    authority: Authority::CommittedLifecycle,
                    observed_at_ns: 0,
                    producer: None,
                    journal: Some(aiperf_eval::model::observe::identity::JournalPosition {
                        generation: 0,
                        seq,
                    }),
                    payload,
                };
                seq += 1;
                draft
            };
            drafts.push_back(committed(
                EntityId::Run,
                ObservationPayload::GenerationOpened {
                    generation: 0,
                    plan_digest: "a".repeat(64),
                    comparability_key: "key".to_owned(),
                    aiperf: "aiperf test".to_owned(),
                },
            ));
            for index in 0..bounds::PROJECTION_QUEUE_CAPACITY as u32 {
                drafts.push_back(committed(
                    EntityId::Trial {
                        trial: aiperf_eval::model::wire::trial::identity::TrialKey {
                            repetition: trial.clone(),
                            trial_index: index,
                        },
                    },
                    ObservationPayload::TrialStarted { verify_only: false },
                ));
            }
            let total = drafts.len();
            drain.repair_backlog = drafts;

            // One pass drains exactly one chunk and leaves the tail queued —
            // the poll must not have re-read over it (a re-read would replace
            // the backlog with the journal's three replayed drafts).
            drain.pass(&state, &queue, false).await;
            assert_eq!(
                drain.repair_backlog.len(),
                total - bounds::PROJECTION_QUEUE_CAPACITY,
                "the pass drained one chunk and never discarded the backlog"
            );
            assert!(
                matches!(
                    drain.repair_backlog.front().map(|draft| &draft.payload),
                    Some(ObservationPayload::TrialStarted { .. })
                ),
                "the survivor is the synthetic tail, not a journal re-read"
            );

            // Once the backlog has fully drained, the next due poll re-arms
            // and re-reads the journal — whose durable close ends the follow
            // (the replayed close is the read's `latest_generation_closed`).
            while !drain.repair_backlog.is_empty() {
                drain.pass(&state, &queue, false).await;
            }
            drain.last_repair_read -= FOLLOW_POLL_INTERVAL;
            drain.pass(&state, &queue, false).await;
            assert!(
                !drain.follow,
                "the drained backlog lets the follow poll re-read the journal and stop at its close"
            );
        });
    }

    /// The finalization handoff's failure honesty (failed final fetches
    /// retain a 'Final evidence unavailable' state; rows do not vanish): a live run whose durable close was
    /// observed but whose own report write never landed must not present
    /// `Pending` forever — the serving edge's final (shutdown) pass is the
    /// point where the run's process has definitively either published or
    /// failed, so the axis flips to `Unavailable`. A followed retained
    /// viewer's shutdown instead says nothing about the run's process (it
    /// may still be publishing), so the identical pass keeps `Pending`.
    #[cfg(unix)]
    #[test]
    fn a_live_shutdown_without_a_publication_marks_the_report_unavailable() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the test runtime");
        runtime.block_on(async {
            let drain_state = |dir: &Path, digest: &str, follow: bool| {
                let run_id = "run-shutdown-report";
                let clock = Arc::new(SystemWallClock::new());
                let projector = Arc::new(Mutex::new(
                    Projector::new(
                        RunIdentity {
                            run_id: run_id.to_owned(),
                            deployment: None,
                        },
                        ObservationEpoch(0),
                        retained_capabilities(),
                        clock.clone(),
                    )
                    .expect("the test run identity satisfies the bounds"),
                ));
                let queue = Arc::new(BoundedObservationQueue::new());
                let (frames, _receiver) = broadcast::channel(BROADCAST_CAPACITY);
                let (_shutdown_tx, shutdown_rx) = watch::channel(false);
                let state = Arc::new(ServerState {
                    run_id: run_id.to_owned(),
                    projector: projector.clone(),
                    frames,
                    shutdown: shutdown_rx,
                    retained_unresolved: follow,
                    static_replay: false,
                    csp: test_csp(),
                    bind: WebBind::default(),
                    clock,
                    summary_revision: AtomicU64::new(0),
                    repair: Some(Arc::new(
                        JournalRepair::bind(dir, ObservationEpoch(0), digest.to_owned())
                            .expect("the repair source binds"),
                    )),
                    evidence: None,
                });
                // These report-watch probes have no live producer: no wire
                // transport.
                let drain = Drain::new(&queue, None, follow);
                (state, queue, projector, drain)
            };

            // The live run: the close was observed (the watch is armed), the
            // journal on disk is durably closed, and no publication exists.
            let temp = tempfile::tempdir().expect("tempdir");
            let (dir, digest, _trial) = repair_source_dir(temp.path());
            let (state, queue, projector, mut drain) = drain_state(&dir, &digest, false);
            drain.report_watch_armed = true;

            // An ordinary pass: no publication yet — the axis stays Pending
            // (the run's own report write may still be in flight).
            drain.pass(&state, &queue, false).await;
            assert!(
                matches!(projector.lock().await.final_report(), ReportStatus::Pending),
                "an unpublished report mid-finish stays pending"
            );

            // The forced shutdown pass: the command is exiting, so the run's
            // report write has definitively not landed — the axis presents
            // Unavailable rather than pending forever.
            drain.pass(&state, &queue, true).await;
            assert!(
                matches!(
                    projector.lock().await.final_report(),
                    ReportStatus::Unavailable { .. }
                ),
                "a live run ending without its publication presents unavailable"
            );

            // The followed retained viewer: the identical shutdown pass says
            // nothing about the run's process (it may publish later), so the
            // axis keeps Pending.
            let (state, queue, projector, mut drain) = drain_state(&dir, &digest, true);
            drain.report_watch_armed = true;
            drain.pass(&state, &queue, true).await;
            assert!(
                matches!(projector.lock().await.final_report(), ReportStatus::Pending),
                "a viewer closing never marks the run's report unavailable"
            );
        });
    }

    /// The terminal capability map advertises only what the single-trial
    /// route's validated closure provides: the closure-backed lifecycle is
    /// available; the live-only fact classes are unsupported BY THE AGENT
    /// KIND (the plan's closed labels prove the route never produces them);
    /// the report axis carries the admission read's posture.
    #[test]
    fn terminal_capabilities_advertise_only_the_closure_backed_axes() {
        let map = terminal_capabilities(CapabilityStatus::Unavailable {
            reason: TypedReason::new(ReasonCode::NotConfigured, Some(TERMINAL_REPORT_UNPUBLISHED)),
        });
        // The route's durable lifecycle is the closure's — advertised as
        // `closure_lifecycle`; journal-backed lifecycle is honestly
        // unsupported on a route with no journal.
        assert!(matches!(
            map.get(Capability::ClosureLifecycle),
            Some(CapabilityStatus::Available)
        ));
        assert!(matches!(
            map.get(Capability::CommittedLifecycle),
            Some(CapabilityStatus::Unsupported {
                reason: TypedReason {
                    code: ReasonCode::DeploymentUnsupported,
                    ..
                }
            })
        ));
        for capability in [
            Capability::SettledModelCalls,
            Capability::LiveModelToolSpans,
            Capability::TokenDeltas,
        ] {
            assert!(
                matches!(
                    map.get(capability),
                    Some(CapabilityStatus::Unsupported {
                        reason: TypedReason {
                            code: ReasonCode::AgentKindUnsupported,
                            ..
                        }
                    })
                ),
                "{capability:?} is unsupported by the external agent kind"
            );
        }
        #[cfg(unix)]
        assert!(
            matches!(
                map.get(Capability::FinalTrajectory),
                Some(CapabilityStatus::Unsupported {
                    reason: TypedReason {
                        code: ReasonCode::AgentKindUnsupported,
                        ..
                    }
                })
            ),
            "an external terminal trial records no native trajectory"
        );
        #[cfg(not(unix))]
        assert!(matches!(
            map.get(Capability::FinalTrajectory),
            Some(CapabilityStatus::Unsupported {
                reason: TypedReason {
                    code: ReasonCode::DeploymentUnsupported,
                    ..
                }
            })
        ));
        assert!(matches!(
            map.get(Capability::FinalReport),
            Some(CapabilityStatus::Unavailable {
                reason: TypedReason {
                    code: ReasonCode::NotConfigured,
                    ..
                }
            })
        ));
    }

    /// The terminal closure's classification mirrors the report reader's
    /// derive-path semantics for the same record, across the whole
    /// `VerifyRecord` taxonomy (with and without the external terminal record
    /// that proves the environment opened).
    #[test]
    fn terminal_closure_classification_mirrors_the_report_reader() {
        use aiperf_core::model::agent::stop::InfrastructureCause;
        use aiperf_eval::model::report::classification::{
            ExclusionReason, TrialClassification, UnscoredReason,
        };
        use aiperf_eval::model::report::vocabulary::Authority as ScoreAuthority;
        use aiperf_eval::model::wire::external_agent::ExternalTerminalRecord;
        use aiperf_eval::model::wire::task::runtime::{CommandState, OwnedTaskIdentity};
        use aiperf_eval::model::wire::trial::record::NoRewardCause;
        use aiperf_eval::model::wire::trial::record::PatchApply;
        use aiperf_eval::model::wire::trial::record::StageFailure;
        use aiperf_eval::model::wire::trial::stage::TrialStage;
        use std::collections::BTreeMap;

        fn record(verification: VerifyRecord, terminal: bool) -> TerminalTrialRecord {
            // The recorded disposition must equal the record's own derivation
            // (`from_original`: a failed verification is the infrastructure
            // disposition), or the record's own validation refuses it.
            let disposition = match &verification {
                VerifyRecord::Failed(_) => "infrastructure_failed",
                _ => "completed",
            };
            let value = serde_json::json!({
                "task_id": "storage",
                "repetition_index": 0,
                "trial_index": 0,
                "stop": null,
                "counters": null,
                "ledger": null,
                "trajectory": null,
                "sandbox": {
                    "verify": "authored",
                    "verifier_egress": "authored",
                    "verifier_network": "public",
                    "egress_assertion": "enforced",
                    "agent_network": "public"
                },
                "image_id": null,
                "verification": serde_json::to_value(&verification).expect("verification serializes"),
                "reward": verification.reward(),
                "teardown_errors": [],
                "leaked_environments": 0,
                "agent_kind": "external",
                "capture": "missing",
                "model_metrics": "absent",
                "artifacts": [],
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": disposition
                }
            });
            let mut record: TerminalTrialRecord =
                serde_json::from_value(value).expect("the fixture record parses");
            if terminal {
                record.external_terminal = Some(
                    ExternalTerminalRecord::new(
                        aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
                            b"fixture-session",
                        ),
                        aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
                            b"fixture-receipt",
                        ),
                        OwnedTaskIdentity {
                            task_id: "task-dispatch".into(),
                            backend: "fixture".into(),
                            site: "local-fixture".into(),
                            resource: "task".into(),
                            generation: "generation-1".into(),
                            container_generation: None,
                            container: "task".into(),
                            image: "fixture@sha256:identity".into(),
                        },
                        "fixture-command".to_owned(),
                        CommandState::Exited { exit_code: 0 },
                    )
                    .expect("a valid external terminal record"),
                );
            }
            record.validate().expect("the fixture record validates");
            record
        }

        for has_terminal in [false, true] {
            let mut interrupted = record(VerifyRecord::NotRun {}, has_terminal);
            interrupted.completion = Some(
                aiperf_eval::execution::contracts::terminal_result::TerminalCompletionRecord::new(
                    TerminalCommandDisposition::Interrupted,
                ),
            );
            interrupted.validate().unwrap();
            let bytes = serde_json::to_vec(&interrupted).unwrap();
            let key = TrialKey {
                repetition: aiperf_eval::model::wire::trial::identity::RepetitionKey {
                    endpoint_profile_id: "p".into(),
                    task_id: "storage".into(),
                    repetition_index: 0,
                },
                trial_index: 0,
            };
            let closure = terminal_closure_from_bytes(&bytes, &key).unwrap();
            assert_eq!(
                closure.classification,
                TrialClassification::Excluded {
                    reason: ExclusionReason::Cancelled,
                }
            );
            assert_eq!(
                closure.disposition,
                Some(TerminalCommandDisposition::Interrupted)
            );
            // Feed the SAME closure bytes through the report reader, rather
            // than comparing the dashboard against a second handwritten result.
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("plan.json"), serde_json::to_vec(&serde_json::json!({
                "schema": "aiperf.eval/1", "dataset": {"kind": "harbor", "task": "storage"},
                "endpoint_profiles": {"p": {"type": "chat", "urls": ["http://localhost/v1"], "model": "m", "streaming": true}},
                "agent": {}, "run": {"repetitions": 1}, "report_hash_key": "00".repeat(32)
            })).unwrap()).unwrap();
            let trial = dir.path().join(key.directory().as_str());
            std::fs::create_dir_all(&trial).unwrap();
            std::fs::write(trial.join("trial.json"), bytes).unwrap();
            let report = aiperf_eval::runs::reporting::reader::read_run_dir(dir.path()).unwrap();
            assert_eq!(
                report.profiles["p"].tasks[0].repetitions[0].classification,
                closure.classification
            );
            assert_eq!(report.journal_complete, Some(false));
            aiperf_eval::runs::reporting::write_report(dir.path()).unwrap();
            let published: serde_json::Value =
                serde_json::from_slice(&std::fs::read(dir.path().join("report.json")).unwrap())
                    .unwrap();
            assert_eq!(published["profiles"]["p"]["complete"], false);
            assert_eq!(published["profiles"]["p"]["excluded"], 1);
            assert_eq!(published["profiles"]["p"]["unscored"], 0);
        }

        let verified = |reward: f64| VerifyRecord::Verified {
            metrics: BTreeMap::from([("reward".to_owned(), reward)]),
            exit_status: 0,
            apply: PatchApply::Artifacts,
            reward_digest: "original".to_owned(),
            is_reward_json: true,
        };
        // A verified reward scores; a reward-less verified document is
        // untrustworthy verifier evidence, never a 0.
        assert_eq!(
            classify_terminal_closure(&record(verified(1.0), true)),
            TrialClassification::Scored {
                passed: true,
                authority: ScoreAuthority::AiperfVerified
            }
        );
        assert_eq!(
            classify_terminal_closure(&record(verified(0.25), false)),
            TrialClassification::Scored {
                passed: false,
                authority: ScoreAuthority::AiperfVerified
            }
        );
        let mut no_scalar = BTreeMap::new();
        no_scalar.insert("other".to_owned(), 1.0);
        assert_eq!(
            classify_terminal_closure(&record(
                VerifyRecord::Verified {
                    metrics: no_scalar,
                    exit_status: 0,
                    apply: PatchApply::Artifacts,
                    reward_digest: "original".to_owned(),
                    is_reward_json: true,
                },
                true
            )),
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidVerifier
            }
        );
        assert_eq!(
            classify_terminal_closure(&record(VerifyRecord::PatchApplyFailed {}, true)),
            TrialClassification::Scored {
                passed: false,
                authority: ScoreAuthority::AiperfVerified
            }
        );
        assert_eq!(
            classify_terminal_closure(&record(
                VerifyRecord::NoReward {
                    cause: NoRewardCause::RewardAbsent,
                    exit_status: Some(0),
                },
                true
            )),
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidVerifier
            }
        );
        assert_eq!(
            classify_terminal_closure(&record(VerifyRecord::NotRun {}, true)),
            TrialClassification::Unscored {
                reason: UnscoredReason::NoVerifierInput
            }
        );
        // An interrupted closure records the same `not_run` verification as a
        // finished-but-unverifiable trial; only the disposition distinguishes
        // them, and it is the operator cancellation the report reader also
        // excludes (never valid-but-unscored evidence).
        let mut interrupted = record(VerifyRecord::NotRun {}, true);
        interrupted.completion = Some(
            aiperf_eval::execution::contracts::terminal_result::TerminalCompletionRecord::new(
                TerminalCommandDisposition::Interrupted,
            ),
        );
        interrupted
            .validate()
            .expect("an interrupted not_run closure validates");
        assert_eq!(
            classify_terminal_closure(&interrupted),
            TrialClassification::Excluded {
                reason: ExclusionReason::Cancelled
            }
        );
        // A proven-clean admission cause excludes, at the provision OR verify
        // stage.
        assert_eq!(
            classify_terminal_closure(&record(
                VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Verify,
                    reason: "admission".to_owned(),
                    admission: Some(
                        aiperf_eval::model::report::classification::AdmissionFailure::Exhausted
                    ),
                }),
                true
            )),
            TrialClassification::Excluded {
                reason: ExclusionReason::AdmissionExhausted
            }
        );
        // A provision/agent-stage failure without the external terminal
        // record is the environment-open infrastructure fault; WITH it (the
        // environment provably opened) it is the later container loss.
        assert_eq!(
            classify_terminal_closure(&record(
                VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Provision,
                    reason: "open".to_owned(),
                    admission: None,
                }),
                false
            )),
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::EnvironmentOpen,
                trials: 1
            }
        );
        assert_eq!(
            classify_terminal_closure(&record(
                VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Provision,
                    reason: "lost".to_owned(),
                    admission: None,
                }),
                true
            )),
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::ContainerLost,
                trials: 1
            }
        );
        // A freeze-stage failure is the freeze/evidence fault it is.
        assert_eq!(
            classify_terminal_closure(&record(
                VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Freeze,
                    reason: "freeze".to_owned(),
                    admission: None,
                }),
                true
            )),
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::FreezeFailed,
                trials: 1
            }
        );
    }

    /// A present closure whose coordinates contradict the admitted plan's
    /// trial key — or whose record fails the canonical shape — refuses
    /// closed rather than projecting a foreign terminal.
    #[test]
    fn terminal_closure_coordinates_must_match_the_admitted_plan() {
        let trial = TrialKey {
            repetition: aiperf_eval::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "p".to_owned(),
                task_id: "storage".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let wire = |task_id: &str, repetition: u32, trial_index: u32| {
            serde_json::json!({
                "task_id": task_id,
                "repetition_index": repetition,
                "trial_index": trial_index,
                "stop": null,
                "counters": null,
                "ledger": null,
                "trajectory": null,
                "sandbox": {
                    "verify": "authored",
                    "verifier_egress": "authored",
                    "verifier_network": "public",
                    "egress_assertion": "enforced",
                    "agent_network": "public"
                },
                "image_id": null,
                "verification": { "kind": "not_run" },
                "reward": null,
                "teardown_errors": [],
                "leaked_environments": 0,
                "agent_kind": "external",
                "capture": "missing",
                "model_metrics": "absent",
                "artifacts": [],
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "completed"
                }
            })
        };
        let valid = serde_json::to_vec(&wire("storage", 0, 0)).expect("the fixture serializes");
        assert!(
            terminal_closure_from_bytes(&valid, &trial)
                .expect("the matching closure validates")
                .disposition
                == Some(TerminalCommandDisposition::Completed)
        );
        for foreign in [
            wire("foreign", 0, 0),
            wire("storage", 1, 0),
            wire("storage", 0, 1),
        ] {
            let bytes = serde_json::to_vec(&foreign).expect("the foreign fixture serializes");
            assert!(
                terminal_closure_from_bytes(&bytes, &trial).is_err(),
                "a foreign closure refuses closed"
            );
        }
        assert!(terminal_closure_from_bytes(b"{\"task_id\":", &trial).is_err());
    }

    /// The evidence surface ADOPTS the admission's held descriptor out of the
    /// shared custody cell — it never reopens the admitted path. A same-path
    /// replacement (byte-identical plan, foreign artifact bytes) landing
    /// between admission and a later mint leaves the adopted scope refusing
    /// closed (the path no longer names the admitted identity), while the
    /// successor at that same path is itself a perfectly openable directory —
    /// the refusal comes from the adopted custody, not from any defect of the
    /// successor.
    #[cfg(unix)]
    #[test]
    fn the_evidence_surface_adopts_the_admission_custody_never_the_path() {
        let key = TrialKey {
            repetition: aiperf_eval::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "p".to_owned(),
                task_id: "task-1".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let temp = tempfile::tempdir().expect("tempdir");
        let admitted = temp.path().join("run");
        let write_run = |dir: &Path, patch: &[u8]| {
            let trial_dir = dir.join(key.directory().as_str());
            std::fs::create_dir_all(&trial_dir).expect("create the trial directory");
            std::fs::write(dir.join("plan.json"), b"{\"schema\":\"fixture\"}\n").expect("plan");
            std::fs::write(trial_dir.join("patch.diff"), patch).expect("patch");
        };
        write_run(&admitted, b"diff --git admitted\n");

        // The admission captures custody; the surface adopts it through the
        // shared cell and mints against the ADMITTED directory.
        let custody = capture_retained_custody(&admitted).expect("capture the admission custody");
        let cell = Arc::new(StdMutex::new(Some(custody)));
        let surface = EvidenceSurface::adopted(cell.clone(), admitted.clone());
        let refs = mint_trial_evidence(&surface, &key, &[EvidenceTarget::Patch])
            .expect("the admitted directory's patch mints");
        let admitted_ref = refs.patch.clone().expect("the patch reference");

        // The same-path replacement: a byte-identical plan over a FOREIGN
        // trial tree.
        let moved = temp.path().join("run-moved");
        std::fs::rename(&admitted, &moved).expect("move the admitted root aside");
        std::fs::create_dir(&admitted).expect("create the successor root");
        write_run(&admitted, b"diff --git SUCCESSOR\n");

        // A FRESH adoption from the same cell still binds the admitted
        // custody: its mint revalidates and refuses — the path now names the
        // successor — instead of minting the successor's bytes under the
        // admitted run.
        let adopted_late = EvidenceSurface::adopted(cell, admitted.clone());
        assert!(
            mint_trial_evidence(&adopted_late, &key, &[EvidenceTarget::Patch]).is_none(),
            "a mint after the replacement refuses the successor, never binds it"
        );
        // The already-materialized scope refuses identically (its cached
        // custody revalidates at every operation).
        assert!(
            mint_trial_evidence(&surface, &key, &[EvidenceTarget::Patch]).is_none(),
            "the materialized scope refuses after the replacement"
        );
        // …while the successor at the same path is a valid directory a
        // PATHNAME open would happily bind.
        let successor = EvidenceScope::open(&admitted, Disclosure::Full)
            .expect("the successor directory itself is valid; only the adopted surface refuses it");
        let successor_ref = successor
            .mint(&key, &EvidenceTarget::Patch)
            .expect("the successor's own mint succeeds")
            .encode()
            .expect("encode");
        assert_ne!(
            admitted_ref, successor_ref,
            "the two roots' references bind different content digests"
        );
    }

    /// A producer envelope emitted between a terminal's apply and its
    /// evidence publication's stamp — the mid-mint window — carries a LOWER
    /// transport sequence, so it must be projected BEFORE the publication;
    /// otherwise the publication's apply would advance the retained window's
    /// stream boundary past it and every connected client's transport dedupe
    /// would permanently suppress it. The minted publication defers to the
    /// next pass's stamped block (stamped BEFORE that pass's queue drain), so
    /// the merge applies the producer's envelope first. The probe emits the
    /// producer fact between the two passes — order-identical to an arrival
    /// anywhere in the mint window (both precede the publication's stamp).
    #[cfg(unix)]
    #[test]
    fn a_mid_mint_emission_applies_before_the_deferred_publication() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the test runtime");
        runtime.block_on(async {
            let temp = tempfile::tempdir().expect("tempdir");
            let (dir, digest, trial) = repair_source_dir(temp.path());
            // The trial's mintable evidence on disk.
            let trial_dir = dir.join("trials/p/task-1/rep-0/trial-0");
            std::fs::create_dir_all(&trial_dir).expect("create the trial directory");
            std::fs::write(trial_dir.join("patch.diff"), "diff --git a/x b/x\n")
                .expect("write the patch");
            let trial_key = TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            };
            let run_id = "run-mint-order";
            let clock = Arc::new(SystemWallClock::new());
            let projector = Projector::new(
                RunIdentity {
                    run_id: run_id.to_owned(),
                    deployment: None,
                },
                ObservationEpoch(0),
                retained_capabilities(),
                clock.clone(),
            )
            .expect("the test run identity satisfies the bounds");
            let queue = Arc::new(BoundedObservationQueue::new());
            let (frames, _receiver) = broadcast::channel(BROADCAST_CAPACITY);
            let (_shutdown_tx, shutdown_rx) = watch::channel(false);
            let repair = Arc::new(
                JournalRepair::bind(&dir, ObservationEpoch(0), digest).expect("the repair binds"),
            );
            #[cfg(unix)]
            let evidence = Some(Arc::new(EvidenceSurface::adopted(
                repair.custody_cell(),
                dir.clone(),
            )));
            let state = Arc::new(ServerState {
                run_id: run_id.to_owned(),
                projector: Arc::new(Mutex::new(projector)),
                frames,
                shutdown: shutdown_rx,
                retained_unresolved: false,
                static_replay: false,
                csp: test_csp(),
                bind: WebBind::default(),
                clock,
                summary_revision: AtomicU64::new(0),
                repair: Some(repair),
                evidence,
            });
            let mut drain = Drain::new(&queue, None, false);
            let committed =
                |seq: u64, entity_id: EntityId, payload: ObservationPayload| EnvelopeDraft {
                    run_id: run_id.to_owned(),
                    observation_epoch: ObservationEpoch(0),
                    entity_id,
                    entity_revision: EntityRevision(seq),
                    authority: Authority::CommittedLifecycle,
                    observed_at_ns: 0,
                    producer: None,
                    journal: Some(aiperf_eval::model::observe::identity::JournalPosition {
                        generation: 0,
                        seq,
                    }),
                    payload,
                };
            queue.emit(EnvelopeDraft {
                run_id: run_id.to_owned(),
                observation_epoch: ObservationEpoch(0),
                entity_id: EntityId::Run,
                entity_revision: EntityRevision(0),
                authority: Authority::CommittedLifecycle,
                observed_at_ns: 0,
                producer: None,
                journal: None,
                payload: ObservationPayload::MembershipSeeded {
                    repetitions: vec![trial.clone()],
                    concurrency: 1,
                },
            });
            queue.emit(committed(
                1,
                EntityId::Trial {
                    trial: trial_key.clone(),
                },
                ObservationPayload::TrialStarted { verify_only: false },
            ));
            queue.emit(committed(
                2,
                EntityId::Trial {
                    trial: trial_key.clone(),
                },
                ObservationPayload::TrialFinished {
                    classification: TrialClassification::Scored {
                        passed: true,
                        authority: aiperf_eval::model::report::vocabulary::Authority::AiperfVerified,
                    },
                    reward: Some(1.0),
                    record: RunRelativePath::new("records/p/verify-0/verification.json")
                        .expect("a valid run-relative record path"),
                    trajectory_sha256: None,
                    stop: None,
                    frozen_patch: true,
                    session_retire_errors: 0,
                },
            ));
            // Pass 1: the terminal applies; its mint runs unlocked; the
            // minted publication DEFERS to the backlog — it is not yet in
            // the projection's window.
            drain.pass(&state, &queue, false).await;
            assert!(
                !drain.pending_publications.is_empty(),
                "the minted publication deferred to the pending-publication queue"
            );
            {
                let projector = state.projector.lock().await;
                let snapshot = projector.snapshot();
                assert_eq!(snapshot.aggregates.finished_repetitions, 1);
                assert_eq!(snapshot.aggregates.retry_trials, 0, "no retry yet");
            }
            // The mid-mint-window producer emission (order-identical to an
            // arrival during the unlocked mint): queued before the
            // publication's stamp, so a lower transport sequence.
            queue.emit(committed(
                3,
                EntityId::Trial {
                    trial: trial_key.clone(),
                },
                ObservationPayload::TrialRetry {
                    cause:
                        aiperf_eval::model::observe::payload::RetryCauseObservation::Infrastructure {
                            cause:
                                aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                        },
                    verify_only: false,
                },
            ));
            // Pass 2: the publication stamps BEFORE the drain; the merge
            // applies the producer's retry ahead of it.
            drain.pass(&state, &queue, false).await;
            assert!(
                drain.pending_publications.is_empty(),
                "the deferred publication applied on the second pass"
            );
            let projector = state.projector.lock().await;
            let origin = CursorToken {
                run_id: run_id.to_owned(),
                observation_epoch: ObservationEpoch(0),
                revision: 0,
                query_fingerprint: None,
                position: None,
            }
            .encode();
            let batch = projector
                .deltas_since(&origin, None)
                .expect("the origin delta serves the retained window");
            let order: Vec<(u64, &'static str)> = batch
                .envelopes
                .iter()
                // The coalescable run summary rides the queue like any
                // producer emission and bears nothing on the invariant —
                // filter it out of the ordering proof.
                .filter(|envelope| {
                    !matches!(
                        envelope.payload,
                        ObservationPayload::RunSummaryObserved { .. }
                    )
                })
                .map(|envelope| {
                    let kind = match &envelope.payload {
                        ObservationPayload::MembershipSeeded { .. } => "seed",
                        ObservationPayload::TrialStarted { .. } => "started",
                        ObservationPayload::TrialFinished { .. } => "terminal",
                        ObservationPayload::TrialRetry { .. } => "retry",
                        ObservationPayload::TrialEvidencePublished { .. } => "publication",
                        other => panic!("unexpected envelope in the window: {other:?}"),
                    };
                    (envelope.stream_sequence.0, kind)
                })
                .collect();
            let retry_at = order
                .iter()
                .position(|(_, kind)| *kind == "retry")
                .expect("the retry applied — never suppressed");
            let publication_at = order
                .iter()
                .position(|(_, kind)| *kind == "publication")
                .expect("the publication applied");
            assert!(
                retry_at < publication_at && order[retry_at].0 < order[publication_at].0,
                "the lower-sequence producer fact applied before the publication: {order:?}"
            );
            assert!(
                order.windows(2).all(|pair| pair[0].0 < pair[1].0),
                "the window's application order is its sequence order: {order:?}"
            );
            assert_eq!(
                projector.snapshot().aggregates.retry_trials,
                1,
                "the producer's committed fact projected (never suppressed)"
            );
        });
    }

    /// A committed-loss repair pass REPLACES the journal-replay backlog
    /// wholesale — a deferred evidence
    /// publication has no journal representation and must never ride a queue
    /// a repair supersedes. The probe: a terminal applies and mints
    /// (publication deferred), a committed emission drops under a held queue
    /// lock (arming the repair read) before the publication's stamp, and the
    /// next pass's repair replay must still stamp and apply the deferred
    /// publication — the publication reaches the retained window.
    #[cfg(unix)]
    #[test]
    fn a_repair_re_read_never_drops_a_deferred_publication() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the test runtime");
        runtime.block_on(async {
            let temp = tempfile::tempdir().expect("tempdir");
            let (dir, digest, trial) = repair_source_dir(temp.path());
            let trial_dir = dir.join("trials/p/task-1/rep-0/trial-0");
            std::fs::create_dir_all(&trial_dir).expect("create the trial directory");
            std::fs::write(trial_dir.join("patch.diff"), "diff --git a/x b/x\n")
                .expect("write the patch");
            let trial_key = TrialKey {
                repetition: trial.clone(),
                trial_index: 0,
            };
            let run_id = "run-mint-repair";
            let clock = Arc::new(SystemWallClock::new());
            let projector = Projector::new(
                RunIdentity {
                    run_id: run_id.to_owned(),
                    deployment: None,
                },
                ObservationEpoch(0),
                retained_capabilities(),
                clock.clone(),
            )
            .expect("the test run identity satisfies the bounds");
            let queue = Arc::new(BoundedObservationQueue::new());
            let (frames, _receiver) = broadcast::channel(BROADCAST_CAPACITY);
            let (_shutdown_tx, shutdown_rx) = watch::channel(false);
            let repair = Arc::new(
                JournalRepair::bind(&dir, ObservationEpoch(0), digest.clone())
                    .expect("the repair binds"),
            );
            let evidence = Some(Arc::new(EvidenceSurface::adopted(
                repair.custody_cell(),
                dir.clone(),
            )));
            let state = Arc::new(ServerState {
                run_id: run_id.to_owned(),
                projector: Arc::new(Mutex::new(projector)),
                frames,
                shutdown: shutdown_rx,
                retained_unresolved: false,
                static_replay: false,
                csp: test_csp(),
                bind: WebBind::default(),
                clock,
                summary_revision: AtomicU64::new(0),
                repair: Some(repair),
                evidence,
            });
            let mut drain = Drain::new(&queue, None, false);
            let committed =
                |seq: u64, entity_id: EntityId, payload: ObservationPayload| EnvelopeDraft {
                    run_id: run_id.to_owned(),
                    observation_epoch: ObservationEpoch(0),
                    entity_id,
                    entity_revision: EntityRevision(seq),
                    authority: Authority::CommittedLifecycle,
                    observed_at_ns: 0,
                    producer: None,
                    journal: Some(aiperf_eval::model::observe::identity::JournalPosition {
                        generation: 0,
                        seq,
                    }),
                    payload,
                };
            queue.emit(EnvelopeDraft {
                run_id: run_id.to_owned(),
                observation_epoch: ObservationEpoch(0),
                entity_id: EntityId::Run,
                entity_revision: EntityRevision(0),
                authority: Authority::CommittedLifecycle,
                observed_at_ns: 0,
                producer: None,
                journal: None,
                payload: ObservationPayload::MembershipSeeded {
                    repetitions: vec![trial.clone()],
                    concurrency: 1,
                },
            });
            queue.emit(committed(
                0,
                EntityId::Run,
                ObservationPayload::GenerationOpened {
                    generation: 0,
                    plan_digest: digest.clone(),
                    comparability_key: "key".to_owned(),
                    aiperf: "aiperf test".to_owned(),
                },
            ));
            queue.emit(committed(
                1,
                EntityId::Trial {
                    trial: trial_key.clone(),
                },
                ObservationPayload::TrialStarted { verify_only: false },
            ));
            queue.emit(committed(
                2,
                EntityId::Trial {
                    trial: trial_key.clone(),
                },
                ObservationPayload::TrialFinished {
                    classification: TrialClassification::Scored {
                        passed: true,
                        authority: aiperf_eval::model::report::vocabulary::Authority::AiperfVerified,
                    },
                    reward: Some(1.0),
                    record: RunRelativePath::new("records/p/verify-0/verification.json")
                        .expect("a valid run-relative record path"),
                    trajectory_sha256: None,
                    stop: None,
                    frozen_patch: true,
                    session_retire_errors: 0,
                },
            ));
            // Pass 1: the terminal applies; its mint succeeds and the
            // publication defers to the pending-publication queue.
            drain.pass(&state, &queue, false).await;
            assert!(
                !drain.pending_publications.is_empty(),
                "the minted publication deferred to its own queue"
            );
            // A committed emission DROPS under a held queue lock — before the
            // publication's stamp — arming the repair read that replaces the
            // journal-replay backlog wholesale.
            {
                let held = queue.hold_queue_lock_for_probe();
                queue.emit(committed(
                    3,
                    EntityId::Trial {
                        trial: trial_key.clone(),
                    },
                    ObservationPayload::TrialRetry {
                        cause:
                            aiperf_eval::model::observe::payload::RetryCauseObservation::Infrastructure {
                                cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                            },
                        verify_only: false,
                    },
                ));
                drop(held);
            }
            assert_eq!(queue.committed_dropped_count(), 1);
            // Pass 2: the repair read replays the journal (the replayed open/
            // start/terminal dedupe; the durable close applies) and REPLACES
            // the replay backlog — the deferred publication rides its own
            // queue and still stamps and applies.
            drain.pass(&state, &queue, false).await;
            assert!(
                drain.pending_publications.is_empty(),
                "the deferred publication applied on the repair pass"
            );
            let projector = state.projector.lock().await;
            let origin = CursorToken {
                run_id: run_id.to_owned(),
                observation_epoch: ObservationEpoch(0),
                revision: 0,
                query_fingerprint: None,
                position: None,
            }
            .encode();
            let batch = projector
                .deltas_since(&origin, None)
                .expect("the origin delta serves the retained window");
            assert!(
                batch.envelopes.iter().any(|envelope| matches!(
                    envelope.payload,
                    ObservationPayload::TrialEvidencePublished { .. }
                )),
                "the publication reached the retained window past the repair re-read"
            );
            assert!(
                matches!(
                    projector.snapshot().execution,
                    aiperf_eval::model::observe::snapshot::ExecutionStatus::Finished
                ),
                "the repair replay delivered the journaled close"
            );
        });
    }
}
