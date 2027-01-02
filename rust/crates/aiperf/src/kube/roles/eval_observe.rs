// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Detached eval-observation routes for the native results-server role.
//!
//! One run's observation surface is hosted here per admitted writer: the
//! detached controller pushes newline-framed `aiperf.eval.observe/1`
//! envelopes to `POST /api/v1/eval-observe/runs/{run_id}/observations` under
//! the exact writer admission of the generation upload plane
//! ([`eval_results::authorize_request`]: pod-bound token, TokenReview using
//! only the token's candidate audiences before the canonical slot-audience
//! check, `x-aiperf-eval-writer-epoch` bound to canonical status), and each
//! admitted batch feeds a hosted per-run [`Projector`].
//! The push `run_id` is the `kube-{namespace}~{name}~{uid}` carrier: one
//! path segment that reversibly names the exact eval identity triple (`~`
//! appears in neither DNS-1123 names nor UIDs).
//!
//! Browsers read the SAME surface the local loopback viewer serves
//! (`crate::eval::web`), under the one shared frontend whose API root is
//! `/api/v1/eval-observe/runs/{run_id}`: `GET .../snapshot`,
//! `GET .../repetitions?cursor=…`, and the `.../ws` subscription, plus the
//! `/eval/<run_id>` page/assets. Every browser request — initial navigation,
//! reads and the WebSocket handshake — is authorized per request through
//! [`eval_results::authorize_observation`] (session cookie MAC + expiry,
//! then a fresh run/namespace-scoped SubjectAccessReview), with
//! client-supplied proxy-identity headers stripped first; an established
//! subscription re-verifies the cookie with the current key and live SAR on a
//! recheck cadence and closes on rotation, expiry, denial or cluster failure.
//! The cluster edge cannot know its origin statically (a Service name, an ingress host, a port-forward), so
//! the CSP `connect-src` set and the WebSocket `Origin` admission derive
//! from the request's own validated `Host`; anything else fails closed.
//!
//! Honesty contract: this plane never adjudicates seal, release or delivery
//! from the push stream — no pushed payload can flip a terminal axis. The
//! snapshot instead OVERLAYS the receipt plane's established state at read
//! time (seal from the validated seal claim, the report axis from the
//! digest-verified stored manifest the upload plane wrote, release from the
//! release receipt — each distinct, each fail-closed; see
//! [`eval_results::terminal_view`]). The permissioned `/evidence/*` leaf is
//! served through the detached observation push model: the producer mints evidence references under its own
//! descriptor custody of the run directory and streams the digest-bound
//! packages to `POST .../evidence` under the exact same writer admission;
//! the run's [`DetachedEvidenceStore`] admits only bytes that hash to the
//! pushed reference's digest, and every read re-verifies before serving —
//! pushed bytes are never identity. The final-trajectory capability flips
//! to available only once a TRAJECTORY package has actually landed (an
//! artifact-only push is not the trajectory axis's proof); runs whose
//! producers never push evidence keep the typed `unsupported`. The page
//! route's login handoff is the only unauthenticated surface.
//!
//! Bounded operation mirrors the local edge: the 1 MiB POST bound, the 64
//! KiB event-frame bound, the 1 MiB snapshot/page bound, the per-client
//! unsent budget realized as the broadcast capacity (a lagging subscriber is
//! disconnected with `resync_required` guidance, never backpressured), a 5 s
//! heartbeat per hosted run, and a bounded registry of hosted runs (LRU
//! eviction; hosting is created only after writer admission succeeds, so
//! registry growth is bounded by real admitted runs).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use crate::kube::deployment::results::key::EvalKey;
use crate::kube::deployment::results::store::EvalResultsStore;
use aiperf_eval::model::observe::bounds;
use aiperf_eval::model::observe::capability::{
    Capability, CapabilityMap, CapabilityStatus, ReasonCode, TypedReason,
};
use aiperf_eval::model::observe::envelope::ObservationEnvelope;
use aiperf_eval::model::observe::error::{ObserveError, ResyncReason};
use aiperf_eval::model::observe::identity::{
    DeploymentIdentity, EntityRevision, ObservationEpoch, RunIdentity, validate_run_id,
};
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::reducer::{
    ApplyOutcome, CursorToken, DEFAULT_REPETITION_PAGE, Projector, ProjectorClock,
};
use aiperf_eval::model::observe::snapshot::{
    GapNotice, ObserveSnapshot, ReleaseStatus, ReportStatus, SealStatus,
};
use aiperf_eval::runs::evidence::detached::{self, DetachedEvidenceStore, PackageRejection};
use aiperf_eval::runs::evidence::{
    EvidenceError, EvidencePage, EvidenceRef, EvidenceTarget, RowPageRequest, paged_json_body,
    parse_evidence_page,
};
use bytes::Bytes;
use hyper::header::{
    CACHE_CONTROL, CONTENT_LENGTH, CONTENT_SECURITY_POLICY, CONTENT_TYPE, HOST, HeaderValue,
    LOCATION, SEC_WEBSOCKET_KEY, UPGRADE, X_CONTENT_TYPE_OPTIONS,
};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::json;
use tokio::sync::broadcast;

use crate::ui::clock::SystemWallClock;
use crate::ui::web_shared::{
    self, EVAL_ASSETS, content_security_policy_with_connect, event_frame, gap_notice_frames,
    origin_allowed, resync_frame, resync_reason_kind,
};

use super::eval_results::{
    self, KubeCluster, TerminalRelease, TerminalView, authorize_observation, authorize_request,
    terminal_view,
};
use crate::local_results::{BuiltResponse, ResultsBody, full_body, json_response, results_dir};

/// The detached observation API root; the run id is one path segment.
const API_ROOT: &str = "/api/v1/eval-observe/runs/";
/// The browser page/asset root.
const PAGE_ROOT: &str = "/eval/";

/// One push POST body bound, mirroring the producer's per-POST bound
/// (`kube_deployment`'s `observe_bridge` packs batches to the same limit).
const MAX_POST_BYTES: usize = 1024 * 1024;

/// Per-client unsent budget in frames: the broadcast capacity times the 64
/// KiB event-frame bound equals the documented 4 MiB per-client budget (the
/// same arithmetic as the local edge's `BROADCAST_CAPACITY`).
const BROADCAST_CAPACITY: usize =
    bounds::PER_CLIENT_UNSENT_BUDGET_BYTES / bounds::MAX_EVENT_FRAME_BYTES;

/// Hosted-run bound: the registry never retains more than this many runs.
/// Hosting is created only after a real writer admission succeeds, and each
/// hosted run is internally bounded (projection window, per-client budgets),
/// so this caps total hosted state; the least-recently-active run is evicted
/// first. Live subscribers of an evicted run keep their stream (their `Arc`
/// keeps the host alive) but new reads answer `unknown_run`.
const MAX_HOSTED_RUNS: usize = 64;

/// Heartbeat cadence per hosted run (the client's freshness math expects a
/// frame at least this often; mirrors the local edge's 5 s heartbeat).
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);

/// How often an established WebSocket subscription re-runs the live
/// cookie MAC/expiry check under the current key and SubjectAccessReview.
/// Revocation latency for a connected viewer is this cadence rather than the session TTL.
const RECHECK_INTERVAL: Duration = Duration::from_secs(60);

/// The capability map of a pushed detached run. The push stream produces
/// lifecycle, settled calls and live spans; token deltas stay pending
/// exactly like the local edge. The terminal axes ARE provided on this
/// edge — by the receipt plane overlay at snapshot read time, never by the
/// push stream — so the report and release capabilities are available. The
/// final-trajectory axis starts explicitly unsupported and flips to
/// available at the first admitted TRAJECTORY package (the push plane's
/// custody-equivalent proof, established at runtime — never at
/// construction; an artifact-only push never flips it).
fn detached_capabilities() -> CapabilityMap {
    let mut map = CapabilityMap::default();
    map.set(Capability::CommittedLifecycle, CapabilityStatus::Available);
    map.set(Capability::SettledModelCalls, CapabilityStatus::Available);
    map.set(Capability::LiveModelToolSpans, CapabilityStatus::Available);
    map.set(
        Capability::TokenDeltas,
        CapabilityStatus::Pending {
            reason: TypedReason::new(
                ReasonCode::ProducerNotAttached,
                Some("per-call token deltas are an optional later extension; settled per-call usage only"),
            ),
        },
    );
    map.set(Capability::FinalReport, CapabilityStatus::Available);
    map.set(Capability::ResourceRelease, CapabilityStatus::Available);
    map.set(
        Capability::FinalTrajectory,
        CapabilityStatus::Unsupported {
            reason: TypedReason::new(
                ReasonCode::DeploymentUnsupported,
                Some(
                    "detached evidence is push-model: no digest-bound package has landed for \
                     this run (yet or at all); the sealed report plane remains the authority",
                ),
            ),
        },
    );
    map
}

/// One hosted run: the projector (single-writer under its lock: the push
/// route holds it through a batch apply, readers hold it for consistent
/// snapshot/cursor reads) plus the pre-serialized frame broadcast every
/// subscriber tails.
pub(super) struct HostedRun {
    /// The `kube-{ns}~{name}~{uid}` carrier this host serves.
    run_id: String,
    /// The eval identity triple, recovered from the carrier at admission.
    deployment: DeploymentIdentity,
    /// The projection; replaced wholesale when a newer writer epoch pushes
    /// (a producer restart), never merged across epochs.
    projector: tokio::sync::Mutex<Projector>,
    /// The run's digest-bound evidence store, fed by the evidence push
    /// route under the same writer admission; epoch-scoped like the
    /// projection (a producer restart rotates it), bounded per package and
    /// per run. All access runs off the request executor (the spool is
    /// disk).
    evidence: std::sync::Mutex<DetachedEvidenceStore>,
    /// The one transition/admission guard per hosted run: the epoch check,
    /// the store rotation, and the projection swap of a producer restart,
    /// AND each push route's mutation (batch apply, or package admit plus
    /// capability establishment) serialize under it — no transition can
    /// interpose between a route's epoch check and its mutation. Held across
    /// the route's spawn_blocking store work (the guard is async; the
    /// blocking work runs off the executor).
    transition: tokio::sync::Mutex<()>,
    /// Test-only seam: a barrier pausing the transition between the store
    /// rotation and the projection swap, proving no route mutation can
    /// interpose.
    #[cfg(test)]
    transition_pause: std::sync::Mutex<Option<Arc<tokio::sync::Barrier>>>,
    /// Pre-serialized wire frames (`event`, `gap_notice`, `resync_required`,
    /// `heartbeat`) for all subscribers.
    frames: broadcast::Sender<String>,
    /// The serving edge's receipt-time clock, shared with the projector.
    clock: Arc<dyn ProjectorClock>,
    /// Last push/read activity on the registry's monotonic sequence; the
    /// registry's eviction key.
    last_activity_seq: AtomicU64,
}

impl HostedRun {
    /// Builds a host whose projector starts empty at `epoch`, with the
    /// run's evidence store rooted at `evidence_spool`.
    fn new(
        run_id: &str,
        deployment: DeploymentIdentity,
        epoch: u64,
        evidence_spool: std::path::PathBuf,
    ) -> Result<Self, ObserveError> {
        let clock: Arc<dyn ProjectorClock> = Arc::new(SystemWallClock::new());
        let projector = Projector::new(
            RunIdentity {
                run_id: run_id.to_owned(),
                deployment: Some(deployment.clone()),
            },
            ObservationEpoch(epoch),
            detached_capabilities(),
            clock.clone(),
        )?;
        let (frames, _) = broadcast::channel(BROADCAST_CAPACITY);
        Ok(Self {
            run_id: run_id.to_owned(),
            deployment,
            projector: tokio::sync::Mutex::new(projector),
            evidence: std::sync::Mutex::new(DetachedEvidenceStore::new(evidence_spool, epoch)),
            transition: tokio::sync::Mutex::new(()),
            #[cfg(test)]
            transition_pause: std::sync::Mutex::new(None),
            frames,
            clock,
            last_activity_seq: AtomicU64::new(0),
        })
    }

    /// A fresh projector for a newer admitted epoch. The replacement carries
    /// a `ProducerRestarted` gap from birth so every later snapshot shows the
    /// epoch boundary; old-epoch subscribers are resynced by the caller.
    fn restarted_projector(&self, epoch: u64) -> Result<Projector, ObserveError> {
        let mut projector = Projector::new(
            RunIdentity {
                run_id: self.run_id.clone(),
                deployment: Some(self.deployment.clone()),
            },
            ObservationEpoch(epoch),
            detached_capabilities(),
            self.clock.clone(),
        )?;
        projector.note_gap(GapNotice::ProducerRestarted {
            new_epoch: ObservationEpoch(epoch),
        });
        Ok(projector)
    }

    fn touch(&self, seq: u64) {
        self.last_activity_seq.store(seq, Ordering::Relaxed);
    }
}

/// The registry of hosted runs, shared by every connection of the
/// results-server role. Construction is process-local to `serve` — never a
/// global — so tests and the other roles carry none.
#[derive(Default)]
pub(super) struct Registry {
    runs: Mutex<BTreeMap<String, Arc<HostedRun>>>,
    /// Process-local monotonic activity sequence feeding each host's
    /// eviction key, so same-instant activity never degenerates to
    /// map-order eviction.
    activity: AtomicU64,
}

impl Registry {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The hosted run for a read route, touching its activity watermark. A
    /// poisoned registry (a panicking handler) reads as unhosted rather than
    /// wedging the observation plane.
    fn hosted(&self, run_id: &str) -> Option<Arc<HostedRun>> {
        let host = self.runs.lock().ok()?.get(run_id).cloned();
        if let Some(host) = &host {
            host.touch(self.activity.fetch_add(1, Ordering::Relaxed));
        }
        host
    }

    /// The host for an admitted push, creating and registering it (with its
    /// heartbeat task) on first contact.
    fn host_for_push(&self, run_id: &str, eval: &EvalKey, epoch: u64) -> Option<Arc<HostedRun>> {
        // The evidence spool roots beneath the run's results-store
        // directory, beside the upload plane's digest-addressed generations.
        let spool = results_dir("/results")
            .join("evals")
            .join(&eval.namespace)
            .join(&eval.name)
            .join(&eval.uid)
            .join("evidence");
        self.host_with_spool(run_id, eval, epoch, spool)
    }

    /// The host-creation body, with the evidence spool root explicit so
    /// tests never touch the real results directory.
    fn host_with_spool(
        &self,
        run_id: &str,
        eval: &EvalKey,
        epoch: u64,
        spool: std::path::PathBuf,
    ) -> Option<Arc<HostedRun>> {
        let mut runs = self.runs.lock().ok()?;
        let activity = self.activity.fetch_add(1, Ordering::Relaxed);
        if let Some(host) = runs.get(run_id) {
            host.touch(activity);
            return Some(host.clone());
        }
        let deployment = DeploymentIdentity {
            namespace: eval.namespace.clone(),
            name: eval.name.clone(),
            uid: eval.uid.clone(),
        };
        let host = Arc::new(HostedRun::new(run_id, deployment, epoch, spool).ok()?);
        host.touch(activity);
        if runs.len() >= MAX_HOSTED_RUNS {
            // Evict the least-recently-active run; a run with live
            // subscribers survives as long as its `Arc`s do.
            let victim = runs
                .iter()
                .min_by_key(|(_, host)| host.last_activity_seq.load(Ordering::Relaxed))
                .map(|(run_id, _)| run_id.clone());
            if let Some(victim) = victim {
                runs.remove(&victim);
            }
        }
        runs.insert(run_id.to_owned(), host.clone());
        spawn_heartbeat(Arc::downgrade(&host));
        Some(host)
    }
}

/// The per-hosted-run heartbeat: every subscriber receives a `heartbeat`
/// frame every 5 s so the client distinguishes a quiet live run from a dead
/// transport (mirrors the local edge). The task holds only a `Weak` and
/// exits when the last reference to the host is gone.
fn spawn_heartbeat(host: Weak<HostedRun>) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(HEARTBEAT_INTERVAL);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // The first interval tick completes immediately; consume it so the
        // first heartbeat leaves one cadence after hosting, not at it.
        interval.tick().await;
        loop {
            interval.tick().await;
            let Some(host) = host.upgrade() else {
                break;
            };
            let frame = format!(
                "{{\"frame\":\"heartbeat\",\"at_ns\":{}}}",
                host.clock.now_ns()
            );
            // No subscribers is the common case; the send error carries the
            // frame back and is dropped.
            let _ = host.frames.send(frame);
        }
    });
}

/// Parses the `kube-{namespace}~{name}~{uid}` carrier back into the eval
/// identity triple. Every segment is validated exactly as the upload plane
/// validates its route segments (a non-workload namespace, a malformed name
/// or a non-UID fails closed), and the carrier itself must satisfy the
/// observation identity bounds the producer enforced when minting it.
fn parse_detached_run_id(run_id: &str) -> Option<EvalKey> {
    validate_run_id(run_id).ok()?;
    let rest = run_id.strip_prefix("kube-")?;
    let mut segments = rest.split('~');
    let namespace = segments.next()?;
    let name = segments.next()?;
    let uid = segments.next()?;
    if segments.next().is_some() {
        return None;
    }
    EvalKey::new(namespace, name, uid).ok()
}

// ---------------------------------------------------------------------------
// Shared response plumbing: the local edge's typed-error vocabulary and
// header posture, with the CSP derived per request from the validated Host.
// ---------------------------------------------------------------------------

/// The gate-off/unknown-tree refusal: byte-identical to the results-server
/// catch-all's 404 so a disabled or unknown observation route is
/// indistinguishable from any other unknown path.
fn role_not_found() -> Response<ResultsBody> {
    json_response(StatusCode::NOT_FOUND, json!({"error": "not found"}))
}

/// A decimal content-length header value; decimal digits are always valid
/// header bytes, so the fallback is unreachable.
fn decimal_header(value: usize) -> HeaderValue {
    match HeaderValue::from_str(&value.to_string()) {
        Ok(value) => value,
        Err(_) => HeaderValue::from_static("0"),
    }
}

/// The `'self'`-only CSP for refusals answered before a host validates. The
/// template is fixed ASCII, so header construction cannot fail.
#[expect(
    clippy::expect_used,
    reason = "invariant: the CSP template and the embedded import-map hash are fixed ASCII"
)]
fn strict_csp() -> HeaderValue {
    content_security_policy_with_connect(&[])
        .expect("the fixed CSP template is a valid header value")
}

/// A response with the shared security headers; HEAD carries the same
/// headers as GET with an empty body (mirrors the local edge's `respond`).
fn respond(
    method: &Method,
    status: StatusCode,
    content_type: &'static str,
    bytes: Bytes,
    csp: &HeaderValue,
) -> Response<ResultsBody> {
    let body = if *method == Method::HEAD {
        Bytes::new()
    } else {
        bytes.clone()
    };
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, content_type)
        .header(CONTENT_LENGTH, decimal_header(bytes.len()))
        .header(CACHE_CONTROL, "no-store")
        .header(X_CONTENT_TYPE_OPTIONS, "nosniff")
        .header(CONTENT_SECURITY_POLICY, csp.clone())
        .body(full_body(body))
        .or_internal_error("eval-observe response")
}

/// A content-free typed error body (the read protocol's vocabulary, never
/// protected paths or upstream bodies).
fn typed_error(
    method: &Method,
    status: StatusCode,
    kind: &'static str,
    csp: &HeaderValue,
) -> Response<ResultsBody> {
    let body = format!("{{\"error\":{{\"kind\":\"{kind}\"}}}}");
    respond(method, status, web_shared::JSON, Bytes::from(body), csp)
}

/// A typed resync error carrying the contract's reason code.
fn typed_resync_error(
    method: &Method,
    reason: ResyncReason,
    csp: &HeaderValue,
) -> Response<ResultsBody> {
    let kind = resync_reason_kind(reason);
    let body = format!("{{\"error\":{{\"kind\":\"resync_required\",\"reason\":\"{kind}\"}}}}");
    respond(
        method,
        StatusCode::CONFLICT,
        web_shared::JSON,
        Bytes::from(body),
        csp,
    )
}

/// The request's validated `Host` authority: present and confined to the
/// authority charset (DNS names, IPv4, bracketed IPv6, optional port), so it
/// can be embedded into the CSP origin set and compared against the
/// WebSocket `Origin` without interpretation. Anything else fails closed.
fn validated_host(headers: &hyper::HeaderMap) -> Option<String> {
    let host = headers.get(HOST)?.to_str().ok()?;
    (host.len() <= 255
        // An authority starts with a name/address character (or `[` for a
        // bracketed IPv6 literal) — never a bare port or a label separator.
        && host
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'[')
        && host.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b':' | b'[' | b']')
        }))
    .then(|| host.to_owned())
}

/// The per-request CSP: `'self'` plus the WebSocket origins of the request's
/// own validated authority (both schemes — a port-forward serves plain HTTP,
/// an ingress terminates TLS; mixed-content rules still refuse `ws://` from
/// an HTTPS page).
#[expect(
    clippy::expect_used,
    reason = "invariant: callers pass a host admitted by `validated_host`, whose charset \
              (ASCII alphanumerics and `.-:[]`) is valid header text"
)]
fn request_csp(host: &str) -> HeaderValue {
    content_security_policy_with_connect(&[format!("ws://{host}"), format!("wss://{host}")])
        .expect("a charset-validated authority yields a valid CSP header value")
}

/// The WebSocket `Origin` admission set for one request: exactly the two
/// same-origin scheme variants of its validated `Host`.
fn request_origins(host: &str) -> [String; 2] {
    [format!("http://{host}"), format!("https://{host}")]
}

/// What a browser request established: the run's identity triple, the
/// validated host authority the response headers derive from, and the request's cluster handle (the snapshot's
/// terminal-axes overlay reads the receipt plane through it).
struct BrowserAdmission {
    eval: EvalKey,
    host: String,
    api: KubeCluster,
}

/// The shared browser-request preamble: parse the carrier, validate the
/// host, then run the per-request session authorization (session cookie MAC and
/// expiry, then a fresh SubjectAccessReview for this exact run). Every
/// refusal is the same content-free response, unmodified.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
async fn admit_browser(
    run_id: &str,
    headers: &hyper::HeaderMap,
) -> Result<BrowserAdmission, Response<ResultsBody>> {
    let Some(eval) = parse_detached_run_id(run_id) else {
        return Err(role_not_found());
    };
    let Some(host) = validated_host(headers) else {
        let csp = strict_csp();
        return Err(typed_error(
            &Method::GET,
            StatusCode::FORBIDDEN,
            "forbidden_host",
            &csp,
        ));
    };
    let key = eval_results::session_signing_key()?;
    let api = match kube::Client::try_default().await {
        Ok(client) => KubeCluster(client),
        Err(_) => return Err(eval_results::session_unavailable()),
    };
    authorize_observation(
        &api,
        &key,
        &eval.namespace,
        &eval.name,
        headers,
        eval_results::now_unix(),
    )
    .await?;
    Ok(BrowserAdmission { eval, host, api })
}

// ---------------------------------------------------------------------------
// Push intake: the detached controller's observation batches.
// ---------------------------------------------------------------------------

/// Applies one admitted batch to the hosted projection, atomically at the
/// whole-batch boundary. Split from transport concerns so the tests drive it
/// without a listener, a cluster or the writer token path. Failures map to
/// the producer's `PushError` reading of the status: 409 for a stale-epoch
/// batch (transient — the writer re-reads its standing), 422 for a
/// structurally contradicted batch (permanent — the producer mixed runs or
/// epochs inside one POST).
///
/// Two passes make the 422 contract honest: the producer classifies 422 as
/// permanent whole-batch rejection, so pass 1 decodes and statically
/// validates the COMPLETE batch (the run/epoch consistency of every decoded
/// envelope) before pass 2 mutates the hosted projector or emits a frame —
/// a refused batch leaves no prefix behind. Per-envelope apply refusals in
/// pass 2 are a different class: they are state-dependent admissibility
/// (an authority/payload contradiction, or a fact ahead of a membership seed
/// an earlier advisory-loss push dropped), honestly a counted per-envelope
/// gap, never a whole-batch outcome.
impl HostedRun {
    /// One push's serialized section: the epoch gate and — on a producer
    /// restart — the evidence-store rotation plus the projection swap, all
    /// under the host's transition guard. The returned guard holds that
    /// serialization across the caller's own mutation (the batch apply, or
    /// the package admit plus capability establishment), so no transition
    /// can interpose between the epoch check and the mutation: there is no
    /// non-atomic projector/store recheck anywhere in the path. The
    /// projector's epoch is the hosted epoch. A push under
    /// the current epoch proceeds; an older epoch is refused; a newer epoch
    /// rotates the store FIRST (old-epoch references go unreachable before
    /// the restart is advertised), then swaps the projection and resyncs
    /// old-epoch subscribers.
    #[allow(
        clippy::result_large_err,
        reason = "Authorization boundaries return ready HTTP rejections directly."
    )]
    async fn push_guard(
        self: &Arc<Self>,
        epoch: u64,
    ) -> Result<(tokio::sync::MutexGuard<'_, ()>, bool), Response<ResultsBody>> {
        let guard = self.transition.lock().await;
        let rotated = {
            let projector = self.projector.lock().await;
            match epoch.cmp(&projector.epoch().0) {
                std::cmp::Ordering::Less => {
                    return Err(json_response(
                        StatusCode::CONFLICT,
                        json!({"detail": "a newer observation epoch is hosted for this run"}),
                    ));
                }
                std::cmp::Ordering::Equal => false,
                std::cmp::Ordering::Greater => true,
            }
        };
        if !rotated {
            return Ok((guard, false));
        }
        // The evidence store rotates first, off the request executor (the
        // spool removal is disk I/O), still under the guard.
        let rotation_host = self.clone();
        if tokio::task::spawn_blocking(move || {
            rotation_host
                .evidence
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .rotate_to(epoch);
        })
        .await
        .is_err()
        {
            return Err(json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"detail": "eval observation hosting is unavailable"}),
            ));
        }
        // The test seam: the transition pauses here — between the store
        // rotation and the projection swap — to prove no route mutation can
        // interpose.
        #[cfg(test)]
        {
            let pause = self
                .transition_pause
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Some(barrier) = pause {
                barrier.wait().await;
            }
        }
        // The projection swap, under the same guard hold.
        let mut projector = self.projector.lock().await;
        match self.restarted_projector(epoch) {
            Ok(mut fresh) => {
                std::mem::swap(&mut *projector, &mut fresh);
            }
            Err(_) => {
                return Err(json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"detail": "eval observation hosting is unavailable"}),
                ));
            }
        }
        // Old-epoch subscribers resync onto the fresh projection before the
        // new epoch's facts land.
        let _ = self.frames.send(resync_frame(ResyncReason::EpochChanged));
        Ok((guard, true))
    }
}

async fn ingest_batch(
    registry: &Registry,
    eval: &EvalKey,
    run_id: &str,
    epoch: u64,
    body: &[u8],
) -> Response<ResultsBody> {
    // Pass 1: bounded fail-closed decode plus the static consistency of every
    // decoded envelope, before any state is touched.
    let mut decoded = Vec::new();
    let mut dropped = 0_u64;
    for line in body.split(|byte| *byte == b'\n') {
        if line.is_empty() {
            continue;
        }
        match ObservationEnvelope::decode(line) {
            Ok(envelope) => {
                if envelope.run_id != run_id || envelope.observation_epoch.0 != epoch {
                    return json_response(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        json!({"detail": "observation envelopes must name the pushed run and admitted epoch"}),
                    );
                }
                decoded.push(envelope);
            }
            // A line that fails the bounded fail-closed decode is a counted
            // ingestion loss, never a partial read.
            Err(_) => dropped += 1,
        }
    }
    let Some(host) = registry.host_for_push(run_id, eval, epoch) else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"detail": "eval observation hosting is unavailable"}),
        );
    };
    // The epoch transition and this batch's apply serialize under the
    // host's one transition guard: the epoch check, the store rotation, the
    // projection swap, and the apply are one section.
    let (_transition, _rotated) = match host.push_guard(epoch).await {
        Ok(guarded) => guarded,
        Err(response) => return response,
    };
    let mut applied = Vec::new();
    let mut duplicates = 0_u64;
    let mut stale = 0_u64;
    let revision;
    {
        let mut projector = host.projector.lock().await;
        // Pass 2: every envelope here is statically consistent; only
        // state-dependent admissibility can still refuse one, as a counted
        // per-envelope loss.
        for mut envelope in decoded {
            // A pushed evidence publication's per-entity revision is the
            // producer's stream sequence (the local edge's restamp,
            // mirrored): the payload is a window-only passthrough whose
            // revision never dedups, and its revision rides to clients as
            // the sequence authority's stamp.
            if matches!(
                envelope.payload,
                ObservationPayload::TrialEvidencePublished { .. }
            ) {
                envelope.entity_revision = EntityRevision(envelope.stream_sequence.0);
            }
            match projector.apply(&envelope) {
                Ok(ApplyOutcome::Applied) => applied.push(envelope),
                Ok(ApplyOutcome::Duplicate) => duplicates += 1,
                Ok(ApplyOutcome::Stale) => stale += 1,
                // An authority/payload contradiction or identity-bound
                // violation the wire decode does not check: counted loss.
                Err(_) => dropped += 1,
            }
        }
        if dropped > 0 {
            projector.note_gap(GapNotice::ObservationDropped { count: dropped });
        }
        revision = projector.revision();
    }
    // The rotation's resync went out under the transition guard, before
    // this batch's frames.
    // Loss frames precede the batch's event frames: a permanently connected
    // viewer sees the coverage loss before the newer facts (the local
    // drain's ordering).
    if dropped > 0 {
        for frame in gap_notice_frames(&[GapNotice::ObservationDropped { count: dropped }]) {
            let _ = host.frames.send(frame);
        }
    }
    for envelope in &applied {
        match event_frame(envelope) {
            Ok(frame) => {
                let _ = host.frames.send(frame);
            }
            Err(_) => {
                // Every authority matters: an oversized provisional fact is
                // not permission to silently skip part of the live stream.
                // Refetch the bounded snapshot (or its explicit refusal).
                let _ = host.frames.send(resync_frame(ResyncReason::WindowEvicted));
            }
        }
    }
    json_response(
        StatusCode::OK,
        json!({
            "applied": applied.len(),
            "duplicate": duplicates,
            "stale": stale,
            "dropped": dropped,
            "revision": revision,
        }),
    )
}

/// `POST /api/v1/eval-observe/runs/{run_id}/observations`: the
/// writer-admitted push route. Authorization runs before any body byte is
/// consumed, exactly like the generation upload plane; the admitted writer
/// epoch IS the observation epoch (the push contract).
async fn push_response(
    mut request: Request<hyper::body::Incoming>,
    registry: &Registry,
    run_id: &str,
) -> Response<ResultsBody> {
    if request.method() != Method::POST {
        let mut response = json_response(
            StatusCode::METHOD_NOT_ALLOWED,
            json!({"detail": "the observation push route accepts POST"}),
        );
        response.headers_mut().insert(
            hyper::header::ALLOW,
            hyper::header::HeaderValue::from_static("POST"),
        );
        return response;
    }
    let Some(eval) = parse_detached_run_id(run_id) else {
        return role_not_found();
    };
    let api = match kube::Client::try_default().await {
        Ok(client) => KubeCluster(client),
        Err(_) => {
            return json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"detail": "eval observation admission is unavailable"}),
            );
        }
    };
    let admission = match authorize_request(&eval, request.headers(), &api).await {
        Ok(admission) => admission,
        Err(response) => return response,
    };
    let body = match super::read_bounded_mutation_body(request.body_mut(), MAX_POST_BYTES).await {
        Ok(body) => body,
        Err(status) => {
            return json_response(
                status,
                json!({"detail": "observation push body exceeds its limit"}),
            );
        }
    };
    ingest_batch(registry, &eval, run_id, admission.epoch, &body).await
}

// ---------------------------------------------------------------------------
// Browser reads: the local edge's snapshot/repetitions/ws semantics, session-
// authorized per request against live RBAC.
// ---------------------------------------------------------------------------

/// The read-leaf preamble: the method gate, then the browser admission, then
/// the per-request CSP. Split so each leaf's handler stays the local edge's
/// own semantics.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
async fn admit_read(
    method: &Method,
    run_id: &str,
    headers: &hyper::HeaderMap,
) -> Result<(BrowserAdmission, HeaderValue), Response<ResultsBody>> {
    if !matches!(*method, Method::GET | Method::HEAD) {
        let mut response = typed_error(
            method,
            StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
            &strict_csp(),
        );
        response.headers_mut().insert(
            hyper::header::ALLOW,
            hyper::header::HeaderValue::from_static("GET, HEAD"),
        );
        return Err(response);
    }
    let admission = admit_browser(run_id, headers).await?;
    let csp = request_csp(&admission.host);
    Ok((admission, csp))
}

/// Overlays the receipt plane's established terminal axes onto a pushed
/// snapshot (the push stream never carries them, and the reducer pins
/// seal/release pending). Each axis is distinct: the report from the sealed
/// publication record, seal from the validated seal claim, release from the
/// release receipt — an unestablished axis keeps its pushed/pinned state.
fn overlay_terminal(snapshot: &mut ObserveSnapshot, view: &TerminalView) {
    if let Some(publication) = &view.report {
        // The observation contract's report ordinal is u32; an out-of-range
        // sealed ordinal leaves the axis pending rather than truncating.
        if let Ok(generation) = u32::try_from(publication.generation) {
            snapshot.final_report = ReportStatus::Available {
                generation,
                sha256: publication.manifest_sha256.clone(),
                covered_journal_generation: publication.covered_journal_generation,
            };
        }
    }
    if view.sealed {
        snapshot.seal = SealStatus::Sealed;
    }
    snapshot.release = match view.release {
        TerminalRelease::Unknown => ReleaseStatus::Unknown,
        TerminalRelease::Held => ReleaseStatus::Held,
        TerminalRelease::Released => ReleaseStatus::Released,
    };
}

/// The snapshot route: one consistent projection revision, bounded at the
/// documented 1 MiB body limit (the projection degrades to stay under the
/// bound; an excess here is a contract violation and fails closed). The
/// terminal axes overlay the receipt plane's established state (resolved by
/// the caller), never the push stream.
async fn snapshot_response(
    registry: &Registry,
    run_id: &str,
    method: &Method,
    csp: &HeaderValue,
    terminal: &TerminalView,
) -> Response<ResultsBody> {
    let Some(host) = registry.hosted(run_id) else {
        return typed_error(method, StatusCode::NOT_FOUND, "unknown_run", csp);
    };
    let mut snapshot = host.projector.lock().await.snapshot();
    overlay_terminal(&mut snapshot, terminal);
    let body = match serde_json::to_vec(&snapshot) {
        Ok(body) => body,
        Err(_) => {
            return typed_error(
                method,
                StatusCode::INTERNAL_SERVER_ERROR,
                "snapshot_unavailable",
                csp,
            );
        }
    };
    if body.len() > bounds::MAX_SNAPSHOT_BYTES {
        return typed_error(
            method,
            StatusCode::INTERNAL_SERVER_ERROR,
            "snapshot_oversize",
            csp,
        );
    }
    respond(
        method,
        StatusCode::OK,
        web_shared::JSON,
        Bytes::from(body),
        csp,
    )
}

/// The trial-page route: one page against the opaque cursor bound to the
/// snapshot's run, epoch, and boundary.
async fn repetitions_response(
    registry: &Registry,
    run_id: &str,
    method: &Method,
    query: Option<&str>,
    csp: &HeaderValue,
) -> Response<ResultsBody> {
    let cursor = query.and_then(|query| {
        url::form_urlencoded::parse(query.as_bytes())
            .find_map(|(key, value)| (key == "cursor").then(|| value.into_owned()))
    });
    let Some(cursor) = cursor else {
        return typed_error(method, StatusCode::BAD_REQUEST, "cursor_invalid", csp);
    };
    let Some(host) = registry.hosted(run_id) else {
        return typed_error(method, StatusCode::NOT_FOUND, "unknown_run", csp);
    };
    let page = {
        host.projector
            .lock()
            .await
            .repetitions_page(&cursor, None, DEFAULT_REPETITION_PAGE)
    };
    match page {
        Ok(page) => {
            // The wire page (the reducer's RepetitionPage is presentation-owned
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
                Err(_) => {
                    return typed_error(
                        method,
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "page_unavailable",
                        csp,
                    );
                }
            };
            if body.len() > bounds::MAX_SNAPSHOT_BYTES {
                return typed_error(
                    method,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "page_oversize",
                    csp,
                );
            }
            respond(
                method,
                StatusCode::OK,
                web_shared::JSON,
                Bytes::from(body),
                csp,
            )
        }
        Err(ObserveError::CursorInvalid { .. }) => {
            typed_error(method, StatusCode::BAD_REQUEST, "cursor_invalid", csp)
        }
        Err(ObserveError::ResyncRequired { reason }) => typed_resync_error(method, reason, csp),
        Err(_) => typed_error(
            method,
            StatusCode::INTERNAL_SERVER_ERROR,
            "page_unavailable",
            csp,
        ),
    }
}

/// `POST /api/v1/eval-observe/runs/{run_id}/evidence`: the evidence push
/// route. The writer admission is the exact seam of the observation push
/// and the generation upload plane (pod-bound token, TokenReview, the
/// `x-aiperf-eval-writer-epoch` claim bound to canonical status) and runs
/// before any body byte is consumed. The body is one bounded
/// `aiperf.eval.evidence/1` package frame; decode and store admission (the
/// spool write is disk I/O) run off the request executor. The store
/// recomputes the content digest at admission — pushed bytes are never
/// identity — and the first admitted TRAJECTORY package flips the run's
/// final-trajectory capability to available (snapshot-carried, never a
/// serving-edge-minted stream sequence; artifact-only pushes never flip
/// it).
async fn evidence_push_response(
    mut request: Request<hyper::body::Incoming>,
    registry: &Registry,
    run_id: &str,
) -> Response<ResultsBody> {
    if request.method() != Method::POST {
        let mut response = json_response(
            StatusCode::METHOD_NOT_ALLOWED,
            json!({"detail": "the evidence push route accepts POST"}),
        );
        response.headers_mut().insert(
            hyper::header::ALLOW,
            hyper::header::HeaderValue::from_static("POST"),
        );
        return response;
    }
    let Some(eval) = parse_detached_run_id(run_id) else {
        return role_not_found();
    };
    let api = match kube::Client::try_default().await {
        Ok(client) => KubeCluster(client),
        Err(_) => {
            return json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"detail": "eval observation admission is unavailable"}),
            );
        }
    };
    let admission = match authorize_request(&eval, request.headers(), &api).await {
        Ok(admission) => admission,
        Err(response) => return response,
    };
    let body = match super::read_bounded_mutation_body(
        request.body_mut(),
        detached::MAX_PACKAGE_FRAME_BYTES as usize,
    )
    .await
    {
        Ok(body) => body,
        Err(status) => {
            return json_response(
                status,
                json!({"detail": "evidence push body exceeds its limit"}),
            );
        }
    };
    let package = match detached::decode_package(&body) {
        Ok(package) => package,
        Err(rejection) => return evidence_rejection_response(rejection),
    };
    let Some(host) = registry.host_for_push(run_id, &eval, admission.epoch) else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"detail": "eval observation hosting is unavailable"}),
        );
    };
    let epoch = admission.epoch;
    // The epoch transition and this push's mutation serialize under the
    // host's one transition guard: the store rotation, the projection swap,
    // the package admission, and the capability establishment are one
    // section — a restart can never interpose between them.
    let _transition = match host.push_guard(epoch).await {
        Ok((guard, _rotated)) => guard,
        Err(response) => return response,
    };
    // The final-trajectory capability is trajectory-specific: only an
    // admitted TRAJECTORY package is its custody-equivalent proof. An
    // artifact-only push (a patch, a records journal) must never present
    // "trajectory evidence: available" beside a run with no trajectory.
    let proves_trajectory = matches!(package.reference.target(), EvidenceTarget::Trajectory);
    let store_host = host.clone();
    let admitted = match tokio::task::spawn_blocking(move || {
        store_host
            .evidence
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .admit(epoch, package)
    })
    .await
    {
        Ok(outcome) => outcome,
        Err(_) => {
            return json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"detail": "eval evidence storage is unavailable"}),
            );
        }
    };
    match admitted {
        Ok(outcome) => {
            if proves_trajectory {
                // The flip rides the held transition guard: the epoch check,
                // the store admission, and the capability establishment are
                // one serialized section (snapshot-carried, never a
                // serving-edge-minted stream sequence).
                establish_trajectory_capability(&host).await;
            }
            json_response(
                StatusCode::OK,
                json!({"held": matches!(outcome, detached::AdmitOutcome::Held)}),
            )
        }
        Err(rejection) => evidence_rejection_response(rejection),
    }
}

/// The capability establishment under the held transition guard: the store
/// admission and this flip are one serialized section, so a restart can
/// never interpose between them. Idempotent; snapshot-carried, never a
/// serving-edge-minted stream sequence.
async fn establish_trajectory_capability(host: &HostedRun) {
    host.projector
        .lock()
        .await
        .establish_capability(Capability::FinalTrajectory);
}

/// The push route's typed, content-free rejections (the producer maps the
/// status: 401/403 refused, 409/413/422 permanent, 507 the store's bound,
/// anything else transient).
fn evidence_rejection_response(rejection: PackageRejection) -> Response<ResultsBody> {
    let (status, detail) = match rejection {
        PackageRejection::Malformed => (
            StatusCode::UNPROCESSABLE_ENTITY,
            "the evidence package is malformed",
        ),
        PackageRejection::DigestContradiction => (
            StatusCode::UNPROCESSABLE_ENTITY,
            "the evidence content does not match the reference's digest",
        ),
        PackageRejection::Oversize => (
            StatusCode::PAYLOAD_TOO_LARGE,
            "the evidence package exceeds its serving bound",
        ),
        PackageRejection::StoreFull => (
            StatusCode::INSUFFICIENT_STORAGE,
            "the run's evidence store is full",
        ),
        PackageRejection::Conflict => (
            StatusCode::CONFLICT,
            "the evidence package contradicts the stored evidence",
        ),
        PackageRejection::StaleEpoch => (
            StatusCode::CONFLICT,
            "the evidence package's epoch is stale",
        ),
        PackageRejection::Unavailable => (
            StatusCode::SERVICE_UNAVAILABLE,
            "eval evidence storage is unavailable",
        ),
    };
    json_response(status, json!({"detail": detail}))
}

/// The detached evidence leaf: the session-authorized read resolves the
/// presented reference against the hosted run's digest-bound store — never
/// a filesystem path — and pages the verified content with the custody
/// edge's own types, limits and typed error vocabulary. The resolution
/// re-reads and re-hashes the spool bytes off the request executor.
async fn evidence_response(
    registry: &Registry,
    run_id: &str,
    reference: &str,
    method: &Method,
    query: Option<&str>,
    csp: &HeaderValue,
) -> Response<ResultsBody> {
    let Some(host) = registry.hosted(run_id) else {
        return typed_error(method, StatusCode::NOT_FOUND, "unknown_run", csp);
    };
    let reference = match EvidenceRef::decode(reference) {
        Ok(reference) => reference,
        Err(error) => return evidence_typed_error(method, error, csp),
    };
    let Some(page) = parse_evidence_page(query) else {
        return typed_error(method, StatusCode::BAD_REQUEST, "page_invalid", csp);
    };
    match tokio::task::spawn_blocking(move || detached_evidence_body(&host, &reference, page)).await
    {
        Ok(Ok(body)) => respond(
            method,
            StatusCode::OK,
            web_shared::JSON,
            Bytes::from(body),
            csp,
        ),
        Ok(Err(error)) => evidence_typed_error(method, error, csp),
        Err(_) => typed_error(method, StatusCode::SERVICE_UNAVAILABLE, "unavailable", csp),
    }
}

/// Resolves one reference against the hosted run's store to its serialized
/// page body: the custody edge's target dispatch over the digest-verified
/// stored bytes (row pages carry their own byte budget with the 1 MiB guard
/// as the fail-closed final check; byte windows halve to fit).
fn detached_evidence_body(
    host: &HostedRun,
    reference: &EvidenceRef,
    page: EvidencePage,
) -> Result<Vec<u8>, EvidenceError> {
    let bytes = {
        let store = host
            .evidence
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store.resolve(reference)?
    };
    match reference.target() {
        EvidenceTarget::Trajectory => {
            let package =
                detached::parse_trajectory_package(&bytes).ok_or(EvidenceError::Unavailable)?;
            let rows = detached::trajectory_row_page(
                &package,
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
        EvidenceTarget::TrajectoryPayload { seq, role } => {
            let package =
                detached::parse_trajectory_package(&bytes).ok_or(EvidenceError::Unavailable)?;
            paged_json_body(page, |request| {
                detached::trajectory_payload_page(&package, *seq, role, request)
            })
        }
        _ => paged_json_body(page, |request| {
            Ok::<_, EvidenceError>(detached::artifact_content_page(
                &bytes,
                reference.digest(),
                request,
            ))
        }),
    }
}

/// The detached evidence leaf's typed failures: the shared vocabulary and
/// status contract (`aiperf_eval::runs::evidence::EvidenceError`), content-free.
fn evidence_typed_error(
    method: &Method,
    error: EvidenceError,
    csp: &HeaderValue,
) -> Response<ResultsBody> {
    let status =
        StatusCode::from_u16(error.status_code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    typed_error(method, status, error.kind(), csp)
}

/// The WebSocket handshake's pre-upgrade gates, mirroring the local edge's
/// order: GET exactly, an upgrade token, the same-origin Origin guard (the
/// caller evaluates the shared `origin_allowed` against the request), a
/// non-empty key, and the epoch/revision subscription cursor. Returns the
/// subscription parameters and the computed accept key.
#[allow(
    clippy::result_large_err,
    reason = "Authorization boundaries return ready HTTP rejections directly."
)]
fn ws_handshake_gates(
    method: &Method,
    headers: &hyper::HeaderMap,
    query: Option<&str>,
    origin_ok: bool,
    csp: &HeaderValue,
) -> Result<(u64, u64, String), Response<ResultsBody>> {
    if *method != Method::GET {
        let mut response = typed_error(
            method,
            StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
            csp,
        );
        response.headers_mut().insert(
            hyper::header::ALLOW,
            hyper::header::HeaderValue::from_static("GET"),
        );
        return Err(response);
    }
    let has_upgrade = headers
        .get(UPGRADE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("websocket"));
    if !has_upgrade {
        return Err(typed_error(
            method,
            StatusCode::UPGRADE_REQUIRED,
            "upgrade_required",
            csp,
        ));
    }
    if !origin_ok {
        // An absent origin is refused — browsers always send one on a
        // WebSocket handshake.
        return Err(typed_error(
            method,
            StatusCode::FORBIDDEN,
            "forbidden_origin",
            csp,
        ));
    }
    let Some(key) = headers.get(SEC_WEBSOCKET_KEY) else {
        return Err(typed_error(
            method,
            StatusCode::BAD_REQUEST,
            "websocket_key_required",
            csp,
        ));
    };
    if key.as_bytes().is_empty() {
        return Err(typed_error(
            method,
            StatusCode::BAD_REQUEST,
            "websocket_key_required",
            csp,
        ));
    }
    let accept = tokio_tungstenite::tungstenite::handshake::derive_accept_key(key.as_bytes());
    let query = query.unwrap_or("");
    let param = |name: &str| {
        url::form_urlencoded::parse(query.as_bytes())
            .find_map(|(key, value)| (key == name).then(|| value.into_owned()))
    };
    let (Some(epoch), Some(revision)) = (param("epoch"), param("revision")) else {
        return Err(typed_error(
            method,
            StatusCode::BAD_REQUEST,
            "cursor_invalid",
            csp,
        ));
    };
    let (Ok(epoch), Ok(revision)) = (epoch.parse::<u64>(), revision.parse::<u64>()) else {
        return Err(typed_error(
            method,
            StatusCode::BAD_REQUEST,
            "cursor_invalid",
            csp,
        ));
    };
    Ok((epoch, revision, accept))
}

/// The initial bridge of one WebSocket session: the serialized frames that
/// bring a subscriber from its snapshot boundary to the projection's current
/// revision — gap notices before the newer replayed events — or the typed
/// refusal (`resync_required` reason, or a plain close for a cursor that can
/// never bind). The caller holds the projector lock for a consistent read
/// and has created the broadcast receiver BEFORE it, so an envelope applied
/// between the two is replayed from the receiver and the client's
/// transport-sequence dedupe drops the duplicate.
fn ws_bridge_frames(
    projector: &Projector,
    run_id: &str,
    epoch: u64,
    revision: u64,
) -> Result<Vec<String>, Option<ResyncReason>> {
    let token = CursorToken {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(epoch),
        revision,
        query_fingerprint: None,
        position: None,
    }
    .encode();
    match projector.deltas_since(&token, None) {
        Ok(batch) => {
            let mut frames = gap_notice_frames(&batch.gaps);
            for envelope in &batch.envelopes {
                match event_frame(envelope) {
                    Ok(frame) => frames.push(frame),
                    Err(_) => {
                        // Refuse the whole bridge for every authority,
                        // including provisional observations. No silent holes.
                        return Err(Some(ResyncReason::WindowEvicted));
                    }
                }
            }
            Ok(frames)
        }
        Err(ObserveError::ResyncRequired { reason }) => Err(Some(reason)),
        // A cursor that cannot decode or binds beyond the projection fails
        // closed; the client refetches a snapshot on close.
        Err(_) => Err(None),
    }
}

/// Reverify the original cookie under the CURRENT key, then fresh live RBAC.
/// The timer and wall-time read are injected independently: key rotation is
/// checked even when the session TTL and RBAC would still permit access.
async fn subscription_authorized_after(
    wait: impl std::future::Future<Output = ()>,
    api: &dyn eval_results::ClusterApi,
    eval: &EvalKey,
    headers: &hyper::HeaderMap,
    load_key: impl FnOnce() -> Result<Vec<u8>, Response<ResultsBody>>,
    now_unix: impl FnOnce() -> u64,
) -> bool {
    wait.await;
    let Ok(key) = load_key() else {
        return false;
    };
    authorize_observation(api, &key, &eval.namespace, &eval.name, headers, now_unix())
        .await
        .is_ok()
}

/// One WebSocket session: bridge the client's snapshot boundary, then
/// forward live frames. On the recheck cadence the cookie MAC/expiry under
/// the current key and live SubjectAccessReview re-run — any failure
/// closes the socket (fail closed; the client's reconnect re-authorizes
/// fully). A lagging subscriber exhausts the per-client unsent budget and is
/// disconnected with `resync_required` guidance; pushes are never
/// backpressured.
async fn ws_session(
    host: Arc<HostedRun>,
    stream: hyper_util::rt::TokioIo<hyper::upgrade::Upgraded>,
    epoch: u64,
    revision: u64,
    session_headers: hyper::HeaderMap,
    eval: EvalKey,
    api: KubeCluster,
) {
    use futures::{SinkExt, StreamExt as _};
    use tokio_tungstenite::tungstenite::Message;
    use tokio_tungstenite::tungstenite::protocol::Role;
    use tokio_tungstenite::tungstenite::protocol::frame::CloseFrame;
    use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;

    let mut socket =
        tokio_tungstenite::WebSocketStream::from_raw_socket(stream, Role::Server, None).await;
    let mut receiver = host.frames.subscribe();
    let bridge = {
        let projector = host.projector.lock().await;
        ws_bridge_frames(&projector, &host.run_id, epoch, revision)
    };
    match bridge {
        Ok(frames) => {
            for frame in frames {
                if socket.send(Message::Text(frame.into())).await.is_err() {
                    return;
                }
            }
        }
        Err(Some(reason)) => {
            let _ = socket
                .send(Message::Text(resync_frame(reason).into()))
                .await;
            let _ = socket.close(None).await;
            return;
        }
        Err(None) => {
            let _ = socket.close(None).await;
            return;
        }
    }
    // Retain only the cookie carrier, never a cached key or decoded identity.
    // The wait and wall-time read are injected into the check so tests advance
    // virtual time, while every production check reloads the mounted key.
    let reauthorize = || {
        subscription_authorized_after(
            tokio::time::sleep(RECHECK_INTERVAL),
            &api,
            &eval,
            &session_headers,
            eval_results::session_signing_key,
            eval_results::now_unix,
        )
    };
    let mut recheck = Box::pin(reauthorize());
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
            authorized = &mut recheck => {
                if !authorized {
                    let _ = socket
                        .close(Some(CloseFrame {
                            code: CloseCode::Policy,
                            reason: "eval observation session expired or was revoked".into(),
                        }))
                        .await;
                    break;
                }
                recheck = Box::pin(reauthorize());
            }
        }
    }
}

/// The WebSocket route: session-authorized like every read before any
/// upgrade consideration, then the local edge's handshake gates, then the
/// boundary-bridged session.
async fn ws_response(
    mut request: Request<hyper::body::Incoming>,
    registry: &Registry,
    run_id: &str,
) -> Response<ResultsBody> {
    let connection_permit = request
        .extensions_mut()
        .remove::<super::RoleConnectionPermit>();
    let method = request.method().clone();
    let admission = match admit_browser(run_id, request.headers()).await {
        Ok(admission) => admission,
        Err(response) => return response,
    };
    let csp = request_csp(&admission.host);
    let origins = request_origins(&admission.host);
    let origin_ok = origin_allowed(&origins, &request);
    let (epoch, revision, accept) = match ws_handshake_gates(
        &method,
        request.headers(),
        request.uri().query(),
        origin_ok,
        &csp,
    ) {
        Ok(parameters) => parameters,
        Err(response) => return response,
    };
    let Some(host) = registry.hosted(run_id) else {
        return typed_error(&method, StatusCode::NOT_FOUND, "unknown_run", &csp);
    };
    // The recheck cadence needs a cluster handle of its own for the life of
    // the session.
    let api = match kube::Client::try_default().await {
        Ok(client) => KubeCluster(client),
        Err(_) => return eval_results::session_unavailable(),
    };
    let mut session_headers = hyper::HeaderMap::new();
    for cookie in request.headers().get_all(hyper::header::COOKIE) {
        session_headers.append(hyper::header::COOKIE, cookie.clone());
    }
    let on_upgrade = hyper::upgrade::on(&mut request);
    tokio::spawn(async move {
        let _connection_permit = connection_permit;
        if let Ok(upgraded) = on_upgrade.await {
            ws_session(
                host,
                hyper_util::rt::TokioIo::new(upgraded),
                epoch,
                revision,
                session_headers,
                admission.eval,
                api,
            )
            .await;
        }
    });
    Response::builder()
        .status(StatusCode::SWITCHING_PROTOCOLS)
        .header(UPGRADE, "websocket")
        .header(hyper::header::CONNECTION, "Upgrade")
        .header(hyper::header::SEC_WEBSOCKET_ACCEPT, accept)
        .body(full_body(Bytes::new()))
        .or_internal_error("eval-observe websocket handshake response")
}

/// Results-server entry point for every `/api/v1/eval-observe/` route. With
/// the observation surface gated off the tree does not exist.
pub(super) async fn handle_api(
    mut request: Request<hyper::body::Incoming>,
    registry: &Registry,
) -> Response<ResultsBody> {
    if !eval_results::observation_enabled() {
        return role_not_found();
    }
    // Client-injected proxy identity headers are never authority here; strip
    // them before any further processing (the session cookie is the only
    // identity carrier this boundary honors).
    eval_results::strip_client_identity_headers(request.headers_mut());
    /// One parsed eval-observe API route with the carrier owned, so the
    /// request itself stays movable for the body-consuming and upgrade
    /// leaves.
    enum ApiRoute {
        Observations(String),
        EvidencePush(String),
        Snapshot(String),
        Repetitions(String),
        Ws(String),
        Evidence(String, String),
    }
    let route = {
        let path = request.uri().path();
        let Some(rest) = path.strip_prefix(API_ROOT) else {
            return role_not_found();
        };
        let segments: Vec<&str> = rest.split('/').collect();
        match segments.as_slice() {
            [run_id, "observations"] => ApiRoute::Observations((*run_id).to_owned()),
            [run_id, "evidence"] => ApiRoute::EvidencePush((*run_id).to_owned()),
            [run_id, "snapshot"] => ApiRoute::Snapshot((*run_id).to_owned()),
            [run_id, "repetitions"] => ApiRoute::Repetitions((*run_id).to_owned()),
            [run_id, "ws"] => ApiRoute::Ws((*run_id).to_owned()),
            [run_id, "evidence", reference] => {
                ApiRoute::Evidence((*run_id).to_owned(), (*reference).to_owned())
            }
            _ => return role_not_found(),
        }
    };
    match route {
        ApiRoute::Observations(run_id) => push_response(request, registry, &run_id).await,
        ApiRoute::EvidencePush(run_id) => evidence_push_response(request, registry, &run_id).await,
        ApiRoute::Snapshot(run_id) => {
            let method = request.method().clone();
            let (admission, csp) = match admit_read(&method, &run_id, request.headers()).await {
                Ok(admitted) => admitted,
                Err(response) => return response,
            };
            // The terminal axes come from the receipt plane, not the push
            // stream: resolve them live per snapshot (fail-closed — a gap
            // leaves the pushed/pinned state).
            let store = EvalResultsStore::new(results_dir("/results").join("evals"));
            let terminal = terminal_view(&admission.eval, Some(&admission.api), &store).await;
            snapshot_response(registry, &run_id, &method, &csp, &terminal).await
        }
        ApiRoute::Repetitions(run_id) => {
            let method = request.method().clone();
            let (_admission, csp) = match admit_read(&method, &run_id, request.headers()).await {
                Ok(admitted) => admitted,
                Err(response) => return response,
            };
            repetitions_response(registry, &run_id, &method, request.uri().query(), &csp).await
        }
        ApiRoute::Ws(run_id) => ws_response(request, registry, &run_id).await,
        ApiRoute::Evidence(run_id, reference) => {
            let method = request.method().clone();
            let query = request.uri().query().map(str::to_owned);
            let (_admission, csp) = match admit_read(&method, &run_id, request.headers()).await {
                Ok(admitted) => admitted,
                Err(response) => return response,
            };
            evidence_response(
                registry,
                &run_id,
                &reference,
                &method,
                query.as_deref(),
                &csp,
            )
            .await
        }
    }
}

// ---------------------------------------------------------------------------
// The page/asset route: `/eval/<run_id>` on the results server, serving the
// shared embedded asset map under the per-request CSP.
// ---------------------------------------------------------------------------

/// The canonical trailing-slash redirect for a run page.
///
/// `Location` is RELATIVE (`./<run_id>/`), so a gateway that serves the
/// observatory under a path prefix keeps the redirect inside that prefix: the
/// browser resolves it against the public request URL. A root-absolute
/// `/eval/<run_id>/` would drop the prefix and hit the gateway itself. The
/// query string is carried across so a deep link (`?trial=…`) survives the
/// slash canonicalization.
fn page_redirect(
    method: &Method,
    run_id: &str,
    query: Option<&str>,
    csp: &HeaderValue,
) -> Response<ResultsBody> {
    let mut location = format!("./{run_id}/");
    if let Some(query) = query.filter(|query| !query.is_empty()) {
        location.push('?');
        location.push_str(query);
    }
    let mut response = respond(
        method,
        StatusCode::PERMANENT_REDIRECT,
        "text/plain; charset=utf-8",
        Bytes::new(),
        csp,
    );
    if let Ok(location) = HeaderValue::from_str(&location) {
        response.headers_mut().insert(LOCATION, location);
    }
    response
}

/// The leaf-level page response, split from [`handle_page`]'s authorization
/// so the asset-map semantics are testable without a cluster: `/eval/<id>`
/// redirects to the trailing-slash page (so the app's relative asset URLs
/// resolve under the run), and `/eval/<id>/<asset>` serves the exact-match
/// embedded map only — a serving edge never derives a filesystem path from a
/// browser request, so traversal misses the map.
fn page_leaf_response(
    method: &Method,
    run_id: &str,
    leaf: Option<&str>,
    csp: &HeaderValue,
) -> Response<ResultsBody> {
    let Some(leaf) = leaf else {
        return page_redirect(method, run_id, None, csp);
    };
    let asset_path = if leaf.is_empty() { "index.html" } else { leaf };
    let Some(asset) = EVAL_ASSETS.iter().find(|asset| asset.path == asset_path) else {
        return typed_error(method, StatusCode::NOT_FOUND, "not_found", csp);
    };
    respond(
        method,
        StatusCode::OK,
        asset.content_type,
        Bytes::from_static(asset.bytes),
        csp,
    )
}

/// The unauthenticated page fallback: the login handoff document, its
/// same-origin script, and the script's serving-base helper under the strict
/// `'self'`-only CSP; every other refusal passes through unchanged. This
/// handoff is the ONLY unauthenticated eval-observation surface; the document
/// carries no credential, echoes nothing, and posts to the existing session
/// mint. `lib/base.js` is pure URL resolution — no run data, credential, or
/// server state.
fn page_unauthorized_fallback(
    method: &Method,
    leaf: &str,
    refusal: Response<ResultsBody>,
) -> Response<ResultsBody> {
    if refusal.status() != StatusCode::UNAUTHORIZED {
        return refusal;
    }
    let asset_path = match leaf {
        "" => "login.html",
        "login.js" => "login.js",
        "lib/base.js" => "lib/base.js",
        _ => return refusal,
    };
    let Some(asset) = EVAL_ASSETS.iter().find(|asset| asset.path == asset_path) else {
        // The handoff names fixed embedded assets; a missing one is a build
        // defect. Keep the refusal rather than serve a broken login page.
        tracing::error!(
            asset_path,
            "eval login handoff asset is missing from the embedded map"
        );
        return refusal;
    };
    let csp = strict_csp();
    respond(
        method,
        StatusCode::OK,
        asset.content_type,
        Bytes::from_static(asset.bytes),
        &csp,
    )
}

/// The page and asset handler. The bare `/eval/<id>` canonicalizes to the
/// trailing slash before any authorization (a content-free redirect). The
/// document and its assets are session-authorized; an unauthenticated
/// document request receives the login handoff instead of a bare refusal
/// (see [`page_unauthorized_fallback`]). The app shell itself carries no run
/// data, so it serves for any admitted run identity whether or not a push
/// has hosted the projector yet (the read API answers `unknown_run` until
/// then and the client retries).
pub(super) async fn handle_page(
    mut request: Request<hyper::body::Incoming>,
) -> Response<ResultsBody> {
    if !eval_results::observation_enabled() {
        return role_not_found();
    }
    let method = request.method().clone();
    eval_results::strip_client_identity_headers(request.headers_mut());
    let Some(rest) = request.uri().path().strip_prefix(PAGE_ROOT) else {
        return role_not_found();
    };
    let (run_id, leaf) = match rest.split_once('/') {
        Some((run_id, leaf)) => (run_id, Some(leaf)),
        None => (rest, None),
    };
    if !matches!(method, Method::GET | Method::HEAD) {
        let mut response = json_response(
            StatusCode::METHOD_NOT_ALLOWED,
            json!({"error": {"kind": "method_not_allowed"}}),
        );
        response.headers_mut().insert(
            hyper::header::ALLOW,
            hyper::header::HeaderValue::from_static("GET, HEAD"),
        );
        return response;
    }
    let Some(leaf) = leaf else {
        let csp = strict_csp();
        return page_redirect(&method, run_id, request.uri().query(), &csp);
    };
    match admit_read(&method, run_id, request.headers()).await {
        Ok((_admission, csp)) => page_leaf_response(&method, run_id, Some(leaf), &csp),
        Err(refusal) => page_unauthorized_fallback(&method, leaf, refusal),
    }
}

#[cfg(test)]
mod tests;
