// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Detached-run observation bridge: the engine child produces
//! `aiperf.eval.observe/1` envelopes and pushes them to the results service.
//!
//! A detached controller has no parent CLI to serve the observation stream
//! (the in-process web server is loopback-only by design and the protocol-v2
//! stdio boundary has no observation channel), so the engine attaches the
//! suite's [`ObservationAdapter`] to a bounded in-process queue and this
//! bridge drains it to the authenticated results route. Observation is
//! advisory: every failure here is a typed warning, never a change to
//! scheduling, sealing, publication, or exit semantics — the sealed result
//! remains the authority.
//!
//! Wire contract (producer side; the results service owns the serving side):
//!
//! - `POST {results-origin}/api/v1/eval-observe/runs/{run_id}/observations`
//!   with the same writer bearer admission as the generation upload plane:
//!   a fresh projected-token read per request and the
//!   `x-aiperf-eval-writer-epoch` claim header.
//! - The body is newline-framed `aiperf.eval.observe/1` envelope JSON. Every
//!   frame is within the contract's event-frame bound (enforced by
//!   [`ObservationEnvelope::encode`]) and one POST body never exceeds
//!   `MAX_POST_BYTES`.
//! - A final flush runs at run close — completion, failure, or cancellation —
//!   bounded by one total deadline (`CLOSE_FLUSH_DEADLINE`) independent of
//!   queue depth; an undelivered remainder is counted and dropped, so the
//!   run's durable seal never waits on observation delivery.
//!
//! `run_id` is `kube-{namespace}~{name}~{uid}`: a single path segment that
//! reversibly carries the exact `EvalKey` triple the upload plane already
//! authorizes against (`~` appears in neither DNS-1123 names nor UIDs), so
//! the serving edge reuses the same writer resolution. The observation epoch
//! is the admitted writer epoch: a new writer incarnation is exactly the
//! producer restart the contract increments the epoch for.
//!
//! Threading: the bridge is thread-confined to the engine's current-thread
//! `LocalSet` and never shared under an `Arc`; the drain task captures only
//! `BridgeShared`, which is `Send + Sync`. The drain cadence uses
//! `tokio::time` directly — the same discipline as the local web server's
//! drain loop (the `aiperf` binary's eval web server) — because the bridge is not
//! clock-aware measurement code; per-request bounds ride the client's own
//! timeout, exactly like the upload plane.
//!
//! The evidence plane rides the
//! same writer admission on the sibling `.../evidence` route: a mint trigger
//! in the progress fan-out queues the shared mint policy's target sets at
//! live trial seals/terminals, a sibling drain mints each package under
//! the suite admission's held run-root custody
//! ([`aiperf_eval::runs::evidence::EvidenceScope`] — the validated read at the
//! source) and pushes it, and a trial's `TrialEvidencePublished`
//! references enter the observation queue only for packages the server
//! accepted, so a published reference always has digest-bound stored content
//! behind it. Evidence is advisory exactly like observation: permanent
//! rejections and retry exhaustion leave targets unpublished, a lost
//! admission or a full store disables the plane, and the close flush is one
//! bounded pass — the sealed result remains the authority throughout.

use std::collections::VecDeque;
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::future::Future;
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::kube::deployment::contracts::deployment::EvalBootstrap;
use crate::kube::deployment::results::auth::{MAX_TOKEN_BYTES, well_formed_token};
use crate::kube::deployment::results::key::WRITER_EPOCH_HEADER;
use crate::kube::deployment::results::upload::RESULTS_TOKEN_PATH;
use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::bounds;
use aiperf_eval::model::observe::envelope::{EnvelopeDraft, ObservationEnvelope};
use aiperf_eval::model::observe::identity::{EntityId, EntityRevision, ObservationEpoch};
use aiperf_eval::model::observe::payload::{EvidenceRefs, ObservationPayload};
use aiperf_eval::model::observe::sink::{BoundedObservationQueue, ObservationSink};
use aiperf_eval::model::wire::journal::EvalJournalEvent;
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::runs::evidence::detached::{self, EvidencePackage};
use aiperf_eval::runs::evidence::mint::{
    SEAL_MINT_TARGETS, insert_evidence_ref, terminal_mint_targets,
};
use aiperf_eval::runs::evidence::{Disclosure, EvidenceScope, EvidenceTarget};
use aiperf_eval::runs::journal::EvalJournalRecord;
use aiperf_eval::runs::scheduler::live::{
    EvalRunLive, ModelCallObservation, TrialBudgetObservation,
};
use aiperf_eval::runs::scheduler::observe::ObservationAdapter;
use aiperf_eval::runs::scheduler::progress::EvalRunProgress;
use tracing::warn;

/// One observation push POST body: newline-framed envelopes bounded by the
/// contract's snapshot-frame bound.
const MAX_POST_BYTES: usize = 1024 * 1024;
/// Bounded control-document response read (mirrors the upload plane).
const MAX_RESPONSE_BYTES: u64 = 1 << 20;
/// Drain cadence: batches leave at most once per second while the suite runs.
const DRAIN_INTERVAL: Duration = Duration::from_secs(1);
/// Per-request bound (mirrors the upload plane's request timeout).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Total close-flush bound, independent of queue depth. A full queue is up
/// to 4,096 frames packing into ~256 one-MiB POST bodies; delivered serially
/// against an endpoint that accepts but never responds, each body would
/// consume the full [`REQUEST_TIMEOUT`] — hours of advisory delivery between
/// suite completion and sealing. The close flush instead runs under this one
/// total deadline, then counts and drops the undelivered remainder: the
/// sealed result is the authority and never waits on observation delivery.
const CLOSE_FLUSH_DEADLINE: Duration = Duration::from_secs(10);

/// The evidence plane's total close-flush bound, independent of queue depth
/// — the same advisory posture as the observation flush: an undelivered
/// package's reference simply never publishes (the honest "reference not
/// published" state), and the sealed result never waits on evidence
/// delivery.
const EVIDENCE_CLOSE_FLUSH_DEADLINE: Duration = Duration::from_secs(30);

/// The pending-mint bound: trials whose seal/terminal events arrive faster
/// than the drain delivers are counted and dropped past it, never queued
/// without bound.
const MAX_PENDING_MINTS: usize = 1024;

/// One mint task's transient-failure retry bound; permanent rejections and
/// mint failures never retry (absence is the honest state).
const MAX_MINT_TRIES: u32 = 3;

/// Content-free observation push failure; never an execution-result input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
enum PushError {
    /// The projected results token could not be read within its bounds.
    #[error("eval observation token read failed")]
    Read,
    /// The push was not admitted as the run's current writer.
    #[error("eval observation push was not admitted")]
    Refused,
    /// The service rejected the batch as structurally invalid; permanent.
    #[error("eval observation push was rejected")]
    Rejected,
    /// The service or path to it is unavailable.
    #[error("eval observation push endpoint is unavailable")]
    Unavailable,
    /// The run's evidence store is at its bound; the run's evidence plane
    /// stops (a terminal advisory loss, counted — never a retry loop).
    #[error("the run's evidence store is full")]
    StoreFull,
}

/// HTTP client pushing bounded observation batches to the results service,
/// mirroring the upload plane's origin and token hygiene
/// (`crate::kube::deployment::results::upload`): the origin is credential-free HTTP(S)
/// with no query, fragment or non-root path — a configured path is refused,
/// never silently discarded; redirects are never followed; loopback bypasses
/// ambient proxies; the bearer token is re-read fresh from its explicit
/// projected path for every request.
#[derive(Debug)]
struct ObservationPushClient {
    client: reqwest::Client,
    origin: url::Url,
    run_id: String,
    writer_epoch: u64,
    token_path: PathBuf,
}

impl ObservationPushClient {
    fn new(
        origin: &str,
        run_id: String,
        writer_epoch: u64,
        token_path: PathBuf,
    ) -> Result<Self, PushError> {
        let origin = url::Url::parse(origin).map_err(|_| PushError::Unavailable)?;
        if !matches!(origin.scheme(), "http" | "https")
            || origin.host_str().is_none()
            || !origin.username().is_empty()
            || origin.password().is_some()
            || origin.query().is_some()
            || origin.fragment().is_some()
            || origin.path() != "/"
        {
            return Err(PushError::Unavailable);
        }
        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(REQUEST_TIMEOUT);
        if origin.host_str().is_some_and(|host| {
            host == "localhost"
                || host
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        }) {
            builder = builder.no_proxy();
        }
        let client = builder.build().map_err(|_| PushError::Unavailable)?;
        Ok(Self {
            client,
            origin,
            run_id,
            writer_epoch,
            token_path,
        })
    }

    /// Reads the projected bearer token exactly, bounded and never trimmed.
    /// The pinned projection root is opened no-follow and the token leaf is
    /// resolved beneath it at the syscall level (RESOLVE_BENEATH refuses
    /// escapes, RESOLVE_NO_MAGICLINKS refuses magic links) — the same
    /// projected-volume discipline as the controller's credential admission,
    /// covering Kubernetes' internal `..data` rotation links.
    fn token(&self) -> Result<String, PushError> {
        let root = self.token_path.parent().ok_or(PushError::Read)?;
        let name = self
            .token_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or(PushError::Read)?;
        let root = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(root)
            .map_err(|_| PushError::Read)?;
        let file = open_projected_beneath(&root, name)?;
        let metadata = file.metadata().map_err(|_| PushError::Read)?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_TOKEN_BYTES as u64 {
            return Err(PushError::Read);
        }
        let mut bytes = Vec::new();
        file.take(MAX_TOKEN_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| PushError::Read)?;
        if bytes.is_empty() || bytes.len() > MAX_TOKEN_BYTES {
            return Err(PushError::Read);
        }
        let token = String::from_utf8(bytes).map_err(|_| PushError::Read)?;
        if !well_formed_token(&token) {
            return Err(PushError::Refused);
        }
        Ok(token)
    }

    fn route(&self) -> url::Url {
        let mut url = self.origin.clone();
        url.set_path(&format!(
            "api/v1/eval-observe/runs/{}/observations",
            self.run_id
        ));
        url
    }

    /// The evidence push route: the sibling writer-admitted plane.
    fn evidence_route(&self) -> url::Url {
        let mut url = self.origin.clone();
        url.set_path(&format!(
            "api/v1/eval-observe/runs/{}/evidence",
            self.run_id
        ));
        url
    }

    /// POSTs one evidence package frame (within the contract's frame bound).
    /// The ack is a control document: consumed bounded and discarded, exactly
    /// like the observation push. The status classification distinguishes a
    /// permanent rejection (the package never publishes) and the store's
    /// bound (the run's evidence plane stops) from transient unavailability
    /// (the task retries within its bound).
    async fn push_evidence(&self, body: Vec<u8>) -> Result<(), PushError> {
        let request = self
            .client
            .post(self.evidence_route())
            .header(
                reqwest::header::AUTHORIZATION,
                format!("Bearer {}", self.token()?),
            )
            .header(WRITER_EPOCH_HEADER, self.writer_epoch.to_string())
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/x-aiperf-eval-evidence",
            )
            .header(reqwest::header::ACCEPT_ENCODING, "identity")
            .body(body);
        let mut response = request.send().await.map_err(|_| PushError::Unavailable)?;
        if response
            .content_length()
            .is_some_and(|length| length > MAX_RESPONSE_BYTES)
        {
            return Err(PushError::Unavailable);
        }
        let status = response.status();
        let mut read = 0_u64;
        while let Some(chunk) = response.chunk().await.map_err(|_| PushError::Unavailable)? {
            read += chunk.len() as u64;
            if read > MAX_RESPONSE_BYTES {
                return Err(PushError::Unavailable);
            }
        }
        if status.is_success() {
            return Ok(());
        }
        Err(match status {
            reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN => {
                PushError::Refused
            }
            reqwest::StatusCode::BAD_REQUEST
            | reqwest::StatusCode::CONFLICT
            | reqwest::StatusCode::PAYLOAD_TOO_LARGE
            | reqwest::StatusCode::UNPROCESSABLE_ENTITY => PushError::Rejected,
            reqwest::StatusCode::INSUFFICIENT_STORAGE => PushError::StoreFull,
            _ => PushError::Unavailable,
        })
    }

    /// POSTs one pre-packed newline-framed batch (within [`MAX_POST_BYTES`]).
    /// The ack is a control document: consumed bounded and discarded, like
    /// the upload plane's status responses.
    async fn push_batch(&self, body: Vec<u8>) -> Result<(), PushError> {
        let request = self
            .client
            .post(self.route())
            .header(
                reqwest::header::AUTHORIZATION,
                format!("Bearer {}", self.token()?),
            )
            .header(WRITER_EPOCH_HEADER, self.writer_epoch.to_string())
            .header(reqwest::header::CONTENT_TYPE, "application/x-ndjson")
            .header(reqwest::header::ACCEPT_ENCODING, "identity")
            .body(body);
        let mut response = request.send().await.map_err(|_| PushError::Unavailable)?;
        if response
            .content_length()
            .is_some_and(|length| length > MAX_RESPONSE_BYTES)
        {
            return Err(PushError::Unavailable);
        }
        let status = response.status();
        let mut read = 0_u64;
        while let Some(chunk) = response.chunk().await.map_err(|_| PushError::Unavailable)? {
            read += chunk.len() as u64;
            if read > MAX_RESPONSE_BYTES {
                return Err(PushError::Unavailable);
            }
        }
        if status.is_success() {
            return Ok(());
        }
        Err(match status {
            reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN => {
                PushError::Refused
            }
            reqwest::StatusCode::BAD_REQUEST | reqwest::StatusCode::UNPROCESSABLE_ENTITY => {
                PushError::Rejected
            }
            _ => PushError::Unavailable,
        })
    }
}

#[repr(C)]
struct OpenHow {
    flags: u64,
    mode: u64,
    resolve: u64,
}

/// Opens `name` beneath the pinned projected-volume root with
/// RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS: only in-root relative links (the
/// `..data` rotation pair) resolve. Same syscall discipline as
/// `crate::kube::deployment::credentials`'s ordinal-based admission, keyed by entry name.
fn open_projected_beneath(root: &File, name: &str) -> Result<File, PushError> {
    let name = CString::new(name).map_err(|_| PushError::Read)?;
    let how = OpenHow {
        flags: (libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY) as u64,
        mode: 0,
        resolve: 0x08 | 0x02, // RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS
    };
    // SAFETY: both pointers remain valid for the syscall; the root fd is owned
    // by the caller for the call, and a successful openat2 returns a new
    // exclusively owned fd.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_openat2,
            root.as_raw_fd(),
            name.as_ptr(),
            &how as *const OpenHow,
            std::mem::size_of::<OpenHow>(),
        )
    };
    if fd < 0 {
        return Err(PushError::Read);
    }
    // SAFETY: a successful openat2 above returns a new fd, not borrowed elsewhere.
    Ok(unsafe { File::from_raw_fd(fd as libc::c_int) })
}

/// The composite journal observer sharing the suite's single `progress` slot
/// between any pre-existing observer and the observation adapter — the CLI's
/// `--web` fan-out pattern, re-implemented here because the CLI's composites
/// are private to it. Every target keeps the observer contract: a cheap
/// `is_enabled` and prompt, non-blocking callbacks; the composite holds no
/// authority over the suite.
struct FanoutProgress(Vec<Arc<dyn EvalRunProgress>>);

impl EvalRunProgress for FanoutProgress {
    fn is_enabled(&self) -> bool {
        self.0.iter().any(|observer| observer.is_enabled())
    }

    fn replay(
        &self,
        repetitions: &[RepetitionKey],
        concurrency: usize,
        history: &[Vec<EvalJournalRecord>],
        records: &[EvalJournalRecord],
    ) {
        for observer in self.0.iter().filter(|observer| observer.is_enabled()) {
            observer.replay(repetitions, concurrency, history, records);
        }
    }

    fn appended(&self, seq: u64, event: EvalJournalEvent) {
        // One clone per additional enabled target; the last takes the
        // original, matching the single-observer cost when nothing else
        // shares the slot.
        let mut enabled = self.0.iter().filter(|observer| observer.is_enabled());
        let Some(mut last) = enabled.next() else {
            return;
        };
        for observer in enabled {
            last.appended(seq, event.clone());
            last = observer;
        }
        last.appended(seq, event);
    }
}

/// The composite live observer; see [`FanoutProgress`].
struct FanoutLive(Vec<Arc<dyn EvalRunLive>>);

impl EvalRunLive for FanoutLive {
    fn stage(&self, key: &TrialKey, stage: aiperf_eval::model::wire::trial::stage::TrialStage) {
        for observer in &self.0 {
            observer.stage(key, stage);
        }
    }

    fn budget(&self, key: &TrialKey, budget: TrialBudgetObservation) {
        for observer in &self.0 {
            observer.budget(key, budget);
        }
    }

    fn model_call(&self, key: &TrialKey, call: ModelCallObservation) {
        for observer in &self.0 {
            observer.model_call(key, call);
        }
    }

    fn admission_paused(&self, is_paused: bool) {
        for observer in &self.0 {
            observer.admission_paused(is_paused);
        }
    }

    fn span_observer(
        &self,
        key: &TrialKey,
    ) -> Option<aiperf_results::agent::observe::TrajectoryRecordObserver> {
        // Spans are single-sink: the first member that drives a span tap
        // (the observation adapter) provides it.
        self.0
            .iter()
            .find_map(|observer| observer.span_observer(key))
    }
}

/// The `Send + Sync` state the drain task captures: the bounded queue, the
/// push client, and the advisory counters.
struct BridgeShared {
    queue: Arc<BoundedObservationQueue>,
    client: ObservationPushClient,
    pushed_batches: AtomicU64,
    failed_batches: AtomicU64,
    unencodable_frames: AtomicU64,
    /// Frames counted and dropped when a close flush exceeded its total
    /// deadline — advisory loss, never requeued; committed lifecycle remains
    /// durable in the run's journal.
    close_dropped_frames: AtomicU64,
}

impl BridgeShared {
    /// The periodic drain: one bounded push pass per interval. Runs until
    /// aborted by [`ObservationBridge::stop_and_flush`].
    async fn drain_loop(self: Arc<Self>, interval: Duration) {
        loop {
            tokio::time::sleep(interval).await;
            self.push_pass().await;
        }
    }

    /// Drains the queue and pushes every drained envelope, batched within
    /// [`MAX_POST_BYTES`]. A failed push is a typed warning and the batch is
    /// advisory loss — committed lifecycle remains durable in the run's
    /// journal — never requeued into the producer path.
    async fn push_pass(&self) {
        let envelopes = self.queue.drain();
        if envelopes.is_empty() {
            return;
        }
        let (batches, unencodable) = pack_batches(envelopes);
        self.note_unencodable(unencodable);
        for batch in batches {
            self.deliver_batch(batch).await;
        }
    }

    /// The close-time flush: one best-effort delivery pass over what the
    /// queue holds at close, under a single TOTAL deadline independent of
    /// queue depth. Packing is hard-bounded CPU — the queue caps its frames
    /// and [`ObservationEnvelope::encode`] caps each frame — while delivery
    /// is the unbounded wait: an endpoint that accepts but never responds
    /// costs the request timeout per batch, and a full queue packs into
    /// hundreds of batches. When the deadline expires, the in-flight push is
    /// cancelled and every undelivered frame — the unsent batches plus
    /// anything queued during the flush — is counted in
    /// `close_dropped_frames` and dropped: observation is advisory, and the
    /// run's durable seal never waits on its delivery.
    async fn close_flush(&self, deadline: Duration) {
        let started = tokio::time::Instant::now();
        let envelopes = self.queue.drain();
        if envelopes.is_empty() {
            return;
        }
        let (mut batches, unencodable) = pack_batches(envelopes);
        self.note_unencodable(unencodable);
        let frame_counts: Vec<u64> = batches.iter().map(|batch| frame_count(batch)).collect();
        let mut next = 0_usize;
        let deliver = async {
            while next < batches.len() {
                self.deliver_batch(std::mem::take(&mut batches[next])).await;
                next += 1;
            }
        };
        let remaining = deadline.saturating_sub(started.elapsed());
        if tokio::time::timeout(remaining, deliver).await.is_err() {
            let unsent: u64 = frame_counts[next..].iter().sum();
            // Producers are quiescent at close, but anything emitted during
            // the flush is counted and dropped with the unsent batches
            // rather than left for a flush that may never come.
            let remainder = self.queue.drain().len() as u64;
            let dropped = unsent + remainder;
            self.close_dropped_frames
                .fetch_add(dropped, Ordering::Relaxed);
            warn!(
                dropped_frames = dropped,
                ?deadline,
                queued_dropped = self.queue.dropped_count(),
                "eval observation close flush exceeded its deadline; the undelivered remainder \
                 is counted and dropped, and the sealed result remains authoritative"
            );
        }
    }

    /// Counts over-bound or unserializable frames found while packing:
    /// counted drops, never partial writes.
    fn note_unencodable(&self, unencodable: u64) {
        if unencodable > 0 {
            self.unencodable_frames
                .fetch_add(unencodable, Ordering::Relaxed);
            warn!(
                unencodable,
                "dropping eval observation frames over the contract's event-frame bound"
            );
        }
    }

    /// Pushes one packed batch, counting the outcome. A failed push is a
    /// typed warning and the batch is advisory loss, never requeued into the
    /// producer path.
    async fn deliver_batch(&self, batch: Vec<u8>) {
        match self.client.push_batch(batch).await {
            Ok(()) => {
                self.pushed_batches.fetch_add(1, Ordering::Relaxed);
            }
            Err(error) => {
                self.failed_batches.fetch_add(1, Ordering::Relaxed);
                warn!(
                    %error,
                    queued_dropped = self.queue.dropped_count(),
                    "eval observation push failed; observation continues locally and the sealed result remains authoritative"
                );
            }
        }
    }
}

/// The evidence mint source: the suite admission whose held run-root custody
/// the mint adopts, plus the run root's path (the scope's canonicalization
/// input only — content reads resolve descriptor-relative beneath the adopted
/// custody, so a same-path replacement can never bind a successor's bytes).
/// The producer mints under the same descriptor custody the local serving
/// edge uses; the detached store's proof chain starts here.
pub struct EvidenceSource {
    admission: Arc<aiperf_eval::runs::scheduler::admission::EvalRunAdmission>,
    root: PathBuf,
}

impl EvidenceSource {
    /// The evidence source for one engine run: the suite admission and its
    /// run root.
    #[must_use]
    pub fn new(
        admission: Arc<aiperf_eval::runs::scheduler::admission::EvalRunAdmission>,
        root: PathBuf,
    ) -> Self {
        Self { admission, root }
    }
}

/// One queued mint: the trial and its target set from a live seal/terminal
/// journal event, plus the transient-failure try count.
struct MintTask {
    trial: TrialKey,
    targets: Vec<EvidenceTarget>,
    tries: u32,
}

/// The producer's evidence mint custody: the admission's held run-root
/// descriptor adopted lazily at the first mint (a fresh run's root exists by
/// the first trial seal, never at bridge construction). Disclosure is the
/// run's own validated content ([`Disclosure::Full`]): the detached serving
/// edge's session and per-request SubjectAccessReview ARE the evidence
/// permission the security model establishes, and the artifact
/// targets serve their raw bytes on both edges, so an elided trajectory
/// projection would be theater, not protection.
struct EvidenceMintSurface {
    source: EvidenceSource,
    scope: Mutex<Option<Arc<EvidenceScope>>>,
}

impl std::fmt::Debug for EvidenceMintSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvidenceMintSurface")
            .finish_non_exhaustive()
    }
}

impl EvidenceMintSurface {
    /// The run's mint scope, adopted from the admission's held custody on
    /// first use. An adoption failure (the root not yet created, or a
    /// replaced root refusing closed) reads as transient: the mint task
    /// retries within its bound.
    fn scope(&self) -> Option<Arc<EvidenceScope>> {
        {
            let slot = self
                .scope
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(scope) = &*slot {
                return Some(Arc::clone(scope));
            }
        }
        let custody = self.source.admission.directory().ok()?;
        let scope =
            Arc::new(EvidenceScope::adopt(custody, &self.source.root, Disclosure::Full).ok()?);
        let mut slot = self
            .scope
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(Arc::clone(slot.get_or_insert(scope)))
    }
}

/// The evidence plane's shared state: the mint custody, the bounded pending
/// queue, and the advisory counters. `Send + Sync` so the drain task can hold
/// it; the mint itself runs on the blocking pool.
struct EvidenceShared {
    surface: Arc<EvidenceMintSurface>,
    /// Pending mint tasks, bounded at [`MAX_PENDING_MINTS`]; overflow is a
    /// counted drop, never a stalled observer callback.
    pending: Mutex<VecDeque<MintTask>>,
    /// Mint tasks in flight in the drain/flush, so the close flush counts
    /// them when its deadline cancels one.
    in_flight: AtomicU64,
    /// Set when the writer admission is lost or the run's store is full:
    /// the plane stops permanently (pending tasks drop counted).
    disabled: AtomicU64,
    /// Packages the results server accepted.
    pushed_packages: AtomicU64,
    /// Packages permanently rejected or never delivered within their bound.
    failed_packages: AtomicU64,
    /// Mint tasks dropped (queue overflow, disabled plane, or retries
    /// exhausted): each is one trial's unpublished evidence set.
    dropped_tasks: AtomicU64,
}

impl EvidenceShared {
    fn is_disabled(&self) -> bool {
        self.disabled.load(Ordering::Relaxed) != 0
    }

    fn disable(&self) {
        self.disabled.store(1, Ordering::Relaxed);
    }

    fn pop_task(&self) -> Option<MintTask> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
    }

    fn requeue(&self, task: MintTask) {
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pending.len() >= MAX_PENDING_MINTS {
            self.dropped_tasks.fetch_add(1, Ordering::Relaxed);
            return;
        }
        pending.push_back(task);
    }

    /// Counts and drops everything still pending plus anything in flight —
    /// the close-flush deadline path, where the undelivered remainder is
    /// advisory loss, never a blocked seal.
    fn drop_all_pending(&self, context: &'static str) {
        let queued = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain(..)
            .count() as u64;
        let in_flight = self.in_flight.load(Ordering::Relaxed);
        let dropped = queued + in_flight;
        if dropped > 0 {
            self.dropped_tasks.fetch_add(dropped, Ordering::Relaxed);
            warn!(
                dropped_tasks = dropped,
                context,
                "eval evidence mint tasks dropped; the unpublished references simply never                  exist, and the sealed result remains authoritative"
            );
        }
    }

    /// One drain pass: pops pending mint tasks and delivers each. A transient
    /// push failure requeues the task's remaining targets within the try
    /// bound; a permanent rejection drops the target; a lost admission or a
    /// full store disables the plane. References publish ONLY for packages
    /// the server accepted, so a published reference always has stored,
    /// digest-bound content behind it.
    async fn push_pass(&self, client: &Arc<BridgeShared>, run_id: &str, epoch: ObservationEpoch) {
        loop {
            if self.is_disabled() {
                self.drop_all_pending("plane disabled");
                return;
            }
            let Some(task) = self.pop_task() else {
                return;
            };
            self.in_flight.fetch_add(1, Ordering::Relaxed);
            self.process_task(task, client, run_id, epoch).await;
            self.in_flight.fetch_sub(1, Ordering::Relaxed);
        }
    }

    async fn process_task(
        &self,
        task: MintTask,
        shared: &Arc<BridgeShared>,
        run_id: &str,
        epoch: ObservationEpoch,
    ) {
        // The mint's validated reads (including the lazy scope adoption) run
        // off the executor: the drain never stalls the suite's observation
        // delivery on disk I/O. A mint failure omits the target (absent,
        // never fabricated); a scope-adoption failure is transient (the root
        // may not exist yet) and retries within the task's bound.
        let surface = Arc::clone(&self.surface);
        let mint_trial = task.trial.clone();
        let mint_targets = task.targets.clone();
        let minted = match tokio::task::spawn_blocking(move || {
            let scope = surface.scope()?;
            Some(
                mint_targets
                    .iter()
                    .filter_map(|target| match scope.mint_package(&mint_trial, target) {
                        Ok(package) => Some(package),
                        Err(error) => {
                            tracing::debug!(%error, ?target, "evidence target not minted");
                            None
                        }
                    })
                    .collect::<Vec<EvidencePackage>>(),
            )
        })
        .await
        {
            Ok(Some(minted)) => minted,
            Ok(None) => {
                self.retry_or_drop(task);
                return;
            }
            Err(_) => {
                self.retry_or_drop(task);
                return;
            }
        };
        let mut refs = EvidenceRefs::default();
        let mut published_any = false;
        let mut retry_from: Option<usize> = None;
        for (index, package) in minted.iter().enumerate() {
            if self.is_disabled() {
                break;
            }
            let body = match detached::encode_package(package) {
                Ok(body) => body,
                Err(error) => {
                    warn!(%error, "eval evidence package failed to encode; the target stays unpublished");
                    self.failed_packages.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            };
            match shared.client.push_evidence(body).await {
                Ok(()) => {
                    self.pushed_packages.fetch_add(1, Ordering::Relaxed);
                    match package.reference.encode() {
                        Ok(encoded) => {
                            insert_evidence_ref(&mut refs, package.reference.target(), encoded);
                            published_any = true;
                            // An accepted trajectory package publishes its
                            // over-preview payloads' references with it — the
                            // truncated-preview expansion journey resolves
                            // them through the package's shared digest.
                            if matches!(package.reference.target(), EvidenceTarget::Trajectory) {
                                for (key, payload_reference) in package.payload_references() {
                                    match payload_reference.encode() {
                                        Ok(encoded) => {
                                            refs.trajectory_payloads.insert(key, encoded);
                                        }
                                        Err(error) => {
                                            warn!(%error, "eval payload reference failed to encode");
                                        }
                                    }
                                }
                            }
                        }
                        Err(error) => {
                            warn!(%error, "eval evidence reference failed to encode");
                        }
                    }
                }
                Err(PushError::Rejected) => {
                    // Permanent for this package: the reference never
                    // publishes.
                    self.failed_packages.fetch_add(1, Ordering::Relaxed);
                    warn!("eval evidence package rejected by the results service");
                }
                Err(PushError::Refused | PushError::StoreFull) => {
                    // A lost writer admission or a full store ends the run's
                    // evidence plane: pending and remaining mints drop
                    // counted, never retried.
                    self.disable();
                    warn!("eval evidence push plane disabled; pending mints drop");
                    self.failed_packages
                        .fetch_add((minted.len() - index) as u64, Ordering::Relaxed);
                    break;
                }
                Err(error) => {
                    warn!(%error, "eval evidence push failed transiently; the task retries within its bound");
                    retry_from = Some(index);
                    break;
                }
            }
        }
        if published_any {
            shared.queue.emit(EnvelopeDraft {
                run_id: run_id.to_owned(),
                observation_epoch: epoch,
                entity_id: EntityId::Trial {
                    trial: task.trial.clone(),
                },
                // The serving edge restamps the publication's per-entity
                // revision from the producer's stream sequence at ingest
                // (the local drain's restamp, mirrored).
                entity_revision: EntityRevision(0),
                authority: Authority::ValidatedArtifact,
                observed_at_ns: 0,
                producer: None,
                journal: None,
                payload: ObservationPayload::TrialEvidencePublished {
                    evidence_refs: refs,
                },
            });
        }
        if let Some(from) = retry_from {
            self.retry_or_drop(MintTask {
                trial: task.trial,
                targets: minted[from..]
                    .iter()
                    .map(|package| package.reference.target().clone())
                    .collect(),
                tries: task.tries,
            });
        }
    }

    /// Requeues a transiently failed task with its try count advanced, or
    /// counts and drops it at the bound.
    fn retry_or_drop(&self, task: MintTask) {
        let tries = task.tries + 1;
        if tries >= MAX_MINT_TRIES {
            self.dropped_tasks.fetch_add(1, Ordering::Relaxed);
            warn!(
                "eval evidence mint task exhausted its retries; the trial's unpublished                    references stay absent"
            );
            return;
        }
        self.requeue(MintTask { tries, ..task });
    }
}

/// The journal-event mint trigger: a freshly appended agent-stage seal mints
/// the agent-stage evidence set; a freshly appended terminal mints the full
/// set. Replayed history never re-mints (the local edge's rule: replayed
/// facts never reach the Applied arm), matching the custody edge's mint
/// trigger exactly. The callback only enqueues — prompt and non-blocking per
/// the observer contract; the validated reads and pushes run in the drain.
struct EvidenceMintTrigger {
    shared: Arc<EvidenceShared>,
}

impl EvalRunProgress for EvidenceMintTrigger {
    fn is_enabled(&self) -> bool {
        !self.shared.is_disabled()
    }

    fn replay(
        &self,
        _repetitions: &[RepetitionKey],
        _concurrency: usize,
        _history: &[Vec<EvalJournalRecord>],
        _records: &[EvalJournalRecord],
    ) {
        // Replayed history never re-mints.
    }

    fn appended(&self, _seq: u64, event: EvalJournalEvent) {
        let (trial, targets) = match &event {
            EvalJournalEvent::AgentStageSealed { key, .. } => (key, SEAL_MINT_TARGETS.to_vec()),
            EvalJournalEvent::TrialFinished { key, record, .. } => {
                (key, terminal_mint_targets(record))
            }
            _ => return,
        };
        let mut pending = self
            .shared
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pending.len() >= MAX_PENDING_MINTS {
            self.shared.dropped_tasks.fetch_add(1, Ordering::Relaxed);
            warn!("eval evidence mint queue overflow; the trial's evidence stays unpublished");
            return;
        }
        pending.push_back(MintTask {
            trial: trial.clone(),
            targets,
            tries: 0,
        });
    }
}

/// The detached observation bridge: shares one bounded queue between the
/// suite's adapter and the push drainer, and owns the drainer lifecycle.
/// Thread-confined to the engine's current-thread `LocalSet` — never wrapped
/// in an `Arc`. Construction is advisory: a bridge that cannot be built
/// yields `None` and the run proceeds unobserved; a built bridge never fails
/// the run it observes.
pub struct ObservationBridge {
    shared: Arc<BridgeShared>,
    /// The evidence plane, when the bridge was built with an
    /// [`EvidenceSource`]: the mint trigger shares the suite's progress slot
    /// and a sibling drain pushes packages on the evidence route.
    evidence: Option<Arc<EvidenceShared>>,
    run_id: String,
    epoch: ObservationEpoch,
    drain_interval: Duration,
    /// The total bound on each close-time flush, independent of queue depth.
    close_flush_deadline: Duration,
    /// The `spawn_local` drain task; taken (abort + join) by the first
    /// [`Self::stop_and_flush`]. Never held across an await.
    drainer: Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// The evidence plane's `spawn_local` drain task; same lifecycle
    /// discipline as the observation drainer.
    evidence_drainer: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl ObservationBridge {
    /// Builds the bridge for one admitted writer from its validated
    /// bootstrap. Returns `None` with a typed warning when observation cannot
    /// be constructed — an over-bound run id or an invalid results origin —
    /// leaving the suite's observer slots untouched: construction failure
    /// never fails the run.
    #[must_use]
    pub fn new(bootstrap: &EvalBootstrap, evidence: Option<EvidenceSource>) -> Option<Self> {
        let run_id = detached_run_id(bootstrap)?;
        Self::build(
            &bootstrap.slot.results.url,
            run_id,
            bootstrap.writer_epoch,
            Path::new(RESULTS_TOKEN_PATH),
            DRAIN_INTERVAL,
            CLOSE_FLUSH_DEADLINE,
            evidence,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        origin: &str,
        run_id: String,
        writer_epoch: u64,
        token_path: &Path,
        drain_interval: Duration,
        close_flush_deadline: Duration,
        evidence: Option<EvidenceSource>,
    ) -> Option<Self> {
        let client = match ObservationPushClient::new(
            origin,
            run_id.clone(),
            writer_epoch,
            token_path.to_path_buf(),
        ) {
            Ok(client) => client,
            Err(error) => {
                warn!(%error, "eval observation push unavailable; the run continues unobserved");
                return None;
            }
        };
        Some(Self {
            shared: Arc::new(BridgeShared {
                queue: Arc::new(BoundedObservationQueue::new()),
                client,
                pushed_batches: AtomicU64::new(0),
                failed_batches: AtomicU64::new(0),
                unencodable_frames: AtomicU64::new(0),
                close_dropped_frames: AtomicU64::new(0),
            }),
            evidence: evidence.map(|source| {
                Arc::new(EvidenceShared {
                    surface: Arc::new(EvidenceMintSurface {
                        source,
                        scope: Mutex::new(None),
                    }),
                    pending: Mutex::new(VecDeque::new()),
                    in_flight: AtomicU64::new(0),
                    disabled: AtomicU64::new(0),
                    pushed_packages: AtomicU64::new(0),
                    failed_packages: AtomicU64::new(0),
                    dropped_tasks: AtomicU64::new(0),
                })
            }),
            run_id,
            epoch: ObservationEpoch(writer_epoch),
            drain_interval,
            close_flush_deadline,
            drainer: Mutex::new(None),
            evidence_drainer: Mutex::new(None),
        })
    }

    /// Shares the suite's observer slots between any pre-existing observer
    /// and this bridge's adapter through the fan-out composites.
    pub fn attach(
        &self,
        progress: &mut Option<Arc<dyn EvalRunProgress>>,
        live: &mut Option<Arc<dyn EvalRunLive>>,
    ) {
        let adapter = Arc::new(ObservationAdapter::new(
            self.shared.queue.clone(),
            self.run_id.clone(),
            self.epoch,
        ));
        let progress_observers = progress
            .take()
            .into_iter()
            .chain(std::iter::once(adapter.clone() as Arc<dyn EvalRunProgress>))
            .chain(self.evidence.iter().map(|evidence| {
                Arc::new(EvidenceMintTrigger {
                    shared: Arc::clone(evidence),
                }) as Arc<dyn EvalRunProgress>
            }))
            .collect();
        *progress = Some(Arc::new(FanoutProgress(progress_observers)));
        let live_observers = live
            .take()
            .into_iter()
            .chain(std::iter::once(adapter as Arc<dyn EvalRunLive>))
            .collect();
        *live = Some(Arc::new(FanoutLive(live_observers)));
    }

    /// Runs the suite with the drain loop alongside it: a `spawn_local` task
    /// on the engine's current-thread `LocalSet` (the upload plane's reqwest
    /// client already runs in this exact context) drains and pushes on the
    /// drain cadence, so a slow push never polls away from the suite. At run
    /// close the drainer is stopped and the queue flushed once under the
    /// close-flush deadline, so advisory delivery never delays sealing; the
    /// run's outcome passes through unchanged.
    pub async fn drive<F, T>(&self, run: F) -> T
    where
        F: Future<Output = T>,
    {
        {
            let mut slot = self
                .drainer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if slot.is_none() {
                let shared = Arc::clone(&self.shared);
                let interval = self.drain_interval;
                *slot = Some(tokio::task::spawn_local(async move {
                    shared.drain_loop(interval).await;
                }));
            }
        }
        if let Some(evidence) = &self.evidence {
            let mut slot = self
                .evidence_drainer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if slot.is_none() {
                let evidence = Arc::clone(evidence);
                let shared = Arc::clone(&self.shared);
                let run_id = self.run_id.clone();
                let epoch = self.epoch;
                let interval = self.drain_interval;
                *slot = Some(tokio::task::spawn_local(async move {
                    loop {
                        tokio::time::sleep(interval).await;
                        evidence.push_pass(&shared, &run_id, epoch).await;
                    }
                }));
            }
        }
        let outcome = run.await;
        self.stop_and_flush().await;
        outcome
    }

    /// Idempotent close: aborts and joins the drainer (a no-op after the
    /// first call), then flushes whatever the queue still holds under one
    /// total deadline independent of queue depth — an undelivered remainder
    /// is counted and dropped, never retried forever. `drive` calls this at
    /// suite close; the engine calls it again after terminal sealing so the
    /// cancellation path — which dropped the suite future before its in-run
    /// close — still flushes. Failure remains advisory.
    pub async fn stop_and_flush(&self) {
        // The evidence plane flushes FIRST: its accepted packages emit their
        // publications onto the observation queue, and the observation close
        // flush below delivers them in the same close.
        let evidence_handle = {
            let mut slot = self
                .evidence_drainer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            slot.take()
        };
        if let Some(handle) = evidence_handle {
            handle.abort();
            let _ = handle.await;
        }
        if let Some(evidence) = &self.evidence {
            // The evidence close flush runs under its own total deadline,
            // independent of queue depth; the undelivered remainder is
            // counted and dropped (its references never publish), exactly
            // the observation flush's advisory posture.
            let flush = evidence.push_pass(&self.shared, &self.run_id, self.epoch);
            if tokio::time::timeout(EVIDENCE_CLOSE_FLUSH_DEADLINE, flush)
                .await
                .is_err()
            {
                evidence.drop_all_pending("close flush deadline");
            }
        }
        let handle = {
            let mut slot = self
                .drainer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            slot.take()
        };
        if let Some(handle) = handle {
            handle.abort();
            let _ = handle.await;
        }
        self.shared.close_flush(self.close_flush_deadline).await;
    }
}

/// Packs envelopes into newline-framed POST bodies within [`MAX_POST_BYTES`],
/// preserving transport order. [`ObservationEnvelope::encode`] enforces the
/// contract's per-frame bound; an over-bound or unserializable frame is a
/// counted drop, never a partial write.
fn pack_batches(envelopes: Vec<ObservationEnvelope>) -> (Vec<Vec<u8>>, u64) {
    let mut batches = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    let mut unencodable = 0_u64;
    for envelope in envelopes {
        let Ok(line) = envelope.encode() else {
            unencodable += 1;
            continue;
        };
        if !current.is_empty() && current.len() + 1 + line.len() > MAX_POST_BYTES {
            batches.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(b'\n');
        }
        current.extend_from_slice(line.as_bytes());
    }
    if !current.is_empty() {
        batches.push(current);
    }
    (batches, unencodable)
}

/// Frames in one packed body: newline-framed and never empty by construction,
/// so the frame count is the newline count plus one.
fn frame_count(body: &[u8]) -> u64 {
    body.iter().filter(|byte| **byte == b'\n').count() as u64 + 1
}

/// `kube-{namespace}~{name}~{uid}`: a single path segment reversibly carrying
/// the upload plane's exact `EvalKey` triple (roles.rs constructs the same
/// triple for the generation upload). `~` appears in neither DNS-1123 names
/// nor UIDs, so the serving edge splits unambiguously. A segment that could
/// corrupt the encoding, or a composite over the contract's identity bound,
/// disables observation rather than failing the run.
fn detached_run_id(bootstrap: &EvalBootstrap) -> Option<String> {
    detached_run_id_parts(
        &bootstrap.submission_namespace,
        &bootstrap.eval.name,
        &bootstrap.eval.uid,
    )
}

fn detached_run_id_parts(namespace: &str, name: &str, uid: &str) -> Option<String> {
    let run_id = format!("kube-{namespace}~{name}~{uid}");
    if [namespace, name, uid].iter().any(|segment| {
        segment.is_empty()
            || segment.contains(['~', '/', '\\'])
            || segment.chars().any(char::is_control)
    }) || run_id.chars().count() > bounds::MAX_ID_CHARS
    {
        warn!(
            "eval observation run id is not encodable within the contract's identity bound; \
             the run continues unobserved"
        );
        return None;
    }
    Some(run_id)
}

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;

#[cfg(test)]
#[path = "observe_bridge_unit_tests.rs"]
mod unit_tests;
